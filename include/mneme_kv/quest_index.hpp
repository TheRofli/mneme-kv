#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include "mneme_kv/avx2_kernels.hpp"
#include "mneme_kv/types.hpp"

namespace mneme_kv {

// RAM-resident Quest (ICML'24) min/max key bounding-box index (~3.1% of full KV size).
// Layout per layer:
//   k_min_[layer] & k_max_[layer]: [num_kv_heads][max_pages][head_dim] uint16_t (fp16)
class QuestIndex {
public:
    void init(const EngineConfig& cfg) {
        cfg_ = cfg;
        size_t elems_per_layer = static_cast<size_t>(cfg_.num_kv_heads) * cfg_.max_pages() * cfg_.head_dim;
        k_min_.assign(cfg_.num_layers, std::vector<uint16_t>(elems_per_layer, 0));
        k_max_.assign(cfg_.num_layers, std::vector<uint16_t>(elems_per_layer, 0));
        page_initialized_.assign(cfg_.num_layers, std::vector<uint8_t>(cfg_.max_pages(), 0));
    }

    void reset() {
        for (auto& v : page_initialized_) std::fill(v.begin(), v.end(), uint8_t{0});
    }

    void invalidate_from(int32_t layer, int32_t first_page_id) {
        if (layer < 0 || layer >= cfg_.num_layers) return;
        auto& v = page_initialized_[layer];
        int32_t start = std::max(0, first_page_id);
        if (start < static_cast<int32_t>(v.size())) {
            std::fill(v.begin() + start, v.end(), uint8_t{0});
        }
    }

    // Update bounding box for all KV heads of `layer` when appending token `pos` (page = pos / page_tokens)
    void update_token_fp16(int32_t layer, int32_t page_id, bool is_first_in_page, const uint16_t* k_fp16) {
        const int32_t n_kv = cfg_.num_kv_heads;
        const int32_t max_p = cfg_.max_pages();
        const int32_t d = cfg_.head_dim;
        auto& kmin = k_min_[layer];
        auto& kmax = k_max_[layer];

        for (int32_t kh = 0; kh < n_kv; ++kh) {
            size_t base = (static_cast<size_t>(kh) * max_p + page_id) * d;
            const uint16_t* src = k_fp16 + static_cast<size_t>(kh) * d;
            if (is_first_in_page || !page_initialized_[layer][page_id]) {
                for (int32_t i = 0; i < d; ++i) {
                    kmin[base + i] = src[i];
                    kmax[base + i] = src[i];
                }
            } else {
                for (int32_t i = 0; i < d; ++i) {
                    float v = fp16_to_fp32_scalar(src[i]);
                    float lo = fp16_to_fp32_scalar(kmin[base + i]);
                    float hi = fp16_to_fp32_scalar(kmax[base + i]);
                    if (v < lo) kmin[base + i] = src[i];
                    if (v > hi) kmax[base + i] = src[i];
                }
            }
        }
        page_initialized_[layer][page_id] = 1;
    }

    // Select top `budget_pages` (sink + recent + top dynamic middle pages) for each coalesced head_group!
    // Uses calibrated GQA softmax aggregation:
    //   score(kv_head, p) = mean_{h in group(kv_head)} softmax_p(u(q_h, p) / sqrt(d))
    //   score(head_group, p) = mean_{kv_head in head_group} score(kv_head, p)
    void select_pages_per_group(
        int32_t layer,
        int32_t num_complete_pages,
        const float* q_rot_fp32,  // [num_q_heads * head_dim]
        int32_t budget_pages,
        std::vector<std::vector<int32_t>>& out_selected_per_group
    ) const {
        const int32_t n_groups = cfg_.num_head_groups();
        const int32_t hgs = cfg_.head_group_size;
        const int32_t gqa = cfg_.gqa_group_size();
        const int32_t d = cfg_.head_dim;
        const int32_t max_p = cfg_.max_pages();
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));

        out_selected_per_group.resize(n_groups);

        // Short sequence: select all complete pages directly
        if (num_complete_pages <= budget_pages) {
            for (int32_t g = 0; g < n_groups; ++g) {
                out_selected_per_group[g].resize(num_complete_pages);
                for (int32_t p = 0; p < num_complete_pages; ++p) out_selected_per_group[g][p] = p;
            }
            return;
        }

        const int32_t sink_end = std::min(cfg_.sink_pages, num_complete_pages);
        const int32_t recent_start = std::max(sink_end, num_complete_pages - cfg_.recent_pages);
        const int32_t mid_count = recent_start - sink_end;
        const int32_t dyn_k = std::max(0, std::min(mid_count, budget_pages - sink_end - (num_complete_pages - recent_start)));

        const auto& kmin = k_min_[layer];
        const auto& kmax = k_max_[layer];

        std::vector<float> logits(num_complete_pages);
        std::vector<float> grp_scores(num_complete_pages);
        std::vector<std::pair<float, int32_t>> mid_rank;
        mid_rank.reserve(mid_count);

        for (int32_t g = 0; g < n_groups; ++g) {
            std::fill(grp_scores.begin(), grp_scores.end(), 0.0f);
            for (int32_t lk = 0; lk < hgs; ++lk) {
                int32_t kh = g * hgs + lk;
                size_t kv_base = static_cast<size_t>(kh) * max_p * d;
                for (int32_t q_off = 0; q_off < gqa; ++q_off) {
                    int32_t qh = kh * gqa + q_off;
                    const float* q_ptr = q_rot_fp32 + static_cast<size_t>(qh) * d;
                    float max_l = -std::numeric_limits<float>::infinity();
                    for (int32_t p = 0; p < num_complete_pages; ++p) {
                        float u = quest_box_upper_dot_avx2(
                            q_ptr,
                            kmin.data() + kv_base + static_cast<size_t>(p) * d,
                            kmax.data() + kv_base + static_cast<size_t>(p) * d,
                            d
                        ) * inv_sqrt_d;
                        logits[p] = u;
                        if (u > max_l) max_l = u;
                    }
                    float sum_e = 0.0f;
                    for (int32_t p = 0; p < num_complete_pages; ++p) {
                        logits[p] = std::exp(logits[p] - max_l);
                        sum_e += logits[p];
                    }
                    float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                    for (int32_t p = 0; p < num_complete_pages; ++p) {
                        grp_scores[p] += logits[p] * inv_s;
                    }
                }
            }

            auto& sel = out_selected_per_group[g];
            sel.clear();
            sel.reserve(budget_pages);
            for (int32_t p = 0; p < sink_end; ++p) sel.push_back(p);

            if (dyn_k > 0) {
                mid_rank.clear();
                for (int32_t p = sink_end; p < recent_start; ++p) {
                    mid_rank.push_back({grp_scores[p], p});
                }
                if (dyn_k < mid_count) {
                    std::nth_element(
                        mid_rank.begin(), mid_rank.begin() + dyn_k, mid_rank.end(),
                        [](const auto& a, const auto& b) { return a.first > b.first; }
                    );
                }
                for (int32_t i = 0; i < dyn_k; ++i) sel.push_back(mid_rank[i].second);
            }
            for (int32_t p = recent_start; p < num_complete_pages; ++p) sel.push_back(p);
            std::sort(sel.begin(), sel.end());
        }
    }

    // Direct access for unit testing the exact Quest upper-bound invariant
    const uint16_t* k_min_ptr(int32_t layer, int32_t kv_head, int32_t page_id) const {
        return k_min_[layer].data() + (static_cast<size_t>(kv_head) * cfg_.max_pages() + page_id) * cfg_.head_dim;
    }
    const uint16_t* k_max_ptr(int32_t layer, int32_t kv_head, int32_t page_id) const {
        return k_max_[layer].data() + (static_cast<size_t>(kv_head) * cfg_.max_pages() + page_id) * cfg_.head_dim;
    }

private:
    EngineConfig cfg_;
    std::vector<std::vector<uint16_t>> k_min_;
    std::vector<std::vector<uint16_t>> k_max_;
    std::vector<std::vector<uint8_t>> page_initialized_;
};

} // namespace mneme_kv
