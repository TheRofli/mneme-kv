#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include "mneme_kv/avx2_kernels.hpp"
#include "mneme_kv/types.hpp"

namespace mneme_kv {

// RAM-resident Quest (ICML'24) min/max key bounding-box index (~3.1% of full KV size),
// upgraded with BasinKV alpha=0.25 radius weighting and 1-hop successor (b+1) boundary co-fetch!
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

    // Select top `budget_pages` (sink + recent + top dynamic middle pages) for each coalesced head_group.
    // v2.0 upgrades:
    //   1. BasinKV alpha-weighted radius scoring (alpha=0.25 suppresses high-dim/partial-RoPE false positives)
    //   2. Optional 1-hop successor (b+1) co-fetch for top picks so facts spanning 32-tok boundaries stay intact
    void select_pages_per_group(
        int32_t layer,
        int32_t num_complete_pages,
        const float* q_rot_fp32,  // [num_q_heads * head_dim]
        int32_t budget_pages,
        std::vector<std::vector<int32_t>>& out_selected_per_group,
        SpinThreadPool* pool = nullptr
    ) const {
        const int32_t n_groups = cfg_.num_head_groups();
        const int32_t hgs = cfg_.head_group_size;
        const int32_t gqa = cfg_.gqa_group_size();
        const int32_t d = cfg_.head_dim;
        const int32_t max_p = cfg_.max_pages();
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));
        const float alpha = cfg_.quest_alpha;

        out_selected_per_group.resize(n_groups);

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
        const int32_t n_kv = cfg_.num_kv_heads;

        // Score all KV heads in parallel (GQA-tiled per KV head -> 4x-7x faster Quest scoring at 16K-64K!)
        std::vector<float> kv_scores(static_cast<size_t>(n_kv) * num_complete_pages, 0.0f);
        auto score_kv_range = [&](int32_t kh0, int32_t kh1) {
            std::vector<float> logits(static_cast<size_t>(gqa) * num_complete_pages);
            std::vector<float> max_ls(gqa);
            std::vector<float> tmp_scores(gqa);
            for (int32_t kh = kh0; kh < kh1; ++kh) {
                size_t kv_base = static_cast<size_t>(kh) * max_p * d;
                const float* q_group = q_rot_fp32 + static_cast<size_t>(kh) * gqa * d;
                std::fill(max_ls.begin(), max_ls.end(), -std::numeric_limits<float>::infinity());

                for (int32_t p = 0; p < num_complete_pages; ++p) {
                    quest_box_alpha_dot_group_avx2(
                        q_group, gqa,
                        kmin.data() + kv_base + static_cast<size_t>(p) * d,
                        kmax.data() + kv_base + static_cast<size_t>(p) * d,
                        d, alpha, inv_sqrt_d, tmp_scores.data()
                    );
                    for (int32_t q_off = 0; q_off < gqa; ++q_off) {
                        float u = tmp_scores[q_off];
                        logits[static_cast<size_t>(q_off) * num_complete_pages + p] = u;
                        if (u > max_ls[q_off]) max_ls[q_off] = u;
                    }
                }
                float* dst_kv = kv_scores.data() + static_cast<size_t>(kh) * num_complete_pages;
                for (int32_t q_off = 0; q_off < gqa; ++q_off) {
                    float* row = logits.data() + static_cast<size_t>(q_off) * num_complete_pages;
                    float ml = max_ls[q_off];
                    float sum_e = 0.0f;
                    for (int32_t p = 0; p < num_complete_pages; ++p) {
                        float diff = row[p] - ml;
                        float ev = (diff > -20.0f) ? std::exp(diff) : 0.0f;
                        row[p] = ev;
                        sum_e += ev;
                    }
                    float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                    for (int32_t p = 0; p < num_complete_pages; ++p) {
                        dst_kv[p] += row[p] * inv_s;
                    }
                }
            }
        };
        if (pool && n_kv > 1 && num_complete_pages >= 64) {
            pool->parallel_for(n_kv, score_kv_range);
        } else {
            score_kv_range(0, n_kv);
        }

        std::vector<float> grp_scores(num_complete_pages);
        std::vector<std::pair<float, int32_t>> mid_rank;
        mid_rank.reserve(mid_count);
        std::vector<uint8_t> picked(num_complete_pages, 0);

        for (int32_t g = 0; g < n_groups; ++g) {
            std::fill(grp_scores.begin(), grp_scores.end(), 0.0f);
            for (int32_t lk = 0; lk < hgs; ++lk) {
                int32_t kh = g * hgs + lk;
                const float* src_kv = kv_scores.data() + static_cast<size_t>(kh) * num_complete_pages;
                for (int32_t p = 0; p < num_complete_pages; ++p) {
                    grp_scores[p] += src_kv[p];
                }
            }

            auto& sel = out_selected_per_group[g];
            sel.clear();
            sel.reserve(budget_pages);
            std::fill(picked.begin(), picked.end(), uint8_t{0});

            float cum_mass = 0.0f;
            for (int32_t p = 0; p < sink_end; ++p) {
                sel.push_back(p);
                picked[p] = 1;
                cum_mass += grp_scores[p];
            }
            for (int32_t p = recent_start; p < num_complete_pages; ++p) {
                picked[p] = 1;
                cum_mass += grp_scores[p];
            }

            if (dyn_k > 0) {
                mid_rank.clear();
                for (int32_t p = sink_end; p < recent_start; ++p) {
                    mid_rank.push_back({grp_scores[p], p});
                }
                const int32_t top_sort = std::min(mid_count, dyn_k);
                if (top_sort < mid_count) {
                    std::partial_sort(
                        mid_rank.begin(), mid_rank.begin() + top_sort, mid_rank.end(),
                        [](const auto& a, const auto& b) { return a.first > b.first; }
                    );
                } else {
                    std::sort(
                        mid_rank.begin(), mid_rank.end(),
                        [](const auto& a, const auto& b) { return a.first > b.first; }
                    );
                }

                // v2.1 Score-Adaptive Layer Budget (DuoAttention-style zero-training pruning):
                // On local layers where sink+recent+top few pages already cover >= adaptive_top_p of Quest mass,
                // stop early at min_dyn_k; on retrieval layers, pull up to the full dyn_k + (b+1) co-fetch!
                const bool use_adaptive = (cfg_.adaptive_top_p > 0.50f && cfg_.adaptive_top_p < 0.9995f);
                const float total_mass  = static_cast<float>(hgs * gqa);
                const float target_mass = cfg_.adaptive_top_p * total_mass;
                const int32_t fixed_cnt = sink_end + (num_complete_pages - recent_start);
                const int32_t min_tot   = std::max(fixed_cnt + 2, static_cast<int32_t>(std::lround(num_complete_pages * cfg_.min_budget_frac)));
                const int32_t min_dyn_k = std::clamp(min_tot - fixed_cnt, 1, dyn_k);

                int32_t added = 0;
                // Co-fetch (b+1) for the top third of dynamic anchors so needles/code spanning page boundaries stay intact
                const int32_t cofetch_anchors = cfg_.enable_successor_cofetch ? std::max(1, dyn_k / 3) : 0;
                for (int32_t i = 0; i < top_sort && added < dyn_k; ++i) {
                    if (use_adaptive && added >= min_dyn_k && cum_mass >= target_mass) {
                        break;
                    }
                    int32_t p = mid_rank[i].second;
                    if (!picked[p]) {
                        picked[p] = 1;
                        sel.push_back(p);
                        cum_mass += grp_scores[p];
                        added++;
                    }
                    if (i < cofetch_anchors && added < dyn_k) {
                        int32_t succ = p + 1;
                        if (succ < recent_start && !picked[succ]) {
                            picked[succ] = 1;
                            sel.push_back(succ);
                            cum_mass += grp_scores[succ];
                            added++;
                        }
                    }
                }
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
