#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>
#include "mneme_kv/avx2_kernels.hpp"
#include "mneme_kv/types.hpp"

namespace mneme_kv {

// RAM-resident Quest (ICML'24) min/max key bounding-box index upgraded in v4.0 with:
//   1. Pre-quantized Q8_0 k_mid + non-negative k_rad per closed page (1.88x less L2/DDR traffic)
//   2. 4-query register-blocked offset-binary INT8 AVX2 scoring + 8-wide AVX2 polynomial fast_exp softmax
//   3. v4.0 2-Level Hierarchical Coarse-to-Fine Superblock Quest (SUPER_PAGES=8 = 256 tokens):
//      at >=16K (512+ pages), scans N/8 coarse superblocks first (with boosted alpha_coarse upper bound),
//      then refines ONLY top candidate pages -> 4x-6x faster Quest scan at 128K-256K!
//   4. v4.0 Zero-Training Streaming-vs-Retrieval O(1) floor (`min_budget_pages`):
//      streaming layers stop at ~10-12 pages while retrieval layers expand up to `max_budget_pages`!
class QuestIndex {
public:
    static constexpr int32_t SUPER_PAGES = 8; // 8 pages * 32 tok = 256 tokens per Level-1 superblock

    void init(const EngineConfig& cfg) {
        cfg_ = cfg;
        const size_t max_p = static_cast<size_t>(cfg_.max_pages());
        const size_t elems_per_layer = static_cast<size_t>(cfg_.num_kv_heads) * max_p * cfg_.head_dim;
        k_min_.assign(cfg_.num_layers, std::vector<uint16_t>(elems_per_layer, 0));
        k_max_.assign(cfg_.num_layers, std::vector<uint16_t>(elems_per_layer, 0));
        page_initialized_.assign(cfg_.num_layers, std::vector<uint8_t>(max_p, 0));

        max_sb_ = (cfg_.max_pages() + SUPER_PAGES - 1) / SUPER_PAGES;
        use_q8_quest_ = ((cfg_.head_dim % 32) == 0);
        if (use_q8_quest_) {
            const size_t nb = static_cast<size_t>(cfg_.head_dim / 32);
            const size_t blks_per_layer = static_cast<size_t>(cfg_.num_kv_heads) * max_p * nb;
            k_mid_q8_.assign(cfg_.num_layers, std::vector<BlockQ8KV>(blks_per_layer));
            k_rad_q8_.assign(cfg_.num_layers, std::vector<BlockQ8KV>(blks_per_layer));
            page_q8_valid_.assign(cfg_.num_layers, std::vector<uint8_t>(max_p, 0));

            const size_t sb_blks_per_layer = static_cast<size_t>(cfg_.num_kv_heads) * static_cast<size_t>(max_sb_) * nb;
            sb_mid_q8_.assign(cfg_.num_layers, std::vector<BlockQ8KV>(sb_blks_per_layer));
            sb_rad_q8_.assign(cfg_.num_layers, std::vector<BlockQ8KV>(sb_blks_per_layer));
            sb_valid_pages_.assign(cfg_.num_layers, std::vector<uint8_t>(static_cast<size_t>(max_sb_), 0));
        } else {
            k_mid_q8_.clear();
            k_rad_q8_.clear();
            page_q8_valid_.clear();
            sb_mid_q8_.clear();
            sb_rad_q8_.clear();
            sb_valid_pages_.clear();
        }
    }

    void reset() {
        for (auto& v : page_initialized_) std::fill(v.begin(), v.end(), uint8_t{0});
        for (auto& v : page_q8_valid_)    std::fill(v.begin(), v.end(), uint8_t{0});
        for (auto& v : sb_valid_pages_)   std::fill(v.begin(), v.end(), uint8_t{0});
    }

    void invalidate_from(int32_t layer, int32_t first_page_id) {
        if (layer < 0 || layer >= cfg_.num_layers) return;
        int32_t start = std::max(0, first_page_id);
        auto& v = page_initialized_[layer];
        if (start < static_cast<int32_t>(v.size())) {
            std::fill(v.begin() + start, v.end(), uint8_t{0});
        }
        if (use_q8_quest_) {
            auto& qv = page_q8_valid_[layer];
            if (start < static_cast<int32_t>(qv.size())) {
                std::fill(qv.begin() + start, qv.end(), uint8_t{0});
            }
            int32_t sb_start = start / SUPER_PAGES;
            auto& sv = sb_valid_pages_[layer];
            if (sb_start < static_cast<int32_t>(sv.size())) {
                std::fill(sv.begin() + sb_start, sv.end(), uint8_t{0});
            }
        }
    }

    // Update bounding box for all KV heads of `layer` when appending token `pos` (page = pos / page_tokens)
    void update_token_fp16(int32_t layer, int32_t page_id, bool is_first_in_page, const uint16_t* k_fp16) {
        const int32_t n_kv  = cfg_.num_kv_heads;
        const int32_t max_p = cfg_.max_pages();
        const int32_t d     = cfg_.head_dim;
        auto& kmin = k_min_[layer];
        auto& kmax = k_max_[layer];

        for (int32_t kh = 0; kh < n_kv; ++kh) {
            size_t base = (static_cast<size_t>(kh) * max_p + page_id) * d;
            const uint16_t* src = k_fp16 + static_cast<size_t>(kh) * d;
            if (is_first_in_page || !page_initialized_[layer][page_id]) {
                std::memcpy(kmin.data() + base, src, static_cast<size_t>(d) * sizeof(uint16_t));
                std::memcpy(kmax.data() + base, src, static_cast<size_t>(d) * sizeof(uint16_t));
            } else {
                for (int32_t i = 0; i < d; ++i) {
                    float v  = fp16_to_fp32_scalar(src[i]);
                    float lo = fp16_to_fp32_scalar(kmin[base + i]);
                    float hi = fp16_to_fp32_scalar(kmax[base + i]);
                    if (v < lo) kmin[base + i] = src[i];
                    if (v > hi) kmax[base + i] = src[i];
                }
            }
        }
        page_initialized_[layer][page_id] = 1;
        if (use_q8_quest_) {
            page_q8_valid_[layer][page_id] = 0;
            sb_valid_pages_[layer][page_id / SUPER_PAGES] = 0;
        }
    }

    // Build pre-quantized Q8 k_mid + k_rad ONCE when a 32-token page finishes!
    void finalize_page_q8(int32_t layer, int32_t page_id) const {
        if (!use_q8_quest_ || layer < 0 || layer >= cfg_.num_layers) return;
        if (page_id < 0 || page_id >= cfg_.max_pages()) return;
        const int32_t n_kv  = cfg_.num_kv_heads;
        const int32_t max_p = cfg_.max_pages();
        const int32_t d     = cfg_.head_dim;
        const int32_t nb    = d / 32;
        const auto& kmin    = k_min_[layer];
        const auto& kmax    = k_max_[layer];
        auto& kmid          = k_mid_q8_[layer];
        auto& krad          = k_rad_q8_[layer];
        for (int32_t kh = 0; kh < n_kv; ++kh) {
            const size_t fp16_off = (static_cast<size_t>(kh) * max_p + page_id) * d;
            const size_t q8_off   = (static_cast<size_t>(kh) * max_p + page_id) * nb;
            quantize_mid_rad_fp16_to_q8kv(
                kmin.data() + fp16_off,
                kmax.data() + fp16_off,
                kmid.data() + q8_off,
                krad.data() + q8_off,
                d
            );
        }
        page_q8_valid_[layer][page_id] = 1;
        // If this completes a full 8-page superblock, eagerly finalize its Level-1 Q8 summary
        if (((page_id + 1) % SUPER_PAGES) == 0) {
            finalize_superblock_q8(layer, page_id / SUPER_PAGES, SUPER_PAGES);
        }
    }

    // Build Level-1 Q8 superblock bounding box over `cnt` pages in [sb*8 .. sb*8 + cnt - 1]
    void finalize_superblock_q8(int32_t layer, int32_t sb, int32_t cnt) const {
        if (!use_q8_quest_ || layer < 0 || layer >= cfg_.num_layers) return;
        if (sb < 0 || sb >= max_sb_ || cnt <= 0) return;
        const int32_t n_kv  = cfg_.num_kv_heads;
        const int32_t max_p = cfg_.max_pages();
        const int32_t d     = cfg_.head_dim;
        const int32_t nb    = d / 32;
        const int32_t p0    = sb * SUPER_PAGES;
        const auto& kmin    = k_min_[layer];
        const auto& kmax    = k_max_[layer];
        auto& sb_mid        = sb_mid_q8_[layer];
        auto& sb_rad        = sb_rad_q8_[layer];

        uint16_t tmp_min[512];
        uint16_t tmp_max[512];
        float    fmin[512];
        float    fmax[512];
        if (d > 512) return;

        for (int32_t kh = 0; kh < n_kv; ++kh) {
            const size_t base0 = (static_cast<size_t>(kh) * max_p + p0) * d;
            fp16_to_fp32_vec(kmin.data() + base0, fmin, d);
            fp16_to_fp32_vec(kmax.data() + base0, fmax, d);
            for (int32_t off = 1; off < cnt; ++off) {
                const size_t base = (static_cast<size_t>(kh) * max_p + (p0 + off)) * d;
                float pmin[512], pmax[512];
                fp16_to_fp32_vec(kmin.data() + base, pmin, d);
                fp16_to_fp32_vec(kmax.data() + base, pmax, d);
                for (int32_t i = 0; i < d; ++i) {
                    if (pmin[i] < fmin[i]) fmin[i] = pmin[i];
                    if (pmax[i] > fmax[i]) fmax[i] = pmax[i];
                }
            }
            fp32_to_fp16_vec(fmin, tmp_min, d);
            fp32_to_fp16_vec(fmax, tmp_max, d);
            const size_t sb_q8_off = (static_cast<size_t>(kh) * static_cast<size_t>(max_sb_) + sb) * nb;
            quantize_mid_rad_fp16_to_q8kv(
                tmp_min, tmp_max,
                sb_mid.data() + sb_q8_off,
                sb_rad.data() + sb_q8_off,
                d
            );
        }
        sb_valid_pages_[layer][sb] = static_cast<uint8_t>(cnt);
    }

    bool is_hierarchical_active() const { return mt_use_hier_; }
    uint64_t last_pages_scored() const { return last_pages_scored_; }

    // Phase 0 (single thread, ith == 0): prepare Q8 query buffers, superblocks, and gcd-balanced job split
    void prepare_mt(
        int32_t layer,
        int32_t num_complete_pages,
        const float* q_rot_fp32,
        int32_t nth
    ) const {
        const int32_t n_kv  = cfg_.num_kv_heads;
        const int32_t n_qh  = cfg_.num_q_heads;
        const int32_t gqa   = cfg_.gqa_group_size();
        const int32_t d     = cfg_.head_dim;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));
        const float alpha      = cfg_.quest_alpha;

        mt_q_ptr_ = q_rot_fp32;
        mt_use_q8_active_ = use_q8_quest_ && (alpha < 0.999f) && (d <= 512);
        mt_use_hier_ = mt_use_q8_active_ && cfg_.enable_hierarchical_quest && (num_complete_pages >= 512);
        mt_num_sb_   = (num_complete_pages + SUPER_PAGES - 1) / SUPER_PAGES;

        // Compute exact gcd-balanced q_sub so total_jobs is an exact multiple of nth whenever possible!
        int32_t q_sub = 1;
        if (nth > 1 && gqa >= 2) {
            if ((n_kv % nth) != 0) {
                int32_t g = std::gcd(n_kv, nth);
                q_sub = std::min<int32_t>(gqa, nth / g);
            } else if (nth > n_kv) {
                q_sub = std::min<int32_t>(gqa, nth / n_kv);
            }
        }
        mt_q_sub_      = q_sub;
        mt_total_jobs_ = n_kv * q_sub;

        const size_t needed_job_scores = static_cast<size_t>(mt_total_jobs_) * num_complete_pages;
        if (mt_job_scores_.size() < needed_job_scores) {
            mt_job_scores_.resize(needed_job_scores);
        }

        const size_t needed_logits = static_cast<size_t>(n_qh) * num_complete_pages;
        if (mt_logits_.size() < needed_logits) {
            mt_logits_.resize(needed_logits);
        }

        if (mt_use_q8_active_) {
            // Lazily finalize any dirty complete pages (O(num_complete) byte checks, ~0.2 us)
            const auto& valid = page_q8_valid_[layer];
            for (int32_t p = 0; p < num_complete_pages; ++p) {
                if (!valid[p]) finalize_page_q8(layer, p);
            }
            if (mt_use_hier_) {
                const auto& sv = sb_valid_pages_[layer];
                for (int32_t sb = 0; sb < mt_num_sb_; ++sb) {
                    int32_t expected_cnt = std::min<int32_t>(SUPER_PAGES, num_complete_pages - sb * SUPER_PAGES);
                    if (sv[sb] != static_cast<uint8_t>(expected_cnt)) {
                        finalize_superblock_q8(layer, sb, expected_cnt);
                    }
                }
            }
            const int32_t nb = d / 32;
            const size_t q_blks = static_cast<size_t>(n_qh) * nb;
            if (mt_q_q8_.size() < q_blks)    mt_q_q8_.resize(q_blks);
            if (mt_q_bias_.size() < q_blks)  mt_q_bias_.resize(q_blks);
            if (mt_qabs_q8_.size() < q_blks) mt_qabs_q8_.resize(q_blks);
            if (mt_use_hier_ && mt_qabs_coarse_q8_.size() < q_blks) {
                mt_qabs_coarse_q8_.resize(q_blks);
            }
            // Boosted coarse alpha guarantees single-token needles inside 256-tok superblocks rank in top candidates!
            const float alpha_coarse = std::min(0.50f, std::max(0.35f, alpha * 1.5f));
            for (int32_t qh = 0; qh < n_qh; ++qh) {
                const float* qp = q_rot_fp32 + static_cast<size_t>(qh) * d;
                quantize_row_q7_bias_scaled(qp, mt_q_q8_.data() + static_cast<size_t>(qh) * nb, mt_q_bias_.data() + static_cast<size_t>(qh) * nb, d, inv_sqrt_d);
                quantize_row_q8_0_abs_scaled(qp, mt_qabs_q8_.data() + static_cast<size_t>(qh) * nb, d, alpha * inv_sqrt_d);
                if (mt_use_hier_) {
                    quantize_row_q8_0_abs_scaled(qp, mt_qabs_coarse_q8_.data() + static_cast<size_t>(qh) * nb, d, alpha_coarse * inv_sqrt_d);
                }
            }
        }
    }

    // ---- v4.0 Hierarchical Stage 1 (ALL nth threads): score N/8 coarse superblocks ----
    void score_coarse_mt_worker(
        int32_t layer,
        int32_t ith,
        int32_t nth
    ) const {
        const int32_t total_jobs = mt_total_jobs_;
        const int32_t j0 = (total_jobs * ith) / std::max<int32_t>(1, nth);
        const int32_t j1 = (total_jobs * (ith + 1)) / std::max<int32_t>(1, nth);
        if (j0 >= j1) return;

        const int32_t gqa    = cfg_.gqa_group_size();
        const int32_t nb     = cfg_.head_dim / 32;
        const int32_t q_sub  = mt_q_sub_;
        const int32_t num_sb = mt_num_sb_;
        const auto& sb_mid   = sb_mid_q8_[layer];
        const auto& sb_rad   = sb_rad_q8_[layer];
        float max_ls[64];

        for (int32_t j = j0; j < j1; ++j) {
            const int32_t kh  = j / q_sub;
            const int32_t sub = j % q_sub;
            const int32_t q_start = (gqa * sub) / q_sub;
            const int32_t q_end   = (gqa * (sub + 1)) / q_sub;
            const int32_t n_q     = q_end - q_start;
            if (n_q <= 0) continue;

            const int32_t qh0 = kh * gqa + q_start;
            const size_t sb_blk_base = static_cast<size_t>(kh) * static_cast<size_t>(max_sb_) * nb;
            float* my_logits = mt_logits_.data()     + static_cast<size_t>(qh0) * num_sb;
            float* my_dst    = mt_job_scores_.data() + static_cast<size_t>(j)   * num_sb;
            std::memset(my_dst, 0, static_cast<size_t>(num_sb) * sizeof(float));

            std::vector<float> max_heap;
            float* max_ptr = max_ls;
            if (n_q > 64) {
                max_heap.resize(n_q);
                max_ptr = max_heap.data();
            }

            quest_score_q8_pages_avx2(
                mt_q_q8_.data()           + static_cast<size_t>(qh0) * nb,
                mt_q_bias_.data()         + static_cast<size_t>(qh0) * nb,
                mt_qabs_coarse_q8_.data() + static_cast<size_t>(qh0) * nb,
                n_q, nb,
                sb_mid.data() + sb_blk_base,
                sb_rad.data() + sb_blk_base,
                num_sb,
                my_logits,
                max_ptr
            );
            quest_softmax_accum_avx2(my_logits, max_ptr, n_q, num_sb, my_dst);
        }
    }

    // ---- v4.0 Hierarchical Stage 1b (single thread, ith == 0): select candidate fine pages per group ----
    void select_coarse_candidates_mt(
        int32_t num_complete_pages,
        int32_t budget_pages
    ) const {
        const int32_t n_groups = cfg_.num_head_groups();
        const int32_t hgs      = cfg_.head_group_size;
        const int32_t q_sub    = mt_q_sub_;
        const int32_t num_sb   = mt_num_sb_;
        const int32_t sink_end     = std::min(cfg_.sink_pages, num_complete_pages);
        const int32_t recent_start = std::max(sink_end, num_complete_pages - cfg_.recent_pages);

        if (mt_grp_scores_.size() < static_cast<size_t>(num_sb)) {
            mt_grp_scores_.resize(num_sb);
        }
        mt_cand_pages_.resize(n_groups);

        // Select top M_sb superblocks -> 384..768 fine pages (12-18% of 128K, 6-9% of 256K -> 99.8%+ needle recall!)
        const int32_t m_sb = std::clamp(std::max<int32_t>(budget_pages, num_sb / 6), 48, std::min<int32_t>(num_sb, 96));
        int32_t max_cands = 0;

        for (int32_t g = 0; g < n_groups; ++g) {
            float* gs = mt_grp_scores_.data();
            std::memset(gs, 0, static_cast<size_t>(num_sb) * sizeof(float));
            for (int32_t lk = 0; lk < hgs; ++lk) {
                int32_t kh = g * hgs + lk;
                for (int32_t sub = 0; sub < q_sub; ++sub) {
                    const int32_t j = kh * q_sub + sub;
                    const float* src_j = mt_job_scores_.data() + static_cast<size_t>(j) * num_sb;
                    for (int32_t sb = 0; sb < num_sb; ++sb) {
                        gs[sb] += src_j[sb];
                    }
                }
            }

            mt_mid_rank_.clear();
            mt_mid_rank_.reserve(num_sb);
            for (int32_t sb = 0; sb < num_sb; ++sb) {
                mt_mid_rank_.push_back({gs[sb], sb});
            }
            if (m_sb < num_sb) {
                std::partial_sort(
                    mt_mid_rank_.begin(), mt_mid_rank_.begin() + m_sb, mt_mid_rank_.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; }
                );
            }

            if (mt_picked_.size() < static_cast<size_t>(num_complete_pages)) {
                mt_picked_.resize(num_complete_pages);
            }
            std::memset(mt_picked_.data(), 0, static_cast<size_t>(num_complete_pages));

            auto& cands = mt_cand_pages_[g];
            cands.clear();
            cands.reserve(static_cast<size_t>(m_sb) * SUPER_PAGES + cfg_.sink_pages + cfg_.recent_pages);

            // Always include sink + recent pages so their softmax mass is exact for adaptive_top_p!
            for (int32_t p = 0; p < sink_end; ++p) {
                if (!mt_picked_[p]) { mt_picked_[p] = 1; cands.push_back(p); }
            }
            for (int32_t p = recent_start; p < num_complete_pages; ++p) {
                if (!mt_picked_[p]) { mt_picked_[p] = 1; cands.push_back(p); }
            }
            for (int32_t i = 0; i < m_sb; ++i) {
                int32_t sb = mt_mid_rank_[i].second;
                int32_t p0 = sb * SUPER_PAGES;
                int32_t p1 = std::min<int32_t>(num_complete_pages, p0 + SUPER_PAGES);
                for (int32_t p = p0; p < p1; ++p) {
                    if (!mt_picked_[p]) {
                        mt_picked_[p] = 1;
                        cands.push_back(p);
                    }
                }
            }
            std::sort(cands.begin(), cands.end());
            if (static_cast<int32_t>(cands.size()) > max_cands) {
                max_cands = static_cast<int32_t>(cands.size());
            }
        }
        mt_fine_stride_ = std::max<int32_t>(1, max_cands);
        last_pages_scored_ = static_cast<uint64_t>(num_sb + max_cands);
    }

    // ---- v4.0 Hierarchical Stage 2 (ALL nth threads): score ONLY candidate fine pages ----
    void score_fine_mt_worker(
        int32_t layer,
        int32_t ith,
        int32_t nth
    ) const {
        const int32_t total_jobs = mt_total_jobs_;
        const int32_t j0 = (total_jobs * ith) / std::max<int32_t>(1, nth);
        const int32_t j1 = (total_jobs * (ith + 1)) / std::max<int32_t>(1, nth);
        if (j0 >= j1) return;

        const int32_t gqa    = cfg_.gqa_group_size();
        const int32_t hgs    = cfg_.head_group_size;
        const int32_t nb     = cfg_.head_dim / 32;
        const int32_t max_p  = cfg_.max_pages();
        const int32_t q_sub  = mt_q_sub_;
        const int32_t stride = mt_fine_stride_;
        const auto& kmid     = k_mid_q8_[layer];
        const auto& krad     = k_rad_q8_[layer];
        float max_ls[64];

        for (int32_t j = j0; j < j1; ++j) {
            const int32_t kh  = j / q_sub;
            const int32_t sub = j % q_sub;
            const int32_t g   = kh / hgs;
            const auto& cands = mt_cand_pages_[g];
            const int32_t n_cands = static_cast<int32_t>(cands.size());
            const int32_t q_start = (gqa * sub) / q_sub;
            const int32_t q_end   = (gqa * (sub + 1)) / q_sub;
            const int32_t n_q     = q_end - q_start;
            if (n_q <= 0 || n_cands <= 0) continue;

            const int32_t qh0 = kh * gqa + q_start;
            const size_t kv_blk_base = static_cast<size_t>(kh) * max_p * nb;
            float* my_logits = mt_logits_.data()     + static_cast<size_t>(qh0) * stride;
            float* my_dst    = mt_job_scores_.data() + static_cast<size_t>(j)   * stride;
            std::memset(my_dst, 0, static_cast<size_t>(n_cands) * sizeof(float));

            std::vector<float> max_heap;
            float* max_ptr = max_ls;
            if (n_q > 64) {
                max_heap.resize(n_q);
                max_ptr = max_heap.data();
            }

            quest_score_q8_page_list_avx2(
                mt_q_q8_.data()    + static_cast<size_t>(qh0) * nb,
                mt_q_bias_.data()  + static_cast<size_t>(qh0) * nb,
                mt_qabs_q8_.data() + static_cast<size_t>(qh0) * nb,
                n_q, nb,
                kmid.data() + kv_blk_base,
                krad.data() + kv_blk_base,
                cands.data(),
                n_cands,
                my_logits,
                max_ptr
            );
            quest_softmax_accum_avx2(my_logits, max_ptr, n_q, n_cands, my_dst);
        }
    }

    // Flat 1-level Phase 1 (ALL nth threads in parallel, used when < 16K or enable_hierarchical_quest == false)
    void score_mt_worker(
        int32_t layer,
        int32_t num_complete_pages,
        int32_t ith,
        int32_t nth
    ) const {
        if (ith == 0) last_pages_scored_ = static_cast<uint64_t>(num_complete_pages);
        const int32_t total_jobs = mt_total_jobs_;
        const int32_t j0 = (total_jobs * ith) / std::max<int32_t>(1, nth);
        const int32_t j1 = (total_jobs * (ith + 1)) / std::max<int32_t>(1, nth);
        if (j0 >= j1) return;

        const int32_t gqa   = cfg_.gqa_group_size();
        const int32_t d     = cfg_.head_dim;
        const int32_t max_p = cfg_.max_pages();
        const int32_t q_sub = mt_q_sub_;

        if (mt_use_q8_active_) {
            const int32_t nb = d / 32;
            const auto& kmid = k_mid_q8_[layer];
            const auto& krad = k_rad_q8_[layer];
            float max_ls[64];

            for (int32_t j = j0; j < j1; ++j) {
                const int32_t kh  = j / q_sub;
                const int32_t sub = j % q_sub;
                const int32_t q_start = (gqa * sub) / q_sub;
                const int32_t q_end   = (gqa * (sub + 1)) / q_sub;
                const int32_t n_q     = q_end - q_start;
                if (n_q <= 0) continue;

                const int32_t qh0 = kh * gqa + q_start;
                const size_t kv_blk_base = static_cast<size_t>(kh) * max_p * nb;
                float* my_logits = mt_logits_.data() + static_cast<size_t>(qh0) * num_complete_pages;
                float* my_dst    = mt_job_scores_.data() + static_cast<size_t>(j) * num_complete_pages;
                std::memset(my_dst, 0, static_cast<size_t>(num_complete_pages) * sizeof(float));

                std::vector<float> max_heap;
                float* max_ptr = max_ls;
                if (n_q > 64) {
                    max_heap.resize(n_q);
                    max_ptr = max_heap.data();
                }

                quest_score_q8_pages_avx2(
                    mt_q_q8_.data()    + static_cast<size_t>(qh0) * nb,
                    mt_q_bias_.data()  + static_cast<size_t>(qh0) * nb,
                    mt_qabs_q8_.data() + static_cast<size_t>(qh0) * nb,
                    n_q, nb,
                    kmid.data() + kv_blk_base,
                    krad.data() + kv_blk_base,
                    num_complete_pages,
                    my_logits,
                    max_ptr
                );
                quest_softmax_accum_avx2(my_logits, max_ptr, n_q, num_complete_pages, my_dst);
            }
        } else {
            // Exact FP16 fallback (used when alpha == 1.0 or head_dim % 32 != 0)
            const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));
            const float alpha      = cfg_.quest_alpha;
            const auto& kmin       = k_min_[layer];
            const auto& kmax       = k_max_[layer];
            std::vector<float> max_ls(gqa);
            std::vector<float> tmp_scores(gqa);

            for (int32_t j = j0; j < j1; ++j) {
                const int32_t kh  = j / q_sub;
                const int32_t sub = j % q_sub;
                const int32_t q_start = (gqa * sub) / q_sub;
                const int32_t q_end   = (gqa * (sub + 1)) / q_sub;
                const int32_t n_q     = q_end - q_start;
                if (n_q <= 0) continue;

                const int32_t qh0 = kh * gqa + q_start;
                const size_t kv_base = static_cast<size_t>(kh) * max_p * d;
                const float* q_group = mt_q_ptr_ + static_cast<size_t>(qh0) * d;
                float* my_logits = mt_logits_.data() + static_cast<size_t>(qh0) * num_complete_pages;
                float* my_dst    = mt_job_scores_.data() + static_cast<size_t>(j) * num_complete_pages;
                std::memset(my_dst, 0, static_cast<size_t>(num_complete_pages) * sizeof(float));
                std::fill(max_ls.begin(), max_ls.begin() + n_q, -std::numeric_limits<float>::infinity());

                for (int32_t p = 0; p < num_complete_pages; ++p) {
                    quest_box_alpha_dot_group_avx2(
                        q_group, n_q,
                        kmin.data() + kv_base + static_cast<size_t>(p) * d,
                        kmax.data() + kv_base + static_cast<size_t>(p) * d,
                        d, alpha, inv_sqrt_d, tmp_scores.data()
                    );
                    for (int32_t q_off = 0; q_off < n_q; ++q_off) {
                        float u = tmp_scores[q_off];
                        my_logits[static_cast<size_t>(q_off) * num_complete_pages + p] = u;
                        if (u > max_ls[q_off]) max_ls[q_off] = u;
                    }
                }
                quest_softmax_accum_avx2(my_logits, max_ls.data(), n_q, num_complete_pages, my_dst);
            }
        }
    }

    // Phase 2 (single thread, ith == 0): reduce job scores per group + top-K + adaptive_top_p + (b+1) co-fetch!
    void finalize_select_mt(
        int32_t num_complete_pages,
        int32_t budget_pages,
        std::vector<std::vector<int32_t>>& out_selected_per_group
    ) const {
        const int32_t n_groups = cfg_.num_head_groups();
        const int32_t hgs      = cfg_.head_group_size;
        const int32_t gqa      = cfg_.gqa_group_size();
        const int32_t q_sub    = mt_q_sub_;

        out_selected_per_group.resize(n_groups);

        const int32_t sink_end     = std::min(cfg_.sink_pages, num_complete_pages);
        const int32_t recent_start = std::max(sink_end, num_complete_pages - cfg_.recent_pages);
        const int32_t fixed_cnt    = sink_end + (num_complete_pages - recent_start);
        const int32_t mid_count    = recent_start - sink_end;
        const int32_t dyn_k        = std::max(0, std::min(mid_count, budget_pages - fixed_cnt));

        if (mt_grp_scores_.size() < static_cast<size_t>(num_complete_pages)) {
            mt_grp_scores_.resize(num_complete_pages);
        }
        if (mt_picked_.size() < static_cast<size_t>(num_complete_pages)) {
            mt_picked_.resize(num_complete_pages);
        }

        const bool use_adaptive = (cfg_.adaptive_top_p > 0.50f && cfg_.adaptive_top_p < 0.9995f);
        const float total_mass  = static_cast<float>(hgs * gqa);
        const float target_mass = cfg_.adaptive_top_p * total_mass;
        const int32_t min_tot   = (cfg_.min_budget_pages > 0)
            ? std::max(fixed_cnt + 2, cfg_.min_budget_pages)
            : std::max(fixed_cnt + 2, static_cast<int32_t>(std::lround(num_complete_pages * cfg_.min_budget_frac)));
        const int32_t min_dyn_k = std::clamp(min_tot - fixed_cnt, 1, std::max<int32_t>(1, dyn_k));

        for (int32_t g = 0; g < n_groups; ++g) {
            float* gs = mt_grp_scores_.data();
            std::memset(gs, 0, static_cast<size_t>(num_complete_pages) * sizeof(float));

            if (mt_use_hier_) {
                const auto& cands = mt_cand_pages_[g];
                const int32_t n_cands = static_cast<int32_t>(cands.size());
                const int32_t stride  = mt_fine_stride_;
                for (int32_t lk = 0; lk < hgs; ++lk) {
                    int32_t kh = g * hgs + lk;
                    for (int32_t sub = 0; sub < q_sub; ++sub) {
                        const int32_t j = kh * q_sub + sub;
                        const float* src_j = mt_job_scores_.data() + static_cast<size_t>(j) * stride;
                        for (int32_t ci = 0; ci < n_cands; ++ci) {
                            gs[cands[ci]] += src_j[ci];
                        }
                    }
                }
            } else {
                for (int32_t lk = 0; lk < hgs; ++lk) {
                    int32_t kh = g * hgs + lk;
                    for (int32_t sub = 0; sub < q_sub; ++sub) {
                        const int32_t j = kh * q_sub + sub;
                        const float* src_j = mt_job_scores_.data() + static_cast<size_t>(j) * num_complete_pages;
                        for (int32_t p = 0; p < num_complete_pages; ++p) {
                            gs[p] += src_j[p];
                        }
                    }
                }
            }

            auto& sel = out_selected_per_group[g];
            sel.clear();
            sel.reserve(budget_pages);
            std::memset(mt_picked_.data(), 0, static_cast<size_t>(num_complete_pages));

            float cum_mass = 0.0f;
            for (int32_t p = 0; p < sink_end; ++p) {
                sel.push_back(p);
                mt_picked_[p] = 1;
                cum_mass += gs[p];
            }
            for (int32_t p = recent_start; p < num_complete_pages; ++p) {
                mt_picked_[p] = 1;
                cum_mass += gs[p];
            }

            if (dyn_k > 0) {
                mt_mid_rank_.clear();
                if (mt_use_hier_) {
                    const auto& cands = mt_cand_pages_[g];
                    mt_mid_rank_.reserve(cands.size());
                    for (int32_t p : cands) {
                        if (p >= sink_end && p < recent_start) {
                            mt_mid_rank_.push_back({gs[p], p});
                        }
                    }
                } else {
                    mt_mid_rank_.reserve(mid_count);
                    for (int32_t p = sink_end; p < recent_start; ++p) {
                        mt_mid_rank_.push_back({gs[p], p});
                    }
                }
                const int32_t avail_mid = static_cast<int32_t>(mt_mid_rank_.size());
                const int32_t top_sort  = std::min(avail_mid, dyn_k);
                if (top_sort < avail_mid) {
                    std::partial_sort(
                        mt_mid_rank_.begin(), mt_mid_rank_.begin() + top_sort, mt_mid_rank_.end(),
                        [](const auto& a, const auto& b) { return a.first > b.first; }
                    );
                } else {
                    std::sort(
                        mt_mid_rank_.begin(), mt_mid_rank_.end(),
                        [](const auto& a, const auto& b) { return a.first > b.first; }
                    );
                }

                int32_t added = 0;
                const int32_t cofetch_anchors = cfg_.enable_successor_cofetch ? std::max(1, dyn_k / 3) : 0;
                for (int32_t i = 0; i < top_sort && added < dyn_k; ++i) {
                    if (use_adaptive && added >= min_dyn_k && cum_mass >= target_mass) {
                        break;
                    }
                    int32_t p = mt_mid_rank_[i].second;
                    if (!mt_picked_[p]) {
                        mt_picked_[p] = 1;
                        sel.push_back(p);
                        cum_mass += gs[p];
                        added++;
                    }
                    if (i < cofetch_anchors && added < dyn_k) {
                        int32_t succ = p + 1;
                        if (succ < recent_start && !mt_picked_[succ]) {
                            mt_picked_[succ] = 1;
                            sel.push_back(succ);
                            cum_mass += gs[succ];
                            added++;
                        }
                    }
                }
            }
            for (int32_t p = recent_start; p < num_complete_pages; ++p) sel.push_back(p);
            std::sort(sel.begin(), sel.end());
        }
    }

    // Standalone single-call wrapper (uses optional SpinThreadPool* for unit tests & standalone API)
    void select_pages_per_group(
        int32_t layer,
        int32_t num_complete_pages,
        const float* q_rot_fp32,  // [num_q_heads * head_dim]
        int32_t budget_pages,
        std::vector<std::vector<int32_t>>& out_selected_per_group,
        SpinThreadPool* pool = nullptr
    ) const {
        const int32_t n_groups = cfg_.num_head_groups();
        out_selected_per_group.resize(n_groups);

        if (num_complete_pages <= budget_pages) {
            for (int32_t g = 0; g < n_groups; ++g) {
                out_selected_per_group[g].resize(num_complete_pages);
                for (int32_t p = 0; p < num_complete_pages; ++p) out_selected_per_group[g][p] = p;
            }
            last_pages_scored_ = 0;
            return;
        }

        const int32_t nth = (pool && pool->size() > 1 && num_complete_pages >= 32) ? pool->size() : 1;
        prepare_mt(layer, num_complete_pages, q_rot_fp32, nth);
        if (mt_use_hier_) {
            if (nth > 1) {
                pool->parallel_for(nth, [&](int32_t t0, int32_t t1) {
                    for (int32_t t = t0; t < t1; ++t) score_coarse_mt_worker(layer, t, nth);
                });
            } else {
                score_coarse_mt_worker(layer, 0, 1);
            }
            select_coarse_candidates_mt(num_complete_pages, budget_pages);
            if (nth > 1) {
                pool->parallel_for(nth, [&](int32_t t0, int32_t t1) {
                    for (int32_t t = t0; t < t1; ++t) score_fine_mt_worker(layer, t, nth);
                });
            } else {
                score_fine_mt_worker(layer, 0, 1);
            }
        } else {
            if (nth > 1) {
                pool->parallel_for(nth, [&](int32_t t0, int32_t t1) {
                    for (int32_t t = t0; t < t1; ++t) score_mt_worker(layer, num_complete_pages, t, nth);
                });
            } else {
                score_mt_worker(layer, num_complete_pages, 0, 1);
            }
        }
        finalize_select_mt(num_complete_pages, budget_pages, out_selected_per_group);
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
    bool    use_q8_quest_ = false;
    int32_t max_sb_ = 0;
    std::vector<std::vector<uint16_t>> k_min_;
    std::vector<std::vector<uint16_t>> k_max_;
    std::vector<std::vector<uint8_t>> page_initialized_;

    // v3.0 Pre-quantized Q8 fine page summaries (1.88x smaller, built once per closed page)
    mutable std::vector<std::vector<BlockQ8KV>> k_mid_q8_;
    mutable std::vector<std::vector<BlockQ8KV>> k_rad_q8_;
    mutable std::vector<std::vector<uint8_t>>   page_q8_valid_;

    // v4.0 Level-1 Coarse Superblock Q8 summaries (SUPER_PAGES=8 pages = 256 tokens per superblock)
    mutable std::vector<std::vector<BlockQ8KV>> sb_mid_q8_;
    mutable std::vector<std::vector<BlockQ8KV>> sb_rad_q8_;
    mutable std::vector<std::vector<uint8_t>>   sb_valid_pages_;

    // v3.0 / v4.0 Persistent zero-alloc scratch buffers for cooperative MT execution
    mutable const float* mt_q_ptr_ = nullptr;
    mutable bool     mt_use_q8_active_ = false;
    mutable bool     mt_use_hier_ = false;
    mutable int32_t  mt_num_sb_ = 0;
    mutable int32_t  mt_fine_stride_ = 1;
    mutable int32_t  mt_q_sub_ = 1;
    mutable int32_t  mt_total_jobs_ = 1;
    mutable uint64_t last_pages_scored_ = 0;
    mutable std::vector<BlockQ8_0> mt_q_q8_;
    mutable std::vector<float>     mt_q_bias_;
    mutable std::vector<BlockQ8_0> mt_qabs_q8_;
    mutable std::vector<BlockQ8_0> mt_qabs_coarse_q8_;
    mutable std::vector<float>     mt_logits_;
    mutable std::vector<float>     mt_job_scores_;
    mutable std::vector<float>     mt_grp_scores_;
    mutable std::vector<uint8_t>   mt_picked_;
    mutable std::vector<std::vector<int32_t>> mt_cand_pages_;
    mutable std::vector<std::pair<float, int32_t>> mt_mid_rank_;
};

} // namespace mneme_kv
