#pragma once
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#include "mnemo_kv/types.hpp"

namespace mnemo_kv {

// Low-latency persistent spin-barrier thread pool (avoids OS futex wake latency on ~100 us MatVec)
class SpinThreadPool {
public:
    explicit SpinThreadPool(int32_t num_threads);
    ~SpinThreadPool();

    SpinThreadPool(const SpinThreadPool&) = delete;
    SpinThreadPool& operator=(const SpinThreadPool&) = delete;

    int32_t size() const { return n_threads_; }
    void parallel_for(int32_t total_items, const std::function<void(int32_t start, int32_t end)>& fn);

private:
    int32_t n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> gen_{0};
    std::atomic<int32_t> done_cnt_{0};
    std::mutex wake_mtx_;
    std::condition_variable wake_cv_;
    int32_t cur_total_ = 0;
    int32_t cur_active_ = 1;
    const std::function<void(int32_t, int32_t)>* cur_fn_ = nullptr;
};

// IEEE-754 fp32 <-> fp16 conversions (F16C AVX2 accelerated with exact scalar fallback)
uint16_t fp32_to_fp16_scalar(float f);
float fp16_to_fp32_scalar(uint16_t h);
void fp32_to_fp16_vec(const float* src, uint16_t* dst, int32_t n);
void fp16_to_fp32_vec(const uint16_t* src, float* dst, int32_t n);

// Quantization helpers for zero-training Speculative_Q (Q4_0 / Q8_0) and Q8_0 KV pages
void quantize_row_q8_0(const float* src, BlockQ8_0* dst, int32_t cols);
void quantize_matrix_q4_0(const float* src, BlockQ4_0* dst, int32_t rows, int32_t cols);
void quantize_matrix_q8_0(const float* src, BlockQ8_0* dst, int32_t rows, int32_t cols);
void quantize_vec_fp16_to_q8kv(const uint16_t* src_fp16, BlockQ8KV* dst, int32_t head_dim);
void quantize_vec_fp32_to_q8kv(const float* src_fp32, BlockQ8KV* dst, int32_t head_dim);
void dequantize_vec_q8kv_to_fp16(const BlockQ8KV* src, uint16_t* dst_fp16, int32_t head_dim);
void quantize_vec_fp16_to_q4kv(const uint16_t* src_fp16, BlockQ4KV* dst, int32_t head_dim);
void quantize_vec_fp32_to_q4kv(const float* src_fp32, BlockQ4KV* dst, int32_t head_dim);

// RMSNorm: out[i] = x[i] * rsqrt(mean(x^2) + eps) * weight[i] (if weight == nullptr, weight=1)
void rms_norm_avx2(const float* x, const float* weight, float eps, float* out, int32_t n);

// Apply NeoX/Qwen/Llama half-split RoPE in-place to q [num_heads * head_dim] at token `pos`
void apply_rope_inplace(float* q, int32_t num_heads, int32_t head_dim, int32_t pos, float rope_theta);

// Multi-threaded AVX2 MatVec for SpecQ_Q4_Mid / SpecQ_Q8_Mid / fp32
void matvec_specq(
    SpinThreadPool& pool,
    const float* x_norm,        // [in_dim]
    const void* w_data,         // BlockQ4_0*, BlockQ8_0*, or float*
    int32_t wq_type,            // mnemo_kv_wq_type_t
    const float* bias,          // [out_dim] or nullptr
    float* out,                 // [out_dim]
    int32_t out_dim,
    int32_t in_dim
);

// Classic Quest bounding-box dot product (alpha = 1.0): sum_d max(q[d] * k_min[d], q[d] * k_max[d])
float quest_box_upper_dot_avx2(
    const float* q_fp32,
    const uint16_t* k_min_fp16,
    const uint16_t* k_max_fp16,
    int32_t head_dim
);

// BasinKV alpha-weighted Quest dot product: sum_d (q[d]*mid[d] + alpha*|q[d]|*rad[d])
float quest_box_alpha_dot_avx2(
    const float* q_fp32,
    const uint16_t* k_min_fp16,
    const uint16_t* k_max_fp16,
    int32_t head_dim,
    float alpha
);

// GQA-tiled Quest scoring: loads k_min/k_max ONCE per page and scores all `n_q` query heads simultaneously!
void quest_box_alpha_dot_group_avx2(
    const float* q_group_fp32,   // [n_q][head_dim] contiguous
    int32_t n_q,
    const uint16_t* k_min_fp16,
    const uint16_t* k_max_fp16,
    int32_t head_dim,
    float alpha,
    float inv_sqrt_d,
    float* out_scores            // [n_q]
);

// v3.0 Pre-quantized Q8 Quest helpers (offset-binary zero-vpsignb 4-query INT8 dot + 8-wide AVX2 fast_exp softmax)
void quantize_row_q8_0_scaled(const float* src, BlockQ8_0* dst, int32_t cols, float scale_mul);
void quantize_row_q7_bias_scaled(const float* src, BlockQ8_0* dst, float* bias_out, int32_t cols, float scale_mul);
void quantize_row_q8_0_abs_scaled(const float* src, BlockQ8_0* dst, int32_t cols, float scale_mul);
void quantize_mid_rad_fp16_to_q8kv(
    const uint16_t* k_min_fp16,
    const uint16_t* k_max_fp16,
    BlockQ8KV* dst_mid,
    BlockQ8KV* dst_rad,
    int32_t head_dim
);

// Scores `n_q` pre-quantized Q-heads against `num_pages` pre-quantized Q8 page boxes, writing
// logits[q * num_pages + p] and row maxes max_out[q] in one cache-blocked 4-query AVX2 pass!
void quest_score_q8_pages_avx2(
    const BlockQ8_0* q_q7,       // [n_q * nb] 7-bit [-64..+64], pre-scaled by inv_sqrt_d
    const float*     q_bias,     // [n_q * nb] precomputed 128 * sum(q_q7.qs) * q_q7.scale
    const BlockQ8_0* qabs_q8,    // [n_q * nb] pre-scaled by alpha * inv_sqrt_d, all qs >= 0
    int32_t n_q,
    int32_t nb,
    const BlockQ8KV* k_mid_q8,   // [num_pages * nb]
    const BlockQ8KV* k_rad_q8,   // [num_pages * nb], all qs >= 0
    int32_t num_pages,
    float* logits_out,           // [n_q * num_pages]
    float* max_out               // [n_q]
);

// v4.0 Stage-2 Fine Scorer: scores `n_q` pre-quantized Q-heads against ONLY the `num_cands`
// candidate page IDs (`cand_pages[0..num_cands-1]`) selected by Level-1 Superblock filtering!
void quest_score_q8_page_list_avx2(
    const BlockQ8_0* q_q7,
    const float*     q_bias,
    const BlockQ8_0* qabs_q8,
    int32_t n_q,
    int32_t nb,
    const BlockQ8KV* k_mid_q8,
    const BlockQ8KV* k_rad_q8,
    const int32_t*   cand_pages, // [num_cands] page indices in [0..max_p-1]
    int32_t          num_cands,
    float* logits_out,           // [n_q * num_cands]
    float* max_out               // [n_q]
);

// v4.0 / v4.1 Fast AVX2 per-head query cosine stats (mean + min head cosine for FreeKV reuse guard, ~0.35 us)
void query_cosine_stats_avx2(
    const float* q_cur,
    const float* q_prev,
    int32_t num_q_heads,
    int32_t head_dim,
    float* out_mean_cos,
    float* out_min_cos
);

float query_cosine_similarity_avx2(
    const float* q_cur,
    const float* q_prev,
    int32_t num_q_heads,
    int32_t head_dim
);

// 8-wide AVX2 minimax polynomial softmax over `logits[n_q][num_pages]` accumulated into `dst_scores[num_pages]`
void quest_softmax_accum_avx2(
    const float* logits,         // [n_q * num_pages]
    const float* max_ls,         // [n_q]
    int32_t n_q,
    int32_t num_pages,
    float* dst_scores            // [num_pages] (added into)
);

// v4.1 In-place softmax probs + sum accumulation + per-head top-1/top-2 retrieval anchor extraction!
// Overwrites `logits_io[q * num_pages + p]` with normalized prob[q][p], adds into `dst_scores[p]`,
// and writes each head's top-2 page indices & probabilities (0 extra memory allocations!).
void quest_softmax_probs_accum_avx2(
    float* logits_io,            // [n_q * num_pages] IN: logits, OUT: normalized probabilities
    const float* max_ls,         // [n_q]
    int32_t n_q,
    int32_t num_pages,
    float* dst_scores,           // [num_pages] (added into)
    int32_t* out_top1_idx,       // [n_q] or nullptr
    float*   out_top1_prob,      // [n_q] or nullptr
    int32_t* out_top2_idx,       // [n_q] or nullptr
    float*   out_top2_prob       // [n_q] or nullptr
);

// Page descriptor for FP16 or Q8_0 coalesced KV pages
struct PageSpan {
    const void* chunk_base;     // base of coalesced chunk [2][head_group_size][page_tokens][vec_bytes]
    int32_t valid_tokens;       // page_tokens for full pages, <= page_tokens for partial tail page
};

void sparse_gqa_attend_q_head_avx2(
    const float* q_ptr_fp32,
    int32_t local_kv_idx,
    int32_t head_group_size,
    int32_t page_tokens,
    int32_t head_dim,
    const PageSpan* pages,
    int32_t num_pages,
    float* out_ptr_fp32
);

// Extended online-softmax GQA kernel with custom kq_scale + Sparse-V skip + optional intra-batch causal slice (FP16)
void sparse_gqa_attend_q_head_avx2_ex(
    const float* q_ptr_fp32,
    int32_t local_kv_idx,
    int32_t head_group_size,
    int32_t page_tokens,
    int32_t head_dim,
    float kq_scale,
    const PageSpan* pages,
    int32_t num_pages,
    const uint16_t* batch_k16,
    const uint16_t* batch_v16,
    int32_t num_kv_heads,
    int32_t kv_head_idx,
    int32_t intra_tokens,
    float* out_ptr_fp32
);

// Compact Q8_0 KV page online-softmax GQA kernel with INT8 AVX2 K-dot + Sparse-V skip!
void sparse_gqa_attend_q_head_q8_avx2_ex(
    const float* q_ptr_fp32,
    int32_t local_kv_idx,
    int32_t head_group_size,
    int32_t page_tokens,
    int32_t head_dim,
    float kq_scale,
    const PageSpan* pages,
    int32_t num_pages,
    const uint16_t* batch_k16,
    const uint16_t* batch_v16,
    int32_t num_kv_heads,
    int32_t kv_head_idx,
    int32_t intra_tokens,
    float* out_ptr_fp32
);

// v2.1 GQA + Token-Tiled Multi-Query AVX2 Attention (FP16 / Q8_0 / K8V4):
// Loads each KV token's K ONCE and dequantizes V ONCE (gated by Sparse-V skip) across up to 32
// queries sharing the same KV head (e.g., 7 Q-heads on MiniCPM5 decode or 28-32 Q-vectors on prefill),
// cutting DDR4 KV memory bandwidth by 4x-32x with 100% lossless online-softmax math!
void sparse_gqa_attend_group_avx2(
    const float* const* q_ptrs,    // [n_q] query pointers, each [head_dim]
    float* const*       o_ptrs,    // [n_q] output pointers, each [head_dim]
    const int32_t*      intra_toks,// [n_q] causal intra-batch count for each query (or nullptr if 0)
    int32_t             n_q,       // 1..32
    int32_t             kv_quant_mode, // MNEMO_KV_QUANT_FP16 / Q8_0 / K8V4
    int32_t             local_kv_idx,
    int32_t             head_group_size,
    int32_t             page_tokens,
    int32_t             head_dim,
    float               kq_scale,
    const PageSpan*     pages,
    int32_t             num_pages,
    const uint16_t*     batch_k16,
    const uint16_t*     batch_v16,
    int32_t             num_kv_heads,
    int32_t             kv_head_idx,
    const float*        sinks_q = nullptr, // v4.0 optional per-query learnable softmax sink logit [n_q]
    bool                prefill_tiles = false // v4.3: many queries share each KV block (prompt processing): blocked
                                              // intra-batch attention + register-accumulated P*V (same math, ~3x faster)
);

// v4.2 Normalized Fast Walsh-Hadamard Transform (orthogonal, self-inverse H*H = I) across `n_rows` of power-of-2 length `d` (32..512).
// Smooths channel outliers before K8V4 4-bit V quantization while preserving exact Q*K dot products and exact attention outputs.
// Safe in-place when dst == src.
void walsh_hadamard_rows_fp32(const float* src, float* dst, int32_t n_rows, int32_t d);

} // namespace mnemo_kv
