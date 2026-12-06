#pragma once
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#include "mneme_kv/types.hpp"

namespace mneme_kv {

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
    const std::function<void(int32_t, int32_t)>* cur_fn_ = nullptr;
};

// IEEE-754 fp32 <-> fp16 conversions (F16C AVX2 accelerated with exact scalar fallback)
uint16_t fp32_to_fp16_scalar(float f);
float fp16_to_fp32_scalar(uint16_t h);
void fp32_to_fp16_vec(const float* src, uint16_t* dst, int32_t n);
void fp16_to_fp32_vec(const uint16_t* src, float* dst, int32_t n);

// Quantization helpers for zero-training Speculative_Q (Q4_0 / Q8_0)
void quantize_row_q8_0(const float* src, BlockQ8_0* dst, int32_t cols);
void quantize_matrix_q4_0(const float* src, BlockQ4_0* dst, int32_t rows, int32_t cols);
void quantize_matrix_q8_0(const float* src, BlockQ8_0* dst, int32_t rows, int32_t cols);

// RMSNorm: out[i] = x[i] * rsqrt(mean(x^2) + eps) * weight[i] (if weight == nullptr, weight=1)
void rms_norm_avx2(const float* x, const float* weight, float eps, float* out, int32_t n);

// Apply NeoX/Qwen/Llama half-split RoPE in-place to q [num_heads * head_dim] at token `pos`
void apply_rope_inplace(float* q, int32_t num_heads, int32_t head_dim, int32_t pos, float rope_theta);

// Multi-threaded AVX2 MatVec for SpecQ_Q4_Mid / SpecQ_Q8_Mid / fp32
void matvec_specq(
    SpinThreadPool& pool,
    const float* x_norm,        // [in_dim]
    const void* w_data,         // BlockQ4_0*, BlockQ8_0*, or float*
    int32_t wq_type,            // mneme_kv_wq_type_t
    const float* bias,          // [out_dim] or nullptr
    float* out,                 // [out_dim]
    int32_t out_dim,
    int32_t in_dim
);

// Quest bounding-box dot product: sum_d max(q[d] * k_min[d], q[d] * k_max[d])
float quest_box_upper_dot_avx2(
    const float* q_fp32,
    const uint16_t* k_min_fp16,
    const uint16_t* k_max_fp16,
    int32_t head_dim
);

// Exact AVX2 online-softmax GQA sparse attention over a list of non-contiguous KV pages!
// Each page pointer points to a coalesced chunk of layout:
//   [2 (0=K, 1=V)][head_group_size][page_tokens][head_dim] uint16_t (fp16)
// Computes output for ALL `gqa_group_size` Q-heads belonging to KV-head `local_kv_in_group`.
struct PageSpan {
    const uint16_t* chunk_base; // base of coalesced chunk [2][head_group_size][page_tokens][head_dim]
    int32_t valid_tokens;       // page_tokens for full pages, <= page_tokens for partial tail page
};

void sparse_gqa_attend_q_head_avx2(
    const float* q_ptr_fp32,    // [head_dim]
    int32_t local_kv_idx,       // index within coalesced head_group [0..head_group_size-1]
    int32_t head_group_size,
    int32_t page_tokens,
    int32_t head_dim,
    const PageSpan* pages,
    int32_t num_pages,
    float* out_ptr_fp32         // [head_dim]
);

// Extended online-softmax GQA kernel with custom kq_scale + optional contiguous intra-batch causal slice.
// batch_k16 / batch_v16 layout: [intra_tokens][num_kv_heads][head_dim] uint16_t (fp16)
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

} // namespace mneme_kv
