/*
 * mneme_kv.h — Pure C99 ABI for mneme-kv
 * Zero-training Sparse KV-Cache Engine for CPU + RAM + NVMe SSD
 *   - Pure-RAM Sparse KV mode (8x-21x faster AVX2 attention at B=10-12.5%)
 *   - Hybrid 15-20% RAM + 80-85% NVMe mode (94-97% pure-RAM speed via SpecQ_Q4_Mid + OVERLAPPED I/O)
 */
#ifndef MNEME_KV_H
#define MNEME_KV_H

#include <stddef.h>
#include <stdint.h>

#if defined(MNEME_KV_STATIC)
  #define MNEME_KV_API
#elif defined(_WIN32)
  #ifdef MNEME_KV_BUILDING_DLL
    #define MNEME_KV_API __declspec(dllexport)
  #else
    #define MNEME_KV_API __declspec(dllimport)
  #endif
#else
  #define MNEME_KV_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mneme_kv_handle mneme_kv_handle_t;

typedef enum mneme_kv_wq_type {
    MNEME_KV_WQ_FP32 = 0,
    MNEME_KV_WQ_Q4_0 = 1,  /* group-32 packed 4-bit (20B/block: fp32 scale + 16B nibbles) */
    MNEME_KV_WQ_Q8_0 = 2   /* group-32 8-bit (36B/block: fp32 scale + 32B int8) */
} mneme_kv_wq_type_t;

typedef enum mneme_kv_eviction_mode {
    MNEME_KV_EVICT_AUTO    = 0, /* LRU when ram_cap >= 1.25 * budget_pages, else S3-FIFO */
    MNEME_KV_EVICT_LRU     = 1,
    MNEME_KV_EVICT_S3FIFO  = 2
} mneme_kv_eviction_mode_t;

typedef struct mneme_kv_config {
    int32_t num_layers;         /* e.g. 28 (Qwen2.5-7B), 24 (Qwen1.5-MoE) */
    int32_t num_q_heads;        /* e.g. 28 */
    int32_t num_kv_heads;       /* e.g. 4 (GQA) or 16 (MHA) */
    int32_t head_dim;           /* e.g. 128 */
    int32_t page_tokens;        /* default 32 tokens/page */
    int32_t max_seq_len;        /* max context tokens, e.g. 131072 */
    int32_t head_group_size;    /* KV heads coalesced per NVMe page (default 4 -> 64 KiB @ 32 tok, d=128 fp16) */

    float   attn_budget_frac;   /* active sparse attention fraction B, e.g. 0.125 (12.5%) or 0.10 (10%) */
    int32_t sink_pages;         /* pinned initial pages (default 2 = 64 tokens) */
    int32_t recent_pages;       /* pinned recent window pages (default 4 = 128 tokens) */

    float   ram_fraction;       /* 1.0 = Pure-RAM Sparse KV (no SSD); 0.15..0.25 = Hybrid RAM+NVMe (default 0.20) */
    int32_t eviction_mode;      /* mneme_kv_eviction_mode_t (default AUTO) */
    int32_t num_threads;        /* CPU AVX2 threads for SpecQ + sparse attention (0 = auto physical cores) */
    float   rope_theta;         /* RoPE base frequency, e.g. 1000000.0f for Qwen2.5 */

    const char* nvme_slab_path; /* path on NVMe SSD for hybrid mode; NULL or "" if ram_fraction >= 1.0 */
} mneme_kv_config_t;

typedef struct mneme_kv_stats {
    uint64_t total_page_requests;
    uint64_t ram_hits;
    uint64_t async_prefetch_hits;
    uint64_t sync_ssd_reads;
    uint64_t total_ssd_reads;
    uint64_t total_ssd_writes;
    uint64_t ssd_bytes_read;
    uint64_t ssd_bytes_written;
    double   total_specq_ms;
    double   total_attend_ms;
    double   total_io_wait_ms;
    int32_t  active_eviction_policy; /* 1=LRU, 2=S3-FIFO */
} mneme_kv_stats_t;

/* Populate config with proven Pareto defaults (B=12.5%, R=20% RAM / 80% NVMe, 64 KiB coalesced, AUTO LRU/S3-FIFO) */
MNEME_KV_API void mneme_kv_default_config(mneme_kv_config_t* cfg);

/* Create / destroy engine */
MNEME_KV_API mneme_kv_handle_t* mneme_kv_create(const mneme_kv_config_t* cfg);
MNEME_KV_API void mneme_kv_destroy(mneme_kv_handle_t* h);

/* Reset sequence state to length 0 (reuses allocated RAM & NVMe slab without reallocating) */
MNEME_KV_API void mneme_kv_reset(mneme_kv_handle_t* h);

/* Truncate all layers back to `new_seq_len` tokens (for multi-turn prefix reuse & speculative rollback). Returns 0 on success. */
MNEME_KV_API int mneme_kv_truncate(mneme_kv_handle_t* h, int32_t new_seq_len);

/*
 * Combined causal append + GQA attention step for `n_tokens` starting at `pos0` (prefill or decode).
 * Automatically truncates `layer` back to `pos0` if `seq_len[layer] > pos0`.
 * Attends 100% densely while `pos0 + n_tokens <= dense_threshold` (e.g. 2048), else sparse Quest top-B.
 *   q_rot_fp32: [n_tokens][num_q_heads * head_dim]
 *   k_rot_fp32: [n_tokens][num_kv_heads * head_dim]
 *   v_fp32:     [n_tokens][num_kv_heads * head_dim]
 *   out_fp32:   [n_tokens][num_q_heads * head_dim]
 *   kq_scale:   attention logit scale (<= 0 uses 1/sqrt(head_dim))
 */
MNEME_KV_API int mneme_kv_step_batch_fp32(
    mneme_kv_handle_t* h,
    int32_t layer,
    int32_t pos0,
    int32_t n_tokens,
    const float* q_rot_fp32,
    const float* k_rot_fp32,
    const float* v_fp32,
    float* out_fp32,
    float kq_scale,
    int32_t dense_threshold
);

/*
 * Append 1 token's post-RoPE K and V to layer L.
 * k_fp16 / v_fp16: [num_kv_heads * head_dim] IEEE-754 binary16 (uint16_t).
 * Automatically updates Quest min/max bounding box and flushes cold pages to NVMe when RAM tier is full.
 * Returns 0 on success, non-zero on error.
 */
MNEME_KV_API int mneme_kv_append_token_fp16(
    mneme_kv_handle_t* h,
    int32_t layer,
    const uint16_t* k_fp16,
    const uint16_t* v_fp16
);

/* Convenience fp32 overload (converts to fp16 internally with F16C/AVX2) */
MNEME_KV_API int mneme_kv_append_token_fp32(
    mneme_kv_handle_t* h,
    int32_t layer,
    const float* k_fp32,
    const float* v_fp32
);

/*
 * Mid-layer Speculative Prefetch for layer (layer + 1):
 * Call right AFTER layer L's attention output residual add (h_mid), BEFORE layer L's FFN/MoE!
 *   - Applies RMSNorm(h_mid, rms_w_next, rms_eps) -> Q4_0/Q8_0/fp32 W_Q^{(L+1)} -> RoPE(pos)
 *   - Scores Quest min/max bounding boxes for layer (layer + 1)
 *   - Submits non-blocking OVERLAPPED NVMe reads to dedicated I/O worker thread (~1 us submit!)
 * Returns number of NVMe chunks queued (>= 0), or negative on error.
 */
MNEME_KV_API int mneme_kv_prefetch_next_mid(
    mneme_kv_handle_t* h,
    int32_t current_layer,
    const float* h_mid_fp32,        /* [hidden_size = num_q_heads * head_dim] */
    int32_t pos,                    /* RoPE token position */
    const float* rms_w_next,        /* [hidden_size] RMSNorm weight of layer+1 (NULL to skip RMSNorm if pre-normed) */
    float rms_eps,                  /* e.g. 1e-6f */
    const void* wq_next_data,       /* packed Q4_0 / Q8_0 / fp32 [hidden_size x hidden_size] */
    int32_t wq_type,                /* mneme_kv_wq_type_t */
    const float* wq_next_bias       /* [hidden_size] optional bias (NULL if none) */
);

/*
 * Direct prefetch when caller already computed speculative post-RoPE q_hat_{L+1} [num_q_heads * head_dim].
 */
MNEME_KV_API int mneme_kv_prefetch_next_from_q(
    mneme_kv_handle_t* h,
    int32_t next_layer,
    const float* q_hat_rot_fp32
);

/*
 * Sparse (or Dense if seq_len <= budget) GQA Attention for `layer`:
 *   - If async prefetch was submitted for `layer`, waits on dedicated I/O thread (0 ms if overlapped!)
 *     and directly uses prefetched top-B pages (Mode A: proven +0.014..+0.050 dPPL, 100% NIAH!).
 *   - Otherwise scores Quest boxes synchronously with q_rot_fp32 (exact Quest_0NN_Sync).
 *   - Computes exact AVX2 sparse attention over selected pages (sink + recent + top-B + partial tail page)
 *     and writes [num_q_heads * head_dim] float32 result to out_fp32.
 * Returns 0 on success.
 */
MNEME_KV_API int mneme_kv_attend_layer(
    mneme_kv_handle_t* h,
    int32_t layer,
    const float* q_rot_fp32,        /* [num_q_heads * head_dim] post-RoPE query */
    float* out_fp32,                /* [num_q_heads * head_dim] output */
    int32_t dense_override          /* 0 = normal sparse top-B; 1 = exact 100% dense (for testing/short ctx) */
);

/* Query runtime counters & current sequence length */
MNEME_KV_API void mneme_kv_get_stats(const mneme_kv_handle_t* h, mneme_kv_stats_t* out_stats);
MNEME_KV_API void mneme_kv_reset_stats(mneme_kv_handle_t* h);
MNEME_KV_API int32_t mneme_kv_seq_len(const mneme_kv_handle_t* h, int32_t layer);

/* Helper: quantize fp32 weight matrix [rows x cols] into packed Q4_0 / Q8_0 buffer for SpecQ */
MNEME_KV_API size_t mneme_kv_quantized_bytes(int32_t rows, int32_t cols, int32_t wq_type);
MNEME_KV_API int mneme_kv_quantize_wq(const float* src_fp32, int32_t rows, int32_t cols, int32_t wq_type, void* dst_buf);

#ifdef __cplusplus
}
#endif

#endif /* MNEME_KV_H */
