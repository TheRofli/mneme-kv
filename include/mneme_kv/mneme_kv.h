/*
 * mneme_kv.h — Pure C99 ABI for mneme-kv v2.0
 * Zero-training Sparse KV-Cache Engine for CPU + RAM + NVMe SSD
 *   - Pure-RAM Sparse KV mode (AVX2/F16C + Sparse-V skip + optional Q8_0 KV)
 *   - Hybrid 20% RAM + 80% NVMe mode (Win32 OVERLAPPED|NO_BUFFERING / POSIX Direct I/O)
 *   - Quest alpha=0.25 radius weighting + 1-hop successor (b+1) co-fetch
 *   - Mid-layer SpecQ_Q4_Mid AND exact-fallback Cross-Step Async Prefetch
 *   - Native-sparse external-index mode (e.g., Qwen4 QSA hybrid DeltaNet+GQA)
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

typedef enum mneme_kv_quant_mode {
    MNEME_KV_QUANT_FP16 = 0, /* IEEE-754 binary16 K/V pages */
    MNEME_KV_QUANT_Q8_0 = 1, /* Group-32 symmetric INT8 + FP16 scale (~1.88x smaller RAM & NVMe I/O) */
    MNEME_KV_QUANT_K8V4 = 2  /* Asymmetric K=Q8_0 (exact scoring) + V=Q4_0 (~2.29x smaller than FP16) */
} mneme_kv_quant_mode_t;

typedef struct mneme_kv_config {
    int32_t num_layers;         /* e.g. 28 (MiniCPM5/Qwen2.5), 10 (Qwen4 full-attn layers) */
    int32_t num_q_heads;        /* e.g. 16 or 28 */
    int32_t num_kv_heads;       /* e.g. 2, 4, or 8 */
    int32_t head_dim;           /* e.g. 128 or 256 (multiple of 32 for Q8_0 KV) */
    int32_t page_tokens;        /* default 32 tokens/page */
    int32_t max_seq_len;        /* max context tokens, e.g. 131072 or 262144 */
    int32_t head_group_size;    /* KV heads coalesced per NVMe page */

    float   attn_budget_frac;   /* active sparse attention fraction B, e.g. 0.125 (12.5%) */
    int32_t sink_pages;         /* pinned initial pages (default 2 = 64 tokens) */
    int32_t recent_pages;       /* pinned recent window pages (default 4 = 128 tokens) */

    float   ram_fraction;       /* 1.0 = Pure-RAM Sparse KV (no SSD); 0.15..0.25 = Hybrid RAM+NVMe (default 0.20) */
    int32_t eviction_mode;      /* mneme_kv_eviction_mode_t (default AUTO) */
    int32_t num_threads;        /* CPU AVX2 threads for SpecQ + sparse attention (0 = auto physical cores) */
    float   rope_theta;         /* RoPE base frequency, e.g. 1000000.0f */

    const char* nvme_slab_path; /* path on NVMe SSD for hybrid mode; NULL or "" if ram_fraction >= 1.0 */

    /* ---- v2.0 extensions (initialized to optimal defaults by mneme_kv_default_config) ---- */
    float   quest_alpha;                /* Quest radius weight in [0,1]; default 0.25f (1.0f = classic Quest) */
    int32_t enable_successor_cofetch;   /* 1 = co-fetch (b+1) boundary page for top picks within budget (default 1) */
    int32_t enable_cross_step_prefetch; /* 1 = auto async prefetch layer+1 after decode step (exact fallback, default 1) */
    int32_t kv_quant_mode;              /* mneme_kv_quant_mode_t: 0=FP16, 1=Q8_0, 2=K8V4 */

    /* ---- v2.1 extensions (score-adaptive layer budget / Turbo KV) ---- */
    float   adaptive_top_p;             /* 0.0 = fixed budget B; (0.5..0.999) = stop adding mid pages once Quest mass >= top_p */
    float   min_budget_frac;            /* minimum page fraction floor when adaptive_top_p > 0 (default 0.04f) */

    /* ---- v3.0 extensions (LServe-style temporal Quest page reuse across decode steps) ---- */
    int32_t step_reuse_interval;        /* 1 = re-score Quest every decode step (default); 2..16 = reuse selected pages for R steps */

    /* ---- v4.0 extensions (Sub-linear O(1) 64K-256K engine: constant cap, 2-level Superblock Quest, FreeKV cosine guard, HiSparse LRU cap) ---- */
    int32_t max_budget_pages;           /* 0 = legacy proportional budget_frac; >0 (e.g. 48..64) = constant O(1) page cap at 64K-256K */
    int32_t min_budget_pages;           /* 0 = legacy linear min_budget_frac; >0 (e.g. 10..12) = constant Streaming-layer floor under adaptive_top_p */
    int32_t max_ram_pages;              /* 0 = legacy ram_fraction*max_pages; >0 (e.g. 256) = HiSparse constant RAM LRU cap per layer/group */
    int32_t enable_hierarchical_quest;  /* 1 = 2-level 8-page Superblock coarse-to-fine Quest at >=16K (default 1); 0 = flat 1-level */
    float   reuse_cosine_thresh;        /* 0.0 = blind step_reuse; (0.5..0.99, e.g. 0.85) = FreeKV query-cosine guard forcing fresh Quest on focus shift */

    /* ---- v4.1 extensions (Per-head retrieval protection, Twilight coverage auto-expansion & UB coverage telemetry) ---- */
    float   coverage_target;            /* 0.0 = disabled; (0.5..0.995, e.g. 0.92) = target per-head Quest mass; triggers auto-expansion if under-covered */
    int32_t expand_max_pages;           /* 0 = no auto-expansion past max_budget_pages; >budget (e.g. 192..256) = dynamic expansion cap for hard retrieval queries */
    float   reuse_min_head_cosine;      /* 0.0 = auto (max(0.50, reuse_cosine_thresh - 0.20)); <0 = disable per-head min check; >0 = explicit min single-head cos */

    /* ---- v4.2 extensions (Orthogonal Walsh-Hadamard KV rotation for outlier-free K8V4 & retrieval-layer-selective expansion) ---- */
    int32_t enable_hadamard;            /* 0 = off (default); 1 = normalized FWHT on Q/K/V/Out (power-of-2 head_dim) to slash K8V4 quant KLD */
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

    /* ---- v4.1 coverage & dynamic-budget telemetry (for agent harnesses & diagnostics) ---- */
    uint64_t coverage_expansions;       /* sparse Quest steps that auto-expanded beyond budget_pages */
    uint64_t coverage_warnings;         /* sparse Quest steps where worst-head uncovered mass remained above threshold */
    double   last_uncovered_mass_mean;  /* last sparse step's mean uncovered Quest probability mass [0..1] */
    double   last_uncovered_mass_worst; /* last sparse step's worst-head uncovered Quest probability mass [0..1] */
    double   avg_selected_pages;        /* running average number of pages attended per sparse Quest step */
} mneme_kv_stats_t;

/* Populate config with v2.0 Pareto defaults (B=12.5%, R=20/80, alpha=0.25, b+1 co-fetch, cross-step async) */
MNEME_KV_API void mneme_kv_default_config(mneme_kv_config_t* cfg);

/* Create / destroy engine */
MNEME_KV_API mneme_kv_handle_t* mneme_kv_create(const mneme_kv_config_t* cfg);
MNEME_KV_API void mneme_kv_destroy(mneme_kv_handle_t* h);

/* Reset sequence state to length 0 (reuses allocated RAM & NVMe slab without reallocating) */
MNEME_KV_API void mneme_kv_reset(mneme_kv_handle_t* h);

/* Truncate all layers back to `new_seq_len` tokens (for multi-turn prefix reuse & speculative rollback). Returns 0 on success. */
MNEME_KV_API int mneme_kv_truncate(mneme_kv_handle_t* h, int32_t new_seq_len);
/* step26: persistent state. save_state allocates *out_buf (free with mneme_kv_free_buffer). Return 0 on success. */
MNEME_KV_API int mneme_kv_save_state(mneme_kv_handle_t* h, void** out_buf, size_t* out_size);
MNEME_KV_API int mneme_kv_load_state(mneme_kv_handle_t* h, const void* buf, size_t size);
MNEME_KV_API void mneme_kv_free_buffer(void* buf);

/*
 * Combined causal append + GQA attention step for `n_tokens` starting at `pos0` (prefill or decode).
 * Automatically truncates `layer` back to `pos0` if `seq_len[layer] > pos0`.
 * Attends 100% densely while `pos0 + n_tokens <= dense_threshold` (e.g. 2048), else sparse Quest top-B.
 * On decode (`n_tokens == 1`) with `enable_cross_step_prefetch`, automatically submits non-blocking async
 * NVMe prefetch for `layer + 1` before returning (overlapped with Layer L's FFN/MoE, exact Quest fallback).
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
 * Exact external-selection sparse GQA step (for native-sparse models such as Qwen4 QSA).
 * `sel_cells`: [n_tokens][n_sel_per_tok] int32 KV cell indices selected by the model's native indexer.
 * Invalid/sentinel indices (< 0 or >= pos0 + n_tokens) are ignored. Pages containing selected cells are
 * fetched from the 20/80 RAM/NVMe tier with zero extra approximation error relative to the native indexer.
 */
MNEME_KV_API int mneme_kv_step_batch_qsa_fp32(
    mneme_kv_handle_t* h,
    int32_t layer,
    int32_t pos0,
    int32_t n_tokens,
    const float* q_rot_fp32,
    const float* k_rot_fp32,
    const float* v_fp32,
    float* out_fp32,
    float kq_scale,
    int32_t dense_threshold,
    const int32_t* sel_cells,
    int32_t n_sel_per_tok
);

/*
 * v3.0 Zero-Oversubscription External-Threadpool Entry Points:
 * Called cooperatively by ALL `nth` threads of the host runtime (e.g. ggml `ith = 0..nth-1`),
 * eliminating secondary thread pools and ggml_barrier spin-fighting completely.
 */
MNEME_KV_API int mneme_kv_step_batch_mt_fp32(
    mneme_kv_handle_t* h,
    int32_t layer,
    int32_t pos0,
    int32_t n_tokens,
    const float* q_rot_fp32,
    const float* k_rot_fp32,
    const float* v_fp32,
    float* out_fp32,
    float kq_scale,
    int32_t dense_threshold,
    int32_t ith,
    int32_t nth
);

MNEME_KV_API int mneme_kv_step_batch_qsa_mt_fp32(
    mneme_kv_handle_t* h,
    int32_t layer,
    int32_t pos0,
    int32_t n_tokens,
    const float* q_rot_fp32,
    const float* k_rot_fp32,
    const float* v_fp32,
    float* out_fp32,
    float kq_scale,
    int32_t dense_threshold,
    const int32_t* sel_cells,
    int32_t n_sel_per_tok,
    int32_t ith,
    int32_t nth
);

/*
 * v4.0 Cooperative MT entry point with optional per-Q-head learnable attention sinks (`softmax_offset`),
 * used by Flint v1.1 / gpt-oss / MiMo-V2 ISWA full-attention layers. `attn_sinks_fp32` may be NULL or [num_q_heads].
 */
MNEME_KV_API int mneme_kv_step_batch_sinks_mt_fp32(
    mneme_kv_handle_t* h,
    int32_t layer,
    int32_t pos0,
    int32_t n_tokens,
    const float* q_rot_fp32,
    const float* k_rot_fp32,
    const float* v_fp32,
    float* out_fp32,
    float kq_scale,
    int32_t dense_threshold,
    const float* attn_sinks_fp32,
    int32_t ith,
    int32_t nth
);

/* Append 1 token's post-RoPE K and V to layer L. */
MNEME_KV_API int mneme_kv_append_token_fp16(
    mneme_kv_handle_t* h,
    int32_t layer,
    const uint16_t* k_fp16,
    const uint16_t* v_fp16
);

MNEME_KV_API int mneme_kv_append_token_fp32(
    mneme_kv_handle_t* h,
    int32_t layer,
    const float* k_fp32,
    const float* v_fp32
);

/* Mid-layer Speculative Prefetch for layer (current_layer + 1) using Q4/Q8/FP32 W_Q */
MNEME_KV_API int mneme_kv_prefetch_next_mid(
    mneme_kv_handle_t* h,
    int32_t current_layer,
    const float* h_mid_fp32,
    int32_t pos,
    const float* rms_w_next,
    float rms_eps,
    const void* wq_next_data,
    int32_t wq_type,
    const float* wq_next_bias
);

/* Direct prefetch when caller already computed speculative post-RoPE q_hat_{L+1} */
MNEME_KV_API int mneme_kv_prefetch_next_from_q(
    mneme_kv_handle_t* h,
    int32_t next_layer,
    const float* q_hat_rot_fp32
);

/* Exact-fallback temporal cross-step prefetch for layer (current_layer + 1) using step t-1 active pages */
MNEME_KV_API int mneme_kv_prefetch_next_cross_step(
    mneme_kv_handle_t* h,
    int32_t current_layer
);

/* Sparse (or Dense if dense_override != 0) GQA Attention for `layer` */
MNEME_KV_API int mneme_kv_attend_layer(
    mneme_kv_handle_t* h,
    int32_t layer,
    const float* q_rot_fp32,
    float* out_fp32,
    int32_t dense_override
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
