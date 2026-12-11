#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "mnemo_kv/mnemo_kv.h"

namespace mnemo_kv {

// Exact group-32 Q4_0 & Q8_0 packed weight blocks (verified 107 us / 88 us on 8-core Ryzen AVX2!)
struct BlockQ4_0 {
    float scale;
    uint8_t qs[16]; // 32 signed 4-bit nibbles (stored +8 unsigned in [0..15])
};
static_assert(sizeof(BlockQ4_0) == 20, "BlockQ4_0 must be 20 bytes");

struct BlockQ8_0 {
    float scale;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 36, "BlockQ8_0 must be 36 bytes");

// Compact group-32 Q8_0 KV block (fp16 scale + 32 int8 values = 34 bytes vs 64 bytes FP16 -> 1.88x smaller!)
#pragma pack(push, 2)
struct BlockQ8KV {
    uint16_t scale_fp16;
    int8_t   qs[32];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ8KV) == 34, "BlockQ8KV must be 34 bytes");

// Compact group-32 Q4_0 V block (fp16 scale + 16 packed bytes = 18 bytes vs 64 bytes FP16 -> 3.56x smaller!)
#pragma pack(push, 2)
struct BlockQ4KV {
    uint16_t scale_fp16;
    uint8_t  qs[16]; // 32 signed 4-bit nibbles (stored +8 unsigned in [1..15])
};
#pragma pack(pop)
static_assert(sizeof(BlockQ4KV) == 18, "BlockQ4KV must be 18 bytes");

struct EngineConfig {
    int32_t num_layers = 28;
    int32_t num_q_heads = 28;
    int32_t num_kv_heads = 4;
    int32_t head_dim = 128;
    int32_t page_tokens = 32;
    int32_t max_seq_len = 131072;
    int32_t head_group_size = 4;       // 4 KV heads coalesced -> 64 KiB/chunk @ 32 tok, d=128, fp16

    float   attn_budget_frac = 0.125f; // 12.5% active attention budget (B)
    int32_t sink_pages = 2;
    int32_t recent_pages = 4;

    float   ram_fraction = 0.20f;      // 20% RAM / 80% NVMe Pareto knee; 1.0 = Pure-RAM Sparse KV
    int32_t eviction_mode = MNEMO_KV_EVICT_AUTO;
    int32_t num_threads = 0;           // 0 = auto
    float   rope_theta = 1000000.0f;

    std::string nvme_slab_path;

    // v2.0 & v2.1 features
    float   quest_alpha = 0.25f;             // BasinKV radius weight (1.0f = unweighted Quest)
    bool    enable_successor_cofetch = true; // 1-hop (b+1) boundary co-fetch within budget
    bool    enable_cross_step_prefetch = true;
    int32_t kv_quant_mode = MNEMO_KV_QUANT_FP16;
    float   adaptive_top_p = 0.0f;           // 0.0 = disabled (fixed budget); e.g. 0.95 = DuoAttention-style score-adaptive pruning
    float   min_budget_frac = 0.04f;         // floor fraction when adaptive_top_p > 0
    int32_t step_reuse_interval = 1;         // v3.0: 1 = every step; 2..16 = temporal Quest page reuse during decode

    // v4.0 sub-linear 64K-256K features
    int32_t max_budget_pages = 0;            // 0 = proportional budget_frac; >0 = O(1) page cap (e.g. 48..64)
    int32_t min_budget_pages = 0;            // 0 = linear min_budget_frac; >0 = O(1) streaming-layer floor (e.g. 10..12)
    int32_t max_ram_pages = 0;               // 0 = ram_fraction*max_pages; >0 = HiSparse constant RAM LRU cap
    bool    enable_hierarchical_quest = true;// 2-level 8-page Superblock coarse-to-fine Quest at >=16K
    float   reuse_cosine_thresh = 0.0f;      // 0.0 = blind reuse; (0.5..0.99) = FreeKV query-cosine guard

    // v4.1 per-head retrieval protection, Twilight coverage auto-expansion & per-head min cosine guard
    float   coverage_target = 0.0f;          // 0.0 = disabled; (0.5..0.995) = target per-head Quest mass for auto-expansion
    int32_t expand_max_pages = 0;            // 0 = disabled; >max_budget_pages = dynamic cap on hard retrieval steps
    float   reuse_min_head_cosine = 0.0f;    // resolved min single-head cosine threshold (0.0 = disabled)

    // v4.2 orthogonal Walsh-Hadamard KV rotation (Basalt-style outlier smoothing for K8V4)
    bool    enable_hadamard = false;

    int32_t hidden_size() const { return num_q_heads * head_dim; }
    int32_t gqa_group_size() const { return num_q_heads / num_kv_heads; }
    int32_t num_head_groups() const { return num_kv_heads / head_group_size; }
    int32_t max_pages() const { return (max_seq_len + page_tokens - 1) / page_tokens; }
    bool    is_q8_kv() const { return kv_quant_mode == MNEMO_KV_QUANT_Q8_0; }
    bool    is_k8v4_kv() const { return kv_quant_mode == MNEMO_KV_QUANT_K8V4; }
    bool    uses_q8_k() const { return kv_quant_mode == MNEMO_KV_QUANT_Q8_0 || kv_quant_mode == MNEMO_KV_QUANT_K8V4; }

    // Byte size of ONE token's K vector for a single KV head
    size_t k_vec_bytes() const {
        if (uses_q8_k()) {
            return static_cast<size_t>(head_dim / 32) * sizeof(BlockQ8KV);
        }
        return static_cast<size_t>(head_dim) * sizeof(uint16_t);
    }

    // Byte size of ONE token's V vector for a single KV head
    size_t v_vec_bytes() const {
        if (is_k8v4_kv()) {
            return static_cast<size_t>(head_dim / 32) * sizeof(BlockQ4KV);
        }
        if (is_q8_kv()) {
            return static_cast<size_t>(head_dim / 32) * sizeof(BlockQ8KV);
        }
        return static_cast<size_t>(head_dim) * sizeof(uint16_t);
    }

    size_t k_plane_bytes() const {
        return static_cast<size_t>(head_group_size) * page_tokens * k_vec_bytes();
    }

    size_t v_plane_bytes() const {
        return static_cast<size_t>(head_group_size) * page_tokens * v_vec_bytes();
    }

    // Exact bytes of ONE coalesced KV page chunk (K plane followed by V plane)
    size_t chunk_payload_bytes() const {
        return k_plane_bytes() + v_plane_bytes();
    }

    // 4 KiB sector-aligned disk stride for FILE_FLAG_NO_BUFFERING
    size_t chunk_disk_bytes() const {
        size_t raw = chunk_payload_bytes();
        return (raw + 4095ULL) & ~4095ULL;
    }

    bool is_hybrid_nvme() const {
        return ram_fraction < 0.999f && !nvme_slab_path.empty();
    }

    static EngineConfig from_c(const mnemo_kv_config_t& c) {
        EngineConfig e;
        e.num_layers = c.num_layers;
        e.num_q_heads = c.num_q_heads;
        e.num_kv_heads = c.num_kv_heads;
        e.head_dim = c.head_dim;
        e.page_tokens = c.page_tokens;
        e.max_seq_len = c.max_seq_len;
        e.head_group_size = (c.head_group_size > 0) ? c.head_group_size : c.num_kv_heads;
        e.attn_budget_frac = c.attn_budget_frac;
        e.sink_pages = c.sink_pages;
        e.recent_pages = c.recent_pages;
        e.ram_fraction = c.ram_fraction;
        e.eviction_mode = c.eviction_mode;
        e.num_threads = c.num_threads;
        e.rope_theta = (c.rope_theta > 0.0f) ? c.rope_theta : 1000000.0f;
        if (c.nvme_slab_path) e.nvme_slab_path = c.nvme_slab_path;
        // Clamp quest_alpha cleanly (if struct was zero-initialized without default_config, fall back to 0.25f)
        e.quest_alpha = (c.quest_alpha > 0.0f && c.quest_alpha <= 1.0f) ? c.quest_alpha : 0.25f;
        e.enable_successor_cofetch = (c.enable_successor_cofetch != 0);
        e.enable_cross_step_prefetch = (c.enable_cross_step_prefetch != 0);
        if (c.kv_quant_mode == MNEMO_KV_QUANT_Q8_0 || c.kv_quant_mode == MNEMO_KV_QUANT_K8V4) {
            e.kv_quant_mode = c.kv_quant_mode;
        } else {
            e.kv_quant_mode = MNEMO_KV_QUANT_FP16;
        }
        e.adaptive_top_p = (c.adaptive_top_p > 0.50f && c.adaptive_top_p < 0.9995f) ? c.adaptive_top_p : 0.0f;
        e.min_budget_frac = (c.min_budget_frac > 0.005f && c.min_budget_frac <= 1.0f) ? c.min_budget_frac : 0.04f;
        e.step_reuse_interval = (c.step_reuse_interval >= 2) ? std::min<int32_t>(c.step_reuse_interval, 16) : 1;
        e.max_budget_pages = (c.max_budget_pages > 0) ? c.max_budget_pages : 0;
        e.min_budget_pages = (c.min_budget_pages > 0) ? c.min_budget_pages : 0;
        e.max_ram_pages    = (c.max_ram_pages > 0) ? c.max_ram_pages : 0;
        e.enable_hierarchical_quest = (c.enable_hierarchical_quest != 0);
        e.reuse_cosine_thresh = (c.reuse_cosine_thresh >= 0.50f && c.reuse_cosine_thresh <= 0.995f) ? c.reuse_cosine_thresh : 0.0f;
        e.coverage_target = (c.coverage_target >= 0.50f && c.coverage_target <= 0.995f) ? c.coverage_target : 0.0f;
        e.expand_max_pages = (c.expand_max_pages > 0) ? c.expand_max_pages : 0;
        if (c.reuse_min_head_cosine < 0.0f) {
            e.reuse_min_head_cosine = 0.0f; // explicitly disabled
        } else if (c.reuse_min_head_cosine > 0.0f && c.reuse_min_head_cosine <= 0.995f) {
            e.reuse_min_head_cosine = c.reuse_min_head_cosine;
        } else if (e.reuse_cosine_thresh > 0.0f) {
            e.reuse_min_head_cosine = std::max(0.50f, e.reuse_cosine_thresh - 0.20f);
        } else {
            e.reuse_min_head_cosine = 0.0f;
        }
        e.enable_hadamard = (c.enable_hadamard != 0) && ((e.head_dim & (e.head_dim - 1)) == 0) && e.head_dim >= 32 && e.head_dim <= 512;
        return e;
    }
};

struct PageKey {
    int32_t layer;
    int32_t group;
    int32_t page;
};

} // namespace mnemo_kv
