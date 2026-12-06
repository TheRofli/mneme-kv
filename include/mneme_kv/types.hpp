#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "mneme_kv/mneme_kv.h"

namespace mneme_kv {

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
    int32_t eviction_mode = MNEME_KV_EVICT_AUTO;
    int32_t num_threads = 0;           // 0 = auto
    float   rope_theta = 1000000.0f;

    std::string nvme_slab_path;

    int32_t hidden_size() const { return num_q_heads * head_dim; }
    int32_t gqa_group_size() const { return num_q_heads / num_kv_heads; }
    int32_t num_head_groups() const { return num_kv_heads / head_group_size; }
    int32_t max_pages() const { return (max_seq_len + page_tokens - 1) / page_tokens; }

    // Exact bytes of ONE coalesced KV page chunk (K + V for `head_group_size` heads, `page_tokens`, `head_dim` fp16)
    size_t chunk_payload_bytes() const {
        return static_cast<size_t>(2) * head_group_size * page_tokens * head_dim * sizeof(uint16_t);
    }

    // 4 KiB sector-aligned disk stride for FILE_FLAG_NO_BUFFERING
    size_t chunk_disk_bytes() const {
        size_t raw = chunk_payload_bytes();
        return (raw + 4095ULL) & ~4095ULL;
    }

    bool is_hybrid_nvme() const {
        return ram_fraction < 0.999f && !nvme_slab_path.empty();
    }

    static EngineConfig from_c(const mneme_kv_config_t& c) {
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
        return e;
    }
};

struct PageKey {
    int32_t layer;
    int32_t group;
    int32_t page;
};

} // namespace mneme_kv
