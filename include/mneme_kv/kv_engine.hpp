#pragma once
#include <cstdint>
#include <memory>
#include <vector>
#include "mneme_kv/avx2_kernels.hpp"
#include "mneme_kv/nvme_async_store.hpp"
#include "mneme_kv/page_cache.hpp"
#include "mneme_kv/quest_index.hpp"
#include "mneme_kv/types.hpp"

namespace mneme_kv {

class MnemeKVEngine {
public:
    explicit MnemeKVEngine(const EngineConfig& cfg);
    ~MnemeKVEngine();

    bool is_valid() const { return valid_; }
    const EngineConfig& config() const { return cfg_; }
    void reset();
    int truncate(int32_t new_seq_len);
    int truncate_layer(int32_t layer, int32_t new_seq_len);

    int append_token_fp16(int32_t layer, const uint16_t* k_fp16, const uint16_t* v_fp16);
    int append_token_fp32(int32_t layer, const float* k_fp32, const float* v_fp32);

    int step_batch_fp32(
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

    int step_batch_qsa_fp32(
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

    int prefetch_next_mid(
        int32_t current_layer,
        const float* h_mid_fp32,
        int32_t pos,
        const float* rms_w_next,
        float rms_eps,
        const void* wq_next_data,
        int32_t wq_type,
        const float* wq_next_bias
    );

    int prefetch_next_from_q(int32_t next_layer, const float* q_hat_rot_fp32);

    // Exact-fallback temporal cross-step prefetch for layer (current_layer + 1)
    int prefetch_next_cross_step(int32_t current_layer);

    int attend_layer(
        int32_t layer,
        const float* q_rot_fp32,
        float* out_fp32,
        bool dense_override = false
    );

    mneme_kv_stats_t get_stats() const { return stats_; }
    void reset_stats();
    int32_t seq_len(int32_t layer) const {
        return (layer >= 0 && layer < cfg_.num_layers) ? seq_len_[layer] : -1;
    }

private:
    struct GroupPool {
        AdaptivePageCache cache;
        uint8_t* slab_ram = nullptr; // 4 KiB-aligned RAM pool: ram_slots * chunk_disk_bytes
        int32_t ram_slots = 0;
        std::vector<uint8_t> on_disk;
    };

    uint64_t disk_chunk_index(int32_t layer, int32_t group, int32_t page_id) const {
        return (static_cast<uint64_t>(layer) * cfg_.num_head_groups() + group) * cfg_.max_pages() + page_id;
    }

    uint8_t* slot_ptr(const GroupPool& gp, int32_t slot_id) const {
        return gp.slab_ram + static_cast<size_t>(slot_id) * chunk_disk_bytes_;
    }

    int step_batch_impl(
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

    int32_t compute_budget_pages(int32_t num_complete_pages) const;
    void update_auto_policy(int32_t layer, int32_t num_complete_pages);
    void flush_page_if_needed(int32_t layer, int32_t group, int32_t page_id, int32_t slot_id);
    void drain_inflight_reads();

    EngineConfig cfg_;
    bool valid_ = false;
    bool hybrid_nvme_ = false;
    size_t chunk_disk_bytes_ = 0;
    size_t chunk_payload_bytes_ = 0;

    std::unique_ptr<SpinThreadPool> pool_;
    QuestIndex quest_;
    NvmeAsyncStore nvme_;

    std::vector<std::vector<GroupPool>> pools_;
    std::vector<std::vector<uint8_t*>> tail_pages_;
    std::vector<int32_t> seq_len_;

    // Last selected dynamic pages per [layer][group] for zero-error temporal cross-step prefetch!
    std::vector<std::vector<std::vector<int32_t>>> last_selected_pages_;

    // Scratch buffers
    std::vector<float> scratch_norm_;
    std::vector<float> scratch_q_;
    std::vector<uint16_t> scratch_k16_;
    std::vector<uint16_t> scratch_v16_;
    std::vector<uint16_t> batch_k16_;
    std::vector<uint16_t> batch_v16_;

    // Pending async prefetch state
    int32_t inflight_layer_ = -1;
    bool    inflight_is_hint_ = false; // true = pure I/O warm-up (still run exact Quest/QSA!), false = Mode A SpecQ
    std::vector<std::vector<int32_t>> inflight_selected_pages_;
    std::vector<std::vector<int32_t>> inflight_slot_ids_;

    mneme_kv_stats_t stats_{};
};

} // namespace mneme_kv
