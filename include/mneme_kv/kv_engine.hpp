#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>
#include "mneme_kv/avx2_kernels.hpp"
#include "mneme_kv/nvme_async_store.hpp"
#include "mneme_kv/page_cache.hpp"
#include "mneme_kv/quest_index.hpp"
#include "mneme_kv/types.hpp"

namespace mneme_kv {

// Cache-line isolated cooperative barrier with progressive OS yield (zero busy-spin during NVMe waits!)
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4324)
#endif
struct TeamBarrier {
    alignas(64) std::atomic<int32_t> arrived{0};
    alignas(64) std::atomic<int32_t> phase{0};

    void wait(int32_t nth);
};
#ifdef _MSC_VER
#pragma warning(pop)
#endif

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

    // v3.0 Zero-oversubscription cooperative MT entry points (called by all nth host threads!)
    int step_batch_mt_fp32(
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

    int step_batch_qsa_mt_fp32(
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

    // v4.0 Cooperative MT entry point with optional per-Q-head learnable attention sinks (`softmax_offset`)
    int step_batch_sinks_mt_fp32(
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
    // step26: serialize / restore the full KV state (all layers, sequence 0) for prefix snapshots.
    // Pages come from the RAM pool or the NVMe slab; restore replays the append-time pin/unpin order so the
    // cache layout matches an organically built state. Returns 0 on success.
    int save_state(std::vector<uint8_t>& out);
    int load_state(const uint8_t* data, size_t size);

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
        int32_t n_sel_per_tok,
        const float* attn_sinks_fp32 = nullptr
    );

    int step_batch_mt_impl(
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
        const float* attn_sinks_fp32,
        int32_t ith,
        int32_t nth
    );

    void build_peak_first_spans(
        int32_t layer,
        int32_t prior_complete,
        int32_t prior_tail,
        const std::vector<std::vector<int32_t>>& sel_pages,
        const std::vector<std::vector<int32_t>>& sel_slots,
        const std::vector<uint8_t*>& dense_temp_bufs,
        std::vector<std::vector<PageSpan>>& out_spans
    ) const;

    void run_attend_worker(
        int32_t n_tokens,
        const float* q_rot_fp32,
        float* out_fp32,
        float kq_scale,
        const std::vector<std::vector<PageSpan>>& group_spans,
        const float* attn_sinks_fp32,
        int32_t ith,
        int32_t nth
    ) const;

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

    // Last selected dynamic pages per [layer][group] for zero-error temporal cross-step prefetch & FreeKV cosine-guarded reuse!
    std::vector<std::vector<std::vector<int32_t>>> last_selected_pages_;
    std::vector<int32_t> reuse_countdown_;
    std::vector<int32_t> last_quest_prior_complete_;
    std::vector<std::vector<float>> last_quest_q_;
    std::vector<uint8_t> last_quest_q_valid_;

    // Scratch buffers
    std::vector<float> scratch_norm_;
    std::vector<float> scratch_q_;
    std::vector<uint16_t> scratch_k16_;
    std::vector<uint16_t> scratch_v16_;
    std::vector<uint16_t> batch_k16_;
    std::vector<uint16_t> batch_v16_;
    std::vector<float> had_q_;
    std::vector<float> had_k_;
    std::vector<float> had_v_;

    // Pending async prefetch state
    int32_t inflight_layer_ = -1;
    bool    inflight_is_hint_ = false;
    std::vector<std::vector<int32_t>> inflight_selected_pages_;
    std::vector<std::vector<int32_t>> inflight_slot_ids_;

    // v3.0 Cooperative external-threadpool state (zero extra OS threads!)
    TeamBarrier mt_barrier_;
    int32_t mt_rc_ = 0;
    bool    mt_need_quest_ = false;
    bool    mt_reuse_step_ = false;
    bool    mt_use_dense_ = false;
    bool    mt_use_qsa_ = false;
    bool    mt_reuse_inflight_ = false;
    int32_t mt_prior_complete_ = 0;
    int32_t mt_prior_tail_ = 0;
    int32_t mt_budget_p_ = 0;
    std::vector<std::vector<int32_t>> mt_sel_pages_;
    std::vector<std::vector<int32_t>> mt_sel_slots_;
    std::vector<uint8_t*>             mt_dense_temp_bufs_;
    std::vector<std::vector<PageSpan>> mt_group_spans_;
    std::chrono::steady_clock::time_point mt_ta0_;

    mneme_kv_stats_t stats_{};
    uint64_t sparse_select_steps_ = 0;
    uint64_t sparse_select_pages_sum_ = 0;
};

} // namespace mneme_kv
