#include "mneme_kv/mneme_kv.h"
#include "mneme_kv/kv_engine.hpp"
#include <cstring>
#include <cstdlib>

struct mneme_kv_handle {
    mneme_kv::MnemeKVEngine engine;
    explicit mneme_kv_handle(const mneme_kv::EngineConfig& cfg) : engine(cfg) {}
};

extern "C" {

MNEME_KV_API void mneme_kv_default_config(mneme_kv_config_t* cfg) {
    if (!cfg) return;
    std::memset(cfg, 0, sizeof(*cfg));
    cfg->num_layers                 = 28;
    cfg->num_q_heads                = 28;
    cfg->num_kv_heads               = 4;
    cfg->head_dim                   = 128;
    cfg->page_tokens                = 32;
    cfg->max_seq_len                = 131072;
    cfg->head_group_size            = 4;
    cfg->attn_budget_frac           = 0.125f;
    cfg->sink_pages                 = 2;
    cfg->recent_pages               = 4;
    cfg->ram_fraction               = 0.20f;
    cfg->eviction_mode              = MNEME_KV_EVICT_AUTO;
    cfg->num_threads                = 0;
    cfg->rope_theta                 = 1000000.0f;
    cfg->nvme_slab_path             = nullptr;
    cfg->quest_alpha                = 0.25f;
    cfg->enable_successor_cofetch   = 1;
    cfg->enable_cross_step_prefetch = 1;
    cfg->kv_quant_mode              = MNEME_KV_QUANT_FP16;
    cfg->adaptive_top_p             = 0.0f;
    cfg->min_budget_frac            = 0.04f;
    cfg->step_reuse_interval        = 1;
    cfg->max_budget_pages           = 0;
    cfg->min_budget_pages           = 0;
    cfg->max_ram_pages              = 0;
    cfg->enable_hierarchical_quest  = 1;
    cfg->reuse_cosine_thresh        = 0.0f;
    cfg->coverage_target            = 0.0f;
    cfg->expand_max_pages           = 0;
    cfg->reuse_min_head_cosine      = 0.0f;
    cfg->enable_hadamard            = 0;
}

MNEME_KV_API mneme_kv_handle_t* mneme_kv_create(const mneme_kv_config_t* cfg) {
    if (!cfg) return nullptr;
    auto* h = new mneme_kv_handle(mneme_kv::EngineConfig::from_c(*cfg));
    if (!h->engine.is_valid()) {
        delete h;
        return nullptr;
    }
    return h;
}

MNEME_KV_API void mneme_kv_destroy(mneme_kv_handle_t* h) {
    delete h;
}

MNEME_KV_API void mneme_kv_reset(mneme_kv_handle_t* h) {
    if (h) h->engine.reset();
}

MNEME_KV_API int mneme_kv_truncate(mneme_kv_handle_t* h, int32_t new_seq_len) {
    return h ? h->engine.truncate(new_seq_len) : -1;
}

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
) {
    return h ? h->engine.step_batch_fp32(layer, pos0, n_tokens, q_rot_fp32, k_rot_fp32, v_fp32, out_fp32, kq_scale, dense_threshold) : -1;
}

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
) {
    return h ? h->engine.step_batch_qsa_fp32(layer, pos0, n_tokens, q_rot_fp32, k_rot_fp32, v_fp32, out_fp32, kq_scale, dense_threshold, sel_cells, n_sel_per_tok) : -1;
}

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
) {
    return h ? h->engine.step_batch_mt_fp32(layer, pos0, n_tokens, q_rot_fp32, k_rot_fp32, v_fp32, out_fp32, kq_scale, dense_threshold, ith, nth) : -1;
}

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
) {
    return h ? h->engine.step_batch_qsa_mt_fp32(layer, pos0, n_tokens, q_rot_fp32, k_rot_fp32, v_fp32, out_fp32, kq_scale, dense_threshold, sel_cells, n_sel_per_tok, ith, nth) : -1;
}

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
) {
    return h ? h->engine.step_batch_sinks_mt_fp32(layer, pos0, n_tokens, q_rot_fp32, k_rot_fp32, v_fp32, out_fp32, kq_scale, dense_threshold, attn_sinks_fp32, ith, nth) : -1;
}

MNEME_KV_API int mneme_kv_append_token_fp16(mneme_kv_handle_t* h, int32_t layer, const uint16_t* k_fp16, const uint16_t* v_fp16) {
    return h ? h->engine.append_token_fp16(layer, k_fp16, v_fp16) : -1;
}

MNEME_KV_API int mneme_kv_append_token_fp32(mneme_kv_handle_t* h, int32_t layer, const float* k_fp32, const float* v_fp32) {
    return h ? h->engine.append_token_fp32(layer, k_fp32, v_fp32) : -1;
}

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
) {
    if (!h) return -1;
    return h->engine.prefetch_next_mid(current_layer, h_mid_fp32, pos, rms_w_next, rms_eps, wq_next_data, wq_type, wq_next_bias);
}

MNEME_KV_API int mneme_kv_prefetch_next_from_q(mneme_kv_handle_t* h, int32_t next_layer, const float* q_hat_rot_fp32) {
    return h ? h->engine.prefetch_next_from_q(next_layer, q_hat_rot_fp32) : -1;
}

MNEME_KV_API int mneme_kv_prefetch_next_cross_step(mneme_kv_handle_t* h, int32_t current_layer) {
    return h ? h->engine.prefetch_next_cross_step(current_layer) : -1;
}

MNEME_KV_API int mneme_kv_attend_layer(mneme_kv_handle_t* h, int32_t layer, const float* q_rot_fp32, float* out_fp32, int32_t dense_override) {
    return h ? h->engine.attend_layer(layer, q_rot_fp32, out_fp32, dense_override != 0) : -1;
}

MNEME_KV_API void mneme_kv_get_stats(const mneme_kv_handle_t* h, mneme_kv_stats_t* out_stats) {
    if (h && out_stats) *out_stats = h->engine.get_stats();
}

MNEME_KV_API void mneme_kv_reset_stats(mneme_kv_handle_t* h) {
    if (h) h->engine.reset_stats();
}

MNEME_KV_API int32_t mneme_kv_seq_len(const mneme_kv_handle_t* h, int32_t layer) {
    return h ? h->engine.seq_len(layer) : -1;
}

MNEME_KV_API size_t mneme_kv_quantized_bytes(int32_t rows, int32_t cols, int32_t wq_type) {
    if (rows <= 0 || cols <= 0) return 0;
    if (wq_type == MNEME_KV_WQ_FP32) return static_cast<size_t>(rows) * cols * sizeof(float);
    if ((cols % 32) != 0) return 0;
    size_t nb = static_cast<size_t>(rows) * (cols / 32);
    if (wq_type == MNEME_KV_WQ_Q4_0) return nb * sizeof(mneme_kv::BlockQ4_0);
    if (wq_type == MNEME_KV_WQ_Q8_0) return nb * sizeof(mneme_kv::BlockQ8_0);
    return 0;
}

MNEME_KV_API int mneme_kv_quantize_wq(const float* src_fp32, int32_t rows, int32_t cols, int32_t wq_type, void* dst_buf) {
    if (!src_fp32 || !dst_buf || rows <= 0 || cols <= 0) return -1;
    if (wq_type == MNEME_KV_WQ_FP32) {
        std::memcpy(dst_buf, src_fp32, static_cast<size_t>(rows) * cols * sizeof(float));
        return 0;
    }
    if ((cols % 32) != 0) return -2;
    if (wq_type == MNEME_KV_WQ_Q4_0) {
        mneme_kv::quantize_matrix_q4_0(src_fp32, static_cast<mneme_kv::BlockQ4_0*>(dst_buf), rows, cols);
        return 0;
    }
    if (wq_type == MNEME_KV_WQ_Q8_0) {
        mneme_kv::quantize_matrix_q8_0(src_fp32, static_cast<mneme_kv::BlockQ8_0*>(dst_buf), rows, cols);
        return 0;
    }
    return -3;
}

} /* extern "C" */

// ---- step26: persistent state -------------------------------------------------------------------------------------
MNEME_KV_API int mneme_kv_save_state(mneme_kv_handle_t* h, void** out_buf, size_t* out_size) {
    if (!h || !out_buf || !out_size) return -1;
    std::vector<uint8_t> v;
    const int rc = h->engine.save_state(v);
    if (rc != 0) return rc;
    void* buf = std::malloc(v.size() ? v.size() : 1);
    if (!buf) return -12;
    if (!v.empty()) std::memcpy(buf, v.data(), v.size());
    *out_buf = buf; *out_size = v.size();
    return 0;
}
MNEME_KV_API int mneme_kv_load_state(mneme_kv_handle_t* h, const void* buf, size_t size) {
    if (!h || !buf) return -1;
    return h->engine.load_state(static_cast<const uint8_t*>(buf), size);
}
MNEME_KV_API void mneme_kv_free_buffer(void* buf) { std::free(buf); }
