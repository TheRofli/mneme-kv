#include "mnemo_kv/kv_engine.hpp"
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <thread>
#ifdef _WIN32
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#endif

namespace mnemo_kv {

void TeamBarrier::wait(int32_t nth) {
    if (nth <= 1) return;
    int32_t p = phase.load(std::memory_order_relaxed);
    if (arrived.fetch_add(1, std::memory_order_acq_rel) == nth - 1) {
        arrived.store(0, std::memory_order_relaxed);
        phase.store(p + 1, std::memory_order_release);
    } else {
        int spins = 0;
        while (phase.load(std::memory_order_acquire) == p) {
            if (++spins < 4096) {
                _mm_pause();
            } else {
#ifdef _WIN32
                SwitchToThread();
#else
                std::this_thread::yield();
#endif
                spins = 2048;
            }
        }
    }
}

MnemoKVEngine::MnemoKVEngine(const EngineConfig& cfg) : cfg_(cfg) {
    if (cfg_.num_layers <= 0 || cfg_.num_q_heads <= 0 || cfg_.num_kv_heads <= 0 ||
        cfg_.head_dim <= 0 || cfg_.page_tokens <= 0 || cfg_.max_seq_len <= 0 ||
        (cfg_.num_q_heads % cfg_.num_kv_heads) != 0 ||
        (cfg_.num_kv_heads % cfg_.head_group_size) != 0 ||
        (cfg_.uses_q8_k() && (cfg_.head_dim % 32) != 0)) {
        valid_ = false;
        return;
    }

    chunk_payload_bytes_ = cfg_.chunk_payload_bytes();
    chunk_disk_bytes_    = cfg_.chunk_disk_bytes();
    hybrid_nvme_         = cfg_.is_hybrid_nvme();

    pool_ = std::make_unique<SpinThreadPool>(cfg_.num_threads);
    quest_.init(cfg_);

    const int32_t max_p = cfg_.max_pages();
    const int32_t n_grp = cfg_.num_head_groups();

    if (hybrid_nvme_) {
        uint64_t total_chunks = static_cast<uint64_t>(cfg_.num_layers) * n_grp * max_p;
        if (!nvme_.open(cfg_.nvme_slab_path, total_chunks, chunk_disk_bytes_)) {
            valid_ = false;
            return;
        }
    }

    int32_t ram_slots = max_p;
    if (hybrid_nvme_) {
        int32_t pinned_min = cfg_.sink_pages + cfg_.recent_pages + 2;
        int32_t desired = static_cast<int32_t>(std::lround(max_p * cfg_.ram_fraction));
        if (cfg_.max_ram_pages > 0) {
            desired = std::min(desired, cfg_.max_ram_pages);
        }
        ram_slots = std::clamp(desired, pinned_min, max_p);
    }

    AdaptivePageCache::Policy init_pol = AdaptivePageCache::Policy::LRU;
    if (cfg_.eviction_mode == MNEMO_KV_EVICT_S3FIFO) {
        init_pol = AdaptivePageCache::Policy::S3FIFO;
    }
    stats_.active_eviction_policy = static_cast<int32_t>(init_pol);

    pools_.resize(cfg_.num_layers);
    tail_pages_.resize(cfg_.num_layers);
    seq_len_.assign(cfg_.num_layers, 0);
    last_selected_pages_.assign(cfg_.num_layers, std::vector<std::vector<int32_t>>(n_grp));
    reuse_countdown_.assign(cfg_.num_layers, 0);
    last_quest_prior_complete_.assign(cfg_.num_layers, -1);
    last_quest_q_.assign(cfg_.num_layers, std::vector<float>(static_cast<size_t>(cfg_.hidden_size()), 0.0f));
    last_quest_q_valid_.assign(cfg_.num_layers, 0);

    for (int32_t L = 0; L < cfg_.num_layers; ++L) {
        pools_[L].resize(n_grp);
        tail_pages_[L].resize(n_grp, nullptr);
        for (int32_t g = 0; g < n_grp; ++g) {
            auto& gp = pools_[L][g];
            gp.ram_slots = ram_slots;
            gp.cache.init(ram_slots, init_pol);
            gp.slab_ram = static_cast<uint8_t*>(NvmeAsyncStore::aligned_alloc_4k(
                static_cast<size_t>(ram_slots) * chunk_disk_bytes_
            ));
            if (!gp.slab_ram) {
                valid_ = false;
                return;
            }
            std::memset(gp.slab_ram, 0, static_cast<size_t>(ram_slots) * chunk_disk_bytes_);
            gp.on_disk.assign(max_p, 0);

            tail_pages_[L][g] = static_cast<uint8_t*>(NvmeAsyncStore::aligned_alloc_4k(chunk_disk_bytes_));
            if (!tail_pages_[L][g]) {
                valid_ = false;
                return;
            }
            std::memset(tail_pages_[L][g], 0, chunk_disk_bytes_);
        }
    }

    scratch_norm_.resize(cfg_.hidden_size());
    scratch_q_.resize(cfg_.hidden_size());
    scratch_k16_.resize(static_cast<size_t>(cfg_.num_kv_heads) * cfg_.head_dim);
    scratch_v16_.resize(static_cast<size_t>(cfg_.num_kv_heads) * cfg_.head_dim);

    valid_ = true;
}

MnemoKVEngine::~MnemoKVEngine() {
    nvme_.close();
    for (auto& layer_pools : pools_) {
        for (auto& gp : layer_pools) {
            NvmeAsyncStore::aligned_free_4k(gp.slab_ram);
            gp.slab_ram = nullptr;
        }
    }
    for (auto& layer_tails : tail_pages_) {
        for (auto*& tp : layer_tails) {
            NvmeAsyncStore::aligned_free_4k(tp);
            tp = nullptr;
        }
    }
}

void MnemoKVEngine::drain_inflight_reads() {
    if (hybrid_nvme_ && inflight_layer_ >= 0) {
        stats_.total_io_wait_ms += nvme_.wait_read_batch();
    }
    inflight_layer_ = -1;
    inflight_is_hint_ = false;
}

void MnemoKVEngine::reset() {
    if (!valid_) return;
    drain_inflight_reads();
    quest_.reset();
    std::fill(seq_len_.begin(), seq_len_.end(), 0);
    std::fill(reuse_countdown_.begin(), reuse_countdown_.end(), 0);
    std::fill(last_quest_prior_complete_.begin(), last_quest_prior_complete_.end(), -1);
    std::fill(last_quest_q_valid_.begin(), last_quest_q_valid_.end(), uint8_t{0});
    for (int32_t L = 0; L < cfg_.num_layers; ++L) {
        for (int32_t g = 0; g < cfg_.num_head_groups(); ++g) {
            pools_[L][g].cache.reset();
            std::fill(pools_[L][g].on_disk.begin(), pools_[L][g].on_disk.end(), uint8_t{0});
            std::memset(tail_pages_[L][g], 0, chunk_disk_bytes_);
            last_selected_pages_[L][g].clear();
        }
    }
    reset_stats();
}

void MnemoKVEngine::reset_stats() {
    int32_t pol = stats_.active_eviction_policy;
    std::memset(&stats_, 0, sizeof(stats_));
    stats_.active_eviction_policy = pol;
    sparse_select_steps_ = 0;
    sparse_select_pages_sum_ = 0;
}

int MnemoKVEngine::truncate(int32_t new_seq_len) {
    if (!valid_) return -1;
    if (new_seq_len <= 0) {
        reset();
        return 0;
    }
    for (int32_t L = 0; L < cfg_.num_layers; ++L) {
        int rc = truncate_layer(L, new_seq_len);
        if (rc != 0) return rc;
    }
    return 0;
}

int MnemoKVEngine::truncate_layer(int32_t layer, int32_t new_seq_len) {
    if (!valid_ || layer < 0 || layer >= cfg_.num_layers) return -1;
    if (new_seq_len < 0) new_seq_len = 0;

    drain_inflight_reads();

    int32_t old_len = seq_len_[layer];
    if (new_seq_len >= old_len) return 0;

    const int32_t pt  = cfg_.page_tokens;
    const int32_t hgs = cfg_.head_group_size;
    const int32_t d   = cfg_.head_dim;
    const int32_t n_grp = cfg_.num_head_groups();
    const bool q8k = cfg_.uses_q8_k();

    for (int32_t g = 0; g < n_grp; ++g) {
        last_selected_pages_[layer][g].clear();
    }
    reuse_countdown_[layer] = 0;
    last_quest_prior_complete_[layer] = -1;
    last_quest_q_valid_[layer] = 0;

    if (new_seq_len == 0) {
        quest_.invalidate_from(layer, 0);
        seq_len_[layer] = 0;
        for (int32_t g = 0; g < n_grp; ++g) {
            pools_[layer][g].cache.reset();
            std::fill(pools_[layer][g].on_disk.begin(), pools_[layer][g].on_disk.end(), uint8_t{0});
            std::memset(tail_pages_[layer][g], 0, chunk_disk_bytes_);
        }
        return 0;
    }

    const int32_t old_complete = old_len / pt;
    const int32_t new_complete = new_seq_len / pt;
    const int32_t new_tail     = new_seq_len % pt;

    if (new_tail > 0 && new_complete < old_complete) {
        std::vector<NvmeAsyncStore::ReadReq> restore_reqs;
        for (int32_t g = 0; g < n_grp; ++g) {
            auto& gp = pools_[layer][g];
            int32_t sl = gp.cache.peek_slot(new_complete);
            if (sl >= 0) {
                std::memcpy(tail_pages_[layer][g], slot_ptr(gp, sl), chunk_disk_bytes_);
            } else if (hybrid_nvme_ && gp.on_disk[new_complete]) {
                uint64_t foff = disk_chunk_index(layer, g, new_complete) * static_cast<uint64_t>(chunk_disk_bytes_);
                restore_reqs.push_back({foff, tail_pages_[layer][g]});
            } else {
                std::memset(tail_pages_[layer][g], 0, chunk_disk_bytes_);
            }
        }
        if (hybrid_nvme_ && !restore_reqs.empty()) {
            nvme_.read_batch_sync(restore_reqs);
        }
    }

    for (int32_t g = 0; g < n_grp; ++g) {
        auto& gp = pools_[layer][g];
        for (int32_t p = new_complete; p < old_complete; ++p) {
            gp.cache.remove_page(p);
            gp.on_disk[p] = 0;
        }
    }

    quest_.invalidate_from(layer, new_complete);

    if (new_tail > 0) {
        std::vector<uint16_t> tok_k(static_cast<size_t>(cfg_.num_kv_heads) * d);
        const size_t head_stride_f16 = static_cast<size_t>(pt) * d;
        const int32_t nb = d / 32;
        const size_t head_stride_q8  = static_cast<size_t>(pt) * nb;
        for (int32_t t = 0; t < new_tail; ++t) {
            for (int32_t g = 0; g < n_grp; ++g) {
                if (!q8k) {
                    const uint16_t* chunk = reinterpret_cast<const uint16_t*>(tail_pages_[layer][g]);
                    for (int32_t lk = 0; lk < hgs; ++lk) {
                        int32_t kh = g * hgs + lk;
                        const uint16_t* src_k = chunk + static_cast<size_t>(lk) * head_stride_f16 + static_cast<size_t>(t) * d;
                        std::memcpy(tok_k.data() + static_cast<size_t>(kh) * d, src_k, static_cast<size_t>(d) * sizeof(uint16_t));
                    }
                } else {
                    const BlockQ8KV* chunk = reinterpret_cast<const BlockQ8KV*>(tail_pages_[layer][g]);
                    for (int32_t lk = 0; lk < hgs; ++lk) {
                        int32_t kh = g * hgs + lk;
                        const BlockQ8KV* src_k = chunk + static_cast<size_t>(lk) * head_stride_q8 + static_cast<size_t>(t) * nb;
                        dequantize_vec_q8kv_to_fp16(src_k, tok_k.data() + static_cast<size_t>(kh) * d, d);
                    }
                }
            }
            quest_.update_token_fp16(layer, new_complete, t == 0, tok_k.data());
        }
    } else {
        for (int32_t g = 0; g < n_grp; ++g) {
            std::memset(tail_pages_[layer][g], 0, chunk_disk_bytes_);
        }
    }

    int32_t pin_start = std::max(cfg_.sink_pages, new_complete - cfg_.recent_pages);
    if (pin_start < new_complete) {
        std::vector<NvmeAsyncStore::ReadReq> repin_reqs;
        for (int32_t g = 0; g < n_grp; ++g) {
            auto& gp = pools_[layer][g];
            for (int32_t p = pin_start; p < new_complete; ++p) {
                auto ins = gp.cache.pin_page(p);
                if (!ins.was_hit) {
                    if (ins.evicted) flush_page_if_needed(layer, g, ins.evicted_page_id, ins.slot_id);
                    if (hybrid_nvme_ && gp.on_disk[p]) {
                        uint64_t foff = disk_chunk_index(layer, g, p) * static_cast<uint64_t>(chunk_disk_bytes_);
                        repin_reqs.push_back({foff, slot_ptr(gp, ins.slot_id)});
                    }
                }
            }
        }
        if (hybrid_nvme_ && !repin_reqs.empty()) {
            nvme_.read_batch_sync(repin_reqs);
        }
    }

    seq_len_[layer] = new_seq_len;
    return 0;
}

int32_t MnemoKVEngine::compute_budget_pages(int32_t num_complete_pages) const {
    int32_t min_p = cfg_.sink_pages + cfg_.recent_pages + 2;
    int32_t b = static_cast<int32_t>(std::lround(num_complete_pages * cfg_.attn_budget_frac));
    if (cfg_.max_budget_pages > 0) {
        b = std::min(b, cfg_.max_budget_pages);
    }
    return std::max(min_p, b);
}

void MnemoKVEngine::update_auto_policy(int32_t layer, int32_t num_complete_pages) {
    if (cfg_.eviction_mode != MNEMO_KV_EVICT_AUTO || !hybrid_nvme_) return;
    int32_t budget_p = compute_budget_pages(num_complete_pages);
    int32_t ram_cap  = pools_[layer][0].cache.capacity();
    auto target = (ram_cap >= static_cast<int32_t>(std::ceil(budget_p * 1.25f)))
                      ? AdaptivePageCache::Policy::LRU
                      : AdaptivePageCache::Policy::S3FIFO;
    for (int32_t g = 0; g < cfg_.num_head_groups(); ++g) {
        pools_[layer][g].cache.set_policy(target);
    }
    stats_.active_eviction_policy = static_cast<int32_t>(target);
}

void MnemoKVEngine::flush_page_if_needed(int32_t layer, int32_t group, int32_t page_id, int32_t slot_id) {
    if (!hybrid_nvme_ || page_id < 0) return;
    auto& gp = pools_[layer][group];
    if (gp.on_disk[page_id]) return; // Immutable page already persisted on NVMe! Zero write amplification!
    // R/W NVMe Isolation (SolidAttention FAST '26): ensure no read batch is concurrently in flight!
    drain_inflight_reads();
    uint64_t idx = disk_chunk_index(layer, group, page_id);
    if (nvme_.write_chunk_sync(idx, slot_ptr(gp, slot_id))) {
        gp.on_disk[page_id] = 1;
        stats_.total_ssd_writes += 1;
        stats_.ssd_bytes_written += chunk_disk_bytes_;
    }
}

int MnemoKVEngine::append_token_fp16(int32_t layer, const uint16_t* k_fp16, const uint16_t* v_fp16) {
    if (!valid_ || layer < 0 || layer >= cfg_.num_layers) return -1;
    int32_t pos = seq_len_[layer];
    if (pos >= cfg_.max_seq_len) return -2;

    const int32_t page_id = pos / cfg_.page_tokens;
    const int32_t tok_in_page = pos % cfg_.page_tokens;
    const int32_t hgs = cfg_.head_group_size;
    const int32_t pt  = cfg_.page_tokens;
    const int32_t d   = cfg_.head_dim;
    const bool q8k    = cfg_.uses_q8_k();
    const bool q4v    = cfg_.is_k8v4_kv();

    // 1. Update Quest min/max bounding box in RAM
    quest_.update_token_fp16(layer, page_id, tok_in_page == 0, k_fp16);

    // 2. Write token K/V into partial tail page (FP16, Q8_0, or K8V4)
    if (!q8k) {
        const size_t kv_plane_elems = static_cast<size_t>(hgs) * pt * d;
        const size_t head_stride    = static_cast<size_t>(pt) * d;
        for (int32_t g = 0; g < cfg_.num_head_groups(); ++g) {
            uint16_t* chunk = reinterpret_cast<uint16_t*>(tail_pages_[layer][g]);
            for (int32_t lk = 0; lk < hgs; ++lk) {
                int32_t kh = g * hgs + lk;
                uint16_t* dst_k = chunk + static_cast<size_t>(lk) * head_stride + static_cast<size_t>(tok_in_page) * d;
                uint16_t* dst_v = chunk + kv_plane_elems + static_cast<size_t>(lk) * head_stride + static_cast<size_t>(tok_in_page) * d;
                std::memcpy(dst_k, k_fp16 + static_cast<size_t>(kh) * d, static_cast<size_t>(d) * sizeof(uint16_t));
                std::memcpy(dst_v, v_fp16 + static_cast<size_t>(kh) * d, static_cast<size_t>(d) * sizeof(uint16_t));
            }
        }
    } else {
        const int32_t nb = d / 32;
        const size_t head_stride_blk = static_cast<size_t>(pt) * nb;
        const size_t k_plane_bytes   = cfg_.k_plane_bytes();
        for (int32_t g = 0; g < cfg_.num_head_groups(); ++g) {
            uint8_t*   raw   = tail_pages_[layer][g];
            BlockQ8KV* k_chn = reinterpret_cast<BlockQ8KV*>(raw);
            uint8_t*   v_raw = raw + k_plane_bytes;
            for (int32_t lk = 0; lk < hgs; ++lk) {
                int32_t kh = g * hgs + lk;
                BlockQ8KV* dst_k = k_chn + static_cast<size_t>(lk) * head_stride_blk + static_cast<size_t>(tok_in_page) * nb;
                quantize_vec_fp16_to_q8kv(k_fp16 + static_cast<size_t>(kh) * d, dst_k, d);
                if (!q4v) {
                    BlockQ8KV* dst_v = reinterpret_cast<BlockQ8KV*>(v_raw) + static_cast<size_t>(lk) * head_stride_blk + static_cast<size_t>(tok_in_page) * nb;
                    quantize_vec_fp16_to_q8kv(v_fp16 + static_cast<size_t>(kh) * d, dst_v, d);
                } else {
                    BlockQ4KV* dst_v = reinterpret_cast<BlockQ4KV*>(v_raw) + static_cast<size_t>(lk) * head_stride_blk + static_cast<size_t>(tok_in_page) * nb;
                    quantize_vec_fp16_to_q4kv(v_fp16 + static_cast<size_t>(kh) * d, dst_v, d);
                }
            }
        }
    }

    seq_len_[layer] = pos + 1;

    // 3. If page is complete, commit into RAM cache (pinned in sink/recent), flushing evicted victim once!
    if (tok_in_page + 1 == pt) {
        quest_.finalize_page_q8(layer, page_id);
        for (int32_t g = 0; g < cfg_.num_head_groups(); ++g) {
            auto& gp = pools_[layer][g];
            int32_t aged_out = page_id - cfg_.recent_pages;
            if (aged_out >= cfg_.sink_pages) {
                gp.cache.unpin_page(aged_out);
            }
            auto ins = gp.cache.pin_page(page_id);
            if (ins.evicted) {
                flush_page_if_needed(layer, g, ins.evicted_page_id, ins.slot_id);
            }
            std::memcpy(slot_ptr(gp, ins.slot_id), tail_pages_[layer][g], chunk_disk_bytes_);
        }
    }
    return 0;
}

int MnemoKVEngine::append_token_fp32(int32_t layer, const float* k_fp32, const float* v_fp32) {
    if (!valid_) return -1;
    int32_t elems = cfg_.num_kv_heads * cfg_.head_dim;
    fp32_to_fp16_vec(k_fp32, scratch_k16_.data(), elems);
    fp32_to_fp16_vec(v_fp32, scratch_v16_.data(), elems);
    return append_token_fp16(layer, scratch_k16_.data(), scratch_v16_.data());
}

int MnemoKVEngine::prefetch_next_mid(
    int32_t current_layer,
    const float* h_mid_fp32,
    int32_t pos,
    const float* rms_w_next,
    float rms_eps,
    const void* wq_next_data,
    int32_t wq_type,
    const float* wq_next_bias
) {
    int32_t next_layer = current_layer + 1;
    if (!valid_ || next_layer < 0 || next_layer >= cfg_.num_layers) return 0;

    auto t0 = std::chrono::steady_clock::now();
    const int32_t H = cfg_.hidden_size();
    const float* x_in = h_mid_fp32;
    if (rms_w_next) {
        rms_norm_avx2(h_mid_fp32, rms_w_next, rms_eps, scratch_norm_.data(), H);
        x_in = scratch_norm_.data();
    }
    matvec_specq(*pool_, x_in, wq_next_data, wq_type, wq_next_bias, scratch_q_.data(), H, H);
    apply_rope_inplace(scratch_q_.data(), cfg_.num_q_heads, cfg_.head_dim, pos, cfg_.rope_theta);
    auto t1 = std::chrono::steady_clock::now();
    stats_.total_specq_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

    return prefetch_next_from_q(next_layer, scratch_q_.data());
}

int MnemoKVEngine::prefetch_next_from_q(int32_t next_layer, const float* q_hat_rot_fp32) {
    if (!valid_ || next_layer < 0 || next_layer >= cfg_.num_layers) return 0;

    drain_inflight_reads();

    int32_t num_complete = seq_len_[next_layer] / cfg_.page_tokens;
    if (num_complete <= 0) return 0;

    update_auto_policy(next_layer, num_complete);
    int32_t budget_p = compute_budget_pages(num_complete);
    const int32_t ram_cap_pf = hybrid_nvme_ ? pools_[next_layer][0].ram_slots : 0;
    quest_.select_pages_per_group(next_layer, num_complete, q_hat_rot_fp32, budget_p, inflight_selected_pages_, pool_.get(), ram_cap_pf);

    const int32_t n_grp = cfg_.num_head_groups();
    inflight_slot_ids_.resize(n_grp);
    std::vector<NvmeAsyncStore::ReadReq> io_reqs;

    for (int32_t g = 0; g < n_grp; ++g) {
        auto& gp = pools_[next_layer][g];
        auto& sel = inflight_selected_pages_[g];

        // Preserve sink + recent pages if sel somehow exceeds ram_slots (never chop off tail recent pages!)
        if (static_cast<int32_t>(sel.size()) > gp.ram_slots) {
            int32_t keep_tail = std::min<int32_t>(cfg_.recent_pages, gp.ram_slots / 2);
            int32_t keep_head = std::max<int32_t>(0, gp.ram_slots - keep_tail);
            std::vector<int32_t> trimmed;
            trimmed.reserve(gp.ram_slots);
            for (int32_t i = 0; i < keep_head; ++i) trimmed.push_back(sel[i]);
            for (size_t i = sel.size() - keep_tail; i < sel.size(); ++i) trimmed.push_back(sel[i]);
            sel = std::move(trimmed);
        }

        gp.cache.set_batch_protected(sel);
        std::vector<int32_t> miss_indices;
        inflight_slot_ids_[g].assign(sel.size(), -1);
        for (size_t i = 0; i < sel.size(); ++i) {
            stats_.total_page_requests += 1;
            if (gp.cache.peek_slot(sel[i]) >= 0) {
                auto acc = gp.cache.access(sel[i]);
                inflight_slot_ids_[g][i] = acc.slot_id;
                stats_.ram_hits += 1;
            } else {
                miss_indices.push_back(static_cast<int32_t>(i));
            }
        }

        for (int32_t idx : miss_indices) {
            int32_t pid = sel[idx];
            auto acc = gp.cache.access(pid);
            if (acc.evicted) {
                flush_page_if_needed(next_layer, g, acc.evicted_page_id, acc.slot_id);
            }
            inflight_slot_ids_[g][idx] = acc.slot_id;
            if (hybrid_nvme_) {
                uint64_t foff = disk_chunk_index(next_layer, g, pid) * static_cast<uint64_t>(chunk_disk_bytes_);
                io_reqs.push_back({foff, slot_ptr(gp, acc.slot_id)});
                stats_.async_prefetch_hits += 1;
                stats_.total_ssd_reads += 1;
                stats_.ssd_bytes_read += chunk_disk_bytes_;
            }
        }
        gp.cache.clear_batch_protected();
    }

    inflight_layer_ = next_layer;
    inflight_is_hint_ = false;
    if (hybrid_nvme_ && !io_reqs.empty()) {
        nvme_.submit_read_batch_async(std::move(io_reqs));
    }
    return static_cast<int>(io_reqs.size());
}

int MnemoKVEngine::prefetch_next_cross_step(int32_t current_layer) {
    if (!valid_ || !hybrid_nvme_) return 0;
    int32_t next_layer = current_layer + 1;
    if (next_layer < 0 || next_layer >= cfg_.num_layers) return 0;

    int32_t num_complete = seq_len_[next_layer] / cfg_.page_tokens;
    if (num_complete <= 0) return 0;

    drain_inflight_reads();

    const int32_t n_grp = cfg_.num_head_groups();
    std::vector<NvmeAsyncStore::ReadReq> io_reqs;
    constexpr int32_t MAX_PF_PER_GROUP = 12;
    constexpr int32_t MAX_NEIGHBOR_PF  = 6;

    const int32_t sink_end     = std::min(num_complete, cfg_.sink_pages);
    const int32_t recent_start = std::max(sink_end, num_complete - cfg_.recent_pages);

    for (int32_t g = 0; g < n_grp; ++g) {
        const auto& prev_sel = last_selected_pages_[next_layer][g];
        if (prev_sel.empty()) continue;

        auto& gp = pools_[next_layer][g];
        std::vector<int32_t> misses;
        misses.reserve(MAX_PF_PER_GROUP);

        auto try_add = [&](int32_t pid, int32_t limit) -> bool {
            if (static_cast<int32_t>(misses.size()) >= limit) return false;
            if (pid < 0 || pid >= num_complete) return false;
            if (gp.cache.peek_slot(pid) >= 0 || !gp.on_disk[pid]) return false;
            if (std::find(misses.begin(), misses.end(), pid) != misses.end()) return false;
            misses.push_back(pid);
            return true;
        };

        // 1) Re-warm any evicted pages from previous step's active set
        for (int32_t pid : prev_sel) {
            try_add(pid, MAX_PF_PER_GROUP);
        }

        // 2) Opportunistic 1-hop neighbor prefetch (pid+1, then pid-1) around dynamic attended pages
        //    strictly bounded by free cache headroom so we never evict pages from prev_sel.
        const int32_t headroom = gp.ram_slots - static_cast<int32_t>(prev_sel.size());
        if (headroom >= 4) {
            const int32_t nb_cap = std::min(MAX_NEIGHBOR_PF, headroom / 2);
            const int32_t target = std::min(MAX_PF_PER_GROUP, static_cast<int32_t>(misses.size()) + nb_cap);
            for (int32_t pid : prev_sel) {
                if (pid < sink_end || pid >= recent_start) continue;
                try_add(pid + 1, target);
                if (static_cast<int32_t>(misses.size()) >= target) break;
            }
            for (int32_t pid : prev_sel) {
                if (pid < sink_end || pid >= recent_start) continue;
                try_add(pid - 1, target);
                if (static_cast<int32_t>(misses.size()) >= target) break;
            }
        }

        if (misses.empty()) continue;

        std::vector<int32_t> prot = prev_sel;
        prot.insert(prot.end(), misses.begin(), misses.end());
        gp.cache.set_batch_protected(prot);
        for (int32_t pid : misses) {
            auto acc = gp.cache.access(pid);
            if (acc.evicted) {
                flush_page_if_needed(next_layer, g, acc.evicted_page_id, acc.slot_id);
            }
            uint64_t foff = disk_chunk_index(next_layer, g, pid) * static_cast<uint64_t>(chunk_disk_bytes_);
            io_reqs.push_back({foff, slot_ptr(gp, acc.slot_id)});
            stats_.async_prefetch_hits += 1;
            stats_.total_ssd_reads += 1;
            stats_.ssd_bytes_read += chunk_disk_bytes_;
        }
        gp.cache.clear_batch_protected();
    }

    if (!io_reqs.empty()) {
        inflight_layer_ = next_layer;
        inflight_is_hint_ = true;
        nvme_.submit_read_batch_async(std::move(io_reqs));
    }
    return static_cast<int>(io_reqs.size());
}

int MnemoKVEngine::attend_layer(
    int32_t layer,
    const float* q_rot_fp32,
    float* out_fp32,
    bool dense_override
) {
    if (!valid_ || layer < 0 || layer >= cfg_.num_layers) return -1;
    int32_t slen = seq_len_[layer];
    if (slen <= 0) {
        std::memset(out_fp32, 0, static_cast<size_t>(cfg_.hidden_size()) * sizeof(float));
        return 0;
    }

    const int32_t num_complete = slen / cfg_.page_tokens;
    const int32_t tail_toks    = slen % cfg_.page_tokens;
    const int32_t n_grp        = cfg_.num_head_groups();
    const int32_t hgs          = cfg_.head_group_size;
    const int32_t gqa          = cfg_.gqa_group_size();
    const int32_t d            = cfg_.head_dim;
    const int32_t qmode        = cfg_.kv_quant_mode;

    std::vector<std::vector<int32_t>> sel_pages(n_grp);
    std::vector<std::vector<int32_t>> sel_slots(n_grp);
    std::vector<uint8_t*> dense_temp_bufs;

    if (!dense_override && inflight_layer_ == layer && !inflight_is_hint_) {
        drain_inflight_reads();
        sel_pages = inflight_selected_pages_;
        sel_slots = inflight_slot_ids_;
    } else {
        drain_inflight_reads();
        if (num_complete > 0) {
            if (dense_override) {
                for (int32_t g = 0; g < n_grp; ++g) {
                    sel_pages[g].resize(num_complete);
                    for (int32_t p = 0; p < num_complete; ++p) sel_pages[g][p] = p;
                }
            } else {
                update_auto_policy(layer, num_complete);
                int32_t bp = compute_budget_pages(num_complete);
                const int32_t ram_cap_att = hybrid_nvme_ ? pools_[layer][0].ram_slots : 0;
                quest_.select_pages_per_group(layer, num_complete, q_rot_fp32, bp, sel_pages, pool_.get(), ram_cap_att);
                last_selected_pages_[layer] = sel_pages;
            }

            std::vector<NvmeAsyncStore::ReadReq> sync_reqs;
            for (int32_t g = 0; g < n_grp; ++g) {
                auto& gp = pools_[layer][g];
                auto& sp = sel_pages[g];
                sel_slots[g].assign(sp.size(), -1);

                if (hybrid_nvme_ && static_cast<int32_t>(sp.size()) > gp.ram_slots) {
                    for (size_t i = 0; i < sp.size(); ++i) {
                        int32_t sl = gp.cache.peek_slot(sp[i]);
                        if (sl >= 0) {
                            sel_slots[g][i] = sl;
                        } else {
                            uint8_t* tb = static_cast<uint8_t*>(NvmeAsyncStore::aligned_alloc_4k(chunk_disk_bytes_));
                            int32_t neg_idx = -2 - static_cast<int32_t>(dense_temp_bufs.size());
                            dense_temp_bufs.push_back(tb);
                            sel_slots[g][i] = neg_idx;
                            sync_reqs.push_back({disk_chunk_index(layer, g, sp[i]) * static_cast<uint64_t>(chunk_disk_bytes_), tb});
                        }
                    }
                } else {
                    if (static_cast<int32_t>(sp.size()) > gp.ram_slots) sp.resize(gp.ram_slots);
                    sel_slots[g].assign(sp.size(), -1);
                    gp.cache.set_batch_protected(sp);
                    std::vector<int32_t> miss_idx;
                    for (size_t i = 0; i < sp.size(); ++i) {
                        stats_.total_page_requests += 1;
                        if (gp.cache.peek_slot(sp[i]) >= 0) {
                            sel_slots[g][i] = gp.cache.access(sp[i]).slot_id;
                            stats_.ram_hits += 1;
                        } else {
                            miss_idx.push_back(static_cast<int32_t>(i));
                        }
                    }
                    for (int32_t idx : miss_idx) {
                        int32_t pid = sp[idx];
                        auto acc = gp.cache.access(pid);
                        if (acc.evicted) flush_page_if_needed(layer, g, acc.evicted_page_id, acc.slot_id);
                        sel_slots[g][idx] = acc.slot_id;
                        if (hybrid_nvme_) {
                            uint64_t foff = disk_chunk_index(layer, g, pid) * static_cast<uint64_t>(chunk_disk_bytes_);
                            sync_reqs.push_back({foff, slot_ptr(gp, acc.slot_id)});
                            stats_.sync_ssd_reads += 1;
                            stats_.total_ssd_reads += 1;
                            stats_.ssd_bytes_read += chunk_disk_bytes_;
                        }
                    }
                    gp.cache.clear_batch_protected();
                }
            }
            if (hybrid_nvme_ && !sync_reqs.empty()) {
                auto t0 = std::chrono::steady_clock::now();
                nvme_.read_batch_sync(sync_reqs);
                auto t1 = std::chrono::steady_clock::now();
                stats_.total_io_wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
        }
    }

    auto ta0 = std::chrono::steady_clock::now();
    std::vector<std::vector<PageSpan>> group_spans;
    build_peak_first_spans(layer, num_complete, tail_toks, sel_pages, sel_slots, dense_temp_bufs, group_spans);

    const int32_t n_kv = cfg_.num_kv_heads;
    const int32_t n_thr = pool_->size();
    int32_t q_sub = 1;
    if (n_thr > 1 && gqa >= 2) {
        if ((n_kv % n_thr) != 0) {
            int32_t g = std::gcd(n_kv, n_thr);
            q_sub = std::min<int32_t>(gqa, n_thr / g);
        } else if (n_thr > n_kv) {
            q_sub = std::min<int32_t>(gqa, n_thr / n_kv);
        }
    }
    const int32_t total_jobs = n_kv * q_sub;
    pool_->parallel_for(total_jobs, [&](int32_t j0, int32_t j1) {
        const float* q_ptrs[32];
        float*       o_ptrs[32];
        for (int32_t j = j0; j < j1; ++j) {
            int32_t kh  = j / q_sub;
            int32_t sub = j % q_sub;
            int32_t q_start = (gqa * sub) / q_sub;
            int32_t q_end   = (gqa * (sub + 1)) / q_sub;
            int32_t n_q = q_end - q_start;
            if (n_q <= 0) continue;
            int32_t g  = kh / hgs;
            int32_t lk = kh % hgs;
            for (int32_t qi = 0; qi < n_q; ++qi) {
                int32_t qh = kh * gqa + q_start + qi;
                q_ptrs[qi] = q_rot_fp32 + static_cast<size_t>(qh) * d;
                o_ptrs[qi] = out_fp32   + static_cast<size_t>(qh) * d;
            }
            sparse_gqa_attend_group_avx2(
                q_ptrs, o_ptrs, nullptr, n_q, qmode,
                lk, hgs, cfg_.page_tokens, d, 0.0f,
                group_spans[g].data(), static_cast<int32_t>(group_spans[g].size()),
                nullptr, nullptr, 0, 0
            );
        }
    });

    auto ta1 = std::chrono::steady_clock::now();
    stats_.total_attend_ms += std::chrono::duration<double, std::milli>(ta1 - ta0).count();

    for (auto* tb : dense_temp_bufs) NvmeAsyncStore::aligned_free_4k(tb);
    return 0;
}

int MnemoKVEngine::step_batch_fp32(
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
    return step_batch_impl(layer, pos0, n_tokens, q_rot_fp32, k_rot_fp32, v_fp32, out_fp32, kq_scale, dense_threshold, nullptr, 0);
}

int MnemoKVEngine::step_batch_qsa_fp32(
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
    return step_batch_impl(layer, pos0, n_tokens, q_rot_fp32, k_rot_fp32, v_fp32, out_fp32, kq_scale, dense_threshold, sel_cells, n_sel_per_tok);
}

int MnemoKVEngine::step_batch_mt_fp32(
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
    return step_batch_mt_impl(layer, pos0, n_tokens, q_rot_fp32, k_rot_fp32, v_fp32, out_fp32, kq_scale, dense_threshold, nullptr, 0, nullptr, ith, nth);
}

int MnemoKVEngine::step_batch_qsa_mt_fp32(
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
    return step_batch_mt_impl(layer, pos0, n_tokens, q_rot_fp32, k_rot_fp32, v_fp32, out_fp32, kq_scale, dense_threshold, sel_cells, n_sel_per_tok, nullptr, ith, nth);
}

int MnemoKVEngine::step_batch_sinks_mt_fp32(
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
    return step_batch_mt_impl(layer, pos0, n_tokens, q_rot_fp32, k_rot_fp32, v_fp32, out_fp32, kq_scale, dense_threshold, nullptr, 0, attn_sinks_fp32, ith, nth);
}

void MnemoKVEngine::build_peak_first_spans(
    int32_t layer,
    int32_t prior_complete,
    int32_t prior_tail,
    const std::vector<std::vector<int32_t>>& sel_pages,
    const std::vector<std::vector<int32_t>>& sel_slots,
    const std::vector<uint8_t*>& dense_temp_bufs,
    std::vector<std::vector<PageSpan>>& out_spans
) const {
    const int32_t n_grp = cfg_.num_head_groups();
    const int32_t pt    = cfg_.page_tokens;
    const int32_t sink_end     = std::min(cfg_.sink_pages, prior_complete);
    const int32_t recent_start = std::max(sink_end, prior_complete - cfg_.recent_pages);

    out_spans.resize(n_grp);
    for (int32_t g = 0; g < n_grp; ++g) {
        const auto& gp    = pools_[layer][g];
        const auto& sp    = sel_pages[g];
        const auto& slots = sel_slots[g];
        auto& spans       = out_spans[g];
        spans.clear();
        spans.reserve(slots.size() + (prior_tail > 0 ? 1 : 0));

        auto slot_to_ptr = [&](int32_t sl) -> const void* {
            return (sl >= 0) ? static_cast<const void*>(slot_ptr(gp, sl))
                             : static_cast<const void*>(dense_temp_bufs[static_cast<size_t>(-2 - sl)]);
        };

        // Peak-First Order (100% permutation-invariant softmax!):
        //   1) Partial tail page (most recent tokens!)
        if (prior_tail > 0) {
            spans.push_back({static_cast<const void*>(tail_pages_[layer][g]), prior_tail});
        }
        //   2) Recent window pages (newest first)
        for (int32_t i = static_cast<int32_t>(slots.size()) - 1; i >= 0; --i) {
            if (i < static_cast<int32_t>(sp.size()) && sp[i] >= recent_start) {
                spans.push_back({slot_to_ptr(slots[i]), pt});
            }
        }
        //   3) Attention sink pages (pos 0..63)
        for (size_t i = 0; i < slots.size(); ++i) {
            if (i < sp.size() && sp[i] < sink_end) {
                spans.push_back({slot_to_ptr(slots[i]), pt});
            }
        }
        //   4) Dynamic middle pages (now scanned with true peak m[q] already established!)
        for (size_t i = 0; i < slots.size(); ++i) {
            if (i < sp.size() && sp[i] >= sink_end && sp[i] < recent_start) {
                spans.push_back({slot_to_ptr(slots[i]), pt});
            }
        }
    }
}

void MnemoKVEngine::run_attend_worker(
    int32_t n_tokens,
    const float* q_rot_fp32,
    float* out_fp32,
    float kq_scale,
    const std::vector<std::vector<PageSpan>>& group_spans,
    const float* attn_sinks_fp32,
    int32_t ith,
    int32_t nth
) const {
    const int32_t n_qh  = cfg_.num_q_heads;
    const int32_t n_kv  = cfg_.num_kv_heads;
    const int32_t d     = cfg_.head_dim;
    const int32_t pt    = cfg_.page_tokens;
    const int32_t hgs   = cfg_.head_group_size;
    const int32_t gqa   = cfg_.gqa_group_size();
    const int32_t qmode = cfg_.kv_quant_mode;
    const size_t q_tok_stride = static_cast<size_t>(n_qh) * d;
    const int32_t eff_nth = std::max<int32_t>(1, nth);

    const float* q_ptrs[32];
    float*       o_ptrs[32];
    int32_t      itoks[32];
    float        sinks_local[32];

    if (n_tokens <= 4) {
        const int32_t base_jobs = n_tokens * n_kv;
        int32_t q_sub = 1;
        if (eff_nth > 1 && gqa >= 2) {
            if ((base_jobs % eff_nth) != 0) {
                int32_t g = std::gcd(base_jobs, eff_nth);
                q_sub = std::min<int32_t>(gqa, eff_nth / g);
            } else if (eff_nth > base_jobs) {
                q_sub = std::min<int32_t>(gqa, eff_nth / base_jobs);
            }
        }
        const int32_t total_jobs = base_jobs * q_sub;
        const int32_t j0 = (total_jobs * ith) / eff_nth;
        const int32_t j1 = (total_jobs * (ith + 1)) / eff_nth;
        for (int32_t j = j0; j < j1; ++j) {
            int32_t sub = j % q_sub;
            int32_t tk  = j / q_sub;
            int32_t t   = tk / n_kv;
            int32_t kh  = tk % n_kv;
            int32_t q_start = (gqa * sub) / q_sub;
            int32_t q_end   = (gqa * (sub + 1)) / q_sub;
            int32_t n_q = q_end - q_start;
            if (n_q <= 0) continue;
            int32_t g  = kh / hgs;
            int32_t lk = kh % hgs;
            for (int32_t qi = 0; qi < n_q; ++qi) {
                int32_t qh = kh * gqa + q_start + qi;
                q_ptrs[qi] = q_rot_fp32 + static_cast<size_t>(t) * q_tok_stride + static_cast<size_t>(qh) * d;
                o_ptrs[qi] = out_fp32   + static_cast<size_t>(t) * q_tok_stride + static_cast<size_t>(qh) * d;
                itoks[qi]  = t + 1;
                if (attn_sinks_fp32) sinks_local[qi] = attn_sinks_fp32[qh];
            }
            sparse_gqa_attend_group_avx2(
                q_ptrs, o_ptrs, itoks, n_q, qmode,
                lk, hgs, pt, d, kq_scale,
                group_spans[g].data(), static_cast<int32_t>(group_spans[g].size()),
                batch_k16_.data(), batch_v16_.data(), n_kv, kh,
                attn_sinks_fp32 ? sinks_local : nullptr
            );
        }
    } else {
        const int32_t tb = std::max<int32_t>(1, std::min<int32_t>(8, std::min<int32_t>(n_tokens, 32 / std::max<int32_t>(1, gqa))));
        const int32_t n_tiles = (n_tokens + tb - 1) / tb;
        const int32_t total_jobs = n_tiles * n_kv;
        const int32_t j0 = (total_jobs * ith) / eff_nth;
        const int32_t j1 = (total_jobs * (ith + 1)) / eff_nth;
        for (int32_t j = j0; j < j1; ++j) {
            int32_t tile = j / n_kv;
            int32_t kh   = j % n_kv;
            int32_t t0   = tile * tb;
            int32_t t1   = std::min(n_tokens, t0 + tb);
            int32_t g    = kh / hgs;
            int32_t lk   = kh % hgs;
            int32_t n_q  = 0;
            for (int32_t t = t0; t < t1; ++t) {
                for (int32_t q_off = 0; q_off < gqa; ++q_off) {
                    int32_t qh = kh * gqa + q_off;
                    q_ptrs[n_q] = q_rot_fp32 + static_cast<size_t>(t) * q_tok_stride + static_cast<size_t>(qh) * d;
                    o_ptrs[n_q] = out_fp32   + static_cast<size_t>(t) * q_tok_stride + static_cast<size_t>(qh) * d;
                    itoks[n_q]  = t + 1;
                    if (attn_sinks_fp32) sinks_local[n_q] = attn_sinks_fp32[qh];
                    n_q++;
                }
            }
            sparse_gqa_attend_group_avx2(
                q_ptrs, o_ptrs, itoks, n_q, qmode,
                lk, hgs, pt, d, kq_scale,
                group_spans[g].data(), static_cast<int32_t>(group_spans[g].size()),
                batch_k16_.data(), batch_v16_.data(), n_kv, kh,
                attn_sinks_fp32 ? sinks_local : nullptr,
                /*prefill_tiles=*/true
            );
        }
    }
}

int MnemoKVEngine::step_batch_mt_impl(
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
) {
    if (nth <= 1) {
        return step_batch_impl(layer, pos0, n_tokens, q_rot_fp32, k_rot_fp32, v_fp32, out_fp32, kq_scale, dense_threshold, sel_cells, n_sel_per_tok, attn_sinks_fp32);
    }

    const int32_t n_qh  = cfg_.num_q_heads;
    const int32_t n_kv  = cfg_.num_kv_heads;
    const int32_t d     = cfg_.head_dim;
    const int32_t pt    = cfg_.page_tokens;
    const int32_t n_grp = cfg_.num_head_groups();
    const size_t q_tok_stride  = static_cast<size_t>(n_qh) * d;
    const size_t kv_tok_stride = static_cast<size_t>(n_kv) * d;

    // ---- Phase 0 (ith == 0): Validate, convert batch K/V, prepare parallel Quest ----
    if (ith == 0) {
        mt_rc_ = 0;
        mt_need_quest_ = false;
        mt_reuse_step_ = false;
        mt_reuse_inflight_ = false;
        mt_dense_temp_bufs_.clear();

        if (!valid_ || layer < 0 || layer >= cfg_.num_layers || n_tokens <= 0 || pos0 < 0) {
            mt_rc_ = -1;
        } else if (pos0 + n_tokens > cfg_.max_seq_len) {
            mt_rc_ = -2;
        } else {
            if (seq_len_[layer] > pos0) {
                mt_rc_ = truncate_layer(layer, pos0);
            }
            if (mt_rc_ == 0 && seq_len_[layer] != pos0) {
                mt_rc_ = -3;
            }
        }

        if (mt_rc_ == 0) {
            const size_t total_q_elems  = static_cast<size_t>(n_tokens) * q_tok_stride;
            const size_t total_kv_elems = static_cast<size_t>(n_tokens) * kv_tok_stride;
            if (batch_k16_.size() < total_kv_elems) batch_k16_.resize(total_kv_elems);
            if (batch_v16_.size() < total_kv_elems) batch_v16_.resize(total_kv_elems);
            const float* k_src = k_rot_fp32;
            const float* v_src = v_fp32;
            if (cfg_.enable_hadamard) {
                if (had_q_.size() < total_q_elems)  had_q_.resize(total_q_elems);
                if (had_k_.size() < total_kv_elems) had_k_.resize(total_kv_elems);
                if (had_v_.size() < total_kv_elems) had_v_.resize(total_kv_elems);
                walsh_hadamard_rows_fp32(q_rot_fp32, had_q_.data(), n_tokens * n_qh, d);
                walsh_hadamard_rows_fp32(k_rot_fp32, had_k_.data(), n_tokens * n_kv, d);
                walsh_hadamard_rows_fp32(v_fp32,     had_v_.data(), n_tokens * n_kv, d);
                k_src = had_k_.data();
                v_src = had_v_.data();
            }
            fp32_to_fp16_vec(k_src, batch_k16_.data(), static_cast<int32_t>(total_kv_elems));
            fp32_to_fp16_vec(v_src, batch_v16_.data(), static_cast<int32_t>(total_kv_elems));

            const float* q_eff_p0 = cfg_.enable_hadamard ? had_q_.data() : q_rot_fp32;
            mt_prior_complete_ = pos0 / pt;
            mt_prior_tail_     = pos0 % pt;
            mt_use_dense_      = (dense_threshold > 0 && (pos0 + n_tokens) <= dense_threshold);
            mt_use_qsa_        = (!mt_use_dense_ && sel_cells != nullptr && n_sel_per_tok > 0);
            mt_sel_pages_.resize(n_grp);
            mt_sel_slots_.resize(n_grp);
            for (int32_t g = 0; g < n_grp; ++g) {
                mt_sel_pages_[g].clear();
                mt_sel_slots_[g].clear();
            }

            if (mt_prior_complete_ > 0) {
                if (!mt_use_dense_ && !mt_use_qsa_ && n_tokens == 1 && inflight_layer_ == layer && !inflight_is_hint_) {
                    mt_reuse_inflight_ = true;
                } else if (!mt_use_dense_ && !mt_use_qsa_) {
                    update_auto_policy(layer, mt_prior_complete_);
                    mt_budget_p_ = compute_budget_pages(mt_prior_complete_);
                    if (mt_prior_complete_ > mt_budget_p_) {
                        const float* q_last = q_eff_p0 + static_cast<size_t>(n_tokens - 1) * q_tok_stride;
                        bool can_reuse =
                            cfg_.step_reuse_interval > 1 &&
                            n_tokens <= 4 &&
                            reuse_countdown_[layer] > 0 &&
                            last_quest_prior_complete_[layer] == mt_prior_complete_ &&
                            !last_selected_pages_[layer].empty() &&
                            !last_selected_pages_[layer][0].empty();
                        if (can_reuse && cfg_.reuse_cosine_thresh > 0.0f) {
                            if (last_quest_q_valid_[layer] != 0) {
                                float mean_c = 0.0f, min_c = 0.0f;
                                query_cosine_stats_avx2(q_last, last_quest_q_[layer].data(), n_qh, d, &mean_c, &min_c);
                                can_reuse = (mean_c >= cfg_.reuse_cosine_thresh) &&
                                            (cfg_.reuse_min_head_cosine <= 0.0f || min_c >= cfg_.reuse_min_head_cosine);
                            } else {
                                can_reuse = false;
                            }
                        }
                        if (can_reuse) {
                            mt_reuse_step_ = true;
                            reuse_countdown_[layer] -= 1;
                        } else {
                            quest_.prepare_mt(layer, mt_prior_complete_, q_last, nth);
                            mt_need_quest_ = true;
                            if (n_tokens <= 4) {
                                reuse_countdown_[layer] = cfg_.step_reuse_interval - 1;
                                last_quest_prior_complete_[layer] = mt_prior_complete_;
                                std::memcpy(last_quest_q_[layer].data(), q_last, q_tok_stride * sizeof(float));
                                last_quest_q_valid_[layer] = 1;
                            } else {
                                reuse_countdown_[layer] = 0;
                                last_quest_prior_complete_[layer] = -1;
                                last_quest_q_valid_[layer] = 0;
                            }
                        }
                    } else {
                        reuse_countdown_[layer] = 0;
                        last_quest_prior_complete_[layer] = -1;
                        last_quest_q_valid_[layer] = 0;
                    }
                }
            }
        }
    }
    mt_barrier_.wait(nth);
    if (mt_rc_ != 0) return mt_rc_;

    // ---- Phase 1 (ALL nth threads): Parallel Q8 Quest scoring (2-Level Hierarchical at >=16K, else Flat 1-Level) ----
    if (mt_need_quest_) {
        if (quest_.is_hierarchical_active()) {
            quest_.score_coarse_mt_worker(layer, ith, nth);
            mt_barrier_.wait(nth);
            if (ith == 0) {
                quest_.select_coarse_candidates_mt(mt_prior_complete_, mt_budget_p_);
            }
            mt_barrier_.wait(nth);
            quest_.score_fine_mt_worker(layer, ith, nth);
            mt_barrier_.wait(nth);
        } else {
            quest_.score_mt_worker(layer, mt_prior_complete_, ith, nth);
            mt_barrier_.wait(nth);
        }
    }

    // ---- Phase 2 (ith == 0): Finalize page selection, cache lookup, NVMe I/O, peak-first spans ----
    if (ith == 0) {
        if (mt_prior_complete_ > 0) {
            if (mt_reuse_inflight_) {
                drain_inflight_reads();
                mt_sel_pages_ = inflight_selected_pages_;
                mt_sel_slots_ = inflight_slot_ids_;
            } else {
                drain_inflight_reads();
                if (mt_use_dense_) {
                    for (int32_t g = 0; g < n_grp; ++g) {
                        mt_sel_pages_[g].resize(mt_prior_complete_);
                        for (int32_t p = 0; p < mt_prior_complete_; ++p) mt_sel_pages_[g][p] = p;
                    }
                } else if (mt_use_qsa_) {
                    update_auto_policy(layer, mt_prior_complete_);
                    std::vector<int32_t> page_hits(mt_prior_complete_, 0);
                    const int32_t limit_cell = mt_prior_complete_ * pt;
                    const int32_t tok_step = (n_tokens > 32) ? std::max<int32_t>(1, n_tokens / 32) : 1;
                    for (int32_t t = 0; t < n_tokens; t += tok_step) {
                        const int32_t* row = sel_cells + static_cast<size_t>(t) * n_sel_per_tok;
                        for (int32_t i = 0; i < n_sel_per_tok; ++i) {
                            int32_t c = row[i];
                            if (c >= 0 && c < limit_cell) page_hits[c / pt] += 1;
                        }
                    }
                    if (n_tokens > 1 && ((n_tokens - 1) % tok_step) != 0) {
                        const int32_t* row = sel_cells + static_cast<size_t>(n_tokens - 1) * n_sel_per_tok;
                        for (int32_t i = 0; i < n_sel_per_tok; ++i) {
                            int32_t c = row[i];
                            if (c >= 0 && c < limit_cell) page_hits[c / pt] += 1;
                        }
                    }
                    std::vector<int32_t> qsa_pages;
                    qsa_pages.reserve(std::min<int32_t>(mt_prior_complete_, 256));
                    const int32_t sink_end     = std::min(mt_prior_complete_, cfg_.sink_pages);
                    const int32_t recent_start = std::max(sink_end, mt_prior_complete_ - cfg_.recent_pages);
                    for (int32_t p = 0; p < sink_end; ++p) qsa_pages.push_back(p);
                    for (int32_t p = recent_start; p < mt_prior_complete_; ++p) qsa_pages.push_back(p);

                    std::vector<std::pair<int32_t, int32_t>> scored;
                    scored.reserve(mt_prior_complete_);
                    for (int32_t p = sink_end; p < recent_start; ++p) {
                        if (page_hits[p] > 0) scored.emplace_back(page_hits[p], p);
                    }
                    const int32_t max_ram_slots = pools_[layer][0].ram_slots;
                    const int32_t qsa_target    = std::max<int32_t>(compute_budget_pages(mt_prior_complete_), 64);
                    const int32_t page_cap      = hybrid_nvme_ ? std::min(max_ram_slots, qsa_target) : qsa_target;
                    const int32_t dyn_cap       = std::max<int32_t>(0, page_cap - static_cast<int32_t>(qsa_pages.size()));
                    if (static_cast<int32_t>(scored.size()) > dyn_cap) {
                        std::partial_sort(
                            scored.begin(), scored.begin() + dyn_cap, scored.end(),
                            [](const std::pair<int32_t, int32_t>& a, const std::pair<int32_t, int32_t>& b) {
                                return (a.first != b.first) ? (a.first > b.first) : (a.second > b.second);
                            }
                        );
                        scored.resize(dyn_cap);
                    }
                    for (const auto& kv : scored) qsa_pages.push_back(kv.second);
                    std::sort(qsa_pages.begin(), qsa_pages.end());
                    for (int32_t g = 0; g < n_grp; ++g) mt_sel_pages_[g] = qsa_pages;
                } else if (mt_reuse_step_) {
                    mt_sel_pages_ = last_selected_pages_[layer];
                } else if (mt_need_quest_) {
                    const int32_t ram_cap = hybrid_nvme_ ? pools_[layer][0].ram_slots : 0;
                    quest_.finalize_select_mt(mt_prior_complete_, mt_budget_p_, mt_sel_pages_, ram_cap);
                    if (quest_.last_did_expand())  stats_.coverage_expansions += 1;
                    if (quest_.last_cov_warning()) stats_.coverage_warnings   += 1;
                    stats_.last_uncovered_mass_mean  = quest_.last_uncovered_mean();
                    stats_.last_uncovered_mass_worst = quest_.last_uncovered_worst();
                    if (!mt_sel_pages_.empty()) {
                        sparse_select_steps_ += 1;
                        sparse_select_pages_sum_ += static_cast<uint64_t>(mt_sel_pages_[0].size());
                        stats_.avg_selected_pages = static_cast<double>(sparse_select_pages_sum_) / static_cast<double>(sparse_select_steps_);
                    }
                    if (n_tokens >= 16) {
                        std::vector<std::vector<int32_t>> sel_first;
                        quest_.select_pages_per_group(layer, mt_prior_complete_, cfg_.enable_hadamard ? had_q_.data() : q_rot_fp32, mt_budget_p_, sel_first, nullptr, ram_cap);
                        for (int32_t g = 0; g < n_grp; ++g) {
                            int32_t cap = std::min(pools_[layer][g].ram_slots, std::max(mt_budget_p_, cfg_.expand_max_pages));
                            std::vector<int32_t> merged;
                            merged.reserve(mt_sel_pages_[g].size() + sel_first[g].size());
                            size_t ia = 0, ib = 0;
                            while (static_cast<int32_t>(merged.size()) < cap && (ia < mt_sel_pages_[g].size() || ib < sel_first[g].size())) {
                                if (ia < mt_sel_pages_[g].size()) {
                                    int32_t p = mt_sel_pages_[g][ia++];
                                    if (std::find(merged.begin(), merged.end(), p) == merged.end()) merged.push_back(p);
                                }
                                if (static_cast<int32_t>(merged.size()) < cap && ib < sel_first[g].size()) {
                                    int32_t p = sel_first[g][ib++];
                                    if (std::find(merged.begin(), merged.end(), p) == merged.end()) merged.push_back(p);
                                }
                            }
                            std::sort(merged.begin(), merged.end());
                            mt_sel_pages_[g] = std::move(merged);
                        }
                    }
                } else {
                    for (int32_t g = 0; g < n_grp; ++g) {
                        mt_sel_pages_[g].resize(mt_prior_complete_);
                        for (int32_t p = 0; p < mt_prior_complete_; ++p) mt_sel_pages_[g][p] = p;
                    }
                }

                if (n_tokens <= 4 && !mt_use_dense_) {
                    last_selected_pages_[layer] = mt_sel_pages_;
                }

                std::vector<NvmeAsyncStore::ReadReq> sync_reqs;
                for (int32_t g = 0; g < n_grp; ++g) {
                    auto& gp = pools_[layer][g];
                    auto& sp = mt_sel_pages_[g];
                    mt_sel_slots_[g].assign(sp.size(), -1);

                    const bool spill_temp = hybrid_nvme_ && static_cast<int32_t>(sp.size()) > gp.ram_slots;
                    if (spill_temp) {
                        for (size_t i = 0; i < sp.size(); ++i) {
                            int32_t sl = gp.cache.peek_slot(sp[i]);
                            if (sl >= 0) {
                                mt_sel_slots_[g][i] = sl;
                                stats_.total_page_requests += 1;
                                stats_.ram_hits += 1;
                            } else {
                                uint8_t* tb = static_cast<uint8_t*>(NvmeAsyncStore::aligned_alloc_4k(chunk_disk_bytes_));
                                int32_t neg_idx = -2 - static_cast<int32_t>(mt_dense_temp_bufs_.size());
                                mt_dense_temp_bufs_.push_back(tb);
                                mt_sel_slots_[g][i] = neg_idx;
                                sync_reqs.push_back({disk_chunk_index(layer, g, sp[i]) * static_cast<uint64_t>(chunk_disk_bytes_), tb});
                                stats_.total_page_requests += 1;
                                stats_.sync_ssd_reads += 1;
                                stats_.total_ssd_reads += 1;
                                stats_.ssd_bytes_read += chunk_disk_bytes_;
                            }
                        }
                    } else {
                        if (static_cast<int32_t>(sp.size()) > gp.ram_slots) sp.resize(gp.ram_slots);
                        mt_sel_slots_[g].assign(sp.size(), -1);
                        gp.cache.set_batch_protected(sp);
                        std::vector<int32_t> miss_idx;
                        for (size_t i = 0; i < sp.size(); ++i) {
                            stats_.total_page_requests += 1;
                            if (gp.cache.peek_slot(sp[i]) >= 0) {
                                mt_sel_slots_[g][i] = gp.cache.access(sp[i]).slot_id;
                                stats_.ram_hits += 1;
                            } else {
                                miss_idx.push_back(static_cast<int32_t>(i));
                            }
                        }
                        for (int32_t idx : miss_idx) {
                            int32_t pid = sp[idx];
                            auto acc = gp.cache.access(pid);
                            if (acc.evicted) flush_page_if_needed(layer, g, acc.evicted_page_id, acc.slot_id);
                            mt_sel_slots_[g][idx] = acc.slot_id;
                            if (hybrid_nvme_) {
                                uint64_t foff = disk_chunk_index(layer, g, pid) * static_cast<uint64_t>(chunk_disk_bytes_);
                                sync_reqs.push_back({foff, slot_ptr(gp, acc.slot_id)});
                                stats_.sync_ssd_reads += 1;
                                stats_.total_ssd_reads += 1;
                                stats_.ssd_bytes_read += chunk_disk_bytes_;
                            }
                        }
                        gp.cache.clear_batch_protected();
                    }
                }
                if (hybrid_nvme_ && !sync_reqs.empty()) {
                    auto t0 = std::chrono::steady_clock::now();
                    nvme_.read_batch_sync(sync_reqs);
                    auto t1 = std::chrono::steady_clock::now();
                    stats_.total_io_wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                }
            }
        }
        mt_ta0_ = std::chrono::steady_clock::now();
        build_peak_first_spans(layer, mt_prior_complete_, mt_prior_tail_, mt_sel_pages_, mt_sel_slots_, mt_dense_temp_bufs_, mt_group_spans_);
    }
    mt_barrier_.wait(nth);

    // ---- Phase 3 (ALL nth threads): Parallel GQA sparse attention ----
    const float* q_eff_mt = cfg_.enable_hadamard ? had_q_.data() : q_rot_fp32;
    run_attend_worker(n_tokens, q_eff_mt, out_fp32, kq_scale, mt_group_spans_, attn_sinks_fp32, ith, nth);
    mt_barrier_.wait(nth);

    // v4.2 Inverse Walsh-Hadamard transform on attention output (parallel across nth threads, H^-1 == H!)
    if (cfg_.enable_hadamard) {
        const int32_t total_out_rows = n_tokens * n_qh;
        const int32_t r0 = (total_out_rows * ith) / nth;
        const int32_t r1 = (total_out_rows * (ith + 1)) / nth;
        if (r1 > r0) {
            float* op = out_fp32 + static_cast<size_t>(r0) * d;
            walsh_hadamard_rows_fp32(op, op, r1 - r0, d);
        }
    }

    // ---- Phase 4 (ith == 0): Commit tokens, free temp buffers, launch async prefetch ----
    if (ith == 0) {
        auto ta1 = std::chrono::steady_clock::now();
        stats_.total_attend_ms += std::chrono::duration<double, std::milli>(ta1 - mt_ta0_).count();

        for (auto* tb : mt_dense_temp_bufs_) NvmeAsyncStore::aligned_free_4k(tb);
        mt_dense_temp_bufs_.clear();

        for (int32_t t = 0; t < n_tokens; ++t) {
            int rc = append_token_fp16(
                layer,
                batch_k16_.data() + static_cast<size_t>(t) * kv_tok_stride,
                batch_v16_.data() + static_cast<size_t>(t) * kv_tok_stride
            );
            if (rc != 0) {
                mt_rc_ = rc;
                break;
            }
        }

        if (mt_rc_ == 0 && n_tokens <= 4 && !mt_use_dense_ && !mt_reuse_step_ && cfg_.enable_cross_step_prefetch && hybrid_nvme_ && layer + 1 < cfg_.num_layers) {
            prefetch_next_cross_step(layer);
        }
    }
    mt_barrier_.wait(nth);
    return mt_rc_;
}

int MnemoKVEngine::step_batch_impl(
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
    const float* attn_sinks_fp32
) {
    if (!valid_ || layer < 0 || layer >= cfg_.num_layers || n_tokens <= 0 || pos0 < 0) return -1;
    if (pos0 + n_tokens > cfg_.max_seq_len) return -2;

    if (seq_len_[layer] > pos0) {
        int rc = truncate_layer(layer, pos0);
        if (rc != 0) return rc;
    }
    if (seq_len_[layer] != pos0) {
        return -3;
    }

    const int32_t n_qh = cfg_.num_q_heads;
    const int32_t n_kv = cfg_.num_kv_heads;
    const int32_t d    = cfg_.head_dim;
    const int32_t pt   = cfg_.page_tokens;
    const int32_t n_grp = cfg_.num_head_groups();
    const size_t q_tok_stride  = static_cast<size_t>(n_qh) * d;
    const size_t kv_tok_stride = static_cast<size_t>(n_kv) * d;

    const size_t total_q_elems  = static_cast<size_t>(n_tokens) * q_tok_stride;
    const size_t total_kv_elems = static_cast<size_t>(n_tokens) * kv_tok_stride;
    if (batch_k16_.size() < total_kv_elems) batch_k16_.resize(total_kv_elems);
    if (batch_v16_.size() < total_kv_elems) batch_v16_.resize(total_kv_elems);
    const float* q_eff = q_rot_fp32;
    const float* k_src = k_rot_fp32;
    const float* v_src = v_fp32;
    if (cfg_.enable_hadamard) {
        if (had_q_.size() < total_q_elems)  had_q_.resize(total_q_elems);
        if (had_k_.size() < total_kv_elems) had_k_.resize(total_kv_elems);
        if (had_v_.size() < total_kv_elems) had_v_.resize(total_kv_elems);
        walsh_hadamard_rows_fp32(q_rot_fp32, had_q_.data(), n_tokens * n_qh, d);
        walsh_hadamard_rows_fp32(k_rot_fp32, had_k_.data(), n_tokens * n_kv, d);
        walsh_hadamard_rows_fp32(v_fp32,     had_v_.data(), n_tokens * n_kv, d);
        q_eff = had_q_.data();
        k_src = had_k_.data();
        v_src = had_v_.data();
    }
    fp32_to_fp16_vec(k_src, batch_k16_.data(), static_cast<int32_t>(total_kv_elems));
    fp32_to_fp16_vec(v_src, batch_v16_.data(), static_cast<int32_t>(total_kv_elems));

    const int32_t prior_complete = pos0 / pt;
    const int32_t prior_tail     = pos0 % pt;
    const bool use_dense = (dense_threshold > 0 && (pos0 + n_tokens) <= dense_threshold);
    const bool use_qsa   = (!use_dense && sel_cells != nullptr && n_sel_per_tok > 0);

    std::vector<std::vector<int32_t>> sel_pages(n_grp);
    std::vector<std::vector<int32_t>> sel_slots(n_grp);
    std::vector<uint8_t*> dense_temp_bufs;

    if (prior_complete > 0) {
        if (!use_dense && !use_qsa && n_tokens == 1 && inflight_layer_ == layer && !inflight_is_hint_) {
            drain_inflight_reads();
            sel_pages = inflight_selected_pages_;
            sel_slots = inflight_slot_ids_;
        } else {
            // Wait for any cross-step hint prefetch first (0 ms when overlapped with prior layer's FFN!)
            drain_inflight_reads();
            if (use_dense) {
                for (int32_t g = 0; g < n_grp; ++g) {
                    sel_pages[g].resize(prior_complete);
                    for (int32_t p = 0; p < prior_complete; ++p) sel_pages[g][p] = p;
                }
            } else if (use_qsa) {
                // Native QSA density-ranked page selection:
                // QSA selects scattered fine-grained cells (e.g. 2048 cells = 512 4-tok pools).
                // Projecting every single cell onto 32-tok pages without ranking can touch ~80% of pages;
                // ranking pages by QSA cell hit density and capping to <= ram_slots keeps exact hot blocks
                // in RAM with ~90%+ cache hit rate and zero temp-buffer SSD thrashing!
                update_auto_policy(layer, prior_complete);
                std::vector<int32_t> page_hits(prior_complete, 0);
                const int32_t limit_cell = prior_complete * pt;
                // For large prefill batches, sample evenly across the ubatch (always including first & last token)
                const int32_t tok_step = (n_tokens > 32) ? std::max<int32_t>(1, n_tokens / 32) : 1;
                for (int32_t t = 0; t < n_tokens; t += tok_step) {
                    const int32_t* row = sel_cells + static_cast<size_t>(t) * n_sel_per_tok;
                    for (int32_t i = 0; i < n_sel_per_tok; ++i) {
                        int32_t c = row[i];
                        if (c >= 0 && c < limit_cell) {
                            page_hits[c / pt] += 1;
                        }
                    }
                }
                if (n_tokens > 1 && ((n_tokens - 1) % tok_step) != 0) {
                    const int32_t* row = sel_cells + static_cast<size_t>(n_tokens - 1) * n_sel_per_tok;
                    for (int32_t i = 0; i < n_sel_per_tok; ++i) {
                        int32_t c = row[i];
                        if (c >= 0 && c < limit_cell) {
                            page_hits[c / pt] += 1;
                        }
                    }
                }
                std::vector<int32_t> qsa_pages;
                qsa_pages.reserve(std::min<int32_t>(prior_complete, 256));
                const int32_t sink_end     = std::min(prior_complete, cfg_.sink_pages);
                const int32_t recent_start = std::max(sink_end, prior_complete - cfg_.recent_pages);
                for (int32_t p = 0; p < sink_end; ++p) qsa_pages.push_back(p);
                for (int32_t p = recent_start; p < prior_complete; ++p) qsa_pages.push_back(p);

                std::vector<std::pair<int32_t, int32_t>> scored;
                scored.reserve(prior_complete);
                for (int32_t p = sink_end; p < recent_start; ++p) {
                    if (page_hits[p] > 0) {
                        scored.emplace_back(page_hits[p], p);
                    }
                }
                const int32_t max_ram_slots = pools_[layer][0].ram_slots;
                const int32_t qsa_target    = std::max<int32_t>(compute_budget_pages(prior_complete), 64);
                const int32_t page_cap      = hybrid_nvme_ ? std::min(max_ram_slots, qsa_target) : qsa_target;
                const int32_t dyn_cap       = std::max<int32_t>(0, page_cap - static_cast<int32_t>(qsa_pages.size()));
                if (static_cast<int32_t>(scored.size()) > dyn_cap) {
                    std::partial_sort(
                        scored.begin(), scored.begin() + dyn_cap, scored.end(),
                        [](const std::pair<int32_t, int32_t>& a, const std::pair<int32_t, int32_t>& b) {
                            return (a.first != b.first) ? (a.first > b.first) : (a.second > b.second);
                        }
                    );
                    scored.resize(dyn_cap);
                }
                for (const auto& kv : scored) qsa_pages.push_back(kv.second);
                std::sort(qsa_pages.begin(), qsa_pages.end());
                for (int32_t g = 0; g < n_grp; ++g) {
                    sel_pages[g] = qsa_pages;
                }
            } else {
                update_auto_policy(layer, prior_complete);
                int32_t bp = compute_budget_pages(prior_complete);
                const float* q_last = q_eff + static_cast<size_t>(n_tokens - 1) * q_tok_stride;
                bool can_reuse =
                    cfg_.step_reuse_interval > 1 &&
                    n_tokens <= 4 &&
                    prior_complete > bp &&
                    reuse_countdown_[layer] > 0 &&
                    last_quest_prior_complete_[layer] == prior_complete &&
                    !last_selected_pages_[layer].empty() &&
                    !last_selected_pages_[layer][0].empty();
                if (can_reuse && cfg_.reuse_cosine_thresh > 0.0f) {
                    if (last_quest_q_valid_[layer] != 0) {
                        float mean_c = 0.0f, min_c = 0.0f;
                        query_cosine_stats_avx2(q_last, last_quest_q_[layer].data(), n_qh, d, &mean_c, &min_c);
                        can_reuse = (mean_c >= cfg_.reuse_cosine_thresh) &&
                                    (cfg_.reuse_min_head_cosine <= 0.0f || min_c >= cfg_.reuse_min_head_cosine);
                    } else {
                        can_reuse = false;
                    }
                }
                if (can_reuse) {
                    sel_pages = last_selected_pages_[layer];
                    reuse_countdown_[layer] -= 1;
                } else {
                    const int32_t ram_cap = hybrid_nvme_ ? pools_[layer][0].ram_slots : 0;
                    quest_.select_pages_per_group(layer, prior_complete, q_last, bp, sel_pages, pool_.get(), ram_cap);
                    if (prior_complete > bp) {
                        if (quest_.last_did_expand())  stats_.coverage_expansions += 1;
                        if (quest_.last_cov_warning()) stats_.coverage_warnings   += 1;
                        stats_.last_uncovered_mass_mean  = quest_.last_uncovered_mean();
                        stats_.last_uncovered_mass_worst = quest_.last_uncovered_worst();
                        if (!sel_pages.empty()) {
                            sparse_select_steps_ += 1;
                            sparse_select_pages_sum_ += static_cast<uint64_t>(sel_pages[0].size());
                            stats_.avg_selected_pages = static_cast<double>(sparse_select_pages_sum_) / static_cast<double>(sparse_select_steps_);
                        }
                    }
                    if (n_tokens <= 4 && prior_complete > bp) {
                        reuse_countdown_[layer] = cfg_.step_reuse_interval - 1;
                        last_quest_prior_complete_[layer] = prior_complete;
                        std::memcpy(last_quest_q_[layer].data(), q_last, q_tok_stride * sizeof(float));
                        last_quest_q_valid_[layer] = 1;
                    } else {
                        reuse_countdown_[layer] = 0;
                        last_quest_prior_complete_[layer] = -1;
                        last_quest_q_valid_[layer] = 0;
                    }
                    if (n_tokens >= 16) {
                        std::vector<std::vector<int32_t>> sel_first;
                        quest_.select_pages_per_group(layer, prior_complete, q_eff, bp, sel_first, pool_.get(), ram_cap);
                        for (int32_t g = 0; g < n_grp; ++g) {
                            int32_t cap = std::min(pools_[layer][g].ram_slots, std::max(bp, cfg_.expand_max_pages));
                            std::vector<int32_t> merged;
                            merged.reserve(sel_pages[g].size() + sel_first[g].size());
                            size_t ia = 0, ib = 0;
                            while (static_cast<int32_t>(merged.size()) < cap && (ia < sel_pages[g].size() || ib < sel_first[g].size())) {
                                if (ia < sel_pages[g].size()) {
                                    int32_t p = sel_pages[g][ia++];
                                    if (std::find(merged.begin(), merged.end(), p) == merged.end()) merged.push_back(p);
                                }
                                if (static_cast<int32_t>(merged.size()) < cap && ib < sel_first[g].size()) {
                                    int32_t p = sel_first[g][ib++];
                                    if (std::find(merged.begin(), merged.end(), p) == merged.end()) merged.push_back(p);
                                }
                            }
                            std::sort(merged.begin(), merged.end());
                            sel_pages[g] = std::move(merged);
                        }
                    }
                }
            }

            if (n_tokens <= 4 && !use_dense) {
                last_selected_pages_[layer] = sel_pages;
            }

            std::vector<NvmeAsyncStore::ReadReq> sync_reqs;
            for (int32_t g = 0; g < n_grp; ++g) {
                auto& gp = pools_[layer][g];
                auto& sp = sel_pages[g];
                sel_slots[g].assign(sp.size(), -1);

                const bool spill_temp = hybrid_nvme_ && static_cast<int32_t>(sp.size()) > gp.ram_slots;
                if (spill_temp) {
                    for (size_t i = 0; i < sp.size(); ++i) {
                        int32_t sl = gp.cache.peek_slot(sp[i]);
                        if (sl >= 0) {
                            sel_slots[g][i] = sl;
                            stats_.total_page_requests += 1;
                            stats_.ram_hits += 1;
                        } else {
                            uint8_t* tb = static_cast<uint8_t*>(NvmeAsyncStore::aligned_alloc_4k(chunk_disk_bytes_));
                            int32_t neg_idx = -2 - static_cast<int32_t>(dense_temp_bufs.size());
                            dense_temp_bufs.push_back(tb);
                            sel_slots[g][i] = neg_idx;
                            sync_reqs.push_back({disk_chunk_index(layer, g, sp[i]) * static_cast<uint64_t>(chunk_disk_bytes_), tb});
                            stats_.total_page_requests += 1;
                            stats_.sync_ssd_reads += 1;
                            stats_.total_ssd_reads += 1;
                            stats_.ssd_bytes_read += chunk_disk_bytes_;
                        }
                    }
                } else {
                    if (static_cast<int32_t>(sp.size()) > gp.ram_slots) sp.resize(gp.ram_slots);
                    sel_slots[g].assign(sp.size(), -1);
                    gp.cache.set_batch_protected(sp);
                    std::vector<int32_t> miss_idx;
                    for (size_t i = 0; i < sp.size(); ++i) {
                        stats_.total_page_requests += 1;
                        if (gp.cache.peek_slot(sp[i]) >= 0) {
                            sel_slots[g][i] = gp.cache.access(sp[i]).slot_id;
                            stats_.ram_hits += 1;
                        } else {
                            miss_idx.push_back(static_cast<int32_t>(i));
                        }
                    }
                    for (int32_t idx : miss_idx) {
                        int32_t pid = sp[idx];
                        auto acc = gp.cache.access(pid);
                        if (acc.evicted) flush_page_if_needed(layer, g, acc.evicted_page_id, acc.slot_id);
                        sel_slots[g][idx] = acc.slot_id;
                        if (hybrid_nvme_) {
                            uint64_t foff = disk_chunk_index(layer, g, pid) * static_cast<uint64_t>(chunk_disk_bytes_);
                            sync_reqs.push_back({foff, slot_ptr(gp, acc.slot_id)});
                            stats_.sync_ssd_reads += 1;
                            stats_.total_ssd_reads += 1;
                            stats_.ssd_bytes_read += chunk_disk_bytes_;
                        }
                    }
                    gp.cache.clear_batch_protected();
                }
            }
            if (hybrid_nvme_ && !sync_reqs.empty()) {
                auto t0 = std::chrono::steady_clock::now();
                nvme_.read_batch_sync(sync_reqs);
                auto t1 = std::chrono::steady_clock::now();
                stats_.total_io_wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
        }
    }

    auto ta0 = std::chrono::steady_clock::now();
    std::vector<std::vector<PageSpan>> group_spans;
    build_peak_first_spans(layer, prior_complete, prior_tail, sel_pages, sel_slots, dense_temp_bufs, group_spans);

    const int32_t n_thr = pool_->size();
    if (n_thr > 1) {
        pool_->parallel_for(n_thr, [&](int32_t t0, int32_t t1) {
            for (int32_t t = t0; t < t1; ++t) {
                run_attend_worker(n_tokens, q_eff, out_fp32, kq_scale, group_spans, attn_sinks_fp32, t, n_thr);
            }
        });
    } else {
        run_attend_worker(n_tokens, q_eff, out_fp32, kq_scale, group_spans, attn_sinks_fp32, 0, 1);
    }
    if (cfg_.enable_hadamard) {
        walsh_hadamard_rows_fp32(out_fp32, out_fp32, n_tokens * n_qh, d);
    }

    auto ta1 = std::chrono::steady_clock::now();
    stats_.total_attend_ms += std::chrono::duration<double, std::milli>(ta1 - ta0).count();

    for (auto* tb : dense_temp_bufs) NvmeAsyncStore::aligned_free_4k(tb);

    // 5. Commit all `n_tokens` into KV pages & Quest index (flushing evicted pages cleanly BEFORE next read!)
    for (int32_t t = 0; t < n_tokens; ++t) {
        int rc = append_token_fp16(
            layer,
            batch_k16_.data() + static_cast<size_t>(t) * kv_tok_stride,
            batch_v16_.data() + static_cast<size_t>(t) * kv_tok_stride
        );
        if (rc != 0) return rc;
    }

    // 6. Auto exact-fallback cross-step async NVMe prefetch for layer+1 BEFORE returning to Layer L's FFN/MoE!
    // Supports both single-token decode AND speculative MTP verify steps (1 <= n_tokens <= 4).
    if (n_tokens <= 4 && !use_dense && cfg_.enable_cross_step_prefetch && hybrid_nvme_ && layer + 1 < cfg_.num_layers) {
        prefetch_next_cross_step(layer);
    }

    return 0;
}


// =====================================================================================================================
// persistent KV state for prefix snapshots (llama-server slot save/restore and the NVMe prompt cache).
// Format v1 (little-endian): StateHeader, then per layer: int32 seq_len, per group: complete pages (chunk bytes each)
// [+ tail page if seq_len % page_tokens], then QuestIndex::export_layer(n_pages).
// =====================================================================================================================
namespace {
struct StateHeader {
    char     magic[4];      // "MNKV"
    uint32_t version;       // 1
    int32_t  num_layers, num_q_heads, num_kv_heads, head_dim, page_tokens, head_group_size, kv_quant_mode, hadamard;
    uint64_t chunk_bytes;
    int32_t  max_seq_len, reserved;
};
template <class T> inline void put(std::vector<uint8_t>& o, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v); o.insert(o.end(), p, p + sizeof(T));
}
}

int MnemoKVEngine::save_state(std::vector<uint8_t>& out) {
    if (!valid_) return -1;
    drain_inflight_reads();
    StateHeader h{};
    std::memcpy(h.magic, "MNKV", 4); h.version = 1;
    h.num_layers = cfg_.num_layers; h.num_q_heads = cfg_.num_q_heads; h.num_kv_heads = cfg_.num_kv_heads;
    h.head_dim = cfg_.head_dim; h.page_tokens = cfg_.page_tokens; h.head_group_size = cfg_.head_group_size;
    h.kv_quant_mode = cfg_.kv_quant_mode; h.hadamard = cfg_.enable_hadamard ? 1 : 0;
    h.chunk_bytes = chunk_disk_bytes_; h.max_seq_len = cfg_.max_seq_len;
    put(out, h);
    const int32_t pt = cfg_.page_tokens, n_grp = cfg_.num_head_groups();
    uint8_t* stage = nullptr; size_t stage_pages = 0;
    for (int32_t L = 0; L < cfg_.num_layers; ++L) {
        const int32_t sl = seq_len_[L];
        put(out, sl);
        const int32_t n_complete = sl / pt;
        const bool has_tail = (sl % pt) != 0;
        for (int32_t g = 0; g < n_grp; ++g) {
            auto& gp = pools_[L][g];
            // batch-read pages that live only on the NVMe slab
            std::vector<int32_t> miss;
            for (int32_t p = 0; p < n_complete; ++p) if (gp.cache.peek_slot(p) < 0) miss.push_back(p);
            if (!miss.empty()) {
                if (!hybrid_nvme_) { if (stage) NvmeAsyncStore::aligned_free_4k(stage); return -3; }
                if (miss.size() > stage_pages) {
                    if (stage) NvmeAsyncStore::aligned_free_4k(stage);
                    stage = static_cast<uint8_t*>(NvmeAsyncStore::aligned_alloc_4k(miss.size() * chunk_disk_bytes_));
                    stage_pages = miss.size();
                }
                std::vector<NvmeAsyncStore::ReadReq> reqs;
                for (size_t i = 0; i < miss.size(); ++i) {
                    if (!gp.on_disk[miss[i]]) { NvmeAsyncStore::aligned_free_4k(stage); return -4; }
                    reqs.push_back({disk_chunk_index(L, g, miss[i]) * static_cast<uint64_t>(chunk_disk_bytes_), stage + i * chunk_disk_bytes_});
                }
                if (!nvme_.read_batch_sync(reqs)) { NvmeAsyncStore::aligned_free_4k(stage); return -5; }
            }
            size_t mi = 0;
            for (int32_t p = 0; p < n_complete; ++p) {
                const int32_t s = gp.cache.peek_slot(p);
                const uint8_t* src = (s >= 0) ? slot_ptr(gp, s) : (stage + (mi++) * chunk_disk_bytes_);
                out.insert(out.end(), src, src + chunk_disk_bytes_);
            }
            if (has_tail) out.insert(out.end(), tail_pages_[L][g], tail_pages_[L][g] + chunk_disk_bytes_);
        }
        quest_.export_layer(L, n_complete + (has_tail ? 1 : 0), out);
    }
    if (stage) NvmeAsyncStore::aligned_free_4k(stage);
    return 0;
}

int MnemoKVEngine::load_state(const uint8_t* data, size_t size) {
    if (!valid_) return -1;
    if (size < sizeof(StateHeader)) return -2;
    StateHeader h{};
    std::memcpy(&h, data, sizeof(h));
    if (std::memcmp(h.magic, "MNKV", 4) != 0 || h.version != 1) return -2;
    if (h.num_layers != cfg_.num_layers || h.num_q_heads != cfg_.num_q_heads || h.num_kv_heads != cfg_.num_kv_heads ||
        h.head_dim != cfg_.head_dim || h.page_tokens != cfg_.page_tokens || h.head_group_size != cfg_.head_group_size ||
        h.kv_quant_mode != cfg_.kv_quant_mode || h.hadamard != (cfg_.enable_hadamard ? 1 : 0) ||
        h.chunk_bytes != chunk_disk_bytes_) {
        return -6;  // snapshot produced with an incompatible KV configuration
    }
    reset();
    const uint8_t* p = data + sizeof(h);
    const uint8_t* end = data + size;
    const int32_t pt = cfg_.page_tokens, n_grp = cfg_.num_head_groups();
    for (int32_t L = 0; L < cfg_.num_layers; ++L) {
        if (p + sizeof(int32_t) > end) { reset(); return -7; }
        int32_t sl; std::memcpy(&sl, p, sizeof(sl)); p += sizeof(sl);
        if (sl < 0 || sl > cfg_.max_seq_len) { reset(); return -8; }
        const int32_t n_complete = sl / pt;
        const bool has_tail = (sl % pt) != 0;
        const size_t need = static_cast<size_t>(n_grp) * (static_cast<size_t>(n_complete) + (has_tail ? 1 : 0)) * chunk_disk_bytes_;
        if (p + need > end) { reset(); return -9; }
        for (int32_t g = 0; g < n_grp; ++g) {
            auto& gp = pools_[L][g];
            for (int32_t pg = 0; pg < n_complete; ++pg) {
                const int32_t aged_out = pg - cfg_.recent_pages;   // same pin/unpin order as append_token_fp16
                if (aged_out >= cfg_.sink_pages) gp.cache.unpin_page(aged_out);
                auto ins = gp.cache.pin_page(pg);
                if (ins.evicted) flush_page_if_needed(L, g, ins.evicted_page_id, ins.slot_id);
                std::memcpy(slot_ptr(gp, ins.slot_id), p, chunk_disk_bytes_);
                p += chunk_disk_bytes_;
            }
            if (has_tail) { std::memcpy(tail_pages_[L][g], p, chunk_disk_bytes_); p += chunk_disk_bytes_; }
        }
        const int32_t n_pages = n_complete + (has_tail ? 1 : 0);
        if (p + quest_.layer_export_bytes(n_pages) > end) { reset(); return -10; }
        p += quest_.import_layer(L, n_pages, n_complete, p);
        seq_len_[L] = sl;
    }
    return (p == end) ? 0 : -11;
}

} // namespace mnemo_kv
