#include "mneme_kv/kv_engine.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace mneme_kv {

MnemeKVEngine::MnemeKVEngine(const EngineConfig& cfg) : cfg_(cfg) {
    if (cfg_.num_layers <= 0 || cfg_.num_q_heads <= 0 || cfg_.num_kv_heads <= 0 ||
        cfg_.head_dim <= 0 || cfg_.page_tokens <= 0 || cfg_.max_seq_len <= 0 ||
        (cfg_.num_q_heads % cfg_.num_kv_heads) != 0 ||
        (cfg_.num_kv_heads % cfg_.head_group_size) != 0) {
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

    // Open NVMe slab file if hybrid mode
    if (hybrid_nvme_) {
        uint64_t total_chunks = static_cast<uint64_t>(cfg_.num_layers) * n_grp * max_p;
        if (!nvme_.open(cfg_.nvme_slab_path, total_chunks, chunk_disk_bytes_)) {
            valid_ = false;
            return;
        }
    }

    // Determine RAM slot capacity per (layer, head_group)
    int32_t ram_slots = max_p;
    if (hybrid_nvme_) {
        int32_t pinned_min = cfg_.sink_pages + cfg_.recent_pages + 2;
        int32_t desired = static_cast<int32_t>(std::lround(max_p * cfg_.ram_fraction));
        ram_slots = std::clamp(desired, pinned_min, max_p);
    }

    AdaptivePageCache::Policy init_pol = AdaptivePageCache::Policy::LRU;
    if (cfg_.eviction_mode == MNEME_KV_EVICT_S3FIFO) {
        init_pol = AdaptivePageCache::Policy::S3FIFO;
    }
    stats_.active_eviction_policy = static_cast<int32_t>(init_pol);

    pools_.resize(cfg_.num_layers);
    tail_pages_.resize(cfg_.num_layers);
    seq_len_.assign(cfg_.num_layers, 0);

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

MnemeKVEngine::~MnemeKVEngine() {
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

void MnemeKVEngine::reset() {
    if (!valid_) return;
    if (hybrid_nvme_ && inflight_layer_ >= 0) {
        nvme_.wait_read_batch();
    }
    inflight_layer_ = -1;
    quest_.reset();
    std::fill(seq_len_.begin(), seq_len_.end(), 0);
    for (int32_t L = 0; L < cfg_.num_layers; ++L) {
        for (int32_t g = 0; g < cfg_.num_head_groups(); ++g) {
            pools_[L][g].cache.reset();
            std::fill(pools_[L][g].on_disk.begin(), pools_[L][g].on_disk.end(), uint8_t{0});
            std::memset(tail_pages_[L][g], 0, chunk_disk_bytes_);
        }
    }
    reset_stats();
}

void MnemeKVEngine::reset_stats() {
    int32_t pol = stats_.active_eviction_policy;
    std::memset(&stats_, 0, sizeof(stats_));
    stats_.active_eviction_policy = pol;
}

int MnemeKVEngine::truncate(int32_t new_seq_len) {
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

int MnemeKVEngine::truncate_layer(int32_t layer, int32_t new_seq_len) {
    if (!valid_ || layer < 0 || layer >= cfg_.num_layers) return -1;
    if (new_seq_len < 0) new_seq_len = 0;

    if (hybrid_nvme_ && inflight_layer_ >= 0) {
        nvme_.wait_read_batch();
        inflight_layer_ = -1;
    }

    int32_t old_len = seq_len_[layer];
    if (new_seq_len >= old_len) return 0;

    const int32_t pt  = cfg_.page_tokens;
    const int32_t hgs = cfg_.head_group_size;
    const int32_t d   = cfg_.head_dim;
    const int32_t n_grp = cfg_.num_head_groups();
    const size_t head_stride = static_cast<size_t>(pt) * d;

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

    // If truncating inside a previously completed page `new_complete`, restore it into tail_pages_ first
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

    // Drop invalidated complete pages [new_complete .. old_complete - 1]
    for (int32_t g = 0; g < n_grp; ++g) {
        auto& gp = pools_[layer][g];
        for (int32_t p = new_complete; p < old_complete; ++p) {
            gp.cache.remove_page(p);
            gp.on_disk[p] = 0;
        }
    }

    quest_.invalidate_from(layer, new_complete);

    if (new_tail > 0) {
        // Recompute Quest min/max for partial page `new_complete` from tokens [0 .. new_tail - 1]
        std::vector<uint16_t> tok_k(static_cast<size_t>(cfg_.num_kv_heads) * d);
        for (int32_t t = 0; t < new_tail; ++t) {
            for (int32_t g = 0; g < n_grp; ++g) {
                const uint16_t* chunk = reinterpret_cast<const uint16_t*>(tail_pages_[layer][g]);
                for (int32_t lk = 0; lk < hgs; ++lk) {
                    int32_t kh = g * hgs + lk;
                    const uint16_t* src_k = chunk + static_cast<size_t>(lk) * head_stride + static_cast<size_t>(t) * d;
                    std::memcpy(tok_k.data() + static_cast<size_t>(kh) * d, src_k, static_cast<size_t>(d) * sizeof(uint16_t));
                }
            }
            quest_.update_token_fp16(layer, new_complete, t == 0, tok_k.data());
        }
    } else {
        for (int32_t g = 0; g < n_grp; ++g) {
            std::memset(tail_pages_[layer][g], 0, chunk_disk_bytes_);
        }
    }

    // Restore recent-window pins for [max(sink_pages, new_complete - recent_pages) .. new_complete - 1]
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

int32_t MnemeKVEngine::compute_budget_pages(int32_t num_complete_pages) const {
    int32_t min_p = cfg_.sink_pages + cfg_.recent_pages + 1;
    int32_t b = static_cast<int32_t>(std::lround(num_complete_pages * cfg_.attn_budget_frac));
    return std::max(min_p, b);
}

void MnemeKVEngine::update_auto_policy(int32_t layer, int32_t num_complete_pages) {
    if (cfg_.eviction_mode != MNEME_KV_EVICT_AUTO || !hybrid_nvme_) return;
    int32_t budget_p = compute_budget_pages(num_complete_pages);
    int32_t ram_cap  = pools_[layer][0].cache.capacity();
    // Empirical Pareto rule: LRU wins by +1.5..+2.4 pp when ram_cap >= 1.25 * budget; S3-FIFO prevents thrashing below!
    auto target = (ram_cap >= static_cast<int32_t>(std::ceil(budget_p * 1.25f)))
                      ? AdaptivePageCache::Policy::LRU
                      : AdaptivePageCache::Policy::S3FIFO;
    for (int32_t g = 0; g < cfg_.num_head_groups(); ++g) {
        pools_[layer][g].cache.set_policy(target);
    }
    stats_.active_eviction_policy = static_cast<int32_t>(target);
}

void MnemeKVEngine::flush_page_if_needed(int32_t layer, int32_t group, int32_t page_id, int32_t slot_id) {
    if (!hybrid_nvme_ || page_id < 0) return;
    auto& gp = pools_[layer][group];
    if (gp.on_disk[page_id]) return; // Immutable page already persisted on NVMe! Zero write amplification!
    uint64_t idx = disk_chunk_index(layer, group, page_id);
    if (nvme_.write_chunk_sync(idx, slot_ptr(gp, slot_id))) {
        gp.on_disk[page_id] = 1;
        stats_.total_ssd_writes += 1;
        stats_.ssd_bytes_written += chunk_disk_bytes_;
    }
}

int MnemeKVEngine::append_token_fp16(int32_t layer, const uint16_t* k_fp16, const uint16_t* v_fp16) {
    if (!valid_ || layer < 0 || layer >= cfg_.num_layers) return -1;
    int32_t pos = seq_len_[layer];
    if (pos >= cfg_.max_seq_len) return -2;

    const int32_t page_id = pos / cfg_.page_tokens;
    const int32_t tok_in_page = pos % cfg_.page_tokens;
    const int32_t hgs = cfg_.head_group_size;
    const int32_t pt  = cfg_.page_tokens;
    const int32_t d   = cfg_.head_dim;
    const size_t kv_plane_elems = static_cast<size_t>(hgs) * pt * d;
    const size_t head_stride    = static_cast<size_t>(pt) * d;

    // 1. Update Quest min/max bounding box in RAM
    quest_.update_token_fp16(layer, page_id, tok_in_page == 0, k_fp16);

    // 2. Write token K/V into partial tail page for each coalesced head_group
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

    seq_len_[layer] = pos + 1;

    // 3. If page is now complete, commit it into RAM cache (pinned in sink/recent), flushing any evicted victim!
    if (tok_in_page + 1 == pt) {
        for (int32_t g = 0; g < cfg_.num_head_groups(); ++g) {
            auto& gp = pools_[layer][g];
            // Unpin page that just aged out of the recent window (never unpin sink pages!)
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

int MnemeKVEngine::append_token_fp32(int32_t layer, const float* k_fp32, const float* v_fp32) {
    if (!valid_) return -1;
    int32_t elems = cfg_.num_kv_heads * cfg_.head_dim;
    fp32_to_fp16_vec(k_fp32, scratch_k16_.data(), elems);
    fp32_to_fp16_vec(v_fp32, scratch_v16_.data(), elems);
    return append_token_fp16(layer, scratch_k16_.data(), scratch_v16_.data());
}

int MnemeKVEngine::prefetch_next_mid(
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

int MnemeKVEngine::prefetch_next_from_q(int32_t next_layer, const float* q_hat_rot_fp32) {
    if (!valid_ || next_layer < 0 || next_layer >= cfg_.num_layers) return 0;

    // Drain any prior unconsumed prefetch cleanly
    if (hybrid_nvme_ && inflight_layer_ >= 0) {
        stats_.total_io_wait_ms += nvme_.wait_read_batch();
        inflight_layer_ = -1;
    }

    int32_t num_complete = seq_len_[next_layer] / cfg_.page_tokens;
    if (num_complete <= 0) return 0;

    update_auto_policy(next_layer, num_complete);
    int32_t budget_p = compute_budget_pages(num_complete);
    quest_.select_pages_per_group(next_layer, num_complete, q_hat_rot_fp32, budget_p, inflight_selected_pages_);

    const int32_t n_grp = cfg_.num_head_groups();
    inflight_slot_ids_.resize(n_grp);
    std::vector<NvmeAsyncStore::ReadReq> io_reqs;

    for (int32_t g = 0; g < n_grp; ++g) {
        auto& gp = pools_[next_layer][g];
        auto& sel = inflight_selected_pages_[g];

        // Safety clamp if RAM cap is smaller than selected budget
        if (static_cast<int32_t>(sel.size()) > gp.ram_slots) {
            sel.resize(gp.ram_slots);
        }

        // Phase 1: Protect the entire batch, then touch hits FIRST so misses can never evict hits or earlier misses!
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

        // Phase 2: Allocate slots for misses, flush dirty victims, and queue zero-copy async NVMe reads!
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
    if (hybrid_nvme_ && !io_reqs.empty()) {
        nvme_.submit_read_batch_async(std::move(io_reqs));
    }
    return static_cast<int>(io_reqs.size());
}

int MnemeKVEngine::attend_layer(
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

    // 1. Resolve which pages to attend & ensure they are resident in RAM
    std::vector<std::vector<int32_t>> sel_pages(n_grp);
    std::vector<std::vector<int32_t>> sel_slots(n_grp);

    // Optional scratch buffer only if dense_override=true in hybrid NVMe mode
    std::vector<uint8_t*> dense_temp_bufs;

    if (!dense_override && inflight_layer_ == layer) {
        // Consume prefetched pages from SpecQ_Q4_Mid! Wait on dedicated I/O thread (0 ms if overlapped!)
        if (hybrid_nvme_) {
            stats_.total_io_wait_ms += nvme_.wait_read_batch();
        }
        sel_pages = inflight_selected_pages_;
        sel_slots = inflight_slot_ids_;
        inflight_layer_ = -1;
    } else {
        if (hybrid_nvme_ && inflight_layer_ >= 0) {
            stats_.total_io_wait_ms += nvme_.wait_read_batch();
            inflight_layer_ = -1;
        }
        if (num_complete > 0) {
            if (dense_override) {
                for (int32_t g = 0; g < n_grp; ++g) {
                    sel_pages[g].resize(num_complete);
                    for (int32_t p = 0; p < num_complete; ++p) sel_pages[g][p] = p;
                }
            } else {
                update_auto_policy(layer, num_complete);
                int32_t bp = compute_budget_pages(num_complete);
                quest_.select_pages_per_group(layer, num_complete, q_rot_fp32, bp, sel_pages);
            }

            std::vector<NvmeAsyncStore::ReadReq> sync_reqs;
            for (int32_t g = 0; g < n_grp; ++g) {
                auto& gp = pools_[layer][g];
                auto& sp = sel_pages[g];
                sel_slots[g].assign(sp.size(), -1);

                if (dense_override && hybrid_nvme_ && num_complete > gp.ram_slots) {
                    // Dense verification mode over NVMe: read misses into aligned temporary buffers without thrashing RAM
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

    // 2. Build PageSpan lists per head_group and run AVX2 sparse GQA attention across KV heads in parallel!
    auto ta0 = std::chrono::steady_clock::now();
    std::vector<std::vector<PageSpan>> group_spans(n_grp);
    for (int32_t g = 0; g < n_grp; ++g) {
        auto& gp = pools_[layer][g];
        auto& spans = group_spans[g];
        spans.reserve(sel_slots[g].size() + (tail_toks > 0 ? 1 : 0));
        for (int32_t sl : sel_slots[g]) {
            const uint8_t* ptr = (sl >= 0) ? slot_ptr(gp, sl) : dense_temp_bufs[static_cast<size_t>(-2 - sl)];
            spans.push_back({reinterpret_cast<const uint16_t*>(ptr), cfg_.page_tokens});
        }
        if (tail_toks > 0) {
            spans.push_back({reinterpret_cast<const uint16_t*>(tail_pages_[layer][g]), tail_toks});
        }
    }

    // Parallelize over ALL Q-heads (uses all 8 physical cores even for GQA with 4 KV heads!)
    pool_->parallel_for(cfg_.num_q_heads, [&](int32_t qh0, int32_t qh1) {
        for (int32_t qh = qh0; qh < qh1; ++qh) {
            int32_t kh = qh / gqa;
            int32_t g  = kh / hgs;
            int32_t lk = kh % hgs;
            const float* q_ptr = q_rot_fp32 + static_cast<size_t>(qh) * d;
            float* o_ptr       = out_fp32   + static_cast<size_t>(qh) * d;
            sparse_gqa_attend_q_head_avx2(
                q_ptr, lk, hgs, cfg_.page_tokens, d,
                group_spans[g].data(), static_cast<int32_t>(group_spans[g].size()),
                o_ptr
            );
        }
    });

    auto ta1 = std::chrono::steady_clock::now();
    stats_.total_attend_ms += std::chrono::duration<double, std::milli>(ta1 - ta0).count();

    for (auto* tb : dense_temp_bufs) NvmeAsyncStore::aligned_free_4k(tb);
    return 0;
}

int MnemeKVEngine::step_batch_fp32(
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
    const int32_t hgs  = cfg_.head_group_size;
    const int32_t gqa  = cfg_.gqa_group_size();
    const size_t q_tok_stride  = static_cast<size_t>(n_qh) * d;
    const size_t kv_tok_stride = static_cast<size_t>(n_kv) * d;

    // 1. Convert current batch K/V to fp16 in contiguous scratch buffer (zero risk of self-eviction during attend!)
    const size_t total_kv_elems = static_cast<size_t>(n_tokens) * kv_tok_stride;
    if (batch_k16_.size() < total_kv_elems) batch_k16_.resize(total_kv_elems);
    if (batch_v16_.size() < total_kv_elems) batch_v16_.resize(total_kv_elems);
    fp32_to_fp16_vec(k_rot_fp32, batch_k16_.data(), static_cast<int32_t>(total_kv_elems));
    fp32_to_fp16_vec(v_fp32,     batch_v16_.data(), static_cast<int32_t>(total_kv_elems));

    // 2. Resolve prior pages [0 .. pos0 - 1]
    const int32_t prior_complete = pos0 / pt;
    const int32_t prior_tail     = pos0 % pt;
    const bool use_dense = (dense_threshold > 0 && (pos0 + n_tokens) <= dense_threshold);

    std::vector<std::vector<int32_t>> sel_pages(n_grp);
    std::vector<std::vector<int32_t>> sel_slots(n_grp);
    std::vector<uint8_t*> dense_temp_bufs;

    if (prior_complete > 0) {
        if (!use_dense && n_tokens == 1 && inflight_layer_ == layer) {
            if (hybrid_nvme_) stats_.total_io_wait_ms += nvme_.wait_read_batch();
            sel_pages = inflight_selected_pages_;
            sel_slots = inflight_slot_ids_;
            inflight_layer_ = -1;
        } else {
            if (hybrid_nvme_ && inflight_layer_ >= 0) {
                stats_.total_io_wait_ms += nvme_.wait_read_batch();
                inflight_layer_ = -1;
            }
            if (use_dense) {
                for (int32_t g = 0; g < n_grp; ++g) {
                    sel_pages[g].resize(prior_complete);
                    for (int32_t p = 0; p < prior_complete; ++p) sel_pages[g][p] = p;
                }
            } else {
                update_auto_policy(layer, prior_complete);
                int32_t bp = compute_budget_pages(prior_complete);
                // Use last query in batch (and blend with first query if batch >= 16) for chunk-wide Quest selection
                const float* q_last = q_rot_fp32 + static_cast<size_t>(n_tokens - 1) * q_tok_stride;
                quest_.select_pages_per_group(layer, prior_complete, q_last, bp, sel_pages);
                if (n_tokens >= 16) {
                    std::vector<std::vector<int32_t>> sel_first;
                    quest_.select_pages_per_group(layer, prior_complete, q_rot_fp32, bp, sel_first);
                    for (int32_t g = 0; g < n_grp; ++g) {
                        int32_t cap = std::min(pools_[layer][g].ram_slots, bp);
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

            std::vector<NvmeAsyncStore::ReadReq> sync_reqs;
            for (int32_t g = 0; g < n_grp; ++g) {
                auto& gp = pools_[layer][g];
                auto& sp = sel_pages[g];
                sel_slots[g].assign(sp.size(), -1);

                if (use_dense && hybrid_nvme_ && prior_complete > gp.ram_slots) {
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

    // 3. Build shared prior PageSpan lists (selected complete pages + partial pre-batch tail page)
    auto ta0 = std::chrono::steady_clock::now();
    std::vector<std::vector<PageSpan>> group_spans(n_grp);
    for (int32_t g = 0; g < n_grp; ++g) {
        auto& gp = pools_[layer][g];
        auto& spans = group_spans[g];
        spans.reserve(sel_slots[g].size() + (prior_tail > 0 ? 1 : 0));
        for (int32_t sl : sel_slots[g]) {
            const uint8_t* ptr = (sl >= 0) ? slot_ptr(gp, sl) : dense_temp_bufs[static_cast<size_t>(-2 - sl)];
            spans.push_back({reinterpret_cast<const uint16_t*>(ptr), pt});
        }
        if (prior_tail > 0) {
            spans.push_back({reinterpret_cast<const uint16_t*>(tail_pages_[layer][g]), prior_tail});
        }
    }

    // 4. Parallel exact causal online-softmax across all (token, q_head) pairs!
    const int32_t total_jobs = n_tokens * n_qh;
    pool_->parallel_for(total_jobs, [&](int32_t j0, int32_t j1) {
        for (int32_t j = j0; j < j1; ++j) {
            int32_t t  = j / n_qh;
            int32_t qh = j % n_qh;
            int32_t kh = qh / gqa;
            int32_t g  = kh / hgs;
            int32_t lk = kh % hgs;
            const float* q_ptr = q_rot_fp32 + static_cast<size_t>(t) * q_tok_stride + static_cast<size_t>(qh) * d;
            float* o_ptr       = out_fp32   + static_cast<size_t>(t) * q_tok_stride + static_cast<size_t>(qh) * d;
            sparse_gqa_attend_q_head_avx2_ex(
                q_ptr, lk, hgs, pt, d, kq_scale,
                group_spans[g].data(), static_cast<int32_t>(group_spans[g].size()),
                batch_k16_.data(), batch_v16_.data(), n_kv, kh, t + 1,
                o_ptr
            );
        }
    });

    auto ta1 = std::chrono::steady_clock::now();
    stats_.total_attend_ms += std::chrono::duration<double, std::milli>(ta1 - ta0).count();

    for (auto* tb : dense_temp_bufs) NvmeAsyncStore::aligned_free_4k(tb);

    // 5. Commit all `n_tokens` into KV pages & Quest index (flushing evicted pages to NVMe once)
    for (int32_t t = 0; t < n_tokens; ++t) {
        int rc = append_token_fp16(
            layer,
            batch_k16_.data() + static_cast<size_t>(t) * kv_tok_stride,
            batch_v16_.data() + static_cast<size_t>(t) * kv_tok_stride
        );
        if (rc != 0) return rc;
    }
    return 0;
}

} // namespace mneme_kv
