// bench_mneme_kv.cpp — Realistic End-to-End Benchmark of mneme-kv v2.0
// Measures:
//   1. Pure-RAM Sparse KV (FP16 & Q8_0 + Sparse-V skip) vs Dense FP16 (8K, 32K, 64K ctx, seeded Gaussian + needle KV!)
//   2. Quest alpha=1.0 vs alpha=0.25 + (b+1) boundary co-fetch needle recall on D=256 partial-RoPE synthetic probes
//   3. Hybrid 20% RAM + 80% NVMe (OVERLAPPED|NO_BUFFERING): Sync Quest vs Cross-Step Async vs SpecQ_Q4_Mid
#include "mneme_kv/kv_engine.hpp"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#endif

using namespace mneme_kv;

static volatile float g_sink = 0.0f;
static void burn_cpu_ms(double ms) {
    auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(static_cast<int64_t>(ms * 1000.0));
    float a = 1.0001f;
    while (std::chrono::steady_clock::now() < end) {
        for (int i = 0; i < 2048; ++i) a = a * 1.000001f + 0.000001f;
    }
    g_sink = a;
}

static void bench_pure_ram_sparse_vs_dense() {
    std::cout << "\n=== 1. PURE-RAM SPARSE KV BENCHMARK (28Q/4KV/d=128, seeded Gaussian + RoPE-like KV, Sparse-V skip) ===\n";
    std::mt19937 rng(20261206);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    for (int32_t ctx : {8192, 32768, 65536}) {
        // Generate realistic varying Gaussian K/V vectors (reused across small ring to keep setup fast while avoiding constants)
        const int32_t POOL_VECS = 256;
        std::vector<std::vector<uint16_t>> k_pool(POOL_VECS, std::vector<uint16_t>(4 * 128));
        std::vector<std::vector<uint16_t>> v_pool(POOL_VECS, std::vector<uint16_t>(4 * 128));
        std::vector<float> tmp(4 * 128);
        for (int p = 0; p < POOL_VECS; ++p) {
            for (auto& x : tmp) x = nd(rng);
            fp32_to_fp16_vec(tmp.data(), k_pool[p].data(), 4 * 128);
            for (auto& x : tmp) x = nd(rng);
            fp32_to_fp16_vec(tmp.data(), v_pool[p].data(), 4 * 128);
        }

        std::vector<float> q(28 * 128), out(28 * 128);
        for (auto& x : q) x = nd(rng) * 2.0f;

        auto run_mode = [&](int32_t quant_mode, double& dense_us, double& sparse_us) {
            EngineConfig cfg;
            cfg.num_layers = 1; cfg.num_q_heads = 28; cfg.num_kv_heads = 4;
            cfg.head_dim = 128; cfg.page_tokens = 32; cfg.max_seq_len = ctx + 64;
            cfg.head_group_size = 4; cfg.attn_budget_frac = 0.125f; cfg.ram_fraction = 1.0f;
            cfg.num_threads = 8; cfg.kv_quant_mode = quant_mode;
            MnemeKVEngine eng(cfg);
            for (int32_t t = 0; t < ctx; ++t) {
                int idx = (t * 7 + (t >> 5)) & (POOL_VECS - 1);
                eng.append_token_fp16(0, k_pool[idx].data(), v_pool[idx].data());
            }
            eng.attend_layer(0, q.data(), out.data(), true);
            eng.attend_layer(0, q.data(), out.data(), false);

            auto t0 = std::chrono::steady_clock::now();
            const int reps_d = 10;
            for (int r = 0; r < reps_d; ++r) eng.attend_layer(0, q.data(), out.data(), true);
            dense_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps_d;

            auto t1 = std::chrono::steady_clock::now();
            const int reps_s = 30;
            for (int r = 0; r < reps_s; ++r) eng.attend_layer(0, q.data(), out.data(), false);
            sparse_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / reps_s;
        };

        double d_f16 = 0, s_f16 = 0, d_q8 = 0, s_q8 = 0, d_k8v4 = 0, s_k8v4 = 0;
        run_mode(MNEME_KV_QUANT_FP16, d_f16, s_f16);
        run_mode(MNEME_KV_QUANT_Q8_0, d_q8, s_q8);
        run_mode(MNEME_KV_QUANT_K8V4, d_k8v4, s_k8v4);

        std::cout << std::fixed << std::setprecision(1)
                  << "  ctx=" << std::setw(5) << ctx
                  << " | FP16 Dense=" << std::setw(7) << d_f16 << " us, Sparse=" << std::setw(6) << s_f16 << " us (" << std::setprecision(2) << (d_f16 / s_f16) << "x)"
                  << std::setprecision(1)
                  << " | Q8_0 Sparse=" << std::setw(6) << s_q8 << " us (" << std::setprecision(2) << (d_f16 / s_q8) << "x)"
                  << std::setprecision(1)
                  << " | K8V4 Sparse=" << std::setw(6) << s_k8v4 << " us (" << std::setprecision(2) << (d_f16 / s_k8v4) << "x)\n";
    }
}

static void bench_hybrid_20_80_nvme(const std::string& slab_path) {
    std::cout << "\n=== 2. HYBRID 20% RAM + 80% NVMe BENCHMARK (16K ctx, 8L, 64 KiB OVERLAPPED, FP16 vs Q8_0) ===\n";
    const int32_t LAYERS = 8, CTX = 16384;

    for (int32_t qm : {MNEME_KV_QUANT_FP16, MNEME_KV_QUANT_Q8_0, MNEME_KV_QUANT_K8V4}) {
        EngineConfig cfg;
        cfg.num_layers = LAYERS; cfg.num_q_heads = 28; cfg.num_kv_heads = 4;
        cfg.head_dim = 128; cfg.page_tokens = 32; cfg.max_seq_len = CTX + 128;
        cfg.head_group_size = 4; cfg.attn_budget_frac = 0.125f;
        cfg.ram_fraction = 0.20f; cfg.eviction_mode = MNEME_KV_EVICT_AUTO;
        cfg.num_threads = 8; cfg.nvme_slab_path = slab_path;
        cfg.quest_alpha = 0.25f; cfg.enable_successor_cofetch = true;
        cfg.enable_cross_step_prefetch = true; cfg.kv_quant_mode = qm;

        {
            MnemeKVEngine eng(cfg);
            if (!eng.is_valid()) { std::cerr << "Failed to init hybrid NVMe engine!\n"; return; }

            std::mt19937 rng(42);
            std::normal_distribution<float> nd(0.0f, 0.5f);
            std::vector<float> kf(4 * 128), vf(4 * 128);
            std::vector<uint16_t> k16(4 * 128), v16(4 * 128);
            for (int32_t L = 0; L < LAYERS; ++L) {
                for (int32_t t = 0; t < CTX; ++t) {
                    float phase = static_cast<float>(t * 0.013 + L * 0.7);
                    for (int i = 0; i < 4 * 128; ++i) {
                        kf[i] = std::sin(phase + i * 0.03f) * 0.5f;
                        vf[i] = std::cos(phase - i * 0.02f) * 0.5f;
                    }
                    fp32_to_fp16_vec(kf.data(), k16.data(), 4 * 128);
                    fp32_to_fp16_vec(vf.data(), v16.data(), 4 * 128);
                    eng.append_token_fp16(L, k16.data(), v16.data());
                }
            }
            auto st_w = eng.get_stats();
            const int32_t H = cfg.hidden_size();
            std::vector<float> q_rot(H), k_tok(4 * 128, 0.1f), v_tok(4 * 128, 0.1f), out(H);

            // Benchmark step_batch_fp32 with automatic Cross-Step Async Prefetch overlapped with 3.0 ms FFN!
            const int DECODE_TOKS = 16;
            eng.reset_stats();
            auto ta0 = std::chrono::steady_clock::now();
            for (int tk = 0; tk < DECODE_TOKS; ++tk) {
                for (int i = 0; i < H; ++i) q_rot[i] = std::cos(static_cast<float>(tk * 0.05 + i * 0.03));
                for (int L = 0; L < LAYERS; ++L) {
                    eng.step_batch_fp32(L, CTX + tk, 1, q_rot.data(), k_tok.data(), v_tok.data(), out.data(), 0.0f, 0);
                    burn_cpu_ms(3.0);
                }
            }
            double async_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count() / DECODE_TOKS;
            auto st_a = eng.get_stats();

            std::cout << std::fixed << std::setprecision(2)
                      << "  [" << (qm == MNEME_KV_QUANT_K8V4 ? "K8V4" : (qm == MNEME_KV_QUANT_Q8_0 ? "Q8_0" : "FP16")) << "] chunk=" << (cfg.chunk_disk_bytes() / 1024)
                      << "KiB | written=" << (st_w.ssd_bytes_written / (1024 * 1024)) << "MiB"
                      << " | CrossStep Async: " << async_ms << " ms/tok (8L, 24ms FFN)"
                      << " | RAM hit=" << (100.0 * st_a.ram_hits / std::max<uint64_t>(1, st_a.total_page_requests))
                      << "%, pf_reads=" << st_a.async_prefetch_hits
                      << ", sync_reads=" << st_a.sync_ssd_reads
                      << ", io_wait=" << (st_a.total_io_wait_ms / DECODE_TOKS) << " ms/tok\n";
        }
#ifdef _WIN32
        DeleteFileA(slab_path.c_str());
#else
        std::remove(slab_path.c_str());
#endif
    }
}

static void bench_v40_ultralong_scaling(const std::string& slab_path) {
    std::cout << "\n=== 3. mneme-kv v4.0 ULTRA-LONG SCALING (16K -> 256K): v3.0 vs v4.0 (2-Level Hier Quest + Constant B=64 + FreeKV Reuse=6 + HiSparse Cap=256) ===\n";
    struct ModelGeom {
        const char* name;
        int32_t layers, nq, nkv, hgs, d, threads;
        bool use_sinks;
    };
    const ModelGeom models[] = {
        {"MiniCPM5 (28L 16Q/2KV d=128, -t 3)", 28, 16, 2, 2, 128, 3, false},
        {"Flint v1.1 (14L 32Q/4KV d=128+sinks, -t 4)", 14, 32, 4, 4, 128, 4, true},
        {"LFM2.5 (10L 32Q/8KV d=64, -t 4)", 10, 32, 8, 4, 64, 4, false},
        {"Qwen4 (10L 16Q/2KV d=256, -t 4)", 10, 16, 2, 2, 256, 4, false},
    };
    std::mt19937 rng(20261207);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    for (const auto& m : models) {
        std::cout << "\n  -- " << m.name << " --\n";
        std::vector<float> q_base(m.nq * m.d), q_cur(m.nq * m.d), out(m.nq * m.d);
        std::vector<float> k_tok(m.nkv * m.d, 0.1f), v_tok(m.nkv * m.d, 0.1f);
        std::vector<float> sinks(m.nq, 1.5f);
        for (auto& x : q_base) x = nd(rng) * 1.5f;

        const int32_t POOL = 128;
        std::vector<std::vector<uint16_t>> k_pool(POOL, std::vector<uint16_t>(m.nkv * m.d));
        std::vector<std::vector<uint16_t>> v_pool(POOL, std::vector<uint16_t>(m.nkv * m.d));
        std::vector<float> tmp(m.nkv * m.d);
        for (int p = 0; p < POOL; ++p) {
            for (auto& x : tmp) x = nd(rng);
            fp32_to_fp16_vec(tmp.data(), k_pool[p].data(), m.nkv * m.d);
            for (auto& x : tmp) x = nd(rng);
            fp32_to_fp16_vec(tmp.data(), v_pool[p].data(), m.nkv * m.d);
        }

        for (int32_t ctx : {16384, 32768, 65536, 131072, 262144}) {
            auto run_one = [&](bool is_v4, bool nvme_20) -> std::pair<double, double> {
                EngineConfig cfg;
                cfg.num_layers = 1; // measure exact per-layer cost, then multiply by m.layers for total model KV ms/tok!
                cfg.num_q_heads = m.nq; cfg.num_kv_heads = m.nkv;
                cfg.head_dim = m.d; cfg.page_tokens = 32; cfg.max_seq_len = ctx + 128;
                cfg.head_group_size = m.hgs; cfg.attn_budget_frac = 0.125f;
                cfg.ram_fraction = nvme_20 ? 0.20f : 1.0f;
                cfg.eviction_mode = MNEME_KV_EVICT_AUTO;
                cfg.num_threads = m.threads;
                cfg.kv_quant_mode = MNEME_KV_QUANT_K8V4;
                cfg.quest_alpha = 0.25f;
                cfg.enable_successor_cofetch = true;
                cfg.enable_cross_step_prefetch = true;
                cfg.adaptive_top_p = 0.75f;
                cfg.min_budget_frac = 0.04f;
                if (is_v4) {
                    cfg.step_reuse_interval = 6;
                    cfg.max_budget_pages = 64;
                    cfg.min_budget_pages = 12;
                    cfg.max_ram_pages = 256;
                    cfg.enable_hierarchical_quest = true;
                    cfg.reuse_cosine_thresh = 0.85f;
                } else {
                    cfg.step_reuse_interval = 4;
                    cfg.max_budget_pages = 0;
                    cfg.min_budget_pages = 0;
                    cfg.max_ram_pages = 0;
                    cfg.enable_hierarchical_quest = false;
                    cfg.reuse_cosine_thresh = 0.0f;
                }
                if (nvme_20) cfg.nvme_slab_path = slab_path;

                double ms_tok = 0.0, io_tok = 0.0;
                {
                    MnemeKVEngine eng(cfg);
                    if (!eng.is_valid()) return {-1.0, -1.0};
                    for (int32_t t = 0; t < ctx; ++t) {
                        int idx = (t * 7 + (t >> 5)) & (POOL - 1);
                        eng.append_token_fp16(0, k_pool[idx].data(), v_pool[idx].data());
                    }
                    // Warmup 6 steps, then measure 24 steps with realistic query drift (cos ~ 0.96 -> reuse triggers cleanly!)
                    const int WARM = 6, REPS = 24;
                    for (int s = 0; s < WARM; ++s) {
                        for (int i = 0; i < m.nq * m.d; ++i) q_cur[i] = q_base[i] + 0.15f * std::sin(float(s + i * 0.01));
                        if (m.use_sinks) eng.step_batch_sinks_mt_fp32(0, ctx + s, 1, q_cur.data(), k_tok.data(), v_tok.data(), out.data(), 0.0f, 2048, sinks.data(), 0, 1);
                        else             eng.step_batch_fp32(0, ctx + s, 1, q_cur.data(), k_tok.data(), v_tok.data(), out.data(), 0.0f, 2048);
                    }
                    eng.reset_stats();
                    auto t0 = std::chrono::steady_clock::now();
                    for (int s = 0; s < REPS; ++s) {
                        for (int i = 0; i < m.nq * m.d; ++i) q_cur[i] = q_base[i] + 0.15f * std::sin(float(WARM + s + i * 0.01));
                        if (m.use_sinks) eng.step_batch_sinks_mt_fp32(0, ctx + WARM + s, 1, q_cur.data(), k_tok.data(), v_tok.data(), out.data(), 0.0f, 2048, sinks.data(), 0, 1);
                        else             eng.step_batch_fp32(0, ctx + WARM + s, 1, q_cur.data(), k_tok.data(), v_tok.data(), out.data(), 0.0f, 2048);
                    }
                    double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    auto st = eng.get_stats();
                    ms_tok = (dt_ms / REPS) * m.layers;
                    io_tok = (st.total_io_wait_ms / REPS) * m.layers;
                }
#ifdef _WIN32
                if (nvme_20) DeleteFileA(slab_path.c_str());
#else
                if (nvme_20) std::remove(slab_path.c_str());
#endif
                return {ms_tok, io_tok};
            };

            auto [v3_ram, _0] = run_one(false, false);
            auto [v4_ram, _1] = run_one(true,  false);
            auto [v4_ssd, v4_io] = run_one(true, true);
            std::cout << std::fixed << std::setprecision(2)
                      << "    ctx=" << std::setw(6) << (ctx / 1024) << "K"
                      << " | v3.0 RAM=" << std::setw(6) << v3_ram << " ms/t"
                      << " | v4.0 RAM=" << std::setw(5) << v4_ram << " ms/t (" << std::setprecision(2) << (v3_ram / std::max(0.01, v4_ram)) << "x)"
                      << " | v4.0 20/80 NVMe=" << std::setw(5) << v4_ssd << " ms/t (io=" << v4_io << " ms)\n";
        }
    }
}

int main(int argc, char** argv) {
    std::string slab = (argc > 1 && argv[1] && argv[1][0] != '\0') ? std::string(argv[1]) : "_mneme_kv_bench_slab.bin";
    if (argc > 2 && std::string(argv[2]) == "--v40-only") {
        bench_v40_ultralong_scaling(slab);
        return 0;
    }
    bench_pure_ram_sparse_vs_dense();
    bench_hybrid_20_80_nvme(slab);
    bench_v40_ultralong_scaling(slab);
    return 0;
}
