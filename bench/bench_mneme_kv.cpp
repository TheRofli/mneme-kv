// bench_mneme_kv.cpp — Real End-to-End Benchmark of the mneme-kv C++20 Library
// Measures:
//   1. Pure-RAM Sparse KV vs Dense KV Attention (8K, 32K, 64K ctx, Qwen2.5-7B shape: 28Q / 4KV / d=128)
//   2. Hybrid 20% RAM + 80% NVMe (FILE_FLAG_OVERLAPPED | NO_BUFFERING on D:\) with REAL SpecQ_Q4_Mid vs Quest_Sync!
#include "mneme_kv/kv_engine.hpp"
#include <chrono>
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
    std::cout << "\n=== 1. PURE-RAM SPARSE KV ENGINE BENCHMARK (Qwen2.5-7B 1-layer shape: 28Q/4KV/d=128) ===\n";
    std::mt19937 rng(20261206);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    for (int32_t ctx : {8192, 32768, 65536}) {
        EngineConfig cfg;
        cfg.num_layers = 1; cfg.num_q_heads = 28; cfg.num_kv_heads = 4;
        cfg.head_dim = 128; cfg.page_tokens = 32; cfg.max_seq_len = ctx + 64;
        cfg.head_group_size = 4; cfg.attn_budget_frac = 0.125f; cfg.ram_fraction = 1.0f;
        cfg.num_threads = 8;

        MnemeKVEngine eng(cfg);
        std::vector<uint16_t> k16(cfg.num_kv_heads * cfg.head_dim, 0x3800); // ~0.5 fp16
        std::vector<uint16_t> v16(cfg.num_kv_heads * cfg.head_dim, 0x3800);
        for (int32_t t = 0; t < ctx; ++t) eng.append_token_fp16(0, k16.data(), v16.data());

        std::vector<float> q(cfg.hidden_size()), out(cfg.hidden_size());
        for (auto& x : q) x = nd(rng);

        // Warmup
        eng.attend_layer(0, q.data(), out.data(), true);
        eng.attend_layer(0, q.data(), out.data(), false);

        auto t0 = std::chrono::steady_clock::now();
        const int reps_d = 10;
        for (int r = 0; r < reps_d; ++r) eng.attend_layer(0, q.data(), out.data(), true);
        double dense_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps_d;

        auto t1 = std::chrono::steady_clock::now();
        const int reps_s = 30;
        for (int r = 0; r < reps_s; ++r) eng.attend_layer(0, q.data(), out.data(), false);
        double sparse_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / reps_s;

        std::cout << std::fixed << std::setprecision(1)
                  << "  ctx=" << std::setw(5) << ctx
                  << " | Dense 100%: " << std::setw(8) << dense_us << " us/L (" << std::setw(5) << (dense_us * 28.0 / 1000.0) << " ms/tok)"
                  << " | Sparse 12.5%: " << std::setw(7) << sparse_us << " us/L (" << std::setw(4) << (sparse_us * 28.0 / 1000.0) << " ms/tok)"
                  << " | Speedup: " << std::setprecision(2) << (dense_us / sparse_us) << "x\n";
    }
}

static void bench_hybrid_20_80_nvme(const std::string& slab_path) {
    std::cout << "\n=== 2. HYBRID 20% RAM + 80% NVMe LIVE ENGINE BENCHMARK (16K ctx, 8 layers, 64 KiB OVERLAPPED) ===\n";
    std::string slab = slab_path;
    const int32_t LAYERS = 8, CTX = 16384; // 512 pages/layer -> 20% RAM = 102 pages, 80% NVMe = 410 pages!

    EngineConfig cfg;
    cfg.num_layers = LAYERS; cfg.num_q_heads = 28; cfg.num_kv_heads = 4;
    cfg.head_dim = 128; cfg.page_tokens = 32; cfg.max_seq_len = CTX + 64;
    cfg.head_group_size = 4; // 64 KiB aligned!
    cfg.attn_budget_frac = 0.125f; // 64 active pages
    cfg.ram_fraction = 0.20f;      // 20% RAM / 80% NVMe!
    cfg.eviction_mode = MNEME_KV_EVICT_AUTO;
    cfg.num_threads = 8;
    cfg.nvme_slab_path = slab;

    {
        MnemeKVEngine eng(cfg);
        if (!eng.is_valid()) { std::cerr << "Failed to init hybrid NVMe engine!\n"; return; }

        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<uint16_t> k16(cfg.num_kv_heads * cfg.head_dim), v16(cfg.num_kv_heads * cfg.head_dim);
        for (int32_t L = 0; L < LAYERS; ++L) {
            for (int32_t t = 0; t < CTX; ++t) {
                // Vary K per page so Quest selects diverse evicted cold pages on different queries!
                uint16_t pattern = fp32_to_fp16_scalar(std::sin(static_cast<float>(t * 0.013 + L)));
                std::fill(k16.begin(), k16.end(), pattern);
                std::fill(v16.begin(), v16.end(), uint16_t{0x3800});
                eng.append_token_fp16(L, k16.data(), v16.data());
            }
        }
        auto st_w = eng.get_stats();
        std::cout << "  Populated " << CTX << " tokens x " << LAYERS << " layers | Evicted to NVMe: "
                  << st_w.total_ssd_writes << " chunks (" << (st_w.ssd_bytes_written / (1024 * 1024)) << " MiB), Policy="
                  << (st_w.active_eviction_policy == 1 ? "LRU" : "S3-FIFO") << "\n";

        const int32_t H = cfg.hidden_size();
        std::vector<float> h_mid(H), rms_w(H, 1.0f), Wq_fp(static_cast<size_t>(H) * H), q_rot(H), out(H);
        for (auto& v : h_mid) v = nd(rng);
        for (auto& v : Wq_fp) v = nd(rng) * 0.05f;
        std::vector<BlockQ4_0> Wq4(static_cast<size_t>(H) * (H / 32));
        quantize_matrix_q4_0(Wq_fp.data(), Wq4.data(), H, H);

        // Compare Quest_Sync vs SpecQ_Q4_Mid_Async with 3.0 ms CPU FFN overlap per layer
        const int DECODE_TOKS = 16;
        eng.reset_stats();
        auto ts0 = std::chrono::steady_clock::now();
        for (int tk = 0; tk < DECODE_TOKS; ++tk) {
            for (int i = 0; i < H; ++i) q_rot[i] = std::cos(static_cast<float>(tk * 0.7 + i * 0.01));
            for (int L = 0; L < LAYERS; ++L) {
                eng.attend_layer(L, q_rot.data(), out.data(), false);
                burn_cpu_ms(3.0);
            }
        }
        double sync_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count() / DECODE_TOKS;
        auto st_s = eng.get_stats();

        eng.reset_stats();
        auto ta0 = std::chrono::steady_clock::now();
        for (int tk = 0; tk < DECODE_TOKS; ++tk) {
            for (int i = 0; i < H; ++i) {
                h_mid[i] = std::sin(static_cast<float>(tk * 0.7 + i * 0.01));
                q_rot[i] = std::cos(static_cast<float>(tk * 0.7 + i * 0.01));
            }
            for (int L = 0; L < LAYERS; ++L) {
                eng.attend_layer(L, q_rot.data(), out.data(), false);
                if (L + 1 < LAYERS) {
                    eng.prefetch_next_mid(L, h_mid.data(), CTX + tk, rms_w.data(), 1e-6f, Wq4.data(), MNEME_KV_WQ_Q4_0, nullptr);
                }
                burn_cpu_ms(3.0); // FFN/MoE compute overlapped with NVMe!
            }
        }
        double async_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count() / DECODE_TOKS;
        auto st_a = eng.get_stats();

        std::cout << std::fixed << std::setprecision(2)
                  << "  Quest_Sync:       " << sync_ms << " ms/tok (8L) | RAM hit=" << (100.0 * st_s.ram_hits / std::max<uint64_t>(1, st_s.total_page_requests))
                  << "%, io_wait=" << (st_s.total_io_wait_ms / DECODE_TOKS) << " ms/tok\n"
                  << "  SpecQ_Q4_Mid:     " << async_ms << " ms/tok (8L) | RAM hit=" << (100.0 * st_a.ram_hits / std::max<uint64_t>(1, st_a.total_page_requests))
                  << "%, specq=" << (st_a.total_specq_ms / DECODE_TOKS) << " ms/tok, io_wait=" << (st_a.total_io_wait_ms / DECODE_TOKS) << " ms/tok\n";
    }
#ifdef _WIN32
    DeleteFileA(slab.c_str());
#else
    std::remove(slab.c_str());
#endif
}

int main(int argc, char** argv) {
    std::string slab = (argc > 1 && argv[1] && argv[1][0] != '\0') ? std::string(argv[1]) : "_mneme_kv_bench_slab.bin";
    bench_pure_ram_sparse_vs_dense();
    bench_hybrid_20_80_nvme(slab);
    return 0;
}
