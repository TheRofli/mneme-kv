// mnemo-kv prefill benchmark: multi-token steps (prompt processing) of one attention layer, timed per ubatch size.
// Default shape = MiniCPM5-15B-A2.5B (32 Q heads, 2 KV heads, head_dim 128, K8V4), 2048-token prompt.
// Usage: bench_prefill [--threads N] [--tokens T] [--qmode 0|1|2] [--ub 512] [--dump out.bin]
#include "mnemo_kv/mnemo_kv.h"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

static double mnemo_kv_fp16_roundtrip(float x) {
    return static_cast<double>(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtps_ph(_mm_set_ss(x), 0))));
}

int main(int argc, char** argv) {
    int32_t n_qh = 32, n_kv = 2, d = 128, T = 2048, qmode = 2;
    int32_t nth = static_cast<int32_t>(std::max(2u, std::thread::hardware_concurrency() / 2));
    int32_t only_ub = 0;
    std::string dump;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--threads") nth = std::atoi(argv[i + 1]);
        else if (a == "--tokens") T = std::atoi(argv[i + 1]);
        else if (a == "--qmode") qmode = std::atoi(argv[i + 1]);
        else if (a == "--ub") only_ub = std::atoi(argv[i + 1]);
        else if (a == "--dump") dump = argv[i + 1];
    }
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d));

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::vector<float> Q(static_cast<size_t>(T) * n_qh * d), K(static_cast<size_t>(T) * n_kv * d), V(static_cast<size_t>(T) * n_kv * d);
    for (float& x : Q) x = nd(rng);
    for (float& x : K) x = nd(rng);
    for (float& x : V) x = nd(rng);
    std::vector<float> out(static_cast<size_t>(T) * n_qh * d, 0.0f);

    std::printf("mnemo-kv prefill bench: T=%d n_qh=%d n_kv=%d d=%d qmode=%d threads=%d\n", T, n_qh, n_kv, d, qmode, nth);
    const int32_t ubs[] = {128, 256, 512, 1024, 2048};
    for (int32_t ub : ubs) {
        if (only_ub > 0 && ub != only_ub) continue;
        if (ub > T) continue;
        mnemo_kv_config_t cfg;
        mnemo_kv_default_config(&cfg);
        cfg.num_layers = 1; cfg.num_q_heads = n_qh; cfg.num_kv_heads = n_kv; cfg.head_dim = d;
        cfg.page_tokens = 32; cfg.max_seq_len = T + 64; cfg.head_group_size = n_kv;
        cfg.ram_fraction = 1.0f; cfg.num_threads = nth; cfg.kv_quant_mode = qmode; cfg.nvme_slab_path = "";
        cfg.attn_budget_frac = 0.25f;
        mnemo_kv_handle_t* h = mnemo_kv_create(&cfg);
        if (!h) { std::printf("create failed\n"); return 1; }

        std::fill(out.begin(), out.end(), 0.0f);
        double best = 1e30;
        for (int rep = 0; rep < 2; ++rep) {
            if (rep > 0) mnemo_kv_truncate(h, 0);
            auto t0 = std::chrono::steady_clock::now();
            for (int32_t pos = 0; pos < T; pos += ub) {
                const int32_t n = std::min(ub, T - pos);
                std::vector<std::thread> th;
                std::vector<int> rc(nth, 0);
                for (int32_t ith = 0; ith < nth; ++ith) {
                    th.emplace_back([&, ith, pos, n]() {
                        rc[ith] = mnemo_kv_step_batch_mt_fp32(h, 0, pos, n,
                            Q.data() + static_cast<size_t>(pos) * n_qh * d,
                            K.data() + static_cast<size_t>(pos) * n_kv * d,
                            V.data() + static_cast<size_t>(pos) * n_kv * d,
                            out.data() + static_cast<size_t>(pos) * n_qh * d,
                            kq_scale, 2048, ith, nth);
                    });
                }
                for (auto& t : th) t.join();
                for (int r : rc) if (r != 0) { std::printf("step failed rc=%d\n", r); return 1; }
            }
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (ms < best) best = ms;
        }
        double chk = 0.0;
        for (float x : out) chk += x;
        std::printf("ub=%5d  %8.1f ms per %d tokens (1 layer)  -> %6.2f s per 28 layers  checksum=%.6f\n",
            ub, best, T, best * 28.0 / 1000.0, chk);
        if (!dump.empty() && ub == (only_ub > 0 ? only_ub : 512)) {
            FILE* f = std::fopen(dump.c_str(), "wb");
            if (f) { std::fwrite(out.data(), sizeof(float), out.size(), f); std::fclose(f); }
        }
        // exactness vs an FP64 causal reference on sampled tokens (FP16 KV only: the reference rounds K/V to FP16)
        if (qmode == 0) {
            const int32_t gqa = n_qh / n_kv;
            const int32_t probe[] = {0, 1, 31, 32, 33, 127, 128, 255, 256, 257, 511, 512, 700, 1023, 1024, 1500, 2047};
            double max_err = 0.0;
            for (int32_t t : probe) {
                if (t >= T) continue;
                for (int32_t qh = 0; qh < n_qh; ++qh) {
                    const int32_t kh = qh / gqa;
                    std::vector<double> sc(static_cast<size_t>(t) + 1);
                    double mx = -1e300;
                    for (int32_t s = 0; s <= t; ++s) {
                        double dot = 0.0;
                        for (int32_t i = 0; i < d; ++i) {
                            dot += static_cast<double>(Q[(static_cast<size_t>(t) * n_qh + qh) * d + i]) *
                                   mnemo_kv_fp16_roundtrip(K[(static_cast<size_t>(s) * n_kv + kh) * d + i]);
                        }
                        sc[s] = dot * kq_scale;
                        mx = std::max(mx, sc[s]);
                    }
                    double sum = 0.0;
                    for (int32_t s = 0; s <= t; ++s) { sc[s] = std::exp(sc[s] - mx); sum += sc[s]; }
                    for (int32_t i = 0; i < d; ++i) {
                        double ref = 0.0;
                        for (int32_t s = 0; s <= t; ++s) {
                            ref += sc[s] / sum * mnemo_kv_fp16_roundtrip(V[(static_cast<size_t>(s) * n_kv + kh) * d + i]);
                        }
                        max_err = std::max(max_err, std::fabs(ref - out[(static_cast<size_t>(t) * n_qh + qh) * d + i]));
                    }
                }
            }
            std::printf("         max |err| vs FP64 causal reference (FP16 KV, sampled tokens) = %.3g\n", max_err);
        }
        mnemo_kv_destroy(h);
    }
    return 0;
}
