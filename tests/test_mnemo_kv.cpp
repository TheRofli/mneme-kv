// test_mnemo_kv.cpp — Unit + Numeric Parity + Real Windows OVERLAPPED NVMe Integrity Tests
#include "mnemo_kv/mnemo_kv.h"
#include "mnemo_kv/kv_engine.hpp"
#include "mnemo_kv/avx2_kernels.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#endif

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::cerr << "[FAIL] " << msg << " (line " << __LINE__ << ")\n"; \
        std::exit(1); \
    } \
} while (0)

using namespace mnemo_kv;

// Test 1: Exact Q4_0 & Q8_0 AVX2 MatVec numeric parity against dequantized scalar reference
static void test_quant_matvec_parity() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int32_t R = 256, C = 512;
    std::vector<float> W(R * C), x(C), bias(R);
    for (auto& v : W) v = dist(rng);
    for (auto& v : x) v = dist(rng);
    for (auto& v : bias) v = dist(rng);

    std::vector<BlockQ4_0> Wq4(R * (C / 32));
    std::vector<BlockQ8_0> Wq8(R * (C / 32));
    quantize_matrix_q4_0(W.data(), Wq4.data(), R, C);
    quantize_matrix_q8_0(W.data(), Wq8.data(), R, C);

    SpinThreadPool pool(4);
    std::vector<float> out_fp32(R), out_q4(R), out_q8(R);
    matvec_specq(pool, x.data(), W.data(), MNEMO_KV_WQ_FP32, bias.data(), out_fp32.data(), R, C);
    matvec_specq(pool, x.data(), Wq4.data(), MNEMO_KV_WQ_Q4_0, bias.data(), out_q4.data(), R, C);
    matvec_specq(pool, x.data(), Wq8.data(), MNEMO_KV_WQ_Q8_0, bias.data(), out_q8.data(), R, C);

    // Compute scalar reference for fp32 and check cosine similarity for Q4/Q8
    double max_fp32_err = 0.0, dot4 = 0.0, n4 = 0.0, n_ref = 0.0, dot8 = 0.0, n8 = 0.0;
    for (int32_t r = 0; r < R; ++r) {
        double acc = bias[r];
        for (int32_t c = 0; c < C; ++c) acc += static_cast<double>(W[r * C + c]) * x[c];
        max_fp32_err = std::max(max_fp32_err, std::fabs(acc - out_fp32[r]));
        dot4 += acc * out_q4[r]; n4 += static_cast<double>(out_q4[r]) * out_q4[r];
        dot8 += acc * out_q8[r]; n8 += static_cast<double>(out_q8[r]) * out_q8[r];
        n_ref += acc * acc;
    }
    double cos4 = dot4 / std::sqrt(n4 * n_ref);
    double cos8 = dot8 / std::sqrt(n8 * n_ref);
    std::cout << "[PASS] Test 1 (AVX2 Q4/Q8/FP32 MatVec): fp32_max_err=" << max_fp32_err
              << ", Q8_cos=" << cos8 << ", Q4_cos=" << cos4 << "\n";
    CHECK(max_fp32_err < 1e-4, "FP32 matvec mismatch");
    CHECK(cos8 > 0.9995, "Q8_0 cosine too low");
    CHECK(cos4 > 0.990, "Q4_0 cosine too low");
}

// Test 2: Exact Quest min/max upper-bound mathematical invariant
static void test_quest_upper_bound_invariant() {
    EngineConfig cfg;
    cfg.num_layers = 2; cfg.num_q_heads = 8; cfg.num_kv_heads = 2;
    cfg.head_dim = 64; cfg.page_tokens = 32; cfg.max_seq_len = 256; cfg.head_group_size = 2;
    QuestIndex qi;
    qi.init(cfg);

    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int32_t n_toks = 128; // 4 pages
    std::vector<std::vector<uint16_t>> all_k(n_toks, std::vector<uint16_t>(cfg.num_kv_heads * cfg.head_dim));
    for (int32_t t = 0; t < n_toks; ++t) {
        std::vector<float> kf(cfg.num_kv_heads * cfg.head_dim);
        for (auto& v : kf) v = nd(rng);
        fp32_to_fp16_vec(kf.data(), all_k[t].data(), static_cast<int32_t>(kf.size()));
        qi.update_token_fp16(0, t / 32, (t % 32) == 0, all_k[t].data());
    }

    // Verify u(q, page) >= max_{t in page} (q . k_t) for 200 random queries!
    std::vector<float> q(cfg.head_dim);
    for (int it = 0; it < 200; ++it) {
        for (auto& v : q) v = nd(rng);
        for (int32_t kh = 0; kh < cfg.num_kv_heads; ++kh) {
            for (int32_t p = 0; p < 4; ++p) {
                float ub = quest_box_upper_dot_avx2(q.data(), qi.k_min_ptr(0, kh, p), qi.k_max_ptr(0, kh, p), cfg.head_dim);
                for (int32_t t = p * 32; t < (p + 1) * 32; ++t) {
                    float exact = 0.0f;
                    for (int32_t d = 0; d < cfg.head_dim; ++d) {
                        exact += q[d] * fp16_to_fp32_scalar(all_k[t][kh * cfg.head_dim + d]);
                    }
                    CHECK(ub + 1e-3f >= exact, "Quest upper bound violated!");
                }
            }
        }
    }
    std::cout << "[PASS] Test 2 (Quest Upper-Bound Invariant): 100% satisfied across 51,200 checks.\n";
}

// Test 3: Exact AVX2 Online-Softmax GQA Attention vs Naive FP64 Reference (including partial tail page!)
static void test_gqa_attention_exact_parity() {
    EngineConfig cfg;
    cfg.num_layers = 1; cfg.num_q_heads = 14; cfg.num_kv_heads = 2; // GQA 7:1
    cfg.head_dim = 128; cfg.page_tokens = 32; cfg.max_seq_len = 512;
    cfg.head_group_size = 2; cfg.ram_fraction = 1.0f; cfg.num_threads = 4;

    MnemoKVEngine eng(cfg);
    CHECK(eng.is_valid(), "Engine init failed");

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const int32_t T = 107; // 3 full pages (96) + 11 partial tail tokens!
    std::vector<std::vector<uint16_t>> Ks(T), Vs(T);
    for (int32_t t = 0; t < T; ++t) {
        std::vector<float> kf(cfg.num_kv_heads * cfg.head_dim), vf(cfg.num_kv_heads * cfg.head_dim);
        for (auto& v : kf) v = nd(rng);
        for (auto& v : vf) v = nd(rng);
        Ks[t].resize(kf.size()); Vs[t].resize(vf.size());
        fp32_to_fp16_vec(kf.data(), Ks[t].data(), static_cast<int32_t>(kf.size()));
        fp32_to_fp16_vec(vf.data(), Vs[t].data(), static_cast<int32_t>(vf.size()));
        CHECK(eng.append_token_fp16(0, Ks[t].data(), Vs[t].data()) == 0, "append failed");
    }

    std::vector<float> q(cfg.num_q_heads * cfg.head_dim), out_avx(cfg.num_q_heads * cfg.head_dim);
    for (auto& v : q) v = nd(rng);
    CHECK(eng.attend_layer(0, q.data(), out_avx.data(), true) == 0, "attend failed");

    // Naive FP64 reference over exact fp16 K/V values
    double max_err = 0.0;
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(cfg.head_dim));
    const int32_t gqa = cfg.gqa_group_size();
    for (int32_t qh = 0; qh < cfg.num_q_heads; ++qh) {
        int32_t kh = qh / gqa;
        std::vector<double> scores(T);
        double m = -1e30;
        for (int32_t t = 0; t < T; ++t) {
            double s = 0.0;
            for (int32_t d = 0; d < cfg.head_dim; ++d) {
                s += static_cast<double>(q[qh * cfg.head_dim + d]) * fp16_to_fp32_scalar(Ks[t][kh * cfg.head_dim + d]);
            }
            scores[t] = s * inv_sqrt_d;
            if (scores[t] > m) m = scores[t];
        }
        double sum_e = 0.0;
        for (int32_t t = 0; t < T; ++t) { scores[t] = std::exp(scores[t] - m); sum_e += scores[t]; }
        for (int32_t d = 0; d < cfg.head_dim; ++d) {
            double ref = 0.0;
            for (int32_t t = 0; t < T; ++t) {
                ref += (scores[t] / sum_e) * fp16_to_fp32_scalar(Vs[t][kh * cfg.head_dim + d]);
            }
            max_err = std::max(max_err, std::fabs(ref - out_avx[qh * cfg.head_dim + d]));
        }
    }
    std::cout << "[PASS] Test 3 (AVX2 Online-Softmax GQA Parity, T=107 w/ tail): max_abs_err=" << max_err << "\n";
    CHECK(max_err < 1e-4, "GQA attention numerical mismatch!");
}

// Test 4: AdaptivePageCache bounded slots & S3-FIFO vs LRU scan-thrashing protection
static void test_adaptive_page_cache() {
    AdaptivePageCache lru, s3;
    lru.init(10, AdaptivePageCache::Policy::LRU);
    s3.init(10, AdaptivePageCache::Policy::S3FIFO);
    // Cyclic scan of 12 pages (> cap 10): LRU hits 0%, S3-FIFO hits >0%
    int lru_hits = 0, s3_hits = 0;
    for (int round = 0; round < 5; ++round) {
        for (int p = 0; p < 12; ++p) {
            if (lru.access(p).was_hit) lru_hits++;
            if (s3.access(p).was_hit) s3_hits++;
            CHECK(lru.used_slots() <= 10 && s3.used_slots() <= 10, "RAM slot bound exceeded!");
        }
    }
    // Policy migration preserves capacity
    lru.set_policy(AdaptivePageCache::Policy::S3FIFO);
    CHECK(lru.used_slots() <= 10, "Slot count corrupted on policy switch");
    std::cout << "[PASS] Test 4 (AdaptivePageCache LRU vs S3-FIFO scan): lru_hits=" << lru_hits
              << ", s3_hits=" << s3_hits << " (slots strictly <= 10).\n";
    CHECK(s3_hits > lru_hits, "Expected S3-FIFO to beat LRU under cyclic thrashing");
}

// Test 5: Real Windows OVERLAPPED|NO_BUFFERING NVMe Write -> Evict -> Async Prefetch -> Attend bit-for-bit parity!
static void test_real_nvme_roundtrip_parity() {
    std::string slab = "_mnemo_kv_test_nvme_slab.bin";

    EngineConfig cfg_ram;
    cfg_ram.num_layers = 4; cfg_ram.num_q_heads = 16; cfg_ram.num_kv_heads = 4;
    cfg_ram.head_dim = 128; cfg_ram.page_tokens = 32; cfg_ram.max_seq_len = 2048; // 64 pages
    cfg_ram.head_group_size = 4; // 64 KiB aligned chunks!
    cfg_ram.attn_budget_frac = 0.25f; cfg_ram.sink_pages = 2; cfg_ram.recent_pages = 4;
    cfg_ram.ram_fraction = 1.0f; cfg_ram.num_threads = 4;

    EngineConfig cfg_nvme = cfg_ram;
    cfg_nvme.ram_fraction = 0.25f; // ONLY 16 pages in RAM, 48 pages (75%!) evicted to NVMe SSD!
    cfg_nvme.nvme_slab_path = slab;

    {
        MnemoKVEngine eng_ram(cfg_ram);
        MnemoKVEngine eng_nvme(cfg_nvme);
        CHECK(eng_ram.is_valid() && eng_nvme.is_valid(), "Engine creation failed");

        std::mt19937 rng(20261206);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        const int32_t T = 1613; // 50 full pages (1600) + 13 tail -> forces 34 pages/layer evicted to NVMe!
        std::vector<float> kf(cfg_ram.num_kv_heads * cfg_ram.head_dim);
        std::vector<float> vf(cfg_ram.num_kv_heads * cfg_ram.head_dim);

        for (int32_t L = 0; L < cfg_ram.num_layers; ++L) {
            for (int32_t t = 0; t < T; ++t) {
                for (auto& v : kf) v = nd(rng);
                for (auto& v : vf) v = nd(rng);
                CHECK(eng_ram.append_token_fp32(L, kf.data(), vf.data()) == 0, "ram append");
                CHECK(eng_nvme.append_token_fp32(L, kf.data(), vf.data()) == 0, "nvme append");
            }
        }

        auto st_after_write = eng_nvme.get_stats();
        CHECK(st_after_write.total_ssd_writes >= 4 * 30, "Expected evicted pages written to NVMe!");

        // Build quantized Q4_0 W_Q for SpecQ_Q4_Mid prefetch test
        const int32_t H = cfg_ram.hidden_size();
        std::vector<float> h_mid(H), rms_w(H, 1.0f), Wq_fp(static_cast<size_t>(H) * H), q_rot(H);
        for (auto& v : h_mid) v = nd(rng);
        for (auto& v : Wq_fp) v = nd(rng) * 0.05f;
        for (auto& v : q_rot) v = nd(rng);
        std::vector<BlockQ4_0> Wq4(static_cast<size_t>(H) * (H / 32));
        quantize_matrix_q4_0(Wq_fp.data(), Wq4.data(), H, H);

        // 5a) Exact Dense parity across evicted NVMe pages vs Pure-RAM!
        std::vector<float> out_ram(H), out_nvme(H);
        double max_dense_diff = 0.0;
        for (int32_t L = 0; L < cfg_ram.num_layers; ++L) {
            CHECK(eng_ram.attend_layer(L, q_rot.data(), out_ram.data(), true) == 0, "ram dense");
            CHECK(eng_nvme.attend_layer(L, q_rot.data(), out_nvme.data(), true) == 0, "nvme dense");
            for (int32_t i = 0; i < H; ++i) max_dense_diff = std::max<double>(max_dense_diff, std::fabs(out_ram[i] - out_nvme[i]));
        }
        CHECK(max_dense_diff < 1e-6, "NVMe roundtrip dense output differs from pure-RAM!");

        // 5b) Exact Async SpecQ_Q4_Mid Prefetch -> Attend parity (Pure-RAM vs Hybrid 25/75 NVMe!)
        double max_async_diff = 0.0;
        for (int32_t L = 0; L < cfg_ram.num_layers - 1; ++L) {
            eng_ram.prefetch_next_mid(L, h_mid.data(), T, rms_w.data(), 1e-6f, Wq4.data(), MNEMO_KV_WQ_Q4_0, nullptr);
            eng_nvme.prefetch_next_mid(L, h_mid.data(), T, rms_w.data(), 1e-6f, Wq4.data(), MNEMO_KV_WQ_Q4_0, nullptr);
            CHECK(eng_ram.attend_layer(L + 1, q_rot.data(), out_ram.data(), false) == 0, "ram async attend");
            CHECK(eng_nvme.attend_layer(L + 1, q_rot.data(), out_nvme.data(), false) == 0, "nvme async attend");
            for (int32_t i = 0; i < H; ++i) max_async_diff = std::max<double>(max_async_diff, std::fabs(out_ram[i] - out_nvme[i]));
        }

        auto st = eng_nvme.get_stats();
        std::cout << "[PASS] Test 5 (Real Windows OVERLAPPED|NO_BUFFERING NVMe 25/75 Parity): "
                  << "ssd_writes=" << st.total_ssd_writes << ", async_reads=" << st.async_prefetch_hits
                  << ", dense_diff=" << max_dense_diff << ", async_sparse_diff=" << max_async_diff << "\n";
        CHECK(max_async_diff < 1e-6, "NVMe async sparse output differs from pure-RAM!");
    }
#ifdef _WIN32
    DeleteFileA(slab.c_str());
#else
    std::remove(slab.c_str());
#endif
}

// Test 6: Pure C99 ABI roundtrip test
static void test_c_abi() {
    mnemo_kv_config_t cfg;
    mnemo_kv_default_config(&cfg);
    cfg.num_layers = 2; cfg.num_q_heads = 8; cfg.num_kv_heads = 4;
    cfg.head_dim = 64; cfg.max_seq_len = 256; cfg.ram_fraction = 1.0f; cfg.num_threads = 2;

    mnemo_kv_handle_t* h = mnemo_kv_create(&cfg);
    CHECK(h != nullptr, "mnemo_kv_create failed");
    std::vector<float> kv(cfg.num_kv_heads * cfg.head_dim, 0.25f);
    for (int t = 0; t < 80; ++t) {
        CHECK(mnemo_kv_append_token_fp32(h, 0, kv.data(), kv.data()) == 0, "c append 0");
        CHECK(mnemo_kv_append_token_fp32(h, 1, kv.data(), kv.data()) == 0, "c append 1");
    }
    CHECK(mnemo_kv_seq_len(h, 0) == 80, "seq_len mismatch");

    size_t qbytes = mnemo_kv_quantized_bytes(512, 512, MNEMO_KV_WQ_Q4_0);
    CHECK(qbytes == 512ULL * 16ULL * 20ULL, "quantized_bytes mismatch");
    std::vector<float> W(512 * 512, 0.01f), x(512, 0.1f), out(512, 0.0f);
    std::vector<uint8_t> qbuf(qbytes);
    CHECK(mnemo_kv_quantize_wq(W.data(), 512, 512, MNEMO_KV_WQ_Q4_0, qbuf.data()) == 0, "quantize_wq failed");
    CHECK(mnemo_kv_prefetch_next_mid(h, 0, x.data(), 80, nullptr, 1e-6f, qbuf.data(), MNEMO_KV_WQ_Q4_0, nullptr) >= 0, "c prefetch");
    CHECK(mnemo_kv_attend_layer(h, 1, x.data(), out.data(), 0) == 0, "c attend");

    mnemo_kv_stats_t st{};
    mnemo_kv_get_stats(h, &st);
    CHECK(st.total_page_requests > 0 && st.ram_hits == st.total_page_requests, "c stats check");
    mnemo_kv_reset(h);
    CHECK(mnemo_kv_seq_len(h, 0) == 0, "c reset check");
    mnemo_kv_destroy(h);
    std::cout << "[PASS] Test 6 (Pure C99 ABI): all entrypoints passed.\n";
}

// Test 7: step_batch_fp32 exact causal FP64 parity (chunked prefill + decode across hybrid NVMe)
static void test_step_batch_causal_parity() {
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    const int32_t T = 180;
    const int32_t n_qh = 8, n_kv = 2, d = 64;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d));

    std::vector<float> Q(T * n_qh * d), K(T * n_kv * d), V(T * n_kv * d);
    for (float& x : Q) x = nd(rng);
    for (float& x : K) x = nd(rng);
    for (float& x : V) x = nd(rng);

    std::string slab = "test_mnemo_kv_batch_slab.bin";
    mnemo_kv_config_t cfg;
    mnemo_kv_default_config(&cfg);
    cfg.num_layers = 1; cfg.num_q_heads = n_qh; cfg.num_kv_heads = n_kv;
    cfg.head_dim = d; cfg.page_tokens = 16; cfg.max_seq_len = 256;
    cfg.head_group_size = 2; cfg.ram_fraction = 0.25f; cfg.sink_pages = 1; cfg.recent_pages = 1;
    cfg.num_threads = 2; cfg.nvme_slab_path = slab.c_str();

    {
        mnemo_kv_handle_t* h = mnemo_kv_create(&cfg);
        CHECK(h != nullptr, "batch nvme create failed");

        std::vector<float> out_all(T * n_qh * d, 0.0f);
        // Feed uneven chunks (prefill 37, prefill 64, prefill 55, then 24 single-token decodes)
        int32_t chunks[] = {37, 64, 55};
        int32_t pos = 0;
        for (int32_t c : chunks) {
            CHECK(mnemo_kv_step_batch_fp32(
                h, 0, pos, c,
                Q.data() + pos * n_qh * d,
                K.data() + pos * n_kv * d,
                V.data() + pos * n_kv * d,
                out_all.data() + pos * n_qh * d,
                kq_scale, 512) == 0, "step_batch prefill chunk");
            pos += c;
        }
        while (pos < T) {
            CHECK(mnemo_kv_step_batch_fp32(
                h, 0, pos, 1,
                Q.data() + pos * n_qh * d,
                K.data() + pos * n_kv * d,
                V.data() + pos * n_kv * d,
                out_all.data() + pos * n_qh * d,
                kq_scale, 512) == 0, "step_batch decode tok");
            pos += 1;
        }
        CHECK(mnemo_kv_seq_len(h, 0) == T, "batch final seq_len mismatch");

        // Exact FP64 causal attention reference (using fp16-quantized K/V to isolate math error)
        double max_err = 0.0;
        const int32_t gqa = n_qh / n_kv;
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t qh = 0; qh < n_qh; ++qh) {
                int32_t kh = qh / gqa;
                std::vector<double> scores(t + 1);
                double mx = -1e30;
                for (int32_t s = 0; s <= t; ++s) {
                    double dot = 0.0;
                    for (int32_t i = 0; i < d; ++i) {
                        double qv = Q[(t * n_qh + qh) * d + i];
                        double kv = fp16_to_fp32_scalar(fp32_to_fp16_scalar(K[(s * n_kv + kh) * d + i]));
                        dot += qv * kv;
                    }
                    scores[s] = dot * kq_scale;
                    mx = std::max(mx, scores[s]);
                }
                double sum = 0.0;
                for (int32_t s = 0; s <= t; ++s) { scores[s] = std::exp(scores[s] - mx); sum += scores[s]; }
                for (int32_t i = 0; i < d; ++i) {
                    double ref = 0.0;
                    for (int32_t s = 0; s <= t; ++s) {
                        double vv = fp16_to_fp32_scalar(fp32_to_fp16_scalar(V[(s * n_kv + kh) * d + i]));
                        ref += (scores[s] / sum) * vv;
                    }
                    double got = out_all[(t * n_qh + qh) * d + i];
                    max_err = std::max(max_err, std::fabs(ref - got));
                }
            }
        }
        mnemo_kv_destroy(h);
        std::cout << "[PASS] Test 7 (step_batch_fp32 Causal Prefill+Decode Hybrid NVMe): max_fp64_err=" << max_err << "\n";
        CHECK(max_err < 1e-5, "step_batch_fp32 causal error too high!");
    }
#ifdef _WIN32
    DeleteFileA(slab.c_str());
#else
    std::remove(slab.c_str());
#endif
}

// Test 8: mnemo_kv_truncate mid-page rollback from NVMe-evicted page -> exact parity vs clean run
static void test_truncate_nvme_parity() {
    std::mt19937 rng(888);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    const int32_t T_init = 192, T_trunc = 75, T_cont = 40;
    const int32_t n_qh = 8, n_kv = 2, d = 64;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d));

    std::vector<float> Q1(T_init * n_qh * d), K1(T_init * n_kv * d), V1(T_init * n_kv * d);
    std::vector<float> Q2(T_cont * n_qh * d), K2(T_cont * n_kv * d), V2(T_cont * n_kv * d);
    for (float& x : Q1) x = nd(rng); for (float& x : K1) x = nd(rng); for (float& x : V1) x = nd(rng);
    for (float& x : Q2) x = nd(rng); for (float& x : K2) x = nd(rng); for (float& x : V2) x = nd(rng);

    std::string slab = "test_mnemo_kv_trunc_slab.bin";
    mnemo_kv_config_t cfg_nvme, cfg_ref;
    mnemo_kv_default_config(&cfg_nvme);
    cfg_nvme.num_layers = 1; cfg_nvme.num_q_heads = n_qh; cfg_nvme.num_kv_heads = n_kv;
    cfg_nvme.head_dim = d; cfg_nvme.page_tokens = 16; cfg_nvme.max_seq_len = 256;
    cfg_nvme.head_group_size = 2; cfg_nvme.ram_fraction = 0.25f; cfg_nvme.sink_pages = 1; cfg_nvme.recent_pages = 1;
    cfg_nvme.num_threads = 2; cfg_nvme.nvme_slab_path = slab.c_str();

    cfg_ref = cfg_nvme;
    cfg_ref.ram_fraction = 1.0f;
    cfg_ref.nvme_slab_path = nullptr;

    {
        mnemo_kv_handle_t* h_nvme = mnemo_kv_create(&cfg_nvme);
        mnemo_kv_handle_t* h_ref  = mnemo_kv_create(&cfg_ref);
        CHECK(h_nvme && h_ref, "truncate handles create");

        std::vector<float> dummy(T_init * n_qh * d);
        CHECK(mnemo_kv_step_batch_fp32(h_nvme, 0, 0, T_init, Q1.data(), K1.data(), V1.data(), dummy.data(), kq_scale, 512) == 0, "nvme fill");
        CHECK(mnemo_kv_truncate(h_nvme, T_trunc) == 0, "nvme truncate to mid-page 75");
        CHECK(mnemo_kv_seq_len(h_nvme, 0) == T_trunc, "nvme seq_len after truncate");

        CHECK(mnemo_kv_step_batch_fp32(h_ref, 0, 0, T_trunc, Q1.data(), K1.data(), V1.data(), dummy.data(), kq_scale, 512) == 0, "ref fill");

        std::vector<float> out_nvme(T_cont * n_qh * d), out_ref(T_cont * n_qh * d);
        CHECK(mnemo_kv_step_batch_fp32(h_nvme, 0, T_trunc, T_cont, Q2.data(), K2.data(), V2.data(), out_nvme.data(), kq_scale, 512) == 0, "nvme cont");
        CHECK(mnemo_kv_step_batch_fp32(h_ref,  0, T_trunc, T_cont, Q2.data(), K2.data(), V2.data(), out_ref.data(),  kq_scale, 512) == 0, "ref cont");

        double max_diff = 0.0;
        for (size_t i = 0; i < out_nvme.size(); ++i) {
            max_diff = std::max<double>(max_diff, std::fabs(out_nvme[i] - out_ref[i]));
        }
        mnemo_kv_destroy(h_nvme);
        mnemo_kv_destroy(h_ref);
        std::cout << "[PASS] Test 8 (Truncate Mid-Page NVMe Rollback Parity): max_diff=" << max_diff << "\n";
        CHECK(max_diff < 1e-6, "Truncate rollback diverged from clean reference!");
    }
#ifdef _WIN32
    DeleteFileA(slab.c_str());
#else
    std::remove(slab.c_str());
#endif
}

// Test 9: Quest alpha=0.25 + 1-hop (b+1) boundary co-fetch improves needle recall on high-dim D=256 partial-RoPE keys
static void test_quest_alpha_and_cofetch() {
    EngineConfig cfg1;
    cfg1.num_layers = 1; cfg1.num_q_heads = 8; cfg1.num_kv_heads = 2;
    cfg1.head_dim = 256; cfg1.page_tokens = 32; cfg1.max_seq_len = 4096;
    cfg1.head_group_size = 2; cfg1.sink_pages = 2; cfg1.recent_pages = 2;
    cfg1.quest_alpha = 1.0f; cfg1.enable_successor_cofetch = false;

    EngineConfig cfg2 = cfg1;
    cfg2.quest_alpha = 0.25f; cfg2.enable_successor_cofetch = true;

    QuestIndex q_old, q_new;
    q_old.init(cfg1);
    q_new.init(cfg2);

    std::mt19937 rng(2026);
    std::normal_distribution<float> noise(0.0f, 0.25f);
    std::normal_distribution<float> wide_noise(0.0f, 3.0f);

    // Build 64 pages: distractor pages have wide random outliers on noisy RoPE dims (0..63),
    // while true needle spans boundary of page 20 -> page 21 on semantic dims (64..255).
    std::vector<float> needle(256, 0.0f);
    for (int i = 64; i < 256; ++i) needle[i] = ((i % 2) == 0 ? 0.9f : -0.9f);

    for (int p = 0; p < 64; ++p) {
        for (int t = 0; t < 32; ++t) {
            std::vector<float> kf(2 * 256);
            for (int kh = 0; kh < 2; ++kh) {
                for (int i = 0; i < 64; ++i) kf[kh * 256 + i] = (p == 20 ? noise(rng) : wide_noise(rng));
                for (int i = 64; i < 256; ++i) kf[kh * 256 + i] = (p == 20 ? needle[i] : noise(rng));
            }
            std::vector<uint16_t> k16(2 * 256);
            fp32_to_fp16_vec(kf.data(), k16.data(), 2 * 256);
            q_old.update_token_fp16(0, p, t == 0, k16.data());
            q_new.update_token_fp16(0, p, t == 0, k16.data());
        }
    }

    std::vector<float> q(8 * 256, 0.0f);
    for (int qh = 0; qh < 8; ++qh) {
        for (int i = 0; i < 64; ++i) q[qh * 256 + i] = 0.8f;
        for (int i = 64; i < 256; ++i) q[qh * 256 + i] = needle[i];
    }

    std::vector<std::vector<int32_t>> sel_old, sel_new;
    q_old.select_pages_per_group(0, 64, q.data(), 8, sel_old);
    q_new.select_pages_per_group(0, 64, q.data(), 8, sel_new);

    bool has_20_new = std::find(sel_new[0].begin(), sel_new[0].end(), 20) != sel_new[0].end();
    bool has_21_new = std::find(sel_new[0].begin(), sel_new[0].end(), 21) != sel_new[0].end();
    bool has_20_old = std::find(sel_old[0].begin(), sel_old[0].end(), 20) != sel_old[0].end();
    CHECK(has_20_new && has_21_new, "alpha=0.25 + (b+1) co-fetch must retrieve needle page 20 and successor page 21!");
    CHECK(static_cast<int32_t>(sel_new[0].size()) <= 8, "Budget exceeded with co-fetch!");
    std::cout << "[PASS] Test 9 (Quest alpha=0.25 + (b+1) Co-Fetch D=256): old_hit20=" << has_20_old
              << ", new_hit20=" << has_20_new << ", new_cofetch21=" << has_21_new << "\n";
}

// Test 10: Q8_0 KV Page Storage (~1.88x smaller) FP64 Parity & Hybrid NVMe Roundtrip
static void test_q8_kv_nvme_parity() {
    std::mt19937 rng(1010);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    const int32_t T = 160, n_qh = 8, n_kv = 2, d = 128;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d));
    std::vector<float> Q(T * n_qh * d), K(T * n_kv * d), V(T * n_kv * d);
    for (auto& x : Q) x = nd(rng); for (auto& x : K) x = nd(rng); for (auto& x : V) x = nd(rng);

    std::string slab = "test_mnemo_kv_q8_slab.bin";
    mnemo_kv_config_t cfg_f16, cfg_q8;
    mnemo_kv_default_config(&cfg_f16);
    cfg_f16.num_layers = 1; cfg_f16.num_q_heads = n_qh; cfg_f16.num_kv_heads = n_kv;
    cfg_f16.head_dim = d; cfg_f16.page_tokens = 16; cfg_f16.max_seq_len = 256;
    cfg_f16.head_group_size = 2; cfg_f16.ram_fraction = 1.0f; cfg_f16.num_threads = 2;
    cfg_f16.kv_quant_mode = MNEMO_KV_QUANT_FP16;

    cfg_q8 = cfg_f16;
    cfg_q8.ram_fraction = 0.25f;
    cfg_q8.sink_pages = 1; cfg_q8.recent_pages = 1;
    cfg_q8.nvme_slab_path = slab.c_str();
    cfg_q8.kv_quant_mode = MNEMO_KV_QUANT_Q8_0;

    {
        mnemo_kv_handle_t* h_f16 = mnemo_kv_create(&cfg_f16);
        mnemo_kv_handle_t* h_q8  = mnemo_kv_create(&cfg_q8);
        CHECK(h_f16 && h_q8, "Q8 KV handle create failed");

        std::vector<float> out_f16(T * n_qh * d), out_q8(T * n_qh * d);
        CHECK(mnemo_kv_step_batch_fp32(h_f16, 0, 0, 128, Q.data(), K.data(), V.data(), out_f16.data(), kq_scale, 512) == 0, "f16 prefill");
        CHECK(mnemo_kv_step_batch_fp32(h_q8,  0, 0, 128, Q.data(), K.data(), V.data(), out_q8.data(),  kq_scale, 512) == 0, "q8 prefill");
        for (int t = 128; t < T; ++t) {
            CHECK(mnemo_kv_step_batch_fp32(h_f16, 0, t, 1, Q.data() + t * n_qh * d, K.data() + t * n_kv * d, V.data() + t * n_kv * d, out_f16.data() + t * n_qh * d, kq_scale, 512) == 0, "f16 dec");
            CHECK(mnemo_kv_step_batch_fp32(h_q8,  0, t, 1, Q.data() + t * n_qh * d, K.data() + t * n_kv * d, V.data() + t * n_kv * d, out_q8.data()  + t * n_qh * d, kq_scale, 512) == 0, "q8 dec");
        }

        double dot = 0.0, n1 = 0.0, n2 = 0.0, max_err = 0.0;
        for (size_t i = 128 * n_qh * d; i < out_f16.size(); ++i) {
            dot += out_f16[i] * out_q8[i];
            n1 += out_f16[i] * out_f16[i];
            n2 += out_q8[i] * out_q8[i];
            max_err = std::max<double>(max_err, std::fabs(out_f16[i] - out_q8[i]));
        }
        double cos_sim = dot / std::sqrt(n1 * n2);
        mnemo_kv_stats_t st{};
        mnemo_kv_get_stats(h_q8, &st);
        mnemo_kv_destroy(h_f16);
        mnemo_kv_destroy(h_q8);
        std::cout << "[PASS] Test 10 (Q8_0 KV Hybrid NVMe Parity): cos=" << cos_sim
                  << ", max_err=" << max_err << ", ssd_writes=" << st.total_ssd_writes << "\n";
        CHECK(cos_sim > 0.9990 && max_err < 0.02, "Q8_0 KV accuracy too low!");
        CHECK(st.total_ssd_writes > 0, "Expected Q8_0 NVMe evictions");
    }
#ifdef _WIN32
    DeleteFileA(slab.c_str());
#else
    std::remove(slab.c_str());
#endif
}

// Test 11: Exact-Fallback Cross-Step Async Prefetch produces 0.0 diff vs Sync Quest on Hybrid NVMe
static void test_cross_step_prefetch_exact_parity() {
    std::mt19937 rng(1111);
    std::normal_distribution<float> nd(0.0f, 0.45f);

    const int32_t L_N = 4, T_pre = 512, T_dec = 12, n_qh = 8, n_kv = 2, d = 64;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d));

    std::string slab_a = "test_cs_pf_a.bin", slab_b = "test_cs_pf_b.bin";
    mnemo_kv_config_t cfg_sync, cfg_pf;
    mnemo_kv_default_config(&cfg_sync);
    cfg_sync.num_layers = L_N; cfg_sync.num_q_heads = n_qh; cfg_sync.num_kv_heads = n_kv;
    cfg_sync.head_dim = d; cfg_sync.page_tokens = 16; cfg_sync.max_seq_len = 640;
    cfg_sync.head_group_size = 2; cfg_sync.attn_budget_frac = 0.25f;
    cfg_sync.sink_pages = 1; cfg_sync.recent_pages = 2; cfg_sync.ram_fraction = 0.25f;
    cfg_sync.num_threads = 2; cfg_sync.nvme_slab_path = slab_a.c_str();
    cfg_sync.enable_cross_step_prefetch = 0;

    cfg_pf = cfg_sync;
    cfg_pf.nvme_slab_path = slab_b.c_str();
    cfg_pf.enable_cross_step_prefetch = 1;

    {
        mnemo_kv_handle_t* h_sync = mnemo_kv_create(&cfg_sync);
        mnemo_kv_handle_t* h_pf   = mnemo_kv_create(&cfg_pf);
        CHECK(h_sync && h_pf, "cross-step handles create");

        std::vector<float> Qp(T_pre * n_qh * d), Kp(T_pre * n_kv * d), Vp(T_pre * n_kv * d), Op(T_pre * n_qh * d);
        for (auto& x : Qp) x = nd(rng); for (auto& x : Kp) x = nd(rng); for (auto& x : Vp) x = nd(rng);
        for (int L = 0; L < L_N; ++L) {
            CHECK(mnemo_kv_step_batch_fp32(h_sync, L, 0, T_pre, Qp.data(), Kp.data(), Vp.data(), Op.data(), kq_scale, 0) == 0, "sync pre");
            CHECK(mnemo_kv_step_batch_fp32(h_pf,   L, 0, T_pre, Qp.data(), Kp.data(), Vp.data(), Op.data(), kq_scale, 0) == 0, "pf pre");
        }

        double max_diff = 0.0;
        std::vector<float> qt(n_qh * d), kt(n_kv * d), vt(n_kv * d), os(n_qh * d), op(n_qh * d);
        for (int t = 0; t < T_dec; ++t) {
            for (auto& x : qt) x = nd(rng); for (auto& x : kt) x = nd(rng); for (auto& x : vt) x = nd(rng);
            for (int L = 0; L < L_N; ++L) {
                CHECK(mnemo_kv_step_batch_fp32(h_sync, L, T_pre + t, 1, qt.data(), kt.data(), vt.data(), os.data(), kq_scale, 0) == 0, "sync dec");
                CHECK(mnemo_kv_step_batch_fp32(h_pf,   L, T_pre + t, 1, qt.data(), kt.data(), vt.data(), op.data(), kq_scale, 0) == 0, "pf dec");
                for (size_t i = 0; i < os.size(); ++i) max_diff = std::max<double>(max_diff, std::fabs(os[i] - op[i]));
            }
        }
        mnemo_kv_destroy(h_sync);
        mnemo_kv_destroy(h_pf);
        std::cout << "[PASS] Test 11 (Cross-Step Async Prefetch Exact Parity): max_diff=" << max_diff << "\n";
        CHECK(max_diff < 1e-6, "Cross-step async prefetch altered output!");
    }
#ifdef _WIN32
    DeleteFileA(slab_a.c_str()); DeleteFileA(slab_b.c_str());
#else
    std::remove(slab_a.c_str()); std::remove(slab_b.c_str());
#endif
}

// Test 12: Native-Sparse External-Index QSA Mode (Qwen4-35B-A3B style) Hybrid NVMe Parity
static void test_qsa_external_index_nvme() {
    std::mt19937 rng(1212);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    const int32_t T = 256, n_qh = 8, n_kv = 2, d = 256;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d));

    std::string slab = "test_mnemo_kv_qsa.bin";
    mnemo_kv_config_t cfg_ram, cfg_nvme;
    mnemo_kv_default_config(&cfg_ram);
    cfg_ram.num_layers = 2; cfg_ram.num_q_heads = n_qh; cfg_ram.num_kv_heads = n_kv;
    cfg_ram.head_dim = d; cfg_ram.page_tokens = 32; cfg_ram.max_seq_len = 512;
    cfg_ram.head_group_size = 2; cfg_ram.sink_pages = 1; cfg_ram.recent_pages = 1;
    cfg_ram.ram_fraction = 1.0f; cfg_ram.num_threads = 2;

    cfg_nvme = cfg_ram;
    cfg_nvme.ram_fraction = 0.35f;
    cfg_nvme.nvme_slab_path = slab.c_str();

    {
        mnemo_kv_handle_t* h_ram  = mnemo_kv_create(&cfg_ram);
        mnemo_kv_handle_t* h_nvme = mnemo_kv_create(&cfg_nvme);
        CHECK(h_ram && h_nvme, "QSA handle create");

        std::vector<float> Qp(T * n_qh * d), Kp(T * n_kv * d), Vp(T * n_kv * d), Op(T * n_qh * d);
        for (auto& x : Qp) x = nd(rng); for (auto& x : Kp) x = nd(rng); for (auto& x : Vp) x = nd(rng);
        for (int L = 0; L < 2; ++L) {
            CHECK(mnemo_kv_step_batch_fp32(h_ram,  L, 0, T, Qp.data(), Kp.data(), Vp.data(), Op.data(), kq_scale, 512) == 0, "qsa ram fill");
            CHECK(mnemo_kv_step_batch_fp32(h_nvme, L, 0, T, Qp.data(), Kp.data(), Vp.data(), Op.data(), kq_scale, 512) == 0, "qsa nvme fill");
        }

        // External QSA selects cells from evicted pages 1 and 4 (tokens 32..63 and 128..159)
        std::vector<int32_t> sel_cells;
        for (int c = 32; c < 64; ++c) sel_cells.push_back(c);
        for (int c = 128; c < 160; ++c) sel_cells.push_back(c);

        std::vector<float> qt(n_qh * d), kt(n_kv * d), vt(n_kv * d), oram(n_qh * d), onvme(n_qh * d);
        for (auto& x : qt) x = nd(rng); for (auto& x : kt) x = nd(rng); for (auto& x : vt) x = nd(rng);
        double max_diff = 0.0;
        for (int L = 0; L < 2; ++L) {
            CHECK(mnemo_kv_step_batch_qsa_fp32(h_ram,  L, T, 1, qt.data(), kt.data(), vt.data(), oram.data(),  kq_scale, 0, sel_cells.data(), static_cast<int32_t>(sel_cells.size())) == 0, "qsa ram");
            CHECK(mnemo_kv_step_batch_qsa_fp32(h_nvme, L, T, 1, qt.data(), kt.data(), vt.data(), onvme.data(), kq_scale, 0, sel_cells.data(), static_cast<int32_t>(sel_cells.size())) == 0, "qsa nvme");
            for (size_t i = 0; i < oram.size(); ++i) max_diff = std::max<double>(max_diff, std::fabs(oram[i] - onvme[i]));
        }
        mnemo_kv_destroy(h_ram);
        mnemo_kv_destroy(h_nvme);
        std::cout << "[PASS] Test 12 (QSA External-Index D=256 Hybrid NVMe Parity): max_diff=" << max_diff << "\n";
        CHECK(max_diff < 1e-6, "QSA NVMe parity mismatch!");
    }
#ifdef _WIN32
    DeleteFileA(slab.c_str());
#else
    std::remove(slab.c_str());
#endif
}

// Test 13: v2.1 GQA + Token-Tiled AVX2 Attention exact parity vs per-head reference (prefill & decode)
static void test_gqa_tiled_exact_parity() {
    std::mt19937 rng(1313);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const int32_t T_pre = 96, T_batch = 11, n_qh = 28, n_kv = 4, d = 128;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d));

    std::vector<float> Q1(T_pre * n_qh * d), K1(T_pre * n_kv * d), V1(T_pre * n_kv * d);
    std::vector<float> Q2(T_batch * n_qh * d), K2(T_batch * n_kv * d), V2(T_batch * n_kv * d);
    for (auto& x : Q1) x = nd(rng); for (auto& x : K1) x = nd(rng); for (auto& x : V1) x = nd(rng);
    for (auto& x : Q2) x = nd(rng); for (auto& x : K2) x = nd(rng); for (auto& x : V2) x = nd(rng);

    EngineConfig cfg;
    cfg.num_layers = 1; cfg.num_q_heads = n_qh; cfg.num_kv_heads = n_kv;
    cfg.head_dim = d; cfg.page_tokens = 32; cfg.max_seq_len = 256;
    cfg.head_group_size = 4; cfg.ram_fraction = 1.0f; cfg.num_threads = 4;
    cfg.kv_quant_mode = MNEMO_KV_QUANT_FP16;

    MnemoKVEngine eng(cfg);
    std::vector<float> out1(T_pre * n_qh * d), out2(T_batch * n_qh * d);
    CHECK(eng.step_batch_fp32(0, 0, T_pre, Q1.data(), K1.data(), V1.data(), out1.data(), kq_scale, 256) == 0, "tiled prefill");
    CHECK(eng.step_batch_fp32(0, T_pre, T_batch, Q2.data(), K2.data(), V2.data(), out2.data(), kq_scale, 256) == 0, "tiled cont");

    // Verify every single query in T_batch against exact FP64 causal attention over FP16-rounded K/V
    const int32_t T_tot = T_pre + T_batch;
    std::vector<uint16_t> K16(T_tot * n_kv * d), V16(T_tot * n_kv * d);
    fp32_to_fp16_vec(K1.data(), K16.data(), T_pre * n_kv * d);
    fp32_to_fp16_vec(V1.data(), V16.data(), T_pre * n_kv * d);
    fp32_to_fp16_vec(K2.data(), K16.data() + T_pre * n_kv * d, T_batch * n_kv * d);
    fp32_to_fp16_vec(V2.data(), V16.data() + T_pre * n_kv * d, T_batch * n_kv * d);

    double max_err = 0.0;
    const int32_t gqa = n_qh / n_kv;
    for (int32_t t = 0; t < T_batch; ++t) {
        int32_t max_k = T_pre + t + 1;
        for (int32_t qh = 0; qh < n_qh; ++qh) {
            int32_t kh = qh / gqa;
            const float* qp = Q2.data() + static_cast<size_t>(t) * n_qh * d + qh * d;
            std::vector<double> sc(max_k);
            double mx = -1e30;
            for (int32_t s = 0; s < max_k; ++s) {
                double dot = 0.0;
                const uint16_t* kp = K16.data() + static_cast<size_t>(s) * n_kv * d + kh * d;
                for (int32_t i = 0; i < d; ++i) dot += static_cast<double>(qp[i]) * fp16_to_fp32_scalar(kp[i]);
                sc[s] = dot * kq_scale;
                mx = std::max(mx, sc[s]);
            }
            double sum_w = 0.0;
            std::vector<double> acc(d, 0.0);
            for (int32_t s = 0; s < max_k; ++s) {
                double w = std::exp(sc[s] - mx);
                sum_w += w;
                const uint16_t* vp = V16.data() + static_cast<size_t>(s) * n_kv * d + kh * d;
                for (int32_t i = 0; i < d; ++i) acc[i] += w * fp16_to_fp32_scalar(vp[i]);
            }
            const float* op = out2.data() + static_cast<size_t>(t) * n_qh * d + qh * d;
            for (int32_t i = 0; i < d; ++i) {
                max_err = std::max(max_err, std::fabs(op[i] - acc[i] / sum_w));
            }
        }
    }
    std::cout << "[PASS] Test 13 (v2.1 GQA+Token-Tiled AVX2 Exact Parity, 28Q/4KV): max_fp64_err=" << max_err << "\n";
    CHECK(max_err < 1e-5, "GQA+Token-Tiled attention diverged from FP64 reference!");
}

// Test 14: v2.1 K8V4 Asymmetric KV (Q8_0 K + Q4_0 V = 2.29x smaller than FP16) Hybrid NVMe Parity
static void test_k8v4_kv_nvme_parity() {
    std::mt19937 rng(1414);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    const int32_t T = 160, n_qh = 28, n_kv = 4, d = 128;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d));
    std::vector<float> Q(T * n_qh * d), K(T * n_kv * d), V(T * n_kv * d);
    for (auto& x : Q) x = nd(rng); for (auto& x : K) x = nd(rng); for (auto& x : V) x = nd(rng);

    std::string slab = "test_mnemo_kv_k8v4_slab.bin";
    mnemo_kv_config_t cfg_f16, cfg_k8v4;
    mnemo_kv_default_config(&cfg_f16);
    cfg_f16.num_layers = 1; cfg_f16.num_q_heads = n_qh; cfg_f16.num_kv_heads = n_kv;
    cfg_f16.head_dim = d; cfg_f16.page_tokens = 32; cfg_f16.max_seq_len = 256;
    cfg_f16.head_group_size = 4; cfg_f16.ram_fraction = 1.0f; cfg_f16.num_threads = 4;
    cfg_f16.kv_quant_mode = MNEMO_KV_QUANT_FP16;

    cfg_k8v4 = cfg_f16;
    cfg_k8v4.ram_fraction = 0.25f;
    cfg_k8v4.sink_pages = 1; cfg_k8v4.recent_pages = 1;
    cfg_k8v4.nvme_slab_path = slab.c_str();
    cfg_k8v4.kv_quant_mode = MNEMO_KV_QUANT_K8V4;

    {
        mnemo_kv_handle_t* h_f16  = mnemo_kv_create(&cfg_f16);
        mnemo_kv_handle_t* h_k8v4 = mnemo_kv_create(&cfg_k8v4);
        CHECK(h_f16 && h_k8v4, "K8V4 KV handle create failed");

        std::vector<float> out_f16(T * n_qh * d), out_k8v4(T * n_qh * d);
        CHECK(mnemo_kv_step_batch_fp32(h_f16,  0, 0, 128, Q.data(), K.data(), V.data(), out_f16.data(),  kq_scale, 512) == 0, "f16 prefill");
        CHECK(mnemo_kv_step_batch_fp32(h_k8v4, 0, 0, 128, Q.data(), K.data(), V.data(), out_k8v4.data(), kq_scale, 512) == 0, "k8v4 prefill");
        for (int t = 128; t < T; ++t) {
            CHECK(mnemo_kv_step_batch_fp32(h_f16,  0, t, 1, Q.data() + t * n_qh * d, K.data() + t * n_kv * d, V.data() + t * n_kv * d, out_f16.data()  + t * n_qh * d, kq_scale, 512) == 0, "f16 dec");
            CHECK(mnemo_kv_step_batch_fp32(h_k8v4, 0, t, 1, Q.data() + t * n_qh * d, K.data() + t * n_kv * d, V.data() + t * n_kv * d, out_k8v4.data() + t * n_qh * d, kq_scale, 512) == 0, "k8v4 dec");
        }

        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (size_t i = 128 * n_qh * d; i < out_f16.size(); ++i) {
            dot += out_f16[i] * out_k8v4[i];
            n1 += out_f16[i] * out_f16[i];
            n2 += out_k8v4[i] * out_k8v4[i];
        }
        double cos_sim = dot / std::sqrt(n1 * n2);
        mnemo_kv_stats_t st{};
        mnemo_kv_get_stats(h_k8v4, &st);
        mnemo_kv_destroy(h_f16);
        mnemo_kv_destroy(h_k8v4);
        std::cout << "[PASS] Test 14 (v2.1 K8V4 Asymmetric Hybrid NVMe Parity): cos=" << cos_sim
                  << ", ssd_writes=" << st.total_ssd_writes << ", bytes_wr=" << st.ssd_bytes_written << "\n";
        CHECK(cos_sim > 0.990, "K8V4 cosine similarity too low!");
        CHECK(st.total_ssd_writes > 0, "Expected K8V4 NVMe evictions");
    }
#ifdef _WIN32
    DeleteFileA(slab.c_str());
#else
    std::remove(slab.c_str());
#endif
}

// Test 15: v2.1 Score-Adaptive Layer Budget + MTP (n_tokens=2) Rollback Parity
static void test_adaptive_budget_and_mtp_rollback() {
    EngineConfig cfg;
    cfg.num_layers = 1; cfg.num_q_heads = 28; cfg.num_kv_heads = 4;
    cfg.head_dim = 128; cfg.page_tokens = 32; cfg.max_seq_len = 8192;
    cfg.head_group_size = 4; cfg.sink_pages = 2; cfg.recent_pages = 4;
    cfg.quest_alpha = 0.25f; cfg.enable_successor_cofetch = true;
    cfg.adaptive_top_p = 0.92f; cfg.min_budget_frac = 0.04f;

    QuestIndex qi;
    qi.init(cfg);

    // Local layer: strong signal ONLY on recent pages (252..255), zero elsewhere -> should prune well below full 12.5% (32 pages)!
    std::vector<uint16_t> k_zero(4 * 128, 0), k_hot(4 * 128);
    std::vector<float> hot_f(4 * 128, 1.5f);
    fp32_to_fp16_vec(hot_f.data(), k_hot.data(), 4 * 128);
    for (int p = 0; p < 256; ++p) {
        const uint16_t* kp = (p >= 252) ? k_hot.data() : k_zero.data();
        for (int t = 0; t < 32; ++t) qi.update_token_fp16(0, p, t == 0, kp);
    }
    std::vector<float> q_local(28 * 128, 1.5f);
    std::vector<std::vector<int32_t>> sel_local;
    qi.select_pages_per_group(0, 256, q_local.data(), 32, sel_local);
    CHECK(static_cast<int32_t>(sel_local[0].size()) <= 14, "Adaptive budget should prune local layer well below 32 pages!");

    // MTP n_tokens=2 verify + reject rollback parity on K8V4
    std::mt19937 rng(1515);
    std::normal_distribution<float> nd(0.0f, 0.4f);
    const int32_t n_qh = 16, n_kv = 2, d = 256;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d));
    mnemo_kv_config_t mc;
    mnemo_kv_default_config(&mc);
    mc.num_layers = 2; mc.num_q_heads = n_qh; mc.num_kv_heads = n_kv; mc.head_dim = d;
    mc.page_tokens = 32; mc.max_seq_len = 256; mc.head_group_size = 2;
    mc.ram_fraction = 1.0f; mc.num_threads = 4; mc.kv_quant_mode = MNEMO_KV_QUANT_K8V4;

    mnemo_kv_handle_t* h_mtp = mnemo_kv_create(&mc);
    mnemo_kv_handle_t* h_ref = mnemo_kv_create(&mc);
    CHECK(h_mtp && h_ref, "MTP handles create");

    std::vector<float> Qp(63 * n_qh * d), Kp(63 * n_kv * d), Vp(63 * n_kv * d), Op(63 * n_qh * d);
    for (auto& x : Qp) x = nd(rng); for (auto& x : Kp) x = nd(rng); for (auto& x : Vp) x = nd(rng);
    for (int L = 0; L < 2; ++L) {
        CHECK(mnemo_kv_step_batch_fp32(h_mtp, L, 0, 63, Qp.data(), Kp.data(), Vp.data(), Op.data(), kq_scale, 256) == 0, "mtp pre");
        CHECK(mnemo_kv_step_batch_fp32(h_ref, L, 0, 63, Qp.data(), Kp.data(), Vp.data(), Op.data(), kq_scale, 256) == 0, "ref pre");
    }
    // Verify 2 tokens across page boundary (63, 64), reject token 64, then verify new token at 64!
    std::vector<float> Qv(2 * n_qh * d), Kv(2 * n_kv * d), Vv(2 * n_kv * d), Ov(2 * n_qh * d);
    for (auto& x : Qv) x = nd(rng); for (auto& x : Kv) x = nd(rng); for (auto& x : Vv) x = nd(rng);
    for (int L = 0; L < 2; ++L) {
        CHECK(mnemo_kv_step_batch_fp32(h_mtp, L, 63, 2, Qv.data(), Kv.data(), Vv.data(), Ov.data(), kq_scale, 256) == 0, "mtp n=2");
        CHECK(mnemo_kv_step_batch_fp32(h_ref, L, 63, 1, Qv.data(), Kv.data(), Vv.data(), Ov.data(), kq_scale, 256) == 0, "ref n=1");
    }
    // Next step arrives at pos0=64 (auto-truncating rejected draft token 64 in h_mtp!)
    std::vector<float> Qn(n_qh * d), Kn(n_kv * d), Vn(n_kv * d), O_mtp(n_qh * d), O_ref(n_qh * d);
    for (auto& x : Qn) x = nd(rng); for (auto& x : Kn) x = nd(rng); for (auto& x : Vn) x = nd(rng);
    double max_diff = 0.0;
    for (int L = 0; L < 2; ++L) {
        CHECK(mnemo_kv_step_batch_fp32(h_mtp, L, 64, 1, Qn.data(), Kn.data(), Vn.data(), O_mtp.data(), kq_scale, 256) == 0, "mtp next");
        CHECK(mnemo_kv_step_batch_fp32(h_ref, L, 64, 1, Qn.data(), Kn.data(), Vn.data(), O_ref.data(), kq_scale, 256) == 0, "ref next");
        for (size_t i = 0; i < O_mtp.size(); ++i) max_diff = std::max<double>(max_diff, std::fabs(O_mtp[i] - O_ref[i]));
    }
    mnemo_kv_destroy(h_mtp);
    mnemo_kv_destroy(h_ref);
    std::cout << "[PASS] Test 15 (v2.1 Adaptive Budget + MTP n=2 Boundary Rollback): local_pages="
              << sel_local[0].size() << "/32, rollback_max_diff=" << max_diff << "\n";
    CHECK(max_diff < 1e-6, "MTP boundary rollback diverged!");
}

// Test 16: v3.0 Cooperative External-Threadpool MT (nth=3 & nth=4) Exact Parity + Offset-Binary Q7 + LServe Step Reuse
static void test_v30_cooperative_mt_and_step_reuse() {
    std::mt19937 rng(3030);
    std::normal_distribution<float> nd(0.0f, 0.45f);
    const int32_t n_qh = 32, n_kv = 2, d = 128, T_pre = 512, T_dec = 12;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d));

    std::vector<float> Qp(T_pre * n_qh * d), Kp(T_pre * n_kv * d), Vp(T_pre * n_kv * d);
    std::vector<float> Qd(T_dec * n_qh * d), Kd(T_dec * n_kv * d), Vd(T_dec * n_kv * d);
    for (auto& x : Qp) x = nd(rng); for (auto& x : Kp) x = nd(rng); for (auto& x : Vp) x = nd(rng);
    for (auto& x : Qd) x = nd(rng); for (auto& x : Kd) x = nd(rng); for (auto& x : Vd) x = nd(rng);

    for (int32_t nth : {3, 4}) {
        mnemo_kv_config_t cfg;
        mnemo_kv_default_config(&cfg);
        cfg.num_layers = 1; cfg.num_q_heads = n_qh; cfg.num_kv_heads = n_kv;
        cfg.head_dim = d; cfg.page_tokens = 32; cfg.max_seq_len = 1024;
        cfg.head_group_size = 2; cfg.ram_fraction = 1.0f; cfg.num_threads = 1;
        cfg.kv_quant_mode = MNEMO_KV_QUANT_K8V4; cfg.attn_budget_frac = 0.25f;
        cfg.step_reuse_interval = 4;

        mnemo_kv_handle_t* h_ref = mnemo_kv_create(&cfg);
        mnemo_kv_handle_t* h_mt  = mnemo_kv_create(&cfg);
        CHECK(h_ref && h_mt, "v3.0 MT handle create");

        std::vector<float> out_ref(T_pre * n_qh * d), out_mt(T_pre * n_qh * d);
        CHECK(mnemo_kv_step_batch_fp32(h_ref, 0, 0, T_pre, Qp.data(), Kp.data(), Vp.data(), out_ref.data(), kq_scale, 256) == 0, "ref prefill");

        auto run_mt_step = [&](int32_t pos0, int32_t nt, const float* q, const float* k, const float* v, float* o) {
            std::vector<std::thread> ts;
            std::atomic<int> err{0};
            for (int32_t t = 0; t < nth; ++t) {
                ts.emplace_back([&, t] {
                    int rc = mnemo_kv_step_batch_mt_fp32(h_mt, 0, pos0, nt, q, k, v, o, kq_scale, 256, t, nth);
                    if (rc != 0) err.store(rc);
                });
            }
            for (auto& th : ts) th.join();
            CHECK(err.load() == 0, "mt step failed");
        };

        run_mt_step(0, T_pre, Qp.data(), Kp.data(), Vp.data(), out_mt.data());
        double max_diff = 0.0;
        for (size_t i = 0; i < out_ref.size(); ++i) max_diff = std::max<double>(max_diff, std::fabs(out_ref[i] - out_mt[i]));
        CHECK(max_diff < 1e-5, "v3.0 MT prefill diverged from single-thread!");

        std::vector<float> od_ref(n_qh * d), od_mt(n_qh * d);
        for (int32_t t = 0; t < T_dec; ++t) {
            const float* q = Qd.data() + static_cast<size_t>(t) * n_qh * d;
            const float* k = Kd.data() + static_cast<size_t>(t) * n_kv * d;
            const float* v = Vd.data() + static_cast<size_t>(t) * n_kv * d;
            CHECK(mnemo_kv_step_batch_fp32(h_ref, 0, T_pre + t, 1, q, k, v, od_ref.data(), kq_scale, 256) == 0, "ref dec");
            run_mt_step(T_pre + t, 1, q, k, v, od_mt.data());
            for (size_t i = 0; i < od_ref.size(); ++i) max_diff = std::max<double>(max_diff, std::fabs(od_ref[i] - od_mt[i]));
        }
        // Verify truncate cleanly resets step reuse state and stays exact
        CHECK(mnemo_kv_truncate(h_ref, T_pre + 2) == 0, "ref trunc");
        CHECK(mnemo_kv_truncate(h_mt,  T_pre + 2) == 0, "mt trunc");
        CHECK(mnemo_kv_step_batch_fp32(h_ref, 0, T_pre + 2, 1, Qd.data(), Kd.data(), Vd.data(), od_ref.data(), kq_scale, 256) == 0, "ref post-trunc");
        run_mt_step(T_pre + 2, 1, Qd.data(), Kd.data(), Vd.data(), od_mt.data());
        for (size_t i = 0; i < od_ref.size(); ++i) max_diff = std::max<double>(max_diff, std::fabs(od_ref[i] - od_mt[i]));

        mnemo_kv_destroy(h_ref);
        mnemo_kv_destroy(h_mt);
        std::cout << "[PASS] Test 16 (v3.0 Cooperative MT nth=" << nth << " + Offset-Binary K + StepReuse=4): max_diff=" << max_diff << "\n";
        CHECK(max_diff < 1e-5, "v3.0 MT decode/truncate diverged from single-thread!");
    }
}

// Test 17: v4.0 Sub-Linear Constant-Time Budget Cap (`max_budget_pages`) + HiSparse RAM LRU Cap (`max_ram_pages`)
static void test_v40_constant_budget_and_ram_cap() {
    mnemo_kv_config_t cfg;
    mnemo_kv_default_config(&cfg);
    cfg.num_layers = 1; cfg.num_q_heads = 16; cfg.num_kv_heads = 2;
    cfg.head_dim = 128; cfg.page_tokens = 32; cfg.max_seq_len = 131072; // 4096 pages (128K!)
    cfg.head_group_size = 2; cfg.attn_budget_frac = 0.125f;
    cfg.sink_pages = 2; cfg.recent_pages = 4;
    cfg.max_budget_pages = 48; // constant O(1) cap = 1536 tokens even at 128K (vs 512 linear!)
    cfg.min_budget_pages = 10;
    cfg.max_ram_pages = 128;   // HiSparse constant RAM cap
    cfg.ram_fraction = 1.0f;
    cfg.num_threads = 4;
    cfg.enable_hierarchical_quest = 1;

    EngineConfig ec = EngineConfig::from_c(cfg);
    QuestIndex qi;
    qi.init(ec);

    // Populate 2048 pages (64K ctx) with random background + ONE planted distant needle at page 777!
    std::mt19937 rng(4040);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> kf(2 * 128);
    std::vector<uint16_t> k16(2 * 128);
    std::vector<float> needle_dir(128, 0.0f);
    for (int i = 0; i < 128; ++i) needle_dir[i] = ((i % 2) == 0) ? 1.0f : -1.0f;

    const int32_t N_PAGES = 2048;
    const int32_t NEEDLE_PAGE = 777;
    for (int32_t p = 0; p < N_PAGES; ++p) {
        for (int32_t i = 0; i < 2 * 128; ++i) kf[i] = nd(rng);
        fp32_to_fp16_vec(kf.data(), k16.data(), 2 * 128);
        qi.update_token_fp16(0, p, true, k16.data());
        if (p == NEEDLE_PAGE) {
            // Plant a single sharp needle token inside page 777 (out of 32 tokens!)
            for (int kh = 0; kh < 2; ++kh) {
                for (int i = 0; i < 128; ++i) kf[kh * 128 + i] = needle_dir[i] * 3.5f;
            }
            fp32_to_fp16_vec(kf.data(), k16.data(), 2 * 128);
            qi.update_token_fp16(0, p, false, k16.data());
        } else {
            for (int32_t i = 0; i < 2 * 128; ++i) kf[i] = nd(rng);
            fp32_to_fp16_vec(kf.data(), k16.data(), 2 * 128);
            qi.update_token_fp16(0, p, false, k16.data());
        }
        qi.finalize_page_q8(0, p);
    }

    // Retrieval query pointing squarely at the distant needle at page 777
    std::vector<float> q_needle(16 * 128);
    for (int qh = 0; qh < 16; ++qh) {
        for (int i = 0; i < 128; ++i) q_needle[qh * 128 + i] = needle_dir[i] * 2.0f;
    }

    SpinThreadPool pool(4);
    std::vector<std::vector<int32_t>> sel;
    qi.select_pages_per_group(0, N_PAGES, q_needle.data(), 48, sel, &pool);
    bool found_needle = std::binary_search(sel[0].begin(), sel[0].end(), NEEDLE_PAGE);
    uint64_t scored_hier = qi.last_pages_scored();
    CHECK(static_cast<int32_t>(sel[0].size()) <= 48, "v4.0 max_budget_pages cap violated!");
    CHECK(found_needle, "v4.0 2-level Hierarchical Superblock Quest missed planted distant needle at 64K!");
    CHECK(scored_hier < static_cast<uint64_t>(N_PAGES * 6 / 10), "v4.0 Hierarchical Quest did not prune coarse superblocks!");

    // Test 18: Zero-training Streaming-vs-Retrieval O(1) floor (`min_budget_pages = 10` at 64K!)
    EngineConfig ec_adapt = ec;
    ec_adapt.adaptive_top_p = 0.80f;
    ec_adapt.min_budget_pages = 10;
    QuestIndex qi_adapt;
    qi_adapt.init(ec_adapt);
    std::vector<float> stream_dir(128, 1.0f);
    std::vector<uint16_t> k_stream16(2 * 128), k_noise16(2 * 128);
    for (int kh = 0; kh < 2; ++kh) for (int i = 0; i < 128; ++i) kf[kh * 128 + i] = stream_dir[i] * 3.0f;
    fp32_to_fp16_vec(kf.data(), k_stream16.data(), 2 * 128);
    for (int32_t p = 0; p < N_PAGES; ++p) {
        if (p < 2 || p >= N_PAGES - 4) {
            qi_adapt.update_token_fp16(0, p, true, k_stream16.data());
        } else {
            for (int32_t i = 0; i < 2 * 128; ++i) kf[i] = nd(rng) * 0.2f;
            fp32_to_fp16_vec(kf.data(), k_noise16.data(), 2 * 128);
            qi_adapt.update_token_fp16(0, p, true, k_noise16.data());
        }
        qi_adapt.finalize_page_q8(0, p);
    }
    std::vector<float> q_stream(16 * 128);
    for (int qh = 0; qh < 16; ++qh) for (int i = 0; i < 128; ++i) q_stream[qh * 128 + i] = stream_dir[i] * 2.0f;
    std::vector<std::vector<int32_t>> sel_stream;
    qi_adapt.select_pages_per_group(0, N_PAGES, q_stream.data(), 48, sel_stream, &pool);
    CHECK(static_cast<int32_t>(sel_stream[0].size()) <= 12, "v4.0 Streaming layer failed to stop at constant min_budget_pages!");

    std::cout << "[PASS] Test 17-18 (v4.0 2-Level Hierarchical Superblock Quest + O(1) Streaming/Retrieval Cap @ 64K): "
              << "needle_found=" << found_needle << ", hier_boxes=" << scored_hier << "/" << N_PAGES
              << ", retr_pages=" << sel[0].size() << ", stream_pages=" << sel_stream[0].size() << "\n";
}

// Test 19: v4.0 FreeKV Query-Cosine Guard (reuses when cos>=0.85, immediately refreshes Quest on sudden focus shift!)
static void test_v40_freekv_cosine_guard() {
    std::mt19937 rng(4041);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    const int32_t n_qh = 8, n_kv = 2, d = 128;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d));

    // Verify cosine similarity AVX2 kernel directly
    std::vector<float> q1(n_qh * d), q2(n_qh * d), q_orth(n_qh * d);
    for (int h = 0; h < n_qh; ++h) {
        for (int i = 0; i < d; ++i) {
            q1[h * d + i]     = (i < 64) ? 1.0f : 0.0f;
            q2[h * d + i]     = (i < 64) ? 1.0f : 0.05f;
            q_orth[h * d + i] = (i >= 64) ? 1.0f : 0.0f;
        }
    }
    float cos_same = query_cosine_similarity_avx2(q1.data(), q2.data(), n_qh, d);
    float cos_orth = query_cosine_similarity_avx2(q1.data(), q_orth.data(), n_qh, d);
    CHECK(cos_same > 0.99f && cos_orth < 0.01f, "query_cosine_similarity_avx2 accuracy failed!");

    // Build 1024-token cache with Needle A in page 5 (first 64 dims) and Needle B in page 15 (last 64 dims)
    mnemo_kv_config_t cfg;
    mnemo_kv_default_config(&cfg);
    cfg.num_layers = 1; cfg.num_q_heads = n_qh; cfg.num_kv_heads = n_kv;
    cfg.head_dim = d; cfg.page_tokens = 32; cfg.max_seq_len = 2048;
    cfg.head_group_size = 2; cfg.attn_budget_frac = 0.25f;
    cfg.max_budget_pages = 10; cfg.sink_pages = 2; cfg.recent_pages = 4;
    cfg.ram_fraction = 1.0f; cfg.num_threads = 1;
    cfg.kv_quant_mode = MNEMO_KV_QUANT_FP16;
    cfg.step_reuse_interval = 8;
    cfg.reuse_cosine_thresh = 0.85f;

    mnemo_kv_handle_t* h = mnemo_kv_create(&cfg);
    CHECK(h != nullptr, "FreeKV guard handle create");

    const int32_t T_pre = 1024;
    std::vector<float> Qp(T_pre * n_qh * d, 0.0f), Kp(T_pre * n_kv * d), Vp(T_pre * n_kv * d, 0.0f), Op(T_pre * n_qh * d);
    for (int t = 0; t < T_pre; ++t) {
        int page = t / 32;
        for (int kh = 0; kh < n_kv; ++kh) {
            for (int i = 0; i < d; ++i) {
                Kp[(t * n_kv + kh) * d + i] = nd(rng) * 0.1f;
                if (page == 5 && (t % 32) == 0 && i < 64)  { Kp[(t * n_kv + kh) * d + i] = 4.0f; Vp[(t * n_kv + kh) * d + i] = 10.0f; }
                if (page == 15 && (t % 32) == 0 && i >= 64) { Kp[(t * n_kv + kh) * d + i] = 4.0f; Vp[(t * n_kv + kh) * d + i] = -10.0f; }
            }
        }
    }
    CHECK(mnemo_kv_step_batch_fp32(h, 0, 0, T_pre, Qp.data(), Kp.data(), Vp.data(), Op.data(), kq_scale, 256) == 0, "freekv pre");

    std::vector<float> k_zero(n_kv * d, 0.0f), v_zero(n_kv * d, 0.0f), o1(n_qh * d), o2(n_qh * d);
    // Step 1: Query points to Needle A (page 5) -> arms step_reuse_interval = 8!
    CHECK(mnemo_kv_step_batch_fp32(h, 0, T_pre, 1, q1.data(), k_zero.data(), v_zero.data(), o1.data(), kq_scale, 256) == 0, "freekv step1");
    // Step 2 (IMMEDIATELY next step, while reuse_countdown == 7!): Query shifts orthogonally to Needle B (page 15)!
    // Without cosine guard, blind reuse would miss page 15 and return ~0; WITH cosine guard, cos=0 < 0.85 triggers fresh Quest and retrieves -10!
    CHECK(mnemo_kv_step_batch_fp32(h, 0, T_pre + 1, 1, q_orth.data(), k_zero.data(), v_zero.data(), o2.data(), kq_scale, 256) == 0, "freekv step2");
    CHECK(o1[0] > 5.0f, "Step 1 failed to retrieve Needle A!");
    CHECK(o2[64] < -5.0f, "FreeKV cosine guard failed to trigger fresh Quest on orthogonal focus shift!");

    mnemo_kv_destroy(h);
    std::cout << "[PASS] Test 19 (v4.0 FreeKV Query-Cosine Guard): cos_same=" << cos_same
              << ", cos_orth=" << cos_orth << ", needleA_out=" << o1[0] << ", needleB_out=" << o2[64] << "\n";
}

// Test 20: v4.0 Native `attn_sinks` (`softmax_offset`) Exact FP64 Parity (Flint v1.1 / gpt-oss support)
static void test_v40_attn_sinks_exact_parity() {
    std::mt19937 rng(4042);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const int32_t T_pre = 64, T_dec = 4, n_qh = 32, n_kv = 4, d = 128;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d));

    std::vector<float> Qp(T_pre * n_qh * d), Kp(T_pre * n_kv * d), Vp(T_pre * n_kv * d);
    std::vector<float> Qd(T_dec * n_qh * d), Kd(T_dec * n_kv * d), Vd(T_dec * n_kv * d);
    std::vector<float> sinks(n_qh);
    for (auto& x : Qp) x = nd(rng); for (auto& x : Kp) x = nd(rng); for (auto& x : Vp) x = nd(rng);
    for (auto& x : Qd) x = nd(rng); for (auto& x : Kd) x = nd(rng); for (auto& x : Vd) x = nd(rng);
    for (int h = 0; h < n_qh; ++h) sinks[h] = -2.0f + 0.35f * h; // covers both s < max and s > max!

    mnemo_kv_config_t cfg;
    mnemo_kv_default_config(&cfg);
    cfg.num_layers = 1; cfg.num_q_heads = n_qh; cfg.num_kv_heads = n_kv;
    cfg.head_dim = d; cfg.page_tokens = 32; cfg.max_seq_len = 256;
    cfg.head_group_size = 4; cfg.ram_fraction = 1.0f; cfg.num_threads = 1;
    cfg.kv_quant_mode = MNEMO_KV_QUANT_FP16;

    mnemo_kv_handle_t* h = mnemo_kv_create(&cfg);
    CHECK(h != nullptr, "sinks handle create");
    std::vector<float> Op(T_pre * n_qh * d), Od(T_dec * n_qh * d);

    auto run_mt = [&](int32_t pos0, int32_t nt, const float* q, const float* k, const float* v, float* o) {
        std::vector<std::thread> ts;
        std::atomic<int> err{0};
        for (int t = 0; t < 4; ++t) {
            ts.emplace_back([&, t] {
                int rc = mnemo_kv_step_batch_sinks_mt_fp32(h, 0, pos0, nt, q, k, v, o, kq_scale, 256, sinks.data(), t, 4);
                if (rc != 0) err.store(rc);
            });
        }
        for (auto& th : ts) th.join();
        CHECK(err.load() == 0, "sinks mt failed");
    };
    run_mt(0, T_pre, Qp.data(), Kp.data(), Vp.data(), Op.data());
    run_mt(T_pre, T_dec, Qd.data(), Kd.data(), Vd.data(), Od.data());

    // Reference exact FP64 attention with learnable softmax sink logit `sinks[qh]`
    const int32_t T_tot = T_pre + T_dec;
    std::vector<uint16_t> K16(T_tot * n_kv * d), V16(T_tot * n_kv * d);
    fp32_to_fp16_vec(Kp.data(), K16.data(), T_pre * n_kv * d);
    fp32_to_fp16_vec(Vp.data(), V16.data(), T_pre * n_kv * d);
    fp32_to_fp16_vec(Kd.data(), K16.data() + T_pre * n_kv * d, T_dec * n_kv * d);
    fp32_to_fp16_vec(Vd.data(), V16.data() + T_pre * n_kv * d, T_dec * n_kv * d);

    double max_err = 0.0;
    const int32_t gqa = n_qh / n_kv;
    for (int32_t t = 0; t < T_dec; ++t) {
        int32_t max_k = T_pre + t + 1;
        for (int32_t qh = 0; qh < n_qh; ++qh) {
            int32_t kh = qh / gqa;
            const float* qp = Qd.data() + static_cast<size_t>(t) * n_qh * d + qh * d;
            std::vector<double> sc(max_k);
            double mx = static_cast<double>(sinks[qh]);
            for (int32_t s = 0; s < max_k; ++s) {
                double dot = 0.0;
                const uint16_t* kp = K16.data() + static_cast<size_t>(s) * n_kv * d + kh * d;
                for (int32_t i = 0; i < d; ++i) dot += static_cast<double>(qp[i]) * fp16_to_fp32_scalar(kp[i]);
                sc[s] = dot * kq_scale;
                mx = std::max(mx, sc[s]);
            }
            double sum_w = std::exp(static_cast<double>(sinks[qh]) - mx);
            std::vector<double> acc(d, 0.0);
            for (int32_t s = 0; s < max_k; ++s) {
                double w = std::exp(sc[s] - mx);
                sum_w += w;
                const uint16_t* vp = V16.data() + static_cast<size_t>(s) * n_kv * d + kh * d;
                for (int32_t i = 0; i < d; ++i) acc[i] += w * fp16_to_fp32_scalar(vp[i]);
            }
            const float* op = Od.data() + static_cast<size_t>(t) * n_qh * d + qh * d;
            for (int32_t i = 0; i < d; ++i) {
                max_err = std::max(max_err, std::fabs(op[i] - acc[i] / sum_w));
            }
        }
    }
    mnemo_kv_destroy(h);
    std::cout << "[PASS] Test 20 (v4.0 Native attn_sinks Softmax Exact FP64 Parity, 32Q/4KV Flint shape): max_err=" << max_err << "\n";
    CHECK(max_err < 1e-5, "attn_sinks attention diverged from FP64 reference!");
}

// ---------------------------------------------------------------------------
// Test 21: v4.1 Per-Head Min Cosine Guard in FreeKV (single retrieval head pivot among 32 heads!)
// ---------------------------------------------------------------------------
static void test_v41_per_head_min_cosine_guard() {
    const int32_t n_qh = 32, n_kv = 2, d = 64, pt = 32;
    const int32_t num_pages = 80;
    const int32_t T_pre = num_pages * pt;

    mnemo_kv_config_t cfg;
    mnemo_kv_default_config(&cfg);
    cfg.num_layers = 1;
    cfg.num_q_heads = n_qh;
    cfg.num_kv_heads = n_kv;
    cfg.head_dim = d;
    cfg.page_tokens = pt;
    cfg.max_seq_len = 4096;
    cfg.head_group_size = n_kv;
    cfg.ram_fraction = 1.0f;
    cfg.kv_quant_mode = MNEMO_KV_QUANT_FP16;
    cfg.max_budget_pages = 16;
    cfg.step_reuse_interval = 6;
    cfg.reuse_cosine_thresh = 0.85f;
    cfg.reuse_min_head_cosine = 0.65f; // any single head < 0.65 forces refresh!
    cfg.enable_hierarchical_quest = 0;
    cfg.num_threads = 1;

    mnemo_kv_handle_t* h = mnemo_kv_create(&cfg);
    CHECK(h != nullptr, "Test 21 create failed");

    std::mt19937 rng(4101);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> K(static_cast<size_t>(T_pre) * n_kv * d);
    std::vector<float> V(static_cast<size_t>(T_pre) * n_kv * d);
    for (auto& x : K) x = nd(rng);
    for (auto& x : V) x = nd(rng);

    // Plant Needle A at page 20 (dim 0..15 = +3.0, V[0] = +7.0) and Needle B at page 55 (dim 16..31 = +3.0, V[1] = -9.0)
    auto plant_needle = [&](int32_t page, int32_t dim0, float v_val, int32_t v_dim) {
        int32_t tok = page * pt + 10;
        for (int32_t kh = 0; kh < n_kv; ++kh) {
            float* kp = K.data() + (static_cast<size_t>(tok) * n_kv + kh) * d;
            float* vp = V.data() + (static_cast<size_t>(tok) * n_kv + kh) * d;
            std::fill(kp, kp + d, 0.0f);
            for (int32_t i = dim0; i < dim0 + 16; ++i) kp[i] = 3.5f;
            std::fill(vp, vp + d, 0.0f);
            vp[v_dim] = v_val;
        }
    };
    plant_needle(20, 0,  +7.0f, 0);
    plant_needle(55, 16, -9.0f, 1);

    std::vector<float> Qpre(static_cast<size_t>(T_pre) * n_qh * d, 0.0f);
    std::vector<float> Opre(static_cast<size_t>(T_pre) * n_qh * d, 0.0f);
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d));
    CHECK(mnemo_kv_step_batch_fp32(h, 0, 0, T_pre, Qpre.data(), K.data(), V.data(), Opre.data(), kq_scale, 256) == 0, "Test 21 prefill failed");

    // Step 1: all 32 heads point at Needle A (dim 0..15)
    std::vector<float> Q1(static_cast<size_t>(n_qh) * d, 0.0f);
    for (int32_t qh = 0; qh < n_qh; ++qh) {
        for (int32_t i = 0; i < 16; ++i) Q1[static_cast<size_t>(qh) * d + i] = 3.5f;
    }
    std::vector<float> K1(static_cast<size_t>(n_kv) * d, 0.0f), V1(static_cast<size_t>(n_kv) * d, 0.0f), O1(static_cast<size_t>(n_qh) * d, 0.0f);
    CHECK(mnemo_kv_step_batch_fp32(h, 0, T_pre, 1, Q1.data(), K1.data(), V1.data(), O1.data(), kq_scale, 256) == 0, "Test 21 step1 failed");
    CHECK(O1[0] > 6.5f, "Test 21 step1 missed Needle A");

    // Step 2: 31 heads stay IDENTICAL (cos = 1.0), ONLY head 31 pivots orthogonally to Needle B (dim 16..31, cos = 0.0)!
    // Mean cos = 31/32 = 0.96875 (>= 0.85!), min cos = 0.0 (< 0.65!) -> v4.1 MUST refresh Quest and find Needle B!
    std::vector<float> Q2 = Q1;
    std::fill(Q2.data() + static_cast<size_t>(31) * d, Q2.data() + static_cast<size_t>(32) * d, 0.0f);
    for (int32_t i = 16; i < 32; ++i) Q2[static_cast<size_t>(31) * d + i] = 3.5f;

    float mean_c = 0.0f, min_c = 0.0f;
    query_cosine_stats_avx2(Q2.data(), Q1.data(), n_qh, d, &mean_c, &min_c);
    CHECK(mean_c > 0.95f && min_c < 0.05f, "Test 21 cosine stats wrong");

    std::vector<float> O2(static_cast<size_t>(n_qh) * d, 0.0f);
    CHECK(mnemo_kv_step_batch_fp32(h, 0, T_pre + 1, 1, Q2.data(), K1.data(), V1.data(), O2.data(), kq_scale, 256) == 0, "Test 21 step2 failed");
    float head31_v1 = O2[static_cast<size_t>(31) * d + 1];
    mnemo_kv_destroy(h);
    std::cout << "[PASS] Test 21 (v4.1 Per-Head Min Cosine Guard, 1/32 head pivot): mean_cos=" << mean_c
              << " min_cos=" << min_c << " head31_val=" << head31_v1 << " (target -9.0)\n";
    CHECK(head31_v1 < -8.0f, "Single-head pivot failed to refresh Quest and recover Needle B!");
}

// ---------------------------------------------------------------------------
// Test 22: v4.1 Per-Head Retrieval Anchor Protection under adaptive_top_p (1 retrieval head vs 31 streaming heads!)
// ---------------------------------------------------------------------------
static void test_v41_retrieval_head_protection_under_adaptive() {
    const int32_t n_qh = 32, n_kv = 2, d = 64, pt = 32;
    const int32_t num_pages = 120;
    const int32_t T_pre = num_pages * pt;

    mnemo_kv_config_t cfg;
    mnemo_kv_default_config(&cfg);
    cfg.num_layers = 1;
    cfg.num_q_heads = n_qh;
    cfg.num_kv_heads = n_kv;
    cfg.head_dim = d;
    cfg.page_tokens = pt;
    cfg.max_seq_len = 4096;
    cfg.head_group_size = n_kv;
    cfg.ram_fraction = 1.0f;
    cfg.kv_quant_mode = MNEMO_KV_QUANT_FP16;
    cfg.max_budget_pages = 32;
    cfg.min_budget_pages = 10;
    cfg.adaptive_top_p = 0.75f; // previously starved 1 retrieval head because 31 streaming heads hit > 0.75 on sink+recent!
    cfg.enable_hierarchical_quest = 0;
    cfg.num_threads = 1;

    mnemo_kv_handle_t* h = mnemo_kv_create(&cfg);
    CHECK(h != nullptr, "Test 22 create failed");

    std::mt19937 rng(4102);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<float> K(static_cast<size_t>(T_pre) * n_kv * d);
    std::vector<float> V(static_cast<size_t>(T_pre) * n_kv * d);
    for (auto& x : K) x = nd(rng);
    for (auto& x : V) x = nd(rng);

    // Sink page 0 strongly attracts the 31 streaming heads (dim 0..15 = +4.0)
    for (int32_t t = 0; t < pt; ++t) {
        for (int32_t kh = 0; kh < n_kv; ++kh) {
            float* kp = K.data() + (static_cast<size_t>(t) * n_kv + kh) * d;
            for (int32_t i = 0; i < 16; ++i) kp[i] = 4.0f;
        }
    }
    // Single distant needle at page 67 attracts ONLY head 17 (dim 32..47 = +4.0, V[5] = +11.5)
    {
        int32_t tok = 67 * pt + 15;
        for (int32_t kh = 0; kh < n_kv; ++kh) {
            float* kp = K.data() + (static_cast<size_t>(tok) * n_kv + kh) * d;
            float* vp = V.data() + (static_cast<size_t>(tok) * n_kv + kh) * d;
            std::fill(kp, kp + d, 0.0f);
            for (int32_t i = 32; i < 48; ++i) kp[i] = 4.0f;
            std::fill(vp, vp + d, 0.0f);
            vp[5] = 11.5f;
        }
    }

    std::vector<float> Qpre(static_cast<size_t>(T_pre) * n_qh * d, 0.0f);
    std::vector<float> Opre(static_cast<size_t>(T_pre) * n_qh * d, 0.0f);
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d));
    CHECK(mnemo_kv_step_batch_fp32(h, 0, 0, T_pre, Qpre.data(), K.data(), V.data(), Opre.data(), kq_scale, 256) == 0, "Test 22 prefill failed");

    // 31 streaming heads point at sink (dim 0..15), ONLY head 17 points at distant needle (dim 32..47)!
    std::vector<float> Qdec(static_cast<size_t>(n_qh) * d, 0.0f);
    for (int32_t qh = 0; qh < n_qh; ++qh) {
        if (qh == 17) {
            for (int32_t i = 32; i < 48; ++i) Qdec[static_cast<size_t>(qh) * d + i] = 4.0f;
        } else {
            for (int32_t i = 0; i < 16; ++i) Qdec[static_cast<size_t>(qh) * d + i] = 4.0f;
        }
    }
    std::vector<float> K1(static_cast<size_t>(n_kv) * d, 0.0f), V1(static_cast<size_t>(n_kv) * d, 0.0f), O1(static_cast<size_t>(n_qh) * d, 0.0f);
    CHECK(mnemo_kv_step_batch_fp32(h, 0, T_pre, 1, Qdec.data(), K1.data(), V1.data(), O1.data(), kq_scale, 256) == 0, "Test 22 decode failed");

    float h17_val = O1[static_cast<size_t>(17) * d + 5];
    mnemo_kv_stats_t st{};
    mnemo_kv_get_stats(h, &st);
    mnemo_kv_destroy(h);
    std::cout << "[PASS] Test 22 (v4.1 Per-Head Anchor Protection, 1 retrieval vs 31 streaming heads): h17_val="
              << h17_val << " (target +11.5) avg_pages=" << st.avg_selected_pages
              << " uncov_worst=" << st.last_uncovered_mass_worst << "\n";
    CHECK(h17_val > 10.5f, "Retrieval head 17 was starved by 31 streaming heads under adaptive_top_p!");
}

// ---------------------------------------------------------------------------
// Test 23: v4.1 Twilight UB Coverage Signal + Dynamic Budget Auto-Expansion
// ---------------------------------------------------------------------------
static void test_v41_coverage_auto_expansion_and_warning() {
    const int32_t n_qh = 8, n_kv = 2, d = 64, pt = 32;
    const int32_t num_pages = 160;
    const int32_t T_pre = num_pages * pt;

    auto make_kv_and_run = [&](int32_t expand_max, mnemo_kv_stats_t& out_st, float& out_v0) {
        mnemo_kv_config_t cfg;
        mnemo_kv_default_config(&cfg);
        cfg.num_layers = 1;
        cfg.num_q_heads = n_qh;
        cfg.num_kv_heads = n_kv;
        cfg.head_dim = d;
        cfg.page_tokens = pt;
        cfg.max_seq_len = 8192;
        cfg.head_group_size = n_kv;
        cfg.ram_fraction = 1.0f;
        cfg.kv_quant_mode = MNEMO_KV_QUANT_FP16;
        cfg.max_budget_pages = 16;          // tight base budget (only 10 mid pages after 6 sink+recent)
        cfg.coverage_target = 0.92f;        // require >= 92% per-head Quest coverage!
        cfg.expand_max_pages = expand_max;  // 0 = capped (warning), 64 = auto-expand!
        cfg.enable_hierarchical_quest = 0;
        cfg.enable_successor_cofetch = 0;
        cfg.num_threads = 1;

        mnemo_kv_handle_t* h = mnemo_kv_create(&cfg);
        CHECK(h != nullptr, "Test 23 create failed");

        std::mt19937 rng(4103);
        std::normal_distribution<float> nd(0.0f, 0.15f);
        std::vector<float> K(static_cast<size_t>(T_pre) * n_kv * d);
        std::vector<float> V(static_cast<size_t>(T_pre) * n_kv * d);
        for (auto& x : K) x = nd(rng);
        for (auto& x : V) x = 0.0f;

        // Spread equal attention mass across 24 distinct middle pages (pages 10, 14, 18, ..., 102)!
        // Base budget (10 mid pages) covers only ~10/24 = 41.7% (uncovered ~58.3%!) -> must trigger auto-expansion!
        for (int32_t m = 0; m < 24; ++m) {
            int32_t p = 10 + m * 4;
            int32_t tok = p * pt + 5;
            for (int32_t kh = 0; kh < n_kv; ++kh) {
                float* kp = K.data() + (static_cast<size_t>(tok) * n_kv + kh) * d;
                float* vp = V.data() + (static_cast<size_t>(tok) * n_kv + kh) * d;
                std::fill(kp, kp + d, 0.0f);
                for (int32_t i = 0; i < 16; ++i) kp[i] = 2.8f;
                vp[0] = 5.0f;
            }
        }

        std::vector<float> Qpre(static_cast<size_t>(T_pre) * n_qh * d, 0.0f);
        std::vector<float> Opre(static_cast<size_t>(T_pre) * n_qh * d, 0.0f);
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d));
        CHECK(mnemo_kv_step_batch_fp32(h, 0, 0, T_pre, Qpre.data(), K.data(), V.data(), Opre.data(), kq_scale, 256) == 0, "Test 23 prefill");
        mnemo_kv_reset_stats(h);

        std::vector<float> Qdec(static_cast<size_t>(n_qh) * d, 0.0f);
        for (int32_t qh = 0; qh < n_qh; ++qh) {
            for (int32_t i = 0; i < 16; ++i) Qdec[static_cast<size_t>(qh) * d + i] = 2.8f;
        }
        std::vector<float> K1(static_cast<size_t>(n_kv) * d, 0.0f), V1(static_cast<size_t>(n_kv) * d, 0.0f), O1(static_cast<size_t>(n_qh) * d, 0.0f);
        CHECK(mnemo_kv_step_batch_fp32(h, 0, T_pre, 1, Qdec.data(), K1.data(), V1.data(), O1.data(), kq_scale, 256) == 0, "Test 23 decode");
        mnemo_kv_get_stats(h, &out_st);
        out_v0 = O1[0];
        mnemo_kv_destroy(h);
    };

    mnemo_kv_stats_t st_cap{}, st_exp{};
    float v_cap = 0.0f, v_exp = 0.0f;
    make_kv_and_run(0,  st_cap, v_cap);
    make_kv_and_run(64, st_exp, v_exp);

    std::cout << "[PASS] Test 23 (v4.1 Coverage Auto-Expansion & Warning Signal): "
              << "capped(pages=" << st_cap.avg_selected_pages << ", uncov=" << st_cap.last_uncovered_mass_worst
              << ", warn=" << st_cap.coverage_warnings << ") -> expanded(pages=" << st_exp.avg_selected_pages
              << ", uncov=" << st_exp.last_uncovered_mass_worst << ", exp=" << st_exp.coverage_expansions
              << ", warn=" << st_exp.coverage_warnings << ")\n";
    CHECK(st_cap.coverage_warnings >= 1 && st_cap.last_uncovered_mass_worst > 0.30, "Capped run must emit coverage warning!");
    CHECK(st_exp.coverage_expansions >= 1 && st_exp.avg_selected_pages > 24.0, "Expanded run must auto-expand past base budget!");
    CHECK(st_exp.last_uncovered_mass_worst < 0.09, "Expanded run must achieve >= 91% coverage!");
}

// ---------------------------------------------------------------------------
// Test 24: v4.1 2-Level Hierarchical Superblock Multi-Needle Recall at 64K (2,048 pages, 4 heads x 4 needles)
// ---------------------------------------------------------------------------
static void test_v41_hierarchical_64k_multi_needle_recall() {
    const int32_t n_qh = 32, n_kv = 2, d = 64, pt = 32;
    const int32_t num_pages = 2048; // 65,536 tokens (256 Level-1 superblocks!)
    EngineConfig cfg;
    cfg.num_layers = 1;
    cfg.num_q_heads = n_qh;
    cfg.num_kv_heads = n_kv;
    cfg.head_dim = d;
    cfg.page_tokens = pt;
    cfg.max_seq_len = num_pages * pt + 64;
    cfg.head_group_size = n_kv;
    cfg.quest_alpha = 0.25f;
    cfg.enable_hierarchical_quest = true;
    cfg.adaptive_top_p = 0.75f;
    cfg.min_budget_pages = 12;
    cfg.max_budget_pages = 64;
    cfg.coverage_target = 0.90f;
    cfg.expand_max_pages = 128;

    QuestIndex qi;
    qi.init(cfg);

    std::mt19937 rng(4104);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> k_f32(static_cast<size_t>(n_kv) * d);
    std::vector<uint16_t> k_f16(static_cast<size_t>(n_kv) * d);

    // 4 distant 1-token needles in 4 separate 256-token superblocks
    const int32_t needle_pages[4] = { 213, 749, 1322, 1811 };
    const int32_t needle_heads[4] = { 3, 11, 19, 27 };
    const int32_t needle_dims[4]  = { 0, 16, 32, 48 };

    for (int32_t p = 0; p < num_pages; ++p) {
        // 2 representative filler tokens per page + needle token on needle pages
        for (int32_t t = 0; t < 3; ++t) {
            for (auto& x : k_f32) x = nd(rng);
            if (p < 2) {
                for (int32_t kh = 0; kh < n_kv; ++kh)
                    for (int32_t i = 0; i < 8; ++i) k_f32[static_cast<size_t>(kh) * d + i] = 3.5f;
            }
            if (t == 2) {
                for (int n = 0; n < 4; ++n) {
                    if (p == needle_pages[n]) {
                        for (int32_t kh = 0; kh < n_kv; ++kh) {
                            std::fill(k_f32.data() + static_cast<size_t>(kh) * d, k_f32.data() + static_cast<size_t>(kh + 1) * d, 0.0f);
                            for (int32_t i = needle_dims[n]; i < needle_dims[n] + 16; ++i) {
                                k_f32[static_cast<size_t>(kh) * d + i] = 4.5f;
                            }
                        }
                    }
                }
            }
            fp32_to_fp16_vec(k_f32.data(), k_f16.data(), n_kv * d);
            qi.update_token_fp16(0, p, t == 0, k_f16.data());
        }
        qi.finalize_page_q8(0, p);
    }

    // 28 streaming heads point at sink (dim 0..7); 4 retrieval heads point at 4 distinct distant needles!
    std::vector<float> q_rot(static_cast<size_t>(n_qh) * d, 0.0f);
    for (int32_t qh = 0; qh < n_qh; ++qh) {
        for (int32_t i = 0; i < 8; ++i) q_rot[static_cast<size_t>(qh) * d + i] = 3.5f;
    }
    for (int n = 0; n < 4; ++n) {
        float* qp = q_rot.data() + static_cast<size_t>(needle_heads[n]) * d;
        std::fill(qp, qp + d, 0.0f);
        for (int32_t i = needle_dims[n]; i < needle_dims[n] + 16; ++i) qp[i] = 4.5f;
    }

    std::vector<std::vector<int32_t>> sel;
    qi.select_pages_per_group(0, num_pages, q_rot.data(), 64, sel, nullptr, 256);
    CHECK(qi.is_hierarchical_active(), "Test 24 must run 2-level hierarchical path at 2048 pages");

    int hits = 0;
    for (int n = 0; n < 4; ++n) {
        if (std::binary_search(sel[0].begin(), sel[0].end(), needle_pages[n])) hits++;
    }
    std::cout << "[PASS] Test 24 (v4.1 64K 2-Level Hierarchical Multi-Needle Recall, 4/32 retrieval heads): "
              << hits << "/4 needles found, sel_pages=" << sel[0].size()
              << ", scored=" << qi.last_pages_scored() << "/" << num_pages
              << ", uncov_worst=" << qi.last_uncovered_worst() << "\n";
    CHECK(hits == 4, "Hierarchical 64K multi-needle recall missed at least one of the 4 needles!");
}

// ---------------------------------------------------------------------------
// Test 25: v4.1 Budget > RAM-Slots Safety Invariant (NEVER truncate recent_pages in Hybrid NVMe!)
// ---------------------------------------------------------------------------
static void test_v41_budget_gt_ram_slots_preserves_recent() {
    const int32_t n_qh = 8, n_kv = 2, d = 64, pt = 32;
    const int32_t num_pages = 80; // 2560 tokens
    const int32_t T_pre = num_pages * pt;
    const std::string slab_path = "test_mnemo_kv_v41_bgt_ram.bin";
    std::remove(slab_path.c_str());

    mnemo_kv_config_t cfg;
    mnemo_kv_default_config(&cfg);
    cfg.num_layers = 1;
    cfg.num_q_heads = n_qh;
    cfg.num_kv_heads = n_kv;
    cfg.head_dim = d;
    cfg.page_tokens = pt;
    cfg.max_seq_len = 3072;
    cfg.head_group_size = n_kv;
    cfg.ram_fraction = 0.20f;      // ram_slots = ~19 pages
    cfg.attn_budget_frac = 0.40f;  // budget_pages = ~32 > ram_slots! Previously truncated recent_pages!
    cfg.max_budget_pages = 40;
    cfg.kv_quant_mode = MNEMO_KV_QUANT_FP16;
    cfg.nvme_slab_path = slab_path.c_str();
    cfg.num_threads = 1;

    mnemo_kv_handle_t* h = mnemo_kv_create(&cfg);
    CHECK(h != nullptr, "Test 25 create failed");

    std::mt19937 rng(4105);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<float> K(static_cast<size_t>(T_pre) * n_kv * d);
    std::vector<float> V(static_cast<size_t>(T_pre) * n_kv * d);
    for (auto& x : K) x = nd(rng);
    for (auto& x : V) x = 0.0f;

    // Plant strong target in the VERY LAST complete page (page 79, recent window!) with V[3] = +13.0
    {
        int32_t tok = (num_pages - 1) * pt + 16;
        for (int32_t kh = 0; kh < n_kv; ++kh) {
            float* kp = K.data() + (static_cast<size_t>(tok) * n_kv + kh) * d;
            float* vp = V.data() + (static_cast<size_t>(tok) * n_kv + kh) * d;
            std::fill(kp, kp + d, 0.0f);
            for (int32_t i = 0; i < 16; ++i) kp[i] = 4.5f;
            vp[3] = 13.0f;
        }
    }

    std::vector<float> Qpre(static_cast<size_t>(T_pre) * n_qh * d, 0.0f);
    std::vector<float> Opre(static_cast<size_t>(T_pre) * n_qh * d, 0.0f);
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d));
    CHECK(mnemo_kv_step_batch_fp32(h, 0, 0, T_pre, Qpre.data(), K.data(), V.data(), Opre.data(), kq_scale, 256) == 0, "Test 25 prefill");

    std::vector<float> Qdec(static_cast<size_t>(n_qh) * d, 0.0f);
    for (int32_t qh = 0; qh < n_qh; ++qh) {
        for (int32_t i = 0; i < 16; ++i) Qdec[static_cast<size_t>(qh) * d + i] = 4.5f;
    }
    std::vector<float> K1(static_cast<size_t>(n_kv) * d, 0.0f), V1(static_cast<size_t>(n_kv) * d, 0.0f), O1(static_cast<size_t>(n_qh) * d, 0.0f);
    CHECK(mnemo_kv_step_batch_fp32(h, 0, T_pre, 1, Qdec.data(), K1.data(), V1.data(), O1.data(), kq_scale, 256) == 0, "Test 25 decode");

    float v3 = O1[3];
    mnemo_kv_destroy(h);
    std::remove(slab_path.c_str());
    std::cout << "[PASS] Test 25 (v4.1 Budget > RAM-Slots Safety, Hybrid NVMe): recent_page_v3=" << v3 << " (target +13.0)\n";
    CHECK(v3 > 12.0f, "Recent page was truncated when budget_pages > ram_slots!");
}

// Test 26 (v4.2): normalized Walsh-Hadamard rotation is orthogonal and self-inverse (H*H = I), and an engine with
// enable_hadamard gives the same attention output as without it (the rotation cancels in Q.K and in the output).
static void test_v42_hadamard_rotation() {
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int32_t d : {32, 64, 128, 256}) {
        std::vector<float> x(3 * d), y(3 * d), z(3 * d);
        for (float& v : x) v = nd(rng);
        walsh_hadamard_rows_fp32(x.data(), y.data(), 3, d);
        walsh_hadamard_rows_fp32(y.data(), z.data(), 3, d);
        double max_inv = 0.0, n_x = 0.0, n_y = 0.0;
        for (int32_t i = 0; i < 3 * d; ++i) {
            max_inv = std::max<double>(max_inv, std::fabs(z[i] - x[i]));
            n_x += double(x[i]) * x[i]; n_y += double(y[i]) * y[i];
        }
        CHECK(max_inv < 1e-4, "Hadamard is not self-inverse");
        CHECK(std::fabs(n_x - n_y) / n_x < 1e-5, "Hadamard does not preserve the norm");
    }

    const int32_t T = 96, n_qh = 8, n_kv = 2, d = 64;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d));
    std::vector<float> Q(T * n_qh * d), K(T * n_kv * d), V(T * n_kv * d);
    for (float& v : Q) v = nd(rng) * 0.5f;
    for (float& v : K) v = nd(rng) * 0.5f;
    for (float& v : V) v = nd(rng) * 0.5f;
    mnemo_kv_config_t cfg;
    mnemo_kv_default_config(&cfg);
    cfg.num_layers = 1; cfg.num_q_heads = n_qh; cfg.num_kv_heads = n_kv; cfg.head_dim = d; cfg.page_tokens = 16;
    cfg.max_seq_len = 128; cfg.head_group_size = 2; cfg.ram_fraction = 1.0f; cfg.num_threads = 1;
    cfg.kv_quant_mode = MNEMO_KV_QUANT_FP16;
    mnemo_kv_config_t cfg_h = cfg; cfg_h.enable_hadamard = 1;
    mnemo_kv_handle_t* a = mnemo_kv_create(&cfg);
    mnemo_kv_handle_t* b = mnemo_kv_create(&cfg_h);
    CHECK(a && b, "hadamard handles");
    std::vector<float> oa(T * n_qh * d), ob(T * n_qh * d);
    CHECK(mnemo_kv_step_batch_fp32(a, 0, 0, T, Q.data(), K.data(), V.data(), oa.data(), kq_scale, 512) == 0, "plain step");
    CHECK(mnemo_kv_step_batch_fp32(b, 0, 0, T, Q.data(), K.data(), V.data(), ob.data(), kq_scale, 512) == 0, "hadamard step");
    double max_diff = 0.0;
    for (size_t i = 0; i < oa.size(); ++i) max_diff = std::max<double>(max_diff, std::fabs(oa[i] - ob[i]));
    mnemo_kv_destroy(a); mnemo_kv_destroy(b);
    std::cout << "[PASS] Test 26 (v4.2 Walsh-Hadamard: self-inverse, norm-preserving, attention-invariant): max_diff=" << max_diff << "\n";
    CHECK(max_diff < 5e-3, "Hadamard-rotated attention diverged beyond FP16 rounding");
}

// Test 27 (v4.2): persistent state. save_state -> load_state into a fresh engine (other slab file) restores every layer
// bit-exactly: continuing generation on the restored engine equals continuing on the original. Covers RAM pages,
// pages evicted to the NVMe slab, a partial tail page and the Quest index; FP16, Q8_0 and K8V4 (+Hadamard).
static void test_v42_state_save_load_roundtrip() {
    std::mt19937 rng(2612);
    std::normal_distribution<float> nd(0.0f, 0.4f);
    const int32_t L = 2, T_pre = 150, T_cont = 24, n_qh = 8, n_kv = 2, d = 64;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d));
    std::vector<float> Qp(T_pre * n_qh * d), Kp(T_pre * n_kv * d), Vp(T_pre * n_kv * d);
    std::vector<float> Qc(T_cont * n_qh * d), Kc(T_cont * n_kv * d), Vc(T_cont * n_kv * d);
    for (std::vector<float>* vec : {&Qp, &Kp, &Vp, &Qc, &Kc, &Vc}) {
        for (float& v : *vec) v = nd(rng);
    }

    struct Mode { int32_t quant; int32_t had; float ram; const char* name; };
    const Mode modes[] = {
        {MNEMO_KV_QUANT_FP16, 0, 1.00f, "FP16 RAM"},
        {MNEMO_KV_QUANT_Q8_0, 0, 0.25f, "Q8_0 RAM+NVMe"},
        {MNEMO_KV_QUANT_K8V4, 1, 0.25f, "K8V4+Hadamard RAM+NVMe"},
    };
    for (const Mode& m : modes) {
        std::string slab_a = "test_mnemo_kv_state_a.bin", slab_b = "test_mnemo_kv_state_b.bin";
        mnemo_kv_config_t cfg;
        mnemo_kv_default_config(&cfg);
        cfg.num_layers = L; cfg.num_q_heads = n_qh; cfg.num_kv_heads = n_kv; cfg.head_dim = d; cfg.page_tokens = 16;
        cfg.max_seq_len = 256; cfg.head_group_size = 2; cfg.ram_fraction = m.ram; cfg.sink_pages = 1; cfg.recent_pages = 1;
        cfg.num_threads = 2; cfg.kv_quant_mode = m.quant; cfg.enable_hadamard = m.had;
        mnemo_kv_config_t cfg_a = cfg, cfg_b = cfg;
        cfg_a.nvme_slab_path = m.ram < 1.0f ? slab_a.c_str() : nullptr;
        cfg_b.nvme_slab_path = m.ram < 1.0f ? slab_b.c_str() : nullptr;
        {
            mnemo_kv_handle_t* a = mnemo_kv_create(&cfg_a);
            mnemo_kv_handle_t* b = mnemo_kv_create(&cfg_b);
            CHECK(a && b, "state handles");
            std::vector<float> scratch(T_pre * n_qh * d);
            for (int32_t l = 0; l < L; ++l) {
                CHECK(mnemo_kv_step_batch_fp32(a, l, 0, T_pre, Qp.data(), Kp.data(), Vp.data(), scratch.data(), kq_scale, 512) == 0, "prefill");
            }
            void* buf = nullptr; size_t size = 0;
            CHECK(mnemo_kv_save_state(a, &buf, &size) == 0 && buf && size > 0, "save_state");
            CHECK(mnemo_kv_load_state(b, buf, size) == 0, "load_state");
            for (int32_t l = 0; l < L; ++l) CHECK(mnemo_kv_seq_len(b, l) == T_pre, "restored seq_len");

            double max_diff = 0.0;
            std::vector<float> oa(T_cont * n_qh * d), ob(T_cont * n_qh * d);
            for (int32_t l = 0; l < L; ++l) {
                CHECK(mnemo_kv_step_batch_fp32(a, l, T_pre, T_cont, Qc.data(), Kc.data(), Vc.data(), oa.data(), kq_scale, 512) == 0, "cont a");
                CHECK(mnemo_kv_step_batch_fp32(b, l, T_pre, T_cont, Qc.data(), Kc.data(), Vc.data(), ob.data(), kq_scale, 512) == 0, "cont b");
                for (size_t i = 0; i < oa.size(); ++i) max_diff = std::max<double>(max_diff, std::fabs(oa[i] - ob[i]));
            }
            // a snapshot from an incompatible configuration must be rejected, never half-loaded
            mnemo_kv_config_t cfg_bad = cfg; cfg_bad.head_dim = 32; cfg_bad.nvme_slab_path = nullptr; cfg_bad.ram_fraction = 1.0f;
            mnemo_kv_handle_t* bad = mnemo_kv_create(&cfg_bad);
            CHECK(bad, "bad handle");
            CHECK(mnemo_kv_load_state(bad, buf, size) != 0, "incompatible snapshot accepted");
            CHECK(mnemo_kv_load_state(b, buf, size / 2) != 0, "truncated snapshot accepted");
            mnemo_kv_destroy(bad);
            mnemo_kv_free_buffer(buf);
            mnemo_kv_destroy(a); mnemo_kv_destroy(b);
            std::cout << "[PASS] Test 27 (v4.2 state save/load round trip, " << m.name << ", " << size << " bytes): max_diff=" << max_diff << "\n";
            CHECK(max_diff == 0.0, "restored engine is not bit-exact");
        }
#ifdef _WIN32
        DeleteFileA(slab_a.c_str()); DeleteFileA(slab_b.c_str());
#else
        std::remove(slab_a.c_str()); std::remove(slab_b.c_str());
#endif
    }
}

// Test 28 (v4.3): prompt-tile path (multi-threaded step with many tokens: blocked intra-batch attention +
// register-accumulated P*V) vs an exact FP64 causal reference, FP16 KV, ubatches crossing page boundaries
static void test_v43_prefill_tiles_exact_parity() {
    std::mt19937 rng(4343);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    const int32_t T = 600, n_qh = 32, n_kv = 2, d = 128, nth = 4;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d));
    std::vector<float> Q(static_cast<size_t>(T) * n_qh * d), K(static_cast<size_t>(T) * n_kv * d), V(static_cast<size_t>(T) * n_kv * d);
    for (float& x : Q) x = nd(rng);
    for (float& x : K) x = nd(rng);
    for (float& x : V) x = nd(rng);

    mnemo_kv_config_t cfg;
    mnemo_kv_default_config(&cfg);
    cfg.num_layers = 1; cfg.num_q_heads = n_qh; cfg.num_kv_heads = n_kv; cfg.head_dim = d;
    cfg.page_tokens = 32; cfg.max_seq_len = 1024; cfg.head_group_size = n_kv;
    cfg.ram_fraction = 1.0f; cfg.num_threads = nth; cfg.kv_quant_mode = MNEMO_KV_QUANT_FP16; cfg.nvme_slab_path = "";
    mnemo_kv_handle_t* h = mnemo_kv_create(&cfg);
    CHECK(h != nullptr, "prefill-tiles engine create failed");

    std::vector<float> out(static_cast<size_t>(T) * n_qh * d, 0.0f);
    const int32_t chunks[] = {256, 200, 77, 67}; // intra blocks with tails, prior pages with a partial tail page
    int32_t pos = 0;
    for (int32_t c : chunks) {
        std::vector<std::thread> th;
        std::vector<int> rc(nth, 0);
        for (int32_t ith = 0; ith < nth; ++ith) {
            th.emplace_back([&, ith, pos, c]() {
                rc[ith] = mnemo_kv_step_batch_mt_fp32(h, 0, pos, c,
                    Q.data() + static_cast<size_t>(pos) * n_qh * d, K.data() + static_cast<size_t>(pos) * n_kv * d,
                    V.data() + static_cast<size_t>(pos) * n_kv * d, out.data() + static_cast<size_t>(pos) * n_qh * d,
                    kq_scale, 2048, ith, nth);
            });
        }
        for (auto& t : th) t.join();
        for (int r : rc) CHECK(r == 0, "prefill-tiles step failed");
        pos += c;
    }

    double max_err = 0.0;
    const int32_t gqa = n_qh / n_kv;
    for (int32_t t = 0; t < T; t += 7) {
        for (int32_t qh = 0; qh < n_qh; qh += 3) {
            const int32_t kh = qh / gqa;
            std::vector<double> sc(static_cast<size_t>(t) + 1);
            double mx = -1e300;
            for (int32_t s = 0; s <= t; ++s) {
                double dot = 0.0;
                for (int32_t i = 0; i < d; ++i) {
                    dot += static_cast<double>(Q[(static_cast<size_t>(t) * n_qh + qh) * d + i]) *
                           fp16_to_fp32_scalar(fp32_to_fp16_scalar(K[(static_cast<size_t>(s) * n_kv + kh) * d + i]));
                }
                sc[s] = dot * kq_scale;
                mx = std::max(mx, sc[s]);
            }
            double sum = 0.0;
            for (int32_t s = 0; s <= t; ++s) { sc[s] = std::exp(sc[s] - mx); sum += sc[s]; }
            for (int32_t i = 0; i < d; ++i) {
                double ref = 0.0;
                for (int32_t s = 0; s <= t; ++s) {
                    ref += sc[s] / sum * fp16_to_fp32_scalar(fp32_to_fp16_scalar(V[(static_cast<size_t>(s) * n_kv + kh) * d + i]));
                }
                max_err = std::max(max_err, std::fabs(ref - out[(static_cast<size_t>(t) * n_qh + qh) * d + i]));
            }
        }
    }
    mnemo_kv_destroy(h);
    std::cout << "[PASS] Test 28 (v4.3 prompt tiles, MT nth=4, 32Q/2KV d=128, ubatches 256/200/77/67): max_fp64_err=" << max_err << "\n";
    CHECK(max_err < 1e-5, "prompt-tile attention error too high");
}

int main() {
    test_quant_matvec_parity();
    test_quest_upper_bound_invariant();
    test_gqa_attention_exact_parity();
    test_adaptive_page_cache();
    test_real_nvme_roundtrip_parity();
    test_c_abi();
    test_step_batch_causal_parity();
    test_truncate_nvme_parity();
    test_quest_alpha_and_cofetch();
    test_q8_kv_nvme_parity();
    test_cross_step_prefetch_exact_parity();
    test_qsa_external_index_nvme();
    test_gqa_tiled_exact_parity();
    test_k8v4_kv_nvme_parity();
    test_adaptive_budget_and_mtp_rollback();
    test_v30_cooperative_mt_and_step_reuse();
    test_v40_constant_budget_and_ram_cap();
    test_v40_freekv_cosine_guard();
    test_v40_attn_sinks_exact_parity();
    test_v41_per_head_min_cosine_guard();
    test_v41_retrieval_head_protection_under_adaptive();
    test_v41_coverage_auto_expansion_and_warning();
    test_v41_hierarchical_64k_multi_needle_recall();
    test_v41_budget_gt_ram_slots_preserves_recent();
    test_v42_hadamard_rotation();
    test_v42_state_save_load_roundtrip();
    test_v43_prefill_tiles_exact_parity();
    std::cout << "\nALL 28 MNEMO-KV v4.3 TESTS PASSED 100%!\n";
    return 0;
}
