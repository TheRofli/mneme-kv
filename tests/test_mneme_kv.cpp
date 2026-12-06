// test_mneme_kv.cpp — Unit + Numeric Parity + Real Windows OVERLAPPED NVMe Integrity Tests
#include "mneme_kv/mneme_kv.h"
#include "mneme_kv/kv_engine.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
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

using namespace mneme_kv;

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
    matvec_specq(pool, x.data(), W.data(), MNEME_KV_WQ_FP32, bias.data(), out_fp32.data(), R, C);
    matvec_specq(pool, x.data(), Wq4.data(), MNEME_KV_WQ_Q4_0, bias.data(), out_q4.data(), R, C);
    matvec_specq(pool, x.data(), Wq8.data(), MNEME_KV_WQ_Q8_0, bias.data(), out_q8.data(), R, C);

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

    MnemeKVEngine eng(cfg);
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
    std::string slab = "_mneme_kv_test_nvme_slab.bin";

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
        MnemeKVEngine eng_ram(cfg_ram);
        MnemeKVEngine eng_nvme(cfg_nvme);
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
            eng_ram.prefetch_next_mid(L, h_mid.data(), T, rms_w.data(), 1e-6f, Wq4.data(), MNEME_KV_WQ_Q4_0, nullptr);
            eng_nvme.prefetch_next_mid(L, h_mid.data(), T, rms_w.data(), 1e-6f, Wq4.data(), MNEME_KV_WQ_Q4_0, nullptr);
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
    mneme_kv_config_t cfg;
    mneme_kv_default_config(&cfg);
    cfg.num_layers = 2; cfg.num_q_heads = 8; cfg.num_kv_heads = 4;
    cfg.head_dim = 64; cfg.max_seq_len = 256; cfg.ram_fraction = 1.0f; cfg.num_threads = 2;

    mneme_kv_handle_t* h = mneme_kv_create(&cfg);
    CHECK(h != nullptr, "mneme_kv_create failed");
    std::vector<float> kv(cfg.num_kv_heads * cfg.head_dim, 0.25f);
    for (int t = 0; t < 80; ++t) {
        CHECK(mneme_kv_append_token_fp32(h, 0, kv.data(), kv.data()) == 0, "c append 0");
        CHECK(mneme_kv_append_token_fp32(h, 1, kv.data(), kv.data()) == 0, "c append 1");
    }
    CHECK(mneme_kv_seq_len(h, 0) == 80, "seq_len mismatch");

    size_t qbytes = mneme_kv_quantized_bytes(512, 512, MNEME_KV_WQ_Q4_0);
    CHECK(qbytes == 512ULL * 16ULL * 20ULL, "quantized_bytes mismatch");
    std::vector<float> W(512 * 512, 0.01f), x(512, 0.1f), out(512, 0.0f);
    std::vector<uint8_t> qbuf(qbytes);
    CHECK(mneme_kv_quantize_wq(W.data(), 512, 512, MNEME_KV_WQ_Q4_0, qbuf.data()) == 0, "quantize_wq failed");
    CHECK(mneme_kv_prefetch_next_mid(h, 0, x.data(), 80, nullptr, 1e-6f, qbuf.data(), MNEME_KV_WQ_Q4_0, nullptr) >= 0, "c prefetch");
    CHECK(mneme_kv_attend_layer(h, 1, x.data(), out.data(), 0) == 0, "c attend");

    mneme_kv_stats_t st{};
    mneme_kv_get_stats(h, &st);
    CHECK(st.total_page_requests > 0 && st.ram_hits == st.total_page_requests, "c stats check");
    mneme_kv_reset(h);
    CHECK(mneme_kv_seq_len(h, 0) == 0, "c reset check");
    mneme_kv_destroy(h);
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

    std::string slab = "test_mneme_kv_batch_slab.bin";
    mneme_kv_config_t cfg;
    mneme_kv_default_config(&cfg);
    cfg.num_layers = 1; cfg.num_q_heads = n_qh; cfg.num_kv_heads = n_kv;
    cfg.head_dim = d; cfg.page_tokens = 16; cfg.max_seq_len = 256;
    cfg.head_group_size = 2; cfg.ram_fraction = 0.25f; cfg.sink_pages = 1; cfg.recent_pages = 1;
    cfg.num_threads = 2; cfg.nvme_slab_path = slab.c_str();

    {
        mneme_kv_handle_t* h = mneme_kv_create(&cfg);
        CHECK(h != nullptr, "batch nvme create failed");

        std::vector<float> out_all(T * n_qh * d, 0.0f);
        // Feed uneven chunks (prefill 37, prefill 64, prefill 55, then 24 single-token decodes)
        int32_t chunks[] = {37, 64, 55};
        int32_t pos = 0;
        for (int32_t c : chunks) {
            CHECK(mneme_kv_step_batch_fp32(
                h, 0, pos, c,
                Q.data() + pos * n_qh * d,
                K.data() + pos * n_kv * d,
                V.data() + pos * n_kv * d,
                out_all.data() + pos * n_qh * d,
                kq_scale, 512) == 0, "step_batch prefill chunk");
            pos += c;
        }
        while (pos < T) {
            CHECK(mneme_kv_step_batch_fp32(
                h, 0, pos, 1,
                Q.data() + pos * n_qh * d,
                K.data() + pos * n_kv * d,
                V.data() + pos * n_kv * d,
                out_all.data() + pos * n_qh * d,
                kq_scale, 512) == 0, "step_batch decode tok");
            pos += 1;
        }
        CHECK(mneme_kv_seq_len(h, 0) == T, "batch final seq_len mismatch");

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
        mneme_kv_destroy(h);
        std::cout << "[PASS] Test 7 (step_batch_fp32 Causal Prefill+Decode Hybrid NVMe): max_fp64_err=" << max_err << "\n";
        CHECK(max_err < 1e-5, "step_batch_fp32 causal error too high!");
    }
#ifdef _WIN32
    DeleteFileA(slab.c_str());
#else
    std::remove(slab.c_str());
#endif
}

// Test 8: mneme_kv_truncate mid-page rollback from NVMe-evicted page -> exact parity vs clean run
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

    std::string slab = "test_mneme_kv_trunc_slab.bin";
    mneme_kv_config_t cfg_nvme, cfg_ref;
    mneme_kv_default_config(&cfg_nvme);
    cfg_nvme.num_layers = 1; cfg_nvme.num_q_heads = n_qh; cfg_nvme.num_kv_heads = n_kv;
    cfg_nvme.head_dim = d; cfg_nvme.page_tokens = 16; cfg_nvme.max_seq_len = 256;
    cfg_nvme.head_group_size = 2; cfg_nvme.ram_fraction = 0.25f; cfg_nvme.sink_pages = 1; cfg_nvme.recent_pages = 1;
    cfg_nvme.num_threads = 2; cfg_nvme.nvme_slab_path = slab.c_str();

    cfg_ref = cfg_nvme;
    cfg_ref.ram_fraction = 1.0f;
    cfg_ref.nvme_slab_path = nullptr;

    {
        mneme_kv_handle_t* h_nvme = mneme_kv_create(&cfg_nvme);
        mneme_kv_handle_t* h_ref  = mneme_kv_create(&cfg_ref);
        CHECK(h_nvme && h_ref, "truncate handles create");

        std::vector<float> dummy(T_init * n_qh * d);
        CHECK(mneme_kv_step_batch_fp32(h_nvme, 0, 0, T_init, Q1.data(), K1.data(), V1.data(), dummy.data(), kq_scale, 512) == 0, "nvme fill");
        CHECK(mneme_kv_truncate(h_nvme, T_trunc) == 0, "nvme truncate to mid-page 75");
        CHECK(mneme_kv_seq_len(h_nvme, 0) == T_trunc, "nvme seq_len after truncate");

        CHECK(mneme_kv_step_batch_fp32(h_ref, 0, 0, T_trunc, Q1.data(), K1.data(), V1.data(), dummy.data(), kq_scale, 512) == 0, "ref fill");

        std::vector<float> out_nvme(T_cont * n_qh * d), out_ref(T_cont * n_qh * d);
        CHECK(mneme_kv_step_batch_fp32(h_nvme, 0, T_trunc, T_cont, Q2.data(), K2.data(), V2.data(), out_nvme.data(), kq_scale, 512) == 0, "nvme cont");
        CHECK(mneme_kv_step_batch_fp32(h_ref,  0, T_trunc, T_cont, Q2.data(), K2.data(), V2.data(), out_ref.data(),  kq_scale, 512) == 0, "ref cont");

        double max_diff = 0.0;
        for (size_t i = 0; i < out_nvme.size(); ++i) {
            max_diff = std::max<double>(max_diff, std::fabs(out_nvme[i] - out_ref[i]));
        }
        mneme_kv_destroy(h_nvme);
        mneme_kv_destroy(h_ref);
        std::cout << "[PASS] Test 8 (Truncate Mid-Page NVMe Rollback Parity): max_diff=" << max_diff << "\n";
        CHECK(max_diff < 1e-6, "Truncate rollback diverged from clean reference!");
    }
#ifdef _WIN32
    DeleteFileA(slab.c_str());
#else
    std::remove(slab.c_str());
#endif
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
    std::cout << "\nALL 8 MNEME-KV TESTS PASSED 100%!\n";
    return 0;
}
