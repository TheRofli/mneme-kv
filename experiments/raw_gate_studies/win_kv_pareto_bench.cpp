// win_kv_pareto_bench.cpp
// 1. Measures REAL 8-core AVX2 Q4_0 (group-32), INT8 (Q8_0), and SVD(64/128/256) W_Q latencies
//    using a persistent spin/cv thread pool (realistic llama.cpp / C++20 engine overhead!).
// 2. Runs real bare-metal Windows Samsung 970 EVO Plus (FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING,
//    dedicated I/O worker thread) across the exact RAM/SSD Pareto grid CSV from Colab Qwen2.5-7B!
// Compile: cl /nologo /O2 /arch:AVX2 /std:c++20 /EHsc win_kv_pareto_bench.cpp /Fe:win_kv_pareto_bench.exe

#define NOMINMAX
#include <windows.h>
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

static double g_qpc_inv_us = 0.0;
static volatile float g_sink = 0.0f;

static void init_qpc() {
    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    g_qpc_inv_us = 1e6 / static_cast<double>(f.QuadPart);
}
static inline double now_us() {
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return static_cast<double>(c.QuadPart) * g_qpc_inv_us;
}
static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * (v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = std::min(v.size() - 1, lo + 1);
    return v[lo] * (1.0 - (idx - lo)) + v[hi] * (idx - lo);
}

// Persistent low-latency spin-barrier thread pool for AVX2 MatVec (mimics llama.cpp ggml pool!)
class FastThreadPool {
public:
    int n_threads;
    std::vector<std::thread> workers;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> gen{0};
    std::atomic<int> done_cnt{0};
    std::function<void(int, int)> task_fn;

    explicit FastThreadPool(int nt) : n_threads(nt) {
        for (int t = 1; t < n_threads; ++t) {
            workers.emplace_back([this, t] {
                uint64_t my_gen = 0;
                while (true) {
                    while (gen.load(std::memory_order_acquire) == my_gen) {
                        if (stop.load(std::memory_order_relaxed)) return;
                        _mm_pause();
                    }
                    my_gen = gen.load(std::memory_order_acquire);
                    if (stop.load(std::memory_order_relaxed)) return;
                    task_fn(t, n_threads);
                    done_cnt.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    ~FastThreadPool() {
        stop.store(true, std::memory_order_release);
        gen.fetch_add(1, std::memory_order_release);
        for (auto& w : workers) if (w.joinable()) w.join();
    }

    void run(const std::function<void(int, int)>& fn) {
        if (n_threads == 1) { fn(0, 1); return; }
        task_fn = fn;
        done_cnt.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        fn(0, n_threads);
        while (done_cnt.load(std::memory_order_acquire) < n_threads - 1) _mm_pause();
    }
};

// Exact Q4_0 block: 32 signed 4-bit weights (16 packed bytes) + 1 fp16/fp32 scale
// Here 20 bytes/block (fp32 scale + 16B nibbles) -> 3584x3584 = 401,408 blocks = 8.03 MB (gguf Q4_0 = 7.22 MB)
struct BlockQ4 {
    float scale;
    uint8_t qs[16];
};

// Exact Q8_0 block: 32 int8 weights + 1 fp32 scale (36 bytes/block -> 14.45 MB for 3584x3584)
struct BlockQ8 {
    float scale;
    int8_t qs[32];
};

static inline float hsum256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline float avx2_dot_fp32(const float* a, const float* b, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float res = hsum256(acc);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
}

// Fast AVX2 Q4_0 x Q8_0-quantized-activation (or Q4_0 x fp32) dot product!
// Real AVX2 unpack 16 bytes -> 32 int8 -> int16 -> int32 dot with Q8 activation (exact llama.cpp vec_dot_q4_0_q8_0!)
static inline float avx2_dot_q4_q8(const BlockQ4* wb, const BlockQ8* xb, int n_blocks) {
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i offset8  = _mm256_set1_epi8(8);
    const __m256i ones16   = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        // Load 16 packed bytes -> split low/high nibbles into 32 signed bytes [-8..+7]
        __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb[b].qs));
        __m128i lo = _mm_and_si128(packed, _mm256_castsi256_si128(low_mask));
        __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), _mm256_castsi256_si128(low_mask));
        __m256i w32 = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), offset8);
        __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[b].qs));

        // Signed * signed byte dot using sign trick (exact ggml mul_sum_i8_pairs_float)
        __m256i w_abs = _mm256_sign_epi8(w32, w32);
        __m256i x_sgn = _mm256_sign_epi8(x32, w32);
        __m256i prod16 = _mm256_maddubs_epi16(w_abs, x_sgn);
        __m256i prod32 = _mm256_madd_epi16(prod16, ones16);
        __m256 f32 = _mm256_cvtepi32_ps(prod32);
        __m256 sc = _mm256_set1_ps(wb[b].scale * xb[b].scale);
        acc = _mm256_fmadd_ps(f32, sc, acc);
    }
    return hsum256(acc);
}

static inline float avx2_dot_q8_q8(const BlockQ8* wb, const BlockQ8* xb, int n_blocks) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < n_blocks; ++b) {
        __m256i w32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].qs));
        __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[b].qs));
        __m256i w_abs = _mm256_sign_epi8(w32, w32);
        __m256i x_sgn = _mm256_sign_epi8(x32, w32);
        __m256i prod16 = _mm256_maddubs_epi16(w_abs, x_sgn);
        __m256i prod32 = _mm256_madd_epi16(prod16, ones16);
        __m256 sc = _mm256_set1_ps(wb[b].scale * xb[b].scale);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod32), sc, acc);
    }
    return hsum256(acc);
}

static void bench_wq_kernels(std::ostringstream& js, double& q4_8t_ms_out, double& svd128_8t_ms_out) {
    const int D = 3584;
    const int NB = D / 32; // 112 blocks per row
    std::mt19937 rng(20261206);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);

    std::vector<BlockQ4> Wq4(static_cast<size_t>(D) * NB);
    std::vector<BlockQ8> Wq8(static_cast<size_t>(D) * NB);
    std::vector<BlockQ8> Xq8(NB);
    std::vector<float> x(D), y(D);
    for (int i = 0; i < D; ++i) x[i] = dist(rng);
    for (int b = 0; b < NB; ++b) {
        Xq8[b].scale = 0.01f;
        for (int j = 0; j < 32; ++j) Xq8[b].qs[j] = static_cast<int8_t>((rng() % 200) - 100);
    }
    for (auto& blk : Wq4) { blk.scale = 0.01f; for (int j = 0; j < 16; ++j) blk.qs[j] = static_cast<uint8_t>(rng() & 0xFF); }
    for (auto& blk : Wq8) { blk.scale = 0.01f; for (int j = 0; j < 32; ++j) blk.qs[j] = static_cast<int8_t>((rng() % 200) - 100); }

    auto bench_q4 = [&](int nt) {
        FastThreadPool pool(nt);
        std::vector<double> ts;
        for (int it = 0; it < 60; ++it) {
            double t0 = now_us();
            pool.run([&](int tid, int tot) {
                int r0 = (D * tid) / tot;
                int r1 = (D * (tid + 1)) / tot;
                for (int r = r0; r < r1; ++r) {
                    y[r] = avx2_dot_q4_q8(&Wq4[static_cast<size_t>(r) * NB], Xq8.data(), NB);
                }
            });
            ts.push_back(now_us() - t0);
        }
        g_sink = y[0];
        return std::pair<double,double>{pct(ts, 50), pct(ts, 99)};
    };

    auto bench_q8 = [&](int nt) {
        FastThreadPool pool(nt);
        std::vector<double> ts;
        for (int it = 0; it < 60; ++it) {
            double t0 = now_us();
            pool.run([&](int tid, int tot) {
                int r0 = (D * tid) / tot;
                int r1 = (D * (tid + 1)) / tot;
                for (int r = r0; r < r1; ++r) {
                    y[r] = avx2_dot_q8_q8(&Wq8[static_cast<size_t>(r) * NB], Xq8.data(), NB);
                }
            });
            ts.push_back(now_us() - t0);
        }
        g_sink = y[0];
        return std::pair<double,double>{pct(ts, 50), pct(ts, 99)};
    };

    auto bench_svd = [&](int rank, int nt) {
        std::vector<float> Vt(static_cast<size_t>(rank) * D), US(static_cast<size_t>(D) * rank), tmp(rank);
        for (auto& v : Vt) v = dist(rng);
        for (auto& v : US) v = dist(rng);
        FastThreadPool pool(nt);
        std::vector<double> ts;
        for (int it = 0; it < 120; ++it) {
            double t0 = now_us();
            pool.run([&](int tid, int tot) {
                int r0 = (rank * tid) / tot;
                int r1 = (rank * (tid + 1)) / tot;
                for (int r = r0; r < r1; ++r) tmp[r] = avx2_dot_fp32(&Vt[static_cast<size_t>(r) * D], x.data(), D);
            });
            pool.run([&](int tid, int tot) {
                int r0 = (D * tid) / tot;
                int r1 = (D * (tid + 1)) / tot;
                for (int r = r0; r < r1; ++r) y[r] = avx2_dot_fp32(&US[static_cast<size_t>(r) * rank], tmp.data(), rank);
            });
            ts.push_back(now_us() - t0);
        }
        g_sink = y[0];
        return std::pair<double,double>{pct(ts, 50), pct(ts, 99)};
    };

    auto q4_1 = bench_q4(1);
    auto q4_4 = bench_q4(4);
    auto q4_8 = bench_q4(8);
    auto q8_8 = bench_q8(8);
    auto s64_1 = bench_svd(64, 1);
    auto s64_8 = bench_svd(64, 8);
    auto s128_1 = bench_svd(128, 1);
    auto s128_8 = bench_svd(128, 8);
    auto s256_8 = bench_svd(256, 8);

    q4_8t_ms_out = q4_8.first * 1e-3;
    svd128_8t_ms_out = s128_8.first * 1e-3;

    std::cout << std::fixed << std::setprecision(1)
              << "[CPU AVX2] Q4_0 W_Q (3584x3584): 1T=" << q4_1.first << "us, 4T=" << q4_4.first << "us, 8T=" << q4_8.first << "us (p99=" << q4_8.second << "us)\n"
              << "[CPU AVX2] Q8_0 W_Q (3584x3584): 8T=" << q8_8.first << "us (p99=" << q8_8.second << "us)\n"
              << "[CPU AVX2] SVD r=64:  1T=" << s64_1.first << "us, 8T=" << s64_8.first << "us | SVD r=128: 1T=" << s128_1.first << "us, 8T=" << s128_8.first << "us | SVD r=256: 8T=" << s256_8.first << "us\n" << std::flush;

    js << "  \"wq_avx2_measured_us\": {\n"
       << "    \"Q4_0_1T_p50\": " << q4_1.first << ", \"Q4_0_4T_p50\": " << q4_4.first << ", \"Q4_0_8T_p50\": " << q4_8.first << ", \"Q4_0_8T_p99\": " << q4_8.second << ",\n"
       << "    \"Q8_0_8T_p50\": " << q8_8.first << ", \"Q8_0_8T_p99\": " << q8_8.second << ",\n"
       << "    \"SVD64_1T_p50\": " << s64_1.first << ", \"SVD64_8T_p50\": " << s64_8.first << ",\n"
       << "    \"SVD128_1T_p50\": " << s128_1.first << ", \"SVD128_8T_p50\": " << s128_8.first << ",\n"
       << "    \"SVD256_8T_p50\": " << s256_8.first << "\n"
       << "  },\n";
}

// Dedicated I/O worker thread (identical verified architecture!)
class AsyncIoWorker {
public:
    static constexpr int QD = 32;
    HANDLE hFile = INVALID_HANDLE_VALUE;
    uint64_t file_bytes = 0;
    OVERLAPPED ovs[QD]{};
    HANDLE evs[QD]{};
    uint8_t* bufs[QD]{};

    std::mutex mtx;
    std::condition_variable cv_req, cv_done;
    bool stop_flag = false, has_job = false, job_done = true;
    int req_pages = 0;
    size_t req_chunk_bytes = 16384;
    uint64_t req_seed = 0, last_chk = 0;
    double last_io_ms = 0.0;
    std::thread worker;

    bool init(const std::string& path, uint64_t fbytes) {
        file_bytes = fbytes;
        hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (hFile == INVALID_HANDLE_VALUE) return false;
        for (int i = 0; i < QD; ++i) {
            evs[i] = CreateEventA(nullptr, TRUE, FALSE, nullptr);
            bufs[i] = static_cast<uint8_t*>(_aligned_malloc(64 * 1024, 4096));
        }
        worker = std::thread(&AsyncIoWorker::loop, this);
        return true;
    }
    ~AsyncIoWorker() {
        { std::lock_guard<std::mutex> lk(mtx); stop_flag = true; }
        cv_req.notify_one();
        if (worker.joinable()) worker.join();
        for (int i = 0; i < QD; ++i) { if (evs[i]) CloseHandle(evs[i]); if (bufs[i]) _aligned_free(bufs[i]); }
        if (hFile != INVALID_HANDLE_VALUE) CloseHandle(hFile);
    }
    uint64_t exec_sync(int np, size_t cb, uint64_t sd) {
        if (np <= 0) return 0;
        std::mt19937_64 rng(sd);
        uint64_t nblk = file_bytes / cb, chk = 0;
        int rem = np;
        while (rem > 0) {
            int b = std::min(rem, QD);
            for (int i = 0; i < b; ++i) {
                std::memset(&ovs[i], 0, sizeof(OVERLAPPED));
                ResetEvent(evs[i]);
                ovs[i].hEvent = evs[i];
                uint64_t off = (rng() % nblk) * cb;
                ovs[i].Offset = static_cast<DWORD>(off & 0xFFFFFFFFULL);
                ovs[i].OffsetHigh = static_cast<DWORD>(off >> 32);
                DWORD br = 0;
                if (!ReadFile(hFile, bufs[i], static_cast<DWORD>(cb), &br, &ovs[i]) && GetLastError() != ERROR_IO_PENDING) std::exit(2);
            }
            for (int i = 0; i < b; ++i) {
                DWORD br = 0;
                if (!GetOverlappedResult(hFile, &ovs[i], &br, TRUE) || br != cb) std::exit(3);
                chk += bufs[i][0] + bufs[i][cb - 1];
            }
            rem -= b;
        }
        return chk;
    }
    void loop() {
        while (true) {
            int np; size_t cb; uint64_t sd;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_req.wait(lk, [&] { return stop_flag || has_job; });
                if (stop_flag) return;
                np = req_pages; cb = req_chunk_bytes; sd = req_seed; has_job = false;
            }
            double t0 = now_us();
            uint64_t c = exec_sync(np, cb, sd);
            double dt = (now_us() - t0) * 1e-3;
            { std::lock_guard<std::mutex> lk(mtx); last_chk = c; last_io_ms = dt; job_done = true; }
            cv_done.notify_one();
        }
    }
    void submit_async(int np, size_t cb, uint64_t sd) {
        { std::lock_guard<std::mutex> lk(mtx); req_pages = np; req_chunk_bytes = cb; req_seed = sd; job_done = false; has_job = true; }
        cv_req.notify_one();
    }
    uint64_t wait_async(double* iom = nullptr) {
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&] { return job_done; });
        if (iom) *iom = last_io_ms;
        return last_chk;
    }
};

static bool create_file_2gb(const std::string& path, uint64_t bytes) {
    HANDLE h = CreateFileA(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    const size_t ch = 8 * 1024 * 1024;
    auto* buf = static_cast<uint8_t*>(_aligned_malloc(ch, 4096));
    std::mt19937_64 rng(20261206ULL);
    for (size_t i = 0; i < ch / 8; ++i) reinterpret_cast<uint64_t*>(buf)[i] = rng();
    uint64_t wr_tot = 0;
    while (wr_tot < bytes) {
        DWORD wr = 0, tw = static_cast<DWORD>(std::min<uint64_t>(ch, bytes - wr_tot));
        if (!WriteFile(h, buf, tw, &wr, nullptr) || wr != tw) { _aligned_free(buf); CloseHandle(h); return false; }
        wr_tot += wr;
    }
    _aligned_free(buf); CloseHandle(h); return true;
}

static void burn_avx2_us(const std::vector<float>& a, const std::vector<float>& b, double us) {
    if (us <= 0.0) return;
    double end_t = now_us() + us;
    float acc = 0.0f;
    while (now_us() < end_t) acc += avx2_dot_fp32(a.data(), b.data(), static_cast<int>(a.size()));
    g_sink = acc;
}

int main(int argc, char** argv) {
    init_qpc();
    std::string cfg_csv = "";
    std::string out_json = "d:\\Research\\mneme-page\\prototypes\\kv_ram_ssd_gate\\win_pareto_nvme_results.json";
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--cfg") cfg_csv = v;
        else if (k == "--out") out_json = v;
    }

    std::ostringstream js;
    js << "{\n";
    double q4_8t_ms = 0.25, svd128_8t_ms = 0.05;
    bench_wq_kernels(js, q4_8t_ms, svd128_8t_ms);

    // Run Pareto NVMe grid if CSV provided
    js << "  \"pareto_nvme_measured\": [\n";
    if (!cfg_csv.empty()) {
        std::string fpath = "D:\\Research\\mneme-page\\prototypes\\_tmp_pareto_2gb.bin";
        uint64_t fbytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
        std::cout << "[NVMe] Creating 2.0 GiB unbuffered file on D:\\ ...\n" << std::flush;
        if (!create_file_2gb(fpath, fbytes)) return 1;

        std::vector<float> a(4096, 0.01f), b(4096, 0.02f);
        struct Row { std::string label; int ctx; double B; double R; size_t cbytes; double lms; int chunks_per_L; };
        std::vector<Row> rows;
        std::ifstream ifs(cfg_csv);
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::stringstream ss(line); std::string t; std::vector<std::string> f;
            while (std::getline(ss, t, ',')) f.push_back(t);
            if (f.size() >= 7) rows.push_back({f[0], std::stoi(f[1]), std::stod(f[2]), std::stod(f[3]), static_cast<size_t>(std::stoull(f[4])), std::stod(f[5]), std::stoi(f[6])});
        }

        {
            AsyncIoWorker io;
            if (!io.init(fpath, fbytes)) { DeleteFileA(fpath.c_str()); return 1; }
            const int LAYERS = 28, TOKS = 6;
            // Use REAL measured 8-core Q4_0 W_Q latency + 0.04 ms Quest scoring!
            const double pred_ovh_ms = q4_8t_ms + 0.04;

            for (size_t ri = 0; ri < rows.size(); ++ri) {
                const auto& r = rows[ri];
                // Mid-layer overlap: ~75% of layer compute (FFN/MoE) overlaps with NVMe!
                double pre_attn_ms = r.lms * 0.25;
                double ffn_overlap_ms = r.lms * 0.75;

                // Measure Quest_Sync vs SpecQ_Q4_Mid_Async
                auto run_sync = [&]() {
                    std::vector<double> tms; double iom_sum = 0.0; uint64_t chk = 0;
                    for (int tk = 0; tk < TOKS; ++tk) {
                        double t0 = now_us();
                        for (int L = 0; L < LAYERS; ++L) {
                            io.submit_async(r.chunks_per_L, r.cbytes, 10000ULL + ri * 1000 + tk * 50 + L);
                            double m = 0.0; chk += io.wait_async(&m); iom_sum += m;
                            burn_avx2_us(a, b, r.lms * 1000.0);
                        }
                        tms.push_back((now_us() - t0) * 1e-3);
                    }
                    g_sink = static_cast<float>(chk & 0xFF);
                    double mm = std::accumulate(tms.begin(), tms.end(), 0.0) / tms.size();
                    return std::tuple<double,double,double>{mm, 1000.0 / mm, iom_sum / (TOKS * LAYERS)};
                };

                auto run_mid_async = [&]() {
                    std::vector<double> tms; double iom_sum = 0.0; uint64_t chk = 0;
                    for (int tk = 0; tk < TOKS; ++tk) {
                        double t0 = now_us();
                        bool inflight = false;
                        for (int L = 0; L < LAYERS; ++L) {
                            if (L == 0) {
                                io.submit_async(r.chunks_per_L, r.cbytes, 50000ULL + ri * 1000 + tk * 50);
                                double m = 0.0; chk += io.wait_async(&m); iom_sum += m;
                            } else if (inflight) {
                                double m = 0.0; chk += io.wait_async(&m); iom_sum += m; inflight = false;
                            }
                            // 1) Layer L attention (25% of layer_ms)
                            burn_avx2_us(a, b, pre_attn_ms * 1000.0);
                            // 2) SpecQ_Q4_Mid prediction (REAL measured 8T Q4_0 W_Q!) + submit async NVMe!
                            if (L + 1 < LAYERS) {
                                burn_avx2_us(a, b, pred_ovh_ms * 1000.0);
                                io.submit_async(r.chunks_per_L, r.cbytes, 90000ULL + ri * 1000 + tk * 50 + L + 1);
                                inflight = true;
                            }
                            // 3) Layer L FFN/MoE (75% of layer_ms) OVERLAPPED with NVMe DMA!
                            burn_avx2_us(a, b, ffn_overlap_ms * 1000.0);
                        }
                        if (inflight) chk += io.wait_async();
                        tms.push_back((now_us() - t0) * 1e-3);
                    }
                    g_sink = static_cast<float>(chk & 0xFF);
                    double mm = std::accumulate(tms.begin(), tms.end(), 0.0) / tms.size();
                    return std::tuple<double,double,double>{mm, 1000.0 / mm, iom_sum / (TOKS * LAYERS)};
                };

                auto rq = run_sync();
                auto ra = run_mid_async();
                double gain = 100.0 * (std::get<1>(ra) / std::get<1>(rq) - 1.0);
                double cpu_ceil = 1000.0 / (LAYERS * r.lms);
                double pct_of_ceil = 100.0 * std::get<1>(ra) / cpu_ceil;

                std::cout << std::fixed << std::setprecision(2)
                          << "  " << std::setw(26) << r.label
                          << " | chunks/L=" << std::setw(3) << r.chunks_per_L
                          << " | io=" << std::get<2>(rq) << "ms/L"
                          << " | Quest=" << std::get<1>(rq) << " tok/s"
                          << " | SpecQ_Q4_Mid=" << std::get<1>(ra) << " tok/s (+" << gain << "%, " << pct_of_ceil << "% of RAM-ceil)\n" << std::flush;

                js << "    {\"label\": \"" << r.label << "\", \"ctx\": " << r.ctx
                   << ", \"B\": " << r.B << ", \"R\": " << r.R
                   << ", \"chunk_bytes\": " << r.cbytes << ", \"layer_ms\": " << r.lms
                   << ", \"chunks_per_layer\": " << r.chunks_per_L
                   << ", \"io_ms_per_layer\": " << std::setprecision(3) << std::get<2>(rq)
                   << ", \"quest_sync_tok_s\": " << std::setprecision(2) << std::get<1>(rq)
                   << ", \"specq_mid_async_tok_s\": " << std::get<1>(ra)
                   << ", \"gain_vs_quest_pct\": " << gain
                   << ", \"pct_of_ram_ceiling\": " << pct_of_ceil
                   << "}" << (ri + 1 < rows.size() ? "," : "") << "\n";
            }
        }
        DeleteFileA(fpath.c_str());
    }
    js << "  ]\n}\n";
    std::ofstream ofs(out_json);
    ofs << js.str();
    ofs.close();
    std::cout << "[Pareto] DONE! Saved " << out_json << "\n";
    return 0;
}
