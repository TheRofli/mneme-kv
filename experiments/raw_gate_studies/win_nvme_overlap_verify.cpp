// win_nvme_overlap_verify.cpp
// Dedicated I/O worker thread + true double-buffered FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING
// Verifies whether single-threaded ReadFile() blocked inside stornvme.sys vs true async overlap.
// Compile: cl /nologo /O2 /arch:AVX2 /std:c++20 /EHsc win_nvme_overlap_verify.cpp /Fe:win_nvme_overlap_verify.exe

#define NOMINMAX
#include <windows.h>
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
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

static inline float avx2_dot(const float* a, const float* b, int n) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static void burn_avx2_us(const std::vector<float>& a, const std::vector<float>& b, double us) {
    if (us <= 0.0) return;
    double end_t = now_us() + us;
    float acc = 0.0f;
    while (now_us() < end_t) acc += avx2_dot(a.data(), b.data(), static_cast<int>(a.size()));
    g_sink = acc;
}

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
        DWORD wr = 0;
        DWORD tw = static_cast<DWORD>(std::min<uint64_t>(ch, bytes - wr_tot));
        if (!WriteFile(h, buf, tw, &wr, nullptr) || wr != tw) {
            _aligned_free(buf); CloseHandle(h); return false;
        }
        wr_tot += wr;
    }
    _aligned_free(buf);
    CloseHandle(h);
    return true;
}

// Dedicated I/O worker thread running true QD=32 batched OVERLAPPED unbuffered reads
class AsyncIoWorker {
public:
    static constexpr int QD = 32;
    HANDLE hFile = INVALID_HANDLE_VALUE;
    uint64_t file_bytes = 0;
    size_t max_chunk = 64 * 1024;
    OVERLAPPED ovs[QD]{};
    HANDLE evs[QD]{};
    uint8_t* bufs[QD]{};

    std::mutex mtx;
    std::condition_variable cv_req, cv_done;
    bool stop_flag = false;
    bool has_job = false;
    bool job_done = true;
    int req_pages = 0;
    size_t req_chunk_bytes = 16384;
    uint64_t req_seed = 0;
    uint64_t last_checksum = 0;
    double last_io_ms = 0.0;
    std::thread worker;

    bool init(const std::string& path, uint64_t fbytes) {
        file_bytes = fbytes;
        hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (hFile == INVALID_HANDLE_VALUE) return false;
        for (int i = 0; i < QD; ++i) {
            evs[i] = CreateEventA(nullptr, TRUE, FALSE, nullptr);
            bufs[i] = static_cast<uint8_t*>(_aligned_malloc(max_chunk, 4096));
        }
        worker = std::thread(&AsyncIoWorker::loop, this);
        return true;
    }

    ~AsyncIoWorker() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop_flag = true;
        }
        cv_req.notify_one();
        if (worker.joinable()) worker.join();
        for (int i = 0; i < QD; ++i) {
            if (evs[i]) CloseHandle(evs[i]);
            if (bufs[i]) _aligned_free(bufs[i]);
        }
        if (hFile != INVALID_HANDLE_VALUE) CloseHandle(hFile);
    }

    uint64_t execute_reads_sync(int n_pages, size_t chunk_bytes, uint64_t seed) {
        std::mt19937_64 rng(seed);
        uint64_t n_blocks = file_bytes / chunk_bytes;
        uint64_t chk = 0;
        int rem = n_pages;
        while (rem > 0) {
            int b = std::min(rem, QD);
            for (int i = 0; i < b; ++i) {
                std::memset(&ovs[i], 0, sizeof(OVERLAPPED));
                ResetEvent(evs[i]);
                ovs[i].hEvent = evs[i];
                uint64_t off = (rng() % n_blocks) * chunk_bytes;
                ovs[i].Offset = static_cast<DWORD>(off & 0xFFFFFFFFULL);
                ovs[i].OffsetHigh = static_cast<DWORD>(off >> 32);
                DWORD br = 0;
                BOOL ok = ReadFile(hFile, bufs[i], static_cast<DWORD>(chunk_bytes), &br, &ovs[i]);
                if (!ok && GetLastError() != ERROR_IO_PENDING) std::exit(2);
            }
            for (int i = 0; i < b; ++i) {
                DWORD br = 0;
                if (!GetOverlappedResult(hFile, &ovs[i], &br, TRUE) || br != chunk_bytes) std::exit(3);
                chk += bufs[i][0] + bufs[i][chunk_bytes - 1];
            }
            rem -= b;
        }
        return chk;
    }

    void loop() {
        while (true) {
            int np = 0; size_t cb = 0; uint64_t sd = 0;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_req.wait(lk, [&] { return stop_flag || has_job; });
                if (stop_flag) return;
                np = req_pages; cb = req_chunk_bytes; sd = req_seed;
                has_job = false;
            }
            double t0 = now_us();
            uint64_t chk = execute_reads_sync(np, cb, sd);
            double dt_ms = (now_us() - t0) * 1e-3;
            {
                std::lock_guard<std::mutex> lk(mtx);
                last_checksum = chk;
                last_io_ms = dt_ms;
                job_done = true;
            }
            cv_done.notify_one();
        }
    }

    // Non-blocking submit (~1 us!)
    void submit_async(int n_pages, size_t chunk_bytes, uint64_t seed) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            req_pages = n_pages;
            req_chunk_bytes = chunk_bytes;
            req_seed = seed;
            job_done = false;
            has_job = true;
        }
        cv_req.notify_one();
    }

    uint64_t wait_async(double* io_ms_out = nullptr) {
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&] { return job_done; });
        if (io_ms_out) *io_ms_out = last_io_ms;
        return last_checksum;
    }
};

struct Scenario {
    std::string name;
    size_t chunk_bytes;
    double layer_ms;
    int quest_sync_chunks;
    int specq_async_chunks;
    int micro_async_chunks;
    double specq_ovh_ms;
    double micro_ovh_ms;
};

int main() {
    init_qpc();
    std::string fpath = "D:\\Research\\mneme-page\\prototypes\\_tmp_overlap_2gb.bin";
    uint64_t fbytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    std::cout << "[Overlap] Creating 2.0 GiB unbuffered file on D:\\ ...\n" << std::flush;
    if (!create_file_2gb(fpath, fbytes)) return 1;

    std::vector<float> a(4096, 0.01f), b(4096, 0.02f);
    std::ostringstream js;
    js << "{\n  \"dedicated_io_thread_overlap\": {\n";

    {
        AsyncIoWorker io;
        if (!io.init(fpath, fbytes)) { DeleteFileA(fpath.c_str()); return 1; }

        // Exact measured SSD miss volumes from Colab Qwen2.5-7B-Instruct (30% RAM S3-FIFO + 70% NVMe):
        // Compare BOTH 16 KiB per-KV-head pages AND 64 KiB coalesced pages (same total bytes/layer!)
        // specq_ovh_ms = 0.25 ms (Q4_K_M 8-core W_Q), micro_ovh_ms = 0.05 ms (measured 47.4 us AVX2!)
        std::vector<Scenario> scens = {
            {"32K_B25_7B_16KiB",      16384, 3.0, 103, 106,  99, 0.25, 0.05},
            {"32K_B25_7B_64KiB",      65536, 3.0,  26,  27,  25, 0.25, 0.05},
            {"64K_B12.5_7B_16KiB",    16384, 3.0,  43,  44,  42, 0.25, 0.05},
            {"64K_B12.5_7B_64KiB",    65536, 3.0,  11,  11,  11, 0.25, 0.05},
            {"64K_B25_7B_16KiB",      16384, 3.0, 205, 212, 198, 0.25, 0.05},
            {"64K_B25_7B_64KiB",      65536, 3.0,  52,  53,  50, 0.25, 0.05},
            {"64K_B25_MoE_16KiB",     16384, 8.0, 205, 212, 198, 0.25, 0.05},
            {"64K_B25_MoE_64KiB",     65536, 8.0,  52,  53,  50, 0.25, 0.05},
            {"128K_B12.5_7B_16KiB",   16384, 3.0,  87,  88,  84, 0.25, 0.05},
            {"128K_B12.5_7B_64KiB",   65536, 3.0,  22,  22,  21, 0.25, 0.05},
            {"128K_B25_MoE_16KiB",    16384, 8.0, 411, 424, 397, 0.25, 0.05},
            {"128K_B25_MoE_64KiB",    65536, 8.0, 103, 106,  99, 0.25, 0.05},
        };

        const int LAYERS = 28;
        const int TOKS = 10;

        auto run_sync = [&](int chunks, size_t cbytes, double lms) {
            std::vector<double> tms;
            double io_sum = 0.0;
            uint64_t chk = 0;
            for (int tk = 0; tk < TOKS; ++tk) {
                double t0 = now_us();
                for (int L = 0; L < LAYERS; ++L) {
                    io.submit_async(chunks, cbytes, 100000ULL + tk * 100 + L);
                    double iom = 0.0;
                    chk += io.wait_async(&iom);
                    io_sum += iom;
                    burn_avx2_us(a, b, lms * 1000.0);
                }
                tms.push_back((now_us() - t0) * 1e-3);
            }
            g_sink = static_cast<float>(chk & 0xFF);
            double m = std::accumulate(tms.begin(), tms.end(), 0.0) / tms.size();
            return std::tuple<double,double,double,double>{m, 1000.0 / m, pct(tms, 99), io_sum / (TOKS * LAYERS)};
        };

        auto run_async = [&](int chunks, size_t cbytes, double lms, double ovh_ms) {
            std::vector<double> tms;
            double io_sum = 0.0;
            uint64_t chk = 0;
            for (int tk = 0; tk < TOKS; ++tk) {
                double t0 = now_us();
                bool inflight = false;
                for (int L = 0; L < LAYERS; ++L) {
                    // Layer 0 has no predecessor -> sync read on Layer 0 (fair!)
                    if (L == 0) {
                        io.submit_async(chunks, cbytes, 200000ULL + tk * 100);
                        double iom = 0.0;
                        chk += io.wait_async(&iom);
                        io_sum += iom;
                    } else if (inflight) {
                        double iom = 0.0;
                        chk += io.wait_async(&iom);
                        io_sum += iom;
                        inflight = false;
                    }
                    // Predict & submit async prefetch for Layer L+1 BEFORE Layer L compute!
                    if (L + 1 < LAYERS) {
                        burn_avx2_us(a, b, ovh_ms * 1000.0);
                        io.submit_async(chunks, cbytes, 300000ULL + tk * 100 + L + 1);
                        inflight = true;
                    }
                    // TRUE HARDWARE OVERLAP: CPU runs AVX2 layer compute while worker thread drives NVMe!
                    burn_avx2_us(a, b, lms * 1000.0);
                }
                if (inflight) chk += io.wait_async();
                tms.push_back((now_us() - t0) * 1e-3);
            }
            g_sink = static_cast<float>(chk & 0xFF);
            double m = std::accumulate(tms.begin(), tms.end(), 0.0) / tms.size();
            return std::tuple<double,double,double,double>{m, 1000.0 / m, pct(tms, 99), io_sum / (TOKS * LAYERS)};
        };

        for (size_t i = 0; i < scens.size(); ++i) {
            const auto& sc = scens[i];
            auto rq = run_sync(sc.quest_sync_chunks, sc.chunk_bytes, sc.layer_ms);
            auto rs = run_async(sc.specq_async_chunks, sc.chunk_bytes, sc.layer_ms, sc.specq_ovh_ms);
            auto rm = run_async(sc.micro_async_chunks, sc.chunk_bytes, sc.layer_ms, sc.specq_ovh_ms + sc.micro_ovh_ms);
            double g_sq = 100.0 * (std::get<1>(rs) / std::get<1>(rq) - 1.0);
            double g_ms = 100.0 * (std::get<1>(rm) / std::get<1>(rs) - 1.0);
            std::cout << std::fixed << std::setprecision(2)
                      << "  " << std::setw(22) << sc.name
                      << " | Quest_Sync=" << std::get<1>(rq) << " tok/s (" << std::get<0>(rq) << "ms, io=" << std::get<3>(rq) << "ms/L)"
                      << " | SpecQ_Async=" << std::get<1>(rs) << " tok/s (" << std::get<0>(rs) << "ms, +" << g_sq << "%)"
                      << " | Micro_Async=" << std::get<1>(rm) << " tok/s (" << g_ms << "% vs SpecQ)\n" << std::flush;

            auto fmt = [](const std::tuple<double,double,double,double>& t) {
                std::ostringstream o;
                o << std::fixed << std::setprecision(2)
                  << "{\"mean_ms\": " << std::get<0>(t) << ", \"tok_s\": " << std::get<1>(t)
                  << ", \"p99_ms\": " << std::get<2>(t) << ", \"avg_io_ms_per_layer\": " << std::get<3>(t) << "}";
                return o.str();
            };
            js << "    \"" << sc.name << "\": {"
               << "\"chunk_bytes\": " << sc.chunk_bytes << ", \"layer_ms\": " << sc.layer_ms
               << ", \"Quest_0NN_Sync\": " << fmt(rq)
               << ", \"Speculative_Q_0NN_Async\": " << fmt(rs)
               << ", \"MicroModel_ResidualQ_Async\": " << fmt(rm)
               << ", \"gain_SpecQ_vs_Quest_pct\": " << std::setprecision(2) << g_sq
               << ", \"gain_Micro_vs_SpecQ_pct\": " << g_ms
               << "}" << (i + 1 < scens.size() ? "," : "") << "\n";
        }
    }
    js << "  }\n}\n";
    DeleteFileA(fpath.c_str());

    std::string out_p = "d:\\Research\\mneme-page\\prototypes\\kv_ram_ssd_gate\\win_nvme_true_overlap.json";
    std::ofstream ofs(out_p);
    ofs << js.str();
    ofs.close();
    std::cout << "[Overlap] DONE! Saved " << out_p << " and deleted temp 2 GiB file.\n";
    return 0;
}
