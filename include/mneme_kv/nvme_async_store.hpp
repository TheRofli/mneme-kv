#pragma once
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace mneme_kv {

// Dedicated I/O worker thread driving Windows FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING
// (with clean POSIX pread/pwrite fallback on Linux/macOS).
// Solves the Windows stornvme.sys synchronous submission trap discovered during Gate -1!
class NvmeAsyncStore {
public:
    static constexpr int32_t MAX_QD = 32;

    struct ReadReq {
        uint64_t file_offset; // 4 KiB sector aligned
        void*    dst_buf;     // 4 KiB aligned RAM cache slot pointer (zero-copy direct DMA!)
    };

    NvmeAsyncStore() = default;
    ~NvmeAsyncStore();

    NvmeAsyncStore(const NvmeAsyncStore&) = delete;
    NvmeAsyncStore& operator=(const NvmeAsyncStore&) = delete;

    // Open/create pre-sized slab file on NVMe SSD.
    // total_chunks: num_layers * num_head_groups * max_pages
    // chunk_disk_bytes: 4 KiB-aligned chunk stride (e.g. 65536 bytes for 64 KiB coalesced KV page)
    bool open(const std::string& path, uint64_t total_chunks, size_t chunk_disk_bytes);
    void close();
    bool is_open() const { return is_open_; }
    size_t chunk_disk_bytes() const { return chunk_disk_bytes_; }

    // Synchronous unbuffered write of one completed/evicted page chunk to its fixed slab slot.
    // src_aligned_buf must be 4 KiB aligned and >= chunk_disk_bytes.
    bool write_chunk_sync(uint64_t chunk_index, const void* src_aligned_buf);

    // Non-blocking submit of an async read batch (~1 us on calling thread!).
    // Each request reads `chunk_disk_bytes` directly into its target aligned RAM slot!
    void submit_read_batch_async(std::vector<ReadReq> reqs);

    // Wait for the currently in-flight async batch to finish (0 ms if already overlapped!).
    // Returns time spent blocked waiting (ms).
    double wait_read_batch();

    // Blocking synchronous read batch (used on cold misses when no prefetch was submitted).
    bool read_batch_sync(const std::vector<ReadReq>& reqs);

    static void* aligned_alloc_4k(size_t bytes);
    static void aligned_free_4k(void* ptr);

private:
    void worker_loop();
    bool execute_read_batch_os(const std::vector<ReadReq>& reqs);

    bool is_open_ = false;
    std::string path_;
    size_t chunk_disk_bytes_ = 0;
    uint64_t total_chunks_ = 0;

    // Opaque OS handles (HANDLE on Win32, int fd on POSIX)
    void* os_handle_ = nullptr;
    void* os_events_[MAX_QD]{};

    std::mutex mtx_;
    std::condition_variable cv_req_;
    std::condition_variable cv_done_;
    bool stop_flag_ = false;
    bool has_job_ = false;
    bool job_done_ = true;
    std::vector<ReadReq> pending_reqs_;
    bool last_ok_ = true;
    std::thread worker_;
};

} // namespace mneme_kv
