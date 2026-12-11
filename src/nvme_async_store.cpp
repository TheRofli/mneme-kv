#include "mnemo_kv/nvme_async_store.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
  #include <winioctl.h>
  #include <malloc.h>
#else
  #include <fcntl.h>
  #include <unistd.h>
#endif

namespace mnemo_kv {

void* NvmeAsyncStore::aligned_alloc_4k(size_t bytes) {
    size_t sz = (bytes + 4095ULL) & ~4095ULL;
    if (sz == 0) sz = 4096;
#ifdef _WIN32
    return _aligned_malloc(sz, 4096);
#else
    void* p = nullptr;
    if (posix_memalign(&p, 4096, sz) != 0) return nullptr;
    return p;
#endif
}

void NvmeAsyncStore::aligned_free_4k(void* ptr) {
    if (!ptr) return;
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

NvmeAsyncStore::~NvmeAsyncStore() {
    close();
}

bool NvmeAsyncStore::open(const std::string& path, uint64_t total_chunks, size_t chunk_disk_bytes) {
    close();
    if (path.empty() || total_chunks == 0 || (chunk_disk_bytes % 4096) != 0) return false;
    path_ = path;
    total_chunks_ = total_chunks;
    chunk_disk_bytes_ = chunk_disk_bytes;
    uint64_t total_bytes = total_chunks_ * static_cast<uint64_t>(chunk_disk_bytes_);

#ifdef _WIN32
    // UTF-8 -> UTF-16 so Cyrillic / Unicode Windows paths work reliably
    std::wstring wpath;
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path_.c_str(), -1, nullptr, 0);
    if (wlen > 0) {
        wpath.resize(static_cast<size_t>(wlen - 1));
        MultiByteToWideChar(CP_UTF8, 0, path_.c_str(), -1, wpath.data(), wlen);
    }
    HANDLE h = !wpath.empty()
        ? CreateFileW(
            wpath.c_str(),
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            nullptr,
            CREATE_ALWAYS,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
            nullptr)
        : CreateFileA(
            path_.c_str(),
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            nullptr,
            CREATE_ALWAYS,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
            nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;

    // Mark sparse on NTFS using a valid OVERLAPPED (mandatory on FILE_FLAG_OVERLAPPED handles!)
    {
        OVERLAPPED ov_sp{};
        HANDLE ev_sp = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        ov_sp.hEvent = ev_sp;
        DWORD bytes_ret = 0;
        BOOL sp_ok = DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &bytes_ret, &ov_sp);
        if (!sp_ok && GetLastError() == ERROR_IO_PENDING) {
            GetOverlappedResult(h, &ov_sp, &bytes_ret, TRUE);
        }
        if (ev_sp) CloseHandle(ev_sp);
    }

    // Pre-size slab file cleanly (sparse-safe fast extend on NTFS)
    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(total_bytes);
    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN) || !SetEndOfFile(h)) {
        CloseHandle(h);
        return false;
    }
    os_handle_ = static_cast<void*>(h);
    for (int32_t i = 0; i < MAX_QD; ++i) {
        os_events_[i] = static_cast<void*>(CreateEventA(nullptr, TRUE, FALSE, nullptr));
    }
#else
    int fd = ::open(path_.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    if (ftruncate(fd, static_cast<off_t>(total_bytes)) != 0) {
        ::close(fd);
        return false;
    }
    os_handle_ = reinterpret_cast<void*>(static_cast<intptr_t>(fd + 1));
#endif

    stop_flag_ = false;
    has_job_ = false;
    job_done_ = true;
    is_open_ = true;
    worker_ = std::thread(&NvmeAsyncStore::worker_loop, this);
    return true;
}

void NvmeAsyncStore::close() {
    if (!is_open_) return;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        stop_flag_ = true;
    }
    cv_req_.notify_one();
    if (worker_.joinable()) worker_.join();

#ifdef _WIN32
    for (int32_t i = 0; i < MAX_QD; ++i) {
        if (os_events_[i]) {
            CloseHandle(static_cast<HANDLE>(os_events_[i]));
            os_events_[i] = nullptr;
        }
    }
    if (os_handle_) {
        CloseHandle(static_cast<HANDLE>(os_handle_));
        os_handle_ = nullptr;
    }
#else
    if (os_handle_) {
        int fd = static_cast<int>(reinterpret_cast<intptr_t>(os_handle_) - 1);
        ::close(fd);
        os_handle_ = nullptr;
    }
#endif
    is_open_ = false;
}

bool NvmeAsyncStore::write_chunk_sync(uint64_t chunk_index, const void* src_aligned_buf) {
    if (!is_open_ || chunk_index >= total_chunks_) return false;
    uint64_t off = chunk_index * static_cast<uint64_t>(chunk_disk_bytes_);

#ifdef _WIN32
    HANDLE h = static_cast<HANDLE>(os_handle_);
    OVERLAPPED ov{};
    HANDLE ev = CreateEventA(nullptr, TRUE, FALSE, nullptr);
    ov.hEvent = ev;
    ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFULL);
    ov.OffsetHigh = static_cast<DWORD>(off >> 32);
    DWORD bw = 0;
    BOOL ok = WriteFile(h, src_aligned_buf, static_cast<DWORD>(chunk_disk_bytes_), &bw, &ov);
    if (!ok) {
        if (GetLastError() != ERROR_IO_PENDING) {
            CloseHandle(ev);
            return false;
        }
        ok = GetOverlappedResult(h, &ov, &bw, TRUE);
    }
    CloseHandle(ev);
    return ok && (bw == chunk_disk_bytes_);
#else
    int fd = static_cast<int>(reinterpret_cast<intptr_t>(os_handle_) - 1);
    ssize_t wr = ::pwrite(fd, src_aligned_buf, chunk_disk_bytes_, static_cast<off_t>(off));
    return wr == static_cast<ssize_t>(chunk_disk_bytes_);
#endif
}

bool NvmeAsyncStore::execute_read_batch_os(const std::vector<ReadReq>& reqs) {
    if (reqs.empty()) return true;
#ifdef _WIN32
    HANDLE h = static_cast<HANDLE>(os_handle_);
    OVERLAPPED ovs[MAX_QD]{};
    const size_t total = reqs.size();
    size_t idx = 0;
    while (idx < total) {
        int32_t batch = static_cast<int32_t>(std::min<size_t>(total - idx, MAX_QD));
        for (int32_t i = 0; i < batch; ++i) {
            std::memset(&ovs[i], 0, sizeof(OVERLAPPED));
            HANDLE ev = static_cast<HANDLE>(os_events_[i]);
            ResetEvent(ev);
            ovs[i].hEvent = ev;
            uint64_t off = reqs[idx + i].file_offset;
            ovs[i].Offset = static_cast<DWORD>(off & 0xFFFFFFFFULL);
            ovs[i].OffsetHigh = static_cast<DWORD>(off >> 32);
            DWORD br = 0;
            BOOL ok = ReadFile(h, reqs[idx + i].dst_buf, static_cast<DWORD>(chunk_disk_bytes_), &br, &ovs[i]);
            if (!ok && GetLastError() != ERROR_IO_PENDING) {
                return false;
            }
        }
        for (int32_t i = 0; i < batch; ++i) {
            DWORD br = 0;
            if (!GetOverlappedResult(h, &ovs[i], &br, TRUE) || br != chunk_disk_bytes_) {
                return false;
            }
        }
        idx += batch;
    }
    return true;
#else
    int fd = static_cast<int>(reinterpret_cast<intptr_t>(os_handle_) - 1);
    for (const auto& r : reqs) {
        ssize_t rd = ::pread(fd, r.dst_buf, chunk_disk_bytes_, static_cast<off_t>(r.file_offset));
        if (rd != static_cast<ssize_t>(chunk_disk_bytes_)) return false;
    }
    return true;
#endif
}

void NvmeAsyncStore::worker_loop() {
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
    while (true) {
        std::vector<ReadReq> batch;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_req_.wait(lk, [&] { return stop_flag_ || has_job_; });
            if (stop_flag_) return;
            batch.swap(pending_reqs_);
            has_job_ = false;
        }
        bool ok = execute_read_batch_os(batch);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            last_ok_ = ok;
            job_done_ = true;
        }
        cv_done_.notify_one();
    }
}

void NvmeAsyncStore::submit_read_batch_async(std::vector<ReadReq> reqs) {
    if (!is_open_ || reqs.empty()) return;
    {
        std::unique_lock<std::mutex> lk(mtx_);
        // Ensure prior batch finished before reusing events
        cv_done_.wait(lk, [&] { return job_done_; });
        pending_reqs_ = std::move(reqs);
        job_done_ = false;
        has_job_ = true;
    }
    cv_req_.notify_one();
}

double NvmeAsyncStore::wait_read_batch() {
    if (!is_open_) return 0.0;
    auto t0 = std::chrono::steady_clock::now();
    {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_done_.wait(lk, [&] { return job_done_; });
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

bool NvmeAsyncStore::read_batch_sync(const std::vector<ReadReq>& reqs) {
    if (!is_open_ || reqs.empty()) return true;
    submit_read_batch_async(reqs);
    wait_read_batch();
    return last_ok_;
}

} // namespace mnemo_kv
