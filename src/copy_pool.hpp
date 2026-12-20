#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace rdna {

#if defined(__x86_64__)
__attribute__((target("avx2"))) inline void stream_copy_4k(void *dst, const void *src, size_t bytes) {
    auto *d = static_cast<__m256i *>(dst);
    const auto *s = static_cast<const __m256i *>(src);
    const size_t n = bytes / 128;
    for (size_t i = 0; i < n; ++i) {
        __m256i v0 = _mm256_loadu_si256(s + 4 * i + 0);
        __m256i v1 = _mm256_loadu_si256(s + 4 * i + 1);
        __m256i v2 = _mm256_loadu_si256(s + 4 * i + 2);
        __m256i v3 = _mm256_loadu_si256(s + 4 * i + 3);
        _mm256_stream_si256(d + 4 * i + 0, v0);
        _mm256_stream_si256(d + 4 * i + 1, v1);
        _mm256_stream_si256(d + 4 * i + 2, v2);
        _mm256_stream_si256(d + 4 * i + 3, v3);
    }
    _mm_sfence();
    const size_t done = n * 128;
    if (done < bytes)
        std::memcpy(static_cast<uint8_t *>(dst) + done, static_cast<const uint8_t *>(src) + done, bytes - done);
}
#else
inline void stream_copy_4k(void *dst, const void *src, size_t bytes) {
    std::memcpy(dst, src, bytes);
}
#endif

// Lightweight persistent 4-thread DDR4 copy pool (3 workers + caller) to saturate dual-channel memory bandwidth
// on 2.5 MiB expert copies (gtt_to_ram, ram_to_stg, bounce_to_gtt).
struct CopyPool {
    struct Job {
        uint8_t *dst;
        const uint8_t *src;
        size_t bytes;
    };
    static constexpr size_t N_WORKERS = 3;
    std::vector<std::thread> workers;
    std::vector<Job> jobs;
    std::atomic<uint64_t> gen{0};
    std::atomic<size_t> next_job{0};
    std::atomic<uint32_t> done_workers{0};
    std::atomic<bool> stop{false};
    std::mutex mu;
    std::condition_variable cv;

    void start() {
        if (!workers.empty())
            return;
        stop.store(false, std::memory_order_relaxed);
        workers.reserve(N_WORKERS);
        for (size_t w = 0; w < N_WORKERS; ++w) {
            workers.emplace_back([this] {
                uint64_t my_gen = 0;
                for (;;) {
                    uint64_t g = gen.load(std::memory_order_acquire);
                    if (g == my_gen) {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] {
                            return stop.load(std::memory_order_relaxed) ||
                                   gen.load(std::memory_order_acquire) != my_gen;
                        });
                        if (stop.load(std::memory_order_relaxed))
                            return;
                        g = gen.load(std::memory_order_acquire);
                    }
                    my_gen = g;
                    run_jobs();
                    done_workers.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    void shutdown() {
        if (workers.empty())
            return;
        stop.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu);
            gen.fetch_add(1, std::memory_order_release);
        }
        cv.notify_all();
        for (auto &w : workers)
            if (w.joinable())
                w.join();
        workers.clear();
    }

    ~CopyPool() { shutdown(); }

    void run_jobs() {
        const size_t total = jobs.size();
        for (;;) {
            size_t i = next_job.fetch_add(1, std::memory_order_relaxed);
            if (i >= total)
                break;
            stream_copy_4k(jobs[i].dst, jobs[i].src, jobs[i].bytes);
        }
    }

    void copy_many(const std::vector<Job> &in_jobs) {
        if (in_jobs.empty())
            return;
        if (workers.empty())
            start();
        jobs.clear();
        // Split each >= 1 MiB copy into 4x 4KiB-aligned stripes so even a single 2.5 MiB expert saturates all 4
        // threads.
        for (const auto &j : in_jobs) {
            if (j.bytes >= (1u << 20)) {
                size_t stripe = ((j.bytes / 4) + 4095) & ~size_t(4095);
                for (size_t off = 0; off < j.bytes; off += stripe) {
                    size_t len = std::min(stripe, j.bytes - off);
                    jobs.push_back({j.dst + off, j.src + off, len});
                }
            } else {
                jobs.push_back(j);
            }
        }
        next_job.store(0, std::memory_order_relaxed);
        done_workers.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu);
            gen.fetch_add(1, std::memory_order_release);
        }
        cv.notify_all();
        run_jobs();
        while (done_workers.load(std::memory_order_acquire) < N_WORKERS) {
#if defined(__x86_64__)
            _mm_pause();
#endif
        }
    }
};

} // namespace rdna
