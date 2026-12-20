#pragma once

#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <liburing.h>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace rdna {

// Batched asynchronous O_DIRECT NVMe reader using Linux io_uring.
// Used for L3 expert streaming from bank<L>.slab (all expert records are 4 KiB-aligned).
class IoUringBankReader {
public:
    struct ReadReq {
        uint32_t layer;
        uint64_t offset;
        uint32_t bytes;
        void *dst; // Must be 4 KiB-aligned when O_DIRECT is active.
    };

    IoUringBankReader() = default;
    IoUringBankReader(const IoUringBankReader &) = delete;
    IoUringBankReader &operator=(const IoUringBankReader &) = delete;

    ~IoUringBankReader() { close_all(); }

    void open_banks(const std::filesystem::path &root, uint32_t layers, uint32_t queue_depth = 64,
                    std::span<const uint32_t> strides = {}) {
        if (!strides.empty() && strides.size() != layers)
            throw std::invalid_argument("Invalid bank stride table");
        close_all();
        fds_.resize(layers, -1);
        for (uint32_t l = 0; l < layers; ++l) {
            if (!strides.empty() && !strides[l]) continue;
            auto path = root / ("bank" + std::to_string(l) + ".slab");
            int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
            if (fd < 0 && (errno == EINVAL || errno == EOPNOTSUPP)) {
                // Fallback for filesystems without O_DIRECT (e.g. tmpfs in tests).
                fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            }
            if (fd < 0) {
                close_all();
                throw std::runtime_error("Cannot open bank slab: " + path.string());
            }
            fds_[l] = fd;
        }
        int ret = io_uring_queue_init(queue_depth, &ring_, 0);
        if (ret == 0) {
            ring_ready_ = true;
        } else if (-ret == ENOSYS || -ret == EPERM || -ret == EACCES) {
            // Graceful fallback to persistent parallel pread() pool in seccomp-restricted environments.
            ring_ready_ = false;
            start_pool(4);
        } else {
            close_all();
            throw std::runtime_error("io_uring_queue_init failed: " + std::string(std::strerror(-ret)));
        }
    }

    bool using_io_uring() const { return ring_ready_; }
    bool is_async() const { return ring_ready_ || !pool_.empty(); }

    // One outstanding batch per prefetch reader. wait_batch still checks every result.
    bool batch_ready(uint32_t count) {
        if (ring_ready_) return io_uring_cq_ready(&ring_) >= count;
        std::lock_guard<std::mutex> lk(pool_mu_);
        return pool_inflight_ == 0;
    }

    // Submit a batch of reads asynchronously (non-blocking for both io_uring and thread-pool fallback).
    uint32_t submit_batch(const std::vector<ReadReq> &reqs) {
        if (reqs.empty()) return 0;
        if (!ring_ready_) {
            {
                std::lock_guard<std::mutex> lk(pool_mu_);
                pool_queue_.insert(pool_queue_.end(), reqs.begin(), reqs.end());
                pool_inflight_ += uint32_t(reqs.size());
            }
            pool_cv_.notify_all();
            return uint32_t(reqs.size());
        }
        for (size_t i = 0; i < reqs.size(); ++i) {
            io_uring_sqe *sqe = io_uring_get_sqe(&ring_);
            if (!sqe) {
                submit_pending();
                sqe = io_uring_get_sqe(&ring_);
                if (!sqe) throw std::runtime_error("io_uring SQ full");
            }
            const auto &r = reqs[i];
            io_uring_prep_read(sqe, fds_.at(r.layer), r.dst, r.bytes, r.offset);
            io_uring_sqe_set_data64(sqe, uint64_t(r.bytes));
        }
        submit_pending();
        return uint32_t(reqs.size());
    }

    // Wait for `count` completions submitted by submit_batch().
    void wait_batch(uint32_t count) {
        if (!count) return;
        if (!ring_ready_) {
            std::unique_lock<std::mutex> lk(pool_mu_);
            pool_done_cv_.wait(lk, [&] { return pool_inflight_ == 0; });
            bool err = pool_failed_;
            pool_failed_ = false;
            if (err) throw std::runtime_error("pread bank read failed");
            return;
        }
        int error = 0;
        for (uint32_t i = 0; i < count; ++i) {
            io_uring_cqe *cqe = nullptr;
            int ret;
            do { ret = io_uring_wait_cqe(&ring_, &cqe); } while (ret == -EINTR);
            if (ret < 0) throw std::runtime_error("io_uring_wait_cqe failed");
            int res = cqe->res;
            uint64_t expected = io_uring_cqe_get_data64(cqe);
            io_uring_cqe_seen(&ring_, cqe);
            --inflight_;
            if (!error && uint64_t(res) != expected) error = res < 0 ? -res : EIO;
        }
        if (error) throw std::runtime_error("Incomplete bank read: " + std::string(std::strerror(error)));
    }

    // On failure retire every writer before reassigning any destination.
    void discard_batch() {
        if (ring_ready_) {
            try {
                wait_batch(inflight_);
            } catch (const std::runtime_error &) {
                if (inflight_) throw;
            }
            if (io_uring_sq_ready(&ring_)) throw std::runtime_error("Unsubmitted bank reads");
        } else {
            std::unique_lock lk(pool_mu_);
            pool_done_cv_.wait(lk, [&] { return pool_inflight_ == 0; });
            pool_failed_ = false;
        }
    }

    void read_batch_sync(const std::vector<ReadReq> &reqs) {
        uint32_t n = submit_batch(reqs);
        wait_batch(n);
    }

    void close_all() {
        stop_pool();
        if (ring_ready_) {
            io_uring_queue_exit(&ring_);
            inflight_ = 0;
            ring_ready_ = false;
        }
        for (int fd : fds_) {
            if (fd >= 0) ::close(fd);
        }
        fds_.clear();
    }

private:
    uint32_t inflight_ = 0;
    void submit_pending() {
        while (io_uring_sq_ready(&ring_)) {
            int n = io_uring_submit(&ring_);
            if (n == -EINTR) continue;
            if (n <= 0) throw std::runtime_error("io_uring_submit failed");
            inflight_ += uint32_t(n);
        }
    }

    void start_pool(size_t n_threads) {
        stop_pool();
        pool_stop_ = false;
        pool_inflight_ = 0;
        pool_failed_ = false;
        pool_queue_.clear();
        pool_.reserve(n_threads);
        for (size_t t = 0; t < n_threads; ++t) {
            pool_.emplace_back([this] {
                for (;;) {
                    ReadReq r{};
                    {
                        std::unique_lock<std::mutex> lk(pool_mu_);
                        pool_cv_.wait(lk, [&] { return pool_stop_ || !pool_queue_.empty(); });
                        if (pool_stop_ && pool_queue_.empty()) return;
                        r = pool_queue_.back();
                        pool_queue_.pop_back();
                    }
                    uint8_t *out = static_cast<uint8_t *>(r.dst);
                    uint32_t rem = r.bytes;
                    uint64_t off = r.offset;
                    bool ok = true;
                    while (rem > 0) {
                        ssize_t n = ::pread(fds_.at(r.layer), out, rem, off);
                        if (n < 0 && errno == EINTR) continue;
                        if (n <= 0) {
                            ok = false;
                            break;
                        }
                        out += n;
                        off += uint64_t(n);
                        rem -= uint32_t(n);
                    }
                    {
                        std::lock_guard<std::mutex> lk(pool_mu_);
                        if (!ok) pool_failed_ = true;
                        if (--pool_inflight_ == 0) pool_done_cv_.notify_all();
                    }
                }
            });
        }
    }

    void stop_pool() {
        if (pool_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(pool_mu_);
            pool_stop_ = true;
        }
        pool_cv_.notify_all();
        for (auto &w : pool_)
            if (w.joinable()) w.join();
        pool_.clear();
        pool_queue_.clear();
    }

    io_uring ring_{};
    bool ring_ready_ = false;
    std::vector<int> fds_;
    std::mutex pool_mu_;
    std::condition_variable pool_cv_, pool_done_cv_;
    std::vector<ReadReq> pool_queue_;
    std::vector<std::thread> pool_;
    uint32_t pool_inflight_ = 0;
    bool pool_stop_ = false;
    bool pool_failed_ = false;
};

} // namespace rdna
