#pragma once

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <liburing.h>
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

    void open_banks(const std::filesystem::path &root, uint32_t layers, uint32_t queue_depth = 64) {
        close_all();
        fds_.resize(layers, -1);
        for (uint32_t l = 0; l < layers; ++l) {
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
            // Graceful fallback to synchronous pread() in seccomp-restricted environments.
            ring_ready_ = false;
        } else {
            close_all();
            throw std::runtime_error("io_uring_queue_init failed: " + std::string(std::strerror(-ret)));
        }
    }

    bool using_io_uring() const { return ring_ready_; }

    // Submit a batch of reads asynchronously (non-blocking when io_uring is active).
    uint32_t submit_batch(const std::vector<ReadReq> &reqs) {
        if (reqs.empty()) return 0;
        if (!ring_ready_) {
            auto do_one = [&](const ReadReq &r) {
                uint8_t *out = static_cast<uint8_t *>(r.dst);
                uint32_t rem = r.bytes;
                uint64_t off = r.offset;
                while (rem > 0) {
                    ssize_t n = ::pread(fds_.at(r.layer), out, rem, off);
                    if (n < 0 && errno == EINTR) continue;
                    if (n <= 0) return false;
                    out += n;
                    off += uint64_t(n);
                    rem -= uint32_t(n);
                }
                return true;
            };
            if (reqs.size() == 1) {
                if (!do_one(reqs[0])) throw std::runtime_error("pread bank read failed");
                return 1;
            }
            const size_t n_threads = std::min<size_t>(4, reqs.size());
            std::atomic<size_t> next_idx{0};
            std::atomic<bool> failed{false};
            std::vector<std::thread> workers;
            workers.reserve(n_threads - 1);
            auto worker = [&] {
                for (;;) {
                    size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= reqs.size()) break;
                    if (!do_one(reqs[i])) failed.store(true, std::memory_order_relaxed);
                }
            };
            for (size_t t = 1; t < n_threads; ++t) workers.emplace_back(worker);
            worker();
            for (auto &w : workers) w.join();
            if (failed.load(std::memory_order_relaxed)) throw std::runtime_error("pread bank read failed");
            return uint32_t(reqs.size());
        }
        for (size_t i = 0; i < reqs.size(); ++i) {
            io_uring_sqe *sqe = io_uring_get_sqe(&ring_);
            if (!sqe) {
                int s = io_uring_submit(&ring_);
                if (s < 0) throw std::runtime_error("io_uring_submit failed");
                sqe = io_uring_get_sqe(&ring_);
                if (!sqe) throw std::runtime_error("io_uring SQ full");
            }
            const auto &r = reqs[i];
            io_uring_prep_read(sqe, fds_.at(r.layer), r.dst, r.bytes, r.offset);
            io_uring_sqe_set_data64(sqe, uint64_t(r.bytes));
        }
        int s = io_uring_submit(&ring_);
        if (s < 0) throw std::runtime_error("io_uring_submit failed: " + std::string(std::strerror(-s)));
        return uint32_t(reqs.size());
    }

    // Wait for `count` completions submitted by submit_batch().
    void wait_batch(uint32_t count) {
        if (!ring_ready_) return;
        for (uint32_t i = 0; i < count; ++i) {
            io_uring_cqe *cqe = nullptr;
            int ret = io_uring_wait_cqe(&ring_, &cqe);
            if (ret < 0) throw std::runtime_error("io_uring_wait_cqe failed");
            int res = cqe->res;
            uint64_t expected = io_uring_cqe_get_data64(cqe);
            io_uring_cqe_seen(&ring_, cqe);
            if (res < 0) {
                throw std::runtime_error("io_uring read error: " + std::string(std::strerror(-res)));
            }
            if (uint64_t(res) != expected) {
                throw std::runtime_error("Short io_uring bank read");
            }
        }
    }

    void read_batch_sync(const std::vector<ReadReq> &reqs) {
        uint32_t n = submit_batch(reqs);
        wait_batch(n);
    }

    void close_all() {
        if (ring_ready_) {
            io_uring_queue_exit(&ring_);
            ring_ready_ = false;
        }
        for (int fd : fds_) {
            if (fd >= 0) ::close(fd);
        }
        fds_.clear();
    }

private:
    io_uring ring_{};
    bool ring_ready_ = false;
    std::vector<int> fds_;
};

} // namespace rdna
