#pragma once

#include "tiered_cache.hpp"

#include <array>
#include <span>

namespace rdna {

// The first seven descriptors hold whole banks. Descriptor 7 caches host experts.
struct NanoCache {
    static constexpr uint32_t experts = 512, routes = 10, blocks = 40, hot = 7;
    static constexpr uint32_t absent = UINT32_MAX;
    struct Bank {
        uint32_t stride = 0, descriptor = hot;
        bool ram = false;
    };
    std::array<Bank, blocks> banks{};
    std::array<uint32_t, blocks * experts> resident{};
    SegmentedSlotLRU lru;
    uint32_t epoch = 0, stride = 0, stage_bytes = 0;
    uint64_t pinned_bytes = 0, gtt_bytes = 0, ram_bytes = 0;

    void init(const std::array<uint32_t, blocks> &sizes, uint64_t device_budget, uint64_t gtt_budget,
              uint32_t pins = hot) {
        if (pins > hot)
            throw std::invalid_argument("Invalid pinned bank count");
        std::vector<uint32_t> order;
        for (uint32_t i = 0; i < blocks; ++i) {
            if (!sizes[i])
                continue;
            if (sizes[i] % 4096 || sizes[i] > 2u * 1024 * 1024)
                throw std::invalid_argument("Invalid Nano bank stride");
            banks[i].stride = sizes[i];
            order.push_back(i);
        }
        if (order.size() != 28)
            throw std::invalid_argument("Expected 28 Nano banks");
        std::stable_sort(order.begin(), order.end(), [&](auto i, auto j) { return sizes[i] > sizes[j]; });
        for (uint32_t j = 0; j < order.size(); ++j) {
            auto &b = banks[order[j]];
            const uint32_t bytes = experts * b.stride;
            if (j < pins) {
                b.descriptor = j;
                pinned_bytes += bytes;
            } else {
                stride = std::max(stride, b.stride);
                if (gtt_bytes + bytes <= gtt_budget)
                    gtt_bytes += bytes;
                else {
                    b.ram = true;
                    ram_bytes += bytes;
                    stage_bytes = std::max(stage_bytes, bytes);
                }
            }
        }
        if (device_budget < pinned_bytes + uint64_t(experts) * stride)
            throw std::runtime_error("Insufficient VRAM for Nano pinned banks and one routed batch");
        const auto slots = std::min<uint64_t>(device_budget - pinned_bytes, UINT32_MAX) / stride;
        lru.init(slots / 8 * 8);
        resident.fill(absent);
    }

    void begin_bank() {
        if (++epoch == 0) {
            std::fill(lru.pin.begin(), lru.pin.end(), 0);
            ++epoch;
        }
    }

    // Reserve all hits before placing misses. A full prefill scan may need all 512.
    uint32_t lookup(uint32_t block, uint32_t id) {
        const auto &b = banks.at(block);
        if (id >= experts || !b.stride)
            throw std::invalid_argument("Invalid Nano route");
        if (b.descriptor != hot)
            return (id * b.stride / 4096) * 8 + b.descriptor;
        auto slot = resident[block * experts + id];
        if (slot == absent)
            return absent;
        lru.pin[slot] = epoch;
        lru.touch_hit(slot, epoch);
        return (slot * stride / 4096) * 8 + hot;
    }

    uint32_t insert(uint32_t block, uint32_t id) {
        if (id >= experts || banks.at(block).descriptor != hot || !banks[block].stride)
            throw std::invalid_argument("Invalid Nano cache insertion");
        const uint32_t key = block * experts + id;
        if (resident[key] != absent)
            throw std::logic_error("Duplicate Nano cache insertion");
        const auto slot = lru.pick_victim(epoch);
        if (lru.key[slot] != absent)
            resident[lru.key[slot]] = absent;
        lru.key[slot] = key;
        resident[key] = slot;
        lru.pin[slot] = epoch;
        lru.insert_prob(slot);
        return (slot * stride / 4096) * 8 + hot;
    }
};

// Equal-size MXFP4 experts can move between banks without padding. A wide prompt
// scan admits only the most-used experts from each bank into the persistent tiers.
struct NanoStreamCache {
    static constexpr uint32_t absent = SlotLRU::NIL, experts = 512, stride = 3264 * 1024;
    struct Tier {
        SegmentedSlotLRU lru;
        std::array<uint32_t, 40 * experts> index{};
        uint32_t used = 0;

        void init(uint32_t cap, uint32_t protected_pct) {
            lru.init(cap, protected_pct);
            index.fill(absent);
            used = 0;
        }
        void pin(uint32_t key, uint32_t epoch) {
            if (index[key] != absent)
                lru.pin[index[key]] = epoch;
        }
        uint32_t admit(uint32_t key, uint32_t epoch, bool protect) {
            auto &slot = index[key];
            if (slot == absent) {
                slot = lru.pick_victim(epoch);
                if (lru.key[slot] != absent)
                    index[lru.key[slot]] = absent;
                else
                    ++used;
                lru.key[slot] = key;
                lru.insert_prob(slot);
            }
            lru.pin[slot] = epoch;
            if (protect)
                lru.touch_hit(slot, epoch);
            return slot;
        }
    } device, host;
    struct Job {
        uint32_t slot, source;
        bool upload, read;
    };
    uint32_t epoch = 0, keep = 0, admit = 0;
    void init(uint32_t l1, uint32_t l2, uint32_t pins, uint32_t protected_pct, uint32_t host_pct = 70) {
        if (l1 < experts || l2 < experts || pins > 2 || protected_pct > 100 || host_pct > 100)
            throw std::invalid_argument("Invalid Nano MXFP4 capacity");
        device.init(l1, protected_pct);
        host.init(l2, host_pct);
        keep = std::min(device.lru.prot_cap, l1 - experts) / (28 - pins);
        admit = l2 / (28 - pins);
        epoch = 0;
    }
    void begin(uint32_t layer, std::span<const uint32_t> ids) {
        if (++epoch == 0) {
            std::fill(device.lru.pin.begin(), device.lru.pin.end(), 0);
            std::fill(host.lru.pin.begin(), host.lru.pin.end(), 0);
            ++epoch;
        }
        for (auto id : ids) {
            if (id >= experts || layer >= 40)
                throw std::invalid_argument("Invalid MXFP4 route");
            auto key = layer * experts + id;
            device.pin(key, epoch);
            host.pin(key, epoch);
        }
    }
    Job resolve(uint32_t key, uint32_t rank, bool scan) {
        if (key >= device.index.size())
            throw std::invalid_argument("Invalid MXFP4 cache key");
        bool upload = device.index[key] == absent;
        bool read = host.index[key] == absent;
        auto slot = device.admit(key, epoch, scan ? rank < keep && read : !upload);
        if (!upload)
            return {slot, absent, false, false};
        // A rank change during prefill must not evict records about to be scanned by the next bank.
        bool bypass = scan && (rank < keep || rank >= keep + admit || host.used == host.lru.cap);
        auto source = read && bypass ? absent : host.admit(key, epoch, !scan && !read);
        return {slot, source, true, read};
    }
};

} // namespace rdna
