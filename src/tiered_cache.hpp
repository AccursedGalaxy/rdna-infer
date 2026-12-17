#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace rdna {

// O(1) intrusive doubly-linked LRU list over fixed slot indices [0, cap).
struct SlotLRU {
    static constexpr uint32_t NIL = UINT32_MAX;
    uint32_t cap = 0;
    uint32_t head = NIL; // oldest (victim)
    uint32_t tail = NIL; // newest (MRU)
    uint32_t count = 0;
    std::vector<uint32_t> prev, next, key, pin;

    void init(uint32_t n) {
        cap = n;
        head = tail = NIL;
        count = 0;
        prev.assign(n, NIL);
        next.assign(n, NIL);
        key.assign(n, NIL);
        pin.assign(n, 0);
        // Link all slots initially as free (key == NIL) in order 0..n-1.
        for (uint32_t i = 0; i < n; ++i) {
            prev[i] = i ? i - 1 : NIL;
            next[i] = i + 1 < n ? i + 1 : NIL;
        }
        if (n) {
            head = 0;
            tail = n - 1;
            count = n;
        }
    }

    void move_to_mru(uint32_t s) {
        if (s == tail) return;
        uint32_t p = prev[s], n = next[s];
        if (p != NIL) next[p] = n;
        else head = n;
        if (n != NIL) prev[n] = p;
        prev[s] = tail;
        next[s] = NIL;
        if (tail != NIL) next[tail] = s;
        else head = s;
        tail = s;
    }

    // Move a freed slot to LRU head so it is reused before evicting live entries.
    void move_to_lru(uint32_t s) {
        if (s == head) return;
        uint32_t p = prev[s], n = next[s];
        if (p != NIL) next[p] = n;
        if (n != NIL) prev[n] = p;
        else tail = p;
        prev[s] = NIL;
        next[s] = head;
        if (head != NIL) prev[head] = s;
        else tail = s;
        head = s;
    }

    // Pick oldest slot whose pin != epoch, or NIL if all slots are pinned.
    uint32_t try_pick_victim(uint32_t epoch) const {
        for (uint32_t s = head; s != NIL; s = next[s]) {
            if (pin[s] != epoch) return s;
        }
        return NIL;
    }

    uint32_t pick_victim(uint32_t epoch) const {
        uint32_t s = try_pick_victim(epoch);
        if (s == NIL) throw std::runtime_error("All cache slots pinned in current batch");
        return s;
    }
};

// Pure metadata + transfer planner for an Exclusive 3-Tier Expert Cache:
//   L1 (VRAM, striped across 8 storage buffers)
//   L2-GTT (Host-cached Vulkan GTT buffers, direct PCIe DMA)
//   L2-RAM (Page-aligned regular host RAM, breaks stock 15.62 GiB GTT cap)
//   L3 (NVMe bank*.slab via io_uring O_DIRECT)
//
// Invariant: every expert key = layer*256 + expert_id resides in AT MOST ONE of {L1, L2Gtt, L2Ram}.
struct ExclusiveTierPlanner {
    enum class Tier : uint8_t { None = 0, L1 = 1, L2Gtt = 2, L2Ram = 3 };
    struct Loc {
        Tier tier = Tier::None;
        uint32_t slot = SlotLRU::NIL;
    };

    struct NvmeRead {
        uint32_t key;
        uint32_t l1_slot;
        uint32_t stage_idx;
    };
    struct RamCopy {
        uint32_t gtt_slot;
        uint32_t ram_slot;
    };
    struct StagePromote {
        uint32_t ram_slot;
        uint32_t stage_idx;
        uint32_t l1_slot;
    };
    struct GpuD2H {
        uint32_t l1_slot;
        uint32_t gtt_slot;
    };
    struct GpuH2D {
        bool from_stage; // true => stage_idx, false => gtt_slot
        uint32_t src_slot;
        uint32_t l1_slot;
    };

    struct TransferPlan {
        std::vector<uint32_t> l1_slots;
        std::vector<NvmeRead> nvme_reads;
        std::vector<RamCopy> gtt_to_ram;      // Run on CPU BEFORE GPU D2H overwrites gtt_slot
        std::vector<StagePromote> ram_to_stg; // Run on CPU BEFORE GPU H2D reads stage_idx
        std::vector<GpuD2H> d2h;              // GPU copy L1 -> L2-GTT (before H2D overwrites L1)
        std::vector<GpuH2D> h2d;              // GPU copy L2-GTT / staging -> L1
        uint32_t l1_hits = 0;
        uint32_t l2_gtt_hits = 0;
        uint32_t l2_ram_hits = 0;
        uint32_t l3_misses = 0;
    };

    uint32_t total_keys = 0;
    uint32_t epoch = 1;
    std::vector<Loc> loc;
    SlotLRU l1, l2_gtt, l2_ram;

    void init(uint32_t layers, uint32_t l1_cap, uint32_t l2_gtt_cap, uint32_t l2_ram_cap) {
        total_keys = layers * 256;
        epoch = 1;
        loc.assign(total_keys, Loc{});
        l1.init(l1_cap);
        l2_gtt.init(l2_gtt_cap);
        l2_ram.init(l2_ram_cap);
    }

    void reset() {
        std::fill(loc.begin(), loc.end(), Loc{});
        l1.init(l1.cap);
        l2_gtt.init(l2_gtt.cap);
        l2_ram.init(l2_ram.cap);
        epoch = 1;
    }

    // Demote an evicted L1 expert into L2-GTT (cascading evicted L2-GTT -> L2-RAM if available).
    void demote_from_l1(uint32_t ev_key, uint32_t ev_l1_slot, TransferPlan &plan) {
        if (ev_key == SlotLRU::NIL) return;
        if (l2_gtt.cap == 0) {
            loc[ev_key] = Loc{};
            return;
        }
        uint32_t gtt_slot = l2_gtt.try_pick_victim(epoch);
        if (gtt_slot == SlotLRU::NIL) {
            loc[ev_key] = Loc{};
            return;
        }
        l2_gtt.pin[gtt_slot] = epoch;
        uint32_t old_gtt_key = l2_gtt.key[gtt_slot];
        if (old_gtt_key != SlotLRU::NIL) {
            uint32_t ram_slot = l2_ram.cap > 0 ? l2_ram.try_pick_victim(epoch) : SlotLRU::NIL;
            if (ram_slot != SlotLRU::NIL) {
                l2_ram.pin[ram_slot] = epoch;
                uint32_t old_ram_key = l2_ram.key[ram_slot];
                if (old_ram_key != SlotLRU::NIL) loc[old_ram_key] = Loc{};
                l2_ram.key[ram_slot] = old_gtt_key;
                l2_ram.move_to_mru(ram_slot);
                loc[old_gtt_key] = {Tier::L2Ram, ram_slot};
                plan.gtt_to_ram.push_back({gtt_slot, ram_slot});
            } else {
                loc[old_gtt_key] = Loc{};
            }
        }
        l2_gtt.key[gtt_slot] = ev_key;
        l2_gtt.move_to_mru(gtt_slot);
        loc[ev_key] = {Tier::L2Gtt, gtt_slot};
        plan.d2h.push_back({ev_l1_slot, gtt_slot});
    }

    // Resolve a set of unique expert keys for a single layer.
    // All keys in `keys` are guaranteed to be resident in L1 after executing `plan`.
    TransferPlan resolve(const std::vector<uint32_t> &keys) {
        TransferPlan plan;
        plan.l1_slots.resize(keys.size(), SlotLRU::NIL);
        if (keys.empty()) return plan;

        if (++epoch == 0) {
            std::fill(l1.pin.begin(), l1.pin.end(), 0);
            std::fill(l2_gtt.pin.begin(), l2_gtt.pin.end(), 0);
            std::fill(l2_ram.pin.begin(), l2_ram.pin.end(), 0);
            epoch = 1;
        }

        // Pass 1: Pin all keys already in L1, L2-GTT, or L2-RAM so no slot needed by this batch is overwritten.
        for (size_t i = 0; i < keys.size(); ++i) {
            uint32_t k = keys[i];
            Loc l = loc[k];
            if (l.tier == Tier::L1) {
                l1.pin[l.slot] = epoch;
                l1.move_to_mru(l.slot);
                plan.l1_slots[i] = l.slot;
                ++plan.l1_hits;
            } else if (l.tier == Tier::L2Gtt) {
                l2_gtt.pin[l.slot] = epoch;
            } else if (l.tier == Tier::L2Ram) {
                l2_ram.pin[l.slot] = epoch;
            }
        }

        // Pass 2: Promote L2 hits and load L3 misses into L1 victims.
        uint32_t next_stage = 0;
        for (size_t i = 0; i < keys.size(); ++i) {
            if (plan.l1_slots[i] != SlotLRU::NIL) continue;
            uint32_t k = keys[i];
            Loc src = loc[k];

            uint32_t dst_l1 = l1.pick_victim(epoch);
            l1.pin[dst_l1] = epoch;
            uint32_t ev_key = l1.key[dst_l1];
            demote_from_l1(ev_key, dst_l1, plan);

            if (src.tier == Tier::L2Gtt) {
                ++plan.l2_gtt_hits;
                // Keep src.slot pinned for this epoch so no subsequent demotion overwrites it before GPU H2D reads it.
                l2_gtt.key[src.slot] = SlotLRU::NIL;
                l2_gtt.move_to_lru(src.slot);
                plan.h2d.push_back({false, src.slot, dst_l1});
            } else if (src.tier == Tier::L2Ram) {
                ++plan.l2_ram_hits;
                uint32_t stg = next_stage++;
                l2_ram.key[src.slot] = SlotLRU::NIL;
                l2_ram.move_to_lru(src.slot);
                plan.ram_to_stg.push_back({src.slot, stg, dst_l1});
                plan.h2d.push_back({true, stg, dst_l1});
            } else {
                ++plan.l3_misses;
                uint32_t stg = next_stage++;
                plan.nvme_reads.push_back({k, dst_l1, stg});
                plan.h2d.push_back({true, stg, dst_l1});
            }

            l1.key[dst_l1] = k;
            l1.move_to_mru(dst_l1);
            loc[k] = {Tier::L1, dst_l1};
            plan.l1_slots[i] = dst_l1;
        }
        return plan;
    }

    // Admit a prefetched expert directly into L2-RAM (or L2-GTT if no L2-RAM) if not already cached.
    // Returns {tier, slot} if admitted, or {None, NIL} if already resident in L1/L2.
    Loc admit_prefetch(uint32_t k) {
        if (loc[k].tier != Tier::None) return Loc{};
        if (l2_ram.cap > 0) {
            uint32_t s = l2_ram.try_pick_victim(0);
            if (s == SlotLRU::NIL) return Loc{};
            uint32_t old = l2_ram.key[s];
            if (old != SlotLRU::NIL) loc[old] = Loc{};
            l2_ram.key[s] = k;
            l2_ram.move_to_mru(s);
            loc[k] = {Tier::L2Ram, s};
            return loc[k];
        }
        if (l2_gtt.cap > 0) {
            uint32_t s = l2_gtt.try_pick_victim(epoch);
            if (s == SlotLRU::NIL) return Loc{};
            uint32_t old = l2_gtt.key[s];
            if (old != SlotLRU::NIL) loc[old] = Loc{};
            l2_gtt.key[s] = k;
            l2_gtt.move_to_mru(s);
            loc[k] = {Tier::L2Gtt, s};
            return loc[k];
        }
        return Loc{};
    }
};

} // namespace rdna
