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

// O(1) Segmented LRU (SLRU: Probationary + Protected) over fixed slot indices [0, cap).
// Promoting a slot from probationary to protected is a pure pointer relink (0 bytes copied).
struct SegmentedSlotLRU {
    static constexpr uint32_t NIL = UINT32_MAX;
    uint32_t cap = 0, prot_cap = 0;
    uint32_t prob_head = NIL, prob_tail = NIL, prob_count = 0;
    uint32_t prot_head = NIL, prot_tail = NIL, prot_count = 0;
    std::vector<uint32_t> prev, next, key, pin;
    std::vector<uint8_t> seg; // 0 = probationary, 1 = protected

    void init(uint32_t n, uint32_t prot_pct = 70) {
        cap = n;
        prot_cap = (n * prot_pct) / 100;
        prob_head = prob_tail = prot_head = prot_tail = NIL;
        prob_count = prot_count = 0;
        prev.assign(n, NIL);
        next.assign(n, NIL);
        key.assign(n, NIL);
        pin.assign(n, 0);
        seg.assign(n, 0);
        for (uint32_t i = 0; i < n; ++i) {
            prev[i] = i ? i - 1 : NIL;
            next[i] = i + 1 < n ? i + 1 : NIL;
        }
        if (n) {
            prob_head = 0;
            prob_tail = n - 1;
            prob_count = n;
        }
    }

    void unlink(uint32_t s) {
        uint32_t &h = seg[s] ? prot_head : prob_head;
        uint32_t &t = seg[s] ? prot_tail : prob_tail;
        uint32_t &c = seg[s] ? prot_count : prob_count;
        uint32_t p = prev[s], n = next[s];
        if (p != NIL) next[p] = n;
        else h = n;
        if (n != NIL) prev[n] = p;
        else t = p;
        prev[s] = next[s] = NIL;
        --c;
    }

    void push_mru(uint32_t s, uint8_t target_seg) {
        seg[s] = target_seg;
        uint32_t &h = target_seg ? prot_head : prob_head;
        uint32_t &t = target_seg ? prot_tail : prob_tail;
        uint32_t &c = target_seg ? prot_count : prob_count;
        prev[s] = t;
        next[s] = NIL;
        if (t != NIL) next[t] = s;
        else h = s;
        t = s;
        ++c;
    }

    // Touch an existing resident slot on hit:
    // - If already in protected -> move to protected MRU.
    // - If in probationary -> promote to protected MRU (demoting oldest protected to probationary MRU if full).
    void touch_hit(uint32_t s, uint32_t epoch) {
        if (seg[s] == 1) {
            if (s != prot_tail) {
                unlink(s);
                push_mru(s, 1);
            }
            return;
        }
        if (prot_cap == 0) {
            if (s != prob_tail) {
                unlink(s);
                push_mru(s, 0);
            }
            return;
        }
        unlink(s);
        push_mru(s, 1);
        if (prot_count > prot_cap) {
            uint32_t dem = prot_head;
            while (dem != NIL && pin[dem] == epoch) dem = next[dem];
            if (dem != NIL) {
                unlink(dem);
                push_mru(dem, 0);
            }
        }
    }

    // Insert a newly loaded slot into probationary MRU.
    void insert_prob(uint32_t s) {
        unlink(s);
        push_mru(s, 0);
    }

    uint32_t pick_victim(uint32_t epoch) const {
        for (uint32_t s = prob_head; s != NIL; s = next[s]) {
            if (pin[s] != epoch) return s;
        }
        for (uint32_t s = prot_head; s != NIL; s = next[s]) {
            if (pin[s] != epoch) return s;
        }
        throw std::runtime_error("All cache slots pinned in current batch");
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
    uint32_t l1_free_count = 0;
    std::vector<Loc> loc;
    SlotLRU l1, l2_gtt, l2_ram;

    void init(uint32_t layers, uint32_t l1_cap, uint32_t l2_gtt_cap, uint32_t l2_ram_cap) {
        total_keys = layers * 256;
        epoch = 1;
        l1_free_count = l1_cap;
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
        l1_free_count = l1.cap;
        epoch = 1;
    }

    // Pick a free (clean) L1 slot whose pin != epoch, or NIL if none available.
    uint32_t try_pick_free_l1() const {
        if (l1_free_count == 0) return SlotLRU::NIL;
        for (uint32_t s = l1.head; s != SlotLRU::NIL; s = l1.next[s]) {
            if (l1.key[s] != SlotLRU::NIL) break; // Free slots are always kept at LRU head.
            if (l1.pin[s] != epoch) return s;
        }
        return SlotLRU::NIL;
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
    // When `prefer_clean_l1` is true, uses already-clean L1 slots first (zero synchronous D2H).
    // All keys in `keys` are guaranteed to be resident in L1 after executing `plan`.
    void resolve_into(const std::vector<uint32_t> &keys, TransferPlan &plan, bool prefer_clean_l1 = false) {
        plan.l1_slots.assign(keys.size(), SlotLRU::NIL);
        plan.nvme_reads.clear();
        plan.gtt_to_ram.clear();
        plan.ram_to_stg.clear();
        plan.d2h.clear();
        plan.h2d.clear();
        plan.l1_hits = plan.l2_gtt_hits = plan.l2_ram_hits = plan.l3_misses = 0;
        if (keys.empty()) return;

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

            uint32_t dst_l1 = prefer_clean_l1 ? try_pick_free_l1() : SlotLRU::NIL;
            if (dst_l1 == SlotLRU::NIL) dst_l1 = l1.pick_victim(epoch);
            l1.pin[dst_l1] = epoch;
            uint32_t ev_key = l1.key[dst_l1];
            if (ev_key == SlotLRU::NIL) {
                --l1_free_count;
            } else {
                demote_from_l1(ev_key, dst_l1, plan);
            }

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
    }

    TransferPlan resolve(const std::vector<uint32_t> &keys) {
        TransferPlan plan;
        resolve_into(keys, plan, false);
        return plan;
    }

    // Plan asynchronous background evictions from L1 -> L2-GTT (and L2-GTT -> L2-RAM)
    // to replenish `clean_target` free L1 slots while the compute queue runs the current layer.
    // Uses the current `epoch` so all L1 and L2-GTT slots touched by the current layer are skipped.
    void plan_async_evict(uint32_t clean_target, TransferPlan &evict_plan) {
        evict_plan.gtt_to_ram.clear();
        evict_plan.d2h.clear();
        if (clean_target >= l1.cap || l1_free_count >= clean_target) return;
        uint32_t need = clean_target - l1_free_count;
        for (uint32_t n = 0; n < need; ++n) {
            uint32_t victim = SlotLRU::NIL;
            for (uint32_t s = l1.head; s != SlotLRU::NIL; s = l1.next[s]) {
                if (l1.key[s] != SlotLRU::NIL && l1.pin[s] != epoch) {
                    victim = s;
                    break;
                }
            }
            if (victim == SlotLRU::NIL) break;
            l1.pin[victim] = epoch;
            uint32_t ev_key = l1.key[victim];
            demote_from_l1(ev_key, victim, evict_plan);
            l1.key[victim] = SlotLRU::NIL;
            l1.move_to_lru(victim);
            ++l1_free_count;
        }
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

// Zero-D2H Non-Inclusive 3-Tier Expert Cache Planner:
//   L1 (VRAM): clean read-only cache — evicting from L1 is a 0-byte metadata drop (ZERO PCIe D2H!).
//   L2-GTT (Host-cached Vulkan GTT): direct PCIe H2D source; experts promoted to L1 stay backed here.
//   L2-RAM (Page-aligned host RAM): exclusive of L2-GTT; absorbs cold L2-GTT victims.
//   L3 (NVMe bank*.slab via io_uring O_DIRECT): reads into bounce buffer -> copied once into L2-GTT -> H2D to L1.
struct ZeroD2HTierPlanner {
    using Tier = ExclusiveTierPlanner::Tier;
    using Loc = ExclusiveTierPlanner::Loc;

    enum class H2DSrc : uint8_t { Stage = 0, L2Gtt = 1, L2Ram = 2 };

    struct NvmeToGtt {
        uint32_t key;
        uint32_t gtt_slot; // NIL => not targeting L2-GTT
        uint32_t l1_slot;
        uint32_t stage_idx; // NIL => not targeting stage
        uint32_t ram_slot = SlotLRU::NIL; // != NIL => direct O_DIRECT NVMe -> L2-RAM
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
    struct GpuH2D {
        H2DSrc src;
        uint32_t src_slot;
        uint32_t l1_slot;
    };

    struct TransferPlan {
        std::vector<uint32_t> l1_slots;
        std::vector<RamCopy> gtt_to_ram;      // Run on CPU BEFORE nvme_reads overwrite gtt_slot
        std::vector<NvmeToGtt> nvme_reads;    // io_uring -> bounce -> l2_gtt (or stage)
        std::vector<StagePromote> ram_to_stg; // CPU memcpy L2-RAM -> stage
        std::vector<GpuH2D> h2d;              // GPU H2D ONLY (ZERO D2H!)
        uint32_t l1_hits = 0;
        uint32_t l2_gtt_hits = 0;
        uint32_t l2_ram_hits = 0;
        uint32_t l3_misses = 0;
    };

    uint32_t total_keys = 0;
    uint32_t epoch = 1;
    bool direct_ram_dma = false;
    std::vector<uint32_t> l1_slot;
    std::vector<Loc> l2_loc;
    SegmentedSlotLRU l1;
    SlotLRU l2_gtt, l2_ram;
    std::vector<uint8_t> gtt_busy, ram_busy;
    bool failed = false;

    // Plans reserve destinations eagerly. A failed batch invalidates both tiers.
    template <class Work, class Drain> void run_batch(Work work, Drain drain) {
        if (failed) throw std::runtime_error("Expert transfer recovery failed, restart required");
        try {
            work();
        } catch (...) {
            failed = true;
            drain();
            reset();
            failed = false;
            throw;
        }
    }

    void init(uint32_t layers, uint32_t l1_cap, uint32_t l2_gtt_cap, uint32_t l2_ram_cap,
              bool direct_ram = false) {
        total_keys = layers * 256;
        epoch = 1;
        direct_ram_dma = direct_ram;
        l1_slot.assign(total_keys, SlotLRU::NIL);
        l2_loc.assign(total_keys, Loc{});
        l1.init(l1_cap, 70);
        l2_gtt.init(l2_gtt_cap);
        l2_ram.init(l2_ram_cap);
        gtt_busy.assign(l2_gtt_cap, 0);
        ram_busy.assign(l2_ram_cap, 0);
    }

    void reset() {
        std::fill(l1_slot.begin(), l1_slot.end(), SlotLRU::NIL);
        std::fill(l2_loc.begin(), l2_loc.end(), Loc{});
        l1.init(l1.cap, 70);
        l2_gtt.init(l2_gtt.cap);
        l2_ram.init(l2_ram.cap);
        std::fill(gtt_busy.begin(), gtt_busy.end(), 0);
        std::fill(ram_busy.begin(), ram_busy.end(), 0);
        epoch = 1;
    }

    // Between batches only. The temporary tail shares storage with decode history.
    void resize_l1(uint32_t slots) {
        if (slots == l1.cap) return;
        for (uint32_t s = slots; s < l1.cap; ++s) {
            if (l1.key[s] != SlotLRU::NIL) l1_slot[l1.key[s]] = SlotLRU::NIL;
            l1.unlink(s);
        }
        l1.prev.resize(slots, SlotLRU::NIL);
        l1.next.resize(slots, SlotLRU::NIL);
        l1.key.resize(slots, SlotLRU::NIL);
        l1.pin.resize(slots, 0);
        l1.seg.resize(slots, 0);
        for (uint32_t s = l1.cap; s < slots; ++s) l1.push_mru(s, 0);
        l1.cap = slots;
        l1.prot_cap = slots * 70 / 100;
        while (l1.prot_count > l1.prot_cap) l1.insert_prob(l1.prot_head);
    }

    // NVMe writes and async GTT prefetch DMAs span across resolve epochs.
    uint32_t gtt_victim() const {
        for (auto s = l2_gtt.head; s != SlotLRU::NIL; s = l2_gtt.next[s])
            if (!gtt_busy[s] && l2_gtt.pin[s] != epoch) return s;
        return SlotLRU::NIL;
    }

    uint32_t ram_victim() const {
        for (auto s = l2_ram.head; s != SlotLRU::NIL; s = l2_ram.next[s])
            if (!ram_busy[s] && l2_ram.pin[s] != epoch) return s;
        return SlotLRU::NIL;
    }

    bool needs_ram_busy(const std::vector<uint32_t> &keys) const {
        for (auto k : keys) {
            if (l1_slot[k] != SlotLRU::NIL) continue;
            Loc loc = l2_loc[k];
            if (loc.tier == Tier::L2Ram && ram_busy[loc.slot]) return true;
        }
        return false;
    }

    uint32_t allocate_gtt_slot(uint32_t k, TransferPlan &plan) {
        if (l2_gtt.cap == 0) return SlotLRU::NIL;
        uint32_t gtt_slot = gtt_victim();
        if (gtt_slot == SlotLRU::NIL) return SlotLRU::NIL;
        l2_gtt.pin[gtt_slot] = epoch;
        uint32_t old_gtt_key = l2_gtt.key[gtt_slot];
        if (old_gtt_key != SlotLRU::NIL) {
            // If old_gtt_key is hot in L1-Protected, skip cascading to L2-RAM (saves memcpy + L2-RAM capacity).
            bool in_l1_prot = (l1_slot[old_gtt_key] != SlotLRU::NIL && l1.seg[l1_slot[old_gtt_key]] == 1);
            uint32_t ram_slot = !in_l1_prot ? ram_victim() : SlotLRU::NIL;
            if (ram_slot != SlotLRU::NIL) {
                l2_ram.pin[ram_slot] = epoch;
                uint32_t old_ram_key = l2_ram.key[ram_slot];
                if (old_ram_key != SlotLRU::NIL) l2_loc[old_ram_key] = Loc{};
                l2_ram.key[ram_slot] = old_gtt_key;
                l2_ram.move_to_mru(ram_slot);
                l2_loc[old_gtt_key] = {Tier::L2Ram, ram_slot};
                plan.gtt_to_ram.push_back({gtt_slot, ram_slot});
            } else {
                l2_loc[old_gtt_key] = Loc{};
            }
        }
        l2_gtt.key[gtt_slot] = k;
        l2_gtt.move_to_mru(gtt_slot);
        l2_loc[k] = {Tier::L2Gtt, gtt_slot};
        return gtt_slot;
    }

    uint32_t allocate_ram_slot(uint32_t k) {
        if (l2_ram.cap == 0) return SlotLRU::NIL;
        uint32_t ram_slot = ram_victim();
        if (ram_slot == SlotLRU::NIL) return SlotLRU::NIL;
        l2_ram.pin[ram_slot] = epoch;
        uint32_t old_ram_key = l2_ram.key[ram_slot];
        if (old_ram_key != SlotLRU::NIL) l2_loc[old_ram_key] = Loc{};
        l2_ram.key[ram_slot] = k;
        l2_ram.move_to_mru(ram_slot);
        l2_loc[k] = {Tier::L2Ram, ram_slot};
        return ram_slot;
    }

    void resolve_into(const std::vector<uint32_t> &keys, TransferPlan &plan, bool prefill_scan = false) {
        plan.l1_slots.assign(keys.size(), SlotLRU::NIL);
        plan.gtt_to_ram.clear();
        plan.nvme_reads.clear();
        plan.ram_to_stg.clear();
        plan.h2d.clear();
        plan.l1_hits = plan.l2_gtt_hits = plan.l2_ram_hits = plan.l3_misses = 0;
        if (keys.empty()) return;

        if (++epoch == 0) {
            std::fill(l1.pin.begin(), l1.pin.end(), 0);
            std::fill(l2_gtt.pin.begin(), l2_gtt.pin.end(), 0);
            std::fill(l2_ram.pin.begin(), l2_ram.pin.end(), 0);
            epoch = 1;
        }

        // Pass 1: Pin all keys already in L1, L2-GTT, or L2-RAM.
        for (size_t i = 0; i < keys.size(); ++i) {
            uint32_t k = keys[i];
            if (l1_slot[k] != SlotLRU::NIL) {
                uint32_t s = l1_slot[k];
                l1.pin[s] = epoch;
                l1.touch_hit(s, epoch);
                plan.l1_slots[i] = s;
                ++plan.l1_hits;
            } else {
                Loc l2 = l2_loc[k];
                if (l2.tier == Tier::L2Gtt) l2_gtt.pin[l2.slot] = epoch;
                else if (l2.tier == Tier::L2Ram) l2_ram.pin[l2.slot] = epoch;
            }
        }

        // A wide prefill scans more experts than fit in cache. Keep a share of
        // each layer in VRAM, leaving room for one full layer of streaming jobs.
        const uint32_t keep = prefill_scan && l1.cap > 256
            ? std::min(l1.prot_cap, l1.cap - 256) / (total_keys / 256) : 0;
        // Pass 2: Promote L2 hits and load L3 misses into L1 victims (ZERO D2H!).
        uint32_t next_stage = 0;
        for (size_t i = 0; i < keys.size(); ++i) {
            if (plan.l1_slots[i] != SlotLRU::NIL) continue;
            uint32_t k = keys[i];
            Loc src = l2_loc[k];
            const bool protect = i < keep && l1.prot_count < l1.prot_cap && src.tier == Tier::None;

            uint32_t dst_l1 = l1.pick_victim(epoch);
            l1.pin[dst_l1] = epoch;
            uint32_t ev_key = l1.key[dst_l1];
            if (ev_key != SlotLRU::NIL) {
                l1_slot[ev_key] = SlotLRU::NIL; // Clean drop: ZERO D2H!
                // Refresh evicted L1 expert in L2 so recently-hot experts stay in L2 instead of L1-resident duplicates.
                Loc ev_l2 = l2_loc[ev_key];
                if (ev_l2.tier == Tier::L2Gtt) l2_gtt.move_to_mru(ev_l2.slot);
                else if (ev_l2.tier == Tier::L2Ram) l2_ram.move_to_mru(ev_l2.slot);
            }

            if (src.tier == Tier::L2Gtt) {
                ++plan.l2_gtt_hits;
                plan.h2d.push_back({H2DSrc::L2Gtt, src.slot, dst_l1});
            } else if (src.tier == Tier::L2Ram) {
                ++plan.l2_ram_hits;
                if (direct_ram_dma) {
                    plan.h2d.push_back({H2DSrc::L2Ram, src.slot, dst_l1});
                } else {
                    uint32_t stg = next_stage++;
                    plan.ram_to_stg.push_back({src.slot, stg, dst_l1});
                    plan.h2d.push_back({H2DSrc::Stage, stg, dst_l1});
                }
            } else {
                ++plan.l3_misses;
                // When direct_ram_dma is active, stream NVMe directly into L2-RAM (zero bounce, zero gtt_to_ram)
                // once any empty L2-GTT slots are filled.
                bool has_empty_gtt = (l2_gtt.cap > 0 && l2_gtt.head != SlotLRU::NIL &&
                                      l2_gtt.key[l2_gtt.head] == SlotLRU::NIL && l2_gtt.pin[l2_gtt.head] != epoch);
                if (direct_ram_dma && l2_ram.cap > 0 && !has_empty_gtt) {
                    uint32_t ram_slot = allocate_ram_slot(k);
                    if (ram_slot != SlotLRU::NIL) {
                        plan.nvme_reads.push_back({k, SlotLRU::NIL, dst_l1, SlotLRU::NIL, ram_slot});
                        plan.h2d.push_back({H2DSrc::L2Ram, ram_slot, dst_l1});
                    } else {
                        uint32_t stg = next_stage++;
                        plan.nvme_reads.push_back({k, SlotLRU::NIL, dst_l1, stg, SlotLRU::NIL});
                        plan.h2d.push_back({H2DSrc::Stage, stg, dst_l1});
                    }
                } else {
                    // Bypass a full host cache during a scan. Replacing the oldest
                    // entries here evicts the next layer before it can reuse them.
                    const bool ram_space = l2_ram.cap && l2_ram.key[l2_ram.head] == SlotLRU::NIL;
                    const bool bypass = protect || (prefill_scan && !has_empty_gtt && !ram_space);
                    uint32_t gtt_slot = bypass ? SlotLRU::NIL : allocate_gtt_slot(k, plan);
                    if (gtt_slot != SlotLRU::NIL) {
                        plan.nvme_reads.push_back({k, gtt_slot, dst_l1, SlotLRU::NIL, SlotLRU::NIL});
                        plan.h2d.push_back({H2DSrc::L2Gtt, gtt_slot, dst_l1});
                    } else if (direct_ram_dma && l2_ram.cap > 0) {
                        uint32_t ram_slot = allocate_ram_slot(k);
                        if (ram_slot != SlotLRU::NIL) {
                            plan.nvme_reads.push_back({k, SlotLRU::NIL, dst_l1, SlotLRU::NIL, ram_slot});
                            plan.h2d.push_back({H2DSrc::L2Ram, ram_slot, dst_l1});
                        } else {
                            uint32_t stg = next_stage++;
                            plan.nvme_reads.push_back({k, SlotLRU::NIL, dst_l1, stg, SlotLRU::NIL});
                            plan.h2d.push_back({H2DSrc::Stage, stg, dst_l1});
                        }
                    } else {
                        uint32_t stg = next_stage++;
                        plan.nvme_reads.push_back({k, SlotLRU::NIL, dst_l1, stg, SlotLRU::NIL});
                        plan.h2d.push_back({H2DSrc::Stage, stg, dst_l1});
                    }
                }
            }

            l1.key[dst_l1] = k;
            l1.insert_prob(dst_l1);
            if (protect) l1.touch_hit(dst_l1, epoch);
            l1_slot[k] = dst_l1;
            plan.l1_slots[i] = dst_l1;
        }
    }

    struct PrePromoteL1 {
        H2DSrc src;
        uint32_t src_slot; // gtt_slot or ram_slot
        uint32_t l1_slot;
    };

    static constexpr uint32_t verify_uploads = 14, verify_ram_uploads = 6;

    // Keys are in prediction order. Protect every hit before picking any victim.
    void plan_uploads(const std::vector<uint32_t> &keys, bool scalar, std::vector<PrePromoteL1> &out) {
        out.clear();
        for (auto k : keys)
            if (l1_slot[k] != SlotLRU::NIL) l1.pin[l1_slot[k]] = epoch;

        auto promote = [&](Tier source, uint32_t budget) {
            for (auto k : keys) {
                if (!budget) break;
                if (l2_loc[k].tier != source) continue;
                PrePromoteL1 upload;
                if (pre_promote_l1(k, upload)) {
                    out.push_back(upload);
                    --budget;
                }
            }
        };
        if (scalar) {
            promote(Tier::L2Gtt, 8);
            promote(Tier::L2Ram, 8 - out.size());
            return;
        }
        promote(Tier::L2Gtt, verify_uploads);
        promote(Tier::L2Ram, std::min<uint32_t>(verify_ram_uploads, verify_uploads - out.size()));
    }

    // Only idle probationary slots may receive speculative DMA.
    bool pre_promote_l1(uint32_t k, PrePromoteL1 &out) {
        if (l1_slot[k] != SlotLRU::NIL) return false; // Already in L1!
        Loc src = l2_loc[k];
        if (src.tier != Tier::L2Gtt && src.tier != Tier::L2Ram) return false;
        if (src.tier == Tier::L2Ram && ram_busy[src.slot]) return false;
        uint32_t dst_l1 = l1.prob_head;
        while (dst_l1 != SlotLRU::NIL && l1.pin[dst_l1] == epoch) dst_l1 = l1.next[dst_l1];
        if (dst_l1 == SlotLRU::NIL) return false;
        // L+2 may admit another disk read before CopyPool stages this source;
        // next layer's demand plan may also run while GTT DMA is still in flight.
        if (src.tier == Tier::L2Ram) l2_ram.pin[src.slot] = epoch;
        else gtt_busy[src.slot] = 1;
        l1.pin[dst_l1] = epoch;
        uint32_t ev_key = l1.key[dst_l1];
        if (ev_key != SlotLRU::NIL) {
            l1_slot[ev_key] = SlotLRU::NIL;
            Loc ev_l2 = l2_loc[ev_key];
            if (ev_l2.tier == Tier::L2Gtt) l2_gtt.move_to_mru(ev_l2.slot);
            else if (ev_l2.tier == Tier::L2Ram) l2_ram.move_to_mru(ev_l2.slot);
        }
        l1.key[dst_l1] = k;
        l1.insert_prob(dst_l1);
        l1_slot[k] = dst_l1;
        out = {src.tier == Tier::L2Gtt ? H2DSrc::L2Gtt : H2DSrc::L2Ram, src.slot, dst_l1};
        return true;
    }

    Loc admit_prefetch(uint32_t k) {
        if (l1_slot[k] != SlotLRU::NIL || l2_loc[k].tier != Tier::None) return Loc{};
        if (l2_ram.cap > 0) {
            uint32_t s = ram_victim();
            if (s == SlotLRU::NIL) return Loc{};
            ram_busy[s] = 1;
            uint32_t old = l2_ram.key[s];
            if (old != SlotLRU::NIL) l2_loc[old] = Loc{};
            l2_ram.key[s] = k;
            l2_ram.move_to_mru(s);
            l2_loc[k] = {Tier::L2Ram, s};
            return l2_loc[k];
        }
        return Loc{};
    }
};

} // namespace rdna
