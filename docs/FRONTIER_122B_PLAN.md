# Plan: Frontier 122B MoE on 16 GB VRAM + 32 GB RAM (`Qwen3.5-122B-A10B`)

> **Status:** Phases A–E are implemented and verified on `main`. See [ARCHITECTURE.md](ARCHITECTURE.md) for the shipped design and [BENCHMARKS.md](BENCHMARKS.md) for measured 4K, 16K, 122K, and Terminal-Bench 2.1 results.

## 1. Objective & Headline Targets

Run **`Qwen3.5-122B-A10B`** (`qwen35moe`, 122B total / 10B active) at **30–40 tok/s** (`IQ2` / mixed `IQ2+IQ1_M`) and **20–30 tok/s** (`IQ3`) on a single 16 GB AMD Radeon RX 6800 XT + 32 GB DDR4 + PCIe 4.0 NVMe host — with zero kernel boot tweaks, `>= 2,048 MiB` free VRAM, `val_errors=0`, `0` ACO spills/scratch, and exact verification against the quantized reference.

This same 3-tier memory engine (exclusive VRAM L1 -> Host RAM L2 -> NVMe L3 `io_uring`) is also the exact foundation required for **DeepSeek-V4-Flash (284B)** and **DeepSeek-V4.1-Flash (552B + 196B Engram)**.

### Go / No-Go Targets (Warm Single-User Decode)

| Metric | Target (`Qwen3.5-122B IQ2`) | Target (`Qwen3.5-122B IQ3`) |
| --- | ---: | ---: |
| Routed expert bank size | ~29.9 GB (28.99 GB mixed `IQ2+IQ1_M`) | ~44.4 GB |
| L1 VRAM hit rate (~11 GB exclusive) | `>= 70%` | `>= 70%` |
| L1 + L2 combined hit rate (~29 GB exclusive) | `>= 98%` | `>= 92%` |
| NVMe reads / token | `< 25 MB` | `< 110 MB` |
| PCIe transfers / token | `< 300 MB` | `< 400 MB` |
| GPU compute + runtime / token | `<= 20 ms` | `<= 20 ms` |
| **End-to-end decode throughput** | **30–40 tok/s** | **20–30 tok/s** |

---

## 2. Architecture & Bandwidth Math (`qwen35moe` 35B vs 122B)

`rdna-infer` already runs `qwen35moe` at 35B (`Ornith-1.5-35B-Q4_K_M`: 95.0 tok/s decode, 1,286.6 tok/s 4K prefill, `val_errors=0`, `0` ACO spills). Scaling to 122B uses the exact same layer graph (`3 GDN + 1 dense gated GQA` repeating, 1-stream residual, `silu`-gated GDN norm, routed top-8 + 1 gated shared expert) with larger dimensions:

| Parameter | `qwen35moe` 35B (current) | `Qwen3.5-122B-A10B` | Engine / Shader Impact |
| --- | ---: | ---: | --- |
| `block_count` (decode layers) | 40 | **48** | Bump `banks[42]` -> `banks[64]` in `router.comp`, `group.comp`, `vk_engine.cpp` |
| `embedding_length` (`embd`) | 2048 | **3072** | Parameterize `embd` in `norm.comp`, `block.comp`, `routed.comp`, `moe_tile.glsl`, `vk_engine.cpp` |
| `expert_feed_forward_length` | 512 | **1024** | Parameterize `rows`/`blocks` in `routed.comp`, `moe_tile.glsl`, `vk_engine.cpp` |
| `expert_shared_feed_forward_length` | 512 | **1024** | Parameterize shared FFN dispatches in `vk_engine.cpp` |
| `expert_count` / `used` | 256 / 8 | **256 / 8** | Unchanged |
| `attention.head_count` / `kv` | 16 / 2 | **32 / 2** | Parameterize `n_head` in `qsa.comp` (`tiles_at`, dispatch counts, head strides) |
| `attention.key_length` / `value_length` | 256 / 256 | **256 / 256** | Unchanged |
| `ssm.time_step_rank` / `inner_size` | 32 / 4096 | **64 / 8192** | Parameterize GDN `n_v_heads`, `conv_dim`, `recurrent` state size in `block.comp`, `norm.comp`, `gdn_*.comp`, `vk_engine.cpp` |
| Routed params / expert | 3.15M | **9.44M** | `max_expert_stride` up to ~4 MiB (`IQ2` = 2.43 MB, `IQ3` = 3.61 MB) |
| Active routed weights / token | ~120–180 MB | **934 MB (`IQ2`) / 1,387 MB (`IQ3`)** | Drives exclusive L1+L2 cache design |

### Hardware Ceilings (Per Token Budget)
- **GDDR6 (512 GB/s):** 17.1 GB @ 30 tok/s, 12.8 GB @ 40 tok/s.
- **PCIe 4.0 x16 (27.3 GB/s measured):** 910 MB @ 30 tok/s, 683 MB @ 40 tok/s.
- **DDR4 (40 GB/s):** 1,333 MB @ 30 tok/s, 1,000 MB @ 40 tok/s.
- **NVMe Gen4 (~6 GB/s effective):** 200 MB @ 30 tok/s, 150 MB @ 40 tok/s.

At `IQ2`, `Qwen3.5-122B`'s **entire routed expert bank is 29.90 GB**. Making L1 VRAM (~11 GB) and L2 Host RAM (~18 GB) **exclusive** (no duplicate backing copy of VRAM-resident experts in host RAM) yields **29.0 GB** of distinct resident experts (**97.0% coverage**), or **100% residency** with an 80/20 `IQ2_XXS`/`IQ1_M` sensitivity split (28.99 GB total).

---

## 3. Phased Implementation Plan

### Phase A — Trace Capture & 3-Tier Replay Kill-Switch
**Goal:** Measure real routing locality on coding workloads before writing the 3-tier streaming code.
1. Acquire `Qwen3.5-122B-A10B` GGUF (`IQ2_XXS` / `IQ2_XS` or `IQ3_XXS`) and inspect exact tensor names, shapes, and quant types against `manifest.json`.
2. Capture real expert routing traces on representative coding prompts (OpenCode / Terminal-Bench tasks).
3. Extend `replay.py` to model:
   - Exclusive L1 VRAM + L2 RAM + L3 NVMe LRU caches.
   - Prefetch precision/recall overhead (wasted bytes).
   - Speculative draft union-of-experts cost `U(N)`.
4. **Gate:** Confirm `>= 70%` L1 VRAM hit rate and `>= 98%` L1+L2 combined hit rate (`IQ2`), `< 25 MB/tok` SSD reads.

### Phase B — Dimension-Parameterized `qwen35moe` Engine & Kernels
**Goal:** Remove remaining `2048`/`512`/`40`/`16`/`32` dimension assumptions so `rdna-infer` runs any `qwen35moe` size cleanly without regressing 35B models.
1. **Descriptor & bank limits:** Bump `banks[42]` -> `banks[64]` in `shaders/router.comp`, `shaders/group.comp`, `probes/vk_compute.hpp`, and `src/vk_engine.cpp` (`layers <= 64`).
2. **Router & MoE kernels (`shaders/routed.comp`, `shaders/moe_tile.glsl`, `shaders/block.comp`):**
   - Pass `embd` (`p.b` or specialization constant) and `ffn_exp` instead of hardcoded `2048` / `512` / `8` / `2` blocks.
   - Verify `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_M`, `IQ3_XXS`, `IQ3_S`, `Q4_K`, `Q6_K`, `IQ4_XS` all work at `embd=3072, ffn_exp=1024` with `0` ACO spills/scratch.
3. **GDN & Attention kernels (`shaders/norm.comp`, `shaders/block.comp`, `shaders/qsa.comp`, `shaders/gdn_*.comp`):**
   - Parameterize `embd` (3072 = `6 * 512` in `norm.comp`), `n_head` (32 in `qsa.comp` + `tiles_at` stride), `ssm_dt_rank` (64), `ssm_inner` (8192), `conv_dim` (`2 * n_k_heads * head_k_dim + inner_size`).
4. **Packer (`tools/pack_slab.py`):**
   - Parameterize expert shapes `(embd, ffn_exp)` / `(ffn_exp, embd)` and `embd * 2` BF16 embedding row bytes from GGUF metadata.
   - Support `IQ1_M`, `IQ2_*`, `IQ3_*`, `IQ4_XS`, `Q4_K`, `Q6_K` routed experts.
5. **Gate:** Zero regression on `Swift-IQ4_XS` (`qwen4exp`) and `Ornith-1.5-35B` (`qwen35moe`) — `792/792` C++ tests, `val_errors=0`, `0` ACO spills.

### Phase C — Exclusive 3-Tier Expert Hierarchy (VRAM L1 -> RAM L2 -> NVMe L3)
**Goal:** Break the 15.62 GiB GTT cap and 32 GB RAM wall by eliminating duplicate copies and streaming cold experts directly from NVMe.
1. **Exclusive L1/L2 cache manager:**
   - Stop mapping full `bank*.slab` files into GTT when total banks exceed GTT budget.
   - Instead, allocate a fixed **L2 Host RAM GTT pool** (~14–15 GiB within stock Linux GTT, plus optional pinned host staging for NVMe DMA) managed as an **exclusive LRU** of expert slots across all layers (no expert resides in both L1 VRAM and L2 RAM simultaneously).
   - On L1 miss:
     - **L2 hit:** DMA directly from L2 GTT slot -> L1 VRAM slot (27.3 GB/s), demote evicted L1 expert -> L2 (or drop clean copy if already backed on L3).
     - **L3 miss (NVMe):** Read expert from `bank<L>.slab` via `io_uring` (`O_DIRECT`, 4 KiB-aligned registered buffers in L2/staging) -> DMA straight into L1 VRAM.
2. **Mixed-precision packing (`IQ2_XXS` + `IQ1_M` sensitivity split):**
   - Allow per-expert or per-layer mixed precision in `bank*.slab` (padded to 4 KiB slot boundary) so an 80/20 `IQ2_XXS`/`IQ1_M` 122B pack fits in **28.99 GB** — near-100% L1+L2 residency on 32 GB RAM.
3. **Gate:** `Qwen3.5-122B-A10B` loads cleanly on 16 GB VRAM + 32 GB RAM with `>= 2,048 MiB` free VRAM, `val_errors=0`, and passes exact greedy parity against reference logits.

### Phase D — Novel Latency-Hiding & Bandwidth-Breaking Techniques
Implement and A/B benchmark in strict priority order (each must beat the baseline on real coding traces without hurting accuracy):

1. **Cross-Layer Lookahead Prefetch (`L+1..L+4`) + Priority `io_uring` (P0):**
   - Lightweight linear/MLP predictor from layer `L` residual to top-k expert probabilities for layers `L+1..L+4`.
   - Separate **demand** and **speculative** `io_uring` queues; admit speculative NVMe reads only when predicted probability exceeds a precision threshold (`>= 80%` precision so wasted SSD bandwidth never saturates the 6 GB/s bus).
   - Buys 4–5 ms of lead time per layer to overlap 0.4–1.1 ms NVMe reads with GPU compute.
2. **Coding-Agent Routing-Trajectory Replay (P0/P1):**
   - Alongside `PrefixCache`, record the exact selected expert IDs (`384 B/tok` = 6.3 MB per 16K prompt).
   - On subsequent coding turns after a file edit, match unchanged token spans and replay prior expert IDs as prefetch hints dozens of layers ahead — zero quality change, exact router execution.
3. **Split-Matrix Expert Scheduling (P1):**
   - Separate `gate+up` and `down` transfers/residency: begin computing `gate+up` on GPU while `down` finishes streaming (hides ~1/3 of expert transfer latency behind compute).
4. **Cache-Aware Speculative Decoding (P1 — Exact Verifier):**
   - Avoid naive fixed `K=8..16` drafting (which triggers `U(N)` distinct experts and can worsen SSD traffic by ~2–3×).
   - Instead, use a tiny draft (or native MTP) + router predictor to estimate the **union of cold expert bytes**, dynamically choosing `K` (`2..5`) to maximize **accepted tokens per cold MB**.
   - Preload the predicted union while drafting; apply sticky routing *only* to the draft model while keeping target verification 100% exact.
5. **Bounded Sticky Routing (P2 — Strict Quality Gate):**
   - Only if needed for `IQ3` / larger models: softly penalize cold NVMe experts (`score - lambda * load_ms`) strictly on near-tie router logits (`1–3%` substitution cap). Reject immediately if Terminal-Bench / coding accuracy drops.

### Phase E — Verification & Headline Benchmarks
Every run uses `./scripts/safe_gpu_run.sh` (`val_errors=0` with `--validate`, then timed without `--validate` and without CPU quota):
1. **Correctness:** `val_errors=0`, `non_finite=0`, `0` ACO SGPR/VGPR spills, `0` scratch bytes, greedy parity check vs `llama.cpp` reference.
2. **Deep context:** 4K, 16K, and 128K needle-in-a-haystack + prefill/decode tok/s.
3. **Real agentic coding:** Head-to-head OpenCode + Terminal-Bench 2.1 comparison (`Qwen3.5-122B` on `rdna-infer` vs `llama.cpp` on the same 16 GB VRAM + 32 GB RAM host).

---

## 4. Path to DeepSeek-V4-Flash (284B) & V4.1-Flash (552B + 196B Engram)

Once Phases A–D are proven on `Qwen3.5-122B-A10B`:
- **DeepSeek-V4-Flash (`IQ2`, 71.4 GB bank):** Reuses the exact 3-tier engine + lookahead prefetch (targets ~16–23 tok/s on 32 GB RAM, or **~24+ tok/s** with zero SSD traffic after upgrading to 80 GB RAM via 2×32 GB DDR4 UDIMM).
- **DeepSeek-V4.1-Flash (`IQ1_M`, 119 GB MoE + 111 GB Engram):** Streams the 196B Engram table directly from NVMe (reusing `rdna-infer`'s `PromptSlab` + `posix_fadvise` pattern) while keeping the MoE backbone in the 3-tier hierarchy (targets **~21+ tok/s** with 128 GB RAM).
