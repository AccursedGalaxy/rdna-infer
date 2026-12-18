# Architecture

`rdna-infer` is a ~10K-line C++20 and GLSL Vulkan inference engine built for one concrete problem: running 35B to 122B Mixture-of-Experts coding models at 16K to 256K context on a single 16 GB AMD GPU and 32 GB of system RAM, with no ROCm stack and no kernel boot tweaks.

On an RX 6800 XT (16 GB VRAM) with 32 GB DDR4, this design reaches **97–103 tok/s** on 35B MoEs at 16K context (~3.3x faster than `llama.cpp` Vulkan) and **22.6–30.3 tok/s** on `Qwen3.5-122B-A10B` (~2x faster than `llama.cpp` Vulkan `moe-cache`), while keeping at least 2,048 MiB of device-wide VRAM free.

---

## 1. The Bottleneck with Large MoEs on Consumer Hardware

A 122B active-10B MoE (`Qwen3.5-122B-A10B` at `IQ2_XXS`) has 48 layers and 256 routed experts per layer, totaling **30.09 GiB** of expert weights. A 16 GB GPU cannot hold the model in VRAM, and stock Linux caps AMDGPU GTT at 15.62 GiB on a 32 GB host.

Two standard approaches leave most of the hardware idle:
- **Static whole-layer offload (`-ncmoe`):** keeps entire layers on CPU, turning decode into a DDR4-bound CPU matvec (~4.6 tok/s on 122B).
- **Naive GPU expert caching:** duplicates VRAM experts in host RAM (wasting half the host memory pool), stalls on demand misses, and copies evicted weights back over PCIe (D2H) even though read-only weights already exist on disk.

`rdna-infer` replaces both with an exclusive, zero-D2H memory hierarchy driven by lookahead routing hints and hand-tuned Vulkan compute shaders.

```mermaid
flowchart LR
    GGUF["GGUF Weights"] -->|offline pack_slab.py| Slabs["4 KiB-Aligned Slabs\n(bank0..bankN.slab)"]

    subgraph Host["Host Memory & Storage"]
        L3["L3 NVMe Slabs\n(io_uring O_DIRECT / 4-thread pread)"]
        L2["L2 Host RAM Pool\n(4-thread AVX2 CopyPool)"]
        GTT["HOST_CACHED GTT\n(Zero-Copy Staging)"]
        KV["Host-Resident KV\n& Prefix Cache"]
        L3 -->|"L+2 Prefetch (ping-pong)"| L2
        L2 -->|"AVX2 stream_copy_4k"| GTT
    end

    subgraph GPU["AMD GPU (Mesa RADV Vulkan 1.3)"]
        L1["L1 VRAM SLRU Cache\n(70% Protected / 30% Probationary)"]
        DMA["QF 1 Async Transfer Queue"]
        Compute["QF 1 Compute Queue\n(GDN / QSA / Dense / MoE)"]
        Prefetch["Side-Effect-Free Router\n(L+1 & L+2 Hints)"]
        GTT -->|"L+1 Pre-DMA (27 GB/s PCIe 4)"| DMA
        DMA --> L1
        L1 --> Compute
        KV -->|"Sparse Gather / Tiled Expand"| Compute
        Compute --> Prefetch
    end
```

---

## 2. Offline GPU-Native Weight Packing

Runtime startup skips GGUF parsing and tensor repacking. [tools/pack_slab.py](../tools/pack_slab.py) runs once per model and writes:
- `manifest.json` and `tokenizer.bin`
- Dense, embedding, output, and optional n-gram lookup slabs
- Per-layer routed expert slabs (`bank0.slab` .. `bank47.slab`)

Each routed expert packs its `gate` and `up` matrices together with `down` into a single 4 KiB-aligned slot laid out in Wave32-coalesced stripes. That alignment lets the engine stream cold experts straight from NVMe (`O_DIRECT`) or `HOST_CACHED` GTT without runtime swizzling or extra copies. Cold startup drops to **2.5–8 s** depending on model size and OS page cache state.

---

## 3. Three-Tier Memory Hierarchy (Zero-D2H SLRU)

The engine picks its residency mode automatically from the model size, available VRAM (minus `--vram-reserve-mb`), and host GTT capacity:

1. **Direct `HOST_CACHED` GTT streaming (35B `IQ3_XXS`):** When all expert banks fit inside host GTT, banks live in `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` memory and stream directly over PCIe on cache misses (~33 us submit overhead per chunk).
2. **VRAM-pinned overflow (35B `IQ4_XS`):** `Swift-IQ4_XS` banks are 16.25 GiB, slightly above stock Linux's 15.62 GiB GTT cap on 32 GB RAM. The engine automatically pins the overflow layers in VRAM so the remaining banks fit in GTT with zero kernel boot parameters.
3. **Exclusive 3-Tier Zero-D2H SLRU (122B `IQ2_XXS`):** When banks exceed GTT + VRAM (30.09 GiB on 122B), [src/tiered_cache.hpp](../src/tiered_cache.hpp) switches to an exclusive three-tier hierarchy:
   - **L1 (VRAM):** O(1) Segmented LRU split 70% protected / 30% probationary. Promoting a slot is a pure pointer relink.
   - **L2 (Host RAM + GTT):** Holds experts not currently in L1, fed by a persistent 4-thread AVX2 `CopyPool` (`stream_copy_4k`) to saturate DDR4 bandwidth.
   - **L3 (NVMe):** Read-only backing slabs accessed asynchronously via `io_uring` ([src/io_uring_reader.hpp](../src/io_uring_reader.hpp)), with a persistent 4-thread `pread` fallback when `io_uring` is unavailable.

**Why Zero-D2H matters:** Weights are immutable. When L1 evicts an expert, the engine never copies it back across PCIe to host RAM (`d2h=0`). Either a copy still sits on NVMe (L3) or L2 already tracks it. Every byte of PCIe bandwidth goes toward incoming experts.

---

## 4. Dual-Horizon Zero-Weight Speculative Prefetch

Demand-fetching an expert after layer `L`'s router finishes leaves the GPU stalled waiting on PCIe (L2) or NVMe (L3). Training an auxiliary predictor adds weights and per-model tuning.

Instead, `rdna-infer` exploits residual-stream smoothness directly using the model's own weights. While layer `L` executes, a side-effect-free router pass (`router` op 2) evaluates:

```text
norm(residual_L, blk.(L+k).post_attention_norm) -> blk.(L+k).ffn_gate_inp
```

for two lookahead horizons ([src/route_prefetch.hpp](../src/route_prefetch.hpp)):
- **Horizon `L+1` (79.5–81.4% top-8 recall):** Drives async `L2 -> L1` PCIe pre-DMA on the second `QF 1` queue while layer `L` finishes computing. On `Qwen3.5-122B`, **99.2%** of PCIe transfer time hides behind compute, raising decode L1 hit rate from **75.9% to 88.1–89.0%**.
- **Horizon `L+2` (71.7–73.8% top-8 recall):** Drives ping-pong `io_uring` reads (`L3 NVMe -> L2 RAM`) two layers ahead, giving SSD I/O a two-layer overlap window. At 16K context, **98.2%** of NVMe wait hides behind compute, raising combined `L1+L2` hit rate from **95.0% to 98.2%**.

On the 3-turn 122B coding benchmark, dual-horizon prefetch cut CPU-side decode stall time by **64.8%** (`12.66 s -> 4.46 s`) and boosted cold Turn-1 decode by **+37.3%** (`14.43 -> 19.81 tok/s`) with zero change to router outputs or model logits.

---

## 5. Host-Resident KV & Expanded-KV Slot Borrowing

Long-context KV caches quickly crowd out expert cache slots on a 16 GB GPU. `rdna-infer` keeps KV history in host RAM and adapts per architecture:
- **Sparse attention (`qwen4exp`):** Only the top-K selected rows per step are gathered into GPU memory, freeing ~1.8 GiB of VRAM at 256K context and keeping decode at **91–94 tok/s at 128K**.
- **Dense GQA (`qwen35moe`):** Prefill tiles dense attention in 4,096-row blocks sharing softmax probabilities across lanes. During decode, expanded KV is cached in VRAM when it fits (cutting single-step KV expansion from `51.78 ms` to `0.04 ms`).
- **Expanded-KV borrowing during 122K prefill:** During long-context prefill on 122B (`--ctx 147456`), the engine temporarily borrows **905 expert cache slots** from the expanded-KV VRAM buffer, cutting disk misses across a 122K coding prompt from `361,843` to `268,605` and speeding cold prefill from `943.6 s` to `874.2 s` (`139.4 tok/s`). Before decode begins, those borrowed slots are released and attention history is rebuilt cleanly.

---

## 6. Adaptive-K Exact N-Gram Self-Speculation

Coding workflows repeat identifiers, file paths, signatures, and edited blocks constantly. [src/ngram_draft.hpp](../src/ngram_draft.hpp) maintains an incremental open-addressed suffix table over 3- to 8-grams in the prompt and generated history (zero extra weights) and proposes up to `K` draft tokens (`--spec-max-k 8`, adaptive with noisy-match gating and cooldown).

[src/spec_decode.hpp](../src/spec_decode.hpp) verifies the batch in one pass:
- **Single-pass batched dense tiles** (`q5_accumulate.glsl`, `q8_accumulate.glsl`, `dense.comp`) and **grouped unique-expert MoE** (`verify_routed`) amortize weight reads across the draft rows.
- **Zero-extra-pass GDN/QSA rollback:** Checkpoints recurrent and convolution states (`rec_ckpt`, `conv_ckpt`) and replays only accepted steps (`0.45–0.7 ms/step`), never re-running a forward pass on rejection.
- **Lossless parity:** Greedy output is byte-for-byte identical to `--no-spec` (`cmp`-verified across multi-turn 122B runs and 10/10 `test_prefill --verify` cases covering 0, partial, and full acceptance).

Measured code-edit decode speedups:
- `Swift-IQ4_XS` (35B): `89.8 -> 170.5 tok/s` (peak 9-row verify `229.6 tok/s`)
- `Ornith-1.5-35B` (`Q4_K_M`): `97.6 -> 130.4 tok/s`
- `Qwen3.5-122B` (`IQ2_XXS`): `23.6 -> 30.3 tok/s`

---

## 7. ACO-Verified Vulkan Compute Shaders

Every compute kernel in [shaders/](../shaders/) is written directly in GLSL, compiled to SPIR-V with `glslc --target-env=vulkan1.2 -Werror`, validated with `spirv-val`, and checked against Mesa RADV ACO disassembly (`RADV_DEBUG=shaders,shaderstats`):

| Kernel | Role | Key Optimization |
| --- | --- | --- |
| `mmq.comp`, `mmq64.comp` | Dense prefill GEMM | `v_dot4_i32_i8` tiled matmul with LDS staging |
| `moe_gu.comp`, `moe.comp`, `moe_tile.glsl` | Grouped MoE prefill | 2 rows/thread sharing `X` LDS loads, hoisted block scales |
| `routed.comp` | Decode & verify MoE | Direct Wave32-coalesced quantized matvec (`IQ2_XXS`..`Q6_K`) |
| `gdn_prepare.comp`, `gdn_apply.comp` | Gated DeltaNet recurrence | Folded WY-form chunk recurrence |
| `qsa.comp` | Sparse & dense GQA | 64-partition split-K dense GQA; shared history reads for draft verify |
| `router.comp`, `group.comp` | Routing & slot lookup | Side-effect-free lookahead op + uniform workgroup guards |

Every merged kernel and model path meets four hard gates:
1. `VK_LAYER_KHRONOS_validation`: `val_errors=0`, `non_finite=0`
2. Mesa RADV ACO stats: `0` spilled SGPRs/VGPRs, `0` scratch bytes
3. Bit-exact greedy parity (`0` ULP diff) against pinned references
4. Device-wide free VRAM floor `>= 2,048 MiB` at all times
