# Native Vision Architecture (`qwen35moe` & `qwen4exp`)

This document specifies native multimodal image understanding for `rdna-infer`, starting with the Qwen3.5 (`qwen35moe`) and Qwen4 (`qwen4exp`) vision encoder (`qwen3vl_merger`) and 3D interleaved M-RoPE (`IMROPE`).

## Design Goals

1. **Zero permanent VRAM tax:** Keep `vision.slab` in host-visible `HOST_CACHED` GTT (or stream per-layer through a small ping-pong VRAM staging ring overlapped on `QF 1`'s async transfer queue) so text-only turns keep 100% of L1 MoE expert cache slots and maintain `>= 2,048 MiB` free VRAM.
2. **Native dynamic resolution (zero tiling seams):** Preserve original aspect ratios via Qwen's `smart_resize` (`factor = patch_size * n_merge = 32`, `round-half-to-even`, bicubic resize) with OpenAI `detail: "low" | "auto" | "high"` pixel budgets.
3. **Fast ACO-verified Vulkan ViT kernels:** Dedicated Wave32 bidirectional FlashAttention-2 shader (`shaders/vit_attn.comp`) supporting `head_dim = 72` natively (avoiding the scalar/CPU fallback that hits non-power-of-two head dimensions in generic Vulkan backends), paired with tiled `F16`/`Q8_0` GEMMs and `0` ACO spills.
4. **Zero re-encoding on multi-turn chats:** Content-addressed host-RAM image embedding cache keyed by `(sha256(raw_bytes), min_pixels, max_pixels)` integrated with `PrefixCache` so follow-up turns reuse both visual embeddings and KV prefix state.
5. **Exact parity & zero text regression:** Pure-text tokens satisfy `pos_t == pos_h == pos_w == pos`, reducing `IMROPE` identically to existing 1D RoPE.

## Offline Packing (`tools/pack_slab.py --mmproj`)

`tools/pack_slab.py <mmproj.gguf> <bundle_dir> --mmproj-only [--vision-quant f16|q8_0]` writes:
- `vision.slab` — 4 KiB-aligned weight slab storing:
  - Pre-summed still-image patch conv kernel `W_patch = patch_embd_0 + patch_embd_1` (`[embd, 3 * patch * patch]`) + `patch_bias` (`F32`)
  - Learned 2D `position_embeddings` (`[n_pos_table, embd]`, `F32`)
  - Per-layer (`0..n_layer-1`): `ln1_w/b`, `qkv_w/b`, `o_w/b`, `ln2_w/b`, `ff_up_w/b`, `ff_down_w/b`, and optional DeepStack (`deepstack_norm_w/b`, `deepstack_fc1_w/b`, `deepstack_fc2_w/b`)
  - `post_ln_w/b`, `mm_0_w/b`, `mm_1_w/b`
- `vision.tsv` — tensor index (`name`, `offset`, `size`, `stride`, `type`) matching `full.tsv` format
- `manifest.json` update — adds `"vision_index": "vision.tsv"` and `"vision_params"` (`projector_type`, `n_layers`, `hidden_size`, `n_heads`, `head_dim`, `ffn_dim`, `patch_size`, `spatial_merge_size`, `image_mean`, `image_std`, `min_pixels`, `max_pixels`, `projection_dim`, `eps`, `deepstack_layers`).

## Exact Forward Math (`qwen3vl_merger`)

1. **Preprocess (`src/image.hpp`):**
   - Decode PNG/JPEG/WebP to RGB8 (`libpng`, `libjpeg`, `libwebp`).
   - `smart_resize(w, h, factor=patch*merge, min_pixels, max_pixels)` using IEEE round-half-to-even (`std::nearbyint`), `floor` above `max_pixels`, `ceil` below `min_pixels`.
   - Bicubic resize to `(W, H)` and normalize `x = (px / 255.0 - mean[c]) / std[c]`.
2. **Patch embed + 2×2 spatial order:**
   - Patch grid `pw = W / (patch * 2)`, `ph = H / (patch * 2)`, `n_pos = 4 * pw * ph`.
   - Order patches as `(ty, tx, dy, dx)` so every 4 contiguous patches form one 2×2 merge block.
   - Apply `W_patch` + `patch_bias`, then add bilinearly interpolated (`align_corners=true`) `position_embeddings` in the same `(ty, tx, dy, dx)` order.
3. **ViT blocks (`0..n_layer-1`):**
   - `LayerNorm` -> `QKV` linear + bias -> 2D Vision RoPE (`freq_base = 10000`, `n_dims = head_dim / 2`, `y` on pairs `0..head_dim/4-1`, `x` on pairs `head_dim/4..head_dim/2-1`, NeoX pairing `(i, i + head_dim/2)`) -> bidirectional MHA (`scale = 1 / sqrt(head_dim)`) -> `O` linear + bias -> residual.
   - `LayerNorm` -> `ff_up` -> `GELU_tanh` -> `ff_down` -> residual.
4. **Post-LayerNorm + 2×2 Merger:**
   - `post_ln` -> reshape `[4 * embd, n_pos / 4]` -> `mm_0` -> `GELU` -> `mm_1` -> `[llm_embd, n_vis]` (plus DeepStack concatenation if present).

## LLM Injection & 3D Interleaved M-RoPE (`IMROPE`)

- Chat template wraps each image in `<|vision_start|>` + `n_vis` copies of `<|image_pad|>` + `<|vision_end|>`.
- For image token `i` (`0 <= i < n_vis`) in a merged `(nx, ny)` grid starting at logical position `pos_0`:
  - `pos_t = pos_0`, `pos_h = pos_0 + (i / nx)`, `pos_w = pos_0 + (i % nx)`.
  - Subsequent text tokens resume at `pos_0 + max(nx, ny)`.
- In `shaders/qsa.comp` (`op == 0`), for rotary pair `j in [0, 32)` with `sections = [s0, s1, s2]` (`[11, 11, 10]`):
  - `j % 3 == 1 && j < 3 * s1` -> `pos_h`
  - `j % 3 == 2 && j < 3 * s2` -> `pos_w`
  - otherwise -> `pos_t`
- Text-only tokens have `pos_t == pos_h == pos_w`, keeping 1D text RoPE bit-identical.

## Verification Gates

1. **CPU offline checks (no GPU required):**
   - `tools/pack_slab.py --mmproj-only` synthetic round-trip + manifest schema tests (`tests/test_vision_pack.py`).
   - `test_phase4_cpu`: base64/data-URI parsing, PNG/JPEG/WebP decode, `smart_resize` parity vs Transformers/llama.cpp, M-RoPE `(t, h, w)` position layout, OpenAI `image_url` request parsing, and `PrefixCache` multimodal key reuse.
   - `glslc --target-env=vulkan1.2 -Werror` + `spirv-val --target-env vulkan1.2` on all new/modified shaders.
2. **GPU parity & performance checks (run once GPU is free):**
   - `VK_LAYER_KHRONOS_validation`: `val_errors = 0`, `non_finite = 0`.
   - Mesa RADV ACO stats: `0` spilled SGPRs/VGPRs, `0` scratch bytes.
   - Visual embedding parity vs `llama.cpp` `mtmd` reference dump (`cos >= 0.9999`) and text-only bit-exact regression (`0` ULP diff).
   - Device-wide free VRAM floor `>= 2,048 MiB` during and after image encoding.
