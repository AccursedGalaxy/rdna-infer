# Agent-Assisted Setup Guide

Point your coding agent at this file with:

> "Read `docs/AGENT_SETUP.md` and set up `rdna-infer` on this machine."

This runbook checks hardware compatibility, installs build dependencies, compiles `rdna-infer`, runs the offline test suite, and prepares a working CLI or OpenAI-compatible server command sized for the host's VRAM and RAM.

---

## Step 1: Verify Hardware and Driver Requirements

`rdna-infer` currently targets **Linux** with an **AMD GPU running Mesa RADV** (RDNA2, RDNA3, RDNA4, or AMD APUs with Vulkan 1.3+). NVIDIA, Intel, Windows, and macOS are not supported yet.

Run these checks first:

```sh
uname -srm
vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverID|driverInfo|apiVersion|vendorID"
free -h
```

Confirm all of the following before building:
1. **AMD RADV device present:** `vendorID = 0x1002` and `driverID = DRIVER_ID_MESA_RADV` with `apiVersion >= 1.3`.
   - If the host has both an AMD iGPU and a discrete AMD GPU, `rdna-infer` picks the first RADV device enumerated. Set `MESA_VK_DEVICE_SELECT=<vendor>:<device>!` (from `vulkaninfo --summary`) or `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json` so the discrete GPU is selected.
2. **Required Vulkan capabilities:**
   - Wave32 and Wave64 compute subgroup support (`subgroupSizeControl`)
   - `VK_EXT_external_memory_host` (4 KiB host pointer alignment)
   - `VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME` (present on Mesa RADV for RDNA2/3/4)
   - Queue family 1 with at least 2 compute queues and 64-bit timestamps
3. **Storage:** Packing a GGUF creates aligned weight slabs alongside the original file (roughly the same disk size as the GGUF). Make sure the target filesystem has room.

If `vulkaninfo` shows no AMD RADV device, stop and tell the user before installing packages or building.

---

## Step 2: Install Build and Packing Dependencies

Required tools and libraries:
- `cmake` >= 3.20 and a C++20 compiler (`g++` or `clang++`)
- Vulkan headers and loader (`libvulkan`)
- `liburing` development headers
- `glslc` (`shaderc`) and `spirv-val` (`spirv-tools`)
- Python 3 with `gguf` and `numpy` (only needed once per model for `tools/pack_slab.py`)

Detect the distro from `/etc/os-release` and install only what is missing (ask the user before running `sudo`):

- **Arch / CachyOS / EndeavourOS:**
  ```sh
  sudo pacman -S --needed cmake base-devel vulkan-headers vulkan-icd-loader vulkan-radeon liburing shaderc spirv-tools vulkan-tools
  ```
- **Debian / Ubuntu:**
  ```sh
  sudo apt-get update && sudo apt-get install -y cmake g++ libvulkan-dev liburing-dev glslc spirv-tools vulkan-tools mesa-vulkan-drivers
  ```
- **Fedora:**
  ```sh
  sudo dnf install -y cmake gcc-c++ vulkan-loader-devel vulkan-headers liburing-devel glslc spirv-tools vulkan-tools mesa-vulkan-drivers
  ```

For `tools/pack_slab.py`, either install `gguf` and `numpy` in a local venv or run it through `uv`:

```sh
uv run --with gguf --with numpy python3 tools/pack_slab.py --help
```

---

## Step 3: Build and Run Offline Tests

Build only the main binary and CPU test suite first:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target rdna-infer test_phase4_cpu -j "$(nproc)"
```

Verify the build on CPU before touching the GPU:

```sh
./build/test_phase4_cpu
python3 -m unittest discover -s tests -p "test_*.py"
```

All C++ and Python tests must pass.

---

## Step 4: Pack a Supported GGUF Model

Supported architectures:
- `qwen35moe` (for example `Qwen3.5-122B-A10B`, `Ornith-1.5-35B`, Qwen3.5 MoE variants)
- `qwen4exp` (for example `Swift-Qwen4-35B-A3B` with its external n-gram lookup GGUF)

Supported routed expert quantizations: `IQ2_XXS`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q4_K`, `Q6_K`.

Ask the user for the path to their GGUF file (or check if they already have one locally) and an output bundle directory, then pack it once:

```sh
# Standard qwen35moe model (Qwen3.5-122B, Ornith 35B, etc.)
python3 tools/pack_slab.py /path/to/model.gguf /path/to/bundle-dir --full

# qwen4exp model with external n-gram lookup GGUF
python3 tools/pack_slab.py /path/to/model.gguf /path/to/bundle-dir --full-lookup /path/to/lookup.gguf
```

Confirm that `/path/to/bundle-dir` contains `manifest.json`, `tokenizer.bin`, `full.tsv`, and `bank*.slab`.

---

## Step 5: Smoke-Test on GPU

Run a short validated prompt first (requires the Vulkan validation layer if `--validate` is passed; omit `--validate` if `VK_LAYER_KHRONOS_validation` is not installed):

```sh
./build/rdna-infer run /path/to/bundle-dir \
  -p "Write a C function that returns the larger of two integers." \
  --max-tokens 64 --stats
```

Confirm:
- The engine prints the expected AMD GPU name and loads without error.
- Output text is coherent C code and `non_finite` / validation errors are zero.

---

## Step 6: Recommend a Serve Command for This Host

Size `--ctx` and `--vram-reserve-mb` based on the host's VRAM (from `vulkaninfo` or `/sys/class/drm/card*/device/mem_info_vram_total`) and system RAM:

| GPU VRAM | System RAM | Suggested `--vram-reserve-mb` | Suggested `--ctx` (35B) | Suggested `--ctx` (122B) |
| --- | --- | ---: | ---: | ---: |
| 12 GB | 32 GB | `1536` | `65536` | `32768` |
| 16 GB | 32 GB | `2048`–`2500` | `131072`–`262144` | `65536`–`131072` |
| 24 GB+ | 32–64 GB+ | `2048` | `262144` | `131072`–`262144` |

Example OpenAI-compatible server command:

```sh
./build/rdna-infer serve /path/to/bundle-dir \
  --host 127.0.0.1 --port 8080 \
  --ctx 131072 --vram-reserve-mb 2048 --chunk 512
```

Notes to pass on to the user:
- Leave `--validate` off for normal speed; it enables Vulkan validation layers and slows inference down.
- Models larger than Linux's default GTT cap switch automatically to the 3-tier `VRAM -> RAM -> NVMe` cache (`io_uring`) with no kernel boot parameters required.
- Binding to a non-loopback `--host` requires `--api-key <secret>`.
- Optional: if the user wants hardware thermal and VRAM floor supervision, point them at `scripts/safe_gpu_run.sh`.
