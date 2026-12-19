# BF16 Three-Stage Async Weight Streaming (`PinnedRingStreamer`) & Cross-Step Lookahead

Running the full **24.48 GiB** `krea2_turbo_bf16.safetensors` DiT checkpoint on a **16 GB RTX 5080 (Windows 11 WDDM, 32 GB host RAM)** exposes two distinct bottlenecks beyond GPU VRAM capacity:

1. **Windows WDDM Commit-Charge & Pinned RAM Pressure**: Allocating a full-model `PinnedHostBuffer` (`12.9–22.6 GiB` via `cudaHostAlloc`) alongside `11+ GiB` of `cudaMalloc` VRAM backing store easily exhausts the Windows commit limit on 32 GB machines and stalls cold startup for **~35 seconds**.
2. **LoRA Merge Overhead on Streamed BF16 Blocks**: Merging LoRA deltas into streamed BF16 blocks at load time required synchronous `H2D -> GEMM -> D2H` per layer (~20.7 s for 1 LoRA) and prevented keeping base weights read-only in `mmap`.

---

## Architecture Overview

![fast-krea BF16 Async Offload & Compute-Transfer Overlap Pipeline](images/bf16_offload_pipeline.svg)

`fast-krea` replaces the full-model host pinned copy with a **three-stage pipeline** (`PinnedRingStreamer` in [memory.h](../include/fk/memory.h) / [memory.cpp](../src/memory.cpp) + [krea2_dit.cpp](../src/krea2_dit.cpp)):

| Stage | Storage / Engine | Footprint (BF16) | Role |
| :--- | :--- | :---: | :--- |
| **Stage 1** | `SafetensorsFile` read-only `mmap` | `0 GiB` commit charge | Keeps all 28 DiT blocks read-only in OS page cache; background CPU thread packs blocks on demand. |
| **Stage 2** | `PinnedRingStreamer` (2-slot ring, 1-slot fallback) | **`1.62 GiB`** pinned | Page-locked staging slots with per-slot `dma_done_events_` so the producer thread never overwrites an in-flight DMA. |
| **Stage 3** | `AsyncWeightStreamer` (2-slot GPU ping-pong) | `1.66 GiB` VRAM | Dedicated `copy_stream_` overlaps PCIe 5.0 H2D DMA (`28–33 GiB/s`, `~26 ms/block`) behind BF16 Tensor Core compute (`51–112 ms/block`). |

### Key Design Details

- **Cross-Step Lookahead (`StreamPassState`)**: While `compute_stream` executes the final block (`blocks[27]`), `copy_stream` prefetches the next pass's first streamed block (`blocks[R]`) into the alternate GPU slot (`slot ^ 1`) and tracks slot parity across passes (works for both even and odd `S = 28 - R`, with or without CFG).
- **Zero-Copy Streamed BF16 LoRA (`LoraMode::Side`)**: Resident blocks (`0..R-1`) still merge LoRAs at load time (0 ms inference overhead), while streamed BF16 blocks automatically use runtime BF16 side branches (`y += scale * B(Ax)`). Base weights remain immutable in `mmap`, eliminating the ~20.7 s load-time merge stall with zero quantization loss.
- **Adaptive WDDM Residency Step-Down (`aca5914`)**: Replaces the brittle upfront `GlobalMemoryStatusEx().ullAvailPageFile` cap (which could falsely starve VRAM down to `0/28` BF16 or `4/28` NVFP4 blocks when background apps held commit charge) with an optimistic target `R` computed from `WddmVramBudget` that cleanly steps down `R -> R-1` only if `cudaMalloc` or `cudaHostAlloc` actually hits Windows WDDM commit limits.
- **Staged Hot DiT Reuse Across Tiled VAE (`554a837`)**: In auto `Staged` mode, reserves `1.0 GiB` VRAM (`kStagedVaeReserve`) so tiled `QwenImageVaeDecoder` runs alongside resident DiT; subsequent Prompt-Cache-hit requests skip both TE and DiT reload (`0 ms` reload).
- **4-Thread Parallel `PinnedRingStreamer` Fill (`554a837`)**: Uses a persistent 4-thread `ParallelMemcpyPool` (caller + 3 helpers) to stripe `>= 16 MiB` hot `mmap` tensor copies in 4 KB-aligned chunks with zero per-block thread spawn overhead.
- **Automatic Activation**: Activates automatically when `S > PinnedRingStreamer::kNumSlots` and streamed weights stay read-only (`!has_loras || lora_mode == LoraMode::Side`). Explicit `--lora-mode merge` or small-`S` NVFP4 streaming continues using static `PinnedHostBuffer`.

---

## Benchmarks (RTX 5080 16 GB, 32 GB RAM, Windows 11 WDDM, CUDA 13.1)

| Metric | Full `PinnedHostBuffer` | `PinnedRingStreamer` (2-slot) | Delta |
| :--- | :---: | :---: | :---: |
| **Host Pinned RAM Peak** | `12.94 – 14.56 GiB` (`22.65 GiB` at `R=0`) | **`1.62 GiB`** (fixed) | **-88.9%** |
| **1024×1024 BF16 Cold Load** | `35.93 s` | **`7.51 s`** | **4.8× faster** |
| **2560×1088 BF16 + LoRA Cold Load** | `34.69 s` (`20.72 s` merge) | **`4.66 s`** (`0.15 s` merge) | **7.5× faster** |
| **1024×1024 Latent Parity (8 steps, seed 42)** | `mean=-0.032 std=0.510 nan=0` | **`mean=-0.032 std=0.510 nan=0`** | **Bit-exact** |
| **Tight Commit Limit (`AvailPage = 9.59 GB`)** | `cudaHostAlloc` OOM | **Auto `2/28 VRAM + 26/28 Ring`, runs cleanly** | **OOM-free** |

> **Latest RTX 5080 (16 GB WDDM, 1024×1024, 8 steps, `--fp8-attn`, Prompt Cache hit) Results (`aca5914` + `554a837`)**:
> | Krea-2 Precision | Residency (Before → After) | Hot End-to-End (Before → After) | Speedup |
> | :--- | :---: | :---: | :---: |
> | **NVFP4** | `4/28` → **`28/28 All-Resident`** | `4.37 s` → **`1.88 s`** (`219 ms/step`) | **2.32×** |
> | **FP8_E4M3** | `7/28` → **`25/28 VRAM + 3/28 Pinned`** | `10.75 s` → **`3.46 s`** (`398 ms/step`, 0 ms reload) | **3.11×** |
> | **BF16** | `0/28` → **`11/28 VRAM + 17/28 Pinned`** | `69.95 s` → **`21.06 s`** (0 ms reload, VAE `0.35 s`) | **3.32×** |

> **OS Page-Cache Anti-Thrashing (`FILE_FLAG_NO_BUFFERING`)**: When the streamed working set (`S × 0.809 GiB`) exceeds available physical RAM (`GlobalMemoryStatusEx().ullAvailPhys` minus `2 GiB` + ring headroom), sequential `mmap` scanning across steps would evict the front blocks via OS LRU before the next step starts. `fast-krea` automatically caps the `mmap`-cached prefix to `num_pagecache_blocks_` (keeping those front blocks permanently hot in DDR5) and reads the overflow tail blocks through a secondary Win32 handle opened with `FILE_FLAG_NO_BUFFERING` (using a 4 KB-aligned 16 MiB `VirtualAlloc` bounce buffer and `OVERLAPPED` offsets) so tail reads never pollute the OS page cache. Verified at `R = 0` (`28/28` streamed, `22.64 GiB`): `Loaded DiT [BF16] in 1.99 s`, `23/28 hot in mmap + 5 tail blocks unbuffered`, `28.7 GiB/s` DMA, `nan=0`.
