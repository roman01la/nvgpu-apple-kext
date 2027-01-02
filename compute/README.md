# Standalone Native macOS Blackwell Compute Stack (`compute/`)

From-scratch, zero-VM, zero-CUDA native macOS ARM64 GPU compute, ray-tracing, and hardware media stack driving an external **NVIDIA RTX 5070 (Blackwell GB205, `sm_120`, 48 SMs, 48 4th-Gen RT Cores, 12 GB GDDR7)** over USB4/PCIe Gen4 x4 via `NVGPUDirect.kext`.

The optional [native ARM64 CUDA runtime and cuBLAS client](cuda/README.md) connects macuda to the existing GPU broker. Use `make -C compute cuda-check` for offline validation or `make -C compute cuda-hardware` for the self-cleaning RTX 5070 test.

## Architecture

| Layer | Files | Purpose |
|---|---|---|
| **GSP-RM Boot, RPC & DART Safety** | `include/nvgpu_gsp.h`, `src/nvgpu_gsp.c` | FSP Chain-of-Trust (COT v2) cold boot, WPR2 bring-up, MSGQ v2.0 `GMCAPI_CMD_GSP_INIT` / `RM_RPC`, and **Apple Silicon DART-safe teardown** (`GMCAPI_CMD_GSP_SUSPEND` + PCIe FLR + BusMaster=0 quiesce before unmapping host DMA, preventing `AppleT8110DART` panics even after GPU channel faults/timeouts) |
| **MMU v3, VRAM & Multi-CE Copy Engines** | `include/nvgpu_rm.h`, `src/nvgpu_rm.c` | 57-bit Blackwell MMU v3 page tables (`PD4..PT4K`, `2 MiB` & `64 KiB` big pages, WC BAR1 page-table pool, pure HW HubMMU TLB invalidation), unbounded coalescing VRAM + VA free-list allocator + MMU unmap, GSP-RM `CE_GET_CE_PCE_MASK` LCE→PCE discovery, **multi-CE async Copy Engine channels** (`COPY5` `pce=0xc`, `COPY4` `pce=0x3` for dedicated WSI blit, `COPY0` `pce=0x3`, `BLACKWELL_DMA_COPY_B` `0xCAB5`), zero-copy `PinUserDMA` host mapping |
| **Compute, Video Engines & Telemetry** | `include/nvgpu_compute.h`, `src/nvgpu_compute.c` | Golden GR context + `PROMOTE_CTX`, `BLACKWELL_COMPUTE_B` (`0xCEC0`) on GR0, `PinUserDMA` host pinning, double-buffered CE DMA, GPU-side cross-channel hardware semaphores (`CE5 ↔ GR0`), Falcon media channel creation (`NVDEC0` `0xCFB0`, `NVENC0` `0xCFB7`, `OFA0` `0xCFFA` for `nvgpu_vk.c`), plus live GSP-RM + **RUSD (`0x00DE`) PMU telemetry** |
| **Native CUDA 13 & Tensor Core Kernels** | `cuda/`, `cuda/kernels/nvgpu_tc_sm120.cubin`, `cuda/kernels/nvgpu_tc_sm120.h` | Bare-metal macOS ARM64 `libcudart.dylib` + `libcublas.dylib` over `nvgpu-brokerd` with pre-compiled 5th-Gen Blackwell `sm_120` Tensor Core `.cubin` kernels (`HMMA.16816` FP16/BF16, `HMMA.1688` TF32, `QMMA.16832` FP8, `IMMA.16832` INT8, `OMMA.SF` MXFP4/NVFP4, Stream-K) |
| **GPU KMD Bridge & Broker** | `include/nvgpu_vk.h`, `src/nvgpu_vk.c`, `src/nvgpu_vk_remote.c`, `src/nvgpu_brokerd.c` | Multi-process `AF_UNIX` + shared-memory GPU broker (`nvgpu-brokerd`) serving bare-metal CUDA 13 and KMD engine clients |
| **Tests & Verification** | `src/nvgpu_boot_test.c`, `src/nvgpu_ce_test.c`, `tests/broker_test.c`, `tests/gart_test.c`, `tests/profile_test.c`, `benchmarks/vk_rtx5070_*` | Host/offline broker + profiler tests and live RTX 5070 Vulkan / CUDA verification suites |

## Verification

Build the parent userspace SDK first. Optional Vulkan fixture compilation uses `win-stack/include` (or Homebrew Vulkan headers), the Homebrew Vulkan loader, glslangValidator and spirv-val. From the repository root run

```sh
make -C compute verify-build verify-host profile-host cuda-check
```

The live runners require exclusive GPU ownership, retain logs under `compute/build`, verify the firmware halt and fail on reset fallback.

```sh
compute/tests/run_vulkan.sh
compute/tests/run_vulkan.sh gaps multi aaa
make -C compute cuda-hardware
```

Run `compute/tests/run_vulkan.sh upload` to isolate the shader upload test from the default suite. It specializes and executes 8,192 compute pipelines in eight batches. Each batch forces a zero-initialized device-local allocation after shader uploads, checks the shader writes and the entire untouched region on readback, then dirties the VRAM before freeing it. The graphics queue waits on a signal from the separate compute queue. A host timeline gate holds both queues pending while the next pipeline grows shader scratch memory and each queue receives a replacement submission. The size exercises both whole rows and a partial row in the copy engine.

Command streams (`push_mem`, `nvk_mem_stream`), semaphores, shared/imported buffers, and Metal WSI staging buffers stay in uncached coherent system memory (`PCF=0x19`). Non-shared, non-WSI, non-dedicated-image host-visible buffers use GPU L2-cached system memory (`PCF=0x18`) with per-submit `L2_SYSMEM_INVALIDATE` (`0x0E`) and `WFI + L2_FLUSH_DIRTY` (`0x10`) on coherent channels. Channels created with `NVGPU_VK_CHAN_FLAG_NO_L2_COH` (`dev->upload` on `COPY5` and the private WSI blit queue on dedicated `COPY4`, `et=13`/`pce=0x3`, kill-switch `NVGPU_WSI_DEDICATED_CE=0`) skip those L2 coherency ops (`NVGPU_SKIP_L2_FLUSH_DIRTY=1` is an opt-in diagnostic toggle, default OFF). The broker backs DART GART with segregated small (`< 1 MiB`) and large (`>= 1 MiB`) slabs (`1,920 MiB` budget), a 256 KiB shared-memory submit ring with `COPY5+GR0` batching (`NVGPU_BATCH_SUBMIT_RING=0` kill-switch), lazy USB4 BAR1 MMIO flush (`NVGPU_OPT_LAZY_BAR1_FLUSH=0` kill-switch), and a multi-PD0 ReBAR BAR1 pool (up to 4,096 MiB via `NVGPU_REBAR_MB`, with a WC BAR1 MMU page-table pool and 64 KiB sub-allocator). Completion releases still wait for GPU work. The broker no longer uses `NVGPU_GART_UNCACHED` or `NVGPU_L2_FLUSH_MODE` to select this path. If the private upload timeline misses its five-second deadline, NVK requests a channel drain of up to ten seconds and checks the original timeline again. A failed full drain ends that client session so disconnect cleanup can drain the channels before freeing memory.

The default tests check memory accounting, concurrent devices, NVX indices, compute, graphics, ray tracing and optical flow. The extended run opts into BAR1 for the mapped-memory, tiled-clear and H.264 case. The multiprocess fixture terminates only its disposable test client with remote BAR1 disabled. The stress suite creates windows at two resolutions. Set `NVGPU_DUAL_CE=1` before the stress run to try the second physical copy engine.

Opaque FDs refer to allocations within a single live owner. They cannot cross broker restarts or act as Linux DMA-BUF handles. Each live token consumes an observer descriptor. Synchronize access separately. Memory budget estimates cannot reserve contiguous DART space.

Benchmark tables below are workload-specific historical measurements captured on the RTX 5070 over USB4.

## Build & Run

Run from the repository root (`nvgpu-apple-kext/`):

```sh
# Build libnvgpu_compute.dylib, nvgpu-brokerd, and C smoke tests
make -C compute

# 1. C smoke tests (GSP-RM boot, 64 MB CE DMA)
./compute/build/nvgpu-boot compute/firmware
./compute/build/nvgpu-ce-test compute/firmware

# 2. Native macOS CUDA 13 runtime + cuBLAS offline check & live hardware test
make -C compute cuda-check
make -C compute cuda-hardware
```

## Verified Live Hardware Results (RTX 5070 over USB4 on M2 MacBook Pro)

### Live Telemetry & System Runtime
- **P-state & Clocks (`nvgpu_get_telemetry` + RUSD `0x00DE`):** `P0` (`PERF_BOOST`), GPC `2542 MHz` base → `2835–2850 MHz` boost, GDDR7 `14001 MHz` (`672.0 GB/s` physical pin rate), `~29 W` idle / `250 W` TDP, live die temperature, fan RPM, and per-engine utilization.
- **Dynamic Unbounded VRAM Allocator & MMU Unmap:** `1,500` concurrent allocations + `12.0 GB` churn with **0 B leaked**.
- **Multi-CE Full-Duplex USB4 DMA (`COPY5` + `COPY0`, 64 MB H2D + 64 MB D2H, bit-exact):**
  - Single-CE sequential (`COPY5`): `3.41 GB/s` → **Dual-CE full-duplex (`COPY5` + `COPY0`): `5.90 GB/s` (`1.73×`)**.
- **Cross-Channel Hardware Semaphores (`CE5 ↔ GR0`, 0 CPU syncs):** Overlapped 64 MB H2D + 32× `2048³` GEMM + vecadd + 64 MB D2H cuts wall time from `46.1 ms` → `39.8 ms` (`max_err = 0.00e+00`).
- **Hardware QMD Chaining (`DEPENDENT_QMD0`):** `4.79 us/kernel` on-chip PTIMER (`6.8×` vs sync).

### Compute & Memory Peak Utilization (48 SMs @ ~2.84 GHz, 672 GB/s GDDR7)

| Hardware Unit / Kernel (`sm_120` SASS) | Shape / Working Set | Verified Throughput | Accuracy | Notes |
|---|---|---|---|---|
| **5th-Gen 2:4 Sparse NVFP4→FP32** (`OMMA.SF.SP.168128 UE4M3.4X` + `LDGSTS`) | `8192×8192×8192` | **615.7–617.2 TFLOPS** | bit-exact (`512³` verified) | 2:4 structured sparsity (2× dense TC) |
| **5th-Gen 2:4 Sparse MXFP4→FP32** (`OMMA.SF.SP.168128 E8M0` + `LDGSTS`) | `8192×8192×8192` | **615.4–616.2 TFLOPS** | bit-exact (`512³` verified) | 2:4 structured sparsity |
| **5th-Gen Dense MXFP4→FP32** (`OMMA.SF.16864 E8M0` + `LDSM`) | `8192×8192×8192` | **379.80 TFLOPS** | `max_err = 0.00e+00` | Native 4-bit block-scaled TC |
| **5th-Gen Dense NVFP4→FP32** (`OMMA.SF.16864 UE4M3.4X` + `LDSM`) | `4096×4096×4096` | **353.01 TFLOPS** | `max_err = 0.00e+00` | Fine-grained 16-elem `UE4M3.4X` |
| **2:4 Sparse FP8→FP16** (`QMMA.SP.16864.F16.E4M3`) | `8192×8192×4096` | **285.35 TFLOPS** | bit-exact (`512³` verified) | 4×8 sbuf (`128` threads) |
| **Dense FP8→FP16** (`QMMA.16832.F16` + `LDSM` / `LDGSTS` sbuf) | `8192×8192×4096` / `4096³` | **227.30 / 220.31 TFLOPS** | `max_err = 1.36e-02` | **94.3%** of 241.1 TFLOPS ceiling |
| **INT8→INT32** (`IMMA.16832.S8.S8` + `LDSM` / `LDGSTS`) | `8192×8192×4096` / `4096³` | **197.16 / 193.3 TOPS** | `max_diff = 0` | **81.8%** of 241.1 TOPS ceiling |
| **2:4 Sparse FP8→FP32** (`QMMA.SP.16864.F32.E4M3`) | `8192×8192×4096` | **183.02 TFLOPS** | bit-exact (`512³` verified) | 2:4 structured sparsity |
| **Dense FP8→FP32 + `LDGSTS`** (`QMMA.16832.F32` + `cp.async`) | `4096×4096×4096` | **122.67 TFLOPS** | `max_err = 2.29e-05` | **99.8%** of 122.9 TFLOPS ceiling |
| **FP16→FP16** (`HMMA.16816.F16` 4×8 + `LDSM` + `.reuse`) | `8192×8192×4096` | **115.42 TFLOPS** | `max_err = 4.90e-04` | **93.9%** of 122.9 TFLOPS ceiling |
| **Native BF16 / FP16 → FP32** (`HMMA.16816.F32` + `LDSM`) | `8192×8192×4096` | **61.17 / 61.12 TFLOPS** | `rel_err = 2.28e-07` | **90.1%** of 67.9 TFLOPS ceiling |
| **Persistent Stream-K FP16→FP32** (`RED.E.ADD.F32` boundary tiles) | `256×1024×8192` (`48` CTAs) | **36.2–40.7 TFLOPS** (**2.44–2.56×**) | `max_err = 1.26e-04` | Eliminates 48-SM wave starvation |
| **Split-K FP16 TC + `.ef` Reduce** (1-doorbell QMD chain) | `256×1024×8192` (`S=8`) | **47.9–50+ TFLOPS** (**~2.9×**) | `max_err = 4.88e-04` | Heterogeneous QMD chain |
| **Native TF32→FP32** (`HMMA.1688.F32.TF32` + `LDSM`) | `8192×8192×4096` | **30.59 TFLOPS** | `max_err = 1.03e-02` | **90.1%** of 34.0 TFLOPS ceiling |
| **Scalar FP32 `SGEMM`** (`128×128×16` `LDS.128` + `.reuse` / reg-dbuf) | `4096³` / `512×512×256` | **17.99 TFLOPS** | `max_err = 0.00e+00` | **80.7%** of 22.3 TFLOPS NAK ceiling |
| **Native FP64 `DGEMM`** (`DFMA` 64×64×8) | `2048×2048×2048` | **523.74 GFLOPS** | `max_err = 0.00e+00` | Full 1:64 GeForce FP64 rate |
| **Blackwell TMA Bulk Copy** (`UBLKCP.G.S` / `UBLKCP.S.G` + `SYNCS`) | `512 B` .. `16 KB` tiles | **`8.9–18.3 us`** (`G.S`) / **`30–33 us`** (`S.G`) | `0/4096` mismatches | Native `sm_120` TMA async engine |
| **GDDR7 Streaming `vecadd` / D2D Copy** (`LDG/STG.128.ef`) | `192 MB` / `128 MB` | **597.73 / 580.49 GB/s** | bit-exact | **88.9%** of 672.0 GB/s raw GDDR7 |

### 4th-Gen Blackwell RT Cores (`sm_120` `TTU` + `rt_bvh.py`)

| RT Workload | Scene / Configuration | Verified Performance | Accuracy vs CPU Reference |
|---|---|---|---|
| **CPU-Built 1/2/3/4-Level 12-Wide BLAS** | `12` to `1,500` tris (`1..4` levels) | `12.2–17.7 us` / batch | **`0` mismatches**, `max_t_err ≤ 9.54e-07` |
| **Native GPU-Side 1/2/3-Level BLAS Builder (`GR0 → TTU`)** | `12..264` tris (up to `1,728` tris/BLAS, 28 GPRs) | **`21–30 us` build**, `17–29 us` trace (`4096` rays) | **`0` mismatches**, `max_t_err ≤ 9.54e-07` |
| **Any-Hit Shader (`resume=True` Hardware Continuation Loop)** | `ForceNonOpaque` barycentric cutout hole (`4096` rays) | **`20–34 us`** (`816` cutout-to-back hits, `max_evals=2`) | **`0` mismatches**, `max_t_err = 0.00e+00` |
| **Procedural AABB Leaf BVH + Ray-Sphere Intersection** | `20` overlapping spheres in 2-level AABB BLAS (`4096` rays) | **`20–35 us`** (`1,442` hits, `max_evals=4`) | **`0` mismatches**, `max_t_err ≤ 6.09e-04` |
| **3-Gear Multi-Instance TLAS (Primary / Primary+Shadow)** | `1024²` / `2048²` (`37` / `41` GPRs, `TTULD RZ, RZ`) | **`161.8 us` (`6,179 FPS`) / `1,061.7 us` (`942 FPS`)** | **`6.48` / `7.90 GRays/s`** |

### Blackwell Hardware Video & Media Engines (`video_codecs.py`)

| Hardware Engine (Class ID) | Workload | Verified Performance | Accuracy / Status |
|---|---|---|---|
| **6th-Gen `NVDEC0` (`0xCFB0`, ch=11)** | Multi-frame **H.264 CABAC DPB** (`256×256` I-P-P-P) + `GR0` KBL unswizzle | **`94.6 us/frame`** | **`Y=0 U=0 V=0` bit-exact** vs `ffmpeg` across all 4 frames |
| **6th-Gen `NVDEC0` (`0xCFB0`, ch=11)** | Multi-frame **HEVC (H.265) Main 8-bit DPB** (`256×256` I-P-P-P, 2,601 inter 8×8 blks) + `GR0` 16Bx2 unswizzle | **`59.4 us/frame`** | **`Y=0 U=0 V=0` bit-exact** vs `ffmpeg` across all 4 frames |
| **Hardware `NVJPEG0` (`0xCFD1`, ch=15)** | Baseline sequential **JPEG Decode** (`256×256` & `1024×1024` YUV420 → pitch-linear NV12) | **`61.6 us` (`1,064 MPix/s`) / `372.6 us` (`2,814 MPix/s`)** | **`max_diff(Y,U,V) = (1, 1, 1)`**, `meanY = 0.018` (~64 dB PSNR) |
| **9th-Gen `NVENC0` (`0xCFB7`, ch=13)** | Channel bring-up + Falcon `PROMOTE_CTX` + HW semaphore NOP + `NVGPUNvencJob` pushbuffer API | **`25.7 us`** HW semaphore NOP | Online & Falcon-active; full Blackwell 9th-Gen `NV_NVENC_9_x` `drv_pic_setup` structs are not published in `NVIDIA/open-gpu-doc` (public headers stop at Hopper/Ada `NVC9B7` `NV_NVENC_8_2`) |
| **Hardware `OFA0` (`0xCFFA`, ch=17)** | Channel bring-up + Falcon `PROMOTE_CTX` + HW semaphore NOP | **`22.5 us`** HW semaphore NOP | Online & verified; NVIDIA does not publish public OFA pushbuffer method/setup headers in `open-gpu-doc` |
