# Native CUDA clients for the RTX 5070

This optional Apple Silicon build uses [macuda](https://github.com/Davinchy/macuda/tree/e797e313654ad1c7dd86d60667751ab3872c3a12/cuda-shim) at e797e313654ad1c7dd86d60667751ab3872c3a12. It compiles the host runtime, graph replay, BLAS dispatch, embedded Blackwell kernels, ELF layout and QMD helpers. The local tinynv implementation opens only the existing shared-memory NVGPU broker client. Firmware and PCI ownership remain with nvgpu-brokerd. No broker protocol, kext, Wine or Vulkan changes are required.

## Build

From the repository root, use Xcode command line tools, Homebrew LLVM with libLLVMDemangle.a, zstd and the existing userspace stack. Run the following for a fresh source tree.

    make userspace
    make -C compute cuda-fetch

The fetch target downloads the pinned source to compute/build/cuda/macuda. It only fetches source. For an existing checkout set MACUDA to the absolute path to its cuda-shim directory. Provide a CUDA 13 include directory with the runtime, crt, CCCL, cuBLAS and cuRAND headers. For the compiler test the toolkit root above include should also have a bin directory. Alternatively use macuda's build/fetch-cuda-headers.sh in the fetched cuda-shim tree with your local CUDA_INCLUDE_SRC. NVIDIA headers remain local.

    make -C compute cuda-check CUDA_INCLUDE=/absolute/path/to/cuda/include

With the headers in cuda-shim/cuda-13/include, omit CUDA_INCLUDE. The cuda target builds only the libraries. The cuda-check target also builds both clients and runs the offline checks with the broker explicitly disabled. The default compute build remains independent of CUDA. A compute clean removes the optional build tree, including fetched dependencies stored there.

## Hardware test

With the GPU powered and idle, run this single self-cleaning test from the repository root.

    make -C compute cuda-hardware

It starts a private broker and waits for each client before terminating the broker. The test requires confirmed firmware halt and a clean broker exit. Raw logs stay under compute/build/cuda/verification.*. Do not force-kill the broker.

The dynamic client checks device discovery, memory transfers, LZ4 multi-image registration, a multi-block launch, events, ring reuse and two matrix products against every CPU result. The static client uses the copy1d.cu host source and matching upstream sm_120 cubin, with Clang emitting its own Mach-O registration and launch stubs. The offline suite checks architecture selection, packed and aligned lengths, LZ4 and Zstd containers, invalid lengths, bank 0 and 2 metadata, real 64-bit ELF relocations, synthetic split-immediate relocations and absent-broker behavior.

## CUDA graphs, ReBAR BAR1, Dual-CE streams, and sm_120 Tensor Core BLAS

- **ReBAR BAR1 Arenas:** The 128-slot QMD v5 / `CB0` / pushbuffer ring and VRAM-resident CUDA Graph descriptors allocate directly from `NVGPUDirect.kext`'s 4096 MB Write-Combining BAR1 aperture using ARM64 WC-safe aligned 64-bit streaming writes (falling back to GART/VRAM when BAR1 is disabled or exhausted).
- **Multi-Stream & Dual-CE Async DMA:** Independent `cudaStream_t` instances own dedicated hardware timeline semaphores and execute across `GR0` compute + disjoint `COPY5` (H2D) + `COPY4` (D2H) engines with GPU-side hardware semaphore ordering (`cudaStreamWaitEvent`, `cudaStreamNonBlocking`). Device `cudaMemsetAsync` runs 100% asynchronously via Blackwell `0xCAB5` inline constant fill (`SET_REMAP_CONST_A`), and pageable transfers use 2 × 8 MiB double-buffered ping-pong staging.
- **Generalized Resident CUDA Graphs:** Supports early next-QMD prefetch (`<= 16 KiB` SMEM), arbitrary `N`-segment hardware QMD chains (`16 × 1,024 = 16,384` grids per segment), and copy/memset-segmented resident graphs (`[QMD Chain_0] -> [CE Copy/Memset] -> [QMD Chain_1]`), all published in a single broker ring batch.
- **5th-Gen Blackwell Tensor Core `libcublas.dylib` + `libcublasLt.dylib`:** Embeds `kernels/nvgpu_tc_sm120.cubin` (`HMMA.16816` FP16/BF16, `HMMA.1688` TF32, `QMMA.16832` FP8, `IMMA.16832` INT8, `OMMA.SF` MXFP4/NVFP4, Persistent Stream-K) with dynamic SM-count Split-K planning and full CUDA 13 `libcublasLt.dylib` support.
- **Hybrid `CUDA0 + MTL0`:** `hybrid-metal` verifies single-process simultaneous RTX 5070 `CUDA0` Tensor Core compute + Apple Silicon `MTL0` Metal compute over zero-copy shared pinned memory (`build_llama_hybrid.sh` wires `llama.cpp` with `-dev CUDA0,MTL0`).

Use the following environment settings before starting a client.

* `TINYCUDART_STATS=1` prints broker submissions, ordinary batches and grids, resident recordings, resident submissions, ring placement (`bar1`/`gart`), and dual-CE status at shutdown.
* `TINYNV_GRAPH_RESIDENT=0` disables residency while retaining ordinary batching.
* `TINYNV_CHAIN_DEPTH=1` disables ordinary batching. Values from 1 to 32 set the maximum.
* `NVGPU_TC_SM120=0` disables the precompiled `sm_120` Tensor Core fast path in `libcublas.dylib`.
* `TINYNV_NO_BAR1=1` forces GART/VRAM fallback for the QMD ring and resident graphs.

## Link an application

Use the native ARM64 libraries in compute/build/cuda. The application needs a running nvgpu-brokerd. It may inherit NVGPU_BROKER_SOCK for a private socket. Use the existing broker lifecycle rules in AGENTS.md. Avoid global library search path changes.

    D="$PWD/compute/build/cuda"
    clang++ -arch arm64 app.o -L"$D" -lcublas -lcudart -Wl,-rpath,"$D" -o app

For static linking, use libtinycublas.a, libtinycudart.a, libtinynv.a and LLVM's libLLVMDemangle.a, then link libnvgpu_compute, libcompression and zstd. Add runtime search paths for compute/build and build. The compiler target gives an example. Use one runtime per process. GPU kernels need precompiled sm_120 code. The host compiler test embeds a prebuilt kernel and requires no local nvcc.

## Scope

* Implements the macuda runtime and BLAS subset. The runtime uses one ordered compute/copy channel per process, so independent logical streams serialize. Pageable transfers and fills wait for the staging buffer. Pinned transfers use broker mappings. Launch-only graph suffixes use GPU-resident replay by default. Stream/device waits have a 30-second deadline, and a failed completion poisons the client until process exit.
* Each launch uses QMD v5, a distinct CB0, the cubin's parameter offsets, explicit constant banks and stack sizing for GB205. The broker timeline protects the 128-slot ring. Only trusted compiler output is supported. The registration ABI provides no byte count, so the outer bound uses the current readable VM mapping. The loader caps input size at 256 MiB.
* No general CUDA Driver API, PTX JIT, device runtime linking, cluster launches, mapped-host device pointers or full CUDA symbol API. Kernels with unresolved device runtime references are rejected. The pinned upstream shim targets ggml call patterns. Its registration and BLAS caches assume serial setup. Model-level compatibility, throughput and parity with NVIDIA's runtime require separate application tests.
* The local patches are applied to copies of upstream files during the build. Upstream MIT terms, attribution and dependency notes are in LICENSE.macuda and NOTICE.macuda. CUDA Toolkit components have separate NVIDIA terms.
