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

## CUDA graphs and batching

The first execution packs the grid descriptors (QMD v5), argument banks and head dispatch into VRAM and submits the chain. Later executions submit the same GPU address once per launch suffix. Each dependent QMD schedules the next grid. Intermediate grids use a device barrier, the tail retains its system barrier, and the broker appends a wait-for-idle timeline signal. Update, destruction and shutdown retire the last use before releasing the image. As with normal launches, keep all referenced device buffers alive.

Leading copies and fills run on every replay. Graphs with interleaved transfers, over 1,024 grids, over 16 MiB of descriptors and banks, or unavailable resident storage use ordered host replay. A rejected recording issues no kernels. A channel failure stops replay to avoid duplicate execution. Ordinary launches share one ring slot per batch of up to 32 grids, flushing at capacity, transfers, graph submission, event recording, queries, synchronization and resource retirement. A small pending batch may wait for one of these boundaries. Logical streams still share the same channel.

Use the following environment settings before starting a client.

* `TINYCUDART_STATS=1` prints broker submissions, ordinary batches and grids, resident recordings, resident submissions (including the first execution) and resident grids at shutdown.
* `TINYNV_GRAPH_RESIDENT=0` disables residency while retaining ordinary batching.
* `TINYNV_CHAIN_DEPTH=1` disables ordinary batching. Values from 1 to 32 set the maximum. Set both controls for the single-grid comparison.

The hardware suite explicitly enables both paths and checks the submission counters. It compares every tile in a 538-grid copy chain, changes the input, reverses the chain by updating the executable, queues 131 replays and destroys the executable while work is outstanding. It also checks oversized recordings and a fill between launches.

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
