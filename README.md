# NVGPUDirect — macOS Apple Silicon Kernel Extension, GSP-RM Compute Stack & Vulkan KMD Bridge for NVIDIA eGPUs

Native macOS `arm64e` kernel extension (`NVGPUDirect.kext`), Universal (`arm64` + `x86_64`) userspace SDK, Blackwell GSP-RM compute/RT/media stack, and multi-process Vulkan KMD bridge (`nvgpu-brokerd`) for external NVIDIA PCIe GPUs on Apple Silicon.

Verified on an **NVIDIA GeForce RTX 5070 (Blackwell `GB205`, `0x10de:0x2f04`, 12 GB GDDR7)** connected over **USB4 / PCIe Gen4 x4** on macOS 15.6 Apple Silicon.

## Why a Kernel Extension Instead of DriverKit?

| Capability | `PCIDriverKit` (`.dext`) | `NVGPUDirect.kext` (`.kext`) |
|---|---|---|
| Active DMA pool ceiling | ~1.5 GB / ~64k maps | Direct kernel `IODMACommand` + device `IODARTMapper` (no DriverKit 1.5 GB cap) |
| Interrupt latency | Userspace GCD dispatch | Primary hardware ISR (`IOFilterInterruptEventSource`) + lock-free shared telemetry page + optional in-ISR MMIO ack |
| BAR & ROM mapping | Limited by `dext` ABI | Direct zero-copy mapping of BAR0 (64 MB MMIO), BAR1 (256 MB WC VRAM), BAR3 (32 MB RAMIN), ROM (512 KB VBIOS) |
| Userspace zero-copy DMA | Bounce/descriptor limits | Arbitrary `mmap`/`malloc` buffer pinning via `IOMemoryDescriptor::withAddressRange` + full 64-bit IOVA scatter-gather lists |
| PCIe config & resets | Restricted | Full 4 KB extended config space (`0x000..0xFFF`), Function-Level Reset (FLR), Hot Reset |

## Repository Layout

* `include/nvgpu_shared.h` — Shared kernel ↔ userspace ABI (`NVGPUDeviceInfo`, `NVGPUDMABufferInfo`, `NVGPUDMASegment`, `NVGPUSharedIRQPage`, selectors).
* `kext/` — `arm64e` IOKit kernel extension (`NVGPUDriver`, `NVGPUUserClient`, `Info.plist`).
* `userspace/` — Universal C client library (`libnvgpudirect.dylib`), CLI tool (`nvgpu-ctl`), and Python `ctypes` bindings (`nvgpudirect.py`).
* `compute/` — Userspace Blackwell GPU driver & runtime stack (see [compute/README.md](compute/README.md)):
  * **GSP-RM & MMU (`compute/src/nvgpu_gsp.c`, `nvgpu_rm.c`):** FSP Chain-of-Trust boot, GSP-RM RPCs, 57-bit MMU v3 page tables, BAR1 WC aperture, and DART-safe shutdown/FLR guards.
  * **Compute, 3D, Tensor & 4th-Gen RT Cores (`compute/src/nvgpu_compute.c`, `compute/kernels.py`, `compute/rt_bvh.py`):** Blackwell QMD rings, async Copy Engine, TTU ray-tracing BVH traversal, and NAK/SASS optimization helpers.
  * **Hardware Media (`compute/video_codecs.py`):** NVDEC0 (H.264/HEVC/AV1), NVENC0, and NVJPEG engines.
  * **Direct Display (`compute/src/nvgpu_display.c`):** `NV_DISPLAY` HDMI/DisplayPort connector probing and VRAM scanout.
  * **Vulkan KMD Bridge & Multi-Process Broker (`compute/src/nvgpu_vk.c`, `nvgpu_vk_remote.c`, `nvgpu_brokerd.c`):** Backend library (`libnvgpu_compute.dylib`) powering Mesa NVK on macOS, plus a zero-copy `AF_UNIX` + shared-memory GPU broker daemon for concurrent processes.
* `scripts/` — `verify_kext.sh` (`kmutil` symbol & diagnostics check) and `install_kext.sh`.
* `SETUP.md` — Step-by-step Apple Silicon Recovery OS, SIP, AuxKC installation, testing, and rollback instructions.

## Firmware Notice

Proprietary NVIDIA GSP-RM firmware blobs (`gsp_*.bin`, `ucodes_*.bin`, FMC/boot images) are **not** included in this repository. Place extracted firmware files in `compute/firmware/` (or set `NVGPU_FW_DIR=/path/to/firmware`).

You can extract them locally from NVIDIA's Linux driver package and `open-gpu-kernel-modules` using `compute/scripts/extract_firmware.py`.

## Building

```bash
# 1. Build kernel extension (arm64e) and userspace SDK (Universal arm64 + x86_64)
make
make verify

# 2. Build compute runtime, Vulkan KMD bridge (libnvgpu_compute.dylib), and GPU broker (nvgpu-brokerd)
make -C compute
```

See [SETUP.md](SETUP.md) for Apple Silicon kext installation and rollback steps, and [compute/README.md](compute/README.md) for compute/RT/media benchmarks.

## License

MIT License — see [LICENSE](LICENSE).
