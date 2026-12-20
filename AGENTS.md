# AGENTS.md — nvgpu-apple-kext

Core macOS kernel driver, GSP-RM bring-up, compute/engine libraries, and multi-process broker for running an external **NVIDIA GeForce RTX 5070 (GB205)** eGPU over USB4/Thunderbolt on Apple Silicon.

## Repository Layout

| Path | Description |
| --- | --- |
| `kext/` | `NVGPUDirect.kext` (`arm64e`, v1.2.2) — PCIe/BAR/DMA access, IOKit PM sleep/wake quiesce, PCIe FLR on client exit/crash. |
| `include/` | `nvgpu_shared.h` — shared kernel/userspace ABI structs and selectors. |
| `userspace/` | `libnvgpudirect.dylib` (Universal), `nvgpu-ctl` diagnostic CLI, and `nvgpudirect.py` helper. |
| `compute/` | `libnvgpu_compute.dylib` (Universal), `nvgpu-brokerd` multi-process zero-copy `shm` + Unix socket server, GSP-RM (`nvgpu_gsp.c`, `nvgpu_rm.c`), compute/3D/CE/NVDEC/NVENC/OFA0 engines, `nvgpu_display.c`, and standalone hardware tests. |
| `scripts/` | `install_kext.sh` (installs to `/Library/Extensions/` and rebuilds AuxKC) and `verify_kext.sh`. |

## Developing & Critical Safety Rules (Apple Silicon DART / PCIe)

- **NEVER `kill -9` `nvgpu-brokerd`.** Abrupt termination leaves GSP-RM DMA active while macOS tears down DART IOMMU mappings, causing `AppleT8110DART.cpp:2183` kernel panics.
- **Always run `nvgpu-brokerd` inside a single self-cleaning command/script** with a `trap` that shuts down clients (e.g., `wineserver -k && wineserver -w`) first, sends `SIGTERM`, waits for exit, and verifies:
  - `[gsp] GSP RISC-V halted cleanly (CPUCTL=0x000002a0)`
  - `[broker] Exited cleanly.`
  Never leave `nvgpu-brokerd` running across separate agent tool calls or turns.
- **Preserve kext DART-safety invariants** in `kext/NVGPUDriver.cpp` and `kext/NVGPUUserClient.cpp`:
  - Keep `BME=0` at boot, probe, hotplug, wake, and post-FLR.
  - On `clientDied()`, sleep, or dirty `clientClose()`, call `quiesceDevice(true)` (disable IRQs → `BME=0` → config flush → 5 ms drain → PCIe FLR keeping `BME=0`) **before** calling `releaseAllDMABuffers()`.
- Companion repos (expected as siblings):
  - `../mesa-nvk-macos` — Mesa NVK/NAK Vulkan driver connecting to `nvgpu-brokerd`.
  - `../win-stack` — Wine/Sikarugir launchers and Wine builtin `nvcuda.dll` + macOS `x86_64` Unix-callout `nvcuda.so` connecting directly to `/tmp/nvgpu_rtx5070.sock` via `libnvgpu_compute.dylib` (loopback TCP CUDA RPC removed).

## Building

### Kext + Userspace
```bash
make clean verify   # builds arm64e kext + universal userspace libs/CLI, runs scripts/verify_kext.sh
# Individual targets:
make kext
make userspace
make verify
```

### Compute Stack + Multi-Process Broker
```bash
make -C compute
```
Produces in `compute/build/`:
- `libnvgpu_compute.dylib` (Universal `arm64` + `x86_64`)
- `nvgpu-brokerd` (zero-copy `shm` + Unix socket `/tmp/nvgpu_rtx5070.sock`; no TCP listener)
- `nvgpu-boot`, `nvgpu-ce-test`, `nvgpu-compute-test`, `nvgpu-3d-test`

### Installing `NVGPUDirect.kext`
Requires reduced security / SIP configured for third-party kexts on Apple Silicon and a reboot to activate the Auxiliary Kernel Collection:
```bash
sudo sh scripts/install_kext.sh
# After reboot, confirm active version:
kextstat | grep NVGPUDirect
```

## Running & Testing

- **PCIe / BAR inspection (no broker required):**
  ```bash
  ./build/nvgpu-ctl
  ```
- **Standalone hardware tests** (stop `nvgpu-brokerd` first — kext client ownership is exclusive):
  ```bash
  ./compute/build/nvgpu-boot
  ./compute/build/nvgpu-ce-test
  ./compute/build/nvgpu-compute-test
  ./compute/build/nvgpu-3d-test
  ```
- **Multi-process broker (self-cleaning pattern):**
  ```bash
  #!/usr/bin/env bash
  set -euo pipefail
  LOG=/tmp/nvgpu_broker.log
  rm -f "$LOG" /tmp/nvgpu_rtx5070.sock
  ./compute/build/nvgpu-brokerd >"$LOG" 2>&1 &
  BROKER_PID=$!
  cleanup() {
    kill -TERM "$BROKER_PID" 2>/dev/null || true
    wait "$BROKER_PID" 2>/dev/null || true
    tail -n 10 "$LOG"
  }
  trap cleanup EXIT INT TERM
  # Wait for "READY on", run tests, exit cleanly to trigger SIGTERM + GSP halt
  ```
