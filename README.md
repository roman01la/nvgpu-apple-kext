<p align="center">
  <img src="assets/nvgpudirect-banner.png" alt="NVGPUDirect — NVIDIA eGPU Stack for Apple Silicon macOS" width="100%" />
</p>

# NVGPUDirect — macOS Apple Silicon Kernel Extension, GSP-RM Compute Stack & Vulkan KMD Bridge for NVIDIA eGPUs

Native macOS `arm64e` kernel extension (`NVGPUDirect.kext`), Universal (`arm64` + `x86_64`) userspace SDK, Blackwell GSP-RM compute/RT/media stack, and multi-process Vulkan KMD bridge (`nvgpu-brokerd`) for external NVIDIA PCIe GPUs on Apple Silicon.

Verified on an **NVIDIA GeForce RTX 5070 (Blackwell `GB205`, `0x10de:0x2f04`, 12 GB GDDR7)** connected over **USB4 / PCIe Gen4 x4** on macOS 15.6 Apple Silicon.

This repository is the **main entry point** for the four-repo stack:

* **`nvgpu-apple-kext`** *(this repo)* — `NVGPUDirect.kext` (dynamic PCIe Resizable BAR up to 4096 MB + `didTerminate` hot-unplug fix + `NVGPUHDADriver` PCIe Function `.1` HDA audio driver), GSP-RM firmware loader, bare-metal CUDA 13 & compute/RT/display runtime (`libnvgpu_compute.dylib`, `libcudart.dylib`, `libcublas.dylib`), external HDMI/DisplayPort monitor scanout & `ScreenCaptureKit` desktop extender (`nvgpu-desktop`), CoreAudio HAL plug-in (`NVGPUAudio.driver` + `nvgpu-audiod`), and multi-process broker (`nvgpu-brokerd`).
* **[`nvidia-linux-icd`](https://github.com/roman01la/nvidia-linux-icd)** — Hypervisor.framework ARM64 Linux micro-VM (`nv-vm`) + `nvbridge.ko` running the official NVIDIA 620.85.02 ARM64 Vulkan ICD, native ARM64 VKD3D-Proton 3.2 (Windows DX12 gaming with DLSS 4 + 2×–4× Multi-Frame Generation + Reflex + 75 Vulkan extensions), Blackwell 9th-Gen hardware `NVENC`/`NVDEC` + macOS `VideoToolbox` (`libnvgpu_videotoolbox.dylib`), Linux CUDA 13 / PyTorch / Triton compute mode, and universal `libcuda.dylib`.
* **[`win-stack`](https://github.com/roman01la/win-stack)** — Non-destructive Wine/Sikarugir launchers, `d3d12-vm-proxy`, `vk-arm64-thunk`, `hags-shim`, `nvngx`, DXVK/VKD3D-Proton/NVAPI layout, and Wine 11 builtin PE `nvcuda.dll` + `x86_64-unix/nvcuda.so` CUDA shim.
* **[`nvgpu-installer`](https://github.com/roman01la/nvgpu-installer)** — Self-contained macOS `.pkg` installer, `nvgpu` CLI, and zero-Terminal **NVGPU Monitor** menu-bar app (auto-detected Wine Steam wrappers & games, CUDA 13 compute controls, IOKit sleep protection, and live MetalFX / Laptop 2× FG / HUD controls).

> **Quick Install (`.pkg` Release — Zero Toolchain Required):** Download **[`NVGPU-macOS-1.3.0-macOS15-arm64.pkg`](https://github.com/roman01la/nvgpu-apple-kext/releases/latest)** to install everything without Homebrew, Xcode, or Rust:
> 1. One-time Recovery OS setup: **Reduced Security** (allow user-managed kexts) + `csrutil enable --without kext` (keeps SIP enabled; `csrutil disable` also works).
> 2. Install `NVGPU-macOS-1.3.0-macOS15-arm64.pkg` and reboot once to load `NVGPUDirect.kext`.
> 3. **NVGPU Monitor** launches automatically in your macOS menu bar, **automatically runs initial NVIDIA 620.85.02 runtime & GSP firmware setup on first launch**, supports manual & automatic self-updates, and lets you click **Launch Steam on eGPU** or **Launch Game on eGPU ▸** (with live toggles for MetalFX Upscaling, Laptop 2× Frame Generation, and the HUD overlay).

---

## Tested Games

Measured on **Apple M2 Max** (macOS 15.6, Rosetta 2 + Wine 11) + **GeForce RTX 5070 (`12 GB GDDR7`)** over **USB4 (`PCIe Gen4 x4`)** with internal display loopback (`VSync Off`, raw native rendering with no upscaling or frame generation unless noted):

| Game (DirectX 12) | Resolution & Preset | FPS |
|---|---|---|
| *Grand Theft Auto V Enhanced* | `1728×1080` High, Native `1:1` TAA | **103.0–103.8 avg** (`99.1–137.4` across 5 passes, `105.4–106.3` median, up to `57.4` 1% low) |
| *Grand Theft Auto V Enhanced* | `1728×1080` Very High RT (Hardware RT), Native `1:1` TAA | **70.6 avg** (`63.0–88.9` across 5 passes, `75.5` median, `34.6` 1% low) |
| *Metro Exodus Enhanced Edition* | `1920×1200` Extreme (Hardware RT), Native `1:1` | **76.1 avg** (`40.5` 1% low, built-in bench) |
| *Red Dead Redemption 2* | `1728×1080` High / Ultra Textures, Native `1:1` TAA | **59.7 avg** (`40.9–78.8` across 5 passes) |
| *S.T.A.L.K.E.R. 2: Heart of Chornobyl* | `1728×1117` Epic, Native `100%` TAA | **56.4–57.5 avg** (`54.4–59.3` range; **97–101** with DLSS Quality + 2× FG) |
| *Cyberpunk 2077* | `1728×1117` Ray Tracing: Ultra, DLSS Quality (no FG) | **57–59 avg** (`41.3` min / `77.6` max, built-in bench) |

---

## Stack Architecture

```mermaid
flowchart TB
    subgraph Compute["CUDA 13 & AI Compute (macOS & Compute VM)"]
        PYTORCH["PyTorch · Triton · ComfyUI · vLLM<br/>& Universal libcuda.dylib (arm64 + x86_64)"]
        BM_CUDA["Bare-Metal CUDA 13 & Hybrid Metal<br/>(libcudart · libcublas · cuBLASLt · llama.cpp)"]
    end

    subgraph Win["Windows x86_64 (Rosetta 2 + Sikarugir / Wine 11)"]
        GAME["Steam / DX11 / DX12 / Vulkan / CUDA Games"]
        D3D12_VM["d3d12-vm-proxy (Wine builtin PE)<br/>d3d12.dll / d3d12core.dll → d3d12core.so"]
        DX["DXVK 3.2.1 · DXVK-NVAPI v0.9.3 · Open-Source Authenticode nvngx"]
        THUNK["vk-arm64-thunk + hags-shim<br/>MetalFX SpatialScaler · 2× Mac-FG · NV_HUD · Rosetta P-Core QoS"]
        CUDA_PE["nvcuda.dll (Wine builtin PE, nvcuda=b)<br/>→ x86_64-unix/nvcuda.so → libcuda.dylib"]
        GAME --> D3D12_VM
        GAME --> DX --> THUNK
        GAME --> CUDA_PE
    end

    NV_VM["nv-vm (nvidia-linux-icd · ARM64 Linux Micro-VM)<br/>Official NVIDIA 620.85.02 ARM64 Vulkan + CUDA 13 + Native ARM64 VKD3D-Proton 3.2"]
    PYTORCH --> NV_VM
    D3D12_VM -->|"256 KiB ping-pong shm rings + sem_pool"| NV_VM
    THUNK -->|"Direct shm RPCs + WSI"| NV_VM
    CUDA_PE --> NV_VM

    BROKER["nvgpu-brokerd (multi-process GPU broker)<br/>/tmp/nvgpu_rtx5070.sock + 256 KiB shm submit ring & sem_pool"]
    BM_CUDA -->|"libnvgpu_compute.dylib (sm_120 Tensor Cores + CE DMA)"| BROKER

    KEXT["NVGPUDirect.kext v1.3.0 (arm64e)<br/>BAR0/ReBAR BAR1 (up to 4 GB)/BAR2, DART DMA, primary ISR, PCIe HDA, FLR"]
    NV_VM -->|"Stage-2 BAR0/BAR1/BAR2 passthrough"| KEXT
    BROKER --> KEXT

    HW["USB4 / TB4 PCIe Gen4 x4 (e.g. ADT-Link UT4G)<br/>→ RTX 50-Series Blackwell GPU"]
    KEXT --> HW

    NV_VM -.->|"2:1 YCoCg-422 compute readback + Metal blit"| DISP["Built-in / macOS Display"]
    HW -.->|"nvgpu-desktop DP/HDMI scanout + HDA audio"| EXT_DISP["External HDMI / DP Monitor + Audio"]
```

---

## Why a Kernel Extension Instead of DriverKit?

| Capability | `PCIDriverKit` (`.dext`) | `NVGPUDirect.kext` (`.kext`) |
|---|---|---|
| Active DMA pool ceiling | ~1.5 GB / ~64k maps | Direct kernel `IODMACommand` + device `IODARTMapper` (no DriverKit 1.5 GB cap) |
| Interrupt latency | Userspace GCD dispatch | Primary hardware ISR (`IOFilterInterruptEventSource`) + lock-free shared telemetry page + optional in-ISR MMIO ack |
| BAR & ROM mapping | Limited by `dext` ABI | Direct zero-copy mapping of BAR0 (64 MB MMIO), BAR1 (256 MB–4096 MB ReBAR WC VRAM), BAR3 (32 MB RAMIN), ROM (512 KB VBIOS) |
| Userspace zero-copy DMA | Bounce/descriptor limits | Arbitrary `mmap`/`malloc` buffer pinning via `IOMemoryDescriptor::withAddressRange` + full 64-bit IOVA scatter-gather lists |
| PCIe config & resets | Restricted | Full 4 KB extended config space (`0x000..0xFFF`), Function-Level Reset (FLR), Hot Reset |

---

## Complete Hardware, Software & Gaming Setup Guide

### 1. Hardware Setup

#### Parts List
* **Host Mac:** Apple Silicon Mac running **macOS 15.x** (verified on M2 Max, macOS 15.6).
* **USB4 / Thunderbolt 4 PCIe Dock:** ASM2464PD-based open-frame dock (e.g., **ADT-Link UT4G** — recommended for PCIe Gen4 x4 bandwidth over USB4).
* **GPU:** External NVIDIA Blackwell PCIe GPU (verified on **GeForce RTX 5070 `GB205`, `0x10de:0x2f04`, 12 GB GDDR7**).
* **Power Supply:** ATX PSU with sufficient wattage for the GPU and the required **12VHPWR / 12V-2x6** (or PCIe 8-pin adapter) power cable.
* **Cable:** Certified **40 Gbps USB4** cable (0.8 m or shorter recommended for signal integrity).

#### Assembly & Power-On Order
1. Seat the RTX 5070 firmly into the dock's PCIe x16 slot and connect the ATX PSU GPU power cable(s) plus dock ATX/24-pin power if required by your dock.
2. **Power on the PSU / dock first**, wait 1–2 seconds for GPU standby power to stabilize, then plug the USB4 cable directly into a Mac USB4/Thunderbolt port (avoid hubs).
3. Confirm macOS sees the PCIe device on the USB4 bus (before the kext is installed it will appear as an unclaimed display device):
   ```bash
   ioreg -p IOService -l | grep -E "10de|2f04|display@0"
   ```

#### Display & Audio Routing
* **macOS built-in displays** use shared host memory (`2:1 YCoCg-422` compute readback) and a GPU blit to the Metal drawable.
* **External GPU HDMI / DisplayPort connectors** support direct hardware scanout (`NVCA70_DISPLAY` + DP link training / HDMI serializer + `0xCA7A` hardware cursor) and macOS desktop extension via `nvgpu desktop` (`CGVirtualDisplay` + `ScreenCaptureKit` + `0xCAB5` Copy Engine dirty-rect DMA up to 4K60 / 144 Hz+), plus 48 kHz stereo PCM audio over DisplayPort/HDMI via `nvgpu sound on` (`NVGPUHDADriver` + `NVGPUAudio.driver` + `nvgpu-audiod`).

#### Hardware Safety Rules
* **Never hot-unplug** the USB4 cable while `nv-vm`, `nvgpu-brokerd`, or any DMA transfer is active.
* **Avoid macOS sleep/wake** while the eGPU is initialized (`NVGPU Monitor.app` intercepts sleep via `IORegisterForSystemPower` and halts `nv-vm` / `nvgpu-brokerd` cleanly with `SIGTERM`; if running manually, stop sessions with `SIGTERM` before sleeping or disconnecting).

---

### 2. macOS Prerequisites & Recovery OS Boot Security

#### Install Toolchains & Dependencies
```bash
# Xcode Command Line Tools (or full Xcode)
xcode-select --install

# Rosetta 2 (required for Wine / x86_64 Windows games)
softwareupdate --install-rosetta --agree-to-license

# Homebrew build tools
brew install zstd glslang vulkan-loader vulkan-tools mingw-w64 meson ninja zig
```

#### Lower Boot Security & Allow Self-Signed Kexts (Required for `NVGPUDirect.kext`)
Because `NVGPUDirect.kext` is an ad-hoc/self-signed `arm64e` kernel extension, you must lower local boot security and disable SIP's kext-signing check in **Recovery OS (1TR)** before installing it (keeping the rest of SIP enabled):

1. Shut down your Mac completely, then **press and hold the Power button** until *"Loading startup options"* appears.
2. Open **Options → Continue**, authenticate, then open **Utilities → Startup Security Utility** → select your macOS disk → **Security Policy...**:
   * Choose **Reduced Security**
   * Enable **"Allow user management of kernel extensions from identified developers"**
3. Open **Utilities → Terminal** and run:
   ```bash
   csrutil enable --without kext
   ```
   *(Keeps SIP Filesystem, Signed System Volume, Debugging/`task_for_pid`, DTrace, and NVRAM protections enabled; full `csrutil disable` also works.)*
4. Reboot back into macOS. See [SETUP.md](SETUP.md) for full details and troubleshooting.

---

### 3. Step-by-Step Software Setup

#### Step A: Clone All Four Repositories Side-by-Side
Keep all four repositories as sibling directories so default relative paths (`../nvgpu-apple-kext`, `../nvidia-linux-icd`, `../win-stack`) work without extra flags:

```bash
mkdir -p "$HOME/egpu" && cd "$HOME/egpu"
git clone https://github.com/roman01la/nvgpu-apple-kext.git
git clone https://github.com/roman01la/nvidia-linux-icd.git
git clone https://github.com/roman01la/win-stack.git
git clone https://github.com/roman01la/nvgpu-installer.git
```

#### Step B: Build & Install `NVGPUDirect.kext` v1.3.0
```bash
cd "$HOME/egpu/nvgpu-apple-kext"
make clean && make && make verify
sudo sh scripts/install_kext.sh
```
Approve the prompt in **System Settings → Privacy & Security** if shown, then **reboot once** to activate the rebuilt AuxKC.

After reboot (with the eGPU powered on and connected):
```bash
kextstat | grep NVGPUDirect
./build/nvgpu-ctl info
./build/nvgpu-ctl regs
```
For extended capability, BAR0 latency, DMA stress (`dma-test`), and ISR checks, see [SETUP.md](SETUP.md).

#### Step C: Extract Proprietary NVIDIA GSP-RM Firmware
Proprietary NVIDIA firmware is **not** committed to this repo. Place the two inputs under `compute/`:
1. `compute/ref/open-gpu-kernel-modules` — checkout of NVIDIA's open GPU kernel modules containing generated bindata C files (`src/nvidia/generated/g_bindata_kgspGetBinArchiveGspRmFmcGfwProdSigned_GB202.c` and `g_bindata_kgspGetBinArchiveGspRmBoot_GB202.c`).
2. `compute/firmware/driver.run` — NVIDIA Linux driver installer (e.g., `NVIDIA-Linux-aarch64-620.85.02.run`).

Then run:
```bash
cd "$HOME/egpu/nvgpu-apple-kext"
python3 compute/scripts/extract_firmware.py
```
This populates `compute/firmware/` with:
* `gb202_boot_desc.bin`, `gb202_boot_image.bin`
* `gb202_fmc_hash.bin`, `gb202_fmc_image.bin`, `gb202_fmc_pkey.bin`, `gb202_fmc_sig.bin`
* `gsp_ga10x.bin`, `ucodes_ga10x.bin`

*(If you store firmware elsewhere, set `NVGPU_FW_DIR=/path/to/firmware`.)*

#### Step D: Build Compute Runtime & Multi-Process Broker
```bash
cd "$HOME/egpu/nvgpu-apple-kext"
make -C compute

# Smoke test GSP-RM boot and native CUDA 13 runtime (offline check)
./compute/build/nvgpu-boot
make -C compute cuda-check
```
Rebuild the library, broker and sibling clients together. Protocol v3 assigns up to 14 disjoint 64 GiB VA windows. Pressure probes do not reserve a window. Device loss requires restarting the broker and affected clients.

See [compute verification](compute/README.md#verification) for driver checks. `make verify` checks build artifacts. Run `sh scripts/verify_kext.sh /Library/Extensions/NVGPUDirect.kext` separately for deployment diagnostics. An ad-hoc build does not establish macOS approval.

#### Step E: Set Up `nvidia-linux-icd` & `win-stack` (Windows Steam / DX11 / DX12 / Vulkan / CUDA)
1. **Universal Vulkan-Loader:** Ensure a Universal (`arm64` + `x86_64`) Khronos Vulkan-Loader is available for Rosetta 2 `x86_64` processes (e.g., `/usr/local/lib/libvulkan.dylib`).
2. **Sikarugir Steam wrapper:** Install Sikarugir and Steam at `$HOME/Applications/Sikarugir/Steam.app` (the `sikarugir-rtx5070` launcher is **non-destructive** and never edits the app bundle).
3. **Populate third-party runtime DLLs** under `win-stack/d3d12-vm-dlls/` (excluded from git):
   * `x86_64-windows/`:
     * **DXVK 3.2.1:** `d3d8.dll`, `d3d9.dll`, `d3d10core.dll`, `d3d11.dll`, `dxgi.dll`
     * **DXVK-NVAPI v0.9.3:** `nvapi64.dll`, `nvofapi64.dll`
   * `i386-windows/`:
     * **DXVK 3.2.1** (`d3d8.dll`, `d3d9.dll`, `d3d10core.dll`, `d3d11.dll`, `dxgi.dll`) and **DXVK-NVAPI v0.9.3** (`nvapi.dll`)
4. **Build `nvidia-linux-icd` (official NVIDIA 620.85.02 VM + native ARM64 VKD3D-Proton 3.2) and `win-stack` components:**
   ```bash
   # Build Hypervisor.framework VM + guest NVIDIA/VKD3D-Proton initrd (see nvidia-linux-icd/README.md for guest blobs)
   cd "$HOME/egpu/nvidia-linux-icd"
   make build/nv-vm daemon-assets

   # Build Vulkan thunk, D3D12-in-VM proxy, HAGS/QoS shim, Authenticode NGX loader, CUDA shim, and tests
   cd "$HOME/egpu/win-stack"
   make thunk && make install-d3d12-proxy
   make shim && make install-shim
   make hags ngx tests
   ```
   This installs into `d3d12-vm-dlls/`:
   * `x86_64-windows/d3d12.dll`, `d3d12core.dll` + `x86_64-unix/d3d12core.so` (`d3d12-vm-proxy`)
   * `x86_64-windows/nvngx.dll`, `_nvngx.dll`, `ngx_root.cer` (Authenticode-signed open-source NGX core loader)
   * `x86_64-windows/nvcuda.dll` + `x86_64-unix/nvcuda.so` (Wine 11 builtin PE CUDA shim linking `libnvgpu_compute.dylib`)

*(See [`win-stack/README.md`](https://github.com/roman01la/win-stack#readme) and [`nvgpu-installer/README.md`](https://github.com/roman01la/nvgpu-installer#readme) for `.pkg` packaging details.)*

---

### 4. Running Games, Compute & Verification

#### Bare-Metal CUDA 13 & Compute VM (PyTorch / Triton / cuBLAS / Hybrid Metal)
```bash
# Live bare-metal CUDA 13 + sm_120 Tensor Core verification (self-cleaning nvgpu-brokerd)
cd "$HOME/egpu/nvgpu-apple-kext"
make -C compute cuda-hardware

# Or via the unified nvgpu CLI (from nvgpu-installer):
nvgpu compute init
nvgpu python -c "import torch; print(torch.cuda.get_device_name(0), torch.__version__)"
```

#### Windows Steam / DX11 / DX12 / Vulkan / CUDA (via `win-stack` or `nvgpu`)
`sikarugir-rtx5070` (or `nvgpu run --steam` from `nvgpu-installer`) automatically starts or reuses `nv-vm`, derives per-game persistent shader caches (`~/.cache/nvidia-linux-icd/glcache_<game>.pack`), stages Authenticode-signed NGX DLLs, sets all Wine/Vulkan/DLL overrides without modifying `Steam.app`, waits for `wineserver -w`, and halts GSP cleanly via `SIGTERM` on exit:

```bash
cd "$HOME/egpu/win-stack"

# Launch Steam on the RTX 5070
./sikarugir-rtx5070 --steam

# Launch a specific Steam appid directly
./sikarugir-rtx5070 --steam-app <appid>

# Verification tests (DX11, DX12, NVAPI, Optical Flow)
python3 tests/run_dx.py dx11
python3 tests/run_dx.py dx12
python3 tests/run_dx.py nvapi
python3 tests/run_dx.py nvofapi
```

#### Key Environment Variables (`sikarugir-rtx5070` / `nvgpu`)

| Variable | Default | Purpose |
|---|---|---|
| `NV_GLCACHE_FILE` | auto per-game (`~/.cache/nvidia-linux-icd/glcache_<slug>.pack`) | Persistent NVIDIA `GLCache` + `vkd3d-proton` shader cache pack |
| `NV_HUD` | `off` | Zero-RTX-cost Metal overlay (`1`, `tl`, `tr`, `bl`, `br`); also live-configurable via `NVGPU Monitor.app` |
| `NVGPU_METALFX_UPSCALE` | `auto` | MetalFX SpatialScaler upscaling (`auto`, `dlss`, `2x`, `WxH`, `0`/`off`) |
| `NVGPU_METALFX_CAS` | `auto` | DLSS-aware Contrast Adaptive Sharpening (`auto` or `0.0`..`1.0`) |
| `NVGPU_MAC_FG` | `auto` | Apple Silicon 2× optical-flow Frame Generation (`auto`, `1`/`on`, `0`/`off`) |
| `SIKARUGIR_APP` | `$HOME/Applications/Sikarugir/Steam.app` | Path to Sikarugir Steam wrapper |
| `WINEPREFIX` | `$SIKARUGIR_APP/Contents/SharedSupport/prefix` | Wine prefix directory |
| `DLL_ROOT` | `./d3d12-vm-dlls` | Directory holding `x86_64-windows`, `x86_64-unix`, and `i386-windows` overrides |
| `NVGPU_REBAR_MB` | `auto` (up to `4096`) | Target BAR1 Resizable BAR size in MiB (`auto` tries `4096 → 2048 → 1024 → 512`; set `0` to keep firmware default) |
| `NVGPU_NO_BAR1` | unset | Disable WC BAR1 with `1` (native `nvgpu-brokerd`). |
| `NVGPU_REMOTE_BAR1` | enabled (`1`) | Remote multi-PD0 WC BAR1 pool on `nvgpu-brokerd`; set `0` (or `NVGPU_NO_BAR1=1`) to disable. |
| `NVGPU_WSI_DEDICATED_CE` | enabled (`1`) | Routes `nvgpu-brokerd` dedicated blit channels onto async `COPY4` (`et=13`, `pce=0x3`), leaving uploads on `COPY5` (`et=14`, `pce=0xc`). |
| `NVGPU_OPT_LAZY_BAR1_FLUSH` | enabled (`1`) | Skips synchronous USB4 BAR1 MMIO readbacks on copy-only channels and shadowed BAR1 allocations. |
| `NVGPU_BATCH_SUBMIT_RING` | enabled (`1`) | Coalesces `COPY5` upload + `GR0` exec submits into one shared-memory submit-ring publish and wake on `nvgpu-brokerd`. |
| `DXVK_NVAPI_GPU_ARCH` | `GB200` | Architecture reported by DXVK-NVAPI |

---

### 5. Safe Shutdown, Troubleshooting & Rollback

#### Safe Shutdown Rule (DART Protection)
* **Never run `kill -9` on `nv-vm` or `nvgpu-brokerd`.** Always terminate with `SIGTERM` (e.g., **NVGPU Monitor → Stop eGPU Safely**, `kill -TERM <pid>`, `wineserver -k`, or `Ctrl+C` in `sikarugir-rtx5070`) so GSP-RM halts cleanly and DMA mappings tear down before exit.
* Verify clean GSP RISC-V halt in the VM or broker log:
  ```bash
  grep -E "CPUCTL=|Exited cleanly" /tmp/nvvm_vkd.log /tmp/nvgpu_broker.log 2>/dev/null
  # Expected: [gsp] GSP RISC-V halted cleanly (CPUCTL=0x00000410 MAILBOX0=0x80000000)
  ```

#### Common Gotchas
* **Wrong DLL loaded in Wine:** Builtin PE overrides (`d3d12.dll`, `d3d12core.dll`, `dxgi.dll`, `d3d11.dll`, `nvcuda.dll`) carry the `Wine builtin DLL` header and load via `WINEDLLPATH`, while `nvngx.dll` / `_nvngx.dll` carry an Authenticode signature registered in the Wine prefix root store by `sikarugir-rtx5070` / `nvgpu_session.py`.

#### Uninstall & Panic Recovery
```bash
# Unload and remove NVGPUDirect.kext
sudo kmutil unload -b com.local.driver.NVGPUDirect
sudo rm -rf /Library/Extensions/NVGPUDirect.kext
sudo kmutil rebuild
```
If a kext change ever prevents booting, boot into **Recovery OS → Terminal** and run:
```bash
kmutil trigger-panic-medic --volume-root "/Volumes/Macintosh HD"
```
See [SETUP.md](SETUP.md) for restoring SIP and Full Security.

---

## Repository Layout

* `include/nvgpu_shared.h` — Shared kernel ↔ userspace ABI (`NVGPUDeviceInfo`, `NVGPUDMABufferInfo`, `NVGPUDMASegment`, `NVGPUSharedIRQPage`, selectors).
* `kext/` — `arm64e` IOKit kernel extension (`NVGPUDriver`, `NVGPUUserClient`, `Info.plist`).
* `userspace/` — Universal C client library (`libnvgpudirect.dylib`), CLI tool (`nvgpu-ctl`), and Python `ctypes` bindings (`nvgpudirect.py`).
* `compute/` — Userspace Blackwell GPU driver & runtime stack (see [compute/README.md](compute/README.md)):
  * **GSP-RM & MMU (`compute/src/nvgpu_gsp.c`, `nvgpu_rm.c`):** FSP Chain-of-Trust boot, GSP-RM RPCs, 57-bit MMU v3 page tables (`2 MiB` / `64 KiB` / `4 KiB`, WC BAR1 page-table pool, pure HW HubMMU TLB invalidation), `CE_GET_CE_PCE_MASK` hardware LCE→PCE discovery, multi-PD0 ReBAR BAR1 WC aperture, and DART-safe shutdown/FLR guards.
  * **Compute Runtime & Native CUDA 13 (`compute/src/nvgpu_compute.c`, `compute/cuda/`):** Golden GR context, dual-CE async Copy Engine streams, ReBAR BAR1 QMD/CB0/graph arenas, N-segment & copy-segmented CUDA Graphs, RUSD PMU telemetry, Falcon media channel helpers, and bare-metal ARM64 CUDA 13 (`libcudart.dylib`, `libcublas.dylib` + `cuBLASLt` over `nvgpu_tc_sm120.cubin`, and `CUDA0+MTL0` hybrid Metal execution).
  * **Display diagnostics** probe HDMI/DisplayPort. Scanout and VRR return unsupported.
  * **GPU KMD Bridge & Multi-Process Broker (`compute/src/nvgpu_vk.c`, `nvgpu_vk_remote.c`, `nvgpu_brokerd.c`):** Backend library (`libnvgpu_compute.dylib`) and zero-copy `AF_UNIX` + shared-memory GPU broker daemon powering bare-metal CUDA 13 and concurrent GPU engine clients on macOS.
* `scripts/` — `verify_kext.sh` (`kmutil` symbol & diagnostics check) and `install_kext.sh`.
* `SETUP.md` — Detailed Apple Silicon Recovery OS, SIP, AuxKC installation, testing, and rollback instructions.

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
