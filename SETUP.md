# Apple Silicon (macOS 15.6) Setup & Installation Guide

Because `NVGPUDirect.kext` is an **ad-hoc / self-signed `arm64e` kernel extension**, Apple Silicon's default *Full Security* + SIP policy will reject it until you lower your Mac's local boot policy in Recovery OS (1TR).

---

## Step 1: Lower Boot Security & Allow Self-Signed Kexts (Recovery OS / 1TR)

1. **Shut down** your MacBook Pro completely.
2. Press and **hold the Power button** until *"Loading startup options"* appears.
3. Click **Options → Continue**, select your admin account, and authenticate.
4. Open **Utilities → Startup Security Utility**:
   - Select your macOS disk → **Security Policy...**
   - Choose **Reduced Security**
   - Check **"Allow user management of kernel extensions from identified developers"**
   - Click **OK** and authenticate.
5. Open **Utilities → Terminal** and disable SIP's kext-signing check while **keeping all other SIP protections enabled** (Filesystem Protections, Signed System Volume, `task_for_pid`/Debugging, DTrace, and NVRAM):
   ```bash
   csrutil enable --without kext
   ```
   *(Full `csrutil disable` is also supported. If `kmutil` still rejects ad-hoc signatures after reboot, also drop to Permissive Security in Recovery Terminal via `bputil -a` or `nvram boot-args="amfi_get_out_of_my_way=1"`.)*
6. Reboot back into macOS.

---

## Step 2: Install & Load `NVGPUDirect.kext`

From the project root directory (`nvgpu-apple-kext`):

```bash
make clean && make
sudo sh scripts/install_kext.sh
```

On Apple Silicon, third-party kexts are linked into the **Auxiliary Kernel Collection (AuxKC)** and take effect on reboot:
1. If macOS shows a notification for **System Software Blocked**, open **System Settings → Privacy & Security** and click **Allow** (if prompted).
2. If `kmutil load` reports a reboot is required to activate the rebuilt AuxKC, **reboot once**.

---

## Step 3: Verify Live RTX 5070 Binding & Resources

After reboot (with the ADT-Link UT4G + RTX 5070 connected):

```bash
# Confirm NVGPUDriver matched display@0 (0x10de:0x2f04)
ioreg -c NVGPUDriver -r -l
kmutil showloaded | grep NVGPUDirect

# Inspect full GPU PCIe topology, BARs, DART page size, and MSI/MSI-X vectors
./build/nvgpu-ctl info

# Walk PCI standard + PCIe extended capabilities (including Resizable BAR)
./build/nvgpu-ctl caps

# Map BAR0 directly into userspace and read NVIDIA Blackwell NV_PMC_BOOT registers
./build/nvgpu-ctl regs

# Benchmark direct userspace BAR0 MMIO latency
./build/nvgpu-ctl bar-bench

# Stress-test kernel DART DMA beyond DriverKit's ~1.5 GB ceiling (2 GB in 256 MB chunks)
./build/nvgpu-ctl dma-test 2048 256 alloc
./build/nvgpu-ctl dma-test 2048 256 pin

# Watch primary-ISR MSI/MSI-X telemetry
./build/nvgpu-ctl irq-watch 5

# Test Python direct bindings
python3 userspace/nvgpudirect.py
```

---

## Safety & Rollback

* **Do not hot-unplug** the UT4G while an active DMA transfer is running (the driver handles `willTerminate` cleanly to disable IRQs and reject new calls, but in-flight PCIe bus-master writes on a pulled cable can still fault).
* **Unload & remove kext:**
  ```bash
  sudo kmutil unload -b com.local.driver.NVGPUDirect
  sudo rm -rf /Library/Extensions/NVGPUDirect.kext
  sudo kmutil rebuild
  ```
* **Emergency Recovery (if a kext change ever blocks boot):**
  Boot into Recovery OS → Terminal → run Apple's built-in panic medic:
  ```bash
  kmutil trigger-panic-medic --volume-root "/Volumes/Macintosh HD"
  ```
* **Restore Full Security:** Boot into Recovery OS → `csrutil enable` → Startup Security Utility → **Full Security**.
