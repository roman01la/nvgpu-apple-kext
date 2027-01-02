/*
 * NVGPUDriver.cpp
 *
 * Kernel-space PCIe driver for NVIDIA GPUs over USB4/Thunderbolt on Apple Silicon.
 * Features:
 *   - Full BAR0/BAR1/BAR3/ROM discovery & kernel mapping
 *   - Dedicated IODARTMapper acquisition for maximum kernel DMA window
 *   - Full multi-vector MSI-X allocation via IOPCIDevice::configureInterrupts()
 *     with primary-ISR IOFilterInterruptEventSource telemetry & optional MMIO ack
 *   - Spec-compliant PCIe MPS (root-to-endpoint path) and MRRS (up to 4096 B) tuning
 *   - Clean hot-unplug termination safety
 */

#include "NVGPUDriver.hpp"
#include "NVGPUUserClient.hpp"

#include <IOKit/IOLib.h>
#include <IOKit/pci/IOPCIFamilyDefinitions.h>
#include <mach/mach_time.h>

#define super IOService
OSDefineMetaClassAndStructors(NVGPUDriver, IOService)

static const char *kLogPrefix = "NVGPUDirect";

enum {
    kNVGPUPowerStateOff   = 0,
    kNVGPUPowerStateOn    = 1,
    kNVGPUPowerStateCount = 2
};

static IOPMPowerState gNVGPUPowerStates[kNVGPUPowerStateCount] = {
    { kIOPMPowerStateVersion1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    { kIOPMPowerStateVersion1, kIOPMDeviceUsable | kIOPMPowerOn, kIOPMPowerOn, kIOPMPowerOn,
      0, 0, 0, 0, 0, 0, 0, 0 }
};

static inline uint32_t pcieSizeCodeToBytes(uint32_t code) {
    if (code > 5) {
        return 128;
    }
    return 128U << code;
}

static inline int pcieBytesToSizeCode(uint32_t bytes) {
    switch (bytes) {
        case 128:  return 0;
        case 256:  return 1;
        case 512:  return 2;
        case 1024: return 3;
        case 2048: return 4;
        case 4096: return 5;
        default:   return -1;
    }
}

bool NVGPUDriver::init(OSDictionary *dictionary) {
    if (!super::init(dictionary)) {
        return false;
    }

    fPCIDevice = nullptr;
    fIOMapper = nullptr;
    fWorkLoop = nullptr;
    fClientLock = nullptr;
    fMMIOLock = nullptr;
    fResetLock = nullptr;
    fNumBars = 0;
    fSharedIRQMem = nullptr;
    fSharedIRQPage = nullptr;
    fNumIRQVectors = 0;
    fIRQType = 0;
    fMSIXTableSize = 0;
    fNotifyClient = nullptr;
    fActiveClientCount = 0;
    fGlobalActiveDMACount = 0;
    fBusLeadEnabled = 0;
    fTerminated = 0;
    fPMInited = false;
    fDartPageSize = PAGE_SIZE;

    fOrigBarsCaptured = false;
    fOrigBar1Pci = fOrigBar1Cpu = fOrigBar1Len = 0;
    fOrigBar2Pci = fOrigBar2Cpu = fOrigBar2Len = 0;
    fActiveRebarValid = false;
    fActiveRebarCtrlOff = 0;
    fActiveRebarSizeCode = 0;
    fActiveBar1Pci = fActiveBar1Cpu = fActiveBar1Len = 0;
    fActiveBar2Pci = fActiveBar2Cpu = fActiveBar2Len = 0;
    fActiveWinBasePci = fActiveWinEndPci = 0;

    for (uint32_t i = 0; i < NVGPU_MAX_BARS; i++) {
        fBarMaps[i] = nullptr;
        fCustomBarMem[i] = nullptr;
    }
    for (uint32_t i = 0; i < NVGPU_MAX_IRQ_VECTORS; i++) {
        fIRQSources[i] = nullptr;
        fIRQSourceIndices[i] = -1;
        fIRQAck[i].enabled = 0;
        fIRQAck[i].offset = 0;
        fIRQAck[i].value = 0;
    }

    return true;
}

IOService *NVGPUDriver::probe(IOService *provider, SInt32 *score) {
    IOPCIDevice *pci = OSDynamicCast(IOPCIDevice, provider);
    if (!pci) {
        return nullptr;
    }

    uint16_t vendor = pci->configRead16(kIOPCIConfigVendorID);
    uint16_t device = pci->configRead16(kIOPCIConfigDeviceID);
    if (vendor != 0x10de || !nvgpu_is_blackwell_gb20x_device(device)) {
        return nullptr;
    }

    IOLog("%s: probe matched NVIDIA PCIe device 0x%04x:0x%04x at %u:%u:%u\n",
          kLogPrefix, vendor, device,
          pci->getBusNumber(), pci->getDeviceNumber(), pci->getFunctionNumber());

    return super::probe(provider, score);
}

bool NVGPUDriver::start(IOService *provider) {
    if (!super::start(provider)) {
        return false;
    }

    fPCIDevice = OSDynamicCast(IOPCIDevice, provider);
    if (!fPCIDevice) {
        IOLog("%s: provider is not an IOPCIDevice\n", kLogPrefix);
        return false;
    }

    if (!fPCIDevice->open(this)) {
        IOLog("%s: failed to open IOPCIDevice\n", kLogPrefix);
        return false;
    }

    fClientLock = IOLockAlloc();
    fMMIOLock = IOLockAlloc();
    fResetLock = IOLockAlloc();
    fWorkLoop = IOWorkLoop::workLoop();
    if (!fClientLock || !fMMIOLock || !fResetLock || !fWorkLoop) {
        IOLog("%s: failed to allocate locks/workloop\n", kLogPrefix);
        stop(provider);
        return false;
    }

    /*
     * DART SAFETY: Explicitly keep PCIe Bus Master (DMA) DISABLED at boot/probe/hotplug!
     * An externally-powered eGPU can retain live GSP RISC-V state across a macOS reboot
     * or sleep/wake; enabling Bus Master before userspace resets the GPU and maps DART
     * buffers causes an immediate AppleT8110DART panic. Userspace explicitly calls
     * setBusControl(true, true) only after DART mappings are ready.
     */
    fPCIDevice->setBusLeadEnable(false);
    fPCIDevice->setMemoryEnable(true);
    (void)fPCIDevice->configRead16(kIOPCIConfigCommand);
    __atomic_store_n(&fBusLeadEnabled, 0, __ATOMIC_RELEASE);

    /*
     * Tune PCIe MPS (to safe minimum supported across root -> USB4 bridges -> GPU)
     * and MRRS (to 4096 B on the GPU) for maximum USB4 DMA payload efficiency.
     */
    NVGPUPCIePathInfo tunedPath;
    IOReturn tuneRet = tunePCIeLink(/* reqMPS */ 0xFFFFFFFFU, /* reqMRRS */ 4096, &tunedPath);
    IOLog("%s: PCIe path tune (ret=0x%x): hops=%u pathMaxMPS=%uB activeMPS=%uB activeMRRS=%uB\n",
          kLogPrefix, tuneRet, tunedPath.num_hops, tunedPath.path_max_mps_bytes,
          tunedPath.active_mps_bytes, tunedPath.active_mrrs_bytes);

    /* Acquire this PCIe device's Apple Silicon IODARTMapper */
    fIOMapper = IOMapper::copyMapperForDevice(fPCIDevice);
    if (fIOMapper) {
        fDartPageSize = fIOMapper->getPageSize();
        IOLog("%s: acquired IOMapper (DART page size = %llu bytes)\n",
              kLogPrefix, (unsigned long long)fDartPageSize);
    } else {
        IOLog("%s: warning: copyMapperForDevice returned nullptr, using system default mapper\n",
              kLogPrefix);
    }

    /* Enumerate all PCIe Device Memory regions (BAR0, BAR1, BAR3, ROM, etc.) */
    uint32_t memCount = fPCIDevice->getDeviceMemoryCount();
    if (memCount > NVGPU_MAX_BARS) {
        memCount = NVGPU_MAX_BARS;
    }
    fNumBars = memCount;

    for (uint32_t i = 0; i < fNumBars; i++) {
        IODeviceMemory *mem = fPCIDevice->getDeviceMemoryWithIndex(i);
        if (mem) {
            IOLog("%s: BAR[%u]: phys=0x%llx len=0x%llx (%llu MB)\n",
                  kLogPrefix, i,
                  (unsigned long long)mem->getPhysicalAddress(),
                  (unsigned long long)mem->getLength(),
                  (unsigned long long)(mem->getLength() / (1024ULL * 1024ULL)));
        }
    }

    /* Map BAR0 permanently in kernel for fast MMIO access and primary-ISR ack support */
    if (fNumBars > 0) {
        fBarMaps[0] = fPCIDevice->mapDeviceMemoryWithIndex(0, kIOMapInhibitCache);
        if (!fBarMaps[0]) {
            IOLog("%s: warning: failed to kernel-map BAR0\n", kLogPrefix);
        }
    }

    /* Allocate lock-free shared IRQ telemetry page (1 page = 16 KB on Apple Silicon) */
    size_t irqPageSize = ((sizeof(NVGPUSharedIRQPage) + PAGE_SIZE - 1) / PAGE_SIZE) * PAGE_SIZE;
    fSharedIRQMem = IOBufferMemoryDescriptor::inTaskWithOptions(
        kernel_task,
        kIODirectionInOut | kIOMemoryKernelUserShared,
        irqPageSize,
        PAGE_SIZE);
    if (!fSharedIRQMem) {
        IOLog("%s: failed to allocate shared IRQ telemetry page\n", kLogPrefix);
        stop(provider);
        return false;
    }

    fSharedIRQPage = reinterpret_cast<NVGPUSharedIRQPage *>(fSharedIRQMem->getBytesNoCopy());
    bzero(fSharedIRQPage, irqPageSize);
    fSharedIRQPage->magic = NVGPU_IRQ_PAGE_MAGIC;
    fSharedIRQPage->version = NVGPU_ABI_VERSION;

    /* Allocate and attach full MSI-X (or fallback MSI) primary-filter interrupt sources */
    setupInterrupts();
    fSharedIRQPage->num_vectors = fNumIRQVectors;

    uint16_t vendor = fPCIDevice->configRead16(kIOPCIConfigVendorID);
    uint16_t device = fPCIDevice->configRead16(kIOPCIConfigDeviceID);
    uint32_t speed = 0, width = 0;
    queryPCIeLinkInfo(&speed, &width);

    IOLog("%s: started for 0x%04x:0x%04x (%u:%u:%u) link=Gen%u x%u bars=%u irqs=%u (type=%u, msix_hw=%u)\n",
          kLogPrefix, vendor, device,
          fPCIDevice->getBusNumber(), fPCIDevice->getDeviceNumber(), fPCIDevice->getFunctionNumber(),
          speed, width, fNumBars, fNumIRQVectors, fIRQType, fMSIXTableSize);

    /* Register with IOKit Power Management so sleep/wake safely quiesces Bus Master DMA */
    PMinit();
    provider->joinPMtree(this);
    registerPowerDriver(this, gNVGPUPowerStates, kNVGPUPowerStateCount);
    fPMInited = true;

    registerService();
    return true;
}

uint32_t NVGPUDriver::collectPCIePath(IOPCIDevice **outDevices, uint32_t maxDevices) const {
    if (!fPCIDevice || !outDevices || maxDevices == 0) {
        return 0;
    }

    uint32_t count = 0;
    outDevices[count++] = fPCIDevice;

    IORegistryEntry *cur = fPCIDevice->getParentEntry(gIOServicePlane);
    while (cur && count < maxDevices) {
        IOPCIDevice *pciParent = OSDynamicCast(IOPCIDevice, cur);
        if (pciParent) {
            outDevices[count++] = pciParent;
        }
        cur = cur->getParentEntry(gIOServicePlane);
    }
    return count;
}

void NVGPUDriver::fillPCIePathInfo(NVGPUPCIePathInfo *pathInfo) const {
    bzero(pathInfo, sizeof(*pathInfo));
    if (!fPCIDevice || isTerminated()) {
        return;
    }

    IOPCIDevice *devs[NVGPU_MAX_PCIE_HOPS];
    uint32_t count = collectPCIePath(devs, NVGPU_MAX_PCIE_HOPS);
    uint32_t minMpss = 4096;

    for (uint32_t i = 0; i < count; i++) {
        IOPCIDevice *d = devs[i];
        NVGPUPCIeHopInfo *h = &pathInfo->hops[i];
        h->vendor_id = d->configRead16(kIOPCIConfigVendorID);
        h->device_id = d->configRead16(kIOPCIConfigDeviceID);
        h->bus = d->getBusNumber();
        h->device = d->getDeviceNumber();
        h->function = d->getFunctionNumber();

        UInt8 expOff = 0;
        if (d->findPCICapability(kIOPCIPCIExpressCapability, &expOff) && expOff != 0) {
            uint32_t devCap = d->configRead32(expOff + 0x04);
            uint16_t devCtl = d->configRead16(expOff + 0x08);
            uint16_t linkSta = d->configRead16(expOff + 0x12);
            h->dev_cap = devCap;
            h->dev_ctl = devCtl;
            h->mpss_bytes = pcieSizeCodeToBytes(devCap & 0x7U);
            h->mps_bytes = pcieSizeCodeToBytes((devCtl >> 5) & 0x7U);
            h->mrrs_bytes = pcieSizeCodeToBytes((devCtl >> 12) & 0x7U);
            h->link_speed = linkSta & 0x000FU;
            h->link_width = (linkSta >> 4) & 0x003FU;

            if (h->mpss_bytes < minMpss) {
                minMpss = h->mpss_bytes;
            }
        } else {
            h->mpss_bytes = 128;
            h->mps_bytes = 128;
            h->mrrs_bytes = 512;
            minMpss = 128;
        }
    }

    pathInfo->num_hops = count;
    pathInfo->path_max_mps_bytes = (count > 0) ? minMpss : 128;
    if (count > 0) {
        pathInfo->active_mps_bytes = pathInfo->hops[0].mps_bytes;
        pathInfo->active_mrrs_bytes = pathInfo->hops[0].mrrs_bytes;
    }
}

/*
 * Safely tune PCIe MPS (uniformly across root -> upstream bridges -> endpoint + sibling funcs)
 * and MRRS (endpoint-local read request size, up to 4096 B).
 *
 * reqMPSBytes:
 *   0           = keep current MPS unchanged
 *   0xFFFFFFFFU = auto-select maximum safe MPS supported by all hops in the path
 *   128..4096   = request specific MPS (clamped to path_max_mps_bytes)
 *
 * reqMRRSBytes:
 *   0           = keep current MRRS unchanged
 *   128..4096   = set endpoint MRRS
 */
IOReturn NVGPUDriver::tunePCIeLink(uint32_t reqMPSBytes, uint32_t reqMRRSBytes, NVGPUPCIePathInfo *outPathInfo) {
    if (!fPCIDevice || isTerminated()) {
        return kIOReturnNotReady;
    }

    NVGPUPCIePathInfo before;
    fillPCIePathInfo(&before);

    IOPCIDevice *devs[NVGPU_MAX_PCIE_HOPS];
    uint32_t count = collectPCIePath(devs, NVGPU_MAX_PCIE_HOPS);
    if (count == 0) {
        if (outPathInfo) *outPathInfo = before;
        return kIOReturnNotReady;
    }

    /* 1. Tune MPS across the whole path if requested */
    if (reqMPSBytes != 0) {
        uint32_t targetMPS = (reqMPSBytes == 0xFFFFFFFFU) ? before.path_max_mps_bytes : reqMPSBytes;
        if (targetMPS > before.path_max_mps_bytes) {
            targetMPS = before.path_max_mps_bytes;
        }
        int mpsCode = pcieBytesToSizeCode(targetMPS);
        if (mpsCode < 0) {
            return kIOReturnBadArgument;
        }

        /* Program root-down so upstream bridges match endpoint MPS */
        for (int i = (int)count - 1; i >= 0; i--) {
            IOPCIDevice *d = devs[i];
            UInt8 expOff = 0;
            if (d->findPCICapability(kIOPCIPCIExpressCapability, &expOff) && expOff != 0) {
                uint16_t devCtl = d->configRead16(expOff + 0x08);
                uint16_t newCtl = (uint16_t)((devCtl & ~(0x7U << 5)) | ((uint32_t)mpsCode << 5));
                if (newCtl != devCtl) {
                    d->configWrite16(expOff + 0x08, newCtl);
                }
            }
        }

        /* Also align any sibling functions on the GPU's direct parent bridge (e.g. HDMI audio 0x2f80) */
        IORegistryEntry *bridgeParent = fPCIDevice->getParentEntry(gIOServicePlane);
        if (bridgeParent) {
            OSIterator *childIter = bridgeParent->getChildIterator(gIOServicePlane);
            if (childIter) {
                OSObject *obj = nullptr;
                while ((obj = childIter->getNextObject()) != nullptr) {
                    IOPCIDevice *sib = OSDynamicCast(IOPCIDevice, obj);
                    if (sib && sib != fPCIDevice) {
                        UInt8 expOff = 0;
                        if (sib->findPCICapability(kIOPCIPCIExpressCapability, &expOff) && expOff != 0) {
                            uint32_t sibCap = sib->configRead32(expOff + 0x04);
                            uint32_t sibMax = pcieSizeCodeToBytes(sibCap & 0x7U);
                            if (sibMax >= targetMPS) {
                                uint16_t devCtl = sib->configRead16(expOff + 0x08);
                                uint16_t newCtl = (uint16_t)((devCtl & ~(0x7U << 5)) | ((uint32_t)mpsCode << 5));
                                if (newCtl != devCtl) {
                                    sib->configWrite16(expOff + 0x08, newCtl);
                                }
                            }
                        }
                    }
                }
                childIter->release();
            }
        }
    }

    /* 2. Tune MRRS on the GPU endpoint (and enable Extended Tag if supported) */
    if (reqMRRSBytes != 0) {
        int mrrsCode = pcieBytesToSizeCode(reqMRRSBytes);
        if (mrrsCode < 0) {
            return kIOReturnBadArgument;
        }
        UInt8 expOff = 0;
        if (fPCIDevice->findPCICapability(kIOPCIPCIExpressCapability, &expOff) && expOff != 0) {
            uint32_t devCap = fPCIDevice->configRead32(expOff + 0x04);
            uint16_t devCtl = fPCIDevice->configRead16(expOff + 0x08);
            uint16_t newCtl = (uint16_t)((devCtl & ~(0x7U << 12)) | ((uint32_t)mrrsCode << 12));
            /* Enable Extended Tag (bit 8) if supported in DevCap bit 5 */
            if (devCap & (1U << 5)) {
                newCtl |= (1U << 8);
            }
            if (newCtl != devCtl) {
                fPCIDevice->configWrite16(expOff + 0x08, newCtl);
            }
        }
    }

    if (outPathInfo) {
        fillPCIePathInfo(outPathInfo);
    }
    return kIOReturnSuccess;
}

bool NVGPUDriver::setupInterrupts(void) {
    /*
     * Explicitly request all MSI-X vectors advertised by the GPU via
     * IOPCIDevice::configureInterrupts(kIOInterruptTypePCIMessagedX, ...).
     * Without this call, IOPCIFamily defaults to allocating only 1 MSI vector.
     */
    UInt8 msixOff = 0;
    uint32_t hwMsixVectors = 0;
    if (fPCIDevice->findPCICapability(kIOPCIMSIXCapability, &msixOff) && msixOff != 0) {
        uint16_t msixCtrl = fPCIDevice->configRead16(msixOff + 0x02);
        hwMsixVectors = (msixCtrl & 0x07FFU) + 1U;
        fMSIXTableSize = hwMsixVectors;

        uint32_t want = (hwMsixVectors > NVGPU_MAX_IRQ_VECTORS) ? NVGPU_MAX_IRQ_VECTORS : hwMsixVectors;
        IOReturn cfgRet = fPCIDevice->configureInterrupts(
            kIOInterruptTypePCIMessagedX,
            /* numRequired  */ 1,
            /* numRequested */ want,
            /* options      */ 0);
        IOLog("%s: configureInterrupts(MSI-X, want=%u, hw=%u) -> 0x%x\n",
              kLogPrefix, want, hwMsixVectors, cfgRet);
        if (cfgRet != kIOReturnSuccess) {
            /* Fall back to MSI */
            IOReturn msiRet = fPCIDevice->configureInterrupts(
                kIOInterruptTypePCIMessaged, 1, 1, 0);
            IOLog("%s: fallback configureInterrupts(MSI) -> 0x%x\n", kLogPrefix, msiRet);
        }
    }

    int msixSources[NVGPU_MAX_IRQ_VECTORS];
    uint32_t msixCount = 0;
    int msiSources[NVGPU_MAX_IRQ_VECTORS];
    uint32_t msiCount = 0;
    int legacySource = -1;

    for (int src = 0; src < 64; src++) {
        int intType = 0;
        IOReturn ret = fPCIDevice->getInterruptType(src, &intType);
        if (ret != kIOReturnSuccess) {
            break;
        }
        if (intType & kIOInterruptTypePCIMessagedX) {
            if (msixCount < NVGPU_MAX_IRQ_VECTORS) {
                msixSources[msixCount++] = src;
            }
        } else if (intType & kIOInterruptTypePCIMessaged) {
            if (msiCount < NVGPU_MAX_IRQ_VECTORS) {
                msiSources[msiCount++] = src;
            }
        } else if (legacySource < 0) {
            legacySource = src;
        }
    }

    const int *chosen = nullptr;
    uint32_t chosenCount = 0;
    if (msixCount > 0) {
        fIRQType = 3; /* MSI-X */
        chosen = msixSources;
        chosenCount = msixCount;
    } else if (msiCount > 0) {
        fIRQType = 2; /* MSI */
        chosen = msiSources;
        chosenCount = msiCount;
    } else if (legacySource >= 0) {
        fIRQType = 1; /* Legacy INTx */
        chosen = &legacySource;
        chosenCount = 1;
    }

    for (uint32_t i = 0; i < chosenCount; i++) {
        IOFilterInterruptEventSource *es = IOFilterInterruptEventSource::filterInterruptEventSource(
            this,
            &NVGPUDriver::handleInterruptAction,
            &NVGPUDriver::handleInterruptFilter,
            fPCIDevice,
            chosen[i]);
        if (es) {
            if (fWorkLoop->addEventSource(es) == kIOReturnSuccess) {
                fIRQSources[fNumIRQVectors] = es;
                fIRQSourceIndices[fNumIRQVectors] = chosen[i];
                /* Keep disabled until userspace/client explicitly enables vectors */
                es->disable();
                fNumIRQVectors++;
            } else {
                es->release();
            }
        }
    }

    return fNumIRQVectors > 0;
}

void NVGPUDriver::teardownInterrupts(void) {
    for (uint32_t i = 0; i < fNumIRQVectors; i++) {
        if (fIRQSources[i]) {
            fIRQSources[i]->disable();
            if (fWorkLoop) {
                fWorkLoop->removeEventSource(fIRQSources[i]);
            }
            fIRQSources[i]->release();
            fIRQSources[i] = nullptr;
        }
        fIRQSourceIndices[i] = -1;
    }
    fNumIRQVectors = 0;
}

/*
 * Primary interrupt context filter!
 * Executes inline when the hardware MSI/MSI-X arrives — zero workloop or userspace latency.
 */
bool NVGPUDriver::handleInterruptFilter(OSObject *owner, IOFilterInterruptEventSource *sender) {
    NVGPUDriver *self = static_cast<NVGPUDriver *>(owner);
    if (!self || !self->fSharedIRQPage || self->isTerminated()) {
        return false;
    }

    uint32_t vec = 0;
    bool found = false;
    for (uint32_t i = 0; i < self->fNumIRQVectors; i++) {
        if (self->fIRQSources[i] == sender) {
            vec = i;
            found = true;
            break;
        }
    }
    if (!found) {
        return false;
    }

    uint64_t ts = mach_absolute_time();

    /* Optional in-ISR MMIO ack write into BAR0 */
    if (__atomic_load_n(&self->fIRQAck[vec].enabled, __ATOMIC_ACQUIRE) && self->fBarMaps[0]) {
        uint32_t off = self->fIRQAck[vec].offset;
        uint32_t val = self->fIRQAck[vec].value;
        if (off + 4 <= self->fBarMaps[0]->getLength()) {
            volatile uint32_t *reg = reinterpret_cast<volatile uint32_t *>(
                self->fBarMaps[0]->getVirtualAddress() + off);
            *reg = val;
        }
    }

    NVGPUSharedIRQPage *page = self->fSharedIRQPage;
    uint64_t newCount = __atomic_add_fetch(&page->vectors[vec].count, 1, __ATOMIC_RELAXED);
    __atomic_store_n(&page->vectors[vec].last_timestamp_ticks, ts, __ATOMIC_RELAXED);
    uint64_t seq = __atomic_add_fetch(&page->total_irqs, 1, __ATOMIC_RELAXED);

    uint32_t slot = __atomic_fetch_add(&page->ring_head, 1, __ATOMIC_ACQ_REL) % NVGPU_IRQ_RING_SIZE;
    page->ring[slot].vector = vec;
    page->ring[slot].seq = (uint32_t)seq;
    page->ring[slot].timestamp_ticks = ts;
    (void)newCount;

    /* Only wake the workloop + Mach async port if userspace asked for async notifications */
    return __atomic_load_n(&page->vectors[vec].notify_userspace, __ATOMIC_ACQUIRE) != 0;
}

void NVGPUDriver::handleInterruptAction(OSObject *owner, IOInterruptEventSource *sender, int /*count*/) {
    NVGPUDriver *self = static_cast<NVGPUDriver *>(owner);
    if (!self || !self->fSharedIRQPage || self->isTerminated()) {
        return;
    }

    uint32_t vec = 0;
    bool found = false;
    for (uint32_t i = 0; i < self->fNumIRQVectors; i++) {
        if (self->fIRQSources[i] == sender) {
            vec = i;
            found = true;
            break;
        }
    }
    if (!found) {
        return;
    }

    uint64_t vecCount = __atomic_load_n(&self->fSharedIRQPage->vectors[vec].count, __ATOMIC_RELAXED);
    uint64_t ts = __atomic_load_n(&self->fSharedIRQPage->vectors[vec].last_timestamp_ticks, __ATOMIC_RELAXED);

    IOLockLock(self->fClientLock);
    NVGPUUserClient *client = self->fNotifyClient;
    if (client) {
        client->retain();
    }
    IOLockUnlock(self->fClientLock);

    if (client) {
        client->notifyIRQAsync(vec, vecCount, ts);
        client->release();
    }
}

bool NVGPUDriver::willTerminate(IOService *provider, IOOptionBits options) {
    IOLog("%s: willTerminate (hot-unplug or unload) — quiescing device\n", kLogPrefix);
    __atomic_store_n(&fTerminated, 1, __ATOMIC_RELEASE);

    if (fSharedIRQPage) {
        __atomic_store_n(&fSharedIRQPage->device_terminated, 1, __ATOMIC_RELEASE);
    }

    for (uint32_t i = 0; i < fNumIRQVectors; i++) {
        if (fIRQSources[i]) {
            fIRQSources[i]->disable();
        }
    }

    /* Immediately block upstream PCIe DMA if the device is still on the bus */
    if (fPCIDevice && fPCIDevice->isOpen(this) &&
        fPCIDevice->configRead16(kIOPCIConfigVendorID) != 0xFFFFU) {
        fPCIDevice->setBusLeadEnable(false);
        (void)fPCIDevice->configRead16(kIOPCIConfigCommand);
    }
    __atomic_store_n(&fBusLeadEnabled, 0, __ATOMIC_RELEASE);

    return super::willTerminate(provider, options);
}

bool NVGPUDriver::didTerminate(IOService *provider, IOOptionBits options, bool *defer) {
    /*
     * Close our IOPCIDevice provider during termination so XNU Phase 3
     * termination can schedule stop(). Keeping the provider open until stop()
     * causes a deadlock that hits the 60s watchdog busy timeout on eGPU
     * hot-unplug / power-off.
     */
    if (provider && provider->isOpen(this)) {
        provider->close(this);
    }
    return super::didTerminate(provider, options, defer);
}

void NVGPUDriver::stop(IOService *provider) {
    __atomic_store_n(&fTerminated, 1, __ATOMIC_RELEASE);

    if (fPCIDevice && fPCIDevice->isOpen(this) &&
        fPCIDevice->configRead16(kIOPCIConfigVendorID) != 0xFFFFU) {
        fPCIDevice->setBusLeadEnable(false);
        (void)fPCIDevice->configRead16(kIOPCIConfigCommand);
        IOSleep(2);
    }
    __atomic_store_n(&fBusLeadEnabled, 0, __ATOMIC_RELEASE);

    if (fPMInited) {
        PMstop();
        fPMInited = false;
    }

    teardownInterrupts();

    for (uint32_t i = 0; i < NVGPU_MAX_BARS; i++) {
        if (fBarMaps[i]) {
            fBarMaps[i]->release();
            fBarMaps[i] = nullptr;
        }
        if (fCustomBarMem[i]) {
            fCustomBarMem[i]->release();
            fCustomBarMem[i] = nullptr;
        }
    }

    if (fSharedIRQMem) {
        fSharedIRQMem->release();
        fSharedIRQMem = nullptr;
        fSharedIRQPage = nullptr;
    }

    if (fIOMapper) {
        fIOMapper->release();
        fIOMapper = nullptr;
    }

    if (fPCIDevice) {
        if (fPCIDevice->isOpen(this)) {
            fPCIDevice->close(this);
        }
        fPCIDevice = nullptr;
    }

    if (fWorkLoop) {
        fWorkLoop->release();
        fWorkLoop = nullptr;
    }

    if (fResetLock) {
        IOLockFree(fResetLock);
        fResetLock = nullptr;
    }

    if (fMMIOLock) {
        IOLockFree(fMMIOLock);
        fMMIOLock = nullptr;
    }

    if (fClientLock) {
        IOLockFree(fClientLock);
        fClientLock = nullptr;
    }

    IOLog("%s: stopped\n", kLogPrefix);
    super::stop(provider);
}

void NVGPUDriver::free(void) {
    super::free();
}

void NVGPUDriver::queryPCIeLinkInfo(uint32_t *outSpeed, uint32_t *outWidth) const {
    *outSpeed = 0;
    *outWidth = 0;
    if (!fPCIDevice || isTerminated()) {
        return;
    }
    UInt8 capOffset = 0;
    if (fPCIDevice->findPCICapability(kIOPCIPCIExpressCapability, &capOffset) && capOffset != 0) {
        uint16_t linkStatus = fPCIDevice->configRead16(capOffset + 0x12);
        *outSpeed = linkStatus & 0x000F;
        *outWidth = (linkStatus >> 4) & 0x003F;
    }
}

void NVGPUDriver::fillDeviceInfo(NVGPUDeviceInfo *info) const {
    bzero(info, sizeof(*info));
    info->abi_version = NVGPU_ABI_VERSION;
    if (!fPCIDevice || isTerminated()) {
        return;
    }

    info->vendor_id = fPCIDevice->configRead16(kIOPCIConfigVendorID);
    info->device_id = fPCIDevice->configRead16(kIOPCIConfigDeviceID);
    info->subsys_vendor_id = fPCIDevice->configRead16(kIOPCIConfigSubSystemVendorID);
    info->subsys_id = fPCIDevice->configRead16(kIOPCIConfigSubSystemID);
    info->revision_id = fPCIDevice->configRead8(kIOPCIConfigRevisionID);
    info->class_code = (fPCIDevice->configRead32(kIOPCIConfigRevisionID) >> 8) & 0x00FFFFFFU;
    info->pci_bus = fPCIDevice->getBusNumber();
    info->pci_device = fPCIDevice->getDeviceNumber();
    info->pci_function = fPCIDevice->getFunctionNumber();
    queryPCIeLinkInfo(&info->link_speed, &info->link_width);

    info->num_bars = fNumBars;
    info->num_irq_vectors = fNumIRQVectors;
    info->irq_type = fIRQType;
    info->msix_table_size = fMSIXTableSize;
    info->dart_page_size = fDartPageSize;

    NVGPUPCIePathInfo pathInfo;
    fillPCIePathInfo(&pathInfo);
    if (pathInfo.num_hops > 0) {
        info->pcie_mps_bytes = pathInfo.hops[0].mps_bytes;
        info->pcie_mpss_bytes = pathInfo.hops[0].mpss_bytes;
        info->pcie_path_mpss_bytes = pathInfo.path_max_mps_bytes;
        info->pcie_mrrs_bytes = pathInfo.hops[0].mrrs_bytes;
        info->pcie_dev_ctl = pathInfo.hops[0].dev_ctl;
    }

    for (uint32_t i = 0; i < fNumBars && i < NVGPU_MAX_BARS; i++) {
        IODeviceMemory *mem = getBarMemory(i);
        if (mem) {
            info->bars[i].phys_addr = mem->getPhysicalAddress();
            info->bars[i].length = mem->getLength();
            info->bars[i].index = i;
            info->bars[i].flags = 1; /* valid */
        }
    }
}

IODeviceMemory *NVGPUDriver::getBarMemory(uint32_t barIndex) const {
    if (!fPCIDevice || isTerminated() || barIndex >= fNumBars || barIndex >= NVGPU_MAX_BARS) {
        return nullptr;
    }
    if (fCustomBarMem[barIndex]) {
        return fCustomBarMem[barIndex];
    }
    return fPCIDevice->getDeviceMemoryWithIndex(barIndex);
}

IOReturn NVGPUDriver::mmioRead(uint32_t barIndex, uint64_t offset, uint32_t width, uint64_t *outValue) {
    if (!fPCIDevice || isTerminated() || barIndex >= fNumBars || !outValue) {
        return kIOReturnBadArgument;
    }
    if (width != 4 && width != 8) {
        return kIOReturnBadArgument;
    }
    if ((offset & (width - 1)) != 0) {
        return kIOReturnNotAligned;
    }

    IOLockLock(fMMIOLock);
    if (!fBarMaps[barIndex]) {
        IODeviceMemory *mem = getBarMemory(barIndex);
        if (mem) {
            fBarMaps[barIndex] = mem->map(kIOMapInhibitCache);
        }
    }
    IOMemoryMap *map = fBarMaps[barIndex];
    if (!map || offset + width > map->getLength()) {
        IOLockUnlock(fMMIOLock);
        return kIOReturnBadArgument;
    }

    IOVirtualAddress addr = map->getVirtualAddress() + offset;
    if (width == 4) {
        *outValue = *reinterpret_cast<volatile uint32_t *>(addr);
    } else {
        *outValue = *reinterpret_cast<volatile uint64_t *>(addr);
    }
    IOLockUnlock(fMMIOLock);
    return kIOReturnSuccess;
}

IOReturn NVGPUDriver::mmioWrite(uint32_t barIndex, uint64_t offset, uint32_t width, uint64_t value) {
    if (!fPCIDevice || isTerminated() || barIndex >= fNumBars) {
        return kIOReturnBadArgument;
    }
    if (width != 4 && width != 8) {
        return kIOReturnBadArgument;
    }
    if ((offset & (width - 1)) != 0) {
        return kIOReturnNotAligned;
    }

    IOLockLock(fMMIOLock);
    if (!fBarMaps[barIndex]) {
        IODeviceMemory *mem = getBarMemory(barIndex);
        if (mem) {
            fBarMaps[barIndex] = mem->map(kIOMapInhibitCache);
        }
    }
    IOMemoryMap *map = fBarMaps[barIndex];
    if (!map || offset + width > map->getLength()) {
        IOLockUnlock(fMMIOLock);
        return kIOReturnBadArgument;
    }

    IOVirtualAddress addr = map->getVirtualAddress() + offset;
    if (width == 4) {
        *reinterpret_cast<volatile uint32_t *>(addr) = static_cast<uint32_t>(value);
    } else {
        *reinterpret_cast<volatile uint64_t *>(addr) = value;
    }
    IOLockUnlock(fMMIOLock);
    return kIOReturnSuccess;
}

IOReturn NVGPUDriver::configureIRQ(const NVGPUIRQConfig *cfg) {
    if (!cfg || isTerminated() || cfg->vector >= fNumIRQVectors) {
        return kIOReturnBadArgument;
    }

    uint32_t v = cfg->vector;
    if (!fIRQSources[v]) {
        return kIOReturnUnsupported;
    }

    if (cfg->mmio_ack_enable) {
        if (!fBarMaps[0] || (cfg->mmio_ack_offset & 3) != 0 ||
            (uint64_t)cfg->mmio_ack_offset + 4 > fBarMaps[0]->getLength()) {
            return kIOReturnBadArgument;
        }
        fIRQAck[v].offset = cfg->mmio_ack_offset;
        fIRQAck[v].value = cfg->mmio_ack_value;
        __atomic_store_n(&fIRQAck[v].enabled, 1, __ATOMIC_RELEASE);
    } else {
        __atomic_store_n(&fIRQAck[v].enabled, 0, __ATOMIC_RELEASE);
    }

    __atomic_store_n(&fSharedIRQPage->vectors[v].notify_userspace,
                     cfg->notify_userspace ? 1 : 0, __ATOMIC_RELEASE);
    __atomic_store_n(&fSharedIRQPage->vectors[v].enabled,
                     cfg->enable ? 1 : 0, __ATOMIC_RELEASE);

    if (cfg->enable) {
        fIRQSources[v]->enable();
    } else {
        fIRQSources[v]->disable();
    }

    return kIOReturnSuccess;
}

IOReturn NVGPUDriver::quiesceDevice(bool forceReset) {
    if (!fPCIDevice || !fResetLock) {
        return kIOReturnNotReady;
    }

    IOLockLock(fResetLock);

    /* 1. Disable all IRQ sources first so no MSI/MSI-X races with teardown */
    for (uint32_t i = 0; i < fNumIRQVectors; i++) {
        if (fIRQSources[i]) {
            fIRQSources[i]->disable();
        }
    }

    if (isTerminated() || !fPCIDevice->isOpen(this)) {
        __atomic_store_n(&fBusLeadEnabled, 0, __ATOMIC_RELEASE);
        IOLockUnlock(fResetLock);
        return kIOReturnNotAttached;
    }

    bool present = (fPCIDevice->configRead16(kIOPCIConfigVendorID) != 0xFFFFU);
    if (!present) {
        __atomic_store_n(&fBusLeadEnabled, 0, __ATOMIC_RELEASE);
        IOLockUnlock(fResetLock);
        return kIOReturnNotAttached;
    }

    /*
     * 2. Disable PCIe Bus Master IMMEDIATELY and flush posted config write so the
     *    endpoint cannot emit any upstream DMA TLPs toward AppleT8110DART.
     */
    fPCIDevice->setBusLeadEnable(false);
    (void)fPCIDevice->configRead16(kIOPCIConfigCommand);
    __atomic_store_n(&fBusLeadEnabled, 0, __ATOMIC_RELEASE);

    /* 3. Allow any in-flight USB4/PCIe upstream TLPs to drain before FLR or DART unmap */
    IOSleep(5);

    IOReturn ret = kIOReturnSuccess;
    if (forceReset && !isTerminated()) {
        IOLog("%s: quiescing active/dirty GPU via PCIe FLR before DART unmap/sleep\n", kLogPrefix);
        ret = fPCIDevice->reset(kIOPCIDeviceResetTypeFunctionReset, kIOPCIDeviceResetOptionNone);
        /* Restore MMIO access & safe link tuning, but keep Bus Master STRICTLY OFF */
        fPCIDevice->setBusLeadEnable(false);
        fPCIDevice->setMemoryEnable(true);
        (void)fPCIDevice->configRead16(kIOPCIConfigCommand);
        __atomic_store_n(&fBusLeadEnabled, 0, __ATOMIC_RELEASE);
        if (ret == kIOReturnSuccess) {
            if (fActiveRebarValid) {
                programBarLayoutLocked();
            }
            tunePCIeLink(/* reqMPS */ 0xFFFFFFFFU, /* reqMRRS */ 4096, nullptr);
        }
        IOSleep(10);
        IOLog("%s: quiesce FLR completed (ret=0x%x, BME=0)\n", kLogPrefix, ret);
    }

    IOLockUnlock(fResetLock);
    return ret;
}

IOReturn NVGPUDriver::setPowerState(unsigned long powerStateOrdinal, IOService *whatDevice) {
    (void)whatDevice;
    if (isTerminated() || !fPCIDevice) {
        return kIOPMAckImplied;
    }

    if (powerStateOrdinal == kNVGPUPowerStateOff) {
        bool wasActive = (__atomic_load_n(&fBusLeadEnabled, __ATOMIC_ACQUIRE) != 0);
        IOLog("%s: entering sleep (wasActive=%u) — disabling PCIe Bus Master%s\n",
              kLogPrefix, wasActive ? 1 : 0, wasActive ? " + FLR" : "");
        quiesceDevice(/* forceReset */ wasActive);
    } else if (powerStateOrdinal == kNVGPUPowerStateOn) {
        if (fResetLock) {
            IOLockLock(fResetLock);
        }
        if (fPCIDevice->configRead16(kIOPCIConfigVendorID) != 0xFFFFU) {
            /* Never auto-enable Bus Master on wake; keep BME=0 until userspace re-initializes */
            fPCIDevice->setBusLeadEnable(false);
            fPCIDevice->setMemoryEnable(true);
            (void)fPCIDevice->configRead16(kIOPCIConfigCommand);
            __atomic_store_n(&fBusLeadEnabled, 0, __ATOMIC_RELEASE);
            if (fActiveRebarValid) {
                programBarLayoutLocked();
            }
            tunePCIeLink(/* reqMPS */ 0xFFFFFFFFU, /* reqMRRS */ 4096, nullptr);
        }
        if (fResetLock) {
            IOLockUnlock(fResetLock);
        }
        IOLog("%s: woke from sleep (MMIO=1, BME=0)\n", kLogPrefix);
    }

    return kIOPMAckImplied;
}

void NVGPUDriver::clientDidOpen(NVGPUUserClient *client) {
    (void)client;
    if (!fClientLock) return;
    IOLockLock(fClientLock);
    fActiveClientCount++;
    IOLockUnlock(fClientLock);
}

void NVGPUDriver::clientDidClose(NVGPUUserClient *client, bool hasActiveDMA, bool clientDied) {
    (void)client;
    uint32_t remaining = 0;
    if (fClientLock) {
        IOLockLock(fClientLock);
        if (fActiveClientCount > 0) {
            fActiveClientCount--;
        }
        remaining = fActiveClientCount;
        IOLockUnlock(fClientLock);
    }

    if (hasActiveDMA || (clientDied && remaining == 0)) {
        /*
         * Closing/dying client still owns live DART DMA buffers, OR the last
         * active client died abnormally (leaving the GPU unowned).
         * Halt all GPU DMA & issue FLR BEFORE NVGPUUserClient::releaseAllDMABuffers()
         * unmaps DART PTEs so AppleT8110DART can never panic.
         */
        quiesceDevice(/* forceReset */ true);
    } else if (remaining == 0) {
        /* Last client closed cleanly: disable Bus Master & IRQs while idle */
        quiesceDevice(/* forceReset */ false);
    } else if (clientDied) {
        /* Auxiliary DMA-less client (e.g. remote BAR1 mapper) died while the primary
         * broker client is still active (remaining > 0). No DART PTEs are affected, so
         * preserve the live GPU session without resetting the device. */
        IOLog("%s: auxiliary DMA-less client died (remaining=%u) — preserving active GPU session\n",
              kLogPrefix, remaining);
    }
}

IOReturn NVGPUDriver::resetDevice(uint32_t resetType) {
    if (!fPCIDevice || !fResetLock || isTerminated()) {
        return kIOReturnNotReady;
    }

    IOLockLock(fResetLock);

    /* Disable interrupts and Bus Master across reset so no DMA races with FLR */
    for (uint32_t i = 0; i < fNumIRQVectors; i++) {
        if (fIRQSources[i]) {
            fIRQSources[i]->disable();
        }
    }
    fPCIDevice->setBusLeadEnable(false);
    (void)fPCIDevice->configRead16(kIOPCIConfigCommand);
    __atomic_store_n(&fBusLeadEnabled, 0, __ATOMIC_RELEASE);
    IOSleep(2);

    tIOPCIDeviceResetTypes pciReset =
        (resetType == NVGPU_RESET_HOT) ? kIOPCIDeviceResetTypeHotReset
                                       : kIOPCIDeviceResetTypeFunctionReset;

    IOLog("%s: initiating PCIe reset (type=%u)\n", kLogPrefix, resetType);
    IOReturn ret = fPCIDevice->reset(pciReset, kIOPCIDeviceResetOptionNone);
    if (ret == kIOReturnSuccess) {
        /* Keep Bus Master OFF after reset; userspace enables it once DART buffers are ready */
        fPCIDevice->setBusLeadEnable(false);
        fPCIDevice->setMemoryEnable(true);
        (void)fPCIDevice->configRead16(kIOPCIConfigCommand);
        __atomic_store_n(&fBusLeadEnabled, 0, __ATOMIC_RELEASE);
        /* Re-apply active ReBAR layout & safe MPS/MRRS tuning after PCIe reset */
        if (fActiveRebarValid) {
            programBarLayoutLocked();
        }
        tunePCIeLink(/* reqMPS */ 0xFFFFFFFFU, /* reqMRRS */ 4096, nullptr);
    }
    IOLog("%s: PCIe reset completed (ret=0x%x, BME=0)\n", kLogPrefix, ret);
    IOLockUnlock(fResetLock);
    return ret;
}

IOReturn NVGPUDriver::setBusControl(bool memEnable, bool busLeadEnable) {
    if (!fPCIDevice || isTerminated()) {
        return kIOReturnNotReady;
    }
    if (fResetLock) {
        IOLockLock(fResetLock);
    }
    if (!busLeadEnable) {
        fPCIDevice->setBusLeadEnable(false);
        fPCIDevice->setMemoryEnable(memEnable);
        (void)fPCIDevice->configRead16(kIOPCIConfigCommand);
        __atomic_store_n(&fBusLeadEnabled, 0, __ATOMIC_RELEASE);
        /* Drain any in-flight PCIe DMA TLPs before userspace unmaps DART buffers */
        IOSleep(2);
    } else {
        fPCIDevice->setMemoryEnable(memEnable);
        fPCIDevice->setBusLeadEnable(true);
        (void)fPCIDevice->configRead16(kIOPCIConfigCommand);
        __atomic_store_n(&fBusLeadEnabled, 1, __ATOMIC_RELEASE);
    }
    if (fResetLock) {
        IOLockUnlock(fResetLock);
    }
    return kIOReturnSuccess;
}

void NVGPUDriver::noteDMACountDelta(int32_t delta) {
    if (delta > 0) {
        __atomic_add_fetch(&fGlobalActiveDMACount, (uint32_t)delta, __ATOMIC_RELAXED);
    } else if (delta < 0) {
        __atomic_sub_fetch(&fGlobalActiveDMACount, (uint32_t)(-delta), __ATOMIC_RELAXED);
    }
}

static inline uint64_t rebarAlignUp(uint64_t v, uint64_t a) {
    if (a <= 1ULL) return v;
    return (v + a - 1ULL) & ~(a - 1ULL);
}

IOReturn NVGPUDriver::programBarLayoutLocked(void) {
    if (!fPCIDevice || isTerminated() || fActiveRebarCtrlOff == 0) {
        return kIOReturnNotReady;
    }

    IOPCIDevice *devs[16];
    uint32_t hopCount = collectPCIePath(devs, 16);

    /* 1. Disable MSE & BME on GPU while changing BAR size/address */
    fPCIDevice->setBusLeadEnable(false);
    fPCIDevice->setMemoryEnable(false);
    (void)fPCIDevice->configRead16(kIOPCIConfigCommand);
    __atomic_store_n(&fBusLeadEnabled, 0, __ATOMIC_RELEASE);

    /* 2. Program ReBAR Ctrl size code (bits [12:8]) */
    uint32_t ctrl = fPCIDevice->configRead32(fActiveRebarCtrlOff);
    uint32_t newCtrl = (ctrl & ~(0x1FU << 8)) | ((fActiveRebarSizeCode & 0x1FU) << 8);
    fPCIDevice->configWrite32(fActiveRebarCtrlOff, newCtrl);
    uint32_t rdCtrl = fPCIDevice->configRead32(fActiveRebarCtrlOff);
    if (((rdCtrl >> 8) & 0x1FU) != (fActiveRebarSizeCode & 0x1FU)) {
        IOLog("%s: ReBAR Ctrl readback mismatch (wrote=0x%08x read=0x%08x)\n",
              kLogPrefix, newCtrl, rdCtrl);
        return kIOReturnUnsupported;
    }

    /* 3. Program 64-bit prefetchable BAR1 (0x14/0x18) and BAR2 (0x1C/0x20) */
    uint32_t bar1Lo = static_cast<uint32_t>(fActiveBar1Pci & 0xFFFFFFF0ULL) | 0xCU;
    uint32_t bar1Hi = static_cast<uint32_t>(fActiveBar1Pci >> 32);
    uint32_t bar2Lo = static_cast<uint32_t>(fActiveBar2Pci & 0xFFFFFFF0ULL) | 0xCU;
    uint32_t bar2Hi = static_cast<uint32_t>(fActiveBar2Pci >> 32);

    fPCIDevice->configWrite32(0x14, bar1Lo);
    fPCIDevice->configWrite32(0x18, bar1Hi);
    fPCIDevice->configWrite32(0x1C, bar2Lo);
    fPCIDevice->configWrite32(0x20, bar2Hi);

    uint32_t rb1Lo = fPCIDevice->configRead32(0x14);
    uint32_t rb1Hi = fPCIDevice->configRead32(0x18);
    uint32_t rb2Lo = fPCIDevice->configRead32(0x1C);
    uint32_t rb2Hi = fPCIDevice->configRead32(0x20);
    if (rb1Lo != bar1Lo || rb1Hi != bar1Hi || rb2Lo != bar2Lo || rb2Hi != bar2Hi) {
        IOLog("%s: BAR1/BAR2 readback mismatch (BAR1=0x%08x_%08x exp 0x%08x_%08x, BAR2=0x%08x_%08x exp 0x%08x_%08x)\n",
              kLogPrefix, rb1Hi, rb1Lo, bar1Hi, bar1Lo, rb2Hi, rb2Lo, bar2Hi, bar2Lo);
        return kIOReturnIOError;
    }

    /* 4. Reprogram upstream Type-1 bridge prefetchable windows (root-to-leaf) */
    uint16_t prefBase16  = static_cast<uint16_t>(((fActiveWinBasePci >> 20) & 0x0FFFULL) << 4) | 0x0001U;
    uint16_t prefLimit16 = static_cast<uint16_t>(((fActiveWinEndPci  >> 20) & 0x0FFFULL) << 4) | 0x0001U;
    uint32_t winBaseHi   = static_cast<uint32_t>(fActiveWinBasePci >> 32);
    uint32_t winEndHi    = static_cast<uint32_t>(fActiveWinEndPci  >> 32);
    uint32_t win32       = (static_cast<uint32_t>(prefLimit16) << 16) | prefBase16;

    for (int i = static_cast<int>(hopCount) - 1; i >= 1; i--) {
        IOPCIDevice *br = devs[i];
        uint8_t hdrType = br->configRead8(0x0E) & 0x7FU;
        if (hdrType != 0x01U) {
            continue;
        }
        /* Momentarily disable prefetchable decode before changing upper 32-bit registers */
        br->configWrite32(0x28, 0xFFFFFFFFU);
        br->configWrite32(0x2C, 0x00000000U);
        br->configWrite32(0x24, 0x0001FFF1U);
        br->configWrite32(0x28, winBaseHi);
        br->configWrite32(0x2C, winEndHi);
        br->configWrite32(0x24, win32);
        uint32_t br24 = br->configRead32(0x24);
        uint32_t br28 = br->configRead32(0x28);
        uint32_t br2c = br->configRead32(0x2C);
        if (br24 != win32 || br28 != winBaseHi || br2c != winEndHi) {
            IOLog("%s: bridge %02x:%02x.%x pref window readback mismatch (0x24=0x%08x/0x%08x 0x28=0x%08x/0x%08x 0x2C=0x%08x/0x%08x)\n",
                  kLogPrefix, br->getBusNumber(), br->getDeviceNumber(), br->getFunctionNumber(),
                  br24, win32, br28, winBaseHi, br2c, winEndHi);
            return kIOReturnIOError;
        }
    }

    /* 5. Re-enable MSE (keep BME strictly OFF!) */
    fPCIDevice->setBusLeadEnable(false);
    fPCIDevice->setMemoryEnable(true);
    (void)fPCIDevice->configRead16(kIOPCIConfigCommand);
    __atomic_store_n(&fBusLeadEnabled, 0, __ATOMIC_RELEASE);

    /* 6. Sanity-check BAR0 MMIO stays alive */
    if (fBarMaps[0] && fBarMaps[0]->getLength() >= 4) {
        uint32_t boot0 = *reinterpret_cast<volatile uint32_t *>(fBarMaps[0]->getVirtualAddress());
        if (boot0 == 0xFFFFFFFFU) {
            IOLog("%s: BAR0 read 0xFFFFFFFF after ReBAR program\n", kLogPrefix);
            return kIOReturnIOError;
        }
    }
    return kIOReturnSuccess;
}

IOReturn NVGPUDriver::resizeBar1(uint64_t targetSizeMB, NVGPUDeviceInfo *outInfo) {
    /* Validate power of two in [64, 16384] MiB */
    if (targetSizeMB < 64ULL || targetSizeMB > 16384ULL ||
        (targetSizeMB & (targetSizeMB - 1ULL)) != 0ULL) {
        return kIOReturnBadArgument;
    }
    if (!fPCIDevice || !fResetLock || !fMMIOLock || isTerminated()) {
        return kIOReturnNotReady;
    }

    const uint64_t targetBytes = targetSizeMB << 20;
    const uint32_t sizeCode = static_cast<uint32_t>(__builtin_ctzll(targetSizeMB));

    IOLockLock(fResetLock);

    if (isTerminated() || fPCIDevice->configRead16(kIOPCIConfigVendorID) == 0xFFFFU) {
        IOLockUnlock(fResetLock);
        return kIOReturnNotAttached;
    }

    /* Never resize while DMA or Bus Master is active */
    if (__atomic_load_n(&fBusLeadEnabled, __ATOMIC_ACQUIRE) != 0 ||
        __atomic_load_n(&fGlobalActiveDMACount, __ATOMIC_ACQUIRE) != 0) {
        IOLog("%s: resizeBar1(%llu MB) refused: device busy (BME=%u, globalDMA=%u)\n",
              kLogPrefix, targetSizeMB,
              __atomic_load_n(&fBusLeadEnabled, __ATOMIC_RELAXED),
              __atomic_load_n(&fGlobalActiveDMACount, __ATOMIC_RELAXED));
        IOLockUnlock(fResetLock);
        return kIOReturnBusy;
    }

    /* Fast no-op check if BAR1 already matches targetSizeMB */
    IODeviceMemory *curBar1 = getBarMemory(1);
    if (curBar1 && curBar1->getLength() == targetBytes) {
        if (outInfo) {
            fillDeviceInfo(outInfo);
        }
        IOLockUnlock(fResetLock);
        return kIOReturnSuccess;
    }

    /* 1. Capture original boot BAR1 & BAR2 once */
    if (!fOrigBarsCaptured) {
        IODeviceMemory *orig1 = fPCIDevice->getDeviceMemoryWithIndex(1);
        IODeviceMemory *orig2 = fPCIDevice->getDeviceMemoryWithIndex(2);
        if (!orig1 || !orig2) {
            IOLockUnlock(fResetLock);
            return kIOReturnUnsupported;
        }
        uint32_t b1Lo = fPCIDevice->configRead32(0x14);
        uint32_t b1Hi = fPCIDevice->configRead32(0x18);
        uint32_t b2Lo = fPCIDevice->configRead32(0x1C);
        uint32_t b2Hi = fPCIDevice->configRead32(0x20);
        if ((b1Lo & 0xEU) != 0xCU || (b2Lo & 0xEU) != 0xCU) {
            IOLog("%s: BAR1(0x%08x)/BAR2(0x%08x) are not 64-bit prefetchable\n",
                  kLogPrefix, b1Lo, b2Lo);
            IOLockUnlock(fResetLock);
            return kIOReturnUnsupported;
        }
        fOrigBar1Pci = (static_cast<uint64_t>(b1Hi) << 32) | (b1Lo & 0xFFFFFFF0ULL);
        fOrigBar1Cpu = orig1->getPhysicalAddress();
        fOrigBar1Len = orig1->getLength();
        fOrigBar2Pci = (static_cast<uint64_t>(b2Hi) << 32) | (b2Lo & 0xFFFFFFF0ULL);
        fOrigBar2Cpu = orig2->getPhysicalAddress();
        fOrigBar2Len = orig2->getLength();
        fOrigBarsCaptured = true;
    }

    /* 2. Walk PCIe bridge chain and locate ancestor apciecN root-port "ranges" */
    IOPCIDevice *devs[16];
    uint32_t hopCount = collectPCIePath(devs, 16);
    if (hopCount < 2) {
        IOLog("%s: resizeBar1: expected at least one upstream bridge (hops=%u)\n", kLogPrefix, hopCount);
        IOLockUnlock(fResetLock);
        return kIOReturnUnsupported;
    }

    struct PciRange {
        uint64_t pciBase;
        uint64_t cpuBase;
        uint64_t size;
    };
    PciRange pref32 = { 0, 0, 0 };
    PciRange pref64 = { 0, 0, 0 };

    IORegistryEntry *cur = fPCIDevice->getParentEntry(gIOServicePlane);
    uint32_t depthGuard = 0;
    while (cur && depthGuard++ < 16) {
        if (OSDynamicCast(IOPCIDevice, cur) == nullptr) {
            OSData *rangesData = OSDynamicCast(OSData, cur->getProperty("ranges"));
            if (rangesData && rangesData->getLength() >= 28 &&
                (rangesData->getLength() % 28) == 0) {
                const uint32_t *w = reinterpret_cast<const uint32_t *>(rangesData->getBytesNoCopy());
                uint32_t numTuples = rangesData->getLength() / 28;
                for (uint32_t t = 0; t < numTuples; t++) {
                    uint32_t physHi = w[t * 7 + 0];
                    uint64_t pciBase = (static_cast<uint64_t>(w[t * 7 + 2]) << 32) | w[t * 7 + 1];
                    uint64_t cpuBase = (static_cast<uint64_t>(w[t * 7 + 4]) << 32) | w[t * 7 + 3];
                    uint64_t sz      = (static_cast<uint64_t>(w[t * 7 + 6]) << 32) | w[t * 7 + 5];
                    uint32_t kind = physHi & 0x43000000U;
                    if (kind == 0x42000000U) {
                        pref32.pciBase = pciBase;
                        pref32.cpuBase = cpuBase;
                        pref32.size = sz;
                    } else if (kind == 0x43000000U) {
                        pref64.pciBase = pciBase;
                        pref64.cpuBase = cpuBase;
                        pref64.size = sz;
                    }
                }
                IOLog("%s: root port '%s' pref32=[pci=0x%llx cpu=0x%llx sz=%lluMB] pref64=[pci=0x%llx cpu=0x%llx sz=%lluMB]\n",
                      kLogPrefix, cur->getName(),
                      pref32.pciBase, pref32.cpuBase, pref32.size >> 20,
                      pref64.pciBase, pref64.cpuBase, pref64.size >> 20);
                break;
            }
        }
        cur = cur->getParentEntry(gIOServicePlane);
    }

    /* Mandatory cross-check: verify pref32 translates both boot BAR1 & BAR2 accurately */
    if (pref32.size == 0 ||
        fOrigBar1Pci < pref32.pciBase ||
        fOrigBar1Pci + fOrigBar1Len > pref32.pciBase + pref32.size ||
        pref32.cpuBase + (fOrigBar1Pci - pref32.pciBase) != fOrigBar1Cpu ||
        fOrigBar2Pci < pref32.pciBase ||
        fOrigBar2Pci + fOrigBar2Len > pref32.pciBase + pref32.size ||
        pref32.cpuBase + (fOrigBar2Pci - pref32.pciBase) != fOrigBar2Cpu) {
        IOLog("%s: resizeBar1: root-port ranges failed cross-check against boot BAR1/BAR2\n", kLogPrefix);
        IOLockUnlock(fResetLock);
        return kIOReturnUnsupported;
    }

    /* Verify every upstream Type-1 bridge supports 64-bit prefetchable decode */
    for (uint32_t i = 1; i < hopCount; i++) {
        IOPCIDevice *br = devs[i];
        if ((br->configRead8(0x0E) & 0x7FU) != 0x01U) {
            IOLog("%s: resizeBar1: non-Type1 ancestor %02x:%02x.%x\n",
                  kLogPrefix, br->getBusNumber(), br->getDeviceNumber(), br->getFunctionNumber());
            IOLockUnlock(fResetLock);
            return kIOReturnUnsupported;
        }
        uint16_t prefBase = br->configRead16(0x24);
        if ((prefBase & 0xFU) != 0x1U) {
            IOLog("%s: resizeBar1: bridge %02x:%02x.%x does not support 64-bit prefetchable window (0x24=0x%04x)\n",
                  kLogPrefix, br->getBusNumber(), br->getDeviceNumber(), br->getFunctionNumber(), prefBase);
            IOLockUnlock(fResetLock);
            return kIOReturnUnsupported;
        }
    }

    /* Verify no sibling PCI device under parent bridge owns a prefetchable memory BAR */
    OSIterator *sibIter = devs[1]->getChildIterator(gIOServicePlane);
    if (sibIter) {
        OSObject *obj = nullptr;
        while ((obj = sibIter->getNextObject()) != nullptr) {
            IOPCIDevice *sib = OSDynamicCast(IOPCIDevice, obj);
            if (!sib || sib == fPCIDevice) continue;
            for (uint32_t barOff = 0x10; barOff <= 0x24; barOff += 4) {
                uint32_t b = sib->configRead32(barOff);
                if (b == 0 || b == 0xFFFFFFFFU) continue;
                if ((b & 0x1U) == 0U) {
                    if ((b & 0x8U) != 0U) {
                        IOLog("%s: resizeBar1: sibling %02x:%02x.%x owns prefetchable BAR at 0x%x (0x%08x)\n",
                              kLogPrefix, sib->getBusNumber(), sib->getDeviceNumber(), sib->getFunctionNumber(), barOff, b);
                        sibIter->release();
                        IOLockUnlock(fResetLock);
                        return kIOReturnUnsupported;
                    }
                    if ((b & 0x6U) == 0x4U) {
                        barOff += 4; /* Skip upper 32 bits of 64-bit BAR */
                    }
                }
            }
        }
        sibIter->release();
    }

    /* 3. Locate PCIe Extended Capability 0x0015 (Resizable BAR) */
    uint16_t rebarOff = 0;
    uint32_t extPtr = 0x100;
    for (int guard = 0; guard < 64 && extPtr >= 0x100 && extPtr < 0x1000; guard++) {
        uint32_t hdr = fPCIDevice->configRead32(extPtr);
        if (hdr == 0 || hdr == 0xFFFFFFFFU) break;
        if ((hdr & 0xFFFFU) == 0x0015U) {
            rebarOff = static_cast<uint16_t>(extPtr);
            break;
        }
        uint32_t next = (hdr >> 20) & 0xFFCU;
        if (next == 0) break;
        extPtr = next;
    }
    if (rebarOff == 0) {
        IOLog("%s: resizeBar1: ReBAR extended capability (0x0015) not found\n", kLogPrefix);
        IOLockUnlock(fResetLock);
        return kIOReturnUnsupported;
    }

    uint32_t firstCtrl = fPCIDevice->configRead32(rebarOff + 8);
    uint32_t numRebarEntries = (firstCtrl >> 5) & 0x7U;
    if (numRebarEntries == 0) numRebarEntries = 1;
    if (numRebarEntries > 6) numRebarEntries = 6;

    uint16_t rebarCtrlOff = 0;
    uint32_t rebarCap = 0;
    for (uint32_t e = 0; e < numRebarEntries; e++) {
        uint32_t capOff = rebarOff + 4 + 8 * e;
        uint32_t ctrlOff = rebarOff + 8 + 8 * e;
        uint32_t c = fPCIDevice->configRead32(ctrlOff);
        if ((c & 0x7U) == 1U) { /* BAR1 */
            rebarCtrlOff = static_cast<uint16_t>(ctrlOff);
            rebarCap = fPCIDevice->configRead32(capOff);
            break;
        }
    }
    if (rebarCtrlOff == 0) {
        IOLog("%s: resizeBar1: ReBAR entry for BAR1 not found\n", kLogPrefix);
        IOLockUnlock(fResetLock);
        return kIOReturnUnsupported;
    }
    if (sizeCode > 23U || (rebarCap & (1U << (sizeCode + 4U))) == 0U) {
        IOLog("%s: resizeBar1: size %llu MB (code=%u) not advertised in ReBAR Cap=0x%08x\n",
              kLogPrefix, targetSizeMB, sizeCode, rebarCap);
        IOLockUnlock(fResetLock);
        return kIOReturnUnsupported;
    }

    /* 4. Choose target prefetchable window & BAR1/BAR2 addresses */
    uint64_t newBar1Pci = 0, newBar1Cpu = 0;
    uint64_t newBar2Pci = 0, newBar2Cpu = 0;
    uint64_t bar2Align = (fOrigBar2Len > (1ULL << 20)) ? fOrigBar2Len : (1ULL << 20);

    if (targetBytes == fOrigBar1Len) {
        newBar1Pci = fOrigBar1Pci;
        newBar1Cpu = fOrigBar1Cpu;
        newBar2Pci = fOrigBar2Pci;
        newBar2Cpu = fOrigBar2Cpu;
    } else if (targetBytes <= (512ULL << 20)) {
        newBar1Pci = rebarAlignUp(pref32.pciBase, targetBytes);
        newBar2Pci = rebarAlignUp(newBar1Pci + targetBytes, bar2Align);
        if (newBar2Pci + fOrigBar2Len > pref32.pciBase + pref32.size) {
            IOLog("%s: resizeBar1: %llu MB does not fit in pref32 window\n", kLogPrefix, targetSizeMB);
            IOLockUnlock(fResetLock);
            return kIOReturnNoSpace;
        }
        newBar1Cpu = pref32.cpuBase + (newBar1Pci - pref32.pciBase);
        newBar2Cpu = pref32.cpuBase + (newBar2Pci - pref32.pciBase);
    } else {
        if (pref64.size == 0) {
            IOLog("%s: resizeBar1: no 64-bit prefetchable window on root port\n", kLogPrefix);
            IOLockUnlock(fResetLock);
            return kIOReturnUnsupported;
        }
        newBar1Pci = rebarAlignUp(pref64.pciBase, targetBytes);
        newBar2Pci = rebarAlignUp(newBar1Pci + targetBytes, bar2Align);
        if (newBar2Pci + fOrigBar2Len > pref64.pciBase + pref64.size) {
            IOLog("%s: resizeBar1: %llu MB + BAR2 does not fit in pref64 (%llu MB)\n",
                  kLogPrefix, targetSizeMB, pref64.size >> 20);
            IOLockUnlock(fResetLock);
            return kIOReturnNoSpace;
        }
        newBar1Cpu = pref64.cpuBase + (newBar1Pci - pref64.pciBase);
        newBar2Cpu = pref64.cpuBase + (newBar2Pci - pref64.pciBase);
    }

    uint64_t newWinBasePci = newBar1Pci;
    uint64_t newWinEndPci  = rebarAlignUp(newBar2Pci + fOrigBar2Len, 1ULL << 20) - 1ULL;

    /* 5. Prepare custom IODeviceMemory descriptors BEFORE touching hardware */
    bool isStockRestore = (targetBytes == fOrigBar1Len && newBar1Cpu == fOrigBar1Cpu && newBar2Cpu == fOrigBar2Cpu);
    IODeviceMemory *newMem1 = nullptr;
    IODeviceMemory *newMem2 = nullptr;
    if (!isStockRestore) {
        newMem1 = IODeviceMemory::withRange(static_cast<IOPhysicalAddress>(newBar1Cpu),
                                            static_cast<IOPhysicalLength>(targetBytes));
        newMem2 = IODeviceMemory::withRange(static_cast<IOPhysicalAddress>(newBar2Cpu),
                                            static_cast<IOPhysicalLength>(fOrigBar2Len));
        if (!newMem1 || !newMem2) {
            if (newMem1) newMem1->release();
            if (newMem2) newMem2->release();
            IOLockUnlock(fResetLock);
            return kIOReturnNoMemory;
        }
    }

    /* Release cached kernel mappings for BAR1/BAR2 under fMMIOLock */
    IOLockLock(fMMIOLock);
    for (uint32_t b = 1; b <= 2; b++) {
        if (fBarMaps[b]) {
            fBarMaps[b]->release();
            fBarMaps[b] = nullptr;
        }
    }
    IOLockUnlock(fMMIOLock);

    /* Save previous active state in case we must roll back */
    bool prevValid = fActiveRebarValid;
    uint16_t prevCtrlOff = fActiveRebarCtrlOff;
    uint32_t prevSizeCode = fActiveRebarSizeCode;
    uint64_t prevB1Pci = fActiveBar1Pci, prevB1Cpu = fActiveBar1Cpu, prevB1Len = fActiveBar1Len;
    uint64_t prevB2Pci = fActiveBar2Pci, prevB2Cpu = fActiveBar2Cpu, prevB2Len = fActiveBar2Len;
    uint64_t prevWBase = fActiveWinBasePci, prevWEnd = fActiveWinEndPci;

    fActiveRebarCtrlOff  = rebarCtrlOff;
    fActiveRebarSizeCode = sizeCode;
    fActiveBar1Pci       = newBar1Pci;
    fActiveBar1Cpu       = newBar1Cpu;
    fActiveBar1Len       = targetBytes;
    fActiveBar2Pci       = newBar2Pci;
    fActiveBar2Cpu       = newBar2Cpu;
    fActiveBar2Len       = fOrigBar2Len;
    fActiveWinBasePci    = newWinBasePci;
    fActiveWinEndPci     = newWinEndPci;

    IOReturn hwRet = programBarLayoutLocked();
    if (hwRet != kIOReturnSuccess) {
        IOLog("%s: resizeBar1(%llu MB) failed (0x%x) — rolling back to previous layout\n",
              kLogPrefix, targetSizeMB, hwRet);
        if (prevValid) {
            fActiveRebarCtrlOff  = prevCtrlOff;
            fActiveRebarSizeCode = prevSizeCode;
            fActiveBar1Pci = prevB1Pci; fActiveBar1Cpu = prevB1Cpu; fActiveBar1Len = prevB1Len;
            fActiveBar2Pci = prevB2Pci; fActiveBar2Cpu = prevB2Cpu; fActiveBar2Len = prevB2Len;
            fActiveWinBasePci = prevWBase; fActiveWinEndPci = prevWEnd;
        } else {
            fActiveRebarCtrlOff  = rebarCtrlOff;
            fActiveRebarSizeCode = static_cast<uint32_t>(__builtin_ctzll(fOrigBar1Len >> 20));
            fActiveBar1Pci = fOrigBar1Pci; fActiveBar1Cpu = fOrigBar1Cpu; fActiveBar1Len = fOrigBar1Len;
            fActiveBar2Pci = fOrigBar2Pci; fActiveBar2Cpu = fOrigBar2Cpu; fActiveBar2Len = fOrigBar2Len;
            fActiveWinBasePci = fOrigBar1Pci;
            fActiveWinEndPci  = rebarAlignUp(fOrigBar2Pci + fOrigBar2Len, 1ULL << 20) - 1ULL;
        }
        (void)programBarLayoutLocked();
        if (newMem1) newMem1->release();
        if (newMem2) newMem2->release();
        IOLockUnlock(fResetLock);
        return hwRet;
    }

    IOLockLock(fMMIOLock);
    if (fCustomBarMem[1]) { fCustomBarMem[1]->release(); fCustomBarMem[1] = nullptr; }
    if (fCustomBarMem[2]) { fCustomBarMem[2]->release(); fCustomBarMem[2] = nullptr; }
    if (isStockRestore) {
        fActiveRebarValid = false;
    } else {
        fCustomBarMem[1] = newMem1;
        fCustomBarMem[2] = newMem2;
        fActiveRebarValid = true;
    }
    IOLockUnlock(fMMIOLock);

    IOLog("%s: ReBAR resized BAR1 -> %llu MB (pci=0x%llx cpu=0x%llx), BAR2 -> %llu MB (pci=0x%llx cpu=0x%llx), win=[0x%llx..0x%llx]\n",
          kLogPrefix, targetSizeMB, newBar1Pci, newBar1Cpu,
          fOrigBar2Len >> 20, newBar2Pci, newBar2Cpu,
          newWinBasePci, newWinEndPci);

    if (outInfo) {
        fillDeviceInfo(outInfo);
    }
    IOLockUnlock(fResetLock);
    return kIOReturnSuccess;
}

void NVGPUDriver::registerNotificationClient(NVGPUUserClient *client) {
    IOLockLock(fClientLock);
    fNotifyClient = client;
    IOLockUnlock(fClientLock);
}

void NVGPUDriver::unregisterNotificationClient(NVGPUUserClient *client) {
    IOLockLock(fClientLock);
    if (fNotifyClient == client) {
        fNotifyClient = nullptr;
    }
    IOLockUnlock(fClientLock);
}
