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
    fBusLeadEnabled = 0;
    fTerminated = 0;
    fPMInited = false;
    fDartPageSize = PAGE_SIZE;

    for (uint32_t i = 0; i < NVGPU_MAX_BARS; i++) {
        fBarMaps[i] = nullptr;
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
    if (vendor != 0x10de || device != 0x2f04) {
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
        IODeviceMemory *mem = fPCIDevice->getDeviceMemoryWithIndex(i);
        if (mem) {
            info->bars[i].phys_addr = mem->getPhysicalAddress();
            info->bars[i].length = mem->getLength();
            info->bars[i].index = i;
            info->bars[i].flags = 1; /* valid */
        }
    }
}

IODeviceMemory *NVGPUDriver::getBarMemory(uint32_t barIndex) const {
    if (!fPCIDevice || isTerminated() || barIndex >= fNumBars) {
        return nullptr;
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
        fBarMaps[barIndex] = fPCIDevice->mapDeviceMemoryWithIndex(barIndex, kIOMapInhibitCache);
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
        fBarMaps[barIndex] = fPCIDevice->mapDeviceMemoryWithIndex(barIndex, kIOMapInhibitCache);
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
        /* Re-apply safe MPS/MRRS tuning after PCIe reset */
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
