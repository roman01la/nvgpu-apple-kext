/* SPDX-License-Identifier: MIT */
/*
 * NVGPUHDADriver.cpp
 *
 * Kernel-space PCIe Function .1 HDA audio driver & user-client for NVIDIA GPUs
 * over USB4/Thunderbolt on Apple Silicon.
 */

#include "NVGPUHDADriver.hpp"

#include <IOKit/IOLib.h>

#define super IOService
OSDefineMetaClassAndStructors(NVGPUHDADriver, IOService)
#undef super

#define super IOUserClient
OSDefineMetaClassAndStructors(NVGPUHDAUserClient, IOUserClient)
#undef super

static const char *kHDALog = "NVGPUDirect[HDA]";

enum {
    kHDAPowerOff   = 0,
    kHDAPowerOn    = 1,
    kHDAPowerCount = 2
};

static IOPMPowerState gHDAPowerStates[kHDAPowerCount] = {
    { kIOPMPowerStateVersion1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    { kIOPMPowerStateVersion1, kIOPMDeviceUsable | kIOPMPowerOn, kIOPMPowerOn, kIOPMPowerOn,
      0, 0, 0, 0, 0, 0, 0, 0 }
};

bool NVGPUHDADriver::init(OSDictionary *dictionary) {
    if (!IOService::init(dictionary)) return false;
    fPCIDevice = nullptr;
    fIOMapper = nullptr;
    fBar0Map = nullptr;
    fDMAMem = nullptr;
    fDMACmd = nullptr;
    fDMABusAddr = 0;
    fRegBytes = 0;
    fLock = nullptr;
    fOwner = nullptr;
    fTerminated = 0;
    fPMInited = false;
    fDMAPrepared = false;
    return true;
}

IOService *NVGPUHDADriver::probe(IOService *provider, SInt32 *score) {
    IOPCIDevice *pci = OSDynamicCast(IOPCIDevice, provider);
    if (!pci) return nullptr;

    uint16_t vendor = pci->configRead16(kIOPCIConfigVendorID);
    uint16_t device = pci->configRead16(kIOPCIConfigDeviceID);
    uint32_t classReg = pci->configRead32(kIOPCIConfigRevisionID);
    uint32_t classCode = (classReg >> 8) & 0x00FFFFFFU;

    /* Strictly match NVIDIA PCI Multimedia Audio / HD Audio controllers (class 0x0403xx) */
    if (vendor != 0x10deU || (classCode & 0xFFFF00U) != 0x040300U) {
        return nullptr;
    }

    IOLog("%s: probe matched NVIDIA HDA controller 0x%04x:0x%04x (class=0x%06x) at %u:%u:%u\n",
          kHDALog, vendor, device, classCode,
          pci->getBusNumber(), pci->getDeviceNumber(), pci->getFunctionNumber());
    return IOService::probe(provider, score);
}

bool NVGPUHDADriver::start(IOService *provider) {
    if (!IOService::start(provider)) return false;

    fPCIDevice = OSDynamicCast(IOPCIDevice, provider);
    if (!fPCIDevice || !fPCIDevice->open(this)) {
        IOLog("%s: failed to open HDA IOPCIDevice\n", kHDALog);
        return false;
    }

    fLock = IOLockAlloc();
    if (!fLock) {
        stop(provider);
        return false;
    }

    /* Keep BusMaster disabled until userspace nvgpu-audiod acquires the controller */
    fPCIDevice->setBusLeadEnable(false);
    fPCIDevice->setMemoryEnable(true);
    (void)fPCIDevice->configRead16(kIOPCIConfigCommand);

    IODeviceMemory *bar0 = fPCIDevice->getDeviceMemoryWithIndex(0);
    if (!bar0 || bar0->getLength() < 0x1000ULL) {
        IOLog("%s: invalid HDA BAR0\n", kHDALog);
        stop(provider);
        return false;
    }
    fRegBytes = bar0->getLength();
    fBar0Map = fPCIDevice->mapDeviceMemoryWithIndex(0, kIOMapInhibitCache);

    fIOMapper = IOMapper::copyMapperForDevice(fPCIDevice);

    /* Allocate physically contiguous 72 KiB DMA ring mapped through this function's IODARTMapper */
    fDMAMem = IOBufferMemoryDescriptor::inTaskWithPhysicalMask(
        kernel_task,
        kIODirectionInOut | kIOMemoryKernelUserShared | kIOMemoryPhysicallyContiguous,
        NVGPU_HDA_RAM_BYTES,
        0x0000007FFFFFC000ULL);
    if (!fDMAMem) {
        IOLog("%s: failed to allocate 72 KiB HDA DMA buffer\n", kHDALog);
        stop(provider);
        return false;
    }
    bzero(fDMAMem->getBytesNoCopy(), NVGPU_HDA_RAM_BYTES);

    if (fDMAMem->prepare(kIODirectionInOut) != kIOReturnSuccess) {
        IOLog("%s: HDA DMA prepare failed\n", kHDALog);
        stop(provider);
        return false;
    }
    fDMAPrepared = true;

    fDMACmd = IODMACommand::withSpecification(
        kIODMACommandOutputHost64,
        39, /* 39-bit DART window */
        0,
        IODMACommand::kMapped,
        0,
        PAGE_SIZE,
        fIOMapper,
        nullptr);
    if (!fDMACmd ||
        fDMACmd->setMemoryDescriptor(fDMAMem, false) != kIOReturnSuccess ||
        fDMACmd->prepare(0, NVGPU_HDA_RAM_BYTES, true, true) != kIOReturnSuccess) {
        IOLog("%s: IODMACommand setup failed for HDA\n", kHDALog);
        stop(provider);
        return false;
    }

    uint64_t off = 0;
    uint32_t segCount = 4;
    IODMACommand::Segment64 segs[4];
    if (fDMACmd->gen64IOVMSegments(&off, segs, &segCount) != kIOReturnSuccess ||
        segCount == 0 || segs[0].fLength < NVGPU_HDA_RAM_BYTES) {
        IOLog("%s: HDA DMA buffer not contiguous in IOVA space (segs=%u len=0x%llx)\n",
              kHDALog, segCount, segCount ? (unsigned long long)segs[0].fLength : 0ULL);
        stop(provider);
        return false;
    }
    fDMABusAddr = segs[0].fIOVMAddr;

    PMinit();
    provider->joinPMtree(this);
    registerPowerDriver(this, gHDAPowerStates, kHDAPowerCount);
    fPMInited = true;

    IOLog("%s: ready (BAR0=0x%llxB, DART IOVA=0x%llx)\n",
          kHDALog, (unsigned long long)fRegBytes, (unsigned long long)fDMABusAddr);
    registerService();
    return true;
}

void NVGPUHDADriver::quiesceHDALocked(void) {
    if (!fPCIDevice) return;
    if (fBar0Map) {
        volatile uint8_t *regs = reinterpret_cast<volatile uint8_t *>(fBar0Map->getVirtualAddress());
        if (regs) {
            /* Stop INTCTL, CORB, RIRB, and all output stream RUN bits before disabling BusMaster */
            *reinterpret_cast<volatile uint32_t *>(regs + 0x20U) = 0U;
            regs[0x4CU] = 0U;
            regs[0x5CU] = 0U;
            for (uint32_t s = 0x80U; s + 0x20U <= 0x280U && s + 0x20U <= fRegBytes; s += 0x20U) {
                regs[s] = static_cast<uint8_t>(regs[s] & ~0x02U);
            }
            __sync_synchronize();
        }
    }
    fPCIDevice->setBusLeadEnable(false);
    (void)fPCIDevice->configRead16(kIOPCIConfigCommand);
}

void NVGPUHDADriver::stop(IOService *provider) {
    __atomic_store_n(&fTerminated, 1, __ATOMIC_RELEASE);
    if (fLock) IOLockLock(fLock);
    quiesceHDALocked();
    fOwner = nullptr;
    if (fLock) IOLockUnlock(fLock);

    if (fPMInited) {
        PMstop();
        fPMInited = false;
    }
    if (fDMACmd) {
        fDMACmd->complete(false, false);
        fDMACmd->clearMemoryDescriptor(false);
        fDMACmd->release();
        fDMACmd = nullptr;
    }
    if (fDMAMem) {
        if (fDMAPrepared) {
            fDMAMem->complete(kIODirectionInOut);
            fDMAPrepared = false;
        }
        fDMAMem->release();
        fDMAMem = nullptr;
    }
    if (fBar0Map) {
        fBar0Map->release();
        fBar0Map = nullptr;
    }
    if (fIOMapper) {
        fIOMapper->release();
        fIOMapper = nullptr;
    }
    if (fPCIDevice) {
        fPCIDevice->close(this);
        fPCIDevice = nullptr;
    }
    IOService::stop(provider);
}

void NVGPUHDADriver::free(void) {
    if (fLock) {
        IOLockFree(fLock);
        fLock = nullptr;
    }
    IOService::free();
}

IOReturn NVGPUHDADriver::setPowerState(unsigned long powerStateOrdinal, IOService *whatDevice) {
    (void)whatDevice;
    if (fLock && fPCIDevice) {
        IOLockLock(fLock);
        if (powerStateOrdinal == kHDAPowerOff) {
            quiesceHDALocked();
        } else {
            fPCIDevice->setMemoryEnable(true);
            fPCIDevice->setBusLeadEnable(fOwner != nullptr);
            (void)fPCIDevice->configRead16(kIOPCIConfigCommand);
        }
        IOLockUnlock(fLock);
    }
    return kIOPMAckImplied;
}

void NVGPUHDADriver::fillInfo(NVGPUHDAInfo *outInfo) const {
    bzero(outInfo, sizeof(*outInfo));
    if (!fPCIDevice) return;
    outInfo->dma_bus_addr = fDMABusAddr;
    outInfo->dma_bytes    = NVGPU_HDA_RAM_BYTES;
    outInfo->reg_bytes    = fRegBytes;
    outInfo->vendor_id    = fPCIDevice->configRead16(kIOPCIConfigVendorID);
    outInfo->device_id    = fPCIDevice->configRead16(kIOPCIConfigDeviceID);
    outInfo->pci_bus      = fPCIDevice->getBusNumber();
    outInfo->pci_device   = fPCIDevice->getDeviceNumber();
    outInfo->pci_function = fPCIDevice->getFunctionNumber();
    outInfo->is_acquired  = (fOwner != nullptr) ? 1U : 0U;
}

IOReturn NVGPUHDADriver::acquireHardware(NVGPUHDAUserClient *client, NVGPUHDAInfo *outInfo) {
    if (!fLock || !fPCIDevice || isTerminated() || !fDMABusAddr) return kIOReturnNotReady;
    IOLockLock(fLock);
    if (fOwner && fOwner != client) {
        IOLockUnlock(fLock);
        return kIOReturnExclusiveAccess;
    }
    fOwner = client;
    fPCIDevice->setMemoryEnable(true);
    fPCIDevice->setBusLeadEnable(true);
    (void)fPCIDevice->configRead16(kIOPCIConfigCommand);
    if (outInfo) fillInfo(outInfo);
    IOLockUnlock(fLock);
    return kIOReturnSuccess;
}

void NVGPUHDADriver::releaseHardware(NVGPUHDAUserClient *client) {
    if (!fLock) return;
    IOLockLock(fLock);
    if (fOwner == client) {
        quiesceHDALocked();
        fOwner = nullptr;
    }
    IOLockUnlock(fLock);
}

IODeviceMemory *NVGPUHDADriver::getBar0Memory(void) const {
    return fPCIDevice ? fPCIDevice->getDeviceMemoryWithIndex(0) : nullptr;
}

/* =========================================================================
 * NVGPUHDAUserClient
 * ========================================================================= */
bool NVGPUHDAUserClient::initWithTask(task_t owningTask, void *securityToken,
                                      UInt32 type, OSDictionary *properties) {
    if (!IOUserClient::initWithTask(owningTask, securityToken, type, properties)) return false;
    fDriver = nullptr;
    fAcquired = false;
    return true;
}

bool NVGPUHDAUserClient::start(IOService *provider) {
    if (!IOUserClient::start(provider)) return false;
    fDriver = OSDynamicCast(NVGPUHDADriver, provider);
    return (fDriver != nullptr && !fDriver->isTerminated());
}

IOReturn NVGPUHDAUserClient::clientClose(void) {
    if (fDriver && fAcquired) {
        fDriver->releaseHardware(this);
        fAcquired = false;
    }
    if (!isInactive()) terminate();
    return kIOReturnSuccess;
}

IOReturn NVGPUHDAUserClient::clientDied(void) {
    return clientClose();
}

void NVGPUHDAUserClient::stop(IOService *provider) {
    if (fDriver && fAcquired) {
        fDriver->releaseHardware(this);
        fAcquired = false;
    }
    IOUserClient::stop(provider);
}

IOReturn NVGPUHDAUserClient::externalMethod(uint32_t selector,
                                            IOExternalMethodArguments *arguments,
                                            IOExternalMethodDispatch *dispatch,
                                            OSObject *target,
                                            void *reference) {
    static IOExternalMethodDispatch sMethods[kNVGPUHDAMethodCount] = {
        /* 0: Acquire */ { &NVGPUHDAUserClient::sDispatch, 0, 0, 0, sizeof(NVGPUHDAInfo) },
        /* 1: Release */ { &NVGPUHDAUserClient::sDispatch, 0, 0, 0, 0 },
        /* 2: GetInfo */ { &NVGPUHDAUserClient::sDispatch, 0, 0, 0, sizeof(NVGPUHDAInfo) },
    };
    if (selector >= kNVGPUHDAMethodCount || !fDriver || fDriver->isTerminated())
        return kIOReturnUnsupported;
    dispatch = &sMethods[selector];
    target = this;
    reference = reinterpret_cast<void *>(static_cast<uintptr_t>(selector));
    return IOUserClient::externalMethod(selector, arguments, dispatch, target, reference);
}

IOReturn NVGPUHDAUserClient::sDispatch(OSObject *target, void *reference, IOExternalMethodArguments *args) {
    NVGPUHDAUserClient *self = static_cast<NVGPUHDAUserClient *>(target);
    uint32_t sel = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(reference));
    if (!self || !self->fDriver) return kIOReturnNotReady;

    switch (sel) {
        case kNVGPUHDAMethodAcquire: {
            if (!args->structureOutput || args->structureOutputSize < sizeof(NVGPUHDAInfo))
                return kIOReturnBadArgument;
            IOReturn r = self->fDriver->acquireHardware(self, reinterpret_cast<NVGPUHDAInfo *>(args->structureOutput));
            if (r == kIOReturnSuccess) {
                self->fAcquired = true;
                args->structureOutputSize = sizeof(NVGPUHDAInfo);
            }
            return r;
        }
        case kNVGPUHDAMethodRelease:
            self->fDriver->releaseHardware(self);
            self->fAcquired = false;
            return kIOReturnSuccess;
        case kNVGPUHDAMethodGetInfo:
            if (!args->structureOutput || args->structureOutputSize < sizeof(NVGPUHDAInfo))
                return kIOReturnBadArgument;
            self->fDriver->fillInfo(reinterpret_cast<NVGPUHDAInfo *>(args->structureOutput));
            args->structureOutputSize = sizeof(NVGPUHDAInfo);
            return kIOReturnSuccess;
        default:
            return kIOReturnUnsupported;
    }
}

IOReturn NVGPUHDAUserClient::clientMemoryForType(UInt32 type,
                                                 IOOptionBits *options,
                                                 IOMemoryDescriptor **memory) {
    if (!fDriver || fDriver->isTerminated() || !options || !memory) return kIOReturnNotReady;
    if (type == NVGPU_HDA_MEM_REGS) {
        IODeviceMemory *bar0 = fDriver->getBar0Memory();
        if (!bar0) return kIOReturnNotReady;
        bar0->retain();
        *memory = bar0;
        *options = kIOMapInhibitCache;
        return kIOReturnSuccess;
    }
    if (type == NVGPU_HDA_MEM_DMA) {
        IOBufferMemoryDescriptor *dma = fDriver->getDMAMemory();
        if (!dma) return kIOReturnNotReady;
        dma->retain();
        *memory = dma;
        *options = kIOMapDefaultCache;
        return kIOReturnSuccess;
    }
    return kIOReturnBadArgument;
}
