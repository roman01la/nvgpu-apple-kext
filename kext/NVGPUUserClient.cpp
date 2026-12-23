/*
 * NVGPUUserClient.cpp
 *
 * Full-resource IOUserClient implementation for NVGPUDirect.kext.
 */

#include "NVGPUUserClient.hpp"

#include <IOKit/IOLib.h>

#define super IOUserClient
OSDefineMetaClassAndStructors(NVGPUUserClient, IOUserClient)

static const char *kUCLogPrefix = "NVGPUDirect[UC]";

static IODirection flagsToDirection(uint64_t flags) {
    uint64_t dirBits = flags & 0x3ULL;
    if (dirBits == NVGPU_DMA_DIR_TO_DEVICE) {
        return kIODirectionOut;
    }
    if (dirBits == NVGPU_DMA_DIR_FROM_DEVICE) {
        return kIODirectionIn;
    }
    return kIODirectionInOut;
}

bool NVGPUUserClient::initWithTask(task_t owningTask, void *securityToken,
                                   UInt32 type, OSDictionary *properties) {
    if (!super::initWithTask(owningTask, securityToken, type, properties)) {
        return false;
    }

    fDriver = nullptr;
    fTask = owningTask;
    fDMALock = nullptr;
    fAsyncLock = nullptr;
    fTotalDMABytes = 0;
    fActiveDMACount = 0;
    fAsyncRegistered = false;
    fAsyncVectorMask = 0;
    fClientDied = 0;
    fClientClosed = 0;
    bzero(fAsyncRef, sizeof(fAsyncRef));
    bzero(fDMATable, sizeof(fDMATable));

    return true;
}

bool NVGPUUserClient::start(IOService *provider) {
    if (!super::start(provider)) {
        return false;
    }

    fDriver = OSDynamicCast(NVGPUDriver, provider);
    if (!fDriver || fDriver->isTerminated()) {
        return false;
    }

    fDMALock = IOLockAlloc();
    fAsyncLock = IOLockAlloc();
    if (!fDMALock || !fAsyncLock) {
        return false;
    }

    fDriver->clientDidOpen(this);
    return true;
}

IOReturn NVGPUUserClient::clientClose(void) {
    if (fDriver) {
        fDriver->unregisterNotificationClient(this);
    }

    if (fAsyncLock) {
        IOLockLock(fAsyncLock);
        fAsyncRegistered = false;
        fAsyncVectorMask = 0;
        IOLockUnlock(fAsyncLock);
    }

    /*
     * CRITICAL DART SAFETY:
     * Check whether this client still owns live DMA buffers or died abnormally
     * (e.g. SIGKILL/crash). If so, MUST quiesce Bus Master + PCIe FLR on the GPU
     * BEFORE releaseAllDMABuffers() unmaps a single DART PTE!
     */
    if (__atomic_exchange_n(&fClientClosed, 1, __ATOMIC_ACQ_REL) == 0) {
        bool hasActiveDMA = false;
        if (fDMALock) {
            IOLockLock(fDMALock);
            hasActiveDMA = (fActiveDMACount > 0);
            IOLockUnlock(fDMALock);
        }
        bool died = (__atomic_load_n(&fClientDied, __ATOMIC_ACQUIRE) != 0);
        if (fDriver) {
            fDriver->clientDidClose(this, hasActiveDMA, died);
        }
    }

    releaseAllDMABuffers();

    if (!isInactive()) {
        terminate();
    }
    return kIOReturnSuccess;
}

IOReturn NVGPUUserClient::clientDied(void) {
    IOLog("%s: client process died (activeDMA=%u)\n", kUCLogPrefix, fActiveDMACount);
    __atomic_store_n(&fClientDied, 1, __ATOMIC_RELEASE);
    return clientClose();
}

void NVGPUUserClient::stop(IOService *provider) {
    if (fDriver) {
        fDriver->unregisterNotificationClient(this);
    }
    if (__atomic_exchange_n(&fClientClosed, 1, __ATOMIC_ACQ_REL) == 0) {
        bool hasActiveDMA = false;
        if (fDMALock) {
            IOLockLock(fDMALock);
            hasActiveDMA = (fActiveDMACount > 0);
            IOLockUnlock(fDMALock);
        }
        bool died = (__atomic_load_n(&fClientDied, __ATOMIC_ACQUIRE) != 0);
        if (fDriver) {
            fDriver->clientDidClose(this, hasActiveDMA, died);
        }
    }
    releaseAllDMABuffers();
    super::stop(provider);
}

void NVGPUUserClient::free(void) {
    releaseAllDMABuffers();
    if (fDMALock) {
        IOLockFree(fDMALock);
        fDMALock = nullptr;
    }
    if (fAsyncLock) {
        IOLockFree(fAsyncLock);
        fAsyncLock = nullptr;
    }
    super::free();
}

IOReturn NVGPUUserClient::externalMethod(uint32_t selector,
                                         IOExternalMethodArguments *arguments,
                                         IOExternalMethodDispatch *dispatch,
                                         OSObject *target,
                                         void *reference) {
    static IOExternalMethodDispatch sMethodTable[kNVGPUMethodCount] = {
        /* 0: GetDeviceInfo   */ { &NVGPUUserClient::sDispatch, 0, 0, 0, sizeof(NVGPUDeviceInfo) },
        /* 1: ConfigRead      */ { &NVGPUUserClient::sDispatch, 2, 0, 1, 0 },
        /* 2: ConfigWrite     */ { &NVGPUUserClient::sDispatch, 3, 0, 0, 0 },
        /* 3: MMIORead        */ { &NVGPUUserClient::sDispatch, 3, 0, 1, 0 },
        /* 4: MMIOWrite       */ { &NVGPUUserClient::sDispatch, 4, 0, 0, 0 },
        /* 5: AllocDMA        */ { &NVGPUUserClient::sDispatch, 2, 0, 0, sizeof(NVGPUDMABufferInfo) },
        /* 6: PinUserDMA      */ { &NVGPUUserClient::sDispatch, 3, 0, 0, sizeof(NVGPUDMABufferInfo) },
        /* 7: FreeDMA         */ { &NVGPUUserClient::sDispatch, 1, 0, 0, 0 },
        /* 8: GetDMASegments  */ { &NVGPUUserClient::sDispatch, 2, 0, 1, kIOUCVariableStructureSize },
        /* 9: SyncDMA         */ { &NVGPUUserClient::sDispatch, 4, 0, 0, 0 },
        /* 10: ConfigureIRQ   */ { &NVGPUUserClient::sDispatch, 0, sizeof(NVGPUIRQConfig), 0, 0 },
        /* 11: RegisterIRQPort*/ { &NVGPUUserClient::sDispatch, 1, 0, 0, 0 },
        /* 12: ResetDevice    */ { &NVGPUUserClient::sDispatch, 1, 0, 0, 0 },
        /* 13: SetBusControl  */ { &NVGPUUserClient::sDispatch, 2, 0, 0, 0 },
        /* 14: GetPCIePath    */ { &NVGPUUserClient::sDispatch, 0, 0, 0, sizeof(NVGPUPCIePathInfo) },
        /* 15: TunePCIe       */ { &NVGPUUserClient::sDispatch, 2, 0, 0, sizeof(NVGPUPCIePathInfo) },
        /* 16: ResizeBar      */ { &NVGPUUserClient::sDispatch, 1, 0, 0, sizeof(NVGPUDeviceInfo) },
    };

    if (selector >= kNVGPUMethodCount) {
        return kIOReturnUnsupported;
    }
    if (!fDriver || fDriver->isTerminated()) {
        return kIOReturnNotReady;
    }

    dispatch = &sMethodTable[selector];
    target = this;
    reference = reinterpret_cast<void *>(static_cast<uintptr_t>(selector));
    return super::externalMethod(selector, arguments, dispatch, target, reference);
}

IOReturn NVGPUUserClient::sDispatch(OSObject *target, void *reference, IOExternalMethodArguments *args) {
    NVGPUUserClient *self = static_cast<NVGPUUserClient *>(target);
    uint32_t selector = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(reference));

    switch (selector) {
        case kNVGPUMethodGetDeviceInfo:   return self->methodGetDeviceInfo(args);
        case kNVGPUMethodConfigRead:      return self->methodConfigRead(args);
        case kNVGPUMethodConfigWrite:     return self->methodConfigWrite(args);
        case kNVGPUMethodMMIORead:        return self->methodMMIORead(args);
        case kNVGPUMethodMMIOWrite:       return self->methodMMIOWrite(args);
        case kNVGPUMethodAllocDMA:        return self->methodAllocDMA(args);
        case kNVGPUMethodPinUserDMA:      return self->methodPinUserDMA(args);
        case kNVGPUMethodFreeDMA:         return self->methodFreeDMA(args);
        case kNVGPUMethodGetDMASegments:  return self->methodGetDMASegments(args);
        case kNVGPUMethodSyncDMA:         return self->methodSyncDMA(args);
        case kNVGPUMethodConfigureIRQ:    return self->methodConfigureIRQ(args);
        case kNVGPUMethodRegisterIRQPort: return self->methodRegisterIRQPort(args);
        case kNVGPUMethodResetDevice:     return self->methodResetDevice(args);
        case kNVGPUMethodSetBusControl:   return self->methodSetBusControl(args);
        case kNVGPUMethodGetPCIePath:     return self->methodGetPCIePath(args);
        case kNVGPUMethodTunePCIe:        return self->methodTunePCIe(args);
        case kNVGPUMethodResizeBar:       return self->methodResizeBar(args);
        default:                          return kIOReturnUnsupported;
    }
}

IOReturn NVGPUUserClient::clientMemoryForType(UInt32 type,
                                              IOOptionBits *options,
                                              IOMemoryDescriptor **memory) {
    if (!fDriver || fDriver->isTerminated() || !options || !memory) {
        return kIOReturnNotReady;
    }

    uint32_t baseType = type & NVGPU_MEM_TYPE_MASK;
    uint32_t flags = type & ~NVGPU_MEM_TYPE_MASK;

    /* 1. Shared low-latency IRQ telemetry page */
    if (baseType == NVGPU_MEM_TYPE_IRQ_PAGE) {
        IOBufferMemoryDescriptor *irqMem = fDriver->getSharedIRQMemory();
        if (!irqMem) {
            return kIOReturnNotReady;
        }
        irqMem->retain();
        *memory = irqMem;
        *options = kIOMapDefaultCache;
        return kIOReturnSuccess;
    }

    /* 2. PCIe BARs / Expansion ROM (0 .. NVGPU_MAX_BARS-1) */
    if (baseType < NVGPU_MAX_BARS) {
        IODeviceMemory *barMem = fDriver->getBarMemory(baseType);
        if (!barMem) {
            return kIOReturnBadArgument;
        }
        barMem->retain();
        *memory = barMem;

        if (flags & NVGPU_MEM_FLAG_WRITE_COMBINE) {
            *options = kIOMapWriteCombineCache;
        } else {
            *options = kIOMapInhibitCache;
        }
        return kIOReturnSuccess;
    }

    /* 3. Kernel-allocated DMA buffers (NVGPU_MEM_TYPE_DMA_BASE + handle) */
    if (baseType >= NVGPU_MEM_TYPE_DMA_BASE) {
        uint32_t handle = baseType - NVGPU_MEM_TYPE_DMA_BASE;
        if (handle >= NVGPU_MAX_DMA_BUFFERS) {
            return kIOReturnBadArgument;
        }

        IOLockLock(fDMALock);
        NVGPUDMAEntry *entry = &fDMATable[handle];
        if (!entry->inUse || !entry->isKernelBuffer || !entry->memDesc) {
            IOLockUnlock(fDMALock);
            return kIOReturnBadArgument;
        }
        entry->memDesc->retain();
        *memory = entry->memDesc;
        IOLockUnlock(fDMALock);

        if (flags & NVGPU_MEM_FLAG_WRITE_COMBINE) {
            *options = kIOMapWriteCombineCache;
        } else if (flags & NVGPU_MEM_FLAG_UNCACHED) {
            *options = kIOMapInhibitCache;
        } else {
            *options = kIOMapDefaultCache;
        }
        return kIOReturnSuccess;
    }

    return kIOReturnBadArgument;
}

IOReturn NVGPUUserClient::methodGetDeviceInfo(IOExternalMethodArguments *args) {
    NVGPUDeviceInfo *info = reinterpret_cast<NVGPUDeviceInfo *>(args->structureOutput);
    fDriver->fillDeviceInfo(info);

    IOLockLock(fDMALock);
    info->total_dma_bytes = fTotalDMABytes;
    info->active_dma_count = fActiveDMACount;
    IOLockUnlock(fDMALock);

    args->structureOutputSize = sizeof(NVGPUDeviceInfo);
    return kIOReturnSuccess;
}

IOReturn NVGPUUserClient::methodConfigRead(IOExternalMethodArguments *args) {
    IOPCIDevice *pci = fDriver->getPCIDevice();
    if (!pci) {
        return kIOReturnNotReady;
    }

    uint64_t offset = args->scalarInput[0];
    uint64_t width = args->scalarInput[1];
    if (offset >= 4096 || (width != 1 && width != 2 && width != 4) || (offset & (width - 1)) != 0) {
        return kIOReturnBadArgument;
    }

    uint64_t val = 0;
    if (width == 1) {
        val = pci->extendedConfigRead8((IOByteCount)offset);
    } else if (width == 2) {
        val = pci->extendedConfigRead16((IOByteCount)offset);
    } else {
        val = pci->extendedConfigRead32((IOByteCount)offset);
    }

    args->scalarOutput[0] = val;
    args->scalarOutputCount = 1;
    return kIOReturnSuccess;
}

IOReturn NVGPUUserClient::methodConfigWrite(IOExternalMethodArguments *args) {
    IOPCIDevice *pci = fDriver->getPCIDevice();
    if (!pci) {
        return kIOReturnNotReady;
    }

    uint64_t offset = args->scalarInput[0];
    uint64_t width = args->scalarInput[1];
    uint64_t val = args->scalarInput[2];
    if (offset >= 4096 || (width != 1 && width != 2 && width != 4) || (offset & (width - 1)) != 0) {
        return kIOReturnBadArgument;
    }

    if (width == 1) {
        pci->extendedConfigWrite8((IOByteCount)offset, (UInt8)val);
    } else if (width == 2) {
        pci->extendedConfigWrite16((IOByteCount)offset, (UInt16)val);
    } else {
        pci->extendedConfigWrite32((IOByteCount)offset, (UInt32)val);
    }

    return kIOReturnSuccess;
}

IOReturn NVGPUUserClient::methodMMIORead(IOExternalMethodArguments *args) {
    uint32_t barIdx = (uint32_t)args->scalarInput[0];
    uint64_t offset = args->scalarInput[1];
    uint32_t width = (uint32_t)args->scalarInput[2];
    uint64_t val = 0;
    IOReturn ret = fDriver->mmioRead(barIdx, offset, width, &val);
    if (ret == kIOReturnSuccess) {
        args->scalarOutput[0] = val;
        args->scalarOutputCount = 1;
    }
    return ret;
}

IOReturn NVGPUUserClient::methodMMIOWrite(IOExternalMethodArguments *args) {
    uint32_t barIdx = (uint32_t)args->scalarInput[0];
    uint64_t offset = args->scalarInput[1];
    uint32_t width = (uint32_t)args->scalarInput[2];
    uint64_t val = args->scalarInput[3];
    return fDriver->mmioWrite(barIdx, offset, width, val);
}

/*
 * Helper: wires descriptor, translates through the GPU's IODARTMapper using IODMACommand,
 * captures all 64-bit IOVA scatter-gather segments, and stores into fDMATable.
 */
IOReturn NVGPUUserClient::registerDMABuffer(IOMemoryDescriptor *desc, bool isKernelBuf,
                                            uint64_t size, uint64_t flags, IODirection dir,
                                            NVGPUDMABufferInfo *outInfo) {
    IOReturn ret = desc->prepare(dir);
    if (ret != kIOReturnSuccess) {
        IOLog("%s: IOMemoryDescriptor::prepare(size=0x%llx) failed: 0x%x\n",
              kUCLogPrefix, (unsigned long long)size, ret);
        return ret;
    }

    uint8_t addrBits = (flags & NVGPU_DMA_FLAG_32BIT_IOVA) ? 32 : 64;
    IODMACommand *dmaCmd = IODMACommand::withSpecification(
        kIODMACommandOutputHost64,
        addrBits,
        0, /* unlimited maxSegmentSize — lets DART coalesce contiguous IOVAs */
        IODMACommand::kMapped,
        0, /* unlimited maxTransferSize */
        1,
        fDriver->getIOMapper(),
        nullptr);

    if (!dmaCmd) {
        desc->complete(dir);
        return kIOReturnNoMemory;
    }

    ret = dmaCmd->setMemoryDescriptor(desc, /* autoPrepare */ false);
    if (ret != kIOReturnSuccess) {
        dmaCmd->release();
        desc->complete(dir);
        return ret;
    }

    ret = dmaCmd->prepare(0, size, /* flushCache */ true, /* synchronize */ true);
    if (ret != kIOReturnSuccess) {
        IOLog("%s: IODMACommand::prepare(size=0x%llx) failed: 0x%x\n",
              kUCLogPrefix, (unsigned long long)size, ret);
        dmaCmd->clearMemoryDescriptor(false);
        dmaCmd->release();
        desc->complete(dir);
        return ret;
    }

    /* Pass 1: count total IOVA scatter-gather segments */
    uint32_t totalSegs = 0;
    uint64_t offset = 0;
    IODMACommand::Segment64 batch[64];
    while (offset < size) {
        uint32_t n = 64;
        ret = dmaCmd->gen64IOVMSegments(&offset, batch, &n);
        if (ret != kIOReturnSuccess || n == 0) {
            break;
        }
        totalSegs += n;
    }

    if (ret != kIOReturnSuccess || totalSegs == 0) {
        IOLog("%s: gen64IOVMSegments count failed: ret=0x%x segs=%u\n", kUCLogPrefix, ret, totalSegs);
        dmaCmd->complete(false, false);
        dmaCmd->clearMemoryDescriptor(false);
        dmaCmd->release();
        desc->complete(dir);
        return (ret != kIOReturnSuccess) ? ret : kIOReturnInternalError;
    }

    size_t segBytes = (size_t)totalSegs * sizeof(NVGPUDMASegment);
    NVGPUDMASegment *segArray = reinterpret_cast<NVGPUDMASegment *>(IOMallocData(segBytes));
    if (!segArray) {
        dmaCmd->complete(false, false);
        dmaCmd->clearMemoryDescriptor(false);
        dmaCmd->release();
        desc->complete(dir);
        return kIOReturnNoMemory;
    }

    /* Pass 2: fill scatter-gather segment array */
    offset = 0;
    uint32_t written = 0;
    while (offset < size && written < totalSegs) {
        uint32_t n = (totalSegs - written > 64) ? 64 : (totalSegs - written);
        ret = dmaCmd->gen64IOVMSegments(&offset, batch, &n);
        if (ret != kIOReturnSuccess || n == 0) {
            break;
        }
        for (uint32_t i = 0; i < n; i++) {
            segArray[written].iova = batch[i].fIOVMAddr;
            segArray[written].length = batch[i].fLength;
            written++;
        }
    }

    if (ret != kIOReturnSuccess || written == 0) {
        IOFreeData(segArray, segBytes);
        dmaCmd->complete(false, false);
        dmaCmd->clearMemoryDescriptor(false);
        dmaCmd->release();
        desc->complete(dir);
        return (ret != kIOReturnSuccess) ? ret : kIOReturnInternalError;
    }

    /* Insert into client DMA handle table */
    IOLockLock(fDMALock);
    int slot = -1;
    for (int i = 0; i < NVGPU_MAX_DMA_BUFFERS; i++) {
        if (!fDMATable[i].inUse) {
            slot = i;
            break;
        }
    }

    if (slot < 0) {
        IOLockUnlock(fDMALock);
        IOFreeData(segArray, segBytes);
        dmaCmd->complete(false, false);
        dmaCmd->clearMemoryDescriptor(false);
        dmaCmd->release();
        desc->complete(dir);
        return kIOReturnNoResources;
    }

    NVGPUDMAEntry *entry = &fDMATable[slot];
    entry->inUse = true;
    entry->isKernelBuffer = isKernelBuf;
    entry->size = size;
    entry->flags = flags;
    entry->direction = dir;
    entry->memDesc = desc; /* caller transfers ownership on success */
    entry->dmaCmd = dmaCmd;
    entry->segments = segArray;
    entry->numSegments = written;

    fTotalDMABytes += size;
    fActiveDMACount++;
    fDriver->noteDMACountDelta(1);
    uint64_t totalAfter = fTotalDMABytes;
    IOLockUnlock(fDMALock);

    bzero(outInfo, sizeof(*outInfo));
    outInfo->handle = (uint32_t)slot;
    outInfo->num_segments = written;
    outInfo->size = size;
    outInfo->first_iova = segArray[0].iova;
    outInfo->first_length = segArray[0].length;
    outInfo->flags = flags;
    outInfo->total_dma_bytes = totalAfter;

    return kIOReturnSuccess;
}

IOReturn NVGPUUserClient::methodAllocDMA(IOExternalMethodArguments *args) {
    uint64_t size = args->scalarInput[0];
    uint64_t flags = args->scalarInput[1];
    if (size == 0) {
        return kIOReturnBadArgument;
    }

    /* Round up to host/DART page size (16 KB on Apple Silicon) */
    size = ((size + PAGE_SIZE - 1) / PAGE_SIZE) * PAGE_SIZE;

    IODirection dir = flagsToDirection(flags);
    IOOptionBits opts = (IOOptionBits)dir | kIOMemoryKernelUserShared;
    if (flags & NVGPU_DMA_FLAG_CONTIGUOUS) {
        opts |= kIOMemoryPhysicallyContiguous;
    }

    IOBufferMemoryDescriptor *buf = IOBufferMemoryDescriptor::inTaskWithOptions(
        kernel_task, opts, (vm_size_t)size, PAGE_SIZE);
    if (!buf) {
        IOLog("%s: IOBufferMemoryDescriptor alloc failed for size=0x%llx\n",
              kUCLogPrefix, (unsigned long long)size);
        return kIOReturnNoMemory;
    }

    NVGPUDMABufferInfo *outInfo = reinterpret_cast<NVGPUDMABufferInfo *>(args->structureOutput);
    IOReturn ret = registerDMABuffer(buf, /* isKernelBuf */ true, size, flags, dir, outInfo);
    if (ret != kIOReturnSuccess) {
        buf->release();
        return ret;
    }

    args->structureOutputSize = sizeof(NVGPUDMABufferInfo);
    return kIOReturnSuccess;
}

IOReturn NVGPUUserClient::methodPinUserDMA(IOExternalMethodArguments *args) {
    mach_vm_address_t userVA = (mach_vm_address_t)args->scalarInput[0];
    mach_vm_size_t size = (mach_vm_size_t)args->scalarInput[1];
    uint64_t flags = args->scalarInput[2];
    if (userVA == 0 || size == 0) {
        return kIOReturnBadArgument;
    }

    IODirection dir = flagsToDirection(flags);
    IOMemoryDescriptor *desc = IOMemoryDescriptor::withAddressRange(
        userVA, size, (IOOptionBits)dir, fTask);
    if (!desc) {
        IOLog("%s: IOMemoryDescriptor::withAddressRange(va=0x%llx, size=0x%llx) failed\n",
              kUCLogPrefix, (unsigned long long)userVA, (unsigned long long)size);
        return kIOReturnNoMemory;
    }

    NVGPUDMABufferInfo *outInfo = reinterpret_cast<NVGPUDMABufferInfo *>(args->structureOutput);
    IOReturn ret = registerDMABuffer(desc, /* isKernelBuf */ false, size, flags, dir, outInfo);
    if (ret != kIOReturnSuccess) {
        desc->release();
        return ret;
    }

    args->structureOutputSize = sizeof(NVGPUDMABufferInfo);
    return kIOReturnSuccess;
}

void NVGPUUserClient::releaseDMAEntryLocked(NVGPUDMAEntry *entry) {
    if (!entry->inUse) {
        return;
    }
    if (entry->dmaCmd) {
        entry->dmaCmd->complete(/* invalidateCache */ true, /* synchronize */ true);
        entry->dmaCmd->clearMemoryDescriptor(false);
        entry->dmaCmd->release();
        entry->dmaCmd = nullptr;
    }
    if (entry->memDesc) {
        entry->memDesc->complete(entry->direction);
        entry->memDesc->release();
        entry->memDesc = nullptr;
    }
    if (entry->segments) {
        IOFreeData(entry->segments, (size_t)entry->numSegments * sizeof(NVGPUDMASegment));
        entry->segments = nullptr;
    }
    if (fTotalDMABytes >= entry->size) {
        fTotalDMABytes -= entry->size;
    } else {
        fTotalDMABytes = 0;
    }
    if (fActiveDMACount > 0) {
        fActiveDMACount--;
        if (fDriver) {
            fDriver->noteDMACountDelta(-1);
        }
    }
    bzero(entry, sizeof(*entry));
}

void NVGPUUserClient::releaseAllDMABuffers(void) {
    if (!fDMALock) {
        return;
    }
    IOLockLock(fDMALock);
    for (int i = 0; i < NVGPU_MAX_DMA_BUFFERS; i++) {
        if (fDMATable[i].inUse) {
            releaseDMAEntryLocked(&fDMATable[i]);
        }
    }
    IOLockUnlock(fDMALock);
}

IOReturn NVGPUUserClient::methodFreeDMA(IOExternalMethodArguments *args) {
    uint32_t handle = (uint32_t)args->scalarInput[0];
    if (handle >= NVGPU_MAX_DMA_BUFFERS) {
        return kIOReturnBadArgument;
    }

    IOLockLock(fDMALock);
    if (!fDMATable[handle].inUse) {
        IOLockUnlock(fDMALock);
        return kIOReturnNotFound;
    }
    releaseDMAEntryLocked(&fDMATable[handle]);
    IOLockUnlock(fDMALock);
    return kIOReturnSuccess;
}

IOReturn NVGPUUserClient::methodGetDMASegments(IOExternalMethodArguments *args) {
    uint32_t handle = (uint32_t)args->scalarInput[0];
    uint32_t startIdx = (uint32_t)args->scalarInput[1];
    if (handle >= NVGPU_MAX_DMA_BUFFERS) {
        return kIOReturnBadArgument;
    }

    IOLockLock(fDMALock);
    NVGPUDMAEntry *entry = &fDMATable[handle];
    if (!entry->inUse || !entry->segments) {
        IOLockUnlock(fDMALock);
        return kIOReturnNotFound;
    }

    uint32_t total = entry->numSegments;
    uint32_t avail = (startIdx < total) ? (total - startIdx) : 0;

    /* Handle both small inline structureOutput and large descriptor-backed structureOutputDescriptor */
    if (args->structureOutputDescriptor) {
        uint64_t capBytes = args->structureOutputDescriptor->getLength();
        uint32_t maxCopy = (uint32_t)(capBytes / sizeof(NVGPUDMASegment));
        uint32_t toCopy = (avail < maxCopy) ? avail : maxCopy;

        if (toCopy > 0) {
            IOReturn prepRet = args->structureOutputDescriptor->prepare(kIODirectionIn);
            if (prepRet != kIOReturnSuccess) {
                IOLockUnlock(fDMALock);
                return prepRet;
            }
            args->structureOutputDescriptor->writeBytes(
                0, &entry->segments[startIdx], (IOByteCount)toCopy * sizeof(NVGPUDMASegment));
            args->structureOutputDescriptor->complete(kIODirectionIn);
        }
        args->structureOutputSize = toCopy * sizeof(NVGPUDMASegment);
        args->scalarOutput[0] = toCopy;
        args->scalarOutputCount = 1;
        IOLockUnlock(fDMALock);
        return kIOReturnSuccess;
    }

    uint32_t maxCopy = (uint32_t)(args->structureOutputSize / sizeof(NVGPUDMASegment));
    uint32_t toCopy = (avail < maxCopy) ? avail : maxCopy;
    if (toCopy > 0 && args->structureOutput) {
        bcopy(&entry->segments[startIdx], args->structureOutput,
              (size_t)toCopy * sizeof(NVGPUDMASegment));
    }
    args->structureOutputSize = toCopy * sizeof(NVGPUDMASegment);
    args->scalarOutput[0] = toCopy;
    args->scalarOutputCount = 1;
    IOLockUnlock(fDMALock);
    return kIOReturnSuccess;
}

IOReturn NVGPUUserClient::methodSyncDMA(IOExternalMethodArguments *args) {
    uint32_t handle = (uint32_t)args->scalarInput[0];
    uint64_t offset = args->scalarInput[1];
    uint64_t length = args->scalarInput[2];
    uint32_t syncDir = (uint32_t)args->scalarInput[3];
    if (handle >= NVGPU_MAX_DMA_BUFFERS) {
        return kIOReturnBadArgument;
    }

    IOLockLock(fDMALock);
    NVGPUDMAEntry *entry = &fDMATable[handle];
    if (!entry->inUse || !entry->dmaCmd) {
        IOLockUnlock(fDMALock);
        return kIOReturnNotFound;
    }
    if (length == 0) {
        length = entry->size;
    }
    if (offset + length > entry->size) {
        IOLockUnlock(fDMALock);
        return kIOReturnBadArgument;
    }

    IOOptionBits syncOpt = kIODirectionOutIn;
    if (syncDir == NVGPU_SYNC_TO_DEVICE) {
        syncOpt = kIODirectionOut;
    } else if (syncDir == NVGPU_SYNC_FROM_DEVICE) {
        syncOpt = kIODirectionIn;
    }

    IOReturn ret = entry->dmaCmd->synchronize(syncOpt);
    IOLockUnlock(fDMALock);
    return ret;
}

IOReturn NVGPUUserClient::methodConfigureIRQ(IOExternalMethodArguments *args) {
    const NVGPUIRQConfig *cfg = reinterpret_cast<const NVGPUIRQConfig *>(args->structureInput);
    return fDriver->configureIRQ(cfg);
}

IOReturn NVGPUUserClient::methodRegisterIRQPort(IOExternalMethodArguments *args) {
    uint32_t mask = (uint32_t)args->scalarInput[0];
    if (!args->asyncWakePort) {
        IOLockLock(fAsyncLock);
        fAsyncRegistered = false;
        fAsyncVectorMask = 0;
        IOLockUnlock(fAsyncLock);
        fDriver->unregisterNotificationClient(this);
        return kIOReturnSuccess;
    }

    IOLockLock(fAsyncLock);
    bcopy(args->asyncReference, fAsyncRef, sizeof(OSAsyncReference64));
    fAsyncVectorMask = mask;
    fAsyncRegistered = true;
    IOLockUnlock(fAsyncLock);

    fDriver->registerNotificationClient(this);
    return kIOReturnSuccess;
}

void NVGPUUserClient::notifyIRQAsync(uint32_t vector, uint64_t count, uint64_t timestampTicks) {
    OSAsyncReference64 refCopy;
    bool shouldSend = false;

    IOLockLock(fAsyncLock);
    if (fAsyncRegistered && (vector < 32) && (fAsyncVectorMask & (1U << vector))) {
        bcopy(fAsyncRef, refCopy, sizeof(OSAsyncReference64));
        shouldSend = true;
    }
    IOLockUnlock(fAsyncLock);

    if (shouldSend) {
        io_user_reference_t asyncArgs[3] = {
            (io_user_reference_t)vector,
            (io_user_reference_t)count,
            (io_user_reference_t)timestampTicks
        };
        sendAsyncResult64(refCopy, kIOReturnSuccess, asyncArgs, 3);
    }
}

IOReturn NVGPUUserClient::methodResetDevice(IOExternalMethodArguments *args) {
    uint32_t resetType = (uint32_t)args->scalarInput[0];
    return fDriver->resetDevice(resetType);
}

IOReturn NVGPUUserClient::methodSetBusControl(IOExternalMethodArguments *args) {
    bool memEn = args->scalarInput[0] != 0;
    bool busEn = args->scalarInput[1] != 0;
    return fDriver->setBusControl(memEn, busEn);
}

IOReturn NVGPUUserClient::methodGetPCIePath(IOExternalMethodArguments *args) {
    NVGPUPCIePathInfo *pathInfo = reinterpret_cast<NVGPUPCIePathInfo *>(args->structureOutput);
    fDriver->fillPCIePathInfo(pathInfo);
    args->structureOutputSize = sizeof(NVGPUPCIePathInfo);
    return kIOReturnSuccess;
}

IOReturn NVGPUUserClient::methodTunePCIe(IOExternalMethodArguments *args) {
    uint32_t reqMPS = (uint32_t)args->scalarInput[0];
    uint32_t reqMRRS = (uint32_t)args->scalarInput[1];
    NVGPUPCIePathInfo *outPath = reinterpret_cast<NVGPUPCIePathInfo *>(args->structureOutput);
    IOReturn ret = fDriver->tunePCIeLink(reqMPS, reqMRRS, outPath);
    if (ret == kIOReturnSuccess) {
        args->structureOutputSize = sizeof(NVGPUPCIePathInfo);
    }
    return ret;
}

IOReturn NVGPUUserClient::methodResizeBar(IOExternalMethodArguments *args) {
    uint64_t targetSizeMB = args->scalarInput[0];
    NVGPUDeviceInfo *outInfo = reinterpret_cast<NVGPUDeviceInfo *>(args->structureOutput);
    IOReturn ret = fDriver->resizeBar1(targetSizeMB, outInfo);
    if (ret == kIOReturnSuccess) {
        IOLockLock(fDMALock);
        outInfo->total_dma_bytes = fTotalDMABytes;
        outInfo->active_dma_count = fActiveDMACount;
        IOLockUnlock(fDMALock);
        args->structureOutputSize = sizeof(NVGPUDeviceInfo);
    }
    return ret;
}
