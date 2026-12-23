/*
 * NVGPUUserClient.hpp
 *
 * IOUserClient interface exposing full GPU BARs, PCIe config space,
 * unlimited-pool kernel/user DMA (bypassing DriverKit's ~1.5 GB cap),
 * and low-latency MSI/MSI-X interrupts to userspace clients.
 */

#ifndef NVGPU_USER_CLIENT_HPP
#define NVGPU_USER_CLIENT_HPP

#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IODMACommand.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <IOKit/IOUserClient.h>

#include "NVGPUDriver.hpp"

struct NVGPUDMAEntry {
    bool inUse;
    bool isKernelBuffer; /* true if allocated via AllocDMA (mappable via clientMemoryForType) */
    uint64_t size;
    uint64_t flags;
    IODirection direction;
    IOMemoryDescriptor *memDesc;
    IODMACommand *dmaCmd;
    NVGPUDMASegment *segments;
    uint32_t numSegments;
};

class NVGPUUserClient : public IOUserClient {
    OSDeclareDefaultStructors(NVGPUUserClient)

public:
    virtual bool initWithTask(task_t owningTask, void *securityToken,
                              UInt32 type, OSDictionary *properties) APPLE_KEXT_OVERRIDE;
    virtual bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual IOReturn clientClose(void) APPLE_KEXT_OVERRIDE;
    virtual IOReturn clientDied(void) APPLE_KEXT_OVERRIDE;
    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void free(void) APPLE_KEXT_OVERRIDE;

    virtual IOReturn externalMethod(uint32_t selector,
                                    IOExternalMethodArguments *arguments,
                                    IOExternalMethodDispatch *dispatch = nullptr,
                                    OSObject *target = nullptr,
                                    void *reference = nullptr) APPLE_KEXT_OVERRIDE;

    virtual IOReturn clientMemoryForType(UInt32 type,
                                         IOOptionBits *options,
                                         IOMemoryDescriptor **memory) APPLE_KEXT_OVERRIDE;

    void notifyIRQAsync(uint32_t vector, uint64_t count, uint64_t timestampTicks);

private:
    IOReturn methodGetDeviceInfo(IOExternalMethodArguments *args);
    IOReturn methodConfigRead(IOExternalMethodArguments *args);
    IOReturn methodConfigWrite(IOExternalMethodArguments *args);
    IOReturn methodMMIORead(IOExternalMethodArguments *args);
    IOReturn methodMMIOWrite(IOExternalMethodArguments *args);
    IOReturn methodAllocDMA(IOExternalMethodArguments *args);
    IOReturn methodPinUserDMA(IOExternalMethodArguments *args);
    IOReturn methodFreeDMA(IOExternalMethodArguments *args);
    IOReturn methodGetDMASegments(IOExternalMethodArguments *args);
    IOReturn methodSyncDMA(IOExternalMethodArguments *args);
    IOReturn methodConfigureIRQ(IOExternalMethodArguments *args);
    IOReturn methodRegisterIRQPort(IOExternalMethodArguments *args);
    IOReturn methodResetDevice(IOExternalMethodArguments *args);
    IOReturn methodSetBusControl(IOExternalMethodArguments *args);
    IOReturn methodGetPCIePath(IOExternalMethodArguments *args);
    IOReturn methodTunePCIe(IOExternalMethodArguments *args);
    IOReturn methodResizeBar(IOExternalMethodArguments *args);

    IOReturn registerDMABuffer(IOMemoryDescriptor *desc, bool isKernelBuf,
                               uint64_t size, uint64_t flags, IODirection dir,
                               NVGPUDMABufferInfo *outInfo);
    void releaseDMAEntryLocked(NVGPUDMAEntry *entry);
    void releaseAllDMABuffers(void);

    static IOReturn sDispatch(OSObject *target, void *reference, IOExternalMethodArguments *args);

    NVGPUDriver *fDriver;
    task_t fTask;
    IOLock *fDMALock;
    IOLock *fAsyncLock;

    NVGPUDMAEntry fDMATable[NVGPU_MAX_DMA_BUFFERS];
    uint64_t fTotalDMABytes;
    uint32_t fActiveDMACount;

    bool fAsyncRegistered;
    uint32_t fAsyncVectorMask;
    OSAsyncReference64 fAsyncRef;
    volatile uint32_t fClientDied;
    volatile uint32_t fClientClosed;
};

#endif /* NVGPU_USER_CLIENT_HPP */
