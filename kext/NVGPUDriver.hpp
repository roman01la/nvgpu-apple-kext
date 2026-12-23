/*
 * NVGPUDriver.hpp
 *
 * IOKit PCIe kernel driver for direct, unrestricted NVIDIA GPU access
 * over Thunderbolt/USB4 on Apple Silicon.
 */

#ifndef NVGPU_DRIVER_HPP
#define NVGPU_DRIVER_HPP

#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IOFilterInterruptEventSource.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOMapper.h>
#include <IOKit/IOService.h>
#include <IOKit/IOWorkLoop.h>
#include <IOKit/pci/IOPCIDevice.h>
#include <IOKit/pwr_mgt/IOPM.h>

#include "../include/nvgpu_shared.h"

class NVGPUUserClient;

struct NVGPUIRQAckConfig {
    volatile uint32_t enabled;
    volatile uint32_t offset;
    volatile uint32_t value;
};

class NVGPUDriver : public IOService {
    OSDeclareDefaultStructors(NVGPUDriver)

public:
    virtual bool init(OSDictionary *dictionary = nullptr) APPLE_KEXT_OVERRIDE;
    virtual IOService *probe(IOService *provider, SInt32 *score) APPLE_KEXT_OVERRIDE;
    virtual bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual bool willTerminate(IOService *provider, IOOptionBits options) APPLE_KEXT_OVERRIDE;
    virtual bool didTerminate(IOService *provider, IOOptionBits options, bool *defer) APPLE_KEXT_OVERRIDE;
    virtual void free(void) APPLE_KEXT_OVERRIDE;
    virtual IOReturn setPowerState(unsigned long powerStateOrdinal,
                                   IOService *whatDevice) APPLE_KEXT_OVERRIDE;

    /* Accessors for NVGPUUserClient */
    IOPCIDevice *getPCIDevice(void) const { return fPCIDevice; }
    IOMapper *getIOMapper(void) const { return fIOMapper; }
    IOBufferMemoryDescriptor *getSharedIRQMemory(void) const { return fSharedIRQMem; }
    bool isTerminated(void) const { return __atomic_load_n(&fTerminated, __ATOMIC_ACQUIRE) != 0; }

    void fillDeviceInfo(NVGPUDeviceInfo *info) const;
    void fillPCIePathInfo(NVGPUPCIePathInfo *pathInfo) const;
    IOReturn tunePCIeLink(uint32_t reqMPSBytes, uint32_t reqMRRSBytes, NVGPUPCIePathInfo *outPathInfo);

    IODeviceMemory *getBarMemory(uint32_t barIndex) const;
    IOReturn mmioRead(uint32_t barIndex, uint64_t offset, uint32_t width, uint64_t *outValue);
    IOReturn mmioWrite(uint32_t barIndex, uint64_t offset, uint32_t width, uint64_t value);
    IOReturn configureIRQ(const NVGPUIRQConfig *cfg);
    IOReturn resetDevice(uint32_t resetType);
    IOReturn setBusControl(bool memEnable, bool busLeadEnable);
    IOReturn quiesceDevice(bool forceReset);
    IOReturn resizeBar1(uint64_t targetSizeMB, NVGPUDeviceInfo *outInfo);

    void noteDMACountDelta(int32_t delta);
    void clientDidOpen(NVGPUUserClient *client);
    void clientDidClose(NVGPUUserClient *client, bool hasActiveDMA, bool clientDied);

    void registerNotificationClient(NVGPUUserClient *client);
    void unregisterNotificationClient(NVGPUUserClient *client);

private:
    bool setupInterrupts(void);
    void teardownInterrupts(void);
    void queryPCIeLinkInfo(uint32_t *outSpeed, uint32_t *outWidth) const;
    uint32_t collectPCIePath(IOPCIDevice **outDevices, uint32_t maxDevices) const;
    IOReturn programBarLayoutLocked(void);

    static bool handleInterruptFilter(OSObject *owner, IOFilterInterruptEventSource *sender);
    static void handleInterruptAction(OSObject *owner, IOInterruptEventSource *sender, int count);

    IOPCIDevice *fPCIDevice;
    IOMapper *fIOMapper;
    IOWorkLoop *fWorkLoop;
    IOLock *fClientLock;
    IOLock *fMMIOLock;
    IOLock *fResetLock;

    IOMemoryMap *fBarMaps[NVGPU_MAX_BARS];
    IODeviceMemory *fCustomBarMem[NVGPU_MAX_BARS];
    uint32_t fNumBars;

    bool fOrigBarsCaptured;
    uint64_t fOrigBar1Pci;
    uint64_t fOrigBar1Cpu;
    uint64_t fOrigBar1Len;
    uint64_t fOrigBar2Pci;
    uint64_t fOrigBar2Cpu;
    uint64_t fOrigBar2Len;

    bool fActiveRebarValid;
    uint16_t fActiveRebarCtrlOff;
    uint32_t fActiveRebarSizeCode;
    uint64_t fActiveBar1Pci;
    uint64_t fActiveBar1Cpu;
    uint64_t fActiveBar1Len;
    uint64_t fActiveBar2Pci;
    uint64_t fActiveBar2Cpu;
    uint64_t fActiveBar2Len;
    uint64_t fActiveWinBasePci;
    uint64_t fActiveWinEndPci;

    IOBufferMemoryDescriptor *fSharedIRQMem;
    NVGPUSharedIRQPage *fSharedIRQPage;

    IOFilterInterruptEventSource *fIRQSources[NVGPU_MAX_IRQ_VECTORS];
    int fIRQSourceIndices[NVGPU_MAX_IRQ_VECTORS];
    NVGPUIRQAckConfig fIRQAck[NVGPU_MAX_IRQ_VECTORS];
    uint32_t fNumIRQVectors;
    uint32_t fIRQType;
    uint32_t fMSIXTableSize;

    NVGPUUserClient *fNotifyClient;
    uint32_t fActiveClientCount;
    volatile uint32_t fGlobalActiveDMACount;
    volatile uint32_t fBusLeadEnabled;
    volatile uint32_t fTerminated;
    bool fPMInited;
    uint64_t fDartPageSize;
};

#endif /* NVGPU_DRIVER_HPP */
