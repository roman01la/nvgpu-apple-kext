/* SPDX-License-Identifier: MIT */
/*
 * NVGPUHDADriver.hpp
 *
 * IOKit PCIe kernel driver & IOUserClient for NVIDIA Blackwell PCI Function .1
 * High Definition Audio (HDA) controllers (class 0x040300, vendor 0x10de) over
 * USB4/Thunderbolt on Apple Silicon.
 *
 * Strictly isolated from NVGPUDriver (Function .0) so GPU user-clients continue
 * matching "NVGPUDriver" exclusively while nvgpu-audiod matches "NVGPUHDADriver".
 */

#ifndef NVGPU_HDA_DRIVER_HPP
#define NVGPU_HDA_DRIVER_HPP

#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IODMACommand.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOMapper.h>
#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>
#include <IOKit/pci/IOPCIDevice.h>
#include <IOKit/pwr_mgt/IOPM.h>

#include "../include/nvgpu_shared.h"

class NVGPUHDAUserClient;

class NVGPUHDADriver : public IOService {
    OSDeclareDefaultStructors(NVGPUHDADriver)

public:
    virtual bool init(OSDictionary *dictionary = nullptr) APPLE_KEXT_OVERRIDE;
    virtual IOService *probe(IOService *provider, SInt32 *score) APPLE_KEXT_OVERRIDE;
    virtual bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void free(void) APPLE_KEXT_OVERRIDE;
    virtual IOReturn setPowerState(unsigned long powerStateOrdinal,
                                   IOService *whatDevice) APPLE_KEXT_OVERRIDE;

    bool isTerminated(void) const { return __atomic_load_n(&fTerminated, __ATOMIC_ACQUIRE) != 0; }
    void fillInfo(NVGPUHDAInfo *outInfo) const;
    IOReturn acquireHardware(NVGPUHDAUserClient *client, NVGPUHDAInfo *outInfo);
    void releaseHardware(NVGPUHDAUserClient *client);

    IODeviceMemory *getBar0Memory(void) const;
    IOBufferMemoryDescriptor *getDMAMemory(void) const { return fDMAMem; }

private:
    void quiesceHDALocked(void);

    IOPCIDevice *fPCIDevice;
    IOMapper *fIOMapper;
    IOMemoryMap *fBar0Map;
    IOBufferMemoryDescriptor *fDMAMem;
    IODMACommand *fDMACmd;
    uint64_t fDMABusAddr;
    uint64_t fRegBytes;
    IOLock *fLock;
    NVGPUHDAUserClient *fOwner;
    volatile uint32_t fTerminated;
    bool fPMInited;
    bool fDMAPrepared;
};

class NVGPUHDAUserClient : public IOUserClient {
    OSDeclareDefaultStructors(NVGPUHDAUserClient)

public:
    virtual bool initWithTask(task_t owningTask, void *securityToken,
                              UInt32 type, OSDictionary *properties) APPLE_KEXT_OVERRIDE;
    virtual bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual IOReturn clientClose(void) APPLE_KEXT_OVERRIDE;
    virtual IOReturn clientDied(void) APPLE_KEXT_OVERRIDE;
    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual IOReturn externalMethod(uint32_t selector,
                                    IOExternalMethodArguments *arguments,
                                    IOExternalMethodDispatch *dispatch = nullptr,
                                    OSObject *target = nullptr,
                                    void *reference = nullptr) APPLE_KEXT_OVERRIDE;
    virtual IOReturn clientMemoryForType(UInt32 type,
                                         IOOptionBits *options,
                                         IOMemoryDescriptor **memory) APPLE_KEXT_OVERRIDE;

private:
    static IOReturn sDispatch(OSObject *target, void *reference, IOExternalMethodArguments *args);

    NVGPUHDADriver *fDriver;
    bool fAcquired;
};

#endif /* NVGPU_HDA_DRIVER_HPP */
