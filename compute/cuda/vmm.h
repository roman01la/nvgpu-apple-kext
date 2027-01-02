// Bare-metal CUDA 13 Driver & Virtual Memory Management (VMM) API over 57-bit GMMU v3.
// Included directly by broker.c under LOCK so VMM and Runtime share one thread-safe VA table.

#define VMM_GRANULARITY 65536ULL

typedef struct VmmPhysAlloc {
    uint64_t handle;
    uint64_t phys;
    uint64_t size;
    uint32_t map_refs;
    bool released;
    struct VmmPhysAlloc *next;
} VmmPhysAlloc;

typedef struct VmmReservation {
    uint64_t va;
    uint64_t size;
    struct VmmReservation *next;
} VmmReservation;

typedef struct VmmMapping {
    uint64_t va;
    uint64_t size;
    uint64_t offset;
    VmmPhysAlloc *phys;
    struct VmmMapping *next; /* sorted by ascending va */
} VmmMapping;

static VmmPhysAlloc *vmm_phys_allocs;
static VmmReservation *vmm_reservations;
static VmmMapping *vmm_mappings;
static uint64_t vmm_next_handle = 0x564d4d0000000000ULL;

static Status tinynv_init_locked(void);
static Status drain_all(void);

static bool vmm_range_mapped(uint64_t addr, size_t n) {
    if (!n || !addr)
        return false;
    if (n > UINT64_MAX - addr)
        return false;
    uint64_t cur = addr, end = addr + n;
    for (VmmMapping *m = vmm_mappings; m && m->va < end; m = m->next) {
        uint64_t m_end = m->va + m->size;
        if (m_end <= cur)
            continue;
        if (m->va > cur)
            return false;
        cur = m_end;
        if (cur >= end)
            return true;
    }
    return false;
}

static void vmm_free_phys_if_unused(VmmPhysAlloc *target) {
    if (!target || target->map_refs != 0 || !target->released)
        return;
    for (VmmPhysAlloc **it = &vmm_phys_allocs; *it; it = &(*it)->next) {
        if (*it == target) {
            *it = target->next;
            if (gpu.ctx && !gpu.failed)
                nvgpu_vk_free_vram(gpu.ctx, target->phys, target->size);
            free(target);
            return;
        }
    }
}

static void vmm_teardown_locked(void) {
    while (vmm_mappings) {
        VmmMapping *m = vmm_mappings;
        vmm_mappings = m->next;
        if (gpu.ctx && !gpu.failed)
            nvgpu_vk_va_unbind(gpu.ctx, m->va, m->size, false, true);
        if (m->phys && m->phys->map_refs > 0)
            m->phys->map_refs--;
        free(m);
    }
    while (vmm_reservations) {
        VmmReservation *r = vmm_reservations;
        vmm_reservations = r->next;
        if (gpu.ctx && !gpu.failed)
            nvgpu_vk_va_free(gpu.ctx, r->va, r->size);
        free(r);
    }
    while (vmm_phys_allocs) {
        VmmPhysAlloc *p = vmm_phys_allocs;
        vmm_phys_allocs = p->next;
        if (gpu.ctx && !gpu.failed)
            nvgpu_vk_free_vram(gpu.ctx, p->phys, p->size);
        free(p);
    }
}

static CUresult vmm_require_ready_locked(void) {
    Status r = tinynv_init_locked();
    if (r == OK && READY(&gpu))
        return CUDA_SUCCESS;
    if (r == TINYNV_ERR_NODEV)
        return CUDA_ERROR_NO_DEVICE;
    if (r == OOM)
        return CUDA_ERROR_OUT_OF_MEMORY;
    return CUDA_ERROR_NOT_INITIALIZED;
}

static bool vmm_lookup_error(CUresult error, const char **out_name, const char **out_desc) {
    switch (error) {
    case CUDA_SUCCESS:
        *out_name = "CUDA_SUCCESS";
        *out_desc = "no error";
        return true;
    case CUDA_ERROR_INVALID_VALUE:
        *out_name = "CUDA_ERROR_INVALID_VALUE";
        *out_desc = "invalid argument";
        return true;
    case CUDA_ERROR_OUT_OF_MEMORY:
        *out_name = "CUDA_ERROR_OUT_OF_MEMORY";
        *out_desc = "out of memory";
        return true;
    case CUDA_ERROR_NOT_INITIALIZED:
        *out_name = "CUDA_ERROR_NOT_INITIALIZED";
        *out_desc = "initialization error";
        return true;
    case CUDA_ERROR_DEINITIALIZED:
        *out_name = "CUDA_ERROR_DEINITIALIZED";
        *out_desc = "driver shutting down";
        return true;
    case CUDA_ERROR_STUB_LIBRARY:
        *out_name = "CUDA_ERROR_STUB_LIBRARY";
        *out_desc = "CUDA driver is a stub library";
        return true;
    case CUDA_ERROR_DEVICE_UNAVAILABLE:
        *out_name = "CUDA_ERROR_DEVICE_UNAVAILABLE";
        *out_desc = "CUDA-capable device(s) is/are busy or unavailable";
        return true;
    case CUDA_ERROR_NO_DEVICE:
        *out_name = "CUDA_ERROR_NO_DEVICE";
        *out_desc = "no CUDA-capable device is detected";
        return true;
    case CUDA_ERROR_INVALID_DEVICE:
        *out_name = "CUDA_ERROR_INVALID_DEVICE";
        *out_desc = "invalid device ordinal";
        return true;
    case CUDA_ERROR_INVALID_IMAGE:
        *out_name = "CUDA_ERROR_INVALID_IMAGE";
        *out_desc = "device kernel image is invalid";
        return true;
    case CUDA_ERROR_INVALID_CONTEXT:
        *out_name = "CUDA_ERROR_INVALID_CONTEXT";
        *out_desc = "invalid device context";
        return true;
    case CUDA_ERROR_MAP_FAILED:
        *out_name = "CUDA_ERROR_MAP_FAILED";
        *out_desc = "mapping of buffer object failed";
        return true;
    case CUDA_ERROR_UNMAP_FAILED:
        *out_name = "CUDA_ERROR_UNMAP_FAILED";
        *out_desc = "unmapping of buffer object failed";
        return true;
    case CUDA_ERROR_ALREADY_MAPPED:
        *out_name = "CUDA_ERROR_ALREADY_MAPPED";
        *out_desc = "resource already mapped";
        return true;
    case CUDA_ERROR_NO_BINARY_FOR_GPU:
        *out_name = "CUDA_ERROR_NO_BINARY_FOR_GPU";
        *out_desc = "no kernel image is available for execution on the device";
        return true;
    case CUDA_ERROR_NOT_MAPPED:
        *out_name = "CUDA_ERROR_NOT_MAPPED";
        *out_desc = "resource not mapped";
        return true;
    case CUDA_ERROR_PEER_ACCESS_UNSUPPORTED:
        *out_name = "CUDA_ERROR_PEER_ACCESS_UNSUPPORTED";
        *out_desc = "peer access is not supported between these two devices";
        return true;
    case CUDA_ERROR_INVALID_PTX:
        *out_name = "CUDA_ERROR_INVALID_PTX";
        *out_desc = "a PTX JIT compilation failed";
        return true;
    case CUDA_ERROR_INVALID_HANDLE:
        *out_name = "CUDA_ERROR_INVALID_HANDLE";
        *out_desc = "invalid resource handle";
        return true;
    case CUDA_ERROR_ILLEGAL_STATE:
        *out_name = "CUDA_ERROR_ILLEGAL_STATE";
        *out_desc = "operation not permitted when stream is capturing";
        return true;
    case CUDA_ERROR_NOT_FOUND:
        *out_name = "CUDA_ERROR_NOT_FOUND";
        *out_desc = "named symbol not found";
        return true;
    case CUDA_ERROR_NOT_READY:
        *out_name = "CUDA_ERROR_NOT_READY";
        *out_desc = "device not ready";
        return true;
    case CUDA_ERROR_ILLEGAL_ADDRESS:
        *out_name = "CUDA_ERROR_ILLEGAL_ADDRESS";
        *out_desc = "an illegal memory access was encountered";
        return true;
    case CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES:
        *out_name = "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES";
        *out_desc = "too many resources requested for launch";
        return true;
    case CUDA_ERROR_LAUNCH_TIMEOUT:
        *out_name = "CUDA_ERROR_LAUNCH_TIMEOUT";
        *out_desc = "the launch timed out and was terminated";
        return true;
    case CUDA_ERROR_LAUNCH_FAILED:
        *out_name = "CUDA_ERROR_LAUNCH_FAILED";
        *out_desc = "unspecified launch failure";
        return true;
    case CUDA_ERROR_NOT_PERMITTED:
        *out_name = "CUDA_ERROR_NOT_PERMITTED";
        *out_desc = "operation not permitted";
        return true;
    case CUDA_ERROR_NOT_SUPPORTED:
        *out_name = "CUDA_ERROR_NOT_SUPPORTED";
        *out_desc = "operation not supported";
        return true;
    case CUDA_ERROR_SYSTEM_NOT_READY:
        *out_name = "CUDA_ERROR_SYSTEM_NOT_READY";
        *out_desc = "system not yet initialized";
        return true;
    case CUDA_ERROR_UNKNOWN:
        *out_name = "CUDA_ERROR_UNKNOWN";
        *out_desc = "unknown error";
        return true;
    default:
        return false;
    }
}

CUresult CUDAAPI cuGetErrorString(CUresult error, const char **pStr) {
    if (!pStr)
        return CUDA_ERROR_INVALID_VALUE;
    const char *name = NULL, *desc = NULL;
    if (!vmm_lookup_error(error, &name, &desc)) {
        *pStr = NULL;
        return CUDA_ERROR_INVALID_VALUE;
    }
    *pStr = desc;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGetErrorName(CUresult error, const char **pStr) {
    if (!pStr)
        return CUDA_ERROR_INVALID_VALUE;
    const char *name = NULL, *desc = NULL;
    if (!vmm_lookup_error(error, &name, &desc)) {
        *pStr = NULL;
        return CUDA_ERROR_INVALID_VALUE;
    }
    *pStr = name;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDriverGetVersion(int *driverVersion) {
    if (!driverVersion)
        return CUDA_ERROR_INVALID_VALUE;
    *driverVersion = 13020;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuInit(unsigned int flags) {
    if (flags != 0)
        return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    return vmm_require_ready_locked();
}

CUresult CUDAAPI cuDeviceGetCount(int *count) {
    if (!count)
        return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    Status r = tinynv_init_locked();
    if (r == OK && READY(&gpu)) {
        *count = 1;
        return CUDA_SUCCESS;
    }
    if (r == TINYNV_ERR_NODEV) {
        *count = 0;
        return CUDA_SUCCESS;
    }
    return CUDA_ERROR_NOT_INITIALIZED;
}

CUresult CUDAAPI cuDeviceGet(CUdevice *device, int ordinal) {
    if (!device)
        return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    CUresult rc = vmm_require_ready_locked();
    if (rc != CUDA_SUCCESS)
        return rc;
    if (ordinal != 0)
        return CUDA_ERROR_INVALID_DEVICE;
    *device = 0;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetName(char *name, int len, CUdevice dev) {
    if (!name || len <= 0)
        return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    CUresult rc = vmm_require_ready_locked();
    if (rc != CUDA_SUCCESS)
        return rc;
    if (dev != 0)
        return CUDA_ERROR_INVALID_DEVICE;
    snprintf(name, (size_t)len, "%s", gpu.info.device_name);
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev) {
    if (!bytes)
        return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    CUresult rc = vmm_require_ready_locked();
    if (rc != CUDA_SUCCESS)
        return rc;
    if (dev != 0)
        return CUDA_ERROR_INVALID_DEVICE;
    *bytes = (size_t)gpu.info.vram_size_bytes;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev) {
    if (!pi)
        return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    CUresult rc = vmm_require_ready_locked();
    if (rc != CUDA_SUCCESS)
        return rc;
    if (dev != 0)
        return CUDA_ERROR_INVALID_DEVICE;

    int mp = gpu.info.mp_count ? (int)gpu.info.mp_count : 48;
    int max_threads_sm = gpu.info.max_warps_per_mp ? (int)gpu.info.max_warps_per_mp * 32 : 1536;

    switch (attrib) {
    case CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED:
        *pi = 1;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR:
        *pi = 12;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR:
        *pi = 0;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT:
        *pi = mp;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_WARP_SIZE:
        *pi = 32;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK:
        *pi = 1024;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X:
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y:
        *pi = 1024;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z:
        *pi = 64;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X:
        *pi = 2147483647;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y:
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z:
        *pi = 65535;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK:
        *pi = 48 * 1024;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN:
        *pi = 99 * 1024;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR:
        *pi = 100 * 1024;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK:
        *pi = 1024;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY:
    case CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK:
    case CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR:
        *pi = 65536;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR:
        *pi = max_threads_sm;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR:
        *pi = 32;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT:
        *pi = 512;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_PITCH:
        *pi = 2147483647;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_CLOCK_RATE:
        *pi = 2407000;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE:
        *pi = 14001000;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH:
        *pi = 192;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE:
        *pi = 33554432;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT:
        *pi = 2;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_PCI_BUS_ID:
        *pi = gpu.info.pci_bus ? (int)gpu.info.pci_bus : 1;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID:
        *pi = (int)gpu.info.pci_dev;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID:
        *pi = 0;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING:
    case CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY:
    case CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS:
    case CU_DEVICE_ATTRIBUTE_GPU_OVERLAP:
    case CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED:
    case CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED:
    case CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED:
    case CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED:
    case CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM:
        *pi = 1;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO:
        *pi = 64;
        return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_INTEGRATED:
    case CU_DEVICE_ATTRIBUTE_COMPUTE_MODE:
    case CU_DEVICE_ATTRIBUTE_ECC_ENABLED:
    case CU_DEVICE_ATTRIBUTE_TCC_DRIVER:
    case CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT:
    case CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY:
    case CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD:
    case CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD_GROUP_ID:
    case CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED:
    case CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS:
    case CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS:
    case CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH:
    case CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED:
    case CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_HANDLE_SUPPORTED:
    case CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_KMT_HANDLE_SUPPORTED:
    case CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED:
    case CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED:
    case CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED:
    case CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED:
    case CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH:
    case CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED:
    case CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED:
    case CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED:
    case CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED:
    case CU_DEVICE_ATTRIBUTE_HOST_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED:
        *pi = 0;
        return CUDA_SUCCESS;
    default:
        *pi = 0;
        return CUDA_ERROR_INVALID_VALUE;
    }
}

CUresult CUDAAPI cuMemGetAllocationGranularity(size_t *granularity,
                                               const CUmemAllocationProp *prop,
                                               CUmemAllocationGranularity_flags option) {
    if (!granularity || !prop)
        return CUDA_ERROR_INVALID_VALUE;
    if (option != CU_MEM_ALLOC_GRANULARITY_MINIMUM &&
        option != CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)
        return CUDA_ERROR_INVALID_VALUE;
    if (prop->type != CU_MEM_ALLOCATION_TYPE_PINNED ||
        prop->location.type != CU_MEM_LOCATION_TYPE_DEVICE ||
        prop->location.id != 0)
        return CUDA_ERROR_INVALID_VALUE;
    *granularity = (size_t)VMM_GRANULARITY;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemCreate(CUmemGenericAllocationHandle *handle, size_t size,
                             const CUmemAllocationProp *prop, unsigned long long flags) {
    if (!handle || !prop || flags != 0 || size == 0 || (size % VMM_GRANULARITY) != 0)
        return CUDA_ERROR_INVALID_VALUE;
    if (prop->type != CU_MEM_ALLOCATION_TYPE_PINNED ||
        prop->location.type != CU_MEM_LOCATION_TYPE_DEVICE)
        return CUDA_ERROR_INVALID_VALUE;
    if (prop->location.id != 0)
        return CUDA_ERROR_INVALID_DEVICE;
    if (prop->requestedHandleTypes != CU_MEM_HANDLE_TYPE_NONE)
        return CUDA_ERROR_NOT_SUPPORTED;

    LOCK;
    CUresult rc = vmm_require_ready_locked();
    if (rc != CUDA_SUCCESS)
        return rc;

    VmmPhysAlloc *p = calloc(1, sizeof(*p));
    if (!p)
        return CUDA_ERROR_OUT_OF_MEMORY;

    uint64_t phys = 0;
    if (nvgpu_vk_alloc_vram(gpu.ctx, (uint64_t)size, VMM_GRANULARITY, &phys) != 0) {
        free(p);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }

    p->handle = ++vmm_next_handle;
    p->phys = phys;
    p->size = (uint64_t)size;
    p->map_refs = 0;
    p->released = false;
    p->next = vmm_phys_allocs;
    vmm_phys_allocs = p;

    *handle = (CUmemGenericAllocationHandle)p->handle;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemRelease(CUmemGenericAllocationHandle handle) {
    if (!handle)
        return CUDA_ERROR_INVALID_VALUE;

    LOCK;
    CUresult rc = vmm_require_ready_locked();
    if (rc != CUDA_SUCCESS)
        return rc;

    for (VmmPhysAlloc *p = vmm_phys_allocs; p; p = p->next) {
        if (p->handle == (uint64_t)handle) {
            if (p->released)
                return CUDA_ERROR_INVALID_VALUE;
            p->released = true;
            vmm_free_phys_if_unused(p);
            return CUDA_SUCCESS;
        }
    }
    return CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemAddressReserve(CUdeviceptr *ptr, size_t size, size_t alignment,
                                     CUdeviceptr addr, unsigned long long flags) {
    if (!ptr || flags != 0 || size == 0 || (size % VMM_GRANULARITY) != 0)
        return CUDA_ERROR_INVALID_VALUE;
    if (alignment != 0 && (alignment & (alignment - 1)) != 0)
        return CUDA_ERROR_INVALID_VALUE;
    uint64_t align = alignment < VMM_GRANULARITY ? VMM_GRANULARITY : (uint64_t)alignment;
    if (addr != 0 && ((uint64_t)addr % align) != 0)
        return CUDA_ERROR_INVALID_VALUE;

    LOCK;
    CUresult rc = vmm_require_ready_locked();
    if (rc != CUDA_SUCCESS)
        return rc;

    VmmReservation *res = calloc(1, sizeof(*res));
    if (!res)
        return CUDA_ERROR_OUT_OF_MEMORY;

    uint64_t va = 0;
    if (nvgpu_vk_va_alloc(gpu.ctx, (uint64_t)size, align, (uint64_t)addr, false, &va) != 0 ||
        !va) {
        free(res);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }

    res->va = va;
    res->size = (uint64_t)size;
    res->next = vmm_reservations;
    vmm_reservations = res;

    *ptr = (CUdeviceptr)va;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAddressFree(CUdeviceptr ptr, size_t size) {
    uint64_t base = (uint64_t)ptr;
    if (!base || size == 0 || (base % VMM_GRANULARITY) != 0 || (size % VMM_GRANULARITY) != 0 ||
        size > UINT64_MAX - base)
        return CUDA_ERROR_INVALID_VALUE;

    LOCK;
    CUresult rc = vmm_require_ready_locked();
    if (rc != CUDA_SUCCESS)
        return rc;

    VmmReservation **res_it = &vmm_reservations;
    while (*res_it && ((*res_it)->va != base || (*res_it)->size != (uint64_t)size))
        res_it = &(*res_it)->next;
    if (!*res_it)
        return CUDA_ERROR_INVALID_VALUE;

    uint64_t end = base + (uint64_t)size;
    bool has_mapped = false;
    for (VmmMapping *m = vmm_mappings; m && m->va < end; m = m->next) {
        if (m->va + m->size > base) {
            has_mapped = true;
            break;
        }
    }
    if (has_mapped) {
        if (drain_all())
            return CUDA_ERROR_UNKNOWN;
        VmmMapping **mit = &vmm_mappings;
        while (*mit && (*mit)->va < end) {
            VmmMapping *m = *mit;
            if (m->va + m->size <= base) {
                mit = &m->next;
                continue;
            }
            if (nvgpu_vk_va_unbind(gpu.ctx, m->va, m->size, false, true) != 0) {
                gpu.failed = true;
                return CUDA_ERROR_UNMAP_FAILED;
            }
            *mit = m->next;
            VmmPhysAlloc *p = m->phys;
            free(m);
            if (p && p->map_refs > 0) {
                p->map_refs--;
                vmm_free_phys_if_unused(p);
            }
        }
    }

    VmmReservation *res = *res_it;
    *res_it = res->next;
    nvgpu_vk_va_free(gpu.ctx, base, (uint64_t)size);
    free(res);
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemMap(CUdeviceptr ptr, size_t size, size_t offset,
                          CUmemGenericAllocationHandle handle, unsigned long long flags) {
    uint64_t va = (uint64_t)ptr;
    if (!va || !handle || flags != 0 || size == 0 || (va % VMM_GRANULARITY) != 0 ||
        (size % VMM_GRANULARITY) != 0 || (offset % VMM_GRANULARITY) != 0 ||
        size > UINT64_MAX - va)
        return CUDA_ERROR_INVALID_VALUE;

    LOCK;
    CUresult rc = vmm_require_ready_locked();
    if (rc != CUDA_SUCCESS)
        return rc;

    VmmPhysAlloc *phys = NULL;
    for (VmmPhysAlloc *p = vmm_phys_allocs; p; p = p->next) {
        if (p->handle == (uint64_t)handle && !p->released) {
            phys = p;
            break;
        }
    }
    if (!phys || offset >= phys->size || (uint64_t)size > phys->size - (uint64_t)offset)
        return CUDA_ERROR_INVALID_VALUE;

    bool in_res = false;
    for (VmmReservation *r = vmm_reservations; r; r = r->next) {
        if (va >= r->va && va - r->va <= r->size - (uint64_t)size) {
            in_res = true;
            break;
        }
    }
    if (!in_res)
        return CUDA_ERROR_INVALID_VALUE;

    uint64_t end = va + (uint64_t)size;
    VmmMapping **insert_at = &vmm_mappings;
    while (*insert_at && (*insert_at)->va + (*insert_at)->size <= va)
        insert_at = &(*insert_at)->next;
    if (*insert_at && (*insert_at)->va < end)
        return CUDA_ERROR_ALREADY_MAPPED;

    VmmMapping *m = calloc(1, sizeof(*m));
    if (!m)
        return CUDA_ERROR_OUT_OF_MEMORY;

    if (nvgpu_vk_va_bind(gpu.ctx, va, phys->phys + (uint64_t)offset, (uint64_t)size, false, 0,
                         true) != 0) {
        free(m);
        return CUDA_ERROR_MAP_FAILED;
    }

    m->va = va;
    m->size = (uint64_t)size;
    m->offset = (uint64_t)offset;
    m->phys = phys;
    m->next = *insert_at;
    *insert_at = m;
    phys->map_refs++;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemUnmap(CUdeviceptr ptr, size_t size) {
    uint64_t va = (uint64_t)ptr;
    if (!va || size == 0 || (va % VMM_GRANULARITY) != 0 || (size % VMM_GRANULARITY) != 0 ||
        size > UINT64_MAX - va)
        return CUDA_ERROR_INVALID_VALUE;

    LOCK;
    CUresult rc = vmm_require_ready_locked();
    if (rc != CUDA_SUCCESS)
        return rc;

    uint64_t end = va + (uint64_t)size;
    VmmMapping **first_it = &vmm_mappings;
    while (*first_it && (*first_it)->va < va)
        first_it = &(*first_it)->next;
    if (!*first_it || (*first_it)->va != va)
        return CUDA_ERROR_INVALID_VALUE;

    uint64_t cur = va;
    for (VmmMapping *m = *first_it; m && cur < end; m = m->next) {
        if (m->va != cur)
            return CUDA_ERROR_INVALID_VALUE;
        cur += m->size;
    }
    if (cur != end)
        return CUDA_ERROR_INVALID_VALUE;

    if (drain_all())
        return CUDA_ERROR_UNKNOWN;
    if (nvgpu_vk_va_unbind(gpu.ctx, va, (uint64_t)size, false, true) != 0) {
        gpu.failed = true;
        return CUDA_ERROR_UNMAP_FAILED;
    }

    while (*first_it && (*first_it)->va < end) {
        VmmMapping *m = *first_it;
        *first_it = m->next;
        VmmPhysAlloc *p = m->phys;
        free(m);
        if (p && p->map_refs > 0) {
            p->map_refs--;
            vmm_free_phys_if_unused(p);
        }
    }
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc *desc,
                                size_t count) {
    uint64_t va = (uint64_t)ptr;
    if (!va || !desc || count == 0 || size == 0 || (va % VMM_GRANULARITY) != 0 ||
        (size % VMM_GRANULARITY) != 0)
        return CUDA_ERROR_INVALID_VALUE;

    for (size_t i = 0; i < count; i++) {
        if (desc[i].location.type != CU_MEM_LOCATION_TYPE_DEVICE)
            return CUDA_ERROR_INVALID_VALUE;
        if (desc[i].location.id != 0)
            return CUDA_ERROR_INVALID_DEVICE;
        if (desc[i].flags != CU_MEM_ACCESS_FLAGS_PROT_NONE &&
            desc[i].flags != CU_MEM_ACCESS_FLAGS_PROT_READ &&
            desc[i].flags != CU_MEM_ACCESS_FLAGS_PROT_READWRITE)
            return CUDA_ERROR_INVALID_VALUE;
    }

    LOCK;
    CUresult rc = vmm_require_ready_locked();
    if (rc != CUDA_SUCCESS)
        return rc;
    if (!vmm_range_mapped(va, size))
        return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}
