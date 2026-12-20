/* Standalone GB205 ray query regression.
 * Setup and allocation helpers adapted from vk_rtx5070_rt_test.m,
 * vk_rtx5070_pipeline.h and vk_rtx5070_test.h in nvgpu-apple-kext.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "scene.h"

static inline int rtx_matches(const VkPhysicalDeviceProperties *p, VkDriverId driver) {
    return p->vendorID == 0x10de && p->deviceID == 0x2f04 && p->apiVersion >= VK_API_VERSION_1_4 &&
           driver == VK_DRIVER_ID_MESA_NVK;
}

static inline VkPhysicalDevice rtx_select(VkInstance instance) {
    uint32_t count = 0;
    if (vkEnumeratePhysicalDevices(instance, &count, NULL) != VK_SUCCESS || !count)
        exit(1);
    VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
    if (!devices || vkEnumeratePhysicalDevices(instance, &count, devices) != VK_SUCCESS)
        exit(1);
    VkPhysicalDevice selected = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < count; i++) {
        VkPhysicalDeviceDriverProperties driver = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
        };
        VkPhysicalDeviceProperties2 props = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &driver,
        };
        vkGetPhysicalDeviceProperties2(devices[i], &props);
        if (rtx_matches(&props.properties, driver.driverID)) {
            selected = devices[i];
            printf("Selected %s via %s (%s)\n", props.properties.deviceName, driver.driverName,
                   driver.driverInfo);
            break;
        }
    }
    free(devices);
    if (!selected) {
        fprintf(stderr, "Expected NVK Vulkan 1.4 on RTX 5070 (10de:2f04)\n");
        exit(1);
    }
    return selected;
}

static inline uint32_t rtx_family(VkPhysicalDevice pd, VkQueueFlags flags) {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, NULL);
    VkQueueFamilyProperties *families = calloc(count, sizeof(*families));
    if (!families)
        exit(1);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, families);
    for (uint32_t i = 0; i < count; i++) {
        if (families[i].queueCount && (families[i].queueFlags & flags) == flags) {
            free(families);
            return i;
        }
    }
    fprintf(stderr, "No queue family with flags 0x%x\n", flags);
    exit(1);
}

#define VK_CHECK(x)                                                                                     \
    do {                                                                                                \
        VkResult _r = (x);                                                                              \
        if (_r != VK_SUCCESS) {                                                                         \
            fprintf(stderr, "VK_CHECK failed at %s:%d: %d (%s)\n", __FILE__, __LINE__, _r, #x);         \
            exit(1);                                                                                    \
        }                                                                                               \
    } while (0)

static uint32_t *load_spv(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Cannot open %s\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz % 4)
        exit(1);
    uint32_t *buf = malloc((size_t)sz);
    if (!buf)
        exit(1);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "Read err\n");
        exit(1);
    }
    fclose(f);
    *out_sz = (size_t)sz;
    return buf;
}

static uint32_t find_mem(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits,
                         VkMemoryPropertyFlags req, VkMemoryPropertyFlags forbid) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if (!(bits & (1u << i)))
            continue;
        VkMemoryPropertyFlags f = mp->memoryTypes[i].propertyFlags;
        if ((f & req) == req && (f & forbid) == 0)
            return i;
    }
    fprintf(stderr, "No matching memory type!\n");
    exit(1);
}

typedef struct GpuBuf {
    VkBuffer buf;
    VkDeviceMemory mem;
    VkDeviceAddress addr;
    VkDeviceSize size;
    void *mapped;
} GpuBuf;

static GpuBuf create_buf(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp, VkDeviceSize sz,
                         VkBufferUsageFlags usage, bool host_visible) {
    GpuBuf b = {.size = sz};
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = sz,
        .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VK_CHECK(vkCreateBuffer(dev, &bci, NULL, &b.buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, b.buf, &mr);
    uint32_t mt =
        host_visible
            ? find_mem(mp, mr.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
            : find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    VkMemoryAllocateFlagsInfo afi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &afi,
        .allocationSize = mr.size,
        .memoryTypeIndex = mt,
    };
    VK_CHECK(vkAllocateMemory(dev, &mai, NULL, &b.mem));
    VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
    VkBufferDeviceAddressInfo bdai = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = b.buf,
    };
    b.addr = vkGetBufferDeviceAddress(dev, &bdai);
    if (host_visible) {
        VK_CHECK(vkMapMemory(dev, b.mem, 0, sz, 0, &b.mapped));
    }
    return b;
}

static void free_gpu_buf(VkDevice dev, GpuBuf b) {
    if (b.mapped)
        vkUnmapMemory(dev, b.mem);
    vkDestroyBuffer(dev, b.buf, NULL);
    vkFreeMemory(dev, b.mem, NULL);
}

/* The NVK-only diagnostic ABI appends four words after the legacy header. */
typedef struct {
    uint32_t legacy[10], offset, root, invalid, leaves;
} Header;
_Static_assert(sizeof(Header) == 56, "NVK header ABI");
_Static_assert(sizeof(VkAccelerationStructureInstanceKHR) == 64, "instance stride");

static bool check_header(const Header *h, unsigned n, unsigned phase, unsigned level, unsigned leaves,
                         VkDeviceSize bytes, bool enabled) {
    bool expected = enabled && (!level || (n <= 12 && phase != 3));
    bool valid = expected ? (h->root && !h->invalid && h->offset >= sizeof(Header) &&
                             h->offset < bytes && h->leaves == leaves)
                          : !h->root;
    printf("n=%u phase=%u %s offset=%u root=%x invalid=%x leaves=%u expect=%u %s\n", n, phase,
           level ? "TLAS" : "BLAS", h->offset, h->root, h->invalid, h->leaves, expected,
           valid ? "OK" : "FAIL");
    return valid;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);

    bool deep = getenv("TEST_DEEP_BLAS") && !strcmp(getenv("TEST_DEEP_BLAS"), "1");
    const char *spv_path = (argc > 1) ? argv[1] : "./ttu.comp.spv";
    VkApplicationInfo ai = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                            .apiVersion = VK_API_VERSION_1_4};
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                                .pApplicationInfo = &ai};
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));

    VkPhysicalDevice pd = rtx_select(inst);
    VkPhysicalDeviceRayQueryFeaturesKHR rq_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
    };
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
        .pNext = &rq_feat,
    };
    VkPhysicalDeviceVulkan12Features vk12_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &as_feat,
    };
    VkPhysicalDeviceFeatures2 feat2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                                       .pNext = &vk12_feat};
    vkGetPhysicalDeviceFeatures2(pd, &feat2);
    printf("  accelerationStructure=%d rayQuery=%d bufferDeviceAddress=%d\n",
           as_feat.accelerationStructure, rq_feat.rayQuery, vk12_feat.bufferDeviceAddress);
    if (!as_feat.accelerationStructure || !rq_feat.rayQuery || !vk12_feat.bufferDeviceAddress) {
        fprintf(stderr, "FAIL: RT features not exposed!\n");
        return 1;
    }

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);

    uint32_t family = rtx_family(pd, VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT);
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = family,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    const char *exts[] = {
        "VK_KHR_deferred_host_operations",
        "VK_KHR_acceleration_structure",
        "VK_KHR_ray_query",
    };
    VkPhysicalDeviceRayQueryFeaturesKHR en_rq = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
        .rayQuery = VK_TRUE,
    };
    VkPhysicalDeviceAccelerationStructureFeaturesKHR en_as = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
        .pNext = &en_rq,
        .accelerationStructure = VK_TRUE,
    };
    VkPhysicalDeviceVulkan12Features en_12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &en_as,
        .bufferDeviceAddress = VK_TRUE,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &en_12,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = sizeof(exts) / sizeof(exts[0]),
        .ppEnabledExtensionNames = exts,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, NULL, &dev));

    PFN_vkGetAccelerationStructureBuildSizesKHR fn_get_sizes =
        (PFN_vkGetAccelerationStructureBuildSizesKHR)vkGetDeviceProcAddr(
            dev, "vkGetAccelerationStructureBuildSizesKHR");
    PFN_vkCreateAccelerationStructureKHR fn_create_as =
        (PFN_vkCreateAccelerationStructureKHR)vkGetDeviceProcAddr(dev,
                                                                  "vkCreateAccelerationStructureKHR");
    PFN_vkDestroyAccelerationStructureKHR fn_destroy_as =
        (PFN_vkDestroyAccelerationStructureKHR)vkGetDeviceProcAddr(dev,
                                                                   "vkDestroyAccelerationStructureKHR");
    PFN_vkGetAccelerationStructureDeviceAddressKHR fn_get_as_addr =
        (PFN_vkGetAccelerationStructureDeviceAddressKHR)vkGetDeviceProcAddr(
            dev, "vkGetAccelerationStructureDeviceAddressKHR");
    PFN_vkCmdBuildAccelerationStructuresKHR fn_cmd_build_as =
        (PFN_vkCmdBuildAccelerationStructuresKHR)vkGetDeviceProcAddr(
            dev, "vkCmdBuildAccelerationStructuresKHR");

    if (!fn_get_sizes || !fn_create_as || !fn_destroy_as || !fn_get_as_addr || !fn_cmd_build_as)
        return 1;
    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, family, 0, &q);
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = family,
    };
    VK_CHECK(vkCreateCommandPool(dev, &pci, NULL, &pool));
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    /* Create Ray Query compute pipeline */
    size_t spv_sz = 0;
    uint32_t *spv = load_spv(spv_path, &spv_sz);
    VkShaderModule sm = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spv_sz, .pCode = spv};
    VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm));
    free(spv);

    VkDescriptorSetLayoutBinding bindings[2] = {
        {.binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
    };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2,
        .pBindings = bindings,
    };
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
    };
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                  .module = sm,
                  .pName = "main"},
        .layout = pl,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));

    VkPhysicalDeviceAccelerationStructurePropertiesKHR props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 properties = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                              .pNext = &props};
    vkGetPhysicalDeviceProperties2(pd, &properties);
    VkDeviceSize align = props.minAccelerationStructureScratchOffsetAlignment;
    const char *opt = getenv("NVK_GB205_TTU");
    bool enabled = opt && !strcmp(opt, "1");
    printf("Expect GB205 TTU headers: %s\n", enabled ? "enabled" : "disabled");
    unsigned errors = 0, checked = 0;
    for (unsigned n = 1; n <= 13; n++) {
        uint32_t count[2] = {deep ? 1753u : 24u, n};
        GpuBuf input[2], data[2], scratch[2];
        VkAccelerationStructureGeometryKHR geom[2] = {0};
        VkAccelerationStructureBuildGeometryInfoKHR build[2] = {0};
        VkAccelerationStructureKHR as[2];
        for (int j = 0; j < 2; j++) {
            input[j] =
                create_buf(dev, &mp, j ? n * sizeof(VkAccelerationStructureInstanceKHR) : count[0] * 36,
                           VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, true);
            geom[j].sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
            if (j) {
                geom[j].geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
                geom[j].geometry.instances = (VkAccelerationStructureGeometryInstancesDataKHR){
                    .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                    .data.deviceAddress = input[j].addr};
            } else {
                geom[j].flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
                geom[j].geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                geom[j].geometry.triangles = (VkAccelerationStructureGeometryTrianglesDataKHR){
                    .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                    .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
                    .vertexStride = 12,
                    .maxVertex = 3 * count[0] - 1,
                    .indexType = VK_INDEX_TYPE_NONE_KHR,
                    .vertexData.deviceAddress = input[j].addr};
            }
            build[j] = (VkAccelerationStructureBuildGeometryInfoKHR){
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
                .type = j ? VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
                          : VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                .flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
                .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                .geometryCount = 1,
                .pGeometries = &geom[j]};
            VkAccelerationStructureBuildSizesInfoKHR sz = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
            fn_get_sizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build[j], &count[j],
                         &sz);
            data[j] = create_buf(dev, &mp, sz.accelerationStructureSize,
                                 VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                 false);
            VkDeviceSize s =
                sz.buildScratchSize > sz.updateScratchSize ? sz.buildScratchSize : sz.updateScratchSize;
            scratch[j] = create_buf(dev, &mp, s + align, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
            build[j].scratchData.deviceAddress = (scratch[j].addr + align - 1) & ~(align - 1);
            VkAccelerationStructureCreateInfoKHR ci = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
                .type = build[j].type,
                .buffer = data[j].buf,
                .size = data[j].size};
            VK_CHECK(fn_create_as(dev, &ci, NULL, &as[j]));
            build[j].dstAccelerationStructure = as[j];
        }
        VkAccelerationStructureDeviceAddressInfoKHR dai = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
            .accelerationStructure = as[0]};
        VkDeviceAddress addr = fn_get_as_addr(dev, &dai);
        VkAccelerationStructureKHR tlas = as[1];
        GpuBuf headers =
            create_buf(dev, &mp, 2 * sizeof(Header), VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
        GpuBuf out_buf = create_buf(dev, &mp, n * 72 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
        VkDescriptorPoolSize psizes[2] = {
            {.type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, .descriptorCount = 1},
            {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1},
        };
        VkDescriptorPool dp = VK_NULL_HANDLE;
        VkDescriptorPoolCreateInfo dpci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = 1,
            .poolSizeCount = 2,
            .pPoolSizes = psizes,
        };
        VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dp));
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo dsai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = dp,
            .descriptorSetCount = 1,
            .pSetLayouts = &dsl,
        };
        VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds));

        VkWriteDescriptorSetAccelerationStructureKHR asw = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
            .accelerationStructureCount = 1,
            .pAccelerationStructures = &tlas,
        };
        VkDescriptorBufferInfo obi = {.buffer = out_buf.buf, .offset = 0, .range = out_buf.size};
        VkWriteDescriptorSet writes[2] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
             .pNext = &asw,
             .dstSet = ds,
             .dstBinding = 0,
             .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
             .dstSet = ds,
             .dstBinding = 1,
             .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
             .pBufferInfo = &obi},
        };
        vkUpdateDescriptorSets(dev, 2, writes, 0, NULL);
        for (unsigned phase = 0; phase < 5; phase++) {
            scene(input[0].mapped, input[1].mapped, n, phase, addr, deep);
            memset(out_buf.mapped, 0xff, out_buf.size);
            memset(headers.mapped, 0xff, headers.size);
            VK_CHECK(vkResetCommandBuffer(cb, 0));
            VK_CHECK(vkBeginCommandBuffer(cb, &bi));
            VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                  .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                                  .dstAccessMask =
                                      VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
            /* Phase 1 refreshes TLAS bounds after moving vertices. Later phases only change instances.
             */
            for (int j = phase >= 2; j < 2; j++) {
                if (phase) {
                    build[j].mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
                    build[j].srcAccelerationStructure = as[j];
                }
                VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = count[j]};
                const VkAccelerationStructureBuildRangeInfoKHR *pr = &range;
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
                fn_cmd_build_as(cb, 1, &build[j], &pr);
            }
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
            for (unsigned j = 0; j < 2; j++) {
                VkBufferCopy copy = {.dstOffset = sizeof(Header) * j, .size = sizeof(Header)};
                vkCmdCopyBuffer(cb, data[j].buf, headers.buf, 1, &copy);
            }
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
            vkCmdDispatch(cb, 9, n, 1);
            mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                                 1, &mb, 0, NULL, 0, NULL);
            VK_CHECK(vkEndCommandBuffer(cb));
            VkSubmitInfo si = {
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
            VK_CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
            VK_CHECK(vkQueueWaitIdle(q));
            const Header *h = headers.mapped;
            for (unsigned j = 0; j < 2; j++)
                errors += !check_header(&h[j], n, phase, j, count[j], data[j].size, enabled);
            errors += check_rays(out_buf.mapped, n, phase, deep);
            checked += 72 * n;
        }
        vkDestroyDescriptorPool(dev, dp, NULL);
        free_gpu_buf(dev, headers);
        free_gpu_buf(dev, out_buf);
        for (int j = 1; j >= 0; j--) {
            fn_destroy_as(dev, as[j], NULL);
            free_gpu_buf(dev, data[j]);
            free_gpu_buf(dev, scratch[j]);
            free_gpu_buf(dev, input[j]);
        }
    }
    printf("%u rays, %u errors\n", checked, errors);
    vkDestroyPipeline(dev, pipe, NULL);
    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyShaderModule(dev, sm, NULL);
    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    return errors != 0;
}
