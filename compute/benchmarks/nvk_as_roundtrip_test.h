// SPDX-License-Identifier: MIT
// Included after create_buf in vk_rtx5070_rt_test.m. Exercises NVK's serialized
// TLAS layout and restores the scene before the ray-query image is checked.
#pragma once

static void nvk_as_require(bool ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "AS round trip failed: %s\n", what);
        exit(1);
    }
}

static void nvk_as_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
    };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 1, &barrier, 0, NULL, 0, NULL);
}

static void nvk_as_begin(VkCommandBuffer cb) {
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VK_CHECK(vkResetCommandBuffer(cb, 0));
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    nvk_as_barrier(cb);
}

static void nvk_as_submit(VkDevice dev, VkQueue q, VkCommandBuffer cb) {
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb,
    };
    VkFenceCreateInfo fi = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence;
    VK_CHECK(vkCreateFence(dev, &fi, NULL, &fence));
    nvk_as_barrier(cb);
    VK_CHECK(vkEndCommandBuffer(cb));
    VK_CHECK(vkQueueSubmit(q, 1, &si, fence));
    VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 10000000000ull));
    vkDestroyFence(dev, fence, NULL);
}

static void nvk_test_tlas_roundtrip(VkDevice dev, VkQueue q, VkCommandBuffer cb,
                                    const VkPhysicalDeviceMemoryProperties *mp,
                                    VkAccelerationStructureKHR tlas, uint32_t instances,
                                    VkDeviceSize capacity, VkAccelerationStructureKHR blas,
                                    VkDeviceSize blas_capacity) {
#define NVK_AS_LOAD(name) \
    PFN_##name name = (PFN_##name)vkGetDeviceProcAddr(dev, #name); \
    nvk_as_require(name != NULL, #name)
    NVK_AS_LOAD(vkCmdWriteAccelerationStructuresPropertiesKHR);
    NVK_AS_LOAD(vkCmdCopyAccelerationStructureToMemoryKHR);
    NVK_AS_LOAD(vkCmdCopyMemoryToAccelerationStructureKHR);
    NVK_AS_LOAD(vkGetDeviceAccelerationStructureCompatibilityKHR);
    NVK_AS_LOAD(vkCreateAccelerationStructureKHR);
    NVK_AS_LOAD(vkDestroyAccelerationStructureKHR);
    NVK_AS_LOAD(vkGetAccelerationStructureDeviceAddressKHR);
    NVK_AS_LOAD(vkCmdCopyAccelerationStructureKHR);
#undef NVK_AS_LOAD

    GpuBuf backing = create_buf(dev, mp, blas_capacity,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, false, NULL);
    VkAccelerationStructureKHR clone;
    VkAccelerationStructureCreateInfoKHR ci = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        .buffer = backing.buf, .size = blas_capacity, .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
    };
    VK_CHECK(vkCreateAccelerationStructureKHR(dev, &ci, NULL, &clone));
    VkCopyAccelerationStructureInfoKHR copy = {
        .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR,
        .src = blas, .dst = clone, .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR,
    };
    VkAccelerationStructureDeviceAddressInfoKHR dai = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
        .accelerationStructure = blas,
    };
    VkDeviceAddress original = vkGetAccelerationStructureDeviceAddressKHR(dev, &dai);
    dai.accelerationStructure = clone;
    VkDeviceAddress replacement = vkGetAccelerationStructureDeviceAddressKHR(dev, &dai);
    nvk_as_require(original && replacement && original != replacement, "distinct BLAS addresses");

    const VkQueryType types[] = {
        VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
        VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR,
    };
    const VkQueryResultFlags flags = VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT;
    VkQueryPool pools[2];
    GpuBuf results = create_buf(dev, mp, 32, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, NULL);
    memset(results.mapped, 0, 32);
    nvk_as_begin(cb);
    vkCmdCopyAccelerationStructureKHR(cb, &copy);
    for (unsigned i = 0; i < 2; i++) {
        VkQueryPoolCreateInfo qi = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = types[i], .queryCount = 2,
        };
        VK_CHECK(vkCreateQueryPool(dev, &qi, NULL, &pools[i]));
        vkCmdResetQueryPool(cb, pools[i], 0, 2);
        vkCmdWriteAccelerationStructuresPropertiesKHR(cb, 1, &tlas, types[i], pools[i], 1);
        vkCmdCopyQueryPoolResults(cb, pools[i], 1, 1, results.buf, i * 16, 16,
                                  flags | VK_QUERY_RESULT_WAIT_BIT);
    }
    nvk_as_submit(dev, q, cb);

    uint64_t sizes[2];
    for (unsigned i = 0; i < 2; i++) {
        uint64_t host[2] = { UINT64_MAX, UINT64_MAX };
        VkResult pending = vkGetQueryPoolResults(dev, pools[i], 0, 1, sizeof(host), host, 16, flags);
        nvk_as_require(pending == VK_NOT_READY && host[0] == UINT64_MAX && !host[1],
                       "unissued query value and availability");
        VK_CHECK(vkGetQueryPoolResults(dev, pools[i], 1, 1, sizeof(host), host, 16, flags));
        uint64_t *gpu = (uint64_t *)results.mapped + i * 2;
        nvk_as_require(host[1] && gpu[1] && host[0] == gpu[0], "GPU/host query disagreement");
        sizes[i] = host[0];
        vkDestroyQueryPool(dev, pools[i], NULL);
    }
    nvk_as_require(sizes[0] > 0 && sizes[0] <= capacity &&
                   sizes[1] == sizes[0] + 56 + 8ull * instances, "serialized and compacted sizes");

    GpuBuf blob = create_buf(dev, mp, sizes[1] + 256, VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, NULL);
    VkDeviceSize offset = (256 - (blob.addr & 255)) & 255;
    uint64_t *words = (uint64_t *)((uint8_t *)blob.mapped + offset);
    memset(words, 0, sizes[1]);
    VkCopyAccelerationStructureToMemoryInfoKHR save = {
        .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR,
        .src = tlas, .dst.deviceAddress = blob.addr + offset,
        .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR,
    };
    VkCopyMemoryToAccelerationStructureInfoKHR restore = {
        .sType = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_ACCELERATION_STRUCTURE_INFO_KHR,
        .src.deviceAddress = blob.addr + offset, .dst = tlas,
        .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_DESERIALIZE_KHR,
    };
    nvk_as_begin(cb);
    vkCmdCopyAccelerationStructureToMemoryKHR(cb, &save);
    nvk_as_submit(dev, q, cb);
    nvk_as_require(words[4] == sizes[1] && words[5] == sizes[0] && words[6] == instances,
                   "serialized TLAS header");
    uint8_t version[2 * VK_UUID_SIZE];
    memcpy(version, words, sizeof(version));
    VkAccelerationStructureVersionInfoKHR vi = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_VERSION_INFO_KHR, .pVersionData = version,
    };
    VkAccelerationStructureCompatibilityKHR compat;
    vkGetDeviceAccelerationStructureCompatibilityKHR(dev, &vi, &compat);
    nvk_as_require(compat == VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR, "version");
    version[VK_UUID_SIZE] ^= 1;
    vkGetDeviceAccelerationStructureCompatibilityKHR(dev, &vi, &compat);
    nvk_as_require(compat == VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR, "corrupt version");

    uint32_t slot = 0;
    while (slot < instances && words[7 + slot] != original) slot++;
    nvk_as_require(slot < instances, "BLAS reference missing");
    // Relocate an equivalent BLAS, then reverse it. Clear the destination
    // between copies so a skipped serialization cannot pass by accident.
    for (unsigned pass = 0; pass < 2; pass++) {
        VkDeviceAddress expected = pass ? original : replacement;
        words[7 + slot] = expected;
        nvk_as_begin(cb);
        vkCmdCopyMemoryToAccelerationStructureKHR(cb, &restore);
        nvk_as_submit(dev, q, cb);
        memset(words, 0, sizes[1]);
        nvk_as_begin(cb);
        vkCmdCopyAccelerationStructureToMemoryKHR(cb, &save);
        nvk_as_submit(dev, q, cb);
        nvk_as_require(words[6] == instances && words[7 + slot] == expected, "BLAS relocation");
    }
    vkDestroyAccelerationStructureKHR(dev, clone, NULL);
    GpuBuf buffers[] = { backing, results, blob };
    for (unsigned i = 0; i < 3; i++) {
        if (buffers[i].mapped) vkUnmapMemory(dev, buffers[i].mem);
        vkDestroyBuffer(dev, buffers[i].buf, NULL);
        vkFreeMemory(dev, buffers[i].mem, NULL);
    }
    printf("  PASS: TLAS sizes, availability, serialization, compatibility and BLAS relocation\n");
}
