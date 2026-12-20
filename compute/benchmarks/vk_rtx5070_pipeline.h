// Included by the ray-query test to reuse its scene, descriptors and storage.
static void free_gpu_buf(VkDevice dev, GpuBuf b) {
    if (b.mapped) vkUnmapMemory(dev, b.mem);
    vkDestroyBuffer(dev, b.buf, NULL);
    vkFreeMemory(dev, b.mem, NULL);
}

static void test_trace_pipeline(VkPhysicalDevice pd, VkDevice dev, VkQueue q,
                                VkCommandBuffer cb, const VkPhysicalDeviceMemoryProperties *mp,
                                VkPipelineLayout layout, VkDescriptorSet ds, GpuBuf output,
                                GpuBuf readback, const char *query_path) {
    PFN_vkCreateRayTracingPipelinesKHR create_pipeline =
        (PFN_vkCreateRayTracingPipelinesKHR)vkGetDeviceProcAddr(dev, "vkCreateRayTracingPipelinesKHR");
    PFN_vkGetRayTracingShaderGroupHandlesKHR get_handles =
        (PFN_vkGetRayTracingShaderGroupHandlesKHR)vkGetDeviceProcAddr(dev, "vkGetRayTracingShaderGroupHandlesKHR");
    PFN_vkCmdTraceRaysKHR trace = (PFN_vkCmdTraceRaysKHR)vkGetDeviceProcAddr(dev, "vkCmdTraceRaysKHR");
    if (!create_pipeline || !get_handles || !trace) {
        fprintf(stderr, "Missing RT pipeline commands\n");
        exit(1);
    }
    VkPhysicalDeviceRayTracingPipelinePropertiesKHR rt = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR,
    };
    VkPhysicalDeviceProperties2 props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &rt,
    };
    vkGetPhysicalDeviceProperties2(pd, &props);
    const char *names[] = {"probe.rgen.spv", "probe.rmiss.spv", "probe.rchit.spv"};
    VkShaderStageFlagBits types[] = {
        VK_SHADER_STAGE_RAYGEN_BIT_KHR, VK_SHADER_STAGE_MISS_BIT_KHR, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR,
    };
    VkPipelineShaderStageCreateInfo stages[3];
    VkRayTracingShaderGroupCreateInfoKHR groups[3];
    const char *slash = strrchr(query_path, '/');
    int prefix = slash ? (int)(slash - query_path + 1) : 0;
    for (uint32_t i = 0; i < 3; i++) {
        char path[1024];
        int n = snprintf(path, sizeof(path), "%.*s%s", prefix, query_path, names[i]);
        if (n < 0 || (size_t)n >= sizeof(path)) exit(1);
        size_t size;
        uint32_t *code = load_spv(path, &size);
        VkShaderModuleCreateInfo module = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = size, .pCode = code,
        };
        stages[i] = (VkPipelineShaderStageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = types[i], .pName = "main",
        };
        VK_CHECK(vkCreateShaderModule(dev, &module, NULL, &stages[i].module));
        free(code);
        groups[i] = (VkRayTracingShaderGroupCreateInfoKHR){
            .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
            .type = i == 2 ? VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR
                           : VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
            .generalShader = i == 2 ? VK_SHADER_UNUSED_KHR : i,
            .closestHitShader = i == 2 ? i : VK_SHADER_UNUSED_KHR,
            .anyHitShader = VK_SHADER_UNUSED_KHR, .intersectionShader = VK_SHADER_UNUSED_KHR,
        };
    }
    VkRayTracingPipelineCreateInfoKHR ci = {
        .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
        .stageCount = 3, .pStages = stages, .groupCount = 3, .pGroups = groups,
        .maxPipelineRayRecursionDepth = 1, .layout = layout,
    };
    VkPipeline pipeline;
    VK_CHECK(create_pipeline(dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &ci, NULL, &pipeline));
    uint64_t size = rt.shaderGroupHandleSize;
    uint64_t align = rt.shaderGroupBaseAlignment;
    if (align < rt.shaderGroupHandleAlignment) align = rt.shaderGroupHandleAlignment;
    uint64_t stride = (size + align - 1) & ~(align - 1);
    if (!size || !align || stride > rt.maxShaderGroupStride) exit(1);
    uint8_t *handles = malloc(3 * size);
    if (!handles) exit(1);
    VK_CHECK(get_handles(dev, pipeline, 0, 3, 3 * size, handles));
    GpuBuf sbt = create_buf(dev, mp, 3 * stride + align,
                            VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR, true, NULL);
    VkStridedDeviceAddressRegionKHR regions[4] = {0};
    for (uint32_t i = 0; i < 3; i++) {
        uint64_t off = ((-sbt.addr) & (align - 1)) + i * stride;
        memcpy((uint8_t *)sbt.mapped + off, handles + i * size, size);
        regions[i] = (VkStridedDeviceAddressRegionKHR){sbt.addr + off, stride, stride};
    }
    free(handles);

    VK_CHECK(vkResetCommandBuffer(cb, 0));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(cb, &begin));
    vkCmdFillBuffer(cb, output.buf, 0, 8, 0);
    VkMemoryBarrier memory = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
                         0, 1, &memory, 0, NULL, 0, NULL);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipeline);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout, 0, 1, &ds, 0, NULL);
    trace(cb, &regions[0], &regions[1], &regions[2], &regions[3], 2, 1, 1);
    memory.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    memory.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &memory, 0, NULL, 0, NULL);
    VkBufferCopy copy = {.size = 8};
    vkCmdCopyBuffer(cb, output.buf, readback.buf, 1, &copy);
    memory.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    memory.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &memory, 0, NULL, 0, NULL);
    VK_CHECK(vkEndCommandBuffer(cb));
    VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb,
    };
    VK_CHECK(vkQueueSubmit(q, 1, &submit, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(q));

    const uint32_t *actual = readback.mapped;
    bool pass = actual[0] == 0xfeed0001 && actual[1] == 0xfeed0002;
    printf("  vkCmdTraceRaysKHR PASS=%s | hit=0x%08x miss=0x%08x\n",
           pass ? "YES" : "NO", actual[0], actual[1]);
    free_gpu_buf(dev, sbt);
    vkDestroyPipeline(dev, pipeline, NULL);
    for (int i = 0; i < 3; i++) vkDestroyShaderModule(dev, stages[i].module, NULL);
    if (!pass) exit(1);
}
