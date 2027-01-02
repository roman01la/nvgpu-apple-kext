#include <string.h>
#include <cuda_runtime_api.h>
#include "tinynv.h"
#undef cudaLaunchHostFunc
extern tinynv_stream_t tinycudart_default_stream(void);
extern void tinycudart_set_error(cudaError_t);
extern int tinycudart_capturing_nv(tinynv_stream_t s);
extern cudaError_t tinycudart_capture_refuse(void);
extern int nvgpu_pointer_info(const void *ptr, uint64_t *out_dev_va, void **out_host_ptr);
static cudaError_t result(cudaError_t e) {
    tinycudart_set_error(e);
    return e;
}
cudaError_t cudaLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args, size_t dyn,
                             cudaStream_t s) {
    cudaLaunchConfig_t c = {
        .gridDim = grid, .blockDim = block, .dynamicSmemBytes = dyn, .stream = s};
    return cudaLaunchKernelExC(&c, fn, args);
}
cudaError_t cudaStreamCreate(cudaStream_t *s) {
    return cudaStreamCreateWithFlags(s, cudaStreamDefault);
}
cudaError_t cudaEventCreate(cudaEvent_t *e) {
    return cudaEventCreateWithFlags(e, cudaEventDefault);
}
cudaError_t cudaStreamQuery(cudaStream_t s) {
    tinynv_stream_t stream = (uintptr_t)s <= 2 ? tinycudart_default_stream() : (tinynv_stream_t)s;
    if (!stream)
        return result(cudaErrorInvalidResourceHandle);
    return result(tinynv_stream_needs_wait(stream) ? cudaErrorNotReady : cudaSuccess);
}
cudaError_t cudaEventQuery(cudaEvent_t e) {
    int ready = 0;
    if (tinynv_event_query((tinynv_event_t)e, &ready))
        return result(cudaErrorInvalidResourceHandle);
    return result(ready ? cudaSuccess : cudaErrorNotReady);
}
cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t a, cudaEvent_t b) {
    if (!ms)
        return result(cudaErrorInvalidValue);
    cudaError_t r = cudaEventQuery(a);
    if (r)
        return r;
    r = cudaEventQuery(b);
    if (r)
        return r;
    return result(tinynv_event_elapsed(ms, (tinynv_event_t)a, (tinynv_event_t)b)
                      ? cudaErrorInvalidResourceHandle
                      : cudaSuccess);
}
cudaError_t cudaDriverGetVersion(int *driverVersion) {
    if (!driverVersion)
        return result(cudaErrorInvalidValue);
    *driverVersion = 13020;
    return result(cudaSuccess);
}
cudaError_t cudaRuntimeGetVersion(int *runtimeVersion) {
    if (!runtimeVersion)
        return result(cudaErrorInvalidValue);
    *runtimeVersion = 13020;
    return result(cudaSuccess);
}
cudaError_t cudaPointerGetAttributes(struct cudaPointerAttributes *attr, const void *ptr) {
    if (!attr)
        return result(cudaErrorInvalidValue);
    memset(attr, 0, sizeof(*attr));
    uint64_t dev_va = 0;
    void *host_ptr = NULL;
    int kind = ptr ? nvgpu_pointer_info(ptr, &dev_va, &host_ptr) : 0;
    attr->type = kind == 2 ? cudaMemoryTypeDevice
               : kind == 1 ? cudaMemoryTypeHost
                           : cudaMemoryTypeUnregistered;
    attr->device = 0;
    attr->devicePointer = dev_va ? (void *)(uintptr_t)dev_va : NULL;
    attr->hostPointer = host_ptr;
    return result(cudaSuccess);
}
cudaError_t cudaLaunchHostFunc(cudaStream_t s, cudaHostFn_t fn, void *userData) {
    if (!fn)
        return result(cudaErrorInvalidValue);
    tinynv_stream_t stream = (uintptr_t)s <= 2 ? tinycudart_default_stream() : (tinynv_stream_t)s;
    if (tinycudart_capturing_nv(stream))
        return tinycudart_capture_refuse();
    cudaError_t r = cudaStreamSynchronize(s);
    if (r == cudaSuccess)
        fn(userData);
    return r;
}
