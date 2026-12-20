#include <cuda_runtime_api.h>
#include "tinynv.h"
extern tinynv_stream_t tinycudart_default_stream(void);
extern void tinycudart_set_error(cudaError_t);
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
