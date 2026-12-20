// Exercise public CUDA entry points, including compiler registration and tensor GEMM.
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include "tinynv.h"
#include "cubin.h"
#include "qmd.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <compression.h>
#include <zstd.h>
#include <stdbool.h>
extern unsigned char copy1d_cubin[], gemm_cubin[];
extern unsigned int copy1d_cubin_len, gemm_cubin_len;
extern void **__cudaRegisterFatBinary(void *);
extern void __cudaRegisterFatBinaryEnd(void **);
extern void __cudaUnregisterFatBinary(void **);
extern void __cudaRegisterFunction(void **, const char *, char *, const char *, int, void *, void *,
                                   void *, void *, int *);
extern int tinycudart_extract_cubin(const void *, const void **, size_t *);
extern size_t checked_cubin(const void *, size_t);
#define CHECK(expr)                                                                                \
    do {                                                                                           \
        int r = (expr);                                                                            \
        if (r) {                                                                                   \
            fprintf(stderr, "%s failed (%d): %s\n", #expr, r, tinynv_last_error());                \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)
#define REQUIRE(expr)                                                                              \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            fprintf(stderr, "FAIL %s line %d\n", #expr, __LINE__);                                 \
            exit(2);                                                                               \
        }                                                                                          \
    } while (0)
static void host_stub(void) {}
static void put(void *p, uint64_t v, size_t n) {
    memcpy(p, &v, n);
}
struct wrapper {
    int magic, version;
    const void *blob;
    void *filename;
};
static unsigned char *container(bool zstd) {
    // A mismatched record first, followed by compressed Blackwell code.
    size_t n = copy1d_cubin_len;
    unsigned char *p = calloc(1, 16 + 64 + n + 64 + 2 * n);
    REQUIRE(p);
    put(p, 0xba55ed50, 4);
    put(p + 4, 1, 2);
    put(p + 6, 16, 2);
    unsigned char *e = p + 16;
    put(e, 2, 2);
    put(e + 4, 64, 4);
    put(e + 8, n, 8);
    put(e + 28, 86, 4);
    memcpy(e + 64, copy1d_cubin, n);
    e[64 + 49] = 86;
    e += 64 + n;
    size_t z =
        zstd ? ZSTD_compress(e + 64, 2 * n, copy1d_cubin, n, 1)
             : compression_encode_buffer(e + 64, 2 * n, copy1d_cubin, n, NULL, COMPRESSION_LZ4_RAW);
    REQUIRE(z > 0 && !ZSTD_isError(z));
    put(e, 2, 2);
    put(e + 4, 64, 4);
    put(e + 8, (z + 7) & ~7ULL, 8);
    put(e + 16, z, 4);
    put(e + 28, 120, 4);
    put(e + 40, zstd ? 0x80000 : 0x2000, 4);
    put(e + 56, n, 8);
    put(p + 8, 128 + n + ((z + 7) & ~7ULL), 8);
    return p;
}
// Decode real nvcc output with two different address bases. A 64-bit constant
// relocation and both halves of SASS immediates must follow the device VA.
static unsigned relocated(const void *file, size_t size, const char *kernel, bool copy_kernel) {
    tinynv_cubin_t elf;
    CHECK(tinynv_cubin_parse(file, size, &elf));
    const tinynv_kernel_desc_t *k = tinynv_cubin_kernel(&elf, kernel);
    REQUIRE(k && k->param_base == 0x380 && k->regs > 0);
    tinynv_image_t im;
    CHECK(tinynv_cubin_image(&elf, kernel, 1, &im));
    REQUIRE(im.nrelocs > 0 && !im.unresolved && im.constbuf[0].used);
    if (copy_kernel)
        REQUIRE(im.constbuf[2].used && k->nparams == 3);
    unsigned mask = 0;
    for (unsigned run = 0; run < 2; run++) {
        uint64_t va = run ? 0x2000120000ull : 0x1000010000ull;
        CHECK(tinynv_image_relocate(&im, va));
        for (int i = 0; i < im.nrelocs; i++) {
            const tinynv_reloc_t *r = &im.relocs[i];
            uint64_t want = va + r->target + r->addend, actual = 0;
            if (r->type == 2) {
                mask |= 1;
                memcpy(&actual, im.bytes + r->at, 8);
                REQUIRE(actual == want);
            } else {
                REQUIRE(r->type == 0x38 || r->type == 0x39);
                mask |= r->type == 0x38 ? 2 : 4;
                memcpy(&actual, im.bytes + r->at + 4, 4);
                REQUIRE(actual == (uint32_t)(r->type == 0x38 ? want : want >> 32));
            }
        }
    }
    tinynv_image_free(&im);
    tinynv_cubin_free(&elf);
    return mask;
}
static void offline(void) {
    unsigned mask = relocated(copy1d_cubin, copy1d_cubin_len, "tinycudart_copy1d", true);
    mask |= relocated(gemm_cubin, gemm_cubin_len, "tinyblas_gemm_f32", false);
    REQUIRE(mask & 1);
    // nvcc left the SASS relocation sections empty in these kernels. Check
    // split immediates separately on a synthetic four-instruction buffer.
    uint8_t code[64] = {0};
    tinynv_reloc_t pair[] = {{.at = 0, .target = 0x123456, .type = 0x38, .addend = -4},
                             {.at = 16, .target = 0x123456, .type = 0x39, .addend = -4}};
    tinynv_image_t image = {.bytes = code, .len = sizeof code, .relocs = pair, .nrelocs = 2};
    CHECK(tinynv_image_relocate(&image, 0x1234ffff0000ull));
    uint32_t lo, hi;
    memcpy(&lo, code + 4, 4);
    memcpy(&hi, code + 20, 4);
    REQUIRE((((uint64_t)hi << 32) | lo) == 0x1234ffff0000ull + 0x123456 - 4);
    uint32_t cb[224], grid[] = {17, 3, 2}, block[] = {128, 2, 1};
    REQUIRE(tinynv_qmd_cbuf0(cb, 224, 0, 0x729400000000ull, 0x729300000000ull, grid, block));
    REQUIRE(!memcmp(cb + 216, block, 12) && !memcmp(cb + 220, grid, 12));
    puts("PASS sm_120 bank 0 geometry, bank 2 and ELF 64-bit and synthetic split immediate "
         "relocations");
    const void *q = NULL;
    size_t n = 0;
    REQUIRE(checked_cubin(copy1d_cubin, copy1d_cubin_len));
    REQUIRE(checked_cubin(gemm_cubin, gemm_cubin_len));
    REQUIRE(!checked_cubin(copy1d_cubin, 63));
    unsigned char *p = container(false);
    struct wrapper w = {0x466243b1, 1, p, 0};
    CHECK(tinycudart_extract_cubin(&w, &q, &n));
    REQUIRE(n <= copy1d_cubin_len && !memcmp(q, copy1d_cubin, n));
    unsigned char *second = p + 16 + 64 + copy1d_cubin_len;
    put(second + 56, 0, 8);
    put(second + 52, copy1d_cubin_len, 8);
    CHECK(tinycudart_extract_cubin(&w, &q, &n));
    REQUIRE(n <= copy1d_cubin_len && !memcmp(q, copy1d_cubin, n));
    put(p + 16 + 64 + copy1d_cubin_len + 28, 80, 4);
    REQUIRE(tinycudart_extract_cubin(&w, &q, &n));
    put(p + 16 + 8, UINT64_MAX, 8);
    REQUIRE(tinycudart_extract_cubin(&w, &q, &n));
    put(p + 8, UINT64_MAX, 8);
    REQUIRE(tinycudart_extract_cubin(&w, &q, &n));
    free(p);
    p = container(true);
    w.blob = p;
    CHECK(tinycudart_extract_cubin(&w, &q, &n));
    REQUIRE(n <= copy1d_cubin_len && !memcmp(q, copy1d_cubin, n));
    free(p);
    int count = 1;
    CHECK(cudaGetDeviceCount(&count));
    REQUIRE(count == 0);
    puts("PASS bounded sm_120 selection, LZ4, Zstd, malformed lengths, absent broker");
}
// Each grid consumes only its predecessor's output. Check all intermediate
// tiles too, so skipping a grid cannot be hidden by a later overwrite.
static cudaGraph_t capture_chain(cudaStream_t s, unsigned char *base, unsigned char *seed,
                                 size_t width, unsigned depth, bool reverse, bool mixed) {
    cudaGraph_t graph = NULL;
    CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    unsigned char *from = base + (reverse ? depth * width : 0);
    CHECK(cudaMemcpyAsync(from, seed, width, cudaMemcpyHostToDevice, s));
    for (unsigned i = 0; i < depth; i++) {
        unsigned char *to = reverse ? from - width : from + width;
        void *args[] = {&to, &from, &width};
        CHECK(cudaLaunchKernel(host_stub, (dim3){1, 1, 1}, (dim3){128, 1, 1}, args, 0, s));
        if (mixed && i == 1)
            CHECK(cudaMemsetAsync(to, 0x5a, width, s));
        from = to;
    }
    CHECK(cudaStreamEndCapture(s, &graph));
    REQUIRE(graph);
    return graph;
}

static void graphs_test(cudaStream_t s, unsigned char *x, unsigned char *src, unsigned char *dst) {
    cudaGraphExec_t exec = NULL;
    cudaGraph_t graph = capture_chain(s, x, src, 241, 538, false, false);
    CHECK(cudaGraphInstantiate(&exec, graph, 0));
    CHECK(cudaGraphDestroy(graph));
    for (unsigned pass = 0; pass < 4; pass++) {
        if (pass == 2) {
            graph = capture_chain(s, x, src, 241, 538, true, false);
            cudaGraphExecUpdateResultInfo info = {0};
            CHECK(cudaGraphExecUpdate(exec, graph, &info));
            REQUIRE(info.result == cudaGraphExecUpdateSuccess);
            CHECK(cudaGraphDestroy(graph));
        }
        for (unsigned i = 0; i < 241; i++)
            src[i] = i * 19 + pass;
        CHECK(cudaMemsetAsync(x, 0xff, 539 * 241, s));
        CHECK(cudaGraphLaunch(exec, s));
        CHECK(cudaMemcpyAsync(dst, x, 539 * 241, cudaMemcpyDeviceToHost, s));
        CHECK(cudaStreamSynchronize(s));
        for (unsigned i = 0; i < 539; i++)
            REQUIRE(!memcmp(src, dst + i * 241, 241));
    }
    for (unsigned i = 0; i < 131; i++)
        CHECK(cudaGraphLaunch(exec, s));
    CHECK(cudaGraphExecDestroy(exec)); // in flight
    CHECK(cudaMemcpy(dst, x, 241, cudaMemcpyDeviceToHost));
    REQUIRE(!memcmp(dst, src, 241));
    puts("PASS 538 dependent grids, changed inputs, exec update, 131 replays and in-flight destroy");

    for (unsigned mixed = 0; mixed <= 1; mixed++) {
        unsigned depth = mixed ? 5 : 1025;
        size_t bytes = (depth + 1) * 123;
        graph = capture_chain(s, x, src, 123, depth, false, mixed);
        CHECK(cudaGraphInstantiate(&exec, graph, 0));
        CHECK(cudaGraphDestroy(graph));
        CHECK(cudaMemsetAsync(x, 0xff, bytes, s));
        CHECK(cudaGraphLaunch(exec, s));
        CHECK(cudaMemcpyAsync(dst, x, bytes, cudaMemcpyDeviceToHost, s));
        CHECK(cudaStreamSynchronize(s));
        for (size_t i = 0; i < bytes; i++)
            REQUIRE(dst[i] == (mixed && i >= 246 ? 0x5a : src[i % 123]));
        CHECK(cudaGraphExecDestroy(exec));
    }
    puts("PASS oversized graph fallback and interleaved fill ordering");
}

static void registration(cudaStream_t s) {
    unsigned char *p = container(false);
    struct wrapper w = {0x466243b1, 1, p, 0};
    void **m = __cudaRegisterFatBinary(&w);
    __cudaRegisterFunction(m, (const char *)host_stub, NULL, "tinycudart_copy1d", -1, NULL, NULL,
                           NULL, NULL, NULL);
    __cudaRegisterFatBinaryEnd(m);
    free(p);
    struct cudaFuncAttributes a;
    CHECK(cudaFuncGetAttributes(&a, host_stub));
    REQUIRE(a.numRegs > 0);
    size_t n = 131101;
    unsigned char *src, *dst, *x, *y;
    CHECK(cudaMallocHost((void **)&src, n));
    CHECK(cudaMallocHost((void **)&dst, n));
    for (size_t i = 0; i < n; i++)
        src[i] = (i * 11 + i / 71) & 255;
    CHECK(cudaMalloc((void **)&x, n));
    CHECK(cudaMalloc((void **)&y, n));
    CHECK(cudaMemcpyAsync(x, src, n, cudaMemcpyHostToDevice, s));
    CHECK(cudaMemsetAsync(y, 0, n, s));
    void *args[] = {&y, &x, &n};
    dim3 g = {17, 1, 1}, b = {128, 1, 1};
    CHECK(cudaLaunchKernel(host_stub, g, b, args, 0, s));
    CHECK(cudaMemcpyAsync(dst, y, n, cudaMemcpyDeviceToHost, s));
    CHECK(cudaStreamSynchronize(s));
    REQUIRE(!memcmp(src, dst, n));
    puts("PASS registered multi-block sm_120 launch and pinned round trip");
    graphs_test(s, x, src, dst);
    CHECK(cudaFree(x));
    CHECK(cudaFree(y));
    CHECK(cudaFreeHost(src));
    CHECK(cudaFreeHost(dst));
    __cudaUnregisterFatBinary(m);
}
static void gemm(cudaStream_t s) {
    enum { M = 71, N = 65, K = 96 };
    float a[M * K], b[K * N], c[M * N], ref[M * N];
    _Float16 ah[M * K], bh[K * N];
    for (int i = 0; i < M * K; i++)
        a[i] = ah[i] = (i * 7 % 19 - 9) * 0.25f;
    for (int i = 0; i < K * N; i++)
        b[i] = bh[i] = (i * 3 % 13 - 6) * 0.5f;
    for (int j = 0; j < N; j++)
        for (int i = 0; i < M; i++) {
            float v = 0;
            for (int k = 0; k < K; k++)
                v += a[k * M + i] * b[j * K + k];
            ref[j * M + i] = v;
        }
    float *x, *y, *z;
    CHECK(cudaMalloc((void **)&x, sizeof a));
    CHECK(cudaMalloc((void **)&y, sizeof b));
    CHECK(cudaMalloc((void **)&z, sizeof c));
    float alpha = 1, beta = 0;
    cublasHandle_t h;
    CHECK(cublasCreate(&h));
    CHECK(cublasSetStream(h, s));
    CHECK(cudaMemcpy(x, a, sizeof a, cudaMemcpyDefault));
    CHECK(cudaMemcpy(y, b, sizeof b, cudaMemcpyDefault));
    CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha, x, M, y, K, &beta, z, M));
    CHECK(cudaMemcpy(c, z, sizeof c, cudaMemcpyDefault));
    for (int i = 0; i < M * N; i++)
        REQUIRE(c[i] == ref[i]);
    puts("PASS SGEMM all 4615 outputs");
    CHECK(cudaMemcpy(x, ah, sizeof ah, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(y, bh, sizeof bh, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(z, 0xff, sizeof c));
    cudaEvent_t start, end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    CHECK(cudaEventRecord(start, s));
    for (int i = 0; i < 140; i++)
        CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha, x, CUDA_R_16F, M, y,
                           CUDA_R_16F, K, &beta, z, CUDA_R_32F, M, CUBLAS_COMPUTE_32F,
                           CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CHECK(cudaEventRecord(end, s));
    CHECK(cudaStreamWaitEvent(NULL, end, 0));
    CHECK(cudaEventSynchronize(end));
    CHECK(cudaEventQuery(end));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, end));
    REQUIRE(ms > 0);
    CHECK(cudaMemcpy(c, z, sizeof c, cudaMemcpyDeviceToHost));
    for (int i = 0; i < M * N; i++)
        REQUIRE(c[i] == ref[i]);
    printf("PASS FP16 -> FP32 GEMM all 4615 outputs, 140 batched launches, GPU event span "
           "%.3f ms\n",
           ms);
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
    CHECK(cublasDestroy(h));
    CHECK(cudaFree(x));
    CHECK(cudaFree(y));
    CHECK(cudaFree(z));
}
int main(int argc, char **argv) {
    setbuf(stdout, NULL);
    if (argc == 2 && !strcmp(argv[1], "offline")) {
        offline();
        return 0;
    }
    int count;
    CHECK(cudaGetDeviceCount(&count));
    REQUIRE(count == 1);
    struct cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    size_t avail, total;
    CHECK(cudaMemGetInfo(&avail, &total));
    printf("ARM64 %s SM %d.%d, %d SMs, %zu/%zu bytes available\n", prop.name, prop.major,
           prop.minor, prop.multiProcessorCount, avail, total);
    REQUIRE(prop.major == 12 && prop.minor == 0 && prop.multiProcessorCount && avail &&
            avail <= total);
    size_t n = 9 * 1024 * 1024 + 13;
    unsigned char *a = malloc(n), *b = malloc(n), *d;
    for (size_t i = 0; i < n; i++)
        a[i] = i * 13 + i / 321;
    CHECK(cudaMalloc((void **)&d, n));
    CHECK(cudaMemcpy(d, a, n, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(b, d, n, cudaMemcpyDeviceToHost));
    REQUIRE(!memcmp(a, b, n));
    CHECK(cudaFree(d));
    free(a);
    free(b);
    puts("PASS pageable multichunk round trip");
    cudaStream_t s;
    CHECK(cudaStreamCreate(&s));
    registration(s);
    gemm(s);
    CHECK(cudaStreamDestroy(s));
    CHECK(cudaDeviceSynchronize());
    puts("PASS native CUDA on nvgpu-brokerd");
    return 0;
}
