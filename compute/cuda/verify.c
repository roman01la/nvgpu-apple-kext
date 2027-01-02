// Exercise public CUDA 13 + cuBLAS + cuBLASLt entry points, resident graphs, and sm_120 TC GEMMs.
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include "tinynv.h"
#include "cubin.h"
#include "qmd.h"
#include "kernels/nvgpu_tc_sm120.h"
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
extern cublasStatus_t nvgpu_cublas_fp4_gemm_nt(void *stream, int nvfp4, uint32_t M, uint32_t N,
                                               uint32_t K, const void *A, const void *B, float *C,
                                               uint32_t sf_a, uint32_t sf_b);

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

    /* Validate precompiled sm_120 5th-Gen Tensor Core cubin bundle */
    REQUIRE(checked_cubin(nvgpu_tc_sm120_cubin, nvgpu_tc_sm120_cubin_len));
    tinynv_cubin_t tc_elf;
    CHECK(tinynv_cubin_parse(nvgpu_tc_sm120_cubin, nvgpu_tc_sm120_cubin_len, &tc_elf));
    REQUIRE(tc_elf.sm_arch == 120 && tc_elf.nkernels == 12);
    for (int i = 0; i < tc_elf.nkernels; i++) {
        REQUIRE(tc_elf.kernels[i].param_base == 0x380 && tc_elf.kernels[i].regs > 0);
        tinynv_image_t tim = {0};
        CHECK(tinynv_cubin_image(&tc_elf, tc_elf.kernels[i].name, 0, &tim));
        REQUIRE(!tim.unresolved && tim.len > 0);
        tinynv_image_free(&tim);
    }
    tinynv_cubin_free(&tc_elf);
    puts("PASS embedded nvgpu_tc_sm120.cubin (12 sm_120 Tensor Core kernels)");

    /* Validate cuBLASLt descriptor & version API offline */
    int major = 0;
    REQUIRE(cublasLtGetVersion() == 130000);
    CHECK(cublasLtGetProperty(MAJOR_VERSION, &major));
    REQUIRE(major == 13);
    cublasLtMatrixLayout_t lay = NULL;
    CHECK(cublasLtMatrixLayoutCreate(&lay, CUDA_R_16F, 256, 128, 256));
    int32_t ord = CUBLASLT_ORDER_ROW, got_ord = -1;
    CHECK(cublasLtMatrixLayoutSetAttribute(lay, CUBLASLT_MATRIX_LAYOUT_ORDER, &ord, sizeof(ord)));
    CHECK(cublasLtMatrixLayoutGetAttribute(lay, CUBLASLT_MATRIX_LAYOUT_ORDER, &got_ord,
                                           sizeof(got_ord), NULL));
    REQUIRE(got_ord == CUBLASLT_ORDER_ROW);
    CHECK(cublasLtMatrixLayoutDestroy(lay));
    cublasLtMatmulDesc_t mdesc = NULL;
    CHECK(cublasLtMatmulDescCreate(&mdesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, got_ta = CUBLAS_OP_N;
    CHECK(cublasLtMatmulDescSetAttribute(mdesc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CHECK(cublasLtMatmulDescGetAttribute(mdesc, CUBLASLT_MATMUL_DESC_TRANSA, &got_ta,
                                         sizeof(got_ta), NULL));
    REQUIRE(got_ta == CUBLAS_OP_T);
    const void *fake_sa = (const void *)(uintptr_t)0x10004000ULL;
    const void *fake_sb = (const void *)(uintptr_t)0x10008000ULL;
    const void *got_sa = NULL, *got_sb = NULL;
    int32_t sm_mxfp4 = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0, got_sma = -1;
    int32_t sm_nvfp4 = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3, got_smb = -1;
    CHECK(cublasLtMatmulDescSetAttribute(mdesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &fake_sa,
                                         sizeof(fake_sa)));
    CHECK(cublasLtMatmulDescSetAttribute(mdesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &fake_sb,
                                         sizeof(fake_sb)));
    CHECK(cublasLtMatmulDescSetAttribute(mdesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm_mxfp4,
                                         sizeof(sm_mxfp4)));
    CHECK(cublasLtMatmulDescSetAttribute(mdesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm_nvfp4,
                                         sizeof(sm_nvfp4)));
    CHECK(cublasLtMatmulDescGetAttribute(mdesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &got_sa,
                                         sizeof(got_sa), NULL));
    CHECK(cublasLtMatmulDescGetAttribute(mdesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &got_sb,
                                         sizeof(got_sb), NULL));
    CHECK(cublasLtMatmulDescGetAttribute(mdesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &got_sma,
                                         sizeof(got_sma), NULL));
    CHECK(cublasLtMatmulDescGetAttribute(mdesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &got_smb,
                                         sizeof(got_smb), NULL));
    REQUIRE(got_sa == fake_sa && got_sb == fake_sb);
    REQUIRE(got_sma == CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 &&
            got_smb == CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
    /* Verify heuristic check for CUDA_R_4F_E2M1 accepts matching VEC32_UE8M0 / VEC16_UE4M3 */
    CHECK(cublasLtMatmulDescSetAttribute(mdesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm_mxfp4,
                                         sizeof(sm_mxfp4)));
    cublasLtMatrixLayout_t fp4_a = NULL, fp4_b = NULL, fp4_d = NULL;
    cublasLtMatmulAlgo_t fp4_algo;
    cublasLtMatmulHeuristicResult_t fp4_res;
    CHECK(cublasLtMatrixLayoutCreate(&fp4_a, CUDA_R_4F_E2M1, 256, 256, 256));
    CHECK(cublasLtMatrixLayoutCreate(&fp4_b, CUDA_R_4F_E2M1, 256, 128, 256));
    CHECK(cublasLtMatrixLayoutCreate(&fp4_d, CUDA_R_32F, 256, 128, 256));
    CHECK(cublasLtMatmulAlgoInit(NULL, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_4F_E2M1,
                                 CUDA_R_4F_E2M1, CUDA_R_32F, CUDA_R_32F, 0, &fp4_algo));
    CHECK(cublasLtMatmulAlgoCheck(NULL, mdesc, fp4_a, fp4_b, fp4_d, fp4_d, &fp4_algo, &fp4_res));
    REQUIRE(fp4_res.state == CUBLAS_STATUS_SUCCESS);
    /* Non-tile-aligned N=1 FP4/FP8 must cleanly report NOT_SUPPORTED in AlgoCheck for ggml fallback */
    cublasLtMatrixLayout_t fp4_b1 = NULL, fp4_d1 = NULL;
    CHECK(cublasLtMatrixLayoutCreate(&fp4_b1, CUDA_R_4F_E2M1, 256, 1, 256));
    CHECK(cublasLtMatrixLayoutCreate(&fp4_d1, CUDA_R_32F, 256, 1, 256));
    REQUIRE(cublasLtMatmulAlgoCheck(NULL, mdesc, fp4_a, fp4_b1, fp4_d1, fp4_d1, &fp4_algo,
                                    &fp4_res) == CUBLAS_STATUS_NOT_SUPPORTED);
    CHECK(cublasLtMatrixLayoutDestroy(fp4_b1));
    CHECK(cublasLtMatrixLayoutDestroy(fp4_d1));
    CHECK(cublasLtMatrixLayoutDestroy(fp4_a));
    CHECK(cublasLtMatrixLayoutDestroy(fp4_b));
    CHECK(cublasLtMatrixLayoutDestroy(fp4_d));
    CHECK(cublasLtMatmulDescDestroy(mdesc));
    puts("PASS libcublasLt offline descriptors, FP4 scale attributes, and version checks");

    /* Validate bare-metal CUDA 13 Driver & VMM offline entrypoints */
    int drv_ver = 0;
    CHECK(cuDriverGetVersion(&drv_ver));
    REQUIRE(drv_ver == 13020);
    REQUIRE(cuDriverGetVersion(NULL) == CUDA_ERROR_INVALID_VALUE);
    const char *estr = NULL, *ename = NULL;
    CHECK(cuGetErrorString(CUDA_SUCCESS, &estr));
    CHECK(cuGetErrorName(CUDA_SUCCESS, &ename));
    REQUIRE(estr && ename && !strcmp(ename, "CUDA_SUCCESS"));
    CHECK(cuGetErrorString(CUDA_ERROR_OUT_OF_MEMORY, &estr));
    CHECK(cuGetErrorName(CUDA_ERROR_OUT_OF_MEMORY, &ename));
    REQUIRE(estr && ename && !strcmp(ename, "CUDA_ERROR_OUT_OF_MEMORY"));
    REQUIRE(cuGetErrorString((CUresult)999999, &estr) == CUDA_ERROR_INVALID_VALUE && estr == NULL);
    REQUIRE(cuGetErrorName((CUresult)999999, &ename) == CUDA_ERROR_INVALID_VALUE && ename == NULL);
    CUmemAllocationProp vprop;
    memset(&vprop, 0, sizeof(vprop));
    vprop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    vprop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    vprop.location.id = 0;
    size_t gran_min = 0, gran_rec = 0;
    CHECK(cuMemGetAllocationGranularity(&gran_min, &vprop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    CHECK(cuMemGetAllocationGranularity(&gran_rec, &vprop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    REQUIRE(gran_min == 65536 && gran_rec == 65536);
    CUmemAllocationProp bad_prop = vprop;
    bad_prop.location.id = 1;
    REQUIRE(cuMemGetAllocationGranularity(&gran_min, &bad_prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) ==
            CUDA_ERROR_INVALID_VALUE);
    puts("PASS bare-metal CUDA 13 Driver & VMM offline entrypoints (64 KiB GMMU granularity)");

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

    /* N-segment resident graph across 2,050 grids (3 hardware QMD chains: 1024 + 1024 + 2) */
    {
        unsigned depth = 2050;
        size_t w = 61, bytes = (depth + 1) * w;
        graph = capture_chain(s, x, src, w, depth, false, false);
        CHECK(cudaGraphInstantiate(&exec, graph, 0));
        CHECK(cudaGraphDestroy(graph));
        for (unsigned pass = 0; pass < 2; pass++) {
            for (unsigned i = 0; i < w; i++)
                src[i] = (unsigned char)(i * 7 + pass * 13 + 3);
            CHECK(cudaMemsetAsync(x, 0xff, bytes, s));
            CHECK(cudaGraphLaunch(exec, s));
            CHECK(cudaMemcpyAsync(dst, x, bytes, cudaMemcpyDeviceToHost, s));
            CHECK(cudaStreamSynchronize(s));
            for (size_t i = 0; i < bytes; i++)
                REQUIRE(dst[i] == src[i % w]);
        }
        CHECK(cudaGraphExecDestroy(exec));
        puts("PASS 3-segment resident CUDA Graph across 2,050 grids (1024 + 1024 + 2)");
    }

    /* Copy/memset-segmented resident graph (2 launches -> async CE memset -> 4 launches), run twice */
    {
        unsigned depth = 6;
        size_t w = 123, bytes = (depth + 1) * w;
        graph = capture_chain(s, x, src, w, depth, false, true);
        CHECK(cudaGraphInstantiate(&exec, graph, 0));
        CHECK(cudaGraphDestroy(graph));
        for (unsigned pass = 0; pass < 2; pass++) {
            for (unsigned i = 0; i < w; i++)
                src[i] = (unsigned char)(i * 5 + pass * 29 + 1);
            CHECK(cudaMemsetAsync(x, 0xff, bytes, s));
            CHECK(cudaGraphLaunch(exec, s));
            CHECK(cudaMemcpyAsync(dst, x, bytes, cudaMemcpyDeviceToHost, s));
            CHECK(cudaStreamSynchronize(s));
            for (size_t i = 0; i < bytes; i++)
                REQUIRE(dst[i] == (i >= 2 * w ? 0x5a : src[i % w]));
        }
        CHECK(cudaGraphExecDestroy(exec));
        puts("PASS copy/memset-segmented resident CUDA Graph (both compute segments resident)");
    }
}

static void streams_and_memset_test(cudaStream_t s1) {
    cudaStream_t s2 = NULL;
    CHECK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    unsigned char *d1 = NULL, *d2 = NULL, *h1 = NULL, *h2 = NULL;
    const size_t sz = 4096;
    CHECK(cudaMalloc((void **)&d1, sz));
    CHECK(cudaMalloc((void **)&d2, sz));
    CHECK(cudaHostAlloc((void **)&h1, sz, cudaHostAllocMapped));
    CHECK(cudaHostAlloc((void **)&h2, sz, cudaHostAllocMapped));
    void *dev_h1 = NULL;
    CHECK(cudaHostGetDevicePointer(&dev_h1, h1, 0));
    REQUIRE(dev_h1 != NULL);

    /* Exercise inline hardware CE memset with unaligned offsets and odd byte lengths */
    CHECK(cudaMemsetAsync(d1, 0x11, sz, s1));
    CHECK(cudaMemsetAsync(d1 + 1, 0x22, 3, s1));
    CHECK(cudaMemsetAsync(d1 + 7, 0x33, 19, s1));
    CHECK(cudaMemsetAsync(d2, 0x44, sz, s2));

    cudaEvent_t ev = NULL;
    CHECK(cudaEventCreate(&ev));
    CHECK(cudaEventRecord(ev, s1));
    CHECK(cudaStreamWaitEvent(s2, ev, 0));
    CHECK(cudaMemcpyAsync(h1, d1, sz, cudaMemcpyDeviceToHost, s2));
    CHECK(cudaMemcpyAsync(h2, d2, sz, cudaMemcpyDeviceToHost, s2));
    CHECK(cudaStreamSynchronize(s2));

    for (size_t i = 0; i < sz; i++) {
        unsigned char want = (i >= 1 && i < 4) ? 0x22 : (i >= 7 && i < 26) ? 0x33 : 0x11;
        REQUIRE(h1[i] == want);
        REQUIRE(h2[i] == 0x44);
    }
    CHECK(cudaEventDestroy(ev));
    CHECK(cudaFreeHost(h1));
    CHECK(cudaFreeHost(h2));
    CHECK(cudaFree(d1));
    CHECK(cudaFree(d2));
    CHECK(cudaStreamDestroy(s2));
    puts("PASS inline CE memset (unaligned/odd), cudaHostGetDevicePointer, and non-blocking dual-CE stream wait");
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

static uint16_t float_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}
static float bf16_to_float(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
/* Encode small exact integers/halves in FP8 E4M3 (bias=7): 0, +-0.5, +-1, +-1.5, +-2 */
static uint8_t encode_e4m3_simple(int v) {
    /* v in {-2, -1, 0, 1, 2} */
    if (v == 0) return 0x00;
    uint8_t s = v < 0 ? 0x80u : 0x00u;
    int a = v < 0 ? -v : v;
    if (a == 1) return s | (7u << 3);      /* 1.0 = 2^(7-7) * 1.0 */
    return s | (8u << 3);                  /* 2.0 = 2^(8-7) * 1.0 */
}
static float decode_e2m1_nib(uint8_t nib) {
    static const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = lut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

static void tc_sm120_and_cublaslt_test(cudaStream_t s) {
    cublasHandle_t h;
    CHECK(cublasCreate(&h));
    CHECK(cublasSetStream(h, s));

    /* 1. sm_120 Tensor Core TN 256 x 256 x 128 across FP16->FP16, FP16->FP32, BF16->FP32, TF32, FP8, INT8 */
    const int M = 256, N = 256, K = 128;
    float *af = malloc((size_t)M * K * 4), *bf = malloc((size_t)K * N * 4), *cf = malloc((size_t)M * N * 4);
    _Float16 *ah = malloc((size_t)M * K * 2), *bh = malloc((size_t)K * N * 2), *ch = malloc((size_t)M * N * 2);
    uint16_t *abf = malloc((size_t)M * K * 2), *bbf = malloc((size_t)K * N * 2);
    uint8_t *af8 = malloc((size_t)M * K), *bf8 = malloc((size_t)K * N);
    int8_t *ai8 = malloc((size_t)M * K), *bi8 = malloc((size_t)K * N);
    int32_t *ci32 = malloc((size_t)M * N * 4);
    float *ref_f = calloc((size_t)M * N, 4);
    int32_t *ref_i = calloc((size_t)M * N, 4);

    /* Column-major A(K, M) and B(K, N) for opA=T, opB=N */
    for (int col = 0; col < M; col++) {
        for (int row = 0; row < K; row++) {
            int idx = col * K + row;
            int iv = ((col * 3 + row * 5) % 5) - 2; /* -2..2 exact in FP16, BF16, TF32, FP8 E4M3, INT8 */
            af[idx] = (float)iv;
            ah[idx] = (_Float16)iv;
            abf[idx] = float_to_bf16((float)iv);
            af8[idx] = encode_e4m3_simple(iv);
            ai8[idx] = (int8_t)iv;
        }
    }
    for (int col = 0; col < N; col++) {
        for (int row = 0; row < K; row++) {
            int idx = col * K + row;
            int iv = ((col * 7 + row * 2) % 5) - 2;
            bf[idx] = (float)iv;
            bh[idx] = (_Float16)iv;
            bbf[idx] = float_to_bf16((float)iv);
            bf8[idx] = encode_e4m3_simple(iv);
            bi8[idx] = (int8_t)iv;
        }
    }
    for (int j = 0; j < N; j++) {
        for (int i = 0; i < M; i++) {
            int32_t acc = 0;
            for (int p = 0; p < K; p++)
                acc += (int32_t)ai8[i * K + p] * (int32_t)bi8[j * K + p];
            ref_i[j * M + i] = acc;
            ref_f[j * M + i] = (float)acc;
        }
    }

    void *dA, *dB, *dC, *dD;
    CHECK(cudaMalloc(&dA, (size_t)M * K * 4));
    CHECK(cudaMalloc(&dB, (size_t)K * N * 4));
    CHECK(cudaMalloc(&dC, (size_t)M * N * 4));
    CHECK(cudaMalloc(&dD, (size_t)M * N * 4));
    float alpha = 1.0f, beta = 0.0f;
    _Float16 alpha16 = (_Float16)1.0f, beta16 = (_Float16)0.0f;
    int32_t alpha32i = 1, beta32i = 0;

    /* FP16 -> FP16 (HMMA.16816.F16) */
    CHECK(cudaMemcpy(dA, ah, (size_t)M * K * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dB, bh, (size_t)K * N * 2, cudaMemcpyHostToDevice));
    CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha16, dA, CUDA_R_16F, K, dB,
                       CUDA_R_16F, K, &beta16, dC, CUDA_R_16F, M, CUBLAS_COMPUTE_16F,
                       CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CHECK(cudaMemcpy(ch, dC, (size_t)M * N * 2, cudaMemcpyDeviceToHost));
    for (int i = 0; i < M * N; i++)
        REQUIRE(fabsf((float)ch[i] - ref_f[i]) < 1e-2f);

    /* FP16 -> FP32 (HMMA.16816.F32) */
    CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, dA, CUDA_R_16F, K, dB,
                       CUDA_R_16F, K, &beta, dC, CUDA_R_32F, M, CUBLAS_COMPUTE_32F,
                       CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CHECK(cudaMemcpy(cf, dC, (size_t)M * N * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < M * N; i++)
        REQUIRE(cf[i] == ref_f[i]);

    /* BF16 -> FP32 (HMMA.16816.F32.BF16) */
    CHECK(cudaMemcpy(dA, abf, (size_t)M * K * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dB, bbf, (size_t)K * N * 2, cudaMemcpyHostToDevice));
    CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, dA, CUDA_R_16BF, K, dB,
                       CUDA_R_16BF, K, &beta, dC, CUDA_R_32F, M, CUBLAS_COMPUTE_32F,
                       CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CHECK(cudaMemcpy(cf, dC, (size_t)M * N * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < M * N; i++)
        REQUIRE(cf[i] == ref_f[i]);

    /* TF32 -> FP32 (HMMA.1688.F32.TF32) */
    CHECK(cudaMemcpy(dA, af, (size_t)M * K * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dB, bf, (size_t)K * N * 4, cudaMemcpyHostToDevice));
    CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, dA, CUDA_R_32F, K, dB,
                       CUDA_R_32F, K, &beta, dC, CUDA_R_32F, M, CUBLAS_COMPUTE_32F_FAST_TF32,
                       CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CHECK(cudaMemcpy(cf, dC, (size_t)M * N * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < M * N; i++)
        REQUIRE(cf[i] == ref_f[i]);

    /* FP8 E4M3 -> FP32 & FP16 (QMMA.16832) */
    CHECK(cudaMemcpy(dA, af8, (size_t)M * K, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dB, bf8, (size_t)K * N, cudaMemcpyHostToDevice));
    CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, dA, CUDA_R_8F_E4M3, K, dB,
                       CUDA_R_8F_E4M3, K, &beta, dC, CUDA_R_32F, M, CUBLAS_COMPUTE_32F,
                       CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CHECK(cudaMemcpy(cf, dC, (size_t)M * N * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < M * N; i++)
        REQUIRE(cf[i] == ref_f[i]);
    CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha16, dA, CUDA_R_8F_E4M3, K, dB,
                       CUDA_R_8F_E4M3, K, &beta16, dC, CUDA_R_16F, M, CUBLAS_COMPUTE_16F,
                       CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CHECK(cudaMemcpy(ch, dC, (size_t)M * N * 2, cudaMemcpyDeviceToHost));
    for (int i = 0; i < M * N; i++)
        REQUIRE(fabsf((float)ch[i] - ref_f[i]) < 1e-2f);

    /* INT8 -> INT32 (IMMA.16832) */
    CHECK(cudaMemcpy(dA, ai8, (size_t)M * K, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dB, bi8, (size_t)K * N, cudaMemcpyHostToDevice));
    CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha32i, dA, CUDA_R_8I, K, dB,
                       CUDA_R_8I, K, &beta32i, dC, CUDA_R_32I, M, CUBLAS_COMPUTE_32I,
                       CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CHECK(cudaMemcpy(ci32, dC, (size_t)M * N * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < M * N; i++)
        REQUIRE(ci32[i] == ref_i[i]);

    puts("PASS sm_120 5th-Gen Tensor Core cublasGemmEx (FP16/BF16/TF32/FP8/INT8 exact)");

    /* 2. Persistent Stream-K FP16 -> FP32 (M=256, N=256, K=512: 4 tiles < 48 SMs, 16 k-tiles) */
    {
        const int SK = 512;
        _Float16 *sah = malloc((size_t)M * SK * 2), *sbh = malloc((size_t)SK * N * 2);
        void *sdA, *sdB;
        CHECK(cudaMalloc(&sdA, (size_t)M * SK * 2));
        CHECK(cudaMalloc(&sdB, (size_t)SK * N * 2));
        for (int i = 0; i < M * SK; i++) sah[i] = (_Float16)(((i * 3) % 5) - 2);
        for (int i = 0; i < SK * N; i++) sbh[i] = (_Float16)(((i * 7) % 5) - 2);
        CHECK(cudaMemcpy(sdA, sah, (size_t)M * SK * 2, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(sdB, sbh, (size_t)SK * N * 2, cudaMemcpyHostToDevice));
        CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, SK, &alpha, sdA, CUDA_R_16F, SK, sdB,
                           CUDA_R_16F, SK, &beta, dC, CUDA_R_32F, M, CUBLAS_COMPUTE_32F,
                           CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CHECK(cudaMemcpy(cf, dC, (size_t)M * N * 4, cudaMemcpyDeviceToHost));
        for (int j = 0; j < N; j += 31) {
            for (int i = 0; i < M; i += 29) {
                float acc = 0;
                for (int p = 0; p < SK; p++)
                    acc += (float)sah[i * SK + p] * (float)sbh[j * SK + p];
                REQUIRE(fabsf(cf[j * M + i] - acc) < 1e-3f);
            }
        }
        CHECK(cudaFree(sdA));
        CHECK(cudaFree(sdB));
        free(sah);
        free(sbh);
        puts("PASS sm_120 Persistent Stream-K FP16->FP32 GEMM");
    }

    /* 3. 5th-Gen Blackwell OMMA.SF MXFP4 & NVFP4 GEMM (256 x 256 x 256) */
    {
        const uint32_t FM = 256, FN = 256, FK = 256;
        uint8_t *pa = malloc((size_t)FM * FK / 2), *pb = malloc((size_t)FN * FK / 2);
        for (size_t i = 0; i < (size_t)FM * FK / 2; i++) {
            uint8_t lo = (uint8_t)((i * 3) & 7u), hi = (uint8_t)(((i * 5) & 7u) | ((i & 1u) << 3));
            pa[i] = lo | (hi << 4);
        }
        for (size_t i = 0; i < (size_t)FN * FK / 2; i++) {
            uint8_t lo = (uint8_t)((i * 7) & 7u), hi = (uint8_t)(((i * 11) & 7u) | (((i >> 1) & 1u) << 3));
            pb[i] = lo | (hi << 4);
        }
        CHECK(cudaMemcpy(dA, pa, (size_t)FM * FK / 2, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dB, pb, (size_t)FN * FK / 2, cudaMemcpyHostToDevice));
        for (int mode = 0; mode < 2; mode++) {
            uint32_t sf = mode ? 0x38383838u : 0x7F7F7F7Fu;
            CHECK(nvgpu_cublas_fp4_gemm_nt(s, mode, FM, FN, FK, dA, dB, (float *)dC, sf, sf));
            CHECK(cudaMemcpy(cf, dC, (size_t)FM * FN * 4, cudaMemcpyDeviceToHost));
            for (uint32_t r = 0; r < FM; r += 37) {
                for (uint32_t c = 0; c < FN; c += 41) {
                    float acc = 0.0f;
                    for (uint32_t p = 0; p < FK; p++) {
                        uint8_t ba = pa[(r * FK + p) >> 1];
                        uint8_t bb = pb[(c * FK + p) >> 1];
                        uint8_t na = (p & 1u) ? (ba >> 4) : (ba & 0xfu);
                        uint8_t nb = (p & 1u) ? (bb >> 4) : (bb & 0xfu);
                        acc += decode_e2m1_nib(na) * decode_e2m1_nib(nb);
                    }
                    REQUIRE(cf[r * FN + c] == acc);
                }
            }
        }
        free(pa);
        free(pb);
        puts("PASS 5th-Gen Blackwell OMMA.SF MXFP4 and NVFP4 GEMM (bit-exact)");
    }

    /* 4. libcublasLt (COL order, ROW order, out-of-place D != C with beta=0.5) */
    {
        cublasLtHandle_t lt = NULL;
        cublasLtMatmulDesc_t desc = NULL;
        cublasLtMatrixLayout_t lA = NULL, lB = NULL, lC = NULL, lD = NULL;
        cublasLtMatmulPreference_t pref = NULL;
        cublasLtMatmulHeuristicResult_t heur;
        int nheur = 0;
        CHECK(cublasLtCreate(&lt));
        CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        CHECK(cublasLtMatrixLayoutCreate(&lA, CUDA_R_16F, K, M, K));
        CHECK(cublasLtMatrixLayoutCreate(&lB, CUDA_R_16F, K, N, K));
        CHECK(cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F, M, N, M));
        CHECK(cublasLtMatrixLayoutCreate(&lD, CUDA_R_32F, M, N, M));
        CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CHECK(cublasLtMatmulAlgoGetHeuristic(lt, desc, lA, lB, lC, lD, pref, 1, &heur, &nheur));
        REQUIRE(nheur == 1 && heur.state == CUBLAS_STATUS_SUCCESS);

        CHECK(cudaMemcpy(dA, ah, (size_t)M * K * 2, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dB, bh, (size_t)K * N * 2, cudaMemcpyHostToDevice));
        for (int i = 0; i < M * N; i++) cf[i] = 4.0f;
        CHECK(cudaMemcpy(dC, cf, (size_t)M * N * 4, cudaMemcpyHostToDevice));
        CHECK(cudaMemsetAsync(dD, 0, (size_t)M * N * 4, s));
        float lt_beta = 0.5f;
        CHECK(cublasLtMatmul(lt, desc, &alpha, dA, lA, dB, lB, &lt_beta, dC, lC, dD, lD,
                             &heur.algo, NULL, 0, s));
        CHECK(cudaMemcpy(cf, dD, (size_t)M * N * 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < M * N; i++)
            REQUIRE(fabsf(cf[i] - (ref_f[i] + 2.0f)) < 1e-3f);

        /* Row-major cublasLtMatmul: D_rm[N, M] = B_rm[N, K] @ A_rm[M, K]^T */
        int32_t row_ord = CUBLASLT_ORDER_ROW;
        CHECK(cublasLtMatrixLayoutDestroy(lA));
        CHECK(cublasLtMatrixLayoutDestroy(lB));
        CHECK(cublasLtMatrixLayoutDestroy(lD));
        CHECK(cublasLtMatrixLayoutCreate(&lA, CUDA_R_16F, N, K, K));
        CHECK(cublasLtMatrixLayoutCreate(&lB, CUDA_R_16F, M, K, K));
        CHECK(cublasLtMatrixLayoutCreate(&lD, CUDA_R_32F, N, M, M));
        CHECK(cublasLtMatrixLayoutSetAttribute(lA, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_ord, sizeof(row_ord)));
        CHECK(cublasLtMatrixLayoutSetAttribute(lB, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_ord, sizeof(row_ord)));
        CHECK(cublasLtMatrixLayoutSetAttribute(lD, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_ord, sizeof(row_ord)));
        CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
        CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opT, sizeof(opT)));
        CHECK(cublasLtMatmul(lt, desc, &alpha, dB, lA, dA, lB, &beta, dD, lD, dD, lD,
                             NULL, NULL, 0, s));
        CHECK(cudaMemcpy(cf, dD, (size_t)M * N * 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < M * N; i++)
            REQUIRE(cf[i] == ref_f[i]);

        CHECK(cublasLtMatmulPreferenceDestroy(pref));
        CHECK(cublasLtMatrixLayoutDestroy(lA));
        CHECK(cublasLtMatrixLayoutDestroy(lB));
        CHECK(cublasLtMatrixLayoutDestroy(lC));
        CHECK(cublasLtMatrixLayoutDestroy(lD));
        CHECK(cublasLtMatmulDescDestroy(desc));
        CHECK(cublasLtDestroy(lt));
        puts("PASS libcublasLt COL/ROW/out-of-place matmul and heuristic checks");
    }

    /* 5. Split-K GEMM captured & replayed inside a CUDA Graph (m=256, n=32, k=1024) */
    {
        const int SM = 256, SN = 32, SK = 1024;
        _Float16 *ka = malloc((size_t)SM * SK * 2), *kb = malloc((size_t)SK * SN * 2);
        float *kc = malloc((size_t)SM * SN * 4);
        for (int i = 0; i < SM * SK; i++) ka[i] = (_Float16)(((i * 5) % 5) - 2);
        for (int i = 0; i < SK * SN; i++) kb[i] = (_Float16)(((i * 3) % 5) - 2);
        void *kdA, *kdB, *kdC;
        CHECK(cudaMalloc(&kdA, (size_t)SM * SK * 2));
        CHECK(cudaMalloc(&kdB, (size_t)SK * SN * 2));
        CHECK(cudaMalloc(&kdC, (size_t)SM * SN * 4));
        CHECK(cudaMemcpy(kdA, ka, (size_t)SM * SK * 2, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(kdB, kb, (size_t)SK * SN * 2, cudaMemcpyHostToDevice));
        /* Trigger lazy split-K workspace allocation outside capture */
        CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, SM, SN, SK, &alpha, kdA, CUDA_R_16F, SK,
                           kdB, CUDA_R_16F, SK, &beta, kdC, CUDA_R_32F, SM, CUBLAS_COMPUTE_32F,
                           CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CHECK(cudaStreamSynchronize(s));
        cudaGraph_t kg = NULL;
        cudaGraphExec_t ke = NULL;
        CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
        CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, SM, SN, SK, &alpha, kdA, CUDA_R_16F, SK,
                           kdB, CUDA_R_16F, SK, &beta, kdC, CUDA_R_32F, SM, CUBLAS_COMPUTE_32F,
                           CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CHECK(cudaStreamEndCapture(s, &kg));
        CHECK(cudaGraphInstantiate(&ke, kg, 0));
        CHECK(cudaGraphDestroy(kg));
        CHECK(cudaMemsetAsync(kdC, 0, (size_t)SM * SN * 4, s));
        CHECK(cudaGraphLaunch(ke, s));
        CHECK(cudaMemcpyAsync(kc, kdC, (size_t)SM * SN * 4, cudaMemcpyDeviceToHost, s));
        CHECK(cudaStreamSynchronize(s));
        for (int j = 0; j < SN; j++) {
            for (int i = 0; i < SM; i += 17) {
                float acc = 0.0f;
                for (int p = 0; p < SK; p++)
                    acc += (float)ka[i * SK + p] * (float)kb[j * SK + p];
                REQUIRE(fabsf(kc[j * SM + i] - acc) < 1e-2f);
            }
        }
        CHECK(cudaGraphExecDestroy(ke));
        CHECK(cudaFree(kdA));
        CHECK(cudaFree(kdB));
        CHECK(cudaFree(kdC));
        free(ka);
        free(kb);
        free(kc);
        puts("PASS Split-K cuBLAS GEMM inside CUDA Graph capture/replay");
    }

    CHECK(cublasDestroy(h));
    CHECK(cudaFree(dA));
    CHECK(cudaFree(dB));
    CHECK(cudaFree(dC));
    CHECK(cudaFree(dD));
    free(af); free(bf); free(cf);
    free(ah); free(bh); free(ch);
    free(abf); free(bbf);
    free(af8); free(bf8);
    free(ai8); free(bi8); free(ci32);
    free(ref_f); free(ref_i);
}

static void vmm_and_fp4_lt_test(cudaStream_t s) {
    /* 1. Bare-metal GMMU VMM stitched multi-chunk virtual range + deferred refcounted release */
    CHECK(cuInit(0));
    int drv_ver = 0, dev_cnt = 0, vmm_sup = 0, cc_maj = 0, cc_min = 0;
    CUdevice cudev = -1;
    CHECK(cuDriverGetVersion(&drv_ver));
    CHECK(cuDeviceGetCount(&dev_cnt));
    CHECK(cuDeviceGet(&cudev, 0));
    CHECK(cuDeviceGetAttribute(&vmm_sup, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                               cudev));
    CHECK(cuDeviceGetAttribute(&cc_maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cudev));
    CHECK(cuDeviceGetAttribute(&cc_min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cudev));
    REQUIRE(drv_ver == 13020 && dev_cnt == 1 && cudev == 0 && vmm_sup == 1 && cc_maj == 12 &&
            cc_min == 0);

    CUmemAllocationProp prop;
    memset(&prop, 0, sizeof(prop));
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    size_t gran = 0;
    CHECK(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    REQUIRE(gran == 65536);

    CUdeviceptr va_base = 0;
    CHECK(cuMemAddressReserve(&va_base, 4 * gran, gran, 0, 0));
    REQUIRE(va_base != 0 && (va_base % gran) == 0);

    CUmemGenericAllocationHandle h0 = 0, h1 = 0, h2 = 0;
    CHECK(cuMemCreate(&h0, gran, &prop, 0));
    CHECK(cuMemCreate(&h1, gran, &prop, 0));
    CHECK(cuMemCreate(&h2, gran, &prop, 0));
    CHECK(cuMemMap(va_base + 0 * gran, gran, 0, h0, 0));
    CHECK(cuMemMap(va_base + 1 * gran, gran, 0, h1, 0));
    CHECK(cuMemMap(va_base + 2 * gran, gran, 0, h2, 0));

    CUmemAccessDesc access;
    memset(&access, 0, sizeof(access));
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = 0;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CHECK(cuMemSetAccess(va_base, 3 * gran, &access, 1));

    /* Release middle handle BEFORE cuMemUnmap to verify refcounted deferred physical free! */
    CHECK(cuMemRelease(h1));

    struct cudaPointerAttributes pattr;
    CHECK(cudaPointerGetAttributes(&pattr, (const void *)(uintptr_t)(va_base + gran + 256)));
    REQUIRE(pattr.type == cudaMemoryTypeDevice);
    CHECK(cudaPointerGetAttributes(&pattr, (const void *)(uintptr_t)(va_base + 3 * gran + 256)));
    REQUIRE(pattr.type == cudaMemoryTypeUnregistered);

    /* Span 160 KiB starting at va_base + 16 KiB -> crosses chunk 0, chunk 1 (h1 released!), chunk 2 */
    const size_t span = 160000;
    unsigned char *h_src = malloc(span), *h_dst = calloc(1, span), *d_tmp = NULL;
    REQUIRE(h_src && h_dst);
    for (size_t i = 0; i < span; i++)
        h_src[i] = (unsigned char)((i * 29 + (i >> 8) * 13 + 7) & 0xff);
    CHECK(cudaMalloc((void **)&d_tmp, span));

    unsigned char *fat = container(false);
    struct wrapper w = {0x466243b1, 1, fat, 0};
    void **mod = __cudaRegisterFatBinary(&w);
    __cudaRegisterFunction(mod, (const char *)host_stub, NULL, "tinycudart_copy1d", -1, NULL, NULL,
                           NULL, NULL, NULL);
    __cudaRegisterFatBinaryEnd(mod);
    free(fat);

    unsigned char *vmm_span_a = (unsigned char *)(uintptr_t)(va_base + 16384);
    unsigned char *vmm_span_b = (unsigned char *)(uintptr_t)(va_base + 8192);
    CHECK(cudaMemsetAsync((void *)(uintptr_t)va_base, 0xaa, 3 * gran, s));
    CHECK(cudaMemcpyAsync(vmm_span_a, h_src, span, cudaMemcpyHostToDevice, s));
    size_t nbytes = span;
    void *args1[] = {&d_tmp, &vmm_span_a, &nbytes};
    CHECK(cudaLaunchKernel(host_stub, (dim3){32, 1, 1}, (dim3){256, 1, 1}, args1, 0, s));
    CHECK(cudaMemsetAsync(vmm_span_b, 0x00, span, s));
    void *args2[] = {&vmm_span_b, &d_tmp, &nbytes};
    CHECK(cudaLaunchKernel(host_stub, (dim3){32, 1, 1}, (dim3){256, 1, 1}, args2, 0, s));
    CHECK(cudaMemcpyAsync(h_dst, vmm_span_b, span, cudaMemcpyDeviceToHost, s));
    CHECK(cudaStreamSynchronize(s));
    REQUIRE(!memcmp(h_src, h_dst, span));

    __cudaUnregisterFatBinary(mod);
    CHECK(cudaFree(d_tmp));
    free(h_src);
    free(h_dst);

    /* Unmap chunk 0 individually, then chunks 1+2 in a single multi-chunk cuMemUnmap (ggml pattern) */
    CHECK(cuMemUnmap(va_base, gran));
    CHECK(cuMemUnmap(va_base + gran, 2 * gran));
    CHECK(cuMemRelease(h0));
    CHECK(cuMemRelease(h2));
    CHECK(cuMemAddressFree(va_base, 4 * gran));
    puts("PASS bare-metal GMMU VMM 3-chunk stitched range, deferred cuMemRelease, and boundary-spanning kernel/DMA");

    /* 2. cublasLtMatmul end-to-end sm_120 MXFP4, NVFP4 (CUDA_R_4F_E2M1), and scaled FP8 dispatch */
    const uint32_t FM = 256, FN = 128, FK = 256;
    uint8_t *pa = malloc((size_t)FM * FK / 2), *pb = malloc((size_t)FN * FK / 2);
    float *hc = malloc((size_t)FM * FN * 4);
    REQUIRE(pa && pb && hc);
    for (size_t i = 0; i < (size_t)FM * FK / 2; i++) {
        uint8_t lo = (uint8_t)((i * 3 + 1) & 7u);
        uint8_t hi = (uint8_t)(((i * 5 + 2) & 7u) | ((i & 1u) << 3));
        pa[i] = lo | (hi << 4);
    }
    for (size_t i = 0; i < (size_t)FN * FK / 2; i++) {
        uint8_t lo = (uint8_t)((i * 7 + 3) & 7u);
        uint8_t hi = (uint8_t)(((i * 11 + 1) & 7u) | (((i >> 1) & 1u) << 3));
        pb[i] = lo | (hi << 4);
    }

    void *dA = NULL, *dB = NULL, *dD = NULL, *dScaleA = NULL, *dScaleB = NULL;
    CHECK(cudaMalloc(&dA, (size_t)FM * FK));
    CHECK(cudaMalloc(&dB, (size_t)FN * FK));
    CHECK(cudaMalloc(&dD, (size_t)FM * FN * 4));
    CHECK(cudaMalloc(&dScaleA, (size_t)FM * FK / 16));
    CHECK(cudaMalloc(&dScaleB, (size_t)FN * FK / 16));
    CHECK(cudaMemcpyAsync(dA, pa, (size_t)FM * FK / 2, cudaMemcpyHostToDevice, s));
    CHECK(cudaMemcpyAsync(dB, pb, (size_t)FN * FK / 2, cudaMemcpyHostToDevice, s));

    cublasLtHandle_t lt = NULL;
    cublasLtMatmulDesc_t desc = NULL;
    cublasLtMatrixLayout_t lA = NULL, lB = NULL, lD = NULL;
    cublasLtMatmulPreference_t pref = NULL;
    CHECK(cublasLtCreate(&lt));
    CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    CHECK(cublasLtMatmulPreferenceCreate(&pref));

    /* Column-major TN: A_cm(FK, FM) -> mem [FM, FK], B_cm(FK, FN) -> mem [FN, FK], D_cm(FM, FN) */
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
    CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dScaleA,
                                         sizeof(dScaleA)));
    CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dScaleB,
                                         sizeof(dScaleB)));
    CHECK(cublasLtMatrixLayoutCreate(&lA, CUDA_R_4F_E2M1, FK, FM, FK));
    CHECK(cublasLtMatrixLayoutCreate(&lB, CUDA_R_4F_E2M1, FK, FN, FK));
    CHECK(cublasLtMatrixLayoutCreate(&lD, CUDA_R_32F, FM, FN, FM));

    float alpha = 1.0f, beta = 0.0f;
    for (int mode = 0; mode < 2; mode++) {
        /* Distinct non-unity scales:
         *   mode 0 (MXFP4 VEC32_UE8M0): sA = 2.0 (0x80), sB = 0.25 (0x7D) -> sA * sB = 0.5
         *   mode 1 (NVFP4 VEC16_UE4M3): sA = 1.5 (0x3C), sB = 2.0  (0x40) -> sA * sB = 3.0 */
        int32_t smode = mode ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
                             : CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        uint8_t byte_sa = mode ? 0x3Cu : 0x80u;
        uint8_t byte_sb = mode ? 0x40u : 0x7Du;
        float expected_scale = mode ? 3.0f : 0.5f;

        CHECK(cudaMemsetAsync(dScaleA, byte_sa, (size_t)FM * FK / 16, s));
        CHECK(cudaMemsetAsync(dScaleB, byte_sb, (size_t)FN * FK / 16, s));
        CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode,
                                             sizeof(smode)));
        CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode,
                                             sizeof(smode)));

        cublasLtMatmulHeuristicResult_t heur;
        int nheur = 0;
        CHECK(cublasLtMatmulAlgoGetHeuristic(lt, desc, lA, lB, lD, lD, pref, 1, &heur, &nheur));
        REQUIRE(nheur == 1 && heur.state == CUBLAS_STATUS_SUCCESS);

        CHECK(cudaMemsetAsync(dD, 0, (size_t)FM * FN * 4, s));
        CHECK(cublasLtMatmul(lt, desc, &alpha, dA, lA, dB, lB, &beta, dD, lD, dD, lD, &heur.algo,
                             NULL, 0, s));
        CHECK(cudaMemcpyAsync(hc, dD, (size_t)FM * FN * 4, cudaMemcpyDeviceToHost, s));
        CHECK(cudaStreamSynchronize(s));

        /* D_cm(FM, FN) element (i, j) sits at hc[j * FM + i] */
        for (uint32_t j = 0; j < FN; j += 19) {
            for (uint32_t i = 0; i < FM; i += 29) {
                float acc = 0.0f;
                for (uint32_t p = 0; p < FK; p++) {
                    uint8_t ba = pa[(i * FK + p) >> 1];
                    uint8_t bb = pb[(j * FK + p) >> 1];
                    uint8_t na = (p & 1u) ? (ba >> 4) : (ba & 0xfu);
                    uint8_t nb = (p & 1u) ? (bb >> 4) : (bb & 0xfu);
                    acc += decode_e2m1_nib(na) * decode_e2m1_nib(nb);
                }
                REQUIRE(hc[j * FM + i] == acc * expected_scale);
            }
        }
    }

    /* Also verify per-tensor SCALAR_32F device scales for FP8 (CUDA_R_8F_E4M3, llama.cpp fp8.cu) */
    {
        uint8_t *fa = malloc((size_t)FM * FK), *fb = malloc((size_t)FN * FK);
        REQUIRE(fa && fb);
        for (size_t i = 0; i < (size_t)FM * FK; i++)
            fa[i] = encode_e4m3_simple((int)((i * 3) % 5) - 2);
        for (size_t i = 0; i < (size_t)FN * FK; i++)
            fb[i] = encode_e4m3_simple((int)((i * 7) % 5) - 2);
        float sa_f8 = 0.5f, sb_f8 = 0.25f;
        CHECK(cudaMemcpyAsync(dA, fa, (size_t)FM * FK, cudaMemcpyHostToDevice, s));
        CHECK(cudaMemcpyAsync(dB, fb, (size_t)FN * FK, cudaMemcpyHostToDevice, s));
        CHECK(cudaMemcpyAsync(dScaleA, &sa_f8, sizeof(sa_f8), cudaMemcpyHostToDevice, s));
        CHECK(cudaMemcpyAsync(dScaleB, &sb_f8, sizeof(sb_f8), cudaMemcpyHostToDevice, s));

        int32_t sm_f32 = CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
        CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm_f32,
                                             sizeof(sm_f32)));
        CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm_f32,
                                             sizeof(sm_f32)));
        CHECK(cublasLtMatrixLayoutDestroy(lA));
        CHECK(cublasLtMatrixLayoutDestroy(lB));
        CHECK(cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, FK, FM, FK));
        CHECK(cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, FK, FN, FK));

        cublasLtMatmulHeuristicResult_t heur;
        int nheur = 0;
        CHECK(cublasLtMatmulAlgoGetHeuristic(lt, desc, lA, lB, lD, lD, pref, 1, &heur, &nheur));
        REQUIRE(nheur == 1 && heur.state == CUBLAS_STATUS_SUCCESS);

        CHECK(cublasLtMatmul(lt, desc, &alpha, dA, lA, dB, lB, &beta, dD, lD, dD, lD, &heur.algo,
                             NULL, 0, s));
        CHECK(cudaMemcpyAsync(hc, dD, (size_t)FM * FN * 4, cudaMemcpyDeviceToHost, s));
        CHECK(cudaStreamSynchronize(s));

        for (uint32_t j = 0; j < FN; j += 19) {
            for (uint32_t i = 0; i < FM; i += 29) {
                int32_t acc = 0;
                for (uint32_t p = 0; p < FK; p++) {
                    int va = (int)(((i * FK + p) * 3) % 5) - 2;
                    int vb = (int)(((j * FK + p) * 7) % 5) - 2;
                    acc += va * vb;
                }
                REQUIRE(hc[j * FM + i] == (float)acc * sa_f8 * sb_f8);
            }
        }
        free(fa);
        free(fb);
    }

    CHECK(cublasLtMatmulPreferenceDestroy(pref));
    CHECK(cublasLtMatrixLayoutDestroy(lA));
    CHECK(cublasLtMatrixLayoutDestroy(lB));
    CHECK(cublasLtMatrixLayoutDestroy(lD));
    CHECK(cublasLtMatmulDescDestroy(desc));
    CHECK(cublasLtDestroy(lt));
    CHECK(cudaFree(dScaleB));
    CHECK(cudaFree(dScaleA));
    CHECK(cudaFree(dD));
    CHECK(cudaFree(dB));
    CHECK(cudaFree(dA));
    free(hc);
    free(pb);
    free(pa);
    puts("PASS cublasLtMatmul sm_120 MXFP4, NVFP4, and device-scaled FP8 Tensor Core dispatch");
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
    streams_and_memset_test(s);
    registration(s);
    gemm(s);
    tc_sm120_and_cublaslt_test(s);
    vmm_and_fp4_lt_test(s);
    CHECK(cudaStreamDestroy(s));
    CHECK(cudaDeviceSynchronize());
    puts("PASS native CUDA 13 + cuBLAS + cuBLASLt on nvgpu-brokerd");
    return 0;
}
