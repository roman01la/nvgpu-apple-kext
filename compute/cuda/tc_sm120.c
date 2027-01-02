// Blackwell sm_120 5th-Gen Tensor Core GEMM dispatch for libcublas.dylib.
// Backed by precompiled SASS kernels in kernels/nvgpu_tc_sm120.cubin (param_base = 0x380).
#include "kernels/nvgpu_tc_sm120.h"
#include "tinynv.h"
#include <cublas_v2.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern tinynv_device_t tinycudart_device(void);
extern tinynv_stream_t tinycudart_default_stream(void);
extern int tinycudart_trace(void);
extern void tinycudart_count_launch(const char *);
extern void tinycudart_time_launch(const char *, double);
extern double tinycudart_now_ns(void);
extern int tinycudart_capturing_nv(tinynv_stream_t s);
extern int tinycudart_capture_launch(tinynv_kernel_t k, const char *name, unsigned gx, unsigned gy,
                                     unsigned gz, unsigned bx, unsigned by, unsigned bz,
                                     unsigned smem, const void *params, size_t plen);
extern int tinycudart_capture_memset(void *p, int v, size_t n);
extern tinynv_kernel_t tinycublas_gemm_kernel(void);

static tinynv_module_t g_tc_mod;
static int g_tc_mod_tried;

static int tc_sm120_enabled(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("NVGPU_TC_SM120");
        v = (e && *e == '0') ? 0 : 1;
    }
    return v;
}

int nvgpu_cublas_sm_count(void) {
    static int sm = 0;
    if (!sm) {
        tinynv_device_props_t p;
        memset(&p, 0, sizeof(p));
        tinynv_device_t d = tinycudart_device();
        if (d && tinynv_device_props(d, &p) == TINYNV_OK && p.sm_count > 0)
            sm = p.sm_count;
        else
            sm = 48;
    }
    return sm;
}

static tinynv_kernel_t tc_kernel(const char *name) {
    static struct {
        const char *name;
        tinynv_kernel_t k;
    } cache[16];
    if (!g_tc_mod && !g_tc_mod_tried) {
        g_tc_mod_tried = 1;
        tinynv_device_t d = tinycudart_device();
        if (!d || tinynv_module_load(d, nvgpu_tc_sm120_cubin, nvgpu_tc_sm120_cubin_len,
                                     &g_tc_mod) != TINYNV_OK) {
            fprintf(stderr, "[nvgpu-tc] failed to load nvgpu_tc_sm120.cubin: %s\n",
                    tinynv_last_error());
            g_tc_mod = NULL;
        }
    }
    if (!g_tc_mod)
        return NULL;
    for (int i = 0; i < 16; i++) {
        if (cache[i].name && !strcmp(cache[i].name, name))
            return cache[i].k;
        if (!cache[i].name) {
            cache[i].name = name;
            if (tinynv_get_kernel(g_tc_mod, name, &cache[i].k) != TINYNV_OK) {
                fprintf(stderr, "[nvgpu-tc] missing kernel %s\n", name);
                cache[i].k = NULL;
            }
            return cache[i].k;
        }
    }
    return NULL;
}

static tinynv_status_t tc_launch_ex(tinynv_stream_t s, tinynv_kernel_t k, const char *name,
                                    unsigned gx, unsigned gy, unsigned gz, unsigned bx,
                                    unsigned by, const void *params, size_t plen) {
    if (tinycudart_capturing_nv(s))
        return tinycudart_capture_launch(k, name, gx, gy, gz, bx, by, 1, 0, params, plen) == 0
                   ? TINYNV_OK
                   : TINYNV_ERR_LAUNCH;
    return tinynv_launch(s, k, gx, gy, gz, bx, by, 1, 0, params, plen);
}

static tinynv_status_t tc_launch(tinynv_stream_t s, tinynv_kernel_t k, const char *name,
                                 unsigned gx, unsigned gy, unsigned gz, unsigned bx,
                                 const void *params, size_t plen) {
    return tc_launch_ex(s, k, name, gx, gy, gz, bx, 1, params, plen);
}

static tinynv_status_t tc_memset(tinynv_stream_t s, uint64_t dst, int val, size_t n) {
    if (tinycudart_capturing_nv(s))
        return tinycudart_capture_memset((void *)(uintptr_t)dst, val, n) == 0 ? TINYNV_OK
                                                                              : TINYNV_ERR_LAUNCH;
    return tinynv_memset(s, dst, val, n);
}

/* In-place GPU output scaling C[m, n] *= scale (with column-major leading dimension ldc)
 * using tinyblas_gemm_f32 at k=0 (zero A/B reads, pure elementwise C = scale * C on GPU). */
cublasStatus_t nvgpu_cublas_scale_inplace(void *stream, void *C, cudaDataType Ctype, int m, int n,
                                          int ldc, float scale) {
    if (!C || m <= 0 || n <= 0 || ldc < m)
        return CUBLAS_STATUS_INVALID_VALUE;
    int out_dtype = (Ctype == CUDA_R_32F)    ? 0
                  : (Ctype == CUDA_R_16F)    ? 1
                  : (Ctype == CUDA_R_16BF)   ? 2
                                             : -1;
    if (out_dtype < 0)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (scale == 1.0f)
        return CUBLAS_STATUS_SUCCESS;
    tinynv_stream_t st =
        ((uintptr_t)stream > 2) ? (tinynv_stream_t)stream : tinycudart_default_stream();
    if (scale == 0.0f && ldc == m) {
        size_t esz = (out_dtype == 0) ? 4 : 2;
        return tc_memset(st, (uint64_t)(uintptr_t)C, 0, (size_t)m * (size_t)n * esz) == TINYNV_OK
                   ? CUBLAS_STATUS_SUCCESS
                   : CUBLAS_STATUS_EXECUTION_FAILED;
    }
    tinynv_kernel_t sk = tinycublas_gemm_kernel();
    if (!sk)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    struct __attribute__((packed)) {
        uint64_t A, B, C;
        int32_t m, n, k, lda, ldb, ldc;
        float alpha, beta;
        int32_t opA, opB, in, out;
    } sp = {
        .A = 0,
        .B = 0,
        .C = (uint64_t)(uintptr_t)C,
        .m = m,
        .n = n,
        .k = 0,
        .lda = m,
        .ldb = 1,
        .ldc = ldc,
        .alpha = 0.0f,
        .beta = scale,
        .opA = 0,
        .opB = 0,
        .in = 0,
        .out = out_dtype,
    };
    unsigned bx = 16, by = 16;
    unsigned gx = ((unsigned)m + bx - 1u) / bx;
    unsigned gy = ((unsigned)n + by - 1u) / by;
    tinycudart_count_launch("tinyblas_gemm_f32");
    double t0 = tinycudart_now_ns();
    tinynv_status_t rc =
        tc_launch_ex(st, sk, "tinyblas_gemm_f32", gx, gy, 1, bx, by, &sp, sizeof(sp));
    tinycudart_time_launch("tinyblas_gemm_f32", tinycudart_now_ns() - t0);
    return rc == TINYNV_OK ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}

static size_t dtype_elem_bytes(cudaDataType t) {
    switch (t) {
    case CUDA_R_8I:
    case CUDA_R_8F_E4M3:
        return 1;
    case CUDA_R_16F:
    case CUDA_R_16BF:
        return 2;
    case CUDA_R_32F:
    case CUDA_R_32I:
        return 4;
    default:
        return 0;
    }
}

/* Attempt to serve a column-major cuBLAS GEMM via precompiled sm_120 Tensor Core SASS.
 * Column-major TN: C_cm[m,n] = A_cm[k,m]^T @ B_cm[k,n] is byte-identical to
 * row-major NT:    C_rm[n,m] = B_rm[n,k]   @ A_rm[m,k]^T (M_rm=n, N_rm=m, K_rm=k).
 * Returns:
 *   CUBLAS_STATUS_SUCCESS         -> executed
 *   CUBLAS_STATUS_NOT_SUPPORTED   -> shape/layout/type not eligible (caller falls back)
 *   other error                   -> execution failure
 */
cublasStatus_t nvgpu_tc_try_gemm(tinynv_stream_t s, cublasOperation_t opA, cublasOperation_t opB,
                                 int m, int n, int k, float alpha, const void *A,
                                 cudaDataType Atype, int lda, long long sA, const void *B,
                                 cudaDataType Btype, int ldb, long long sB, float beta, void *C,
                                 cudaDataType Ctype, int ldc, long long sC, int batch,
                                 cublasComputeType_t ct) {
    if (!tc_sm120_enabled())
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (opA != CUBLAS_OP_T || opB != CUBLAS_OP_N)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (beta != 0.0f)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (alpha != 1.0f && Ctype != CUDA_R_32F && Ctype != CUDA_R_16F)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (m <= 0 || n <= 0 || k <= 0 || batch <= 0)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if ((m & 127) != 0 || (n & 127) != 0)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (lda != k || ldb != k || ldc != m)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if ((((uintptr_t)A | (uintptr_t)B | (uintptr_t)C) & 15u) != 0)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (Atype != Btype)
        return CUBLAS_STATUS_NOT_SUPPORTED;

    const char *kname = NULL;
    const char *sk_name = NULL;
    unsigned bx = 256;
    int k_align = 32;

    if (Atype == CUDA_R_16F && Ctype == CUDA_R_16F &&
        (ct == CUBLAS_COMPUTE_16F || ct == CUBLAS_COMPUTE_16F_PEDANTIC)) {
        kname = "nvgpu_tc_f16_f16_nt";
        bx = 128;
        k_align = 32;
    } else if (Atype == CUDA_R_16F && Ctype == CUDA_R_32F &&
               (ct == CUBLAS_COMPUTE_32F || ct == CUBLAS_COMPUTE_32F_PEDANTIC)) {
        kname = "nvgpu_tc_f16_f32_nt";
        sk_name = "nvgpu_tc_streamk_f16_f32_nt";
        bx = 256;
        k_align = 32;
    } else if (Atype == CUDA_R_16BF && Ctype == CUDA_R_32F &&
               (ct == CUBLAS_COMPUTE_32F || ct == CUBLAS_COMPUTE_32F_PEDANTIC)) {
        kname = "nvgpu_tc_bf16_f32_nt";
        sk_name = "nvgpu_tc_streamk_bf16_f32_nt";
        bx = 256;
        k_align = 32;
    } else if (Atype == CUDA_R_32F && Ctype == CUDA_R_32F && ct == CUBLAS_COMPUTE_32F_FAST_TF32) {
        kname = "nvgpu_tc_tf32_f32_nt";
        bx = 256;
        k_align = 16;
    } else if (Atype == CUDA_R_8F_E4M3 && Ctype == CUDA_R_16F &&
               (ct == CUBLAS_COMPUTE_16F || ct == CUBLAS_COMPUTE_16F_PEDANTIC ||
                ct == CUBLAS_COMPUTE_32F || ct == CUBLAS_COMPUTE_32F_PEDANTIC)) {
        kname = "nvgpu_tc_fp8_e4m3_f16_nt";
        bx = 128;
        k_align = 64;
    } else if (Atype == CUDA_R_8F_E4M3 && Ctype == CUDA_R_32F &&
               (ct == CUBLAS_COMPUTE_32F || ct == CUBLAS_COMPUTE_32F_PEDANTIC)) {
        kname = "nvgpu_tc_fp8_e4m3_f32_nt";
        sk_name = "nvgpu_tc_streamk_fp8_f32_nt";
        bx = 256;
        k_align = 64;
    } else if (Atype == CUDA_R_8I && Ctype == CUDA_R_32I &&
               (ct == CUBLAS_COMPUTE_32I || ct == CUBLAS_COMPUTE_32I_PEDANTIC)) {
        kname = "nvgpu_tc_i8_i32_nt";
        bx = 256;
        k_align = 64;
    } else {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    if ((k % k_align) != 0)
        return CUBLAS_STATUS_NOT_SUPPORTED;

    size_t in_esz = dtype_elem_bytes(Atype);
    size_t out_esz = dtype_elem_bytes(Ctype);
    if (!in_esz || !out_esz)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (batch > 1 && ((((size_t)sA * in_esz) & 15u) != 0 || (((size_t)sB * in_esz) & 15u) != 0 ||
                      (((size_t)sC * out_esz) & 15u) != 0))
        return CUBLAS_STATUS_NOT_SUPPORTED;

    tinynv_stream_t st = s ? s : tinycudart_default_stream();
    int sm_count = nvgpu_cublas_sm_count();
    unsigned tiles_m = (unsigned)(n / 128); /* M_rm = n */
    unsigned tiles_n = (unsigned)(m / 128); /* N_rm = m */
    unsigned total_tiles = tiles_m * tiles_n;
    bool use_streamk = (sk_name != NULL && total_tiles < (unsigned)sm_count &&
                        (unsigned)(k / k_align) >= 8u);

    const char *chosen = use_streamk ? sk_name : kname;
    tinynv_kernel_t kern = tc_kernel(chosen);
    if (!kern)
        return CUBLAS_STATUS_NOT_SUPPORTED;

    for (int b0 = 0; b0 < batch; b0++) {
        uint64_t a_ptr = (uint64_t)((const char *)B + (long long)b0 * sB * (long long)in_esz);
        uint64_t b_ptr = (uint64_t)((const char *)A + (long long)b0 * sA * (long long)in_esz);
        uint64_t c_ptr = (uint64_t)((char *)C + (long long)b0 * sC * (long long)out_esz);

        if (tinycudart_trace())
            fprintf(stderr, "[trace] launch %s (m=%d n=%d k=%d sm=%d batch=%d/%d)\n", chosen, m, n,
                    k, sm_count, b0 + 1, batch);
        tinycudart_count_launch(chosen);
        double t0 = tinycudart_now_ns();
        tinynv_status_t rc;
        if (use_streamk) {
            if (tc_memset(st, c_ptr, 0, (size_t)m * (size_t)n * out_esz) != TINYNV_OK)
                return CUBLAS_STATUS_EXECUTION_FAILED;
            unsigned p_ctas = (unsigned)sm_count;
            unsigned total_iters = total_tiles * (unsigned)(k / k_align);
            if (p_ctas > total_iters)
                p_ctas = total_iters;
            nvgpu_tc_streamk_params_t p = {
                .A = a_ptr,
                .B = b_ptr,
                .C = c_ptr,
                .M = (uint32_t)n,
                .N = (uint32_t)m,
                .K = (uint32_t)k,
                .P_ctas = p_ctas,
            };
            rc = tc_launch(st, kern, chosen, p_ctas, 1, 1, 256, &p, sizeof(p));
        } else {
            nvgpu_tc_gemm_params_t p = {
                .A = a_ptr,
                .B = b_ptr,
                .C = c_ptr,
                .M = (uint32_t)n,
                .N = (uint32_t)m,
                .K = (uint32_t)k,
            };
            rc = tc_launch(st, kern, chosen, tiles_n, tiles_m, 1, bx, &p, sizeof(p));
        }
        tinycudart_time_launch(chosen, tinycudart_now_ns() - t0);
        if (rc != TINYNV_OK)
            return CUBLAS_STATUS_EXECUTION_FAILED;
        if (alpha != 1.0f) {
            cublasStatus_t sc =
                nvgpu_cublas_scale_inplace(st, (void *)(uintptr_t)c_ptr, Ctype, m, n, ldc, alpha);
            if (sc != CUBLAS_STATUS_SUCCESS)
                return sc;
        }
    }
    return CUBLAS_STATUS_SUCCESS;
}

/* Direct entry point for 5th-Gen Blackwell OMMA.SF block-scaled FP4 GEMMs:
 *   row-major C[M, N] (f32) = A[M, K] (e2m1 packed) @ B[N, K]^T (e2m1 packed)
 *   nvfp4 == 0 -> MXFP4 (E8M0 scale words, e.g. 0x7F7F7F7F for 1.0)
 *   nvfp4 != 0 -> NVFP4 (UE4M3x4 scale words, e.g. 0x38383838 for 1.0) */
cublasStatus_t nvgpu_cublas_fp4_gemm_nt(void *stream, int nvfp4, uint32_t M, uint32_t N,
                                        uint32_t K, const void *A, const void *B, float *C,
                                        uint32_t sf_a, uint32_t sf_b) {
    if (!A || !B || !C || M == 0 || N == 0 || K == 0 || (M & 127u) || (N & 127u) || (K & 127u))
        return CUBLAS_STATUS_INVALID_VALUE;
    const char *kname = nvfp4 ? "nvgpu_tc_nvfp4_f32_nt" : "nvgpu_tc_mxfp4_f32_nt";
    tinynv_kernel_t kern = tc_kernel(kname);
    if (!kern)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    tinynv_stream_t st = ((uintptr_t)stream > 2) ? (tinynv_stream_t)stream : tinycudart_default_stream();
    nvgpu_tc_fp4_params_t p = {
        .A = (uint64_t)(uintptr_t)A,
        .B = (uint64_t)(uintptr_t)B,
        .C = (uint64_t)(uintptr_t)C,
        .M = M,
        .N = N,
        .K = K,
        .sf_a = sf_a,
        .sf_b = sf_b,
    };
    tinycudart_count_launch(kname);
    double t0 = tinycudart_now_ns();
    tinynv_status_t rc = tc_launch(st, kern, kname, N / 128u, M / 128u, 1, 256, &p, sizeof(p));
    tinycudart_time_launch(kname, tinycudart_now_ns() - t0);
    return rc == TINYNV_OK ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}
