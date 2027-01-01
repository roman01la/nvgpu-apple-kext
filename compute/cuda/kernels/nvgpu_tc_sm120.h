#ifndef NVGPU_TC_SM120_H
#define NVGPU_TC_SM120_H
#include <stdint.h>

/* Precompiled Blackwell sm_120 5th-Gen Tensor Core SASS kernels (param_base = 0x380).
 * Standard NT layout: C[M, N] = A[M, K] @ B[N, K]^T (row-major). */

typedef struct __attribute__((packed)) {
    uint64_t A;
    uint64_t B;
    uint64_t C;
    uint32_t M;
    uint32_t N;
    uint32_t K;
} nvgpu_tc_gemm_params_t;

typedef struct __attribute__((packed)) {
    uint64_t A;
    uint64_t B;
    uint64_t C;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t sf_a;
    uint32_t sf_b;
} nvgpu_tc_fp4_params_t;

typedef struct __attribute__((packed)) {
    uint64_t A;
    uint64_t B;
    uint64_t C;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t P_ctas;
} nvgpu_tc_streamk_params_t;

/* Kernel catalog (block_x, tile_m, tile_n, tile_k, gprs, smem_bytes): */
/*   nvgpu_tc_f16_f16_nt           : block=(128,1,1) tile=(128,128,32) gprs=115 smem=16384 barriers=1 */
/*   nvgpu_tc_fp8_e4m3_f16_nt      : block=(128,1,1) tile=(128,128,64) gprs=115 smem=16384 barriers=1 */
/*   nvgpu_tc_fp8_e4m3_f32_nt      : block=(256,1,1) tile=(128,128,64) gprs=107 smem=32768 barriers=1 */
/*   nvgpu_tc_f16_f32_nt           : block=(256,1,1) tile=(128,128,32) gprs=123 smem=32768 barriers=1 */
/*   nvgpu_tc_bf16_f32_nt          : block=(256,1,1) tile=(128,128,32) gprs=123 smem=32768 barriers=1 */
/*   nvgpu_tc_tf32_f32_nt          : block=(256,1,1) tile=(128,128,16) gprs=123 smem=32768 barriers=1 */
/*   nvgpu_tc_i8_i32_nt            : block=(256,1,1) tile=(128,128,64) gprs=123 smem=32768 barriers=1 */
/*   nvgpu_tc_mxfp4_f32_nt         : block=(256,1,1) tile=(128,128,128) gprs=121 smem=32832 barriers=1 */
/*   nvgpu_tc_nvfp4_f32_nt         : block=(256,1,1) tile=(128,128,128) gprs=121 smem=32832 barriers=1 */
/*   nvgpu_tc_streamk_f16_f32_nt   : block=(256,1,1) tile=(128,128,32) gprs=111 smem=32768 barriers=1 */
/*   nvgpu_tc_streamk_bf16_f32_nt  : block=(256,1,1) tile=(128,128,32) gprs=111 smem=32768 barriers=1 */
/*   nvgpu_tc_streamk_fp8_f32_nt   : block=(256,1,1) tile=(128,128,64) gprs=111 smem=32768 barriers=1 */

extern unsigned char nvgpu_tc_sm120_cubin[];
extern unsigned int nvgpu_tc_sm120_cubin_len;

#endif /* NVGPU_TC_SM120_H */
