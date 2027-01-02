// Native Apple Silicon libcublasLt.dylib backed by libcublas.dylib + nvgpu_tc_sm120.cubin.
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct tinynv_stream;
typedef struct tinynv_stream *tinynv_stream_t;

extern cublasStatus_t nvgpu_tc_try_gemm(tinynv_stream_t s, cublasOperation_t opA,
                                        cublasOperation_t opB, int m, int n, int k, float alpha,
                                        const void *A, cudaDataType Atype, int lda, long long sA,
                                        const void *B, cudaDataType Btype, int ldb, long long sB,
                                        float beta, void *C, cudaDataType Ctype, int ldc,
                                        long long sC, int batch, cublasComputeType_t ct);
extern cublasStatus_t nvgpu_cublas_fp4_gemm_nt(void *stream, int nvfp4, uint32_t M, uint32_t N,
                                               uint32_t K, const void *A, const void *B, float *C,
                                               uint32_t sf_a, uint32_t sf_b);
extern cublasStatus_t nvgpu_cublas_scale_inplace(void *stream, void *C, cudaDataType Ctype, int m,
                                                 int n, int ldc, float scale);

struct cublasLtContext {
    cublasHandle_t blas;
};

typedef struct {
    cudaDataType_t type;
    int32_t order;
    uint64_t rows;
    uint64_t cols;
    int64_t ld;
    int32_t batch_count;
    int64_t strided_batch_offset;
    uint32_t batch_mode;
} LayoutDesc;

typedef struct {
    cublasComputeType_t compute_type;
    cudaDataType_t scale_type;
    int32_t pointer_mode;
    cublasOperation_t trans_a;
    cublasOperation_t trans_b;
    cublasOperation_t trans_c;
    uint32_t epilogue;
    int32_t sm_count_target;
    int8_t fast_accum;
    const void *a_scale_ptr;
    const void *b_scale_ptr;
    const void *c_scale_ptr;
    const void *d_scale_ptr;
    void *d_out_scale_ptr;
    int32_t a_scale_mode;
    int32_t b_scale_mode;
    int32_t c_scale_mode;
    int32_t d_scale_mode;
    int32_t d_out_scale_mode;
} MatmulDesc;

typedef struct {
    uint32_t search_mode;
    uint64_t max_workspace_bytes;
    uint32_t reduction_mask;
    uint32_t min_align_a, min_align_b, min_align_c, min_align_d;
    float max_waves_count;
    uint64_t impl_mask;
} PrefDesc;

typedef struct {
    int32_t id;
    uint32_t tile_id;
    int32_t splitk_num;
    uint32_t reduction_scheme;
    uint32_t cta_swizzling;
    uint32_t custom_option;
    uint32_t stages_id;
    uint16_t inner_shape_id;
    uint16_t cluster_shape_id;
    cublasComputeType_t compute_type;
    cudaDataType_t scale_type;
    cudaDataType_t a_type, b_type, c_type, d_type;
} AlgoDesc;

_Static_assert(sizeof(LayoutDesc) <= sizeof(cublasLtMatrixLayoutOpaque_t), "LayoutDesc overflow");
_Static_assert(sizeof(MatmulDesc) <= sizeof(cublasLtMatmulDescOpaque_t), "MatmulDesc overflow");
_Static_assert(sizeof(PrefDesc) <= sizeof(cublasLtMatmulPreferenceOpaque_t), "PrefDesc overflow");
_Static_assert(sizeof(AlgoDesc) <= sizeof(cublasLtMatmulAlgo_t), "AlgoDesc overflow");

static size_t elem_size_bytes(cudaDataType_t t) {
    switch (t) {
    case CUDA_R_8I:
    case CUDA_R_8U:
    case CUDA_R_8F_E4M3:
    case CUDA_R_8F_E5M2:
        return 1;
    case CUDA_R_16F:
    case CUDA_R_16BF:
        return 2;
    case CUDA_R_32F:
    case CUDA_R_32I:
    case CUDA_R_32U:
        return 4;
    case CUDA_R_64F:
        return 8;
    default:
        return 0;
    }
}

static cublasStatus_t read_attr(const void *src, size_t len, void *buf, size_t sizeInBytes,
                                size_t *sizeWritten) {
    if (sizeInBytes == 0) {
        if (!sizeWritten)
            return CUBLAS_STATUS_INVALID_VALUE;
        *sizeWritten = len;
        return CUBLAS_STATUS_SUCCESS;
    }
    if (!buf || sizeInBytes < len)
        return CUBLAS_STATUS_INVALID_VALUE;
    memcpy(buf, src, len);
    if (sizeWritten)
        *sizeWritten = len;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t write_attr(void *dst, size_t len, const void *buf, size_t sizeInBytes) {
    if (!buf || sizeInBytes != len)
        return CUBLAS_STATUS_INVALID_VALUE;
    memcpy(dst, buf, len);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtCreate(cublasLtHandle_t *lightHandle) {
    if (!lightHandle)
        return CUBLAS_STATUS_INVALID_VALUE;
    struct cublasLtContext *ctx = calloc(1, sizeof(*ctx));
    if (!ctx)
        return CUBLAS_STATUS_ALLOC_FAILED;
    cublasStatus_t st = cublasCreate(&ctx->blas);
    if (st != CUBLAS_STATUS_SUCCESS) {
        free(ctx);
        return st;
    }
    *lightHandle = ctx;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtDestroy(cublasLtHandle_t lightHandle) {
    if (!lightHandle)
        return CUBLAS_STATUS_SUCCESS;
    if (lightHandle->blas)
        cublasDestroy(lightHandle->blas);
    free(lightHandle);
    return CUBLAS_STATUS_SUCCESS;
}

const char *cublasLtGetStatusName(cublasStatus_t status) {
    return cublasGetStatusString(status);
}

const char *cublasLtGetStatusString(cublasStatus_t status) {
    return cublasGetStatusString(status);
}

size_t cublasLtGetVersion(void) {
    return 130000;
}

size_t cublasLtGetCudartVersion(void) {
    return 13000;
}

cublasStatus_t cublasLtGetProperty(libraryPropertyType type, int *value) {
    if (!value)
        return CUBLAS_STATUS_INVALID_VALUE;
    switch (type) {
    case MAJOR_VERSION:
        *value = 13;
        return CUBLAS_STATUS_SUCCESS;
    case MINOR_VERSION:
        *value = 0;
        return CUBLAS_STATUS_SUCCESS;
    case PATCH_LEVEL:
        *value = 0;
        return CUBLAS_STATUS_SUCCESS;
    default:
        return CUBLAS_STATUS_INVALID_VALUE;
    }
}

static size_t g_cache_cap = 32768;
cublasStatus_t cublasLtHeuristicsCacheGetCapacity(size_t *capacity) {
    if (!capacity)
        return CUBLAS_STATUS_INVALID_VALUE;
    *capacity = g_cache_cap;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtHeuristicsCacheSetCapacity(size_t capacity) {
    g_cache_cap = capacity;
    return CUBLAS_STATUS_SUCCESS;
}
unsigned cublasLtDisableCpuInstructionsSetMask(unsigned mask) {
    static unsigned prev = 0;
    unsigned old = prev;
    prev = mask;
    return old;
}

/* --- Matrix Layout Descriptor --- */
cublasStatus_t cublasLtMatrixLayoutInit_internal(cublasLtMatrixLayout_t matLayout, size_t size,
                                                 cudaDataType type, uint64_t rows, uint64_t cols,
                                                 int64_t ld) {
    if (!matLayout || size < sizeof(LayoutDesc))
        return CUBLAS_STATUS_INVALID_VALUE;
    memset(matLayout, 0, size);
    LayoutDesc *d = (LayoutDesc *)matLayout;
    d->type = type;
    d->order = CUBLASLT_ORDER_COL;
    d->rows = rows;
    d->cols = cols;
    d->ld = ld;
    d->batch_count = 1;
    d->strided_batch_offset = 0;
    d->batch_mode = CUBLASLT_BATCH_MODE_STRIDED;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t *matLayout, cudaDataType type,
                                          uint64_t rows, uint64_t cols, int64_t ld) {
    if (!matLayout)
        return CUBLAS_STATUS_INVALID_VALUE;
    cublasLtMatrixLayout_t p = calloc(1, sizeof(*p));
    if (!p)
        return CUBLAS_STATUS_ALLOC_FAILED;
    cublasStatus_t st = cublasLtMatrixLayoutInit_internal(p, sizeof(*p), type, rows, cols, ld);
    if (st != CUBLAS_STATUS_SUCCESS) {
        free(p);
        return st;
    }
    *matLayout = p;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t matLayout) {
    free(matLayout);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t matLayout,
                                                cublasLtMatrixLayoutAttribute_t attr,
                                                const void *buf, size_t sizeInBytes) {
    if (!matLayout)
        return CUBLAS_STATUS_INVALID_VALUE;
    LayoutDesc *d = (LayoutDesc *)matLayout;
    switch (attr) {
    case CUBLASLT_MATRIX_LAYOUT_TYPE:
        return write_attr(&d->type, sizeof(d->type), buf, sizeInBytes);
    case CUBLASLT_MATRIX_LAYOUT_ORDER:
        return write_attr(&d->order, sizeof(d->order), buf, sizeInBytes);
    case CUBLASLT_MATRIX_LAYOUT_ROWS:
        return write_attr(&d->rows, sizeof(d->rows), buf, sizeInBytes);
    case CUBLASLT_MATRIX_LAYOUT_COLS:
        return write_attr(&d->cols, sizeof(d->cols), buf, sizeInBytes);
    case CUBLASLT_MATRIX_LAYOUT_LD:
        return write_attr(&d->ld, sizeof(d->ld), buf, sizeInBytes);
    case CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT:
        return write_attr(&d->batch_count, sizeof(d->batch_count), buf, sizeInBytes);
    case CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET:
        return write_attr(&d->strided_batch_offset, sizeof(d->strided_batch_offset), buf,
                          sizeInBytes);
    case CUBLASLT_MATRIX_LAYOUT_BATCH_MODE:
        return write_attr(&d->batch_mode, sizeof(d->batch_mode), buf, sizeInBytes);
    default:
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
}

cublasStatus_t cublasLtMatrixLayoutGetAttribute(cublasLtMatrixLayout_t matLayout,
                                                cublasLtMatrixLayoutAttribute_t attr, void *buf,
                                                size_t sizeInBytes, size_t *sizeWritten) {
    if (!matLayout)
        return CUBLAS_STATUS_INVALID_VALUE;
    const LayoutDesc *d = (const LayoutDesc *)matLayout;
    switch (attr) {
    case CUBLASLT_MATRIX_LAYOUT_TYPE:
        return read_attr(&d->type, sizeof(d->type), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATRIX_LAYOUT_ORDER:
        return read_attr(&d->order, sizeof(d->order), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATRIX_LAYOUT_ROWS:
        return read_attr(&d->rows, sizeof(d->rows), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATRIX_LAYOUT_COLS:
        return read_attr(&d->cols, sizeof(d->cols), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATRIX_LAYOUT_LD:
        return read_attr(&d->ld, sizeof(d->ld), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT:
        return read_attr(&d->batch_count, sizeof(d->batch_count), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET:
        return read_attr(&d->strided_batch_offset, sizeof(d->strided_batch_offset), buf,
                         sizeInBytes, sizeWritten);
    case CUBLASLT_MATRIX_LAYOUT_BATCH_MODE:
        return read_attr(&d->batch_mode, sizeof(d->batch_mode), buf, sizeInBytes, sizeWritten);
    default:
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
}

/* --- Matmul Operation Descriptor --- */
cublasStatus_t cublasLtMatmulDescInit_internal(cublasLtMatmulDesc_t matmulDesc, size_t size,
                                               cublasComputeType_t computeType,
                                               cudaDataType_t scaleType) {
    if (!matmulDesc || size < sizeof(MatmulDesc))
        return CUBLAS_STATUS_INVALID_VALUE;
    memset(matmulDesc, 0, size);
    MatmulDesc *d = (MatmulDesc *)matmulDesc;
    d->compute_type = computeType;
    d->scale_type = scaleType;
    d->pointer_mode = CUBLASLT_POINTER_MODE_HOST;
    d->trans_a = CUBLAS_OP_N;
    d->trans_b = CUBLAS_OP_N;
    d->trans_c = CUBLAS_OP_N;
    d->epilogue = CUBLASLT_EPILOGUE_DEFAULT;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t *matmulDesc,
                                        cublasComputeType_t computeType,
                                        cudaDataType_t scaleType) {
    if (!matmulDesc)
        return CUBLAS_STATUS_INVALID_VALUE;
    cublasLtMatmulDesc_t p = calloc(1, sizeof(*p));
    if (!p)
        return CUBLAS_STATUS_ALLOC_FAILED;
    cublasStatus_t st =
        cublasLtMatmulDescInit_internal(p, sizeof(*p), computeType, scaleType);
    if (st != CUBLAS_STATUS_SUCCESS) {
        free(p);
        return st;
    }
    *matmulDesc = p;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t matmulDesc) {
    free(matmulDesc);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t matmulDesc,
                                              cublasLtMatmulDescAttributes_t attr, const void *buf,
                                              size_t sizeInBytes) {
    if (!matmulDesc)
        return CUBLAS_STATUS_INVALID_VALUE;
    MatmulDesc *d = (MatmulDesc *)matmulDesc;
    switch (attr) {
    case CUBLASLT_MATMUL_DESC_COMPUTE_TYPE:
        return write_attr(&d->compute_type, sizeof(d->compute_type), buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_SCALE_TYPE:
        return write_attr(&d->scale_type, sizeof(d->scale_type), buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_POINTER_MODE:
        return write_attr(&d->pointer_mode, sizeof(d->pointer_mode), buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_TRANSA:
        return write_attr(&d->trans_a, sizeof(d->trans_a), buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_TRANSB:
        return write_attr(&d->trans_b, sizeof(d->trans_b), buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_TRANSC:
        return write_attr(&d->trans_c, sizeof(d->trans_c), buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_EPILOGUE:
        return write_attr(&d->epilogue, sizeof(d->epilogue), buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET:
        return write_attr(&d->sm_count_target, sizeof(d->sm_count_target), buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_FAST_ACCUM:
        return write_attr(&d->fast_accum, sizeof(d->fast_accum), buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_A_SCALE_POINTER:
        return write_attr(&d->a_scale_ptr, sizeof(d->a_scale_ptr), buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_B_SCALE_POINTER:
        return write_attr(&d->b_scale_ptr, sizeof(d->b_scale_ptr), buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_C_SCALE_POINTER:
        return write_attr(&d->c_scale_ptr, sizeof(d->c_scale_ptr), buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_D_SCALE_POINTER:
        return write_attr(&d->d_scale_ptr, sizeof(d->d_scale_ptr), buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER:
        return write_attr(&d->d_out_scale_ptr, sizeof(d->d_out_scale_ptr), buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_A_SCALE_MODE:
        return write_attr(&d->a_scale_mode, sizeof(d->a_scale_mode), buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_B_SCALE_MODE:
        return write_attr(&d->b_scale_mode, sizeof(d->b_scale_mode), buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_C_SCALE_MODE:
        return write_attr(&d->c_scale_mode, sizeof(d->c_scale_mode), buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_D_SCALE_MODE:
        return write_attr(&d->d_scale_mode, sizeof(d->d_scale_mode), buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_D_OUT_SCALE_MODE:
        return write_attr(&d->d_out_scale_mode, sizeof(d->d_out_scale_mode), buf, sizeInBytes);
    default:
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
}

cublasStatus_t cublasLtMatmulDescGetAttribute(cublasLtMatmulDesc_t matmulDesc,
                                              cublasLtMatmulDescAttributes_t attr, void *buf,
                                              size_t sizeInBytes, size_t *sizeWritten) {
    if (!matmulDesc)
        return CUBLAS_STATUS_INVALID_VALUE;
    const MatmulDesc *d = (const MatmulDesc *)matmulDesc;
    switch (attr) {
    case CUBLASLT_MATMUL_DESC_COMPUTE_TYPE:
        return read_attr(&d->compute_type, sizeof(d->compute_type), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_SCALE_TYPE:
        return read_attr(&d->scale_type, sizeof(d->scale_type), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_POINTER_MODE:
        return read_attr(&d->pointer_mode, sizeof(d->pointer_mode), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_TRANSA:
        return read_attr(&d->trans_a, sizeof(d->trans_a), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_TRANSB:
        return read_attr(&d->trans_b, sizeof(d->trans_b), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_TRANSC:
        return read_attr(&d->trans_c, sizeof(d->trans_c), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_EPILOGUE:
        return read_attr(&d->epilogue, sizeof(d->epilogue), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET:
        return read_attr(&d->sm_count_target, sizeof(d->sm_count_target), buf, sizeInBytes,
                         sizeWritten);
    case CUBLASLT_MATMUL_DESC_FAST_ACCUM:
        return read_attr(&d->fast_accum, sizeof(d->fast_accum), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_A_SCALE_POINTER:
        return read_attr(&d->a_scale_ptr, sizeof(d->a_scale_ptr), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_B_SCALE_POINTER:
        return read_attr(&d->b_scale_ptr, sizeof(d->b_scale_ptr), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_C_SCALE_POINTER:
        return read_attr(&d->c_scale_ptr, sizeof(d->c_scale_ptr), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_D_SCALE_POINTER:
        return read_attr(&d->d_scale_ptr, sizeof(d->d_scale_ptr), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER:
        return read_attr(&d->d_out_scale_ptr, sizeof(d->d_out_scale_ptr), buf, sizeInBytes,
                         sizeWritten);
    case CUBLASLT_MATMUL_DESC_A_SCALE_MODE:
        return read_attr(&d->a_scale_mode, sizeof(d->a_scale_mode), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_B_SCALE_MODE:
        return read_attr(&d->b_scale_mode, sizeof(d->b_scale_mode), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_C_SCALE_MODE:
        return read_attr(&d->c_scale_mode, sizeof(d->c_scale_mode), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_D_SCALE_MODE:
        return read_attr(&d->d_scale_mode, sizeof(d->d_scale_mode), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_D_OUT_SCALE_MODE:
        return read_attr(&d->d_out_scale_mode, sizeof(d->d_out_scale_mode), buf, sizeInBytes,
                         sizeWritten);
    default:
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
}

/* --- Matmul Preference Descriptor --- */
cublasStatus_t cublasLtMatmulPreferenceInit_internal(cublasLtMatmulPreference_t pref, size_t size) {
    if (!pref || size < sizeof(PrefDesc))
        return CUBLAS_STATUS_INVALID_VALUE;
    memset(pref, 0, size);
    PrefDesc *p = (PrefDesc *)pref;
    p->search_mode = CUBLASLT_SEARCH_BEST_FIT;
    p->reduction_mask = CUBLASLT_REDUCTION_SCHEME_MASK;
    p->min_align_a = p->min_align_b = p->min_align_c = p->min_align_d = 16;
    p->impl_mask = ~0ULL;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t *pref) {
    if (!pref)
        return CUBLAS_STATUS_INVALID_VALUE;
    cublasLtMatmulPreference_t p = calloc(1, sizeof(*p));
    if (!p)
        return CUBLAS_STATUS_ALLOC_FAILED;
    cublasLtMatmulPreferenceInit_internal(p, sizeof(*p));
    *pref = p;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t pref) {
    free(pref);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t pref,
                                                    cublasLtMatmulPreferenceAttributes_t attr,
                                                    const void *buf, size_t sizeInBytes) {
    if (!pref)
        return CUBLAS_STATUS_INVALID_VALUE;
    PrefDesc *p = (PrefDesc *)pref;
    switch (attr) {
    case CUBLASLT_MATMUL_PREF_SEARCH_MODE:
        return write_attr(&p->search_mode, sizeof(p->search_mode), buf, sizeInBytes);
    case CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES:
        return write_attr(&p->max_workspace_bytes, sizeof(p->max_workspace_bytes), buf,
                          sizeInBytes);
    case CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK:
        return write_attr(&p->reduction_mask, sizeof(p->reduction_mask), buf, sizeInBytes);
    case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES:
        return write_attr(&p->min_align_a, sizeof(p->min_align_a), buf, sizeInBytes);
    case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES:
        return write_attr(&p->min_align_b, sizeof(p->min_align_b), buf, sizeInBytes);
    case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES:
        return write_attr(&p->min_align_c, sizeof(p->min_align_c), buf, sizeInBytes);
    case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES:
        return write_attr(&p->min_align_d, sizeof(p->min_align_d), buf, sizeInBytes);
    case CUBLASLT_MATMUL_PREF_MAX_WAVES_COUNT:
        return write_attr(&p->max_waves_count, sizeof(p->max_waves_count), buf, sizeInBytes);
    case CUBLASLT_MATMUL_PREF_IMPL_MASK:
        return write_attr(&p->impl_mask, sizeof(p->impl_mask), buf, sizeInBytes);
    default:
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
}

cublasStatus_t cublasLtMatmulPreferenceGetAttribute(cublasLtMatmulPreference_t pref,
                                                    cublasLtMatmulPreferenceAttributes_t attr,
                                                    void *buf, size_t sizeInBytes,
                                                    size_t *sizeWritten) {
    if (!pref)
        return CUBLAS_STATUS_INVALID_VALUE;
    const PrefDesc *p = (const PrefDesc *)pref;
    switch (attr) {
    case CUBLASLT_MATMUL_PREF_SEARCH_MODE:
        return read_attr(&p->search_mode, sizeof(p->search_mode), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES:
        return read_attr(&p->max_workspace_bytes, sizeof(p->max_workspace_bytes), buf, sizeInBytes,
                         sizeWritten);
    case CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK:
        return read_attr(&p->reduction_mask, sizeof(p->reduction_mask), buf, sizeInBytes,
                         sizeWritten);
    case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES:
        return read_attr(&p->min_align_a, sizeof(p->min_align_a), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES:
        return read_attr(&p->min_align_b, sizeof(p->min_align_b), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES:
        return read_attr(&p->min_align_c, sizeof(p->min_align_c), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES:
        return read_attr(&p->min_align_d, sizeof(p->min_align_d), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_PREF_MAX_WAVES_COUNT:
        return read_attr(&p->max_waves_count, sizeof(p->max_waves_count), buf, sizeInBytes,
                         sizeWritten);
    case CUBLASLT_MATMUL_PREF_IMPL_MASK:
        return read_attr(&p->impl_mask, sizeof(p->impl_mask), buf, sizeInBytes, sizeWritten);
    default:
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
}

/* --- Algorithms & Heuristics --- */
static int lt_supported_types(cublasComputeType_t ct, cudaDataType_t at, cudaDataType_t bt,
                              cudaDataType_t dt) {
    if (at != bt)
        return 0;
    if (at == CUDA_R_32F && dt == CUDA_R_32F)
        return 1;
    if (at == CUDA_R_16F && (dt == CUDA_R_16F || dt == CUDA_R_32F))
        return 1;
    if (at == CUDA_R_16BF && (dt == CUDA_R_16BF || dt == CUDA_R_32F))
        return 1;
    if (at == CUDA_R_8F_E4M3 && (dt == CUDA_R_16F || dt == CUDA_R_32F))
        return 1;
    if (at == CUDA_R_4F_E2M1 && dt == CUDA_R_32F &&
        (ct == CUBLAS_COMPUTE_32F || ct == CUBLAS_COMPUTE_32F_PEDANTIC))
        return 1;
    if (at == CUDA_R_8I && dt == CUDA_R_32I &&
        (ct == CUBLAS_COMPUTE_32I || ct == CUBLAS_COMPUTE_32I_PEDANTIC))
        return 1;
    return 0;
}

cublasStatus_t cublasLtMatmulAlgoGetIds(cublasLtHandle_t lightHandle,
                                        cublasComputeType_t computeType, cudaDataType_t scaleType,
                                        cudaDataType_t Atype, cudaDataType_t Btype,
                                        cudaDataType_t Ctype, cudaDataType_t Dtype,
                                        int requestedAlgoCount, int algoIdsArray[],
                                        int *returnAlgoCount) {
    (void)lightHandle;
    (void)scaleType;
    (void)Ctype;
    if (requestedAlgoCount <= 0 || !algoIdsArray || !returnAlgoCount)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (!lt_supported_types(computeType, Atype, Btype, Dtype)) {
        *returnAlgoCount = 0;
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    algoIdsArray[0] = 0;
    *returnAlgoCount = 1;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulAlgoInit(cublasLtHandle_t lightHandle,
                                      cublasComputeType_t computeType, cudaDataType_t scaleType,
                                      cudaDataType_t Atype, cudaDataType_t Btype,
                                      cudaDataType_t Ctype, cudaDataType_t Dtype, int algoId,
                                      cublasLtMatmulAlgo_t *algo) {
    (void)lightHandle;
    if (!algo || algoId != 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (!lt_supported_types(computeType, Atype, Btype, Dtype))
        return CUBLAS_STATUS_NOT_SUPPORTED;
    memset(algo, 0, sizeof(*algo));
    AlgoDesc *a = (AlgoDesc *)algo;
    a->id = 0;
    a->tile_id = CUBLASLT_MATMUL_TILE_128x128;
    a->splitk_num = 1;
    a->compute_type = computeType;
    a->scale_type = scaleType;
    a->a_type = Atype;
    a->b_type = Btype;
    a->c_type = Ctype;
    a->d_type = Dtype;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasOperation_t flip_op(cublasOperation_t op) {
    return op == CUBLAS_OP_N ? CUBLAS_OP_T : CUBLAS_OP_N;
}

cublasStatus_t cublasLtMatmulAlgoCheck(cublasLtHandle_t lightHandle,
                                       cublasLtMatmulDesc_t operationDesc,
                                       cublasLtMatrixLayout_t Adesc, cublasLtMatrixLayout_t Bdesc,
                                       cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc,
                                       const cublasLtMatmulAlgo_t *algo,
                                       cublasLtMatmulHeuristicResult_t *result) {
    (void)lightHandle;
    (void)Cdesc;
    if (!operationDesc || !Adesc || !Bdesc || !Ddesc || !algo || !result)
        return CUBLAS_STATUS_INVALID_VALUE;
    const MatmulDesc *op = (const MatmulDesc *)operationDesc;
    const LayoutDesc *la = (const LayoutDesc *)Adesc;
    const LayoutDesc *lb = (const LayoutDesc *)Bdesc;
    const LayoutDesc *ld = (const LayoutDesc *)Ddesc;
    if (op->epilogue != CUBLASLT_EPILOGUE_DEFAULT ||
        op->pointer_mode != CUBLASLT_POINTER_MODE_HOST)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if ((la->order != CUBLASLT_ORDER_COL && la->order != CUBLASLT_ORDER_ROW) ||
        (lb->order != CUBLASLT_ORDER_COL && lb->order != CUBLASLT_ORDER_ROW) ||
        (ld->order != CUBLASLT_ORDER_COL && ld->order != CUBLASLT_ORDER_ROW))
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (!lt_supported_types(op->compute_type, la->type, lb->type, ld->type))
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (op->c_scale_ptr || op->d_scale_ptr || op->d_out_scale_ptr)
        return CUBLAS_STATUS_NOT_SUPPORTED;

    uint64_t m_log = ld->rows, n_log = ld->cols;
    uint64_t a_m = (op->trans_a == CUBLAS_OP_N) ? la->rows : la->cols;
    uint64_t k_log = (op->trans_a == CUBLAS_OP_N) ? la->cols : la->rows;
    uint64_t b_k = (op->trans_b == CUBLAS_OP_N) ? lb->rows : lb->cols;
    uint64_t b_n = (op->trans_b == CUBLAS_OP_N) ? lb->cols : lb->rows;
    if (a_m != m_log || b_k != k_log || b_n != n_log)
        return CUBLAS_STATUS_INVALID_VALUE;

    cublasOperation_t opA_eff =
        (la->order == CUBLASLT_ORDER_ROW) ? flip_op(op->trans_a) : op->trans_a;
    cublasOperation_t opB_eff =
        (lb->order == CUBLASLT_ORDER_ROW) ? flip_op(op->trans_b) : op->trans_b;
    int64_t lda = la->ld, ldb = lb->ld, ldd = ld->ld;
    uint64_t m_cm = m_log, n_cm = n_log;
    if (ld->order == CUBLASLT_ORDER_ROW) {
        int64_t tl = lda; lda = ldb; ldb = tl;
        cublasOperation_t na = flip_op(opB_eff), nb = flip_op(opA_eff);
        opA_eff = na;
        opB_eff = nb;
        uint64_t tm = m_cm; m_cm = n_cm; n_cm = tm;
    }

    if (la->type == CUDA_R_4F_E2M1 || la->type == CUDA_R_8F_E4M3 || la->type == CUDA_R_8I) {
        uint64_t k_align = (la->type == CUDA_R_4F_E2M1) ? 128u : 64u;
        if (opA_eff != CUBLAS_OP_T || opB_eff != CUBLAS_OP_N || m_cm == 0 || n_cm == 0 ||
            k_log == 0 || (m_cm & 127u) != 0 || (n_cm & 127u) != 0 || (k_log % k_align) != 0 ||
            lda != (int64_t)k_log || ldb != (int64_t)k_log || ldd != (int64_t)m_cm)
            return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    if (la->type == CUDA_R_4F_E2M1) {
        if (op->a_scale_mode != op->b_scale_mode ||
            (op->a_scale_mode != CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 &&
             op->a_scale_mode != CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3))
            return CUBLAS_STATUS_NOT_SUPPORTED;
    } else if (la->type == CUDA_R_8F_E4M3) {
        if (op->a_scale_mode != CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F ||
            op->b_scale_mode != CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F)
            return CUBLAS_STATUS_NOT_SUPPORTED;
    } else if (op->a_scale_ptr || op->b_scale_ptr ||
               op->a_scale_mode != CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F ||
               op->b_scale_mode != CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    result->workspaceSize = 0;
    result->state = CUBLAS_STATUS_SUCCESS;
    result->wavesCount = 1.0f;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulAlgoGetHeuristic(
    cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t operationDesc, cublasLtMatrixLayout_t Adesc,
    cublasLtMatrixLayout_t Bdesc, cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc,
    cublasLtMatmulPreference_t preference, int requestedAlgoCount,
    cublasLtMatmulHeuristicResult_t heuristicResultsArray[], int *returnAlgoCount) {
    (void)preference;
    if (!lightHandle || !operationDesc || !Adesc || !Bdesc || !Ddesc || requestedAlgoCount <= 0 ||
        !heuristicResultsArray || !returnAlgoCount)
        return CUBLAS_STATUS_INVALID_VALUE;
    const MatmulDesc *op = (const MatmulDesc *)operationDesc;
    const LayoutDesc *la = (const LayoutDesc *)Adesc;
    const LayoutDesc *lb = (const LayoutDesc *)Bdesc;
    const LayoutDesc *lc = Cdesc ? (const LayoutDesc *)Cdesc : (const LayoutDesc *)Ddesc;
    const LayoutDesc *ld = (const LayoutDesc *)Ddesc;
    memset(&heuristicResultsArray[0], 0, sizeof(heuristicResultsArray[0]));
    cublasStatus_t st = cublasLtMatmulAlgoInit(lightHandle, op->compute_type, op->scale_type,
                                               la->type, lb->type, lc->type, ld->type, 0,
                                               &heuristicResultsArray[0].algo);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulAlgoCheck(lightHandle, operationDesc, Adesc, Bdesc, Cdesc, Ddesc,
                                     &heuristicResultsArray[0].algo, &heuristicResultsArray[0]);
    if (st != CUBLAS_STATUS_SUCCESS) {
        *returnAlgoCount = 0;
        return st;
    }
    *returnAlgoCount = 1;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulAlgoCapGetAttribute(const cublasLtMatmulAlgo_t *algo,
                                                 cublasLtMatmulAlgoCapAttributes_t attr, void *buf,
                                                 size_t sizeInBytes, size_t *sizeWritten) {
    if (!algo)
        return CUBLAS_STATUS_INVALID_VALUE;
    int32_t i32 = 0;
    uint32_t u32 = 0;
    switch (attr) {
    case CUBLASLT_ALGO_CAP_SPLITK_SUPPORT:
    case CUBLASLT_ALGO_CAP_STRIDED_BATCH_SUPPORT:
    case CUBLASLT_ALGO_CAP_OUT_OF_PLACE_RESULT_SUPPORT:
        i32 = 1;
        return read_attr(&i32, sizeof(i32), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK:
        u32 = CUBLASLT_REDUCTION_SCHEME_NONE;
        return read_attr(&u32, sizeof(u32), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_ALGO_CAP_POINTER_MODE_MASK:
        u32 = CUBLASLT_POINTER_MODE_MASK_HOST;
        return read_attr(&u32, sizeof(u32), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_ALGO_CAP_EPILOGUE_MASK:
        u32 = CUBLASLT_EPILOGUE_DEFAULT;
        return read_attr(&u32, sizeof(u32), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES:
    case CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES:
    case CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES:
    case CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES:
        u32 = 16;
        return read_attr(&u32, sizeof(u32), buf, sizeInBytes, sizeWritten);
    default:
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
}

cublasStatus_t cublasLtMatmulAlgoConfigSetAttribute(cublasLtMatmulAlgo_t *algo,
                                                    cublasLtMatmulAlgoConfigAttributes_t attr,
                                                    const void *buf, size_t sizeInBytes) {
    if (!algo)
        return CUBLAS_STATUS_INVALID_VALUE;
    AlgoDesc *a = (AlgoDesc *)algo;
    switch (attr) {
    case CUBLASLT_ALGO_CONFIG_TILE_ID:
        return write_attr(&a->tile_id, sizeof(a->tile_id), buf, sizeInBytes);
    case CUBLASLT_ALGO_CONFIG_SPLITK_NUM:
        return write_attr(&a->splitk_num, sizeof(a->splitk_num), buf, sizeInBytes);
    case CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME:
        return write_attr(&a->reduction_scheme, sizeof(a->reduction_scheme), buf, sizeInBytes);
    case CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING:
        return write_attr(&a->cta_swizzling, sizeof(a->cta_swizzling), buf, sizeInBytes);
    case CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION:
        return write_attr(&a->custom_option, sizeof(a->custom_option), buf, sizeInBytes);
    case CUBLASLT_ALGO_CONFIG_STAGES_ID:
        return write_attr(&a->stages_id, sizeof(a->stages_id), buf, sizeInBytes);
    default:
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
}

cublasStatus_t cublasLtMatmulAlgoConfigGetAttribute(const cublasLtMatmulAlgo_t *algo,
                                                    cublasLtMatmulAlgoConfigAttributes_t attr,
                                                    void *buf, size_t sizeInBytes,
                                                    size_t *sizeWritten) {
    if (!algo)
        return CUBLAS_STATUS_INVALID_VALUE;
    const AlgoDesc *a = (const AlgoDesc *)algo;
    switch (attr) {
    case CUBLASLT_ALGO_CONFIG_ID:
        return read_attr(&a->id, sizeof(a->id), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_ALGO_CONFIG_TILE_ID:
        return read_attr(&a->tile_id, sizeof(a->tile_id), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_ALGO_CONFIG_SPLITK_NUM:
        return read_attr(&a->splitk_num, sizeof(a->splitk_num), buf, sizeInBytes, sizeWritten);
    case CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME:
        return read_attr(&a->reduction_scheme, sizeof(a->reduction_scheme), buf, sizeInBytes,
                         sizeWritten);
    case CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING:
        return read_attr(&a->cta_swizzling, sizeof(a->cta_swizzling), buf, sizeInBytes,
                         sizeWritten);
    case CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION:
        return read_attr(&a->custom_option, sizeof(a->custom_option), buf, sizeInBytes,
                         sizeWritten);
    case CUBLASLT_ALGO_CONFIG_STAGES_ID:
        return read_attr(&a->stages_id, sizeof(a->stages_id), buf, sizeInBytes, sizeWritten);
    default:
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
}

static float lt_half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) & 1u, exp = (h >> 10) & 0x1fu, man = h & 0x3ffu, f;
    if (exp == 0) {
        if (man == 0) {
            f = sign << 31;
        } else {
            int e = -1;
            do {
                e++;
                man <<= 1;
            } while (!(man & 0x400u));
            man &= 0x3ffu;
            f = (sign << 31) | ((uint32_t)(127 - 15 + 1 - e) << 23) | (man << 13);
        }
    } else if (exp == 0x1f) {
        f = (sign << 31) | (0xffu << 23) | (man << 13);
    } else {
        f = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static float scalar_to_float(const void *p, cudaDataType_t scale_type) {
    if (!p)
        return 0.0f;
    if (scale_type == CUDA_R_16F)
        return lt_half_to_float(*(const uint16_t *)p);
    if (scale_type == CUDA_R_16BF) {
        uint32_t u = (uint32_t)(*(const uint16_t *)p) << 16;
        float out;
        memcpy(&out, &u, 4);
        return out;
    }
    if (scale_type == CUDA_R_32I)
        return (float)(*(const int32_t *)p);
    if (scale_type == CUDA_R_64F)
        return (float)(*(const double *)p);
    return *(const float *)p;
}

static int scalar_is_zero(const void *p, cudaDataType_t scale_type) {
    return scalar_to_float(p, scale_type) == 0.0f;
}

static cublasStatus_t read_scale_word32(const void *ptr, uint32_t *out, cudaStream_t stream) {
    struct cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, ptr) == cudaSuccess &&
        attr.type == cudaMemoryTypeDevice) {
        if (cudaMemcpyAsync(out, ptr, sizeof(*out), cudaMemcpyDeviceToHost, stream) !=
                cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess)
            return CUBLAS_STATUS_EXECUTION_FAILED;
        return CUBLAS_STATUS_SUCCESS;
    }
    memcpy(out, ptr, sizeof(*out));
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmul(cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t computeDesc,
                              const void *alpha, const void *A, cublasLtMatrixLayout_t Adesc,
                              const void *B, cublasLtMatrixLayout_t Bdesc, const void *beta,
                              const void *C, cublasLtMatrixLayout_t Cdesc, void *D,
                              cublasLtMatrixLayout_t Ddesc, const cublasLtMatmulAlgo_t *algo,
                              void *workspace, size_t workspaceSizeInBytes, cudaStream_t stream) {
    (void)algo;
    (void)workspace;
    (void)workspaceSizeInBytes;
    if (!lightHandle || !computeDesc || !alpha || !beta || !A || !Adesc || !B || !Bdesc || !D ||
        !Ddesc)
        return CUBLAS_STATUS_INVALID_VALUE;

    const MatmulDesc *op = (const MatmulDesc *)computeDesc;
    const LayoutDesc *la = (const LayoutDesc *)Adesc;
    const LayoutDesc *lb = (const LayoutDesc *)Bdesc;
    const LayoutDesc *lc = Cdesc ? (const LayoutDesc *)Cdesc : (const LayoutDesc *)Ddesc;
    const LayoutDesc *ld = (const LayoutDesc *)Ddesc;

    if (op->epilogue != CUBLASLT_EPILOGUE_DEFAULT ||
        op->pointer_mode != CUBLASLT_POINTER_MODE_HOST)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (la->batch_mode != CUBLASLT_BATCH_MODE_STRIDED ||
        lb->batch_mode != CUBLASLT_BATCH_MODE_STRIDED ||
        ld->batch_mode != CUBLASLT_BATCH_MODE_STRIDED)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if ((la->order != CUBLASLT_ORDER_COL && la->order != CUBLASLT_ORDER_ROW) ||
        (lb->order != CUBLASLT_ORDER_COL && lb->order != CUBLASLT_ORDER_ROW) ||
        (ld->order != CUBLASLT_ORDER_COL && ld->order != CUBLASLT_ORDER_ROW))
        return CUBLAS_STATUS_NOT_SUPPORTED;

    /* Logical dimensions of D = opA(A) * opB(B): M x N with inner K */
    uint64_t m_log = ld->rows;
    uint64_t n_log = ld->cols;
    uint64_t a_m = (op->trans_a == CUBLAS_OP_N) ? la->rows : la->cols;
    uint64_t k_log = (op->trans_a == CUBLAS_OP_N) ? la->cols : la->rows;
    uint64_t b_k = (op->trans_b == CUBLAS_OP_N) ? lb->rows : lb->cols;
    uint64_t b_n = (op->trans_b == CUBLAS_OP_N) ? lb->cols : lb->rows;
    if (a_m != m_log || b_k != k_log || b_n != n_log)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (op->c_scale_ptr || op->d_scale_ptr || op->d_out_scale_ptr)
        return CUBLAS_STATUS_INVALID_VALUE;
    int batch = ld->batch_count > 0 ? ld->batch_count : 1;

    /* Convert any ROW-major operands to column-major equivalents:
     * A row-major matrix X(r, c, ld) is byte-identical to col-major X^T(c, r, ld).
     * When D itself is ROW-major, compute D^T = opB(B)^T * opA(A)^T in column-major! */
    cublasOperation_t opA_eff = (la->order == CUBLASLT_ORDER_ROW) ? flip_op(op->trans_a) : op->trans_a;
    cublasOperation_t opB_eff = (lb->order == CUBLASLT_ORDER_ROW) ? flip_op(op->trans_b) : op->trans_b;

    const void *matA = A, *matB = B;
    const void *scaleA = op->a_scale_ptr, *scaleB = op->b_scale_ptr;
    int32_t scaleModeA = op->a_scale_mode, scaleModeB = op->b_scale_mode;
    cudaDataType_t typeA = la->type, typeB = lb->type;
    int lda = (int)la->ld, ldb = (int)lb->ld, ldd = (int)ld->ld;
    long long sA = la->strided_batch_offset, sB = lb->strided_batch_offset;
    long long sD = ld->strided_batch_offset;
    int m = (int)m_log, n = (int)n_log, k = (int)k_log;

    if (ld->order == CUBLASLT_ORDER_ROW) {
        /* Compute D_cm(n, m) = opB_eff^T(B) * opA_eff^T(A) */
        const void *tmpP = matA; matA = matB; matB = tmpP;
        const void *tmpSP = scaleA; scaleA = scaleB; scaleB = tmpSP;
        int32_t tmpSM = scaleModeA; scaleModeA = scaleModeB; scaleModeB = tmpSM;
        cudaDataType_t tmpT = typeA; typeA = typeB; typeB = tmpT;
        int tmpL = lda; lda = ldb; ldb = tmpL;
        long long tmpS = sA; sA = sB; sB = tmpS;
        cublasOperation_t newA = flip_op(opB_eff);
        cublasOperation_t newB = flip_op(opA_eff);
        opA_eff = newA;
        opB_eff = newB;
        int tmpM = m; m = n; n = tmpM;
    }

    float alpha_f = scalar_to_float(alpha, op->scale_type);
    float beta_f = scalar_to_float(beta, op->scale_type);

    /* Direct sm_120 5th-Gen Blackwell OMMA.SF MXFP4 / NVFP4 block-scaled dispatch */
    if (typeA == CUDA_R_4F_E2M1 || typeB == CUDA_R_4F_E2M1) {
        if (typeA != CUDA_R_4F_E2M1 || typeB != CUDA_R_4F_E2M1 || ld->type != CUDA_R_32F ||
            (op->compute_type != CUBLAS_COMPUTE_32F &&
             op->compute_type != CUBLAS_COMPUTE_32F_PEDANTIC))
            return CUBLAS_STATUS_INVALID_VALUE;
        if (scaleModeA != scaleModeB ||
            (scaleModeA != CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 &&
             scaleModeA != CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3))
            return CUBLAS_STATUS_INVALID_VALUE;
        if (opA_eff != CUBLAS_OP_T || opB_eff != CUBLAS_OP_N || beta_f != 0.0f)
            return CUBLAS_STATUS_NOT_SUPPORTED;
        if (m <= 0 || n <= 0 || k <= 0 || (m & 127) != 0 || (n & 127) != 0 || (k & 127) != 0 ||
            lda != k || ldb != k || ldd != m)
            return CUBLAS_STATUS_NOT_SUPPORTED;
        if (batch > 1 && ((sA & 31LL) != 0 || (sB & 31LL) != 0 || (sD & 3LL) != 0))
            return CUBLAS_STATUS_NOT_SUPPORTED;

        int nvfp4 = (scaleModeA == CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3) ? 1 : 0;
        uint32_t sf_a = nvfp4 ? 0x38383838u : 0x7F7F7F7Fu;
        uint32_t sf_b = sf_a;
        if (scaleA) {
            cublasStatus_t sr = read_scale_word32(scaleA, &sf_a, stream);
            if (sr != CUBLAS_STATUS_SUCCESS)
                return sr;
        }
        if (scaleB) {
            cublasStatus_t sr = read_scale_word32(scaleB, &sf_b, stream);
            if (sr != CUBLAS_STATUS_SUCCESS)
                return sr;
        }

        for (int b0 = 0; b0 < batch; b0++) {
            const void *a_b0 = (const char *)matA + ((long long)b0 * sA) / 2;
            const void *b_b0 = (const char *)matB + ((long long)b0 * sB) / 2;
            float *d_b0 = (float *)D + (long long)b0 * sD;
            /* Column-major TN D_cm[m, n] = A_cm[k, m]^T @ B_cm[k, n] maps directly to
             * row-major NT D_rm[n, m] = B_rm[n, k] @ A_rm[m, k]^T. */
            cublasStatus_t st = nvgpu_cublas_fp4_gemm_nt(
                stream, nvfp4, (uint32_t)n, (uint32_t)m, (uint32_t)k, b_b0, a_b0, d_b0, sf_b, sf_a);
            if (st != CUBLAS_STATUS_SUCCESS)
                return st;
            if (alpha_f != 1.0f) {
                st = nvgpu_cublas_scale_inplace(stream, d_b0, CUDA_R_32F, m, n, ldd, alpha_f);
                if (st != CUBLAS_STATUS_SUCCESS)
                    return st;
            }
        }
        return CUBLAS_STATUS_SUCCESS;
    }

    /* Direct sm_120 Tensor Core FP8 E4M3 dispatch with per-tensor SCALAR_32F scales */
    if (typeA == CUDA_R_8F_E4M3 || typeB == CUDA_R_8F_E4M3) {
        if (typeA != CUDA_R_8F_E4M3 || typeB != CUDA_R_8F_E4M3)
            return CUBLAS_STATUS_INVALID_VALUE;
        if (scaleModeA != CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F ||
            scaleModeB != CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F)
            return CUBLAS_STATUS_INVALID_VALUE;
        float sa = 1.0f, sb = 1.0f;
        if (scaleA) {
            uint32_t bits = 0;
            cublasStatus_t sr = read_scale_word32(scaleA, &bits, stream);
            if (sr != CUBLAS_STATUS_SUCCESS)
                return sr;
            memcpy(&sa, &bits, sizeof(sa));
        }
        if (scaleB) {
            uint32_t bits = 0;
            cublasStatus_t sr = read_scale_word32(scaleB, &bits, stream);
            if (sr != CUBLAS_STATUS_SUCCESS)
                return sr;
            memcpy(&sb, &bits, sizeof(sb));
        }
        return nvgpu_tc_try_gemm((tinynv_stream_t)stream, opA_eff, opB_eff, m, n, k,
                                 alpha_f * sa * sb, matA, typeA, lda, sA, matB, typeB, ldb, sB,
                                 beta_f, D, ld->type, ldd, sD, batch, op->compute_type);
    }

    if (scaleA || scaleB || scaleModeA != CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F ||
        scaleModeB != CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F)
        return CUBLAS_STATUS_INVALID_VALUE;

    /* Handle out-of-place C -> D when beta != 0 */
    if (C && C != D && !scalar_is_zero(beta, op->scale_type)) {
        if (lc->type != ld->type || lc->order != ld->order || lc->ld != ld->ld)
            return CUBLAS_STATUS_NOT_SUPPORTED;
        size_t esz = elem_size_bytes(ld->type);
        if (!esz)
            return CUBLAS_STATUS_NOT_SUPPORTED;
        size_t mat_bytes = (size_t)ldd * (size_t)n * esz;
        for (int b0 = 0; b0 < batch; b0++) {
            const char *cs = (const char *)C + (long long)b0 * lc->strided_batch_offset * (long long)esz;
            char *ds = (char *)D + (long long)b0 * sD * (long long)esz;
            if (cudaMemcpyAsync(ds, cs, mat_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                return CUBLAS_STATUS_EXECUTION_FAILED;
        }
    }

    cublasSetStream(lightHandle->blas, stream);
    if (batch == 1) {
        return cublasGemmEx(lightHandle->blas, opA_eff, opB_eff, m, n, k, alpha, matA, typeA, lda,
                            matB, typeB, ldb, beta, D, ld->type, ldd, op->compute_type,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    return cublasGemmStridedBatchedEx(lightHandle->blas, opA_eff, opB_eff, m, n, k, alpha, matA,
                                      typeA, lda, sA, matB, typeB, ldb, sB, beta, D, ld->type, ldd,
                                      sD, batch, op->compute_type, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
