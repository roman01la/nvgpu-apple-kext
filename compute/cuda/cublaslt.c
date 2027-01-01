// Native Apple Silicon libcublasLt.dylib backed by libcublas.dylib + nvgpu_tc_sm120.cubin.
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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

static cublasOperation_t flip_op(cublasOperation_t op) {
    return op == CUBLAS_OP_N ? CUBLAS_OP_T : CUBLAS_OP_N;
}

static int scalar_is_zero(const void *p, cudaDataType_t scale_type) {
    if (!p)
        return 1;
    if (scale_type == CUDA_R_16F)
        return (*(const uint16_t *)p & 0x7fffu) == 0;
    if (scale_type == CUDA_R_32I)
        return *(const int32_t *)p == 0;
    return *(const float *)p == 0.0f;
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
    uint64_t k_log = (op->trans_a == CUBLAS_OP_N) ? la->cols : la->rows;
    int batch = ld->batch_count > 0 ? ld->batch_count : 1;

    /* Convert any ROW-major operands to column-major equivalents:
     * A row-major matrix X(r, c, ld) is byte-identical to col-major X^T(c, r, ld).
     * When D itself is ROW-major, compute D^T = opB(B)^T * opA(A)^T in column-major! */
    cublasOperation_t opA_eff = (la->order == CUBLASLT_ORDER_ROW) ? flip_op(op->trans_a) : op->trans_a;
    cublasOperation_t opB_eff = (lb->order == CUBLASLT_ORDER_ROW) ? flip_op(op->trans_b) : op->trans_b;

    const void *matA = A, *matB = B;
    cudaDataType_t typeA = la->type, typeB = lb->type;
    int lda = (int)la->ld, ldb = (int)lb->ld, ldd = (int)ld->ld;
    long long sA = la->strided_batch_offset, sB = lb->strided_batch_offset;
    long long sD = ld->strided_batch_offset;
    int m = (int)m_log, n = (int)n_log, k = (int)k_log;

    if (ld->order == CUBLASLT_ORDER_ROW) {
        /* Compute D_cm(n, m) = opB_eff^T(B) * opA_eff^T(A) */
        const void *tmpP = matA; matA = matB; matB = tmpP;
        cudaDataType_t tmpT = typeA; typeA = typeB; typeB = tmpT;
        int tmpL = lda; lda = ldb; ldb = tmpL;
        long long tmpS = sA; sA = sB; sB = tmpS;
        cublasOperation_t newA = flip_op(opB_eff);
        cublasOperation_t newB = flip_op(opA_eff);
        opA_eff = newA;
        opB_eff = newB;
        int tmpM = m; m = n; n = tmpM;
    }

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
