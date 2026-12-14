/*
 * Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
 * All rights reserved.
 *
 * This software and the accompanying documentation are proprietary to
 * T-Head and are furnished pursuant to, and subject to, a written
 * license agreement executed between T-Head and the recipient.
 * Unauthorized copying, distribution, or disclosure in whole or in
 * part is strictly prohibited.
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS. T-HEAD EXPRESSLY
 * DISCLAIMS ALL WARRANTIES, WHETHER EXPRESS, IMPLIED, STATUTORY, OR
 * OTHERWISE, INCLUDING BUT NOT LIMITED TO WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, TITLE, AND
 * NON-INFRINGEMENT.
 *
 * IN NO EVENT SHALL T-HEAD BE LIABLE FOR ANY DIRECT, INDIRECT,
 * INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES ARISING
 * OUT OF OR IN CONNECTION WITH THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGES.
 *
 * Recipients are required to retain this notice in all copies and
 * derivative works.
 */

#pragma once

#ifndef ACBLASAPI
#ifdef __HGGCCC__
#define ACBLASAPI __host__ __device__
#else
#define ACBLASAPI
#endif
#endif

#include <acblas_api.h>

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>

#if defined(__cplusplus)
extern "C" {
#endif


typedef struct acblasLtContext* acblasLtHandle_t;

acblasStatus_t ACBLASWINAPI acblasLtCreate(acblasLtHandle_t* lightHandle);

acblasStatus_t ACBLASWINAPI __acblasLtCreateWithFlags(
    acblasLtHandle_t* lightHandle,
    unsigned flags
);

acblasStatus_t ACBLASWINAPI __acblasLtSetFlags(
    acblasLtHandle_t* lightHandle,
    unsigned flags
);

acblasStatus_t ACBLASWINAPI __acblasLtCreateWithBackend(
    acblasLtHandle_t* lightHandle,
    acBackend_t backend
);

acblasStatus_t ACBLASWINAPI acblasLtDestroy(acblasLtHandle_t lightHandle);

size_t ACBLASWINAPI acblasLtGetVersion(void);

size_t ACBLASWINAPI acblasLtGetHggcrtVersion(void);


typedef struct {
  uint64_t data[8];
} acblasLtMatmulAlgo_t;

typedef struct {
  uint64_t data[8];
} acblasLtMatrixLayoutOpaque_t;

typedef acblasLtMatrixLayoutOpaque_t* acblasLtMatrixLayout_t;

typedef struct {
  uint64_t data[28];
} acblasLtMatmulDescOpaque_t;

typedef acblasLtMatmulDescOpaque_t* acblasLtMatmulDesc_t;

typedef struct {
  uint64_t data[8];
} acblasLtMatrixTransformDescOpaque_t;

typedef acblasLtMatrixTransformDescOpaque_t* acblasLtMatrixTransformDesc_t;

typedef struct {
  uint64_t data[9];
} acblasLtMatmulPreferenceOpaque_t;

typedef acblasLtMatmulPreferenceOpaque_t* acblasLtMatmulPreference_t;


typedef enum {
  ACBLASLT_ORDER_COL = 0,
  ACBLASLT_ORDER_ROW = 1,
  ACBLASLT_ORDER_COL32 = 2,
  ACBLASLT_ORDER_COL4_4R2_8C = 3,
  ACBLASLT_ORDER_COL32_2R_4R4 = 4,
} acblasLtOrder_t;


typedef enum {
  ACBLASLT_POINTER_MODE_HOST = ACBLAS_POINTER_MODE_HOST,
  ACBLASLT_POINTER_MODE_DEVICE = ACBLAS_POINTER_MODE_DEVICE,
  ACBLASLT_POINTER_MODE_DEVICE_VECTOR = 2,
  ACBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_ZERO = 3,
  ACBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST = 4,
} acblasLtPointerMode_t;


typedef enum {
  ACBLASLT_POINTER_MODE_MASK_NO_FILTERING = 0,
  ACBLASLT_POINTER_MODE_MASK_HOST = 1,
  ACBLASLT_POINTER_MODE_MASK_DEVICE = 2,
  ACBLASLT_POINTER_MODE_MASK_DEVICE_VECTOR = 4,
  ACBLASLT_POINTER_MODE_MASK_ALPHA_DEVICE_VECTOR_BETA_ZERO = 8,
  ACBLASLT_POINTER_MODE_MASK_ALPHA_DEVICE_VECTOR_BETA_HOST = 16,
} acblasLtPointerModeMask_t;


typedef enum {
  ACBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F = 0,
  ACBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 = 1,
  ACBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 = 2,
  ACBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F = 3,
  ACBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F = 4,
  ACBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F = 5,
  ACBLASLT_MATMUL_MATRIX_SCALE_END
} acblasLtMatmulMatrixScale_t;


typedef enum {
  ACBLASLT_3M_MODE_DISALLOWED = 0,
  ACBLASLT_3M_MODE_ALLOWED = 1,
} acblasLt3mMode_t;


typedef enum {
  ACBLASLT_REDUCTION_SCHEME_NONE = 0,
  ACBLASLT_REDUCTION_SCHEME_INPLACE = 1,
  ACBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE = 2,
  ACBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE = 4,
  ACBLASLT_REDUCTION_SCHEME_MASK = 0x7,
} acblasLtReductionScheme_t;


typedef enum {
  ACBLASLT_EPILOGUE_DEFAULT = 1,
  ACBLASLT_EPILOGUE_RELU = 2,
  ACBLASLT_EPILOGUE_BIAS = 4,
  ACBLASLT_EPILOGUE_RELU_BIAS = (ACBLASLT_EPILOGUE_RELU | ACBLASLT_EPILOGUE_BIAS),
  ACBLASLT_EPILOGUE_RELU_AUX = (ACBLASLT_EPILOGUE_RELU | 128),
  ACBLASLT_EPILOGUE_RELU_AUX_BIAS = (ACBLASLT_EPILOGUE_RELU_AUX | ACBLASLT_EPILOGUE_BIAS),
  ACBLASLT_EPILOGUE_DRELU = 8 | 128,
  ACBLASLT_EPILOGUE_DRELU_BGRAD = 8 | 16 | 128,
  ACBLASLT_EPILOGUE_GELU = 32,
  ACBLASLT_EPILOGUE_GELU_BIAS = (ACBLASLT_EPILOGUE_GELU | ACBLASLT_EPILOGUE_BIAS),
  ACBLASLT_EPILOGUE_GELU_AUX = (ACBLASLT_EPILOGUE_GELU | 128),
  ACBLASLT_EPILOGUE_GELU_AUX_BIAS = (ACBLASLT_EPILOGUE_GELU_AUX | ACBLASLT_EPILOGUE_BIAS),
  ACBLASLT_EPILOGUE_DGELU = 64 | 128,
  ACBLASLT_EPILOGUE_DGELU_BGRAD = 16 | 64 | 128,
  ACBLASLT_EPILOGUE_BGRADA = 256,
  ACBLASLT_EPILOGUE_BGRADB = 512,
} acblasLtEpilogue_t;


#define ACBLASLT_NUMERICAL_IMPL_FLAGS_FMA (0x01ull << 0)
#define ACBLASLT_NUMERICAL_IMPL_FLAGS_HMMA (0x02ull << 0)
#define ACBLASLT_NUMERICAL_IMPL_FLAGS_IMMA (0x04ull << 0)
#define ACBLASLT_NUMERICAL_IMPL_FLAGS_DMMA (0x08ull << 0)
#define ACBLASLT_NUMERICAL_IMPL_FLAGS_TENSOR_OP_MASK (0xfeull << 0)
#define ACBLASLT_NUMERICAL_IMPL_FLAGS_OP_TYPE_MASK (0xffull << 0)

#define ACBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_16F (0x01ull << 8)
#define ACBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F (0x02ull << 8)
#define ACBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_64F (0x04ull << 8)
#define ACBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32I (0x08ull << 8)
#define ACBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK (0xffull << 8)

#define ACBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_16F (0x01ull << 16)
#define ACBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_16BF (0x02ull << 16)
#define ACBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32 (0x04ull << 16)
#define ACBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_32F (0x08ull << 16)
#define ACBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_64F (0x10ull << 16)
#define ACBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_8I (0x20ull << 16)
#define ACBLASLT_NUMERICAL_IMPL_FLAGS_OP_INPUT_TYPE_MASK (0xffull << 16)

#define ACBLASLT_NUMERICAL_IMPL_FLAGS_GAUSSIAN (0x01ull << 32)
typedef uint64_t acblasLtNumericalImplFlags_t;


typedef enum {
  ACBLASLT_MATMUL_TILE_UNDEFINED = 0,
  ACBLASLT_MATMUL_TILE_8x8 = 1,
  ACBLASLT_MATMUL_TILE_8x16 = 2,
  ACBLASLT_MATMUL_TILE_16x8 = 3,
  ACBLASLT_MATMUL_TILE_8x32 = 4,
  ACBLASLT_MATMUL_TILE_16x16 = 5,
  ACBLASLT_MATMUL_TILE_32x8 = 6,
  ACBLASLT_MATMUL_TILE_8x64 = 7,
  ACBLASLT_MATMUL_TILE_16x32 = 8,
  ACBLASLT_MATMUL_TILE_32x16 = 9,
  ACBLASLT_MATMUL_TILE_64x8 = 10,
  ACBLASLT_MATMUL_TILE_32x32 = 11,
  ACBLASLT_MATMUL_TILE_32x64 = 12,
  ACBLASLT_MATMUL_TILE_64x32 = 13,
  ACBLASLT_MATMUL_TILE_32x128 = 14,
  ACBLASLT_MATMUL_TILE_64x64 = 15,
  ACBLASLT_MATMUL_TILE_128x32 = 16,
  ACBLASLT_MATMUL_TILE_64x128 = 17,
  ACBLASLT_MATMUL_TILE_128x64 = 18,
  ACBLASLT_MATMUL_TILE_64x256 = 19,
  ACBLASLT_MATMUL_TILE_128x128 = 20,
  ACBLASLT_MATMUL_TILE_256x64 = 21,
  ACBLASLT_MATMUL_TILE_64x512 = 22,
  ACBLASLT_MATMUL_TILE_128x256 = 23,
  ACBLASLT_MATMUL_TILE_256x128 = 24,
  ACBLASLT_MATMUL_TILE_512x64 = 25,
  ACBLASLT_MATMUL_TILE_64x96 = 26,
  ACBLASLT_MATMUL_TILE_96x64 = 27,
  ACBLASLT_MATMUL_TILE_96x128 = 28,
  ACBLASLT_MATMUL_TILE_128x160 = 29,
  ACBLASLT_MATMUL_TILE_160x128 = 30,
  ACBLASLT_MATMUL_TILE_192x128 = 31,
  ACBLASLT_MATMUL_TILE_END
} acblasLtMatmulTile_t;


typedef enum {
  ACBLASLT_MATMUL_STAGES_UNDEFINED = 0,
  ACBLASLT_MATMUL_STAGES_16x1 = 1,
  ACBLASLT_MATMUL_STAGES_16x2 = 2,
  ACBLASLT_MATMUL_STAGES_16x3 = 3,
  ACBLASLT_MATMUL_STAGES_16x4 = 4,
  ACBLASLT_MATMUL_STAGES_16x5 = 5,
  ACBLASLT_MATMUL_STAGES_16x6 = 6,
  ACBLASLT_MATMUL_STAGES_32x1 = 7,
  ACBLASLT_MATMUL_STAGES_32x2 = 8,
  ACBLASLT_MATMUL_STAGES_32x3 = 9,
  ACBLASLT_MATMUL_STAGES_32x4 = 10,
  ACBLASLT_MATMUL_STAGES_32x5 = 11,
  ACBLASLT_MATMUL_STAGES_32x6 = 12,
  ACBLASLT_MATMUL_STAGES_64x1 = 13,
  ACBLASLT_MATMUL_STAGES_64x2 = 14,
  ACBLASLT_MATMUL_STAGES_64x3 = 15,
  ACBLASLT_MATMUL_STAGES_64x4 = 16,
  ACBLASLT_MATMUL_STAGES_64x5 = 17,
  ACBLASLT_MATMUL_STAGES_64x6 = 18,
  ACBLASLT_MATMUL_STAGES_128x1 = 19,
  ACBLASLT_MATMUL_STAGES_128x2 = 20,
  ACBLASLT_MATMUL_STAGES_128x3 = 21,
  ACBLASLT_MATMUL_STAGES_128x4 = 22,
  ACBLASLT_MATMUL_STAGES_128x5 = 23,
  ACBLASLT_MATMUL_STAGES_128x6 = 24,
  ACBLASLT_MATMUL_STAGES_32x10 = 25,
  ACBLASLT_MATMUL_STAGES_8x4 = 26,
  ACBLASLT_MATMUL_STAGES_16x10 = 27,
  ACBLASLT_MATMUL_STAGES_8x5 = 28,
  ACBLASLT_MATMUL_STAGES_16x80 = 29,
  ACBLASLT_MATMUL_STAGES_64x80 = 30,
  ACBLASLT_MATMUL_STAGES_END
} acblasLtMatmulStages_t;


typedef enum {
  ACBLASLT_MATRIX_LAYOUT_TYPE = 0,
  ACBLASLT_MATRIX_LAYOUT_ORDER = 1,
  ACBLASLT_MATRIX_LAYOUT_ROWS = 2,
  ACBLASLT_MATRIX_LAYOUT_COLS = 3,
  ACBLASLT_MATRIX_LAYOUT_LD = 4,
  ACBLASLT_MATRIX_LAYOUT_BATCH_COUNT = 5,
  ACBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET = 6,
  ACBLASLT_MATRIX_LAYOUT_PLANE_OFFSET = 7,
} acblasLtMatrixLayoutAttribute_t;

acblasStatus_t ACBLASWINAPI acblasLtMatrixLayoutInit_internal(
    acblasLtMatrixLayout_t matLayout,
    size_t size,
    hggcDataType type,
    uint64_t rows,
    uint64_t cols,
    int64_t ld
);

static inline acblasStatus_t acblasLtMatrixLayoutInit(
    acblasLtMatrixLayout_t matLayout,
    hggcDataType type,
    uint64_t rows,
    uint64_t cols,
    int64_t ld) { return acblasLtMatrixLayoutInit_internal(matLayout, sizeof(*matLayout), type, rows, cols, ld
);
}

acblasStatus_t ACBLASWINAPI acblasLtMatrixLayoutCreate(
    acblasLtMatrixLayout_t* matLayout,
    hggcDataType type,
    uint64_t rows,
    uint64_t cols,
    int64_t ld
);

acblasStatus_t ACBLASWINAPI acblasLtMatrixLayoutDestroy(acblasLtMatrixLayout_t matLayout);

acblasStatus_t ACBLASWINAPI acblasLtMatrixLayoutSetAttribute(
    acblasLtMatrixLayout_t matLayout,
    acblasLtMatrixLayoutAttribute_t attr,
    const void* buf,
    size_t sizeInBytes
);

acblasStatus_t ACBLASWINAPI acblasLtMatrixLayoutGetAttribute(
    acblasLtMatrixLayout_t matLayout,
    acblasLtMatrixLayoutAttribute_t attr,
    void* buf,
    size_t sizeInBytes,
    size_t* sizeWritten
);


typedef enum {
  ACBLASLT_MATMUL_DESC_COMPUTE_TYPE = 0,
  ACBLASLT_MATMUL_DESC_SCALE_TYPE = 1,
  ACBLASLT_MATMUL_DESC_POINTER_MODE = 2,
  ACBLASLT_MATMUL_DESC_TRANSA = 3,
  ACBLASLT_MATMUL_DESC_TRANSB = 4,
  ACBLASLT_MATMUL_DESC_TRANSC = 5,
  ACBLASLT_MATMUL_DESC_FILL_MODE = 6,
  ACBLASLT_MATMUL_DESC_EPILOGUE = 7,
  ACBLASLT_MATMUL_DESC_BIAS_POINTER = 8,
  ACBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE = 10,
  ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER = 11,
  ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD = 12,
  ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE = 13,
  ACBLASLT_MATMUL_DESC_ALPHA_VECTOR_BATCH_STRIDE = 14,
  ACBLASLT_MATMUL_DESC_SM_COUNT_TARGET = 15,
  ACBLASLT_MATMUL_DESC_A_SCALE_POINTER = 17,
  ACBLASLT_MATMUL_DESC_B_SCALE_POINTER = 18,
  ACBLASLT_MATMUL_DESC_C_SCALE_POINTER = 19,
  ACBLASLT_MATMUL_DESC_D_SCALE_POINTER = 20,
  ACBLASLT_MATMUL_DESC_AMAX_D_POINTER = 21,
  ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE = 22,
  ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER = 23,
  ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_AMAX_POINTER = 24,
  ACBLASLT_MATMUL_DESC_FAST_ACCUM = 25,
  ACBLASLT_MATMUL_DESC_BIAS_DATA_TYPE = 26,
  ACBLASLT_MATMUL_DESC_ATOMIC_SYNC_NUM_CHUNKS_D_ROWS = 27,
  ACBLASLT_MATMUL_DESC_ATOMIC_SYNC_NUM_CHUNKS_D_COLS = 28,
  ACBLASLT_MATMUL_DESC_ATOMIC_SYNC_IN_COUNTERS_POINTER = 29,
  ACBLASLT_MATMUL_DESC_ATOMIC_SYNC_OUT_COUNTERS_POINTER = 30,
  ACBLASLT_MATMUL_DESC_A_SCALE_MODE = 31,
  ACBLASLT_MATMUL_DESC_B_SCALE_MODE = 32,
  ACBLASLT_MATMUL_DESC_C_SCALE_MODE = 33,
  ACBLASLT_MATMUL_DESC_D_SCALE_MODE = 34,
  ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_MODE = 35,
  ACBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER = 36,
  ACBLASLT_MATMUL_DESC_D_OUT_SCALE_MODE = 37,
} acblasLtMatmulDescAttributes_t;

acblasStatus_t ACBLASWINAPI acblasLtMatmulDescInit_internal(
    acblasLtMatmulDesc_t matmulDesc,
    size_t size,
    acblasComputeType_t computeType,
    hggcDataType_t scaleType
);

static inline acblasStatus_t acblasLtMatmulDescInit(
    acblasLtMatmulDesc_t matmulDesc,
    acblasComputeType_t computeType,
    hggcDataType_t scaleType) { return acblasLtMatmulDescInit_internal(matmulDesc, sizeof(*matmulDesc), computeType, scaleType
);
}

acblasStatus_t ACBLASWINAPI acblasLtMatmulDescCreate(
    acblasLtMatmulDesc_t* matmulDesc,
    acblasComputeType_t computeType,
    hggcDataType_t scaleType
);

acblasStatus_t ACBLASWINAPI __acblasLtMatmulDescCreateWithSize(
    acblasLtMatmulDesc_t* matmulDesc,
    size_t size,
    acblasComputeType_t computeType,
    hggcDataType_t scaleType
);

acblasStatus_t ACBLASWINAPI acblasLtMatmulDescDestroy(acblasLtMatmulDesc_t matmulDesc);

acblasStatus_t ACBLASWINAPI acblasLtMatmulDescSetAttribute(
    acblasLtMatmulDesc_t matmulDesc,
    acblasLtMatmulDescAttributes_t attr,
    const void* buf,
    size_t sizeInBytes
);

acblasStatus_t ACBLASWINAPI acblasLtMatmulDescGetAttribute(
    acblasLtMatmulDesc_t matmulDesc,
    acblasLtMatmulDescAttributes_t attr,
    void* buf,
    size_t sizeInBytes,
    size_t* sizeWritten
);


typedef enum {
  ACBLASLT_MATRIX_TRANSFORM_DESC_SCALE_TYPE = 0,
  ACBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE = 1,
  ACBLASLT_MATRIX_TRANSFORM_DESC_TRANSA = 2,
  ACBLASLT_MATRIX_TRANSFORM_DESC_TRANSB = 3,
} acblasLtMatrixTransformDescAttributes_t;

acblasStatus_t ACBLASWINAPI acblasLtMatrixTransformDescInit_internal(
    acblasLtMatrixTransformDesc_t transformDesc,
    size_t size,
    hggcDataType scaleType
);

static inline acblasStatus_t acblasLtMatrixTransformDescInit(
    acblasLtMatrixTransformDesc_t transformDesc,
    hggcDataType scaleType) { return acblasLtMatrixTransformDescInit_internal(transformDesc, sizeof(*transformDesc), scaleType
);
}

acblasStatus_t ACBLASWINAPI acblasLtMatrixTransformDescCreate(
    acblasLtMatrixTransformDesc_t* transformDesc,
    hggcDataType scaleType
);

acblasStatus_t ACBLASWINAPI acblasLtMatrixTransformDescDestroy(acblasLtMatrixTransformDesc_t transformDesc);

acblasStatus_t ACBLASWINAPI acblasLtMatrixTransformDescSetAttribute(
    acblasLtMatrixTransformDesc_t transformDesc,
    acblasLtMatrixTransformDescAttributes_t attr,
    const void* buf,
    size_t sizeInBytes
);

acblasStatus_t ACBLASWINAPI acblasLtMatrixTransformDescGetAttribute(
    acblasLtMatrixTransformDesc_t transformDesc,
    acblasLtMatrixTransformDescAttributes_t attr,
    void* buf,
    size_t sizeInBytes,
    size_t* sizeWritten
);


typedef enum {
  ACBLASLT_ALGO_CAP_SPLITK_SUPPORT = 0,
  ACBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK = 1,
  ACBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT = 2,
  ACBLASLT_ALGO_CAP_STRIDED_BATCH_SUPPORT = 3,
  ACBLASLT_ALGO_CAP_OUT_OF_PLACE_RESULT_SUPPORT = 4,
  ACBLASLT_ALGO_CAP_UPLO_SUPPORT = 5,
  ACBLASLT_ALGO_CAP_TILE_IDS = 6,
  ACBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX = 7,
  ACBLASLT_ALGO_CAP_MATHMODE_IMPL = 8,
  ACBLASLT_ALGO_CAP_GAUSSIAN_IMPL = 9,
  ACBLASLT_ALGO_CAP_CUSTOM_MEMORY_ORDER = 10,
  ACBLASLT_ALGO_CAP_POINTER_MODE_MASK = 11,
  ACBLASLT_ALGO_CAP_EPILOGUE_MASK = 12,
  ACBLASLT_ALGO_CAP_STAGES_IDS = 13,
  ACBLASLT_ALGO_CAP_LD_NEGATIVE = 14,
  ACBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS = 15,
  ACBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES = 16,
  ACBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES = 17,
  ACBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES = 18,
  ACBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES = 19,
} acblasLtMatmulAlgoCapAttributes_t;

typedef enum {
  ACBLASLT_ALGO_CONFIG_ID = 0,
  ACBLASLT_ALGO_CONFIG_TILE_ID = 1,
  ACBLASLT_ALGO_CONFIG_SPLITK_NUM = 2,
  ACBLASLT_ALGO_CONFIG_REDUCTION_SCHEME = 3,
  ACBLASLT_ALGO_CONFIG_CTA_SWIZZLING = 4,
  ACBLASLT_ALGO_CONFIG_CUSTOM_OPTION = 5,
  ACBLASLT_ALGO_CONFIG_STAGES_ID = 6,
} acblasLtMatmulAlgoConfigAttributes_t;

acblasStatus_t ACBLASWINAPI acblasLtMatmulAlgoCapGetAttribute(
    const acblasLtMatmulAlgo_t* algo,
    acblasLtMatmulAlgoCapAttributes_t attr,
    void* buf,
    size_t sizeInBytes,
    size_t* sizeWritten
);

acblasStatus_t ACBLASWINAPI acblasLtMatmulAlgoConfigSetAttribute(
    acblasLtMatmulAlgo_t* algo,
    acblasLtMatmulAlgoConfigAttributes_t attr,
    const void* buf,
    size_t sizeInBytes
);

acblasStatus_t ACBLASWINAPI acblasLtMatmulAlgoConfigGetAttribute(
    const acblasLtMatmulAlgo_t* algo,
    acblasLtMatmulAlgoConfigAttributes_t attr,
    void* buf,
    size_t sizeInBytes,
    size_t* sizeWritten
);


typedef enum {
  ACBLASLT_SEARCH_BEST_FIT = 0,
  ACBLASLT_SEARCH_LIMITED_BY_ALGO_ID = 1,
  ACBLASLT_SEARCH_RESERVED_02 = 2,
  ACBLASLT_SEARCH_RESERVED_03 = 3,
  ACBLASLT_SEARCH_RESERVED_04 = 4,
  ACBLASLT_SEARCH_RESERVED_05 = 5,
} acblasLtMatmulSearch_t;

typedef enum {
  ACBLASLT_MATMUL_PREF_SEARCH_MODE = 0,
  ACBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1,
  ACBLASLT_MATMUL_PREF_MATH_MODE_MASK = 2,
  ACBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK = 3,
  ACBLASLT_MATMUL_PREF_GAUSSIAN_MODE_MASK = 4,
  ACBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES = 5,
  ACBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES = 6,
  ACBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES = 7,
  ACBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES = 8,
  ACBLASLT_MATMUL_PREF_MAX_WAVES_COUNT = 9,
  ACBLASLT_MATMUL_PREF_POINTER_MODE_MASK = 10,
  ACBLASLT_MATMUL_PREF_EPILOGUE_MASK = 11,
  ACBLASLT_MATMUL_PREF_IMPL_MASK = 12,
  ACBLASLT_MATMUL_PREF_SM_COUNT_TARGET = 13,
} acblasLtMatmulPreferenceAttributes_t;

acblasStatus_t ACBLASWINAPI acblasLtMatmulPreferenceInit_internal(
    acblasLtMatmulPreference_t pref,
    size_t size
);

static inline acblasStatus_t acblasLtMatmulPreferenceInit(acblasLtMatmulPreference_t pref) {
  return acblasLtMatmulPreferenceInit_internal(pref, sizeof(*pref));
}

acblasStatus_t ACBLASWINAPI acblasLtMatmulPreferenceCreate(acblasLtMatmulPreference_t* pref);

acblasStatus_t ACBLASWINAPI __acblasLtMatmulPreferenceCreateWithSize(
    acblasLtMatmulPreference_t* pref,
    size_t size
);

acblasStatus_t ACBLASWINAPI acblasLtMatmulPreferenceDestroy(acblasLtMatmulPreference_t pref);

acblasStatus_t ACBLASWINAPI acblasLtMatmulPreferenceSetAttribute(
    acblasLtMatmulPreference_t pref,
    acblasLtMatmulPreferenceAttributes_t attr,
    const void* buf,
    size_t sizeInBytes
);

acblasStatus_t ACBLASWINAPI acblasLtMatmulPreferenceGetAttribute(
    acblasLtMatmulPreference_t pref,
    acblasLtMatmulPreferenceAttributes_t attr,
    void* buf,
    size_t sizeInBytes,
    size_t* sizeWritten
);

typedef struct {
  acblasLtMatmulAlgo_t algo;
  size_t workspaceSize;
  acblasStatus_t state;
  float wavesCount;
  int reserved[4];
} acblasLtMatmulHeuristicResult_t;


acblasStatus_t ACBLASWINAPI acblasLtMatmulAlgoGetIds(
    acblasLtHandle_t lightHandle,
    acblasComputeType_t computeType,
    hggcDataType_t scaleType,
    hggcDataType_t Atype,
    hggcDataType_t Btype,
    hggcDataType_t Ctype,
    hggcDataType_t Dtype,
    int requestedAlgoCount,
    int algoIdsArray[],
    int* returnAlgoCount
);

acblasStatus_t ACBLASWINAPI acblasLtMatmulAlgoInit(
    acblasLtHandle_t lightHandle,
    acblasComputeType_t computeType,
    hggcDataType_t scaleType,
    hggcDataType_t Atype,
    hggcDataType_t Btype,
    hggcDataType_t Ctype,
    hggcDataType_t Dtype,
    int algoId,
    acblasLtMatmulAlgo_t* algo
);

acblasStatus_t ACBLASWINAPI acblasLtMatmulAlgoCheck(
    acblasLtHandle_t lightHandle,
    acblasLtMatmulDesc_t operationDesc,
    acblasLtMatrixLayout_t Adesc,
    acblasLtMatrixLayout_t Bdesc,
    acblasLtMatrixLayout_t Cdesc,
    acblasLtMatrixLayout_t Ddesc,
    const acblasLtMatmulAlgo_t* algo,
    acblasLtMatmulHeuristicResult_t* result
);

acblasStatus_t ACBLASWINAPI acblasLtMatmulAlgoGetHeuristic(
    acblasLtHandle_t lightHandle,
    acblasLtMatmulDesc_t operationDesc,
    acblasLtMatrixLayout_t Adesc,
    acblasLtMatrixLayout_t Bdesc,
    acblasLtMatrixLayout_t Cdesc,
    acblasLtMatrixLayout_t Ddesc,
    acblasLtMatmulPreference_t preference,
    int requestedAlgoCount,
    acblasLtMatmulHeuristicResult_t heuristicResultsArray[],
    int* returnAlgoCount
);


acblasStatus_t ACBLASWINAPI acblasLtMatmul(
    acblasLtHandle_t lightHandle,
    acblasLtMatmulDesc_t computeDesc,
    const void* alpha,
    const void* A,
    acblasLtMatrixLayout_t Adesc,
    const void* B,
    acblasLtMatrixLayout_t Bdesc,
    const void* beta,
    const void* C,
    acblasLtMatrixLayout_t Cdesc,
    void* D,
    acblasLtMatrixLayout_t Ddesc,
    const acblasLtMatmulAlgo_t* algo,
    void* workspace,
    size_t workspaceSizeInBytes,
    hggcStream_t stream
);

acblasStatus_t ACBLASWINAPI acblasLtMatrixTransform(
    acblasLtHandle_t lightHandle,
    acblasLtMatrixTransformDesc_t transformDesc,
    const void* alpha,
    const void* A,
    acblasLtMatrixLayout_t Adesc,
    const void* beta,
    const void* B,
    acblasLtMatrixLayout_t Bdesc,
    void* C,
    acblasLtMatrixLayout_t Cdesc,
    hggcStream_t stream
);

#if defined(__cplusplus)
}
#endif
