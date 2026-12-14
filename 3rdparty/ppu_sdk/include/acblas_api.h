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

#if !defined(ACBLAS_API_H_)
#define ACBLAS_API_H_

#ifndef ACBLASWINAPI
#ifdef _WIN32
#define ACBLASWINAPI __stdcall
#else
#define ACBLASWINAPI
#endif
#endif

#ifndef ACBLASAPI
#error "This file should not be included without defining ACBLASAPI"
#endif

#include "accommon.h"

#include "driver_types.h"
#include "driver_types.h"
#include <hggc_fp16.h>
#include <hggc_bf16.h>
#include <hggc_library_types.h>

#include "acompute_version.h"
#include "acComplex.h"

#if defined(__cplusplus)
extern "C" {
#endif


#define ACBLAS_MAJOR ACOMPUTE_MAJOR
#define ACBLAS_MINOR ACOMPUTE_MINOR
#define ACBLAS_PATCHLEVEL ACOMPUTE_PATCHLEVEL
#define ACBLAS_VERSION (ACBLAS_MAJOR * 1000 + ACBLAS_MINOR * 100 + ACBLAS_PATCHLEVEL)


typedef enum{
    ACBLAS_STATUS_SUCCESS         =0,
    ACBLAS_STATUS_NOT_INITIALIZED =1,
    ACBLAS_STATUS_ALLOC_FAILED    =3,
    ACBLAS_STATUS_INVALID_VALUE   =7,
    ACBLAS_STATUS_ARCH_MISMATCH   =8,
    ACBLAS_STATUS_MAPPING_ERROR   =11,
    ACBLAS_STATUS_EXECUTION_FAILED=13,
    ACBLAS_STATUS_INTERNAL_ERROR  =14,
    ACBLAS_STATUS_NOT_SUPPORTED   =15,
    ACBLAS_STATUS_LICENSE_ERROR   =16
} acblasStatus_t;

typedef enum {
    ACBLAS_OP_N=0,
    ACBLAS_OP_T=1,
    ACBLAS_OP_C=2
} acblasOperation_t;

typedef enum {
  ACBLAS_POINTER_MODE_HOST = 0,
  ACBLAS_POINTER_MODE_DEVICE = 1,
} acblasPointerMode_t;

typedef enum {
     ACBLAS_FILL_MODE_LOWER=0,
     ACBLAS_FILL_MODE_UPPER=1,
     ACBLAS_FILL_MODE_FULL=2
 } acblasFillMode_t;

typedef enum {
  ACBLAS_DIAG_NON_UNIT = 0,
  ACBLAS_DIAG_UNIT = 1
} acblasDiagType_t;

typedef enum {
  ACBLAS_SIDE_LEFT = 0,
  ACBLAS_SIDE_RIGHT = 1
} acblasSideMode_t;

typedef enum {
    ACBLAS_DEFAULT_MATH                    = 0,
    ACBLAS_TENSOR_OP_MATH                  = 1,
    ACBLAS_PEDANTIC_MATH                   = 2,
    ACBLAS_TF32_TENSOR_OP_MATH             = 3,
    ACBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION = 16,
} acblasMath_t;

typedef enum {
  ACBLAS_COMPUTE_16F               = 64,
  ACBLAS_COMPUTE_16F_PEDANTIC      = 65,
  ACBLAS_COMPUTE_32F               = 68,
  ACBLAS_COMPUTE_32F_PEDANTIC      = 69,
  ACBLAS_COMPUTE_32F_FAST_16F      = 74,
  ACBLAS_COMPUTE_32F_FAST_16BF     = 75,
  ACBLAS_COMPUTE_32F_FAST_TF32     = 77,
  ACBLAS_COMPUTE_32F_FAST_FP32     = 78,
  ACBLAS_COMPUTE_64F               = 70,
  ACBLAS_COMPUTE_64F_PEDANTIC      = 71,
  ACBLAS_COMPUTE_32I               = 72,
  ACBLAS_COMPUTE_32I_PEDANTIC      = 73,
} acblasComputeType_t;

typedef enum {
  ACBLAS_AMAX_NONE = 0,
  ACBLAS_AMAX_D = 1 << 0,
  ACBLAS_AMAX_AUX = 1 << 1,
  ACBLAS_AMAX_D_AUX = ACBLAS_AMAX_D | ACBLAS_AMAX_AUX
} acblasAmaxMode_t;

typedef enum {
    ACBLAS_GEMM_CUTLASS             = -3,
    ACBLAS_GEMM_AIU                 = -2,
    ACBLAS_GEMM_DFALT               = -1,
    ACBLAS_GEMM_DEFAULT             = -1,
    ACBLAS_GEMM_ALGO0               =  0,
    ACBLAS_GEMM_ALGO1               =  1,
    ACBLAS_GEMM_ALGO2               =  2,
    ACBLAS_GEMM_ALGO3               =  3,
    ACBLAS_GEMM_ALGO4               =  4,
    ACBLAS_GEMM_ALGO5               =  5,
    ACBLAS_GEMM_ALGO6               =  6,
    ACBLAS_GEMM_ALGO7               =  7,
    ACBLAS_GEMM_ALGO8               =  8,
    ACBLAS_GEMM_ALGO9               =  9,
    ACBLAS_GEMM_ALGO10              =  10,
    ACBLAS_GEMM_ALGO11              =  11,
    ACBLAS_GEMM_ALGO12              =  12,
    ACBLAS_GEMM_ALGO13              =  13,
    ACBLAS_GEMM_ALGO14              =  14,
    ACBLAS_GEMM_ALGO15              =  15,
    ACBLAS_GEMM_ALGO16              =  16,
    ACBLAS_GEMM_ALGO17              =  17,
    ACBLAS_GEMM_ALGO18              =  18,
    ACBLAS_GEMM_ALGO19              =  19,
    ACBLAS_GEMM_ALGO20              =  20,
    ACBLAS_GEMM_ALGO21              =  21,
    ACBLAS_GEMM_ALGO22              =  22,
    ACBLAS_GEMM_ALGO23              =  23,
    ACBLAS_GEMM_DEFAULT_TENSOR_OP   =  99,
    ACBLAS_GEMM_DFALT_TENSOR_OP     =  99,
    ACBLAS_GEMM_ALGO0_TENSOR_OP     =  100,
    ACBLAS_GEMM_ALGO1_TENSOR_OP     =  101,
    ACBLAS_GEMM_ALGO2_TENSOR_OP     =  102,
    ACBLAS_GEMM_ALGO3_TENSOR_OP     =  103,
    ACBLAS_GEMM_ALGO4_TENSOR_OP     =  104,
    ACBLAS_GEMM_ALGO5_TENSOR_OP     =  105,
    ACBLAS_GEMM_ALGO6_TENSOR_OP     =  106,
    ACBLAS_GEMM_ALGO7_TENSOR_OP     =  107,
    ACBLAS_GEMM_ALGO8_TENSOR_OP     =  108,
    ACBLAS_GEMM_ALGO9_TENSOR_OP     =  109,
    ACBLAS_GEMM_ALGO10_TENSOR_OP     =  110,
    ACBLAS_GEMM_ALGO11_TENSOR_OP     =  111,
    ACBLAS_GEMM_ALGO12_TENSOR_OP     =  112,
    ACBLAS_GEMM_ALGO13_TENSOR_OP     =  113,
    ACBLAS_GEMM_ALGO14_TENSOR_OP     =  114,
    ACBLAS_GEMM_ALGO15_TENSOR_OP     =  115
} acblasGemmAlgo_t;


typedef struct acblasContext *acblasHandle_t;


acblasStatus_t ACBLASWINAPI acblasCreate_v2 (acblasHandle_t *handle);
acblasStatus_t ACBLASWINAPI acblasDestroy_v2 (acblasHandle_t handle);
acblasStatus_t ACBLASWINAPI acblasGetVersion_v2(int *version);
acblasStatus_t ACBLASWINAPI acblasGetProperty(
    hggcLibraryPropertyType type,
    int *value
);

acblasStatus_t ACBLASWINAPI __acblasSetVersion(int version);
acblasStatus_t ACBLASWINAPI __acblasCreateWithBackend(
    acblasHandle_t *handle,
    acBackend_t backend
);
acblasStatus_t ACBLASWINAPI __acblasCreateWithFlags(
    acblasHandle_t *handle,
    unsigned flags
);
acblasStatus_t ACBLASWINAPI __acblasSetFlags(
    acblasHandle_t handle,
    unsigned flags
);

acblasStatus_t ACBLASWINAPI acblasSetStream_v2(
    acblasHandle_t handle,
    hggcStream_t streamId
);
acblasStatus_t ACBLASWINAPI acblasGetStream_v2(
    acblasHandle_t handle,
    hggcStream_t *streamId
);

acblasStatus_t ACBLASWINAPI acblasGetMathMode(
    acblasHandle_t handle,
    acblasMath_t *mode
);
acblasStatus_t ACBLASWINAPI acblasSetMathMode(
    acblasHandle_t handle,
    acblasMath_t mathType
);

acblasStatus_t ACBLASWINAPI acblasGetPointerMode_v2(
    acblasHandle_t handle,
    acblasPointerMode_t *mode
);
acblasStatus_t ACBLASWINAPI acblasSetPointerMode_v2(
    acblasHandle_t handle,
    acblasPointerMode_t mode
);

acblasStatus_t ACBLASWINAPI acblasSetWorkspace_v2(
    acblasHandle_t handle,
    void *workspace,
    size_t workspaceSizeInBytes
);

const char * ACBLASWINAPI acblasGetErrorString (acblasStatus_t status);
const char* ACBLASWINAPI acblasGetStatusString(acblasStatus_t status);


acblasStatus_t ACBLASWINAPI acblasSetVector(
    int n,
    int elemSize,
    const void* x,
    int incx,
    void* y,
    int incy
);
acblasStatus_t ACBLASWINAPI acblasGetVector(
    int n,
    int elemSize,
    const void* x,
    int incx,
    void* y,
    int incy
);
acblasStatus_t ACBLASWINAPI acblasSetMatrix(
    int rows,
    int cols,
    int elemSize,
    const void* A,
    int lda,
    void* B,
    int ldb
);
acblasStatus_t ACBLASWINAPI acblasGetMatrix(
    int rows,
    int cols,
    int elemSize,
    const void* A,
    int lda,
    void* B,
    int ldb
);


ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasNrm2Ex(
    acblasHandle_t handle,
    int n,
    const void *x,
    hggcDataType xType,
    int incx,
    void *result,
    hggcDataType resultType,
    hggcDataType executionType
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSnrm2_v2(
    acblasHandle_t handle,
    int n,
    const float *x,
    int incx,
    float *result
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDnrm2_v2(
    acblasHandle_t handle,
    int n,
    const double *x,
    int incx,
    double *result
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDotEx(
    acblasHandle_t handle,
    int n,
    const void *x,
    hggcDataType xType,
    int incx,
    const void *y,
    hggcDataType yType,
    int incy,
    void *result,
    hggcDataType resultType,
    hggcDataType executionType
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSdot_v2(
    acblasHandle_t handle,
    int n,
    const float *x,
    int incx,
    const float *y,
    int incy,
    float *result
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDdot_v2(
    acblasHandle_t handle,
    int n,
    const double *x,
    int incx,
    const double *y,
    int incy,
    double *result
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasAsumEx(
    acblasHandle_t handle,
    int n,
    const void *x,
    hggcDataType xType,
    int incx,
    void *result,
    hggcDataType resultType,
    hggcDataType executionType
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSasum_v2(
    acblasHandle_t handle,
    int n,
    const float *x,
    int incx,
    float *result
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDasum_v2(
    acblasHandle_t handle,
    int n,
    const double *x,
    int incx,
    double *result
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasScalEx(
    acblasHandle_t handle,
    int n,
    const void *alpha,
    hggcDataType alphaType,
    void *x,
    hggcDataType xType,
    int incx,
    hggcDataType executionType
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSscal_v2(
    acblasHandle_t handle,
    int n,
    const float *alpha,
    float *x,
    int incx
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDscal_v2(
    acblasHandle_t handle,
    int n,
    const double *alpha,
    double *x,
    int incx
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasAxpyEx(
    acblasHandle_t handle,
    int n,
    const void *alpha,
    hggcDataType alphaType,
    const void *x,
    hggcDataType xType,
    int incx,
    void *y,
    hggcDataType yType,
    int incy,
    hggcDataType executionType
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSaxpy_v2(
    acblasHandle_t handle,
    int n,
    const float *alpha,
    const float *x,
    int incx,
    float *y,
    int incy
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDaxpy_v2(
    acblasHandle_t handle,
    int n,
    const double *alpha,
    const double *x,
    int incx,
    double *y,
    int incy
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasCopyEx(
    acblasHandle_t handle,
    int n,
    const void *x,
    hggcDataType xType,
    int incx,
    void *y,
    hggcDataType yType,
    int incy
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasScopy_v2(
    acblasHandle_t handle,
    int n,
    const float *x,
    int incx,
    float *y,
    int incy
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDcopy_v2(
    acblasHandle_t handle,
    int n,
    const double *x,
    int incx,
    double *y,
    int incy
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSwapEx(
    acblasHandle_t handle,
    int n,
    void *x,
    hggcDataType xType,
    int incx,
    void *y,
    hggcDataType yType,
    int incy
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSswap_v2(
    acblasHandle_t handle,
    int n,
    float *x,
    int incx,
    float *y,
    int incy
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDswap_v2(
    acblasHandle_t handle,
    int n,
    double *x,
    int incx,
    double *y,
    int incy
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasIamaxEx(
    acblasHandle_t handle,
    int n,
    const void *x,
    hggcDataType xType,
    int incx,
    int *result
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasIsamax_v2(
    acblasHandle_t handle,
    int n,
    const float *x,
    int incx,
    int *result
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasIdamax_v2(
    acblasHandle_t handle,
    int n,
    const double *x,
    int incx,
    int *result
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasIaminEx(
    acblasHandle_t handle,
    int n,
    const void *x,
    hggcDataType xType,
    int incx,
    int *result
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasIsamin_v2(
    acblasHandle_t handle,
    int n,
    const float *x,
    int incx,
    int *result
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasIdamin_v2(
    acblasHandle_t handle,
    int n,
    const double *x,
    int incx,
    int *result
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasRotEx(
    acblasHandle_t handle,
    int n,
    void *x,
    hggcDataType xType,
    int incx,
    void *y,
    hggcDataType yType,
    int incy,
    const void *c,
    const void *s,
    hggcDataType csType,
    hggcDataType executionType
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSrot_v2(
    acblasHandle_t handle,
    int n,
    float *x,
    int incx,
    float *y,
    int incy,
    const float *c,
    const float *s
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDrot_v2(
    acblasHandle_t handle,
    int n,
    double *x,
    int incx,
    double *y,
    int incy,
    const double *c,
    const double *s
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasRotgEx(
    acblasHandle_t handle,
    void *a,
    void *b,
    hggcDataType abType,
    void *c,
    void *s,
    hggcDataType csType,
    hggcDataType executionType
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSrotg_v2(
    acblasHandle_t handle,
    float *a,
    float *b,
    float *c,
    float *s
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDrotg_v2(
    acblasHandle_t handle,
    double *a,
    double *b,
    double *c,
    double *s
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasRotmEx(
    acblasHandle_t handle,
    int n,
    void *x,
    hggcDataType xType,
    int incx,
    void *y,
    hggcDataType yType,
    int incy,
    const void *param,
    hggcDataType paramType,
    hggcDataType executiontype
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSrotm_v2(
    acblasHandle_t handle,
    int n,
    float *x,
    int incx,
    float *y,
    int incy,
    const float *param
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDrotm_v2(
    acblasHandle_t handle,
    int n,
    double *x,
    int incx,
    double *y,
    int incy,
    const double *param
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasRotmgEx(
    acblasHandle_t handle,
    void *d1,
    hggcDataType d1Type,
    void *d2,
    hggcDataType d2Type,
    void *x1,
    hggcDataType x1Type,
    const void *y1,
    hggcDataType y1Type,
    void *param,
    hggcDataType paramType,
    hggcDataType executionType
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSrotmg_v2(
    acblasHandle_t handle,
    float *d1,
    float *d2,
    float *x1,
    const float *y1,
    float *param
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDrotmg_v2(
    acblasHandle_t handle,
    double *d1,
    double *d2,
    double *x1,
    const double *y1,
    double *param
);


ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSgemv_v2(
    acblasHandle_t handle,
    acblasOperation_t trans,
    int m,
    int n,
    const float *alpha,
    const float *A,
    int lda,
    const float *x,
    int incx,
    const float *beta,
    float *y,
    int incy
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDgemv_v2(
    acblasHandle_t handle,
    acblasOperation_t trans,
    int m,
    int n,
    const double *alpha,
    const double *A,
    int lda,
    const double *x,
    int incx,
    const double *beta,
    double *y,
    int incy
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSgemvStridedBatched_v2(
    acblasHandle_t handle,
    acblasOperation_t trans,
    int m,
    int n,
    const float *alpha,
    const float *A,
    int lda,
    long long int strideA,
    const float *x,
    int incx,
    long long int stridex,
    const float *beta,
    float *y,
    int incy,
    long long int stridey,
    int batchCount
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDgemvStridedBatched_v2(
    acblasHandle_t handle,
    acblasOperation_t trans,
    int m,
    int n,
    const double *alpha,
    const double *A,
    int lda,
    long long int strideA,
    const double *x,
    int incx,
    long long int stridex,
    const double *beta,
    double *y,
    int incy,
    long long int stridey,
    int batchCount
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasGemvEx(
    acblasHandle_t handle,
    acblasOperation_t trans,
    int m,
    int n,
    hggcDataType Atype,
    const void *alpha,
    const void *A,
    int lda,
    const void *x,
    int incx,
    const void *beta,
    void *y,
    int incy,
    acblasComputeType_t computeType,
    acblasGemmAlgo_t algo
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSger_v2(
    acblasHandle_t handle,
    int m,
    int n,
    const float* alpha,
    const float* x,
    int incx,
    const float* y,
    int incy,
    float* A,
    int lda
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDger_v2(
    acblasHandle_t handle,
    int m,
    int n,
    const double* alpha,
    const double* x,
    int incx,
    const double* y,
    int incy,
    double* A,
    int lda
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSsyr_v2(
    acblasHandle_t handle,
    acblasFillMode_t uplo,
    int n,
    const float* alpha,
    const float* x,
    int incx,
    float* A,
    int lda
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDsyr_v2(
    acblasHandle_t handle,
    acblasFillMode_t uplo,
    int n,
    const double* alpha,
    const double* x,
    int incx,
    double* A,
    int lda
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSsyr2_v2(
    acblasHandle_t handle,
    acblasFillMode_t uplo,
    int n,
    const float* alpha,
    const float* x,
    int incx,
    const float* y,
    int incy,
    float* A,
    int lda
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDsyr2_v2(
    acblasHandle_t handle,
    acblasFillMode_t uplo,
    int n,
    const double* alpha,
    const double* x,
    int incx,
    const double* y,
    int incy,
    double* A,
    int lda
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSspr_v2(
    acblasHandle_t handle,
    acblasFillMode_t uplo,
    int n,
    const float* alpha,
    const float* x,
    int incx,
    float* AP
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDspr_v2(
    acblasHandle_t handle,
    acblasFillMode_t uplo,
    int n,
    const double* alpha,
    const double* x,
    int incx,
    double* AP
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSspr2_v2(
    acblasHandle_t handle,
    acblasFillMode_t uplo,
    int n,
    const float* alpha,
    const float* x,
    int incx,
    const float* y,
    int incy,
    float* AP
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDspr2_v2(
    acblasHandle_t handle,
    acblasFillMode_t uplo,
    int n,
    const double* alpha,
    const double* x,
    int incx,
    const double* y,
    int incy,
    double* API
);


ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSgemm_v2(
    acblasHandle_t handle,
    acblasOperation_t transa,
    acblasOperation_t transb,
    int m,
    int n,
    int k,
    const float *alpha,
    const float *A,
    int lda,
    const float *B,
    int ldb,
    const float *beta,
    float *C,
    int ldc
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDgemm_v2(
    acblasHandle_t handle,
    acblasOperation_t transa,
    acblasOperation_t transb,
    int m,
    int n,
    int k,
    const double *alpha,
    const double *A,
    int lda,
    const double *B,
    int ldb,
    const double *beta,
    double *C,
    int ldc
);

#if defined(__cplusplus)
ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasHgemm(
    acblasHandle_t handle,
    acblasOperation_t transa,
    acblasOperation_t transb,
    int m,
    int n,
    int k,
    const __half* alpha,
    const __half* A,
    int lda,
    const __half* B,
    int ldb,
    const __half* beta,
    __half* C,
    int ldc
);
#endif

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSgemmEx(
    acblasHandle_t handle,
    acblasOperation_t transa,
    acblasOperation_t transb,
    int m,
    int n,
    int k,
    const float *alpha,
    const void *A,
    hggcDataType Atype,
    int lda,
    const void *B,
    hggcDataType Btype,
    int ldb,
    const float *beta,
    void *C,
    hggcDataType Ctype,
    int ldc
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasGemmEx(
    acblasHandle_t handle,
    acblasOperation_t transa,
    acblasOperation_t transb,
    int m,
    int n,
    int k,
    const void *alpha,
    const void *A,
    hggcDataType Atype,
    int lda,
    const void *B,
    hggcDataType Btype,
    int ldb,
    const void *beta,
    void *C,
    hggcDataType Ctype,
    int ldc,
    acblasComputeType_t computeType,
    acblasGemmAlgo_t algo
);


ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasStrsm_v2(
    acblasHandle_t handle,
    acblasSideMode_t side,
    acblasFillMode_t uplo,
    acblasOperation_t trans,
    acblasDiagType_t diag,
    int m,
    int n,
    const float* alpha,
    const float* A,
    int lda,
    float* B,
    int ldb
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDtrsm_v2(
    acblasHandle_t handle,
    acblasSideMode_t side,
    acblasFillMode_t uplo,
    acblasOperation_t trans,
    acblasDiagType_t diag,
    int m,
    int n,
    const double* alpha,
    const double* A,
    int lda,
    double* B,
    int ldb
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasStrsmBatched(
    acblasHandle_t handle,
    acblasSideMode_t side,
    acblasFillMode_t uplo,
    acblasOperation_t trans,
    acblasDiagType_t diag,
    int m,
    int n,
    const float* alpha,
    const float *const A[],
    int lda,
    float *const B[],
    int ldb,
    int batchCount
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDtrsmBatched(
    acblasHandle_t handle,
    acblasSideMode_t side,
    acblasFillMode_t uplo,
    acblasOperation_t trans,
    acblasDiagType_t diag,
    int m,
    int n,
    const double* alpha,
    const double *const A[],
    int lda,
    double *const B[],
    int ldb,
    int batchCount
);


ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSgeam(
    acblasHandle_t handle,
    acblasOperation_t transa,
    acblasOperation_t transb,
    int m,
    int n,
    const float *alpha,
    const float *A,
    int lda,
    const float *beta,
    const float *B,
    int ldb,
    float *C,
    int ldc
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDgeam(
    acblasHandle_t handle,
    acblasOperation_t transa,
    acblasOperation_t transb,
    int m,
    int n,
    const double *alpha,
    const double *A,
    int lda,
    const double *beta,
    const double *B,
    int ldb,
    double *C,
    int ldc
);


#if defined(__cplusplus)
ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasHgemmBatched(
    acblasHandle_t handle,
    acblasOperation_t transa,
    acblasOperation_t transb,
    int m,
    int n,
    int k,
    const __half* alpha,
    const __half* const Aarray[],
    int lda,
    const __half* const Barray[],
    int ldb,
    const __half* beta,
    __half* const Carray[],
    int ldc,
    int batchCount
);
#endif

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSgemmBatched(
    acblasHandle_t handle,
    acblasOperation_t transa,
    acblasOperation_t transb,
    int m,
    int n,
    int k,
    const float *alpha,
    const float *const Aarray[],
    int lda,
    const float *const Barray[],
    int ldb,
    const float *beta,
    float *const Carray[],
    int ldc,
    int batchCount
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDgemmBatched(
    acblasHandle_t handle,
    acblasOperation_t transa,
    acblasOperation_t transb,
    int m,
    int n,
    int k,
    const double *alpha,
    const double *const Aarray[],
    int lda,
    const double *const Barray[],
    int ldb,
    const double *beta,
    double *const Carray[],
    int ldc,
    int batchCount
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasGemmBatchedEx(
    acblasHandle_t handle,
    acblasOperation_t transa,
    acblasOperation_t transb,
    int m,
    int n,
    int k,
    const void *alpha,
    const void *const Aarray[],
    hggcDataType Atype,
    int lda,
    const void *const Barray[],
    hggcDataType Btype,
    int ldb,
    const void *beta,
    void *const Carray[],
    hggcDataType Ctype,
    int ldc,
    int batchCount,
    acblasComputeType_t computeType,
    acblasGemmAlgo_t algo
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSgemmStridedBatched(
    acblasHandle_t handle,
    acblasOperation_t transa,
    acblasOperation_t transb,
    int m,
    int n,
    int k,
    const float *alpha,
    const float *A,
    int lda,
    long long int strideA,
    const float *B,
    int ldb,
    long long int strideB,
    const float *beta,
    float *C,
    int ldc,
    long long int strideC,
    int batchCount
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDgemmStridedBatched(
    acblasHandle_t handle,
    acblasOperation_t transa,
    acblasOperation_t transb,
    int m,
    int n,
    int k,
    const double *alpha,
    const double *A,
    int lda,
    long long int strideA,
    const double *B,
    int ldb,
    long long int strideB,
    const double *beta,
    double *C,
    int ldc,
    long long int strideC,
    int batchCount
);

#if defined(__cplusplus)
ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasHgemmStridedBatched(
    acblasHandle_t handle,
    acblasOperation_t transa,
    acblasOperation_t transb,
    int m,
    int n,
    int k,
    const __half* alpha,
    const __half* A,
    int lda,
    long long int strideA,
    const __half* B,
    int ldb,
    long long int strideB,
    const __half* beta,
    __half* C,
    int ldc,
    long long int strideC,
    int batchCount
);
#endif

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasGemmStridedBatchedEx(
    acblasHandle_t handle,
    acblasOperation_t transa,
    acblasOperation_t transb,
    int m,
    int n,
    int k,
    const void *alpha,
    const void *A,
    hggcDataType Atype,
    int lda,
    long long int strideA,
    const void *B,
    hggcDataType Btype,
    int ldb,
    long long int strideB,
    const void *beta,
    void *C,
    hggcDataType Ctype,
    int ldc,
    long long int strideC,
    int batchCount,
    acblasComputeType_t computeType,
    acblasGemmAlgo_t algo
);


ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSgetrfBatched(
    acblasHandle_t handle,
    int n,
    float *const A[],
    int lda,
    int *P,
    int *info,
    int batchSize
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDgetrfBatched(
    acblasHandle_t handle,
    int n,
    double *const A[],
    int lda,
    int *P,
    int *info,
    int batchSize
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSgetriBatched(
    acblasHandle_t handle,
    int n,
    const float* const A[],
    int lda,
    const int* P,
    float* const C[],
    int ldc,
    int* info,
    int batchSize
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSgetrsBatched(
    acblasHandle_t handle,
    acblasOperation_t trans,
    int n,
    int nrhs,
    const float *const Aarray[],
    int lda,
    const int *devIpiv,
    float *const Barray[],
    int ldb,
    int *info,
    int batchSize
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDgetrsBatched(
    acblasHandle_t handle,
    acblasOperation_t trans,
    int n,
    int nrhs,
    const double *const Aarray[],
    int lda,
    const int *devIpiv,
    double *const Barray[],
    int ldb,
    int *info,
    int batchSize
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSgeqrfBatched(
    acblasHandle_t handle,
    int m,
    int n,
    float *const Aarray[],
    int lda,
    float *const TauArray[],
    int *info,
    int batchSize
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDgeqrfBatched(
    acblasHandle_t handle,
    int m,
    int n,
    double *const Aarray[],
    int lda,
    double *const TauArray[],
    int *info,
    int batchSize
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasSgelsBatched(
    acblasHandle_t handle,
    acblasOperation_t trans,
    int m,
    int n,
    int nrhs,
    float *const Aarray[],
    int lda,
    float *const Carray[],
    int ldc,
    int *info,
    int *devInfoArray,
    int batchSize
);

ACBLASAPI acblasStatus_t ACBLASWINAPI
acblasDgelsBatched(
    acblasHandle_t handle,
    acblasOperation_t trans,
    int m,
    int n,
    int nrhs,
    double *const Aarray[],
    int lda,
    double *const Carray[],
    int ldc,
    int *info,
    int *devInfoArray,
    int batchSize
);


acblasStatus_t ACBLASWINAPI __acblasGetInternalFuncTable(void* ptable);

#if defined(__cplusplus)
}
#endif

#endif
