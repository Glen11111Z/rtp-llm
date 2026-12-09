#pragma once

#ifndef ACBLASAPI
#ifdef __CUDACC__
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
#endif /* __cplusplus */

/** Opaque structure holding ACBLASLT context
 */
typedef struct acblasLtContext* acblasLtHandle_t;

acblasStatus_t ACBLASWINAPI acblasLtCreate(acblasLtHandle_t* lightHandle);

acblasStatus_t ACBLASWINAPI __acblasLtCreateWithFlags(acblasLtHandle_t* lightHandle, unsigned flags);

acblasStatus_t ACBLASWINAPI __acblasLtSetFlags(acblasLtHandle_t* lightHandle, unsigned flags);

acblasStatus_t ACBLASWINAPI __acblasLtCreateWithBackend(acblasLtHandle_t* lightHandle, acBackend_t backend);

acblasStatus_t ACBLASWINAPI acblasLtDestroy(acblasLtHandle_t lightHandle);

// const char* ACBLASWINAPI acblasLtGetStatusName(acblasStatus_t status);
//
// const char* ACBLASWINAPI acblasLtGetStatusString(acblasStatus_t status);
//
// size_t ACBLASWINAPI acblasLtGetVersion(void);

// size_t ACBLASWINAPI acblasLtGetCudartVersion(void);

// acblasStatus_t ACBLASWINAPI acblasLtGetProperty(hggcLibraryPropertyType type, int* value);

/** Semi-opaque descriptor for matrix memory layout
 */
typedef struct {
  uint64_t data[8];
} acblasLtMatrixLayoutOpaque_t;

/** Opaque descriptor for matrix memory layout
 */
typedef acblasLtMatrixLayoutOpaque_t* acblasLtMatrixLayout_t;

/** Semi-opaque algorithm descriptor (to avoid complicated alloc/free schemes)
 *
 * This structure can be trivially serialized and later restored for use with the same version of acblas library to save
 * on selecting the right configuration again.
 */
typedef struct {
  uint64_t data[8];
} acblasLtMatmulAlgo_t;

/** Semi-opaque descriptor for acblasLtMatmul() operation details
 */
typedef struct {
  uint64_t data[23]; // TODO: need to check if can accomodate struct acblasMatmulDesc
} acblasLtMatmulDescOpaque_t;

/** Opaque descriptor for acblasLtMatmul() operation details
 */
typedef acblasLtMatmulDescOpaque_t* acblasLtMatmulDesc_t;

// /** Semi-opaque descriptor for acblasLtMatrixTransform() operation details
//  */
typedef struct {
  uint64_t data[8];
} acblasLtMatrixTransformDescOpaque_t;

// /** Opaque descriptor for acblasLtMatrixTransform() operation details
//  */
typedef acblasLtMatrixTransformDescOpaque_t* acblasLtMatrixTransformDesc_t;

/** Semi-opaque descriptor for acblasLtMatmulPreference() operation details
 */
typedef struct {
  uint64_t data[9];
} acblasLtMatmulPreferenceOpaque_t;

/** Opaque descriptor for acblasLtMatmulAlgoGetHeuristic() configuration
 */
typedef acblasLtMatmulPreferenceOpaque_t* acblasLtMatmulPreference_t;

/** Tile size (in C/D matrix Rows x Cols)
 *
 * General order of tile IDs is sorted by size first and by first dimension second.
 */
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

/** Size and number of stages in which elements are read into shared memory
 *
 * General order of stages IDs is sorted by stage size first and by number of stages second.
 */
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

/** Pointer mode to use for alpha/beta */
typedef enum {
  /** matches ACBLAS_POINTER_MODE_HOST, pointer targets a single value host memory */
  ACBLASLT_POINTER_MODE_HOST = ACBLAS_POINTER_MODE_HOST,
  /** matches ACBLAS_POINTER_MODE_DEVICE, pointer targets a single value device memory */
  ACBLASLT_POINTER_MODE_DEVICE = ACBLAS_POINTER_MODE_DEVICE,
  /** pointer targets an array in device memory */
  ACBLASLT_POINTER_MODE_DEVICE_VECTOR = 2,
  /** alpha pointer targets an array in device memory, beta is zero. Note:
     ACBLASLT_MATMUL_DESC_ALPHA_VECTOR_BATCH_STRIDE is not supported, must be 0. */
  ACBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_ZERO = 3,
  /** alpha pointer targets an array in device memory, beta is a single value in host memory. */
  ACBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST = 4,
} acblasLtPointerMode_t;

/** Mask to define and query pointer mode capability */
typedef enum {
  /** no initial filtering is performed when querying pointer mode capabilities, will use gemm pointer mode defined in
     operation description **/
  ACBLASLT_POINTER_MODE_MASK_NO_FILTERING = 0,
  /** see ACBLASLT_POINTER_MODE_HOST */
  ACBLASLT_POINTER_MODE_MASK_HOST = 1,
  /** see ACBLASLT_POINTER_MODE_DEVICE */
  ACBLASLT_POINTER_MODE_MASK_DEVICE = 2,
  /** see ACBLASLT_POINTER_MODE_DEVICE_VECTOR */
  ACBLASLT_POINTER_MODE_MASK_DEVICE_VECTOR = 4,
  /** see ACBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_ZERO */
  ACBLASLT_POINTER_MODE_MASK_ALPHA_DEVICE_VECTOR_BETA_ZERO = 8,
  /** see ACBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST */
  ACBLASLT_POINTER_MODE_MASK_ALPHA_DEVICE_VECTOR_BETA_HOST = 16,
} acblasLtPointerModeMask_t;

/** Implementation details that may affect numerical behavior of algorithms. */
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

/** Execute matrix multiplication (D = alpha * op(A) * op(B) + beta * C).
 *
 * \retval     ACBLAS_STATUS_NOT_INITIALIZED   if acblasLt handle has not been initialized
 * \retval     ACBLAS_STATUS_INVALID_VALUE     if parameters are in conflict or in an impossible configuration; e.g.
 *                                             when workspaceSizeInBytes is less than workspace required by configured
 *                                             algo
 * \retval     ACBLAS_STATUS_NOT_SUPPORTED     if current implementation on selected device doesn't support configured
 *                                             operation
 * \retval     ACBLAS_STATUS_ARCH_MISMATCH     if configured operation cannot be run using selected device
 * \retval     ACBLAS_STATUS_EXECUTION_FAILED  if cuda reported execution error from the device
 * \retval     ACBLAS_STATUS_SUCCESS           if the operation completed successfully
 */
acblasStatus_t ACBLASWINAPI acblasLtMatmul(acblasLtHandle_t lightHandle,
                                           acblasLtMatmulDesc_t computeDesc,
                                           const void* alpha, /* host or device pointer */
                                           const void* A,
                                           acblasLtMatrixLayout_t Adesc,
                                           const void* B,
                                           acblasLtMatrixLayout_t Bdesc,
                                           const void* beta, /* host or device pointer */
                                           const void* C,
                                           acblasLtMatrixLayout_t Cdesc,
                                           void* D,
                                           acblasLtMatrixLayout_t Ddesc,
                                           const acblasLtMatmulAlgo_t* algo,
                                           void* workspace,
                                           size_t workspaceSizeInBytes,
                                           hggcStream_t stream);

/** Matrix layout conversion helper (C = alpha * op(A) + beta * op(B))
 *
 * Can be used to change memory order of data or to scale and shift the values.
 *
 * \retval     ACBLAS_STATUS_NOT_INITIALIZED   if acblasLt handle has not been initialized
 * \retval     ACBLAS_STATUS_INVALID_VALUE     if parameters are in conflict or in an impossible configuration; e.g.
 *                                             when A is not NULL, but Adesc is NULL
 * \retval     ACBLAS_STATUS_NOT_SUPPORTED     if current implementation on selected device doesn't support configured
 *                                             operation
 * \retval     ACBLAS_STATUS_ARCH_MISMATCH     if configured operation cannot be run using selected device
 * \retval     ACBLAS_STATUS_EXECUTION_FAILED  if cuda reported execution error from the device
 * \retval     ACBLAS_STATUS_SUCCESS           if the operation completed successfully
 */
acblasStatus_t ACBLASWINAPI acblasLtMatrixTransform(acblasLtHandle_t lightHandle,
                                                    acblasLtMatrixTransformDesc_t transformDesc,
                                                    const void* alpha, /* host or device pointer */
                                                    const void* A,
                                                    acblasLtMatrixLayout_t Adesc,
                                                    const void* beta, /* host or device pointer */
                                                    const void* B,
                                                    acblasLtMatrixLayout_t Bdesc,
                                                    void* C,
                                                    acblasLtMatrixLayout_t Cdesc,
                                                    hggcStream_t stream);

/* ---------------------------------------------------------------------------------------*/
/* Helper functions for acblasLtMatrixLayout_t */
/* ---------------------------------------------------------------------------------------*/

/** Enum for data ordering */
typedef enum {
  /** Column-major
   *
   * Leading dimension is the stride (in elements) to the beginning of next column in memory.
   */
  ACBLASLT_ORDER_COL = 0,
  /** Row major
   *
   * Leading dimension is the stride (in elements) to the beginning of next row in memory.
   */
  ACBLASLT_ORDER_ROW = 1,
  /** Column-major ordered tiles of 32 columns.
   *
   * Leading dimension is the stride (in elements) to the beginning of next group of 32-columns. E.g. if matrix has 33
   * columns and 2 rows, ld must be at least (32) * 2 = 64.
   */
  ACBLASLT_ORDER_COL32 = 2,
  /** Column-major ordered tiles of composite tiles with total 32 columns and 8 rows, tile composed of interleaved
   * inner tiles of 4 columns within 4 even or odd rows in an alternating pattern.
   *
   * Leading dimension is the stride (in elements) to the beginning of the first 32 column x 8 row tile for the next
   * 32-wide group of columns. E.g. if matrix has 33 columns and 1 row, ld must be at least (32 * 8) * 1 = 256.
   */
  ACBLASLT_ORDER_COL4_4R2_8C = 3,
  /** Column-major ordered tiles of composite tiles with total 32 columns ands 32 rows.
   * Element offset within the tile is calculated as (((row%8)/2*4+row/8)*2+row%2)*32+col.
   *
   * Leading dimension is the stride (in elements) to the beginning of the first 32 column x 32 row tile for the next
   * 32-wide group of columns. E.g. if matrix has 33 columns and 1 row, ld must be at least (32*32)*1 = 1024.
   */
  ACBLASLT_ORDER_COL32_2R_4R4 = 4,

} acblasLtOrder_t;

/** Attributes of memory layout */
typedef enum {
  /** Data type, see hggcDataType.
   *
   * uint32_t
   */
  ACBLASLT_MATRIX_LAYOUT_TYPE = 0,

  /** Memory order of the data, see acblasLtOrder_t.
   *
   * int32_t, default: ACBLASLT_ORDER_COL
   */
  ACBLASLT_MATRIX_LAYOUT_ORDER = 1,

  /** Number of rows.
   *
   * Usually only values that can be expressed as int32_t are supported.
   *
   * uint64_t
   */
  ACBLASLT_MATRIX_LAYOUT_ROWS = 2,

  /** Number of columns.
   *
   * Usually only values that can be expressed as int32_t are supported.
   *
   * uint64_t
   */
  ACBLASLT_MATRIX_LAYOUT_COLS = 3,

  /** Matrix leading dimension.
   *
   * For ACBLASLT_ORDER_COL this is stride (in elements) of matrix column, for more details and documentation for
   * other memory orders see documentation for acblasLtOrder_t values.
   *
   * Currently only non-negative values are supported, must be large enough so that matrix memory locations are not
   * overlapping (e.g. greater or equal to ACBLASLT_MATRIX_LAYOUT_ROWS in case of ACBLASLT_ORDER_COL).
   *
   * int64_t;
   */
  ACBLASLT_MATRIX_LAYOUT_LD = 4,

  /** Number of matmul operations to perform in the batch.
   *
   * See also ACBLASLT_ALGO_CAP_STRIDED_BATCH_SUPPORT
   *
   * int32_t, default: 1
   */
  ACBLASLT_MATRIX_LAYOUT_BATCH_COUNT = 5,

  /** Stride (in elements) to the next matrix for strided batch operation.
   *
   * When matrix type is planar-complex (ACBLASLT_MATRIX_LAYOUT_PLANE_OFFSET != 0), batch stride
   * is interpreted by acblasLtMatmul() in number of real valued sub-elements. E.g. for data of type HGGC_C_16F,
   * offset of 1024B is encoded as a stride of value 512 (since each element of the real and imaginary matrices
   * is a 2B (16bit) floating point type).
   *
   * NOTE: A bug in acblasLtMatrixTransform() causes it to interpret the batch stride for a planar-complex matrix
   * as if it was specified in number of complex elements. Therefore an offset of 1024B must be encoded as stride
   * value 256 when calling acblasLtMatrixTransform() (each complex element is 4B with real and imaginary values 2B
   * each). This behavior is expected to be corrected in the next major acblas version.
   *
   * int64_t, default: 0
   */
  ACBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET = 6,

  /** Stride (in bytes) to the imaginary plane for planar complex layout.
   *
   * int64_t, default: 0 - 0 means that layout is regular (real and imaginary parts of complex numbers are interleaved
   * in memory in each element)
   */
  ACBLASLT_MATRIX_LAYOUT_PLANE_OFFSET = 7,
} acblasLtMatrixLayoutAttribute_t;

// /** Internal. Do not use directly.
//  */
acblasStatus_t ACBLASWINAPI acblasLtMatrixLayoutInit_internal(  //
    acblasLtMatrixLayout_t matLayout,
    size_t size,
    hggcDataType type,
    uint64_t rows,
    uint64_t cols,
    int64_t ld);
//
// /** Initialize matrix layout descriptor in pre-allocated space.
//  *
//  * \retval     ACBLAS_STATUS_ALLOC_FAILED  if size of the pre-allocated space is insufficient
//  * \retval     ACBLAS_STATUS_SUCCESS       if desciptor was created successfully
//  */
static inline acblasStatus_t acblasLtMatrixLayoutInit(
    acblasLtMatrixLayout_t matLayout, hggcDataType type, uint64_t rows, uint64_t cols, int64_t ld) {
  return acblasLtMatrixLayoutInit_internal(matLayout, sizeof(*matLayout), type, rows, cols, ld);
}

/** Create new matrix layout descriptor.
 *
 * \retval     ACBLAS_STATUS_ALLOC_FAILED  if memory could not be allocated
 * \retval     ACBLAS_STATUS_SUCCESS       if desciptor was created successfully
 */
acblasStatus_t ACBLASWINAPI acblasLtMatrixLayoutCreate(  //
    acblasLtMatrixLayout_t* matLayout,
    hggcDataType type,
    uint64_t rows,
    uint64_t cols,
    int64_t ld);

/** Destroy matrix layout descriptor.
 *
 * \retval     ACBLAS_STATUS_SUCCESS  if operation was successful
 */
acblasStatus_t ACBLASWINAPI acblasLtMatrixLayoutDestroy(acblasLtMatrixLayout_t matLayout);

/** Set matrix layout descriptor attribute.
 *
 * \param[in]  matLayout    The descriptor
 * \param[in]  attr         The attribute
 * \param[in]  buf          memory address containing the new value
 * \param[in]  sizeInBytes  size of buf buffer for verification (in bytes)
 *
 * \retval     ACBLAS_STATUS_INVALID_VALUE  if buf is NULL or sizeInBytes doesn't match size of internal storage for
 *                                          selected attribute
 * \retval     ACBLAS_STATUS_SUCCESS        if attribute was set successfully
 */
acblasStatus_t ACBLASWINAPI acblasLtMatrixLayoutSetAttribute(  //
    acblasLtMatrixLayout_t matLayout,
    acblasLtMatrixLayoutAttribute_t attr,
    const void* buf,
    size_t sizeInBytes);

/** Get matrix layout descriptor attribute.
 *
 * \param[in]  matLayout    The descriptor
 * \param[in]  attr         The attribute
 * \param[out] buf          memory address containing the new value
 * \param[in]  sizeInBytes  size of buf buffer for verification (in bytes)
 * \param[out] sizeWritten  only valid when return value is ACBLAS_STATUS_SUCCESS. If sizeInBytes is non-zero: number of
 *                          bytes actually written, if sizeInBytes is 0: number of bytes needed to write full contents
 *
 * \retval     ACBLAS_STATUS_INVALID_VALUE  if sizeInBytes is 0 and sizeWritten is NULL, or if  sizeInBytes is non-zero
 *                                          and buf is NULL or sizeInBytes doesn't match size of internal storage for
 *                                          selected attribute
 * \retval     ACBLAS_STATUS_SUCCESS        if attribute's value was successfully written to user memory
 */
acblasStatus_t ACBLASWINAPI acblasLtMatrixLayoutGetAttribute(  //
    acblasLtMatrixLayout_t matLayout,
    acblasLtMatrixLayoutAttribute_t attr,
    void* buf,
    size_t sizeInBytes,
    size_t* sizeWritten);

/* ---------------------------------------------------------------------------------------*/
/* Helper functions for acblasLtMatmulDesc_t */
/* ---------------------------------------------------------------------------------------*/

/** Matmul descriptor attributes to define details of the operation. */
typedef enum {
  /** Compute type, see hggcDataType. Defines data type used for multiply and accumulate operations and the
   * accumulator during matrix multiplication.
   *
   * int32_t
   */
  ACBLASLT_MATMUL_DESC_COMPUTE_TYPE = 0,

  /** Scale type, see hggcDataType. Defines data type of alpha and beta. Accumulator and value from matrix C are
   * typically converted to scale type before final scaling. Value is then converted from scale type to type of matrix
   * D before being stored in memory.
   *
   * int32_t, default: same as ACBLASLT_MATMUL_DESC_COMPUTE_TYPE
   */
  ACBLASLT_MATMUL_DESC_SCALE_TYPE = 1,

  /** Pointer mode of alpha and beta, see acblasLtPointerMode_t. When ACBLASLT_POINTER_MODE_DEVICE_VECTOR is in use,
   * alpha/beta vector lenghts must match number of output matrix rows.
   *
   * int32_t, default: ACBLASLT_POINTER_MODE_HOST
   */
  ACBLASLT_MATMUL_DESC_POINTER_MODE = 2,

  /** Transform of matrix A, see acblasOperation_t.
   *
   * int32_t, default: ACBLAS_OP_N
   */
  ACBLASLT_MATMUL_DESC_TRANSA = 3,

  /** Transform of matrix B, see acblasOperation_t.
   *
   * int32_t, default: ACBLAS_OP_N
   */
  ACBLASLT_MATMUL_DESC_TRANSB = 4,

  /** Transform of matrix C, see acblasOperation_t.
   *
   * Currently only ACBLAS_OP_N is supported.
   *
   * int32_t, default: ACBLAS_OP_N
   */
  ACBLASLT_MATMUL_DESC_TRANSC = 5,

  /** Matrix fill mode, see acblasFillMode_t.
   *
   * int32_t, default: ACBLAS_FILL_MODE_FULL
   */
  ACBLASLT_MATMUL_DESC_FILL_MODE = 6,

  /** Epilogue function, see acblasLtEpilogue_t.
   *
   * uint32_t, default: ACBLASLT_EPILOGUE_DEFAULT
   */
  ACBLASLT_MATMUL_DESC_EPILOGUE = 7,

  /** Bias or bias gradient vector pointer in the device memory.
   *
   * Bias case. See ACBLASLT_EPILOGUE_BIAS.
   * Bias vector elements are the same type as
   * the output elements (Ctype) with the exception of IMMA kernels with computeType=HGGC_R_32I and Ctype=HGGC_R_8I
   * where the bias vector elements are the same type as alpha, beta (ACBLASLT_MATMUL_DESC_SCALE_TYPE=HGGC_R_32F).
   * Bias vector length must match matrix D rows count.
   *
   * Bias gradient case. See ACBLASLT_EPILOGUE_DRELU_BGRAD and ACBLASLT_EPILOGUE_DGELU_BGRAD.
   * Bias gradient vector elements are the same type as the output elements
   * (Ctype) with the exception of IMMA kernels (see above).
   *
   * Routines that don't dereference this pointer, like acblasLtMatmulAlgoGetHeuristic()
   * depend on its value to determine expected pointer alignment.
   *
   * Bias case: const void *, default: NULL
   * Bias gradient case: void *, default: NULL
   */
  ACBLASLT_MATMUL_DESC_BIAS_POINTER = 8,

  /** Batch stride for bias or bias gradient vector.
   *
   * Used together with ACBLASLT_MATMUL_DESC_BIAS_POINTER when matrix D's ACBLASLT_MATRIX_LAYOUT_BATCH_COUNT > 1.
   *
   * int64_t, default: 0
   */
  ACBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE = 10,

  /** Pointer for epilogue auxiliary buffer.
   *
   * - Output vector for ReLu bit-mask in forward pass when ACBLASLT_EPILOGUE_RELU_AUX
   *   or ACBLASLT_EPILOGUE_RELU_AUX_BIAS epilogue is used.
   * - Input vector for ReLu bit-mask in backward pass when
   *   ACBLASLT_EPILOGUE_DRELU_BGRAD epilogue is used.
   *
   * - Output of GELU input matrix in forward pass when
   *   ACBLASLT_EPILOGUE_GELU_AUX_BIAS epilogue is used.
   * - Input of GELU input matrix for backward pass when
   *   ACBLASLT_EPILOGUE_DGELU_BGRAD epilogue is used.
   *
   * GELU input matrix elements type is the same as the type of elements of
   * the output matrix.
   *
   * Routines that don't dereference this pointer, like acblasLtMatmulAlgoGetHeuristic()
   * depend on its value to determine expected pointer alignment.
   *
   * Requires setting ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD attribute.
   *
   * Forward pass: void *, default: NULL
   * Backward pass: const void *, default: NULL
   */
  ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER = 11,

  /** Leading dimension for epilogue auxiliary buffer.
   *
   * - ReLu bit-mask matrix leading dimension in elements (i.e. bits)
   *   when ACBLASLT_EPILOGUE_RELU_AUX, ACBLASLT_EPILOGUE_RELU_AUX_BIAS or ACBLASLT_EPILOGUE_DRELU_BGRAD epilogue is
   * used. Must be divisible by 128 and be no less than the number of rows in the output matrix.
   *
   * - GELU input matrix leading dimension in elements
   *   when ACBLASLT_EPILOGUE_GELU_AUX_BIAS or ACBLASLT_EPILOGUE_DGELU_BGRAD epilogue used.
   *   Must be divisible by 8 and be no less than the number of rows in the output matrix.
   *
   * int64_t, default: 0
   */
  ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD = 12,

  /** Batch stride for epilogue auxiliary buffer.
   *
   * - ReLu bit-mask matrix batch stride in elements (i.e. bits)
   *   when ACBLASLT_EPILOGUE_RELU_AUX, ACBLASLT_EPILOGUE_RELU_AUX_BIAS or ACBLASLT_EPILOGUE_DRELU_BGRAD epilogue is
   * used. Must be divisible by 128.
   *
   * - GELU input matrix batch stride in elements
   *   when ACBLASLT_EPILOGUE_GELU_AUX_BIAS or ACBLASLT_EPILOGUE_DGELU_BGRAD epilogue used.
   *   Must be divisible by 8.
   *
   * int64_t, default: 0
   */
  ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE = 13,

  /** Batch stride for alpha vector.
   *
   * Used together with ACBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST when matrix D's
   * ACBLASLT_MATRIX_LAYOUT_BATCH_COUNT > 1. If ACBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_ZERO is set then
   * ACBLASLT_MATMUL_DESC_ALPHA_VECTOR_BATCH_STRIDE must be set to 0 as this mode doesnt supported batched alpha vector.
   *
   * int64_t, default: 0
   */
  ACBLASLT_MATMUL_DESC_ALPHA_VECTOR_BATCH_STRIDE = 14,


  /** Number of SMs to target for parallel execution. Optimizes heuristics for execution on a different number of SMs
   *  when user expects a concurrent stream to be using some of the device resources.
   *
   *  int32_t, default: 0 - use the number reported by the device.
   */
  ACBLASLT_MATMUL_DESC_SM_COUNT_TARGET = 15,

  /** Device pointer to the scale factor value that converts data in matrix A to the compute data type range.
   *
   *  The scaling factor value must have the same type as the compute type.
   *
   *  If not specified, or set to NULL, the scaling factor is assumed to be 1.
   *
   *  If set for an unsupported matrix data, scale, and compute type combination, calling cublasLtMatmul()
   *  will return CUBLAS_INVALID_VALUE.
   *
   *  const void *, default: NULL
   */
  ACBLASLT_MATMUL_DESC_A_SCALE_POINTER = 17,

  /** Device pointer to the scale factor value to convert data in matrix B to compute data type range.
   *
   *  The scaling factor value must have the same type as the compute type.
   *
   *  If not specified, or set to NULL, the scaling factor is assumed to be 1.
   *
   *  If set for an unsupported matrix data, scale, and compute type combination, calling cublasLtMatmul()
   *  will return CUBLAS_INVALID_VALUE.
   *
   *  const void *, default: NULL
   */
  ACBLASLT_MATMUL_DESC_B_SCALE_POINTER = 18,

  /** Device pointer to the scale factor value to convert data in matrix C to compute data type range.
   *
   *  The scaling factor value must have the same type as the compute type.
   *
   *  If not specified, or set to NULL, the scaling factor is assumed to be 1.
   *
   *  If set for an unsupported matrix data, scale, and compute type combination, calling cublasLtMatmul()
   *  will return CUBLAS_INVALID_VALUE.
   *
   *  const void *, default: NULL
   */
  ACBLASLT_MATMUL_DESC_C_SCALE_POINTER = 19,

  /** Device pointer to the scale factor value to convert data in matrix D to compute data type range.
   *
   *  The scaling factor value must have the same type as the compute type.
   *
   *  If not specified, or set to NULL, the scaling factor is assumed to be 1.
   *
   *  If set for an unsupported matrix data, scale, and compute type combination, calling cublasLtMatmul()
   *  will return CUBLAS_INVALID_VALUE.
   *
   *  const void *, default: NULL
   */
  ACBLASLT_MATMUL_DESC_D_SCALE_POINTER = 20,

  /** Device pointer to the memory location that on completion will be set to the maximum of absolute values in the
   *  output matrix.
   *
   *  The computed value has the same type as the compute type.
   *
   *  If not specified or set to NULL, the maximum absolute value is not computed. If set for an unsupported matrix
   *  data, scale, and compute type combination, calling cublasLtMatmul() will return CUBLAS_INVALID_VALUE.
   *
   *  void *, default: NULL
   */
  ACBLASLT_MATMUL_DESC_AMAX_D_POINTER = 21,

  /** Type of the data to be stored to the memory pointed to by ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER.
   *
   *  If unset, the data type defaults to the type of elements of the output matrix with some exceptions, see details
   * below.
   *
   *  ReLu uses a bit-mask.
   *
   *  GELU input matrix elements type is the same as the type of elements of
   *  the output matrix with some exceptions, see details below.
   *
   *  For fp8 kernels with output type HGGC_R_8F_E4M3 the aux data type can be HGGC_R_8F_E4M3 or HGGC_R_16F with some
   *  restrictions.  See https://docs.nvidia.com/cuda/cublas/index.html#cublasLtMatmulDescAttributes_t for more details.
   *
   *  If set for an unsupported matrix data, scale, and compute type combination, calling cublasLtMatmul()
   *  will return CUBLAS_INVALID_VALUE.
   *
   *  int32_t based on hggcDataType, default: -1
   */
  ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE = 22,

  /** Device pointer to the scaling factor value to convert results from compute type data range to storage
   *  data range in the auxiliary matrix that is set via ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER.
   *
   *  The scaling factor value must have the same type as the compute type.
   *
   *  If not specified, or set to NULL, the scaling factor is assumed to be 1. If set for an unsupported matrix data,
   *  scale, and compute type combination, calling cublasLtMatmul() will return CUBLAS_INVALID_VALUE.
   *
   *  void *, default: NULL
   */
  ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER = 23,

  /** Device pointer to the memory location that on completion will be set to the maximum of absolute values in the
   *  buffer that is set via ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER.
   *
   *  The computed value has the same type as the compute type.
   *
   *  If not specified or set to NULL, the maximum absolute value is not computed. If set for an unsupported matrix
   *  data, scale, and compute type combination, calling cublasLtMatmul() will return CUBLAS_INVALID_VALUE.
   *
   *  void *, default: NULL
   */
  ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_AMAX_POINTER = 24,

  /** Flag for managing fp8 fast accumulation mode.
   *  When enabled, problem execution might be faster but at the cost of lower accuracy because intermediate results
   *  will not periodically be promoted to a higher precision.
   *
   *  int8_t, default: 0 - fast accumulation mode is disabled.
   */
  ACBLASLT_MATMUL_DESC_FAST_ACCUM = 25,

  /** Type of bias or bias gradient vector in the device memory.
   *
   * Bias case: see ACBLASLT_EPILOGUE_BIAS.
   *
   * Bias vector elements are the same type as the elements of output matrix (Dtype) with the following exceptions:
   * - IMMA kernels with computeType=HGGC_R_32I and Ctype=HGGC_R_8I where the bias vector elements
   *   are the same type as alpha, beta (ACBLASLT_MATMUL_DESC_SCALE_TYPE=HGGC_R_32F)
   * - fp8 kernels with an output type of HGGC_R_32F, HGGC_R_8F_E4M3 or HGGC_R_8F_E5M2, See
   *   https://docs.nvidia.com/cuda/cublas/index.html#cublasLtMatmul for details.
   *
   * int32_t based on hggcDataType, default: -1
   */
  ACBLASLT_MATMUL_DESC_BIAS_DATA_TYPE = 26,

  /** EXPERIMENTAL: Number of atomic synchronization chunks in the row dimension of the output matrix D.
   *
   * int32_t, default 0 (atomic synchronization disabled)
   */
  ACBLASLT_MATMUL_DESC_ATOMIC_SYNC_NUM_CHUNKS_D_ROWS = 27,

  /** EXPERIMENTAL: Number of atomic synchronization chunks in the column dimension of the output matrix D.
   *
   * int32_t, default 0 (atomic synchronization disabled)
   */
  ACBLASLT_MATMUL_DESC_ATOMIC_SYNC_NUM_CHUNKS_D_COLS = 28,

  /** EXPERIMENTAL: Pointer to a device array of input atomic counters consumed by a matmul.
   *
   * int32_t *, default: NULL
   * */
  ACBLASLT_MATMUL_DESC_ATOMIC_SYNC_IN_COUNTERS_POINTER = 29,

  /** EXPERIMENTAL: Pointer to a device array of output atomic counters produced by a matmul.
   *
   * int32_t *, default: NULL
   * */
  ACBLASLT_MATMUL_DESC_ATOMIC_SYNC_OUT_COUNTERS_POINTER = 30,

} acblasLtMatmulDescAttributes_t;

/** Internal. Do not use directly.
 */
acblasStatus_t ACBLASWINAPI acblasLtMatmulDescInit_internal(  //
    acblasLtMatmulDesc_t matmulDesc,
    size_t size,
    acblasComputeType_t computeType,
    hggcDataType_t scaleType);

/** Initialize matmul operation descriptor in pre-allocated space.
 *
 * \retval     ACBLAS_STATUS_ALLOC_FAILED  if size of the pre-allocated space is insufficient
 * \retval     ACBLAS_STATUS_SUCCESS       if desciptor was initialized successfully
 */
static inline acblasStatus_t acblasLtMatmulDescInit(  //
    acblasLtMatmulDesc_t matmulDesc,
    acblasComputeType_t computeType,
    hggcDataType_t scaleType) {
  return acblasLtMatmulDescInit_internal(matmulDesc, sizeof(*matmulDesc), computeType, scaleType);
}

/** Create new matmul operation descriptor.
 *
 * \retval     ACBLAS_STATUS_ALLOC_FAILED  if memory could not be allocated
 * \retval     ACBLAS_STATUS_SUCCESS       if desciptor was created successfully
 */
acblasStatus_t ACBLASWINAPI acblasLtMatmulDescCreate(acblasLtMatmulDesc_t* matmulDesc,
                                                     acblasComputeType_t computeType,
                                                     hggcDataType_t scaleType);

acblasStatus_t ACBLASWINAPI __acblasLtMatmulDescCreateWithSize(acblasLtMatmulDesc_t* matmulDesc,
                                                     size_t size,
                                                     acblasComputeType_t computeType,
                                                     hggcDataType_t scaleType);

/** Destroy matmul operation descriptor.
 *
 * \retval     ACBLAS_STATUS_SUCCESS  if operation was successful
 */
acblasStatus_t ACBLASWINAPI acblasLtMatmulDescDestroy(acblasLtMatmulDesc_t matmulDesc);

/** Set matmul operation descriptor attribute.
 *
 * \param[in]  matmulDesc   The descriptor
 * \param[in]  attr         The attribute
 * \param[in]  buf          memory address containing the new value
 * \param[in]  sizeInBytes  size of buf buffer for verification (in bytes)
 *
 * \retval     ACBLAS_STATUS_INVALID_VALUE  if buf is NULL or sizeInBytes doesn't match size of internal storage for
 *                                          selected attribute
 * \retval     ACBLAS_STATUS_SUCCESS        if attribute was set successfully
 */
acblasStatus_t ACBLASWINAPI acblasLtMatmulDescSetAttribute(  //
    acblasLtMatmulDesc_t matmulDesc,
    acblasLtMatmulDescAttributes_t attr,
    const void* buf,
    size_t sizeInBytes);

/** Get matmul operation descriptor attribute.
 *
 * \param[in]  matmulDesc   The descriptor
 * \param[in]  attr         The attribute
 * \param[out] buf          memory address containing the new value
 * \param[in]  sizeInBytes  size of buf buffer for verification (in bytes)
 * \param[out] sizeWritten  only valid when return value is ACBLAS_STATUS_SUCCESS. If sizeInBytes is non-zero: number of
 *                          bytes actually written, if sizeInBytes is 0: number of bytes needed to write full contents
 *
 * \retval     ACBLAS_STATUS_INVALID_VALUE  if sizeInBytes is 0 and sizeWritten is NULL, or if  sizeInBytes is non-zero
 *                                          and buf is NULL or sizeInBytes doesn't match size of internal storage for
 *                                          selected attribute
 * \retval     ACBLAS_STATUS_SUCCESS        if attribute's value was successfully written to user memory
 */
acblasStatus_t ACBLASWINAPI acblasLtMatmulDescGetAttribute(  //
    acblasLtMatmulDesc_t matmulDesc,
    acblasLtMatmulDescAttributes_t attr,
    void* buf,
    size_t sizeInBytes,
    size_t* sizeWritten);

// /* ---------------------------------------------------------------------------------------*/
// /* Helper functions for acblasLtMatrixTransformDesc_t */
// /* ---------------------------------------------------------------------------------------*/
//
// /** Matrix transform descriptor attributes to define details of the operation.
//  */
typedef enum {
//   /** Scale type, see hggcDataType. Inputs are converted to scale type for scaling and summation and results are then
//    * converted to output type to store in memory.
//    *
//    * int32_t
//    */
  ACBLASLT_MATRIX_TRANSFORM_DESC_SCALE_TYPE = 0,
//
//   /** Pointer mode of alpha and beta, see acblasLtPointerMode_t.
//    *
//    * int32_t, default: ACBLASLT_POINTER_MODE_HOST
//    */
  ACBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE = 1,
//
//   /** Transform of matrix A, see acblasOperation_t.
//    *
//    * int32_t, default: ACBLAS_OP_N
//    */
  ACBLASLT_MATRIX_TRANSFORM_DESC_TRANSA = 2,
//
//   /** Transform of matrix B, see acblasOperation_t.
//    *
//    * int32_t, default: ACBLAS_OP_N
//    */
  ACBLASLT_MATRIX_TRANSFORM_DESC_TRANSB = 3,
} acblasLtMatrixTransformDescAttributes_t;
//
/** Internal. Do not use directly.
 */
acblasStatus_t ACBLASWINAPI acblasLtMatrixTransformDescInit_internal(acblasLtMatrixTransformDesc_t transformDesc,
                                                                     size_t size,
                                                                     hggcDataType scaleType);

/** Initialize matrix transform operation descriptor in pre-allocated space.
 *
 * \retval     ACBLAS_STATUS_ALLOC_FAILED  if size of the pre-allocated space is insufficient
 * \retval     ACBLAS_STATUS_SUCCESS       if desciptor was created successfully
 */
static inline acblasStatus_t acblasLtMatrixTransformDescInit(acblasLtMatrixTransformDesc_t transformDesc,
                                                             hggcDataType scaleType) {
  return acblasLtMatrixTransformDescInit_internal(transformDesc, sizeof(*transformDesc), scaleType);
}

/** Create new matrix transform operation descriptor.
 *
 * \retval     ACBLAS_STATUS_ALLOC_FAILED  if memory could not be allocated
 * \retval     ACBLAS_STATUS_SUCCESS       if desciptor was created successfully
 */
acblasStatus_t ACBLASWINAPI acblasLtMatrixTransformDescCreate(acblasLtMatrixTransformDesc_t* transformDesc,
                                                              hggcDataType scaleType);

/** Destroy matrix transform operation descriptor.
 *
 * \retval     ACBLAS_STATUS_SUCCESS  if operation was successful
 */
acblasStatus_t ACBLASWINAPI acblasLtMatrixTransformDescDestroy(acblasLtMatrixTransformDesc_t transformDesc);

/** Set matrix transform operation descriptor attribute.
 *
 * \param[in]  transformDesc  The descriptor
 * \param[in]  attr           The attribute
 * \param[in]  buf            memory address containing the new value
 * \param[in]  sizeInBytes    size of buf buffer for verification (in bytes)
 *
 * \retval     ACBLAS_STATUS_INVALID_VALUE  if buf is NULL or sizeInBytes doesn't match size of internal storage for
 *                                          selected attribute
 * \retval     ACBLAS_STATUS_SUCCESS        if attribute was set successfully
 */
acblasStatus_t ACBLASWINAPI acblasLtMatrixTransformDescSetAttribute(  //
    acblasLtMatrixTransformDesc_t transformDesc,
    acblasLtMatrixTransformDescAttributes_t attr,
    const void* buf,
    size_t sizeInBytes);

/** Get matrix transform operation descriptor attribute.
 *
 * \param[in]  transformDesc  The descriptor
 * \param[in]  attr           The attribute
 * \param[out] buf            memory address containing the new value
 * \param[in]  sizeInBytes    size of buf buffer for verification (in bytes)
 * \param[out] sizeWritten    only valid when return value is ACBLAS_STATUS_SUCCESS. If sizeInBytes is non-zero: number
 * of bytes actually written, if sizeInBytes is 0: number of bytes needed to write full contents
 *
 * \retval     ACBLAS_STATUS_INVALID_VALUE  if sizeInBytes is 0 and sizeWritten is NULL, or if  sizeInBytes is non-zero
 *                                          and buf is NULL or sizeInBytes doesn't match size of internal storage for
 *                                          selected attribute
 * \retval     ACBLAS_STATUS_SUCCESS        if attribute's value was successfully written to user memory
 */
acblasStatus_t ACBLASWINAPI acblasLtMatrixTransformDescGetAttribute(  //
    acblasLtMatrixTransformDesc_t transformDesc,
    acblasLtMatrixTransformDescAttributes_t attr,
    void* buf,
    size_t sizeInBytes,
    size_t* sizeWritten);

/** For computation with complex numbers, this enum allows to apply the Gauss Complexity reduction algorithm
 */
typedef enum {
  ACBLASLT_3M_MODE_DISALLOWED = 0,
  ACBLASLT_3M_MODE_ALLOWED = 1,
} acblasLt3mMode_t;

/** Reduction scheme for portions of the dot-product calculated in parallel (a. k. a. "split - K").
 */
typedef enum {
  /** No reduction scheme, dot-product shall be performed in one sequence.
   */
  ACBLASLT_REDUCTION_SCHEME_NONE = 0,

  /** Reduction is performed "in place" - using the output buffer (and output data type) and counters (in workspace) to
   * guarantee the sequentiality.
   */
  ACBLASLT_REDUCTION_SCHEME_INPLACE = 1,

  /** Intermediate results are stored in compute type in the workspace and reduced in a separate step.
   */
  ACBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE = 2,

  /** Intermediate results are stored in output type in the workspace and reduced in a separate step.
   */
  ACBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE = 4,

  ACBLASLT_REDUCTION_SCHEME_MASK = 0x7,
} acblasLtReductionScheme_t;

/** Postprocessing options for the epilogue
 */
typedef enum {
  /** No special postprocessing, just scale and quantize results if necessary.
   */
  ACBLASLT_EPILOGUE_DEFAULT = 1,

  /** ReLu, apply ReLu point-wise transform to the results (x:=max(x, 0)).
   */
  ACBLASLT_EPILOGUE_RELU = 2,

  /** ReLu, apply ReLu point-wise transform to the results (x:=max(x, 0)).
   *
   * This epilogue mode produces an extra output, a ReLu bit-mask matrix,
   * see ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER.
   */
  ACBLASLT_EPILOGUE_RELU_AUX = (ACBLASLT_EPILOGUE_RELU | 128),

  /** Bias, apply (broadcasted) Bias from bias vector. Bias vector length must match matrix D rows, it must be packed
   * (stride between vector elements is 1). Bias vector is broadcasted to all columns and added before applying final
   * postprocessing.
   */
  ACBLASLT_EPILOGUE_BIAS = 4,

  /** ReLu and Bias, apply Bias and then ReLu transform
   */
  ACBLASLT_EPILOGUE_RELU_BIAS = (ACBLASLT_EPILOGUE_RELU | ACBLASLT_EPILOGUE_BIAS),

  /** ReLu and Bias, apply Bias and then ReLu transform
   *
   * This epilogue mode produces an extra output, a ReLu bit-mask matrix,
   * see ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER.
   */
  ACBLASLT_EPILOGUE_RELU_AUX_BIAS = (ACBLASLT_EPILOGUE_RELU_AUX | ACBLASLT_EPILOGUE_BIAS),

  /** Apply ReLu gradient to matmul output.
   *  Store ReLu gradient in the output matrix.
   *  This epilogue mode requires an extra input, see ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER
  */
  ACBLASLT_EPILOGUE_DRELU = 8 | 128,

  /* ReLu and Bias gradients. Apply independently ReLu and Bias gradient to
   * matmul output. Store ReLu gradient in the output matrix, and Bias gradient
   * in the auxiliary output (see ACBLASLT_MATMUL_DESC_BIAS_POINTER).
   *
   * This epilogue mode requires an extra input,
   * see ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER.
   */
  ACBLASLT_EPILOGUE_DRELU_BGRAD = 8 | 16 | 128,

  /** GELU, apply GELU point-wise transform to the results (x:=GELU(x)).
   */
  ACBLASLT_EPILOGUE_GELU = 32,

  /** GELU, apply GELU point-wise transform to the results (x:=GELU(x)).
   *
   * This epilogue mode outputs GELU input as a separate matrix (useful for training).
   * See ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER.
   */
  ACBLASLT_EPILOGUE_GELU_AUX = (ACBLASLT_EPILOGUE_GELU | 128),

  /** GELU and Bias, apply Bias and then GELU transform
   */
  ACBLASLT_EPILOGUE_GELU_BIAS = (ACBLASLT_EPILOGUE_GELU | ACBLASLT_EPILOGUE_BIAS),

  /** GELU and Bias, apply Bias and then GELU transform
   *
   * This epilogue mode outputs GELU input as a separate matrix (useful for training).
   * See ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER.
   */
  ACBLASLT_EPILOGUE_GELU_AUX_BIAS = (ACBLASLT_EPILOGUE_GELU_AUX | ACBLASLT_EPILOGUE_BIAS),

  /** Apply GELU gradient to matmul output.
   *  Store GELU gradient in the output matrix.
   *  This epilogue mode requires an extra input, see ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER
  */
  ACBLASLT_EPILOGUE_DGELU = 64 | 128,

  /* GELU and Bias gradients. Apply independently GELU and Bias gradient to
   * matmul output. Store GELU gradient in the output matrix, and Bias gradient
   * in the auxiliary output (see ACBLASLT_MATMUL_DESC_BIAS_POINTER).
   *
   * This epilogue mode requires an extra input,
   * see ACBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER.
   */
  ACBLASLT_EPILOGUE_DGELU_BGRAD = 16 | 64 | 128,

  /** Bias gradient based on the input matrix A.
   *
   * The bias size corresponds to the number of rows of the matrix D.
   * The reduction happens over the GEMM's "k" dimension.
   *
   * Stores Bias gradient in the auxiliary output
   * (see ACBLASLT_MATMUL_DESC_BIAS_POINTER).
   */
  ACBLASLT_EPILOGUE_BGRADA = 256,

  /** Bias gradient based on the input matrix B.
   *
   * The bias size corresponds to the number of columns of the matrix D.
   * The reduction happens over the GEMM's "k" dimension.
   *
   * Stores Bias gradient in the auxiliary output
   * (see ACBLASLT_MATMUL_DESC_BIAS_POINTER).
   */
  ACBLASLT_EPILOGUE_BGRADB = 512,
} acblasLtEpilogue_t;

/** Matmul heuristic search mode
 */
typedef enum {
  /** ask heuristics for best algo for given usecase
   */
  ACBLASLT_SEARCH_BEST_FIT = 0,
  /** only try to find best config for preconfigured algo id
   */
  ACBLASLT_SEARCH_LIMITED_BY_ALGO_ID = 1,
  /** reserved for future use
   */
  ACBLASLT_SEARCH_RESERVED_02 = 2,
  /** reserved for future use
   */
  ACBLASLT_SEARCH_RESERVED_03 = 3,
  /** reserved for future use
   */
  ACBLASLT_SEARCH_RESERVED_04 = 4,
  /** reserved for future use
   */
  ACBLASLT_SEARCH_RESERVED_05 = 5,
} acblasLtMatmulSearch_t;

/** Algo search preference to fine tune the heuristic function. */
typedef enum {
  /** Search mode, see acblasLtMatmulSearch_t.
   *
   * uint32_t, default: ACBLASLT_SEARCH_BEST_FIT
   */
  ACBLASLT_MATMUL_PREF_SEARCH_MODE = 0,

  /** Maximum allowed workspace size in bytes.
   *
   * uint64_t, default: 0 - no workspace allowed
   */
  ACBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1,

  /** Math mode mask, see acblasMath_t.
   *
   * Only algorithms with ACBLASLT_ALGO_CAP_MATHMODE_IMPL that is not masked out by this attribute are allowed.
   *
   * uint32_t, default: 1 (allows both default and tensor op math)
   * DEPRECATED, will be removed in a future release, see acblasLtNumericalImplFlags_t for replacement
   */
  ACBLASLT_MATMUL_PREF_MATH_MODE_MASK = 2,

  /** Reduction scheme mask, see acblasLtReductionScheme_t. Filters heuristic result to only include algo configs that
   * use one of the required modes.
   *
   * E.g. mask value of 0x03 will allow only INPLACE and COMPUTE_TYPE reduction schemes.
   *
   * uint32_t, default: ACBLASLT_REDUCTION_SCHEME_MASK (allows all reduction schemes)
   */
  ACBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK = 3,

  /** Gaussian mode mask, see acblasLt3mMode_t.
   *
   * Only algorithms with ACBLASLT_ALGO_CAP_GAUSSIAN_IMPL that is not masked out by this attribute are allowed.
   *
   * uint32_t, default: ACBLASLT_3M_MODE_ALLOWED (allows both gaussian and non-gaussian algorithms)
   * DEPRECATED, will be removed in a future release, see acblasLtNumericalImplFlags_t for replacement
   */
  ACBLASLT_MATMUL_PREF_GAUSSIAN_MODE_MASK = 4,

  /** Minimum buffer alignment for matrix A (in bytes).
   *
   * Selecting a smaller value will exclude algorithms that can not work with matrix A that is not as strictly aligned
   * as they need.
   *
   * uint32_t, default: 256
   */
  ACBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES = 5,

  /** Minimum buffer alignment for matrix B (in bytes).
   *
   * Selecting a smaller value will exclude algorithms that can not work with matrix B that is not as strictly aligned
   * as they need.
   *
   * uint32_t, default: 256
   */
  ACBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES = 6,

  /** Minimum buffer alignment for matrix C (in bytes).
   *
   * Selecting a smaller value will exclude algorithms that can not work with matrix C that is not as strictly aligned
   * as they need.
   *
   * uint32_t, default: 256
   */
  ACBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES = 7,

  /** Minimum buffer alignment for matrix D (in bytes).
   *
   * Selecting a smaller value will exclude algorithms that can not work with matrix D that is not as strictly aligned
   * as they need.
   *
   * uint32_t, default: 256
   */
  ACBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES = 8,

  /** Maximum wave count.
   *
   * See acblasLtMatmulHeuristicResult_t::wavesCount.
   *
   * Selecting a non-zero value will exclude algorithms that report device utilization higher than specified.
   *
   * float, default: 0.0f
   */
  ACBLASLT_MATMUL_PREF_MAX_WAVES_COUNT = 9,

  /** Pointer mode mask, see acblasLtPointerModeMask_t. Filters heuristic result to only include algorithms that support
   * all required modes.
   *
   * uint32_t, default: (ACBLASLT_POINTER_MODE_MASK_HOST | ACBLASLT_POINTER_MODE_MASK_DEVICE) (only allows algorithms
   * that support both regular host and device pointers)
   */
  ACBLASLT_MATMUL_PREF_POINTER_MODE_MASK = 10,

  /** Epilogue selector mask, see acblasLtEpilogue_t. Filters heuristic result to only include algorithms that support
   * all required operations.
   *
   * uint32_t, default: ACBLASLT_EPILOGUE_DEFAULT (only allows algorithms that support default epilogue)
   */
  ACBLASLT_MATMUL_PREF_EPILOGUE_MASK = 11,

  /** Numerical implementation details mask, see acblasLtNumericalImplFlags_t. Filters heuristic result to only include
   * algorithms that use the allowed implementations.
   *
   * uint64_t, default: uint64_t(-1) (allow everything)
   */
  ACBLASLT_MATMUL_PREF_IMPL_MASK = 12,

  /** Number of SMs to target for parallel execution. Optimizes heuristics for execution in smaller number of SM when
   * user expects a concurrent stream to be using some of the device resources.
   *
   * int32_t, default: 0 - use the number reported by the device.
   */
  ACBLASLT_MATMUL_PREF_SM_COUNT_TARGET = 13,
} acblasLtMatmulPreferenceAttributes_t;

/** Internal. Do not use directly.
 */
acblasStatus_t ACBLASWINAPI acblasLtMatmulPreferenceInit_internal(acblasLtMatmulPreference_t pref, size_t size);

/** Initialize matmul heuristic search preference descriptor in pre-allocated space.
 *
 * \retval     ACBLAS_STATUS_ALLOC_FAILED  if size of the pre-allocated space is insufficient
 * \retval     ACBLAS_STATUS_SUCCESS       if desciptor was created successfully
 */
static inline acblasStatus_t acblasLtMatmulPreferenceInit(acblasLtMatmulPreference_t pref) {
  return acblasLtMatmulPreferenceInit_internal(pref, sizeof(*pref));
}

/** Create new matmul heuristic search preference descriptor.
 *
 * \retval     ACBLAS_STATUS_ALLOC_FAILED  if memory could not be allocated
 * \retval     ACBLAS_STATUS_SUCCESS       if desciptor was created successfully
 */
acblasStatus_t ACBLASWINAPI acblasLtMatmulPreferenceCreate(acblasLtMatmulPreference_t* pref);

acblasStatus_t ACBLASWINAPI __acblasLtMatmulPreferenceCreateWithSize(acblasLtMatmulPreference_t* pref, size_t size);

/** Destroy matmul heuristic search preference descriptor.
 *
 * \retval     ACBLAS_STATUS_SUCCESS  if operation was successful
 */
acblasStatus_t ACBLASWINAPI acblasLtMatmulPreferenceDestroy(acblasLtMatmulPreference_t pref);

/** Set matmul heuristic search preference descriptor attribute.
 *
 * \param[in]  pref         The descriptor
 * \param[in]  attr         The attribute
 * \param[in]  buf          memory address containing the new value
 * \param[in]  sizeInBytes  size of buf buffer for verification (in bytes)
 *
 * \retval     ACBLAS_STATUS_INVALID_VALUE  if buf is NULL or sizeInBytes doesn't match size of internal storage for
 *                                          selected attribute
 * \retval     ACBLAS_STATUS_SUCCESS        if attribute was set successfully
 */
acblasStatus_t ACBLASWINAPI acblasLtMatmulPreferenceSetAttribute(  //
    acblasLtMatmulPreference_t pref,
    acblasLtMatmulPreferenceAttributes_t attr,
    const void* buf,
    size_t sizeInBytes);

/** Get matmul heuristic search preference descriptor attribute.
 *
 * \param[in]  pref         The descriptor
 * \param[in]  attr         The attribute
 * \param[out] buf          memory address containing the new value
 * \param[in]  sizeInBytes  size of buf buffer for verification (in bytes)
 * \param[out] sizeWritten  only valid when return value is ACBLAS_STATUS_SUCCESS. If sizeInBytes is non-zero: number of
 *                          bytes actually written, if sizeInBytes is 0: number of bytes needed to write full contents
 *
 * \retval     ACBLAS_STATUS_INVALID_VALUE  if sizeInBytes is 0 and sizeWritten is NULL, or if  sizeInBytes is non-zero
 *                                          and buf is NULL or sizeInBytes doesn't match size of internal storage for
 *                                          selected attribute
 * \retval     ACBLAS_STATUS_SUCCESS        if attribute's value was successfully written to user memory
 */
acblasStatus_t ACBLASWINAPI acblasLtMatmulPreferenceGetAttribute(  //
    acblasLtMatmulPreference_t pref,
    acblasLtMatmulPreferenceAttributes_t attr,
    void* buf,
    size_t sizeInBytes,
    size_t* sizeWritten);

/** Results structure used by acblasLtMatmulGetAlgo.
 *
 * Holds returned configured algo descriptor and its runtime properties.
 */
typedef struct {
  /** Matmul algorithm descriptor.
   *
   * Must be initialized with acblasLtMatmulAlgoInit() if preferences' ACBLASLT_MATMUL_PERF_SEARCH_MODE is set to
   * ACBLASLT_SEARCH_LIMITED_BY_ALGO_ID
   */
  acblasLtMatmulAlgo_t algo;

  /** Actual size of workspace memory required.
   */
  size_t workspaceSize;

  /** Result status, other fields are only valid if after call to acblasLtMatmulAlgoGetHeuristic() this member is set to
   * ACBLAS_STATUS_SUCCESS.
   */
  acblasStatus_t state;

  /** Waves count - a device utilization metric.
   *
   * wavesCount value of 1.0f suggests that when kernel is launched it will fully occupy the GPU.
   */
  float wavesCount;

  int reserved[4];
} acblasLtMatmulHeuristicResult_t;

/** Query acblasLt heuristic for algorithm appropriate for given use case.
 *
 * \param[in]      lightHandle            Pointer to the allocated acblasLt handle for the acblasLt
 *                                        context. See acblasLtHandle_t.
 * \param[in]      operationDesc          Handle to the matrix multiplication descriptor.
 * \param[in]      Adesc                  Handle to the layout descriptors for matrix A.
 * \param[in]      Bdesc                  Handle to the layout descriptors for matrix B.
 * \param[in]      Cdesc                  Handle to the layout descriptors for matrix C.
 * \param[in]      Ddesc                  Handle to the layout descriptors for matrix D.
 * \param[in]      preference             Pointer to the structure holding the heuristic search
 *                                        preferences descriptor. See acblasLtMatrixLayout_t.
 * \param[in]      requestedAlgoCount     Size of heuristicResultsArray (in elements) and requested
 *                                        maximum number of algorithms to return.
 * \param[in, out] heuristicResultsArray  Output algorithms and associated runtime characteristics,
 *                                        ordered in increasing estimated compute time.
 * \param[out]     returnAlgoCount        The number of heuristicResultsArray elements written.
 *
 * \retval  ACBLAS_STATUS_INVALID_VALUE   if requestedAlgoCount is less or equal to zero
 * \retval  ACBLAS_STATUS_NOT_SUPPORTED   if no heuristic function available for current configuration
 * \retval  ACBLAS_STATUS_SUCCESS         if query was successful, inspect
 *                                        heuristicResultsArray[0 to (returnAlgoCount - 1)].state
 *                                        for detail status of results
 */
acblasStatus_t ACBLASWINAPI acblasLtMatmulAlgoGetHeuristic(acblasLtHandle_t lightHandle,
                                                           acblasLtMatmulDesc_t operationDesc,
                                                           acblasLtMatrixLayout_t Adesc,
                                                           acblasLtMatrixLayout_t Bdesc,
                                                           acblasLtMatrixLayout_t Cdesc,
                                                           acblasLtMatrixLayout_t Ddesc,
                                                           acblasLtMatmulPreference_t preference,
                                                           int requestedAlgoCount,
                                                           acblasLtMatmulHeuristicResult_t heuristicResultsArray[],
                                                           int* returnAlgoCount);

/* ---------------------------------------------------------------------------------------*/
/* Lower level API to be able to implement own Heuristic and Find routines                */
/* ---------------------------------------------------------------------------------------*/

/** Routine to get all algo IDs that can potentially run
 *
 * \param[in]  int              requestedAlgoCount requested number of algos (must be less or equal to size of algoIdsA
 * (in elements)) \param[out] algoIdsA         array to write algoIds to \param[out] returnAlgoCount  number of algoIds
 * actually written
 *
 * \retval     ACBLAS_STATUS_INVALID_VALUE  if requestedAlgoCount is less or equal to zero
 * \retval     ACBLAS_STATUS_SUCCESS        if query was successful, inspect returnAlgoCount to get actual number of IDs
 *                                          available
 */
acblasStatus_t ACBLASWINAPI acblasLtMatmulAlgoGetIds(acblasLtHandle_t lightHandle,
                                                     acblasComputeType_t computeType,
                                                     hggcDataType_t scaleType,
                                                     hggcDataType_t Atype,
                                                     hggcDataType_t Btype,
                                                     hggcDataType_t Ctype,
                                                     hggcDataType_t Dtype,
                                                     int requestedAlgoCount,
                                                     int algoIdsArray[],
                                                     int* returnAlgoCount);

/** Initialize algo structure
 *
 * \retval     ACBLAS_STATUS_INVALID_VALUE  if algo is NULL or algoId is outside of recognized range
 * \retval     ACBLAS_STATUS_NOT_SUPPORTED  if algoId is not supported for given combination of data types
 * \retval     ACBLAS_STATUS_SUCCESS        if the structure was successfully initialized
 */
acblasStatus_t ACBLASWINAPI acblasLtMatmulAlgoInit(acblasLtHandle_t lightHandle,
                                                   acblasComputeType_t computeType,
                                                   hggcDataType_t scaleType,
                                                   hggcDataType_t Atype,
                                                   hggcDataType_t Btype,
                                                   hggcDataType_t Ctype,
                                                   hggcDataType_t Dtype,
                                                   int algoId,
                                                   acblasLtMatmulAlgo_t* algo);

/** Check configured algo descriptor for correctness and support on current device.
 *
 * Result includes required workspace size and calculated wave count.
 *
 * ACBLAS_STATUS_SUCCESS doesn't fully guarantee algo will run (will fail if e.g. buffers are not correctly aligned);
 * but if acblasLtMatmulAlgoCheck fails, the algo will not run.
 *
 * \param[in]  algo    algo configuration to check
 * \param[out] result  result structure to report algo runtime characteristics; algo field is never updated
 *
 * \retval     ACBLAS_STATUS_INVALID_VALUE  if matrix layout descriptors or operation descriptor don't match algo
 *                                          descriptor
 * \retval     ACBLAS_STATUS_NOT_SUPPORTED  if algo configuration or data type combination is not currently supported on
 *                                          given device
 * \retval     ACBLAS_STATUS_ARCH_MISMATCH  if algo configuration cannot be run using the selected device
 * \retval     ACBLAS_STATUS_SUCCESS        if check was successful
 */
acblasStatus_t ACBLASWINAPI acblasLtMatmulAlgoCheck(  //
    acblasLtHandle_t lightHandle,
    acblasLtMatmulDesc_t operationDesc,
    acblasLtMatrixLayout_t Adesc,
    acblasLtMatrixLayout_t Bdesc,
    acblasLtMatrixLayout_t Cdesc,
    acblasLtMatrixLayout_t Ddesc,
    const acblasLtMatmulAlgo_t* algo,  ///< may point to result->algo
    acblasLtMatmulHeuristicResult_t* result);

/** Capabilities Attributes that can be retrieved from an initialized Algo structure
 */
typedef enum {
  /** support for split K, see ACBLASLT_ALGO_CONFIG_SPLITK_NUM
   *
   * int32_t, 0 means no support, supported otherwise
   */
  ACBLASLT_ALGO_CAP_SPLITK_SUPPORT = 0,
  /** reduction scheme mask, see acblasLtReductionScheme_t; shows supported reduction schemes, if reduction scheme is
   * not masked out it is supported.
   *
   * e.g. int isReductionSchemeComputeTypeSupported ? (reductionSchemeMask & ACBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) ==
   * ACBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE ? 1 : 0;
   *
   * uint32_t
   */
  ACBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK = 1,
  /** support for cta swizzling, see ACBLASLT_ALGO_CONFIG_CTA_SWIZZLING
   *
   * uint32_t, 0 means no support, 1 means supported value of 1, other values are reserved
   */
  ACBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT = 2,
  /** support strided batch
   *
   * int32_t, 0 means no support, supported otherwise
   */
  ACBLASLT_ALGO_CAP_STRIDED_BATCH_SUPPORT = 3,
  /** support results out of place (D != C in D = alpha.A.B + beta.C)
   *
   * int32_t, 0 means no support, supported otherwise
   */
  ACBLASLT_ALGO_CAP_OUT_OF_PLACE_RESULT_SUPPORT = 4,
  /** syrk/herk support (on top of regular gemm)
   *
   * int32_t, 0 means no support, supported otherwise
   */
  ACBLASLT_ALGO_CAP_UPLO_SUPPORT = 5,
  /** tile ids possible to use, see acblasLtMatmulTile_t; if no tile ids are supported use
   * ACBLASLT_MATMUL_TILE_UNDEFINED
   *
   * use acblasLtMatmulAlgoCapGetAttribute() with sizeInBytes=0 to query actual count
   *
   * array of uint32_t
   */
  ACBLASLT_ALGO_CAP_TILE_IDS = 6,
  /** custom option range is from 0 to ACBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX (inclusive), see
   * ACBLASLT_ALGO_CONFIG_CUSTOM_OPTION
   *
   * int32_t
   */
  ACBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX = 7,
  /** whether algorithm is using regular compute or tensor operations
   *
   * int32_t 0 means regular compute, 1 means tensor operations;
   * DEPRECATED
   */
  ACBLASLT_ALGO_CAP_MATHMODE_IMPL = 8,
  /** whether algorithm implements gaussian optimization of complex matrix multiplication, see acblasMath_t
   *
   * int32_t 0 means regular compute, 1 means gaussian;
   * DEPRECATED
   */
  ACBLASLT_ALGO_CAP_GAUSSIAN_IMPL = 9,
  /** whether algorithm supports custom (not COL or ROW memory order), see acblasLtOrder_t
   *
   * int32_t 0 means only COL and ROW memory order is allowed, non-zero means that algo might have different
   * requirements;
   */
  ACBLASLT_ALGO_CAP_CUSTOM_MEMORY_ORDER = 10,

  /** bitmask enumerating pointer modes algorithm supports
   *
   * uint32_t, see acblasLtPointerModeMask_t
   */
  ACBLASLT_ALGO_CAP_POINTER_MODE_MASK = 11,

  /** bitmask enumerating kinds of postprocessing algorithm supports in the epilogue
   *
   * uint32_t, see acblasLtEpilogue_t
   */
  ACBLASLT_ALGO_CAP_EPILOGUE_MASK = 12,
  /** stages ids possible to use, see acblasLtMatmulStages_t; if no stages ids are supported use
   * ACBLASLT_MATMUL_STAGES_UNDEFINED
   *
   * use acblasLtMatmulAlgoCapGetAttribute() with sizeInBytes=0 to query actual count
   *
   * array of uint32_t
   */
  ACBLASLT_ALGO_CAP_STAGES_IDS = 13,
  /** support for nagative ld for all of the matrices
   *
   * int32_t 0 means no support, supported otherwise
   */
  ACBLASLT_ALGO_CAP_LD_NEGATIVE = 14,
  /** details about algorithm's implementation that affect it's numerical behavior
   *
   * uint64_t, see acblasLtNumericalImplFlags_t
   */
  ACBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS = 15,
  /** minimum alignment required for A matrix in bytes
   *  (required for buffer pointer, leading dimension, and possibly other strides defined for matrix memory order)
   *
   * uint32_t
   */
  ACBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES = 16,
  /** minimum alignment required for B matrix in bytes
   *  (required for buffer pointer, leading dimension, and possibly other strides defined for matrix memory order)
   *
   * uint32_t
   */
  ACBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES = 17,
  /** minimum alignment required for C matrix in bytes
   *  (required for buffer pointer, leading dimension, and possibly other strides defined for matrix memory order)
   *
   * uint32_t
   */
  ACBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES = 18,
  /** minimum alignment required for D matrix in bytes
   *  (required for buffer pointer, leading dimension, and possibly other strides defined for matrix memory order)
   *
   * uint32_t
   */
  ACBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES = 19,
} acblasLtMatmulAlgoCapAttributes_t;

/** Get algo capability attribute.
 *
 * E.g. to get list of supported Tile IDs:
 *      acblasLtMatmulTile_t tiles[ACBLASLT_MATMUL_TILE_END];
 *      size_t num_tiles, size_written;
 *      if (acblasLtMatmulAlgoCapGetAttribute(algo, ACBLASLT_ALGO_CAP_TILE_IDS, tiles, sizeof(tiles), size_written) ==
 * ACBLAS_STATUS_SUCCESS) { num_tiles = size_written / sizeof(tiles[0]);
 *      }
 *
 * \param[in]  algo         The algo descriptor
 * \param[in]  attr         The attribute
 * \param[out] buf          memory address containing the new value
 * \param[in]  sizeInBytes  size of buf buffer for verification (in bytes)
 * \param[out] sizeWritten  only valid when return value is ACBLAS_STATUS_SUCCESS. If sizeInBytes is non-zero: number of
 *                          bytes actually written, if sizeInBytes is 0: number of bytes needed to write full contents
 *
 * \retval     ACBLAS_STATUS_INVALID_VALUE  if sizeInBytes is 0 and sizeWritten is NULL, or if  sizeInBytes is non-zero
 *                                          and buf is NULL or sizeInBytes doesn't match size of internal storage for
 *                                          selected attribute
 * \retval     ACBLAS_STATUS_SUCCESS        if attribute's value was successfully written to user memory
 */
acblasStatus_t ACBLASWINAPI acblasLtMatmulAlgoCapGetAttribute(const acblasLtMatmulAlgo_t* algo,
                                                              acblasLtMatmulAlgoCapAttributes_t attr,
                                                              void* buf,
                                                              size_t sizeInBytes,
                                                              size_t* sizeWritten);

/** Algo Configuration Attributes that can be set according to the Algo capabilities
 */
typedef enum {
  /** algorithm index, see acblasLtMatmulAlgoGetIds()
   *
   * readonly, set by acblasLtMatmulAlgoInit()
   * int32_t
   */
  ACBLASLT_ALGO_CONFIG_ID = 0,
  /** tile id, see acblasLtMatmulTile_t
   *
   * uint32_t, default: ACBLASLT_MATMUL_TILE_UNDEFINED
   */
  ACBLASLT_ALGO_CONFIG_TILE_ID = 1,
  /** number of K splits, if != 1, SPLITK_NUM parts of matrix multiplication will be computed in parallel,
   * and then results accumulated according to REDUCTION_SCHEME
   *
   * uint32_t, default: 1
   */
  ACBLASLT_ALGO_CONFIG_SPLITK_NUM = 2,
  /** reduction scheme, see acblasLtReductionScheme_t
   *
   * uint32_t, default: ACBLASLT_REDUCTION_SCHEME_NONE
   */
  ACBLASLT_ALGO_CONFIG_REDUCTION_SCHEME = 3,
  /** cta swizzling, change mapping from CUDA grid coordinates to parts of the matrices
   *
   * possible values: 0, 1, other values reserved
   *
   * uint32_t, default: 0
   */
  ACBLASLT_ALGO_CONFIG_CTA_SWIZZLING = 4,
  /** custom option, each algorithm can support some custom options that don't fit description of the other config
   * attributes, see ACBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX to get accepted range for any specific case
   *
   * uint32_t, default: 0
   */
  ACBLASLT_ALGO_CONFIG_CUSTOM_OPTION = 5,
  /** stages id, see acblasLtMatmulStages_t
   *
   * uint32_t, default: ACBLASLT_MATMUL_STAGES_UNDEFINED
   */
  ACBLASLT_ALGO_CONFIG_STAGES_ID = 6,
} acblasLtMatmulAlgoConfigAttributes_t;

/** Set algo configuration attribute.
 *
 * \param[in]  algo         The algo descriptor
 * \param[in]  attr         The attribute
 * \param[in]  buf          memory address containing the new value
 * \param[in]  sizeInBytes  size of buf buffer for verification (in bytes)
 *
 * \retval     ACBLAS_STATUS_INVALID_VALUE  if buf is NULL or sizeInBytes doesn't match size of internal storage for
 *                                          selected attribute
 * \retval     ACBLAS_STATUS_SUCCESS        if attribute was set successfully
 */
acblasStatus_t ACBLASWINAPI acblasLtMatmulAlgoConfigSetAttribute(acblasLtMatmulAlgo_t* algo,
                                                                 acblasLtMatmulAlgoConfigAttributes_t attr,
                                                                 const void* buf,
                                                                 size_t sizeInBytes);

/** Get algo configuration attribute.
 *
 * \param[in]  algo         The algo descriptor
 * \param[in]  attr         The attribute
 * \param[out] buf          memory address containing the new value
 * \param[in]  sizeInBytes  size of buf buffer for verification (in bytes)
 * \param[out] sizeWritten  only valid when return value is ACBLAS_STATUS_SUCCESS. If sizeInBytes is non-zero: number of
 *                          bytes actually written, if sizeInBytes is 0: number of bytes needed to write full contents
 *
 * \retval     ACBLAS_STATUS_INVALID_VALUE  if sizeInBytes is 0 and sizeWritten is NULL, or if  sizeInBytes is non-zero
 *                                          and buf is NULL or sizeInBytes doesn't match size of internal storage for
 *                                          selected attribute
 * \retval     ACBLAS_STATUS_SUCCESS        if attribute's value was successfully written to user memory
 */
acblasStatus_t ACBLASWINAPI acblasLtMatmulAlgoConfigGetAttribute(const acblasLtMatmulAlgo_t* algo,
                                                                 acblasLtMatmulAlgoConfigAttributes_t attr,
                                                                 void* buf,
                                                                 size_t sizeInBytes,
                                                                 size_t* sizeWritten);

// /** Experimental: Logger callback type.
//  */
// typedef void (*acblasLtLoggerCallback_t)(int logLevel, const char* functionName, const char* message);
//
// /** Experimental: Logger callback setter.
//  *
//  * \param[in]  callback                     a user defined callback function to be called by the logger
//  *
//  * \retval     ACBLAS_STATUS_SUCCESS        if callback was set successfully
//  */
// acblasStatus_t ACBLASWINAPI acblasLtLoggerSetCallback(acblasLtLoggerCallback_t callback);
//
// /** Experimental: Log file setter.
//  *
//  * \param[in]  file                         an open file with write permissions
//  *
//  * \retval     ACBLAS_STATUS_SUCCESS        if log file was set successfully
//  */
// acblasStatus_t ACBLASWINAPI acblasLtLoggerSetFile(FILE* file);
//
// /** Experimental: Open log file.
//  *
//  * \param[in]  logFile                      log file path. if the log file does not exist, it will be created
//  *
//  * \retval     ACBLAS_STATUS_SUCCESS        if log file was created successfully
//  */
// acblasStatus_t ACBLASWINAPI acblasLtLoggerOpenFile(const char* logFile);
//
// /** Experimental: Log level setter.
//  *
//  * \param[in]  level                        log level, should be one of the following:
//  *                                          0. Off
//  *                                          1. Errors
//  *                                          2. Performance Trace
//  *                                          3. Performance Hints
//  *                                          4. Heuristics Trace
//  *                                          5. API Trace
//  *
//  * \retval     ACBLAS_STATUS_INVALID_VALUE  if log level is not one of the above levels
//  *
//  * \retval     ACBLAS_STATUS_SUCCESS        if log level was set successfully
//  */
// acblasStatus_t ACBLASWINAPI acblasLtLoggerSetLevel(int level);
//
// /** Experimental: Log mask setter.
//  *
//  * \param[in]  mask                         log mask, should be a combination of the following masks:
//  *                                          0.  Off
//  *                                          1.  Errors
//  *                                          2.  Performance Trace
//  *                                          4.  Performance Hints
//  *                                          8.  Heuristics Trace
//  *                                          16. API Trace
//  *
//  * \retval     ACBLAS_STATUS_SUCCESS        if log mask was set successfully
//  */
// acblasStatus_t ACBLASWINAPI acblasLtLoggerSetMask(int mask);
//
// /** Experimental: Disable logging for the entire session.
//  *
//  * \retval     ACBLAS_STATUS_SUCCESS        if disabled logging
//  */
// acblasStatus_t ACBLASWINAPI acblasLtLoggerForceDisable();

#if defined(__cplusplus)
}
#endif /* __cplusplus */
