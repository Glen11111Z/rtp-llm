// Copyright 2026 Alibaba Group Holding Limited.
// SPDX-License-Identifier: Apache-2.0
#include "rtp_llm/models_py/bindings/ppu/kernels/acblaslt_int8_dequant.h"

#include <cuda_bf16.h>

namespace rtp_llm {
namespace {

// One block per (row, 256-col tile): coalesced, no per-element div/mod.
__global__ void acblaslt_int8_dequant_kernel(const int32_t* __restrict__ acc,
                                             const float* __restrict__ act_scale,
                                             const float* __restrict__ w_scale,
                                             const __nv_bfloat16* __restrict__ bias,
                                             __nv_bfloat16* __restrict__ out,
                                             int n_cols,
                                             bool has_bias) {
  const int row = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= n_cols) {
    return;
  }
  const int64_t idx = static_cast<int64_t>(row) * n_cols + col;
  float val = __int2float_rn(acc[idx]) * act_scale[row] * w_scale[col];
  if (has_bias) {
    val += __bfloat162float(bias[col]);
  }
  out[idx] = __float2bfloat16_rn(val);
}

}  // namespace

void invokeAcblasltInt8Dequant(const int32_t* acc,
                               const float* act_scale,
                               const float* w_scale,
                               const void* bias,
                               void* out,
                               int rows,
                               int n_cols,
                               bool has_bias,
                               cudaStream_t stream) {
  if (rows <= 0 || n_cols <= 0) {
    return;
  }
  const int threads = 256;
  const dim3 grid((n_cols + threads - 1) / threads, rows);
  acblaslt_int8_dequant_kernel<<<grid, threads, 0, stream>>>(
      acc,
      act_scale,
      w_scale,
      static_cast<const __nv_bfloat16*>(bias),
      static_cast<__nv_bfloat16*>(out),
      n_cols,
      has_bias);
}

}  // namespace rtp_llm
