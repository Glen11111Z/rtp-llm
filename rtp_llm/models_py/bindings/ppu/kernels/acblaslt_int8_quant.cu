// Copyright 2026 Alibaba Group Holding Limited.
// SPDX-License-Identifier: Apache-2.0
#include "rtp_llm/models_py/bindings/ppu/kernels/acblaslt_int8_quant.h"

#include <cuda_bf16.h>
#include <cstdlib>
#include <cstring>

namespace rtp_llm {
namespace {

// BF16 [M, 16 * 128]. Keep the entire row in registers across the max
// reduction. No per-head scales, reciprocal approximation or layout change.
template<int Threads>
__global__ void qwen3_o_quant_kernel(const __nv_bfloat16* __restrict__ x,
                                     int8_t* __restrict__ q, float* __restrict__ scale) {
  constexpr int width = 2048;
  const int tid = threadIdx.x;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * width + tid;
  float values[width / Threads];
  float peak = 1e-10f;
#pragma unroll
  for (int i = 0; i < width / Threads; ++i) {
    values[i] = __bfloat162float(x[base + i * Threads]);
    peak = fmaxf(peak, fabsf(values[i]));
  }
#pragma unroll
  for (int s = 16; s; s >>= 1)
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, s));
  __shared__ float partial[Threads / 32];
  if ((tid & 31) == 0) partial[tid / 32] = peak;
  __syncthreads();
  peak = partial[tid % (Threads / 32)];
#pragma unroll
  for (int s = Threads / 64; s; s >>= 1)
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, s));
  if (tid == 0) scale[blockIdx.x] = peak / 127.0f;
#pragma unroll
  for (int i = 0; i < width / Threads; ++i) {
    float v = (values[i] / peak) * 127.0f;
    q[base + i * Threads] = static_cast<int8_t>(roundf(fminf(fmaxf(v, -128.0f), 127.0f)));
  }
}

// One block per row: block-wide absmax, then the same arithmetic order as the
// Triton kernel so results match the Python path bit for bit.
__global__ void acblaslt_int8_quant_kernel(const __nv_bfloat16* __restrict__ x,
                                           int8_t* __restrict__ q,
                                           float* __restrict__ scale,
                                           int n_cols) {
  const int row = blockIdx.x;
  const int64_t base = static_cast<int64_t>(row) * n_cols;
  const __nv_bfloat16* xr = x + base;
  int8_t* qr = q + base;

  float local = 0.0f;
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    local = fmaxf(local, fabsf(__bfloat162float(xr[i])));
  }

  __shared__ float smem[256];
  smem[threadIdx.x] = local;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + s]);
    }
    __syncthreads();
  }

  __shared__ float s_absmax;
  if (threadIdx.x == 0) {
    s_absmax = fmaxf(smem[0], 1e-10f);
    scale[row] = s_absmax / 127.0f;
  }
  __syncthreads();

  const float absmax = s_absmax;
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    float v = __bfloat162float(xr[i]);
    float qv = (v / absmax) * 127.0f;
    qv = fminf(fmaxf(qv, -128.0f), 127.0f);
    qr[i] = static_cast<int8_t>(roundf(qv));
  }
}

}  // namespace

void invokeAcblasltInt8Quant(const void*  x_bf16,
                             int8_t*      out_q,
                             float*       out_scale,
                             int          rows,
                             int          n_cols,
                             cudaStream_t stream) {
  if (rows <= 0 || n_cols <= 0) {
    return;
  }
  static const bool enabled = [] {
    const char* v = std::getenv("PPU_QWEN3_W8A8_KERNEL_FUSION");
    return v && std::strcmp(v, "all") == 0;
  }();
  if (enabled && n_cols == 2048) {
    auto* x = static_cast<const __nv_bfloat16*>(x_bf16);
    if (rows <= 256)
      qwen3_o_quant_kernel<512><<<rows, 512, 0, stream>>>(x, out_q, out_scale);
    else if (rows <= 2048)
      qwen3_o_quant_kernel<256><<<rows, 256, 0, stream>>>(x, out_q, out_scale);
    else
      qwen3_o_quant_kernel<128><<<rows, 128, 0, stream>>>(x, out_q, out_scale);
    return;
  }
  acblaslt_int8_quant_kernel<<<rows, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), out_q, out_scale, n_cols);
}

}  // namespace rtp_llm
