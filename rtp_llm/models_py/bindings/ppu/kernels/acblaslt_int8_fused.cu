// Copyright 2026 Alibaba Group Holding Limited.
// SPDX-License-Identifier: Apache-2.0
#include "rtp_llm/models_py/bindings/ppu/kernels/acblaslt_int8_fused.h"

#include <cuda_bf16.h>
#include <cstdlib>
#include <cstring>

namespace rtp_llm {
namespace {

__device__ __forceinline__ float bf16_round(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float block_reduce_max(float v, float* smem) {
  smem[threadIdx.x] = v;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + s]);
    }
    __syncthreads();
  }
  return smem[0];
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
  smem[threadIdx.x] = v;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      smem[threadIdx.x] += smem[threadIdx.x + s];
    }
    __syncthreads();
  }
  return smem[0];
}

// Same per-row arithmetic as `_quantize_dense_row` in Triton.
__device__ __forceinline__ int8_t quantise_value(float v, float absmax) {
  float qv = (v / absmax) * 127.0f;
  qv = fminf(fmaxf(qv, -128.0f), 127.0f);
  return static_cast<int8_t>(roundf(qv));
}

// One block per row: (1) sum of squares, (2) absmax of the bf16-rounded
// normalised row, (3) quantise. Recomputes the normalisation instead of
// keeping the whole row in registers.
__global__ void rmsnorm_quant_kernel(const __nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* __restrict__ gamma,
                                     int8_t* __restrict__ q,
                                     float* __restrict__ scale,
                                     float eps,
                                     int n_cols) {
  const int row = blockIdx.x;
  const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * n_cols;
  int8_t* qr = q + static_cast<int64_t>(row) * n_cols;
  __shared__ float smem[256];

  float ss = 0.0f;
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    float v = __bfloat162float(xr[i]);
    ss += v * v;
  }
  ss = block_reduce_sum(ss, smem);
  __shared__ float s_rstd;
  if (threadIdx.x == 0) {
    s_rstd = rsqrtf(ss / static_cast<float>(n_cols) + eps);
  }
  __syncthreads();
  const float rstd = s_rstd;

  float local_abs = 0.0f;
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    float v = __bfloat162float(xr[i]);
    float w = __bfloat162float(gamma[i]);
    float r = bf16_round((v * rstd) * w);
    local_abs = fmaxf(local_abs, fabsf(r));
  }
  local_abs = block_reduce_max(local_abs, smem);
  __shared__ float s_absmax;
  if (threadIdx.x == 0) {
    s_absmax = fmaxf(local_abs, 1e-10f);
    scale[row] = s_absmax / 127.0f;
  }
  __syncthreads();
  const float absmax = s_absmax;

  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    float v = __bfloat162float(xr[i]);
    float w = __bfloat162float(gamma[i]);
    float r = bf16_round((v * rstd) * w);
    qr[i] = quantise_value(r, absmax);
  }
}

__device__ __forceinline__ float silu_mul_from_acc(float gate_f,
                                                   float up_f,
                                                   bool round_bf16) {
  float g = bf16_round(gate_f);
  float u = bf16_round(up_f);
  if (round_bf16) {
    float sig = bf16_round(1.0f / (1.0f + expf(-g)));
    float act = bf16_round(sig * g);
    act = bf16_round(act * u);
    return act;
  }
  return bf16_round((g / (1.0f + expf(-g))) * u);
}

// One block per row: h = bf16(residual + x), then the same normalise-quantise
// passes as rmsnorm_quant_kernel. `out_h` keeps the added residual chain value.
__global__ void add_rmsnorm_quant_kernel(const __nv_bfloat16* __restrict__ residual,
                                         const __nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ gamma,
                                         __nv_bfloat16* __restrict__ out_h,
                                         int8_t* __restrict__ q,
                                         float* __restrict__ scale,
                                         float eps,
                                         int n_cols) {
  const int row = blockIdx.x;
  const int64_t off = static_cast<int64_t>(row) * n_cols;
  const __nv_bfloat16* rr = residual + off;
  const __nv_bfloat16* xr = x + off;
  __nv_bfloat16* hr = out_h + off;
  int8_t* qr = q + off;
  __shared__ float smem[256];

  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    float s = bf16_round(__bfloat162float(rr[i]) + __bfloat162float(xr[i]));
    hr[i] = __float2bfloat16_rn(s);
  }
  __syncthreads();

  float ss = 0.0f;
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    float v = __bfloat162float(hr[i]);
    ss += v * v;
  }
  ss = block_reduce_sum(ss, smem);
  __shared__ float s_rstd;
  if (threadIdx.x == 0) {
    s_rstd = rsqrtf(ss / static_cast<float>(n_cols) + eps);
  }
  __syncthreads();
  const float rstd = s_rstd;

  float local_abs = 0.0f;
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    float v = __bfloat162float(hr[i]);
    float w = __bfloat162float(gamma[i]);
    float r = bf16_round((v * rstd) * w);
    local_abs = fmaxf(local_abs, fabsf(r));
  }
  local_abs = block_reduce_max(local_abs, smem);
  __shared__ float s_absmax;
  if (threadIdx.x == 0) {
    s_absmax = fmaxf(local_abs, 1e-10f);
    scale[row] = s_absmax / 127.0f;
  }
  __syncthreads();
  const float absmax = s_absmax;

  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    float v = __bfloat162float(hr[i]);
    float w = __bfloat162float(gamma[i]);
    float r = bf16_round((v * rstd) * w);
    qr[i] = quantise_value(r, absmax);
  }
}

// One block per row: h = bf16(residual + bf16(acc*as*ws + bias)) written to
// out_h, followed by the same RMSNorm+quant passes as add_rmsnorm_quant_kernel.
__global__ void dequant_add_rmsnorm_quant_kernel(const int32_t* __restrict__ acc,
                                                 const float* __restrict__ act_scale,
                                                 const float* __restrict__ w_scale,
                                                 const __nv_bfloat16* __restrict__ bias,
                                                 const __nv_bfloat16* __restrict__ residual,
                                                 const __nv_bfloat16* __restrict__ gamma,
                                                 __nv_bfloat16* __restrict__ out_h,
                                                 int8_t* __restrict__ q,
                                                 float* __restrict__ scale,
                                                 float eps,
                                                 int n_cols,
                                                 bool has_bias) {
  const int row = blockIdx.x;
  const int64_t off = static_cast<int64_t>(row) * n_cols;
  const int32_t* ar = acc + off;
  const __nv_bfloat16* rr = residual + off;
  __nv_bfloat16* hr = out_h + off;
  int8_t* qr = q + off;
  __shared__ float smem[256];
  const float gs = act_scale[row];

  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    float val = static_cast<float>(ar[i]) * gs * w_scale[i];
    if (has_bias) {
      val += __bfloat162float(bias[i]);
    }
    const float dq = bf16_round(val);
    hr[i] = __float2bfloat16_rn(__bfloat162float(rr[i]) + dq);
  }
  __syncthreads();

  float ss = 0.0f;
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    float v = __bfloat162float(hr[i]);
    ss += v * v;
  }
  ss = block_reduce_sum(ss, smem);
  __shared__ float s_rstd;
  if (threadIdx.x == 0) {
    s_rstd = rsqrtf(ss / static_cast<float>(n_cols) + eps);
  }
  __syncthreads();
  const float rstd = s_rstd;

  float local_abs = 0.0f;
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    float v = __bfloat162float(hr[i]);
    float w = __bfloat162float(gamma[i]);
    float r = bf16_round((v * rstd) * w);
    local_abs = fmaxf(local_abs, fabsf(r));
  }
  local_abs = block_reduce_max(local_abs, smem);
  __shared__ float s_absmax;
  if (threadIdx.x == 0) {
    s_absmax = fmaxf(local_abs, 1e-10f);
    scale[row] = s_absmax / 127.0f;
  }
  __syncthreads();
  const float absmax = s_absmax;

  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    float v = __bfloat162float(hr[i]);
    float w = __bfloat162float(gamma[i]);
    float r = bf16_round((v * rstd) * w);
    qr[i] = quantise_value(r, absmax);
  }
}

// Qwen3-0.6B: one row per block. Keep the BF16-rounded product until
// absmax is available instead of loading and evaluating both branches twice.
constexpr int kGateWidth = 3072;
constexpr int kGateThreads = 256;
__global__ void silu_mul_quant_cached_3072_kernel(const int32_t* __restrict__ acc,
                                                  const float* __restrict__ act_scale,
                                                  const float* __restrict__ w_scale,
                                                  int8_t* __restrict__ q,
                                                  float* __restrict__ scale) {
  constexpr int kItems = kGateWidth / kGateThreads;
  const int row = blockIdx.x;
  const int64_t base = static_cast<int64_t>(row) * kGateWidth;
  const int32_t* ar = acc + 2 * base;
  const float gs = act_scale[row];
  __shared__ float smem[kGateThreads];
  float values[kItems];
  float local_abs = 0.0f;
#pragma unroll
  for (int j = 0; j < kItems; ++j) {
    const int i = threadIdx.x + j * kGateThreads;
    const float gate = static_cast<float>(ar[i]) * gs * w_scale[i];
    const float up = static_cast<float>(ar[kGateWidth + i]) * gs * w_scale[kGateWidth + i];
    values[j] = silu_mul_from_acc(gate, up, false);
    local_abs = fmaxf(local_abs, fabsf(values[j]));
  }
  const float absmax = fmaxf(block_reduce_max(local_abs, smem), 1e-10f);
  if (threadIdx.x == 0) {
    scale[row] = absmax / 127.0f;
  }
#pragma unroll
  for (int j = 0; j < kItems; ++j) {
    q[base + threadIdx.x + j * kGateThreads] = quantise_value(values[j], absmax);
  }
}

// One block per row over the gate half; `acc` is int32 [rows, 2K].
__global__ void silu_mul_quant_from_acc_kernel(const int32_t* __restrict__ acc,
                                               const float* __restrict__ act_scale,
                                               const float* __restrict__ w_scale,
                                               const __nv_bfloat16* __restrict__ bias,
                                               int8_t* __restrict__ q,
                                               float* __restrict__ scale,
                                               int n_cols,
                                               bool has_bias,
                                               bool round_bf16) {
  const int row = blockIdx.x;
  const int32_t* ar = acc + static_cast<int64_t>(row) * 2 * n_cols;
  int8_t* qr = q + static_cast<int64_t>(row) * n_cols;
  const float gs = act_scale[row];
  __shared__ float smem[256];

  float local_abs = 0.0f;
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    float gate_f = static_cast<float>(ar[i]) * gs * w_scale[i];
    float up_f = static_cast<float>(ar[n_cols + i]) * gs * w_scale[n_cols + i];
    if (has_bias) {
      gate_f += __bfloat162float(bias[i]);
      up_f += __bfloat162float(bias[n_cols + i]);
    }
    local_abs = fmaxf(local_abs, fabsf(silu_mul_from_acc(gate_f, up_f, round_bf16)));
  }
  local_abs = block_reduce_max(local_abs, smem);
  __shared__ float s_absmax;
  if (threadIdx.x == 0) {
    s_absmax = fmaxf(local_abs, 1e-10f);
    scale[row] = s_absmax / 127.0f;
  }
  __syncthreads();
  const float absmax = s_absmax;

  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    float gate_f = static_cast<float>(ar[i]) * gs * w_scale[i];
    float up_f = static_cast<float>(ar[n_cols + i]) * gs * w_scale[n_cols + i];
    if (has_bias) {
      gate_f += __bfloat162float(bias[i]);
      up_f += __bfloat162float(bias[n_cols + i]);
    }
    qr[i] = quantise_value(silu_mul_from_acc(gate_f, up_f, round_bf16), absmax);
  }
}

// Preserve both BF16 rounding boundaries and the existing 256-lane sum tree.
__global__ void qwen3_down_norm_quant_kernel(
    const int32_t* acc, const float* act_scale, const float* w_scale,
    const __nv_bfloat16* residual, const __nv_bfloat16* gamma,
    __nv_bfloat16* out, int8_t* q, float* scale, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int off = row * 1024;
  const float gs = act_scale[row];
  __shared__ float smem[256];
  float v[4];
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int col = tid + i * 256;
    const int j = off + col;
    float dq = bf16_round(static_cast<float>(acc[j]) * gs * w_scale[col]);
    auto h = __float2bfloat16_rn(__bfloat162float(residual[j]) + dq);
    out[j] = h;
    v[i] = __bfloat162float(h);
    ss += v[i] * v[i];
  }
  ss = block_reduce_sum(ss, smem);
  __shared__ float inv;
  if (tid == 0) inv = rsqrtf(ss / 1024.0f + eps);
  __syncthreads();
  float peak = 1e-10f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = bf16_round((v[i] * inv) * __bfloat162float(gamma[tid + i * 256]));
    peak = fmaxf(peak, fabsf(v[i]));
  }
  peak = block_reduce_max(peak, smem);
  if (tid == 0) scale[row] = peak / 127.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    q[off + tid + i * 256] = quantise_value(v[i], peak);
}

__global__ void dequant_add_kernel(const int32_t* __restrict__ acc,
                                   const float* __restrict__ act_scale,
                                   const float* __restrict__ w_scale,
                                   const __nv_bfloat16* __restrict__ bias,
                                   const __nv_bfloat16* __restrict__ residual,
                                   __nv_bfloat16* __restrict__ out,
                                   int n_cols,
                                   bool has_bias) {
  const int row = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= n_cols) {
    return;
  }
  const int64_t idx = static_cast<int64_t>(row) * n_cols + col;
  float val = static_cast<float>(acc[idx]) * act_scale[row] * w_scale[col];
  if (has_bias) {
    val += __bfloat162float(bias[col]);
  }
  const float dq = bf16_round(val);
  out[idx] = __float2bfloat16_rn(static_cast<float>(residual[idx]) + dq);
}

}  // namespace

void invokeQwen3DownNormQuant(const int32_t* acc, const float* act_scale, const float* w_scale,
                              const void* residual, const void* gamma, void* out, int8_t* q,
                              float* scale, float eps, int rows, cudaStream_t stream) {
  qwen3_down_norm_quant_kernel<<<rows, 256, 0, stream>>>(
      acc, act_scale, w_scale, static_cast<const __nv_bfloat16*>(residual),
      static_cast<const __nv_bfloat16*>(gamma), static_cast<__nv_bfloat16*>(out), q, scale, eps);
}

void invokeAcblasltInt8RmsnormQuant(const void*  x_bf16,
                                    const void*  gamma_bf16,
                                    int8_t*      out_q,
                                    float*       out_scale,
                                    float        eps,
                                    int          rows,
                                    int          n_cols,
                                    cudaStream_t stream) {
  if (rows <= 0 || n_cols <= 0) {
    return;
  }
  rmsnorm_quant_kernel<<<rows, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x_bf16),
      static_cast<const __nv_bfloat16*>(gamma_bf16),
      out_q,
      out_scale,
      eps,
      n_cols);
}

void invokeAcblasltInt8AddRmsnormQuant(const void*  residual_bf16,
                                       const void*  x_bf16,
                                       const void*  gamma_bf16,
                                       void*        out_h_bf16,
                                       int8_t*      out_q,
                                       float*       out_scale,
                                       float        eps,
                                       int          rows,
                                       int          n_cols,
                                       cudaStream_t stream) {
  if (rows <= 0 || n_cols <= 0) {
    return;
  }
  add_rmsnorm_quant_kernel<<<rows, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(residual_bf16),
      static_cast<const __nv_bfloat16*>(x_bf16),
      static_cast<const __nv_bfloat16*>(gamma_bf16),
      static_cast<__nv_bfloat16*>(out_h_bf16),
      out_q,
      out_scale,
      eps,
      n_cols);
}

void invokeAcblasltInt8DequantAddRmsnormQuant(const int32_t* acc,
                                              const float*   act_scale,
                                              const float*   w_scale,
                                              const void*    bias,
                                              const void*    residual,
                                              const void*    gamma,
                                              void*          out_h,
                                              int8_t*        out_q,
                                              float*         out_scale,
                                              float          eps,
                                              int            rows,
                                              int            n_cols,
                                              bool           has_bias,
                                              cudaStream_t   stream) {
  if (rows <= 0 || n_cols <= 0) {
    return;
  }
  dequant_add_rmsnorm_quant_kernel<<<rows, 256, 0, stream>>>(
      acc,
      act_scale,
      w_scale,
      static_cast<const __nv_bfloat16*>(bias),
      static_cast<const __nv_bfloat16*>(residual),
      static_cast<const __nv_bfloat16*>(gamma),
      static_cast<__nv_bfloat16*>(out_h),
      out_q,
      out_scale,
      eps,
      n_cols,
      has_bias);
}

void invokeAcblasltInt8SiluMulQuantFromAcc(const int32_t* acc,
                                           const float*   act_scale,
                                           const float*   w_scale,
                                           const void*    bias,
                                           int8_t*        out_q,
                                           float*         out_scale,
                                           int            rows,
                                           int            gate_up_cols,
                                           bool           has_bias,
                                           bool           bf16_round,
                                           cudaStream_t   stream) {
  if (rows <= 0 || gate_up_cols <= 0) {
    return;
  }
  // Read once per process. Other widths and rounding modes use the original path.
  static const bool cache_gate = [] {
    const char* flag = std::getenv("PPU_INT8_CACHE_SWIGLU_3072");
    return flag != nullptr && std::strcmp(flag, "1") == 0;
  }();
  if (cache_gate && gate_up_cols == 2 * kGateWidth && !has_bias && !bf16_round) {
    silu_mul_quant_cached_3072_kernel<<<rows, kGateThreads, 0, stream>>>(
        acc, act_scale, w_scale, out_q, out_scale);
    return;
  }
  silu_mul_quant_from_acc_kernel<<<rows, 256, 0, stream>>>(
      acc,
      act_scale,
      w_scale,
      static_cast<const __nv_bfloat16*>(bias),
      out_q,
      out_scale,
      gate_up_cols / 2,
      has_bias,
      bf16_round);
}

void invokeAcblasltInt8DequantAdd(const int32_t* acc,
                                  const float*   act_scale,
                                  const float*   w_scale,
                                  const void*    bias,
                                  const void*    residual,
                                  void*          out,
                                  int            rows,
                                  int            n_cols,
                                  bool           has_bias,
                                  cudaStream_t   stream) {
  if (rows <= 0 || n_cols <= 0) {
    return;
  }
  const int threads = 256;
  const dim3 grid((n_cols + threads - 1) / threads, rows);
  dequant_add_kernel<<<grid, threads, 0, stream>>>(
      acc,
      act_scale,
      w_scale,
      static_cast<const __nv_bfloat16*>(bias),
      static_cast<const __nv_bfloat16*>(residual),
      static_cast<__nv_bfloat16*>(out),
      n_cols,
      has_bias);
}

}  // namespace rtp_llm
