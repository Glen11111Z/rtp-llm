// Copyright 2026 Alibaba Group Holding Limited.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace rtp_llm {

void invokeQwen3DownNormQuant(const int32_t* acc, const float* act_scale, const float* w_scale,
                              const void* residual, const void* gamma, void* out, int8_t* q,
                              float* scale, float eps, int rows, cudaStream_t stream);

// Per-row RMSNorm + symmetric INT8 quantisation, matching the Triton fused
// producer: normalise in fp32, round the result to bf16, then quantise with
// absmax per row. `gamma` is bf16 [K]; `x` is bf16 [rows, K].
void invokeAcblasltInt8RmsnormQuant(const void*  x_bf16,
                                    const void*  gamma_bf16,
                                    int8_t*      out_q,
                                    float*       out_scale,
                                    float        eps,
                                    int          rows,
                                    int          n_cols,
                                    cudaStream_t stream);

// h = bf16(residual + x) written to out_h, then per-row RMSNorm(h) * gamma
// quantised to INT8 with the same arithmetic as invokeAcblasltInt8RmsnormQuant.
void invokeAcblasltInt8AddRmsnormQuant(const void*  residual_bf16,
                                       const void*  x_bf16,
                                       const void*  gamma_bf16,
                                       void*        out_h_bf16,
                                       int8_t*      out_q,
                                       float*       out_scale,
                                       float        eps,
                                       int          rows,
                                       int          n_cols,
                                       cudaStream_t stream);

// h = bf16(residual + bf16(acc*as*ws + bias)) written to out_h, then per-row
// RMSNorm(h) * gamma quantised to INT8 (same arithmetic as the two-step path).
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
                                              cudaStream_t   stream);

// Dequantise a gate|up int32 accumulator, apply SiLU(gate) * up and quantise
// per row, matching `silu_mul_per_token_quant_int8_dense_from_acc`.
void invokeAcblasltInt8SiluMulQuantFromAcc(const int32_t* acc,
                                           const float*   act_scale,
                                           const float*   w_scale,
                                           const void*    bias,  // bf16 [2K], optional
                                           int8_t*        out_q,
                                           float*         out_scale,
                                           int            rows,
                                           int            gate_up_cols,  // 2K
                                           bool           has_bias,
                                           bool           bf16_round,
                                           cudaStream_t   stream);

// out = bf16(residual + bf16(acc * act_scale * w_scale + bias)).
void invokeAcblasltInt8DequantAdd(const int32_t* acc,
                                  const float*   act_scale,
                                  const float*   w_scale,
                                  const void*    bias,      // bf16 [N], optional
                                  const void*    residual,  // bf16 [rows, N]
                                  void*          out,       // bf16 [rows, N]
                                  int            rows,
                                  int            n_cols,
                                  bool           has_bias,
                                  cudaStream_t   stream);

}  // namespace rtp_llm
