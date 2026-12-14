// Copyright 2026 Alibaba Group Holding Limited.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace rtp_llm {

// Per-token symmetric INT8 quantization of a BF16 [rows, n_cols] matrix.
// Semantics mirror the Triton `_per_token_quant_int8_kernel`: absmax per row
// (floored at 1e-10), q = round(clamp(x / absmax * 127, -128, 127)),
// scale = absmax / 127 in fp32.
void invokeAcblasltInt8Quant(const void* x_bf16,  // __nv_bfloat16*
                             int8_t*     out_q,
                             float*      out_scale,
                             int         rows,
                             int         n_cols,
                             cudaStream_t stream);

}  // namespace rtp_llm
