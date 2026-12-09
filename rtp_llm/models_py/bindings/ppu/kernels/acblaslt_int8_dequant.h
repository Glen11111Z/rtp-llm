// Copyright 2026 Alibaba Group Holding Limited.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace rtp_llm {

// out[r, c] = bf16(acc[r, c] * act_scale[r] * w_scale[c] + bias[c])
void invokeAcblasltInt8Dequant(const int32_t* acc,
                               const float* act_scale,
                               const float* w_scale,
                               const void* bias,  // __nv_bfloat16*, optional
                               void* out,         // __nv_bfloat16*
                               int rows,
                               int n_cols,
                               bool has_bias,
                               cudaStream_t stream);

}  // namespace rtp_llm
