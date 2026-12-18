// Copyright 2026 Alibaba Group Holding Limited.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

namespace rtp_llm {
void launchQwen3QkNormRope(void* x, const void* q_gamma, const void* k_gamma,
                           const float* cache, const int32_t* pos, int rows,
                           int cache_rows, float eps, cudaStream_t stream);
}  // namespace rtp_llm
