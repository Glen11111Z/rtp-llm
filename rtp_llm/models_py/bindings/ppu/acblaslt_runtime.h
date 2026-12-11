// Copyright 2026 Alibaba Group Holding Limited.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace rtp_llm {
namespace acblaslt {

// Opaque plan; concrete definition lives in acblaslt_runtime.cc, which is the
// only translation unit that includes the PPU SDK headers (they redefine
// __half/__half2 and collide with cuda_fp16.h inside torch TUs).
struct Plan;

// Loads libacblasLt.so lazily on first call. Returns false with a reason in
// *err when the library or a required symbol is missing.
bool ensureLoaded(std::string* err);

Plan* createPlan(const void* a,
                 const void* w,
                 void* acc,
                 int64_t m,
                 int64_t n,
                 int64_t k,
                 void* workspace,
                 size_t workspace_bytes,
                 int64_t pick,
                 std::string* err);

void destroyPlan(Plan* plan);

// Runs the cached IMMA matmul on `stream` (hggcStream_t as void*). Returns
// false with a reason in *err. Accumulator rows beyond the GEMM M are stale.
bool runGemm(Plan* plan, void* stream, std::string* err);

// Runs the matmul, then dequantizes the first `rows` accumulator rows into
// bf16 `out`. Returns false with a reason in *err.
bool runPlan(Plan* plan,
             const void* act_scale,
             const void* w_scale,
             void* out,
             const void* bias,
             bool has_bias,
             int64_t rows,
             void* stream,
             std::string* err);

// Updates the A/acc/workspace pointers before a run; descriptors stay valid
// for the same (M, N, K), so one cached plan can serve every call. Threads
// must not share a workspace: the kernel touches it while in flight.
void updatePlanBuffers(Plan* plan, const void* a, void* acc, void* ws, size_t ws_bytes);

int64_t planAlgo(const Plan* plan);
int64_t planWorkspaceRequired(const Plan* plan);

}  // namespace acblaslt
}  // namespace rtp_llm
