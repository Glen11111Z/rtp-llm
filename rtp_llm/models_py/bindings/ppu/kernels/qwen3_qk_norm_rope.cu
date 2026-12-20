// Copyright 2026 Alibaba Group Holding Limited.
// SPDX-License-Identifier: Apache-2.0
#include "rtp_llm/models_py/bindings/ppu/kernels/qwen3_qk_norm_rope.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace rtp_llm {
namespace {
using BF = __nv_bfloat16;
struct alignas(16) Pack {
    BF v[8];
};

// Packed [M, 16 Q + 8 K + 8 V, 128]. Two heads per warp. Each lane
// owns 8 consecutive channels, matching the reduction order of the
// 128-wide FlashInfer persistent RMSNorm. V is never touched.
template<bool WriteKV>
__global__ void qwen3_qk_norm_rope_kernel(
    Pack* __restrict__ x, const Pack* q_gamma, const Pack* k_gamma,
    const float* __restrict__ cache, const int32_t* __restrict__ pos,
    int cache_rows, float eps, Pack* pages, const int32_t* batch,
    const int32_t* indptr, const int32_t* indices, const int32_t* positions,
    int page_size, int num_pages, int batch_size, int num_indices) {
    const int t = blockIdx.x;
    const int h = blockIdx.y * 8 + threadIdx.x / 16;
    const int lane = threadIdx.x % 16;
    const int p = pos[t];
    if (static_cast<unsigned>(p) >= static_cast<unsigned>(cache_rows)) {
        if (WriteKV) asm volatile("trap;");
        // Reject an invalid cache index without an out-of-bounds read.
        return;
    }
    Pack* ptr = x + (static_cast<int64_t>(t) * 32 + h) * 16 + lane;
    Pack a = *ptr;
    const Pack g = (h < 16 ? q_gamma : k_gamma)[lane];
    const float* table = cache + static_cast<int64_t>(p) * 128 + (lane % 8) * 8;
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = __bfloat162float(a.v[i]);
        ss += v * v;
    }
#pragma unroll
    for (int off = 8; off; off >>= 1)
        ss += __shfl_xor_sync(0xffffffff, ss, off);
    float inv;
    const float mean = ss * (1.0f / 128.0f) + eps;
    asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(mean));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        // Retain the BF16 store boundary before the non-interleaved rotation.
        const float v = __bfloat162float(a.v[i]) * inv * __bfloat162float(g.v[i]);
        const float own = __bfloat162float(__float2bfloat16_rn(v));
        const float pair = __shfl_xor_sync(0xffffffff, own, 8);
        // Match the PPU FlashInfer RoPE binary: separate roundings on
        // element 0 of each vector, a fused cos multiply-add on 1..7.
        // Revalidate against the reference when changing compiler or backend.
        const float sin_term = __fmul_rn(lane < 8 ? -pair : pair, table[i + 64]);
        const float r = i == 0 ? __fadd_rn(__fmul_rn(own, table[i]), sin_term)
                               : __fmaf_rn(own, table[i], sin_term);
        a.v[i] = __float2bfloat16_rn(r);
    }
    *ptr = a;
    if (WriteKV && h >= 16) {
        const int seq = batch[t];
        const int at = positions[t];
        if (static_cast<unsigned>(seq) >= static_cast<unsigned>(batch_size))
            asm volatile("trap;");
        const int64_t index = static_cast<int64_t>(indptr[seq]) + at / page_size;
        if (index < 0 || index >= num_indices || index >= indptr[seq + 1])
            asm volatile("trap;");
        const int page = indices[index];
        if (static_cast<unsigned>(page) >= static_cast<unsigned>(num_pages))
            asm volatile("trap;");
        const int64_t k = ((static_cast<int64_t>(page) * 16 + h - 16) * page_size
                           + at % page_size) * 16 + lane;
        pages[k] = a;
        pages[k + 8 * page_size * 16] = ptr[8 * 16];
    }
}
}  // namespace

void launchQwen3QkNormRope(void* x, const void* q_gamma, const void* k_gamma,
                           const float* cache, const int32_t* pos, int rows,
                           int cache_rows, float eps, cudaStream_t stream) {
    if (rows == 0) return;
    qwen3_qk_norm_rope_kernel<false><<<dim3(rows, 3), 128, 0, stream>>>(
        static_cast<Pack*>(x), static_cast<const Pack*>(q_gamma),
        static_cast<const Pack*>(k_gamma), cache, pos, cache_rows, eps, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0);
}

void launchQwen3QkNormRopeKV(void* x, const void* q_gamma, const void* k_gamma,
                             const float* cache, const int32_t* pos, int rows,
                             int cache_rows, float eps, void* pages, const int32_t* batch,
                             const int32_t* indptr, const int32_t* indices, int page_size,
                             int num_pages, int batch_size, int num_indices, cudaStream_t stream) {
    if (rows == 0) return;
    qwen3_qk_norm_rope_kernel<true><<<dim3(rows, 3), 128, 0, stream>>>(
        static_cast<Pack*>(x), static_cast<const Pack*>(q_gamma), static_cast<const Pack*>(k_gamma),
        cache, pos, cache_rows, eps, static_cast<Pack*>(pages), batch, indptr, indices, pos,
        page_size, num_pages, batch_size, num_indices);
}
}  // namespace rtp_llm
