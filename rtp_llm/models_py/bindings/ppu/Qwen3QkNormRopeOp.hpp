#pragma once

#include "rtp_llm/models_py/bindings/common/Torch_ext.h"
#include "rtp_llm/models_py/bindings/ppu/kernels/qwen3_qk_norm_rope.h"
#include <climits>

namespace rtp_llm {

// False means no mutation. Never retry the reference after launching in place.
static bool tryQwen3QkNormRope(const torch::Tensor& qkv,
                               const torch::Tensor& qw,
                               const torch::Tensor& kw,
                               const torch::Tensor& cache,
                               const torch::Tensor& positions,
                               float eps) {
    if (!qkv.is_cuda() || qkv.get_device() != at::cuda::current_device() ||
        qkv.dim() != 2 || qkv.size(1) != 4096 || qkv.size(0) < 1 || qkv.size(0) > INT_MAX)
        return false;
    const auto packed = [&](const torch::Tensor& t) {
        return t.device() == qkv.device() && t.is_contiguous() && t.scalar_type() == at::kBFloat16 &&
               reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
    };
    if (!packed(qkv) || !packed(qw) || !packed(kw) || qw.dim() != 1 || kw.dim() != 1 ||
        qw.numel() != 128 || kw.numel() != 128 || cache.device() != qkv.device() ||
        cache.scalar_type() != at::kFloat || !cache.is_contiguous() || cache.dim() != 2 ||
        cache.size(1) != 128 || cache.size(0) < 1 || cache.size(0) > INT_MAX ||
        positions.device() != qkv.device() || positions.scalar_type() != at::kInt ||
        !positions.is_contiguous() || positions.dim() != 1 || positions.numel() < qkv.size(0))
        return false;
    launchQwen3QkNormRope(qkv.data_ptr(), qw.data_ptr(), kw.data_ptr(), cache.data_ptr<float>(),
                         positions.data_ptr<int32_t>(), qkv.size(0), cache.size(0), eps, GET_CURRENT_STREAM());
    const auto status = cudaGetLastError();
    TORCH_CHECK(status == cudaSuccess, "Qwen3 QK norm RoPE launch failed: ", cudaGetErrorString(status));
    return true;
}

static bool tryQwen3QkNormRopeKV(const torch::Tensor& qkv,
                               const torch::Tensor& qw,
                               const torch::Tensor& kw,
                               const torch::Tensor& cache,
                               const torch::Tensor& positions,
                               float eps, const torch::Tensor& pages,
                               const torch::Tensor& batch, const torch::Tensor& indptr,
                               const torch::Tensor& indices) {
    if (!qkv.is_cuda() || qkv.get_device() != at::cuda::current_device() ||
        qkv.dim() != 2 || qkv.size(1) != 4096 || qkv.size(0) < 1 || qkv.size(0) > INT_MAX)
        return false;
    const auto packed = [&](const torch::Tensor& t) {
        return t.device() == qkv.device() && t.is_contiguous() && t.scalar_type() == at::kBFloat16 &&
               reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
    };
    if (!packed(qkv) || !packed(qw) || !packed(kw) || qw.dim() != 1 || kw.dim() != 1 ||
        qw.numel() != 128 || kw.numel() != 128 || cache.device() != qkv.device() ||
        cache.scalar_type() != at::kFloat || !cache.is_contiguous() || cache.dim() != 2 ||
        cache.size(1) != 128 || cache.size(0) < 1 || cache.size(0) > INT_MAX ||
        positions.device() != qkv.device() || positions.scalar_type() != at::kInt ||
        !positions.is_contiguous() || positions.dim() != 1 || positions.numel() < qkv.size(0))
        return false;
    auto vector = [&](const torch::Tensor& t) {
        return t.device() == qkv.device() && t.is_contiguous() && t.scalar_type() == at::kInt &&
               t.dim() == 1 && t.numel() > 0 && t.numel() <= INT_MAX;
    };
    // The fused writer computes the V offset in int, in packs of 8 BF16 values.
    constexpr int packs_per_token = 8 * (128 / 8);
    if (!packed(pages) || pages.dim() != 5 || pages.size(0) <= 0 || pages.size(0) > INT_MAX ||
        pages.size(1) != 2 || pages.size(2) != 8 || pages.size(4) != 128 ||
        pages.size(3) <= 0 || pages.size(3) > INT_MAX / packs_per_token ||
        !vector(batch) || !vector(indptr) || !vector(indices) ||
        indptr.numel() < 2 || batch.numel() < qkv.size(0))
        return false;
    launchQwen3QkNormRopeKV(qkv.data_ptr(), qw.data_ptr(), kw.data_ptr(), cache.data_ptr<float>(),
                            positions.data_ptr<int32_t>(), qkv.size(0), cache.size(0), eps,
                            pages.data_ptr(), batch.data_ptr<int32_t>(), indptr.data_ptr<int32_t>(),
                            indices.data_ptr<int32_t>(), pages.size(3), pages.size(0),
                            indptr.numel()-1, indices.numel(), reinterpret_cast<cudaStream_t>(GET_CURRENT_STREAM()));
    const auto status = cudaGetLastError();
    TORCH_CHECK(status == cudaSuccess, "Qwen3 QK norm RoPE launch failed: ", cudaGetErrorString(status));
    return true;
}

}  // namespace rtp_llm
