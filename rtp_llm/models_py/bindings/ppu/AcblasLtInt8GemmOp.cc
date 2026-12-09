// Copyright 2026 Alibaba Group Holding Limited.
// SPDX-License-Identifier: Apache-2.0
#include "rtp_llm/models_py/bindings/ppu/AcblasLtInt8GemmOp.h"

#ifdef USE_PPU
#include <cstdint>
#include <string>

#include "rtp_llm/models_py/bindings/common/Torch_ext.h"
#include "rtp_llm/models_py/bindings/ppu/acblaslt_runtime.h"

namespace rtp_llm {

struct AcblasLtInt8Gemm::Impl {
  acblaslt::Plan* plan = nullptr;
  torch::Tensor A, W, acc, ws;
  int64_t M = 0, N = 0;
};

AcblasLtInt8Gemm::AcblasLtInt8Gemm(torch::Tensor A,
                                   torch::Tensor W,
                                   torch::Tensor acc,
                                   torch::Tensor workspace,
                                   int64_t pick)
    : impl_(new Impl()) {
  TORCH_CHECK(A.is_cuda() && W.is_cuda() && acc.is_cuda() && workspace.is_cuda(),
              "acblasLt INT8 tensors must be CUDA");
  TORCH_CHECK(A.scalar_type() == torch::kChar && W.scalar_type() == torch::kChar,
              "A/W must be int8");
  TORCH_CHECK(acc.scalar_type() == torch::kInt, "acc must be int32");
  TORCH_CHECK(A.dim() == 2 && W.dim() == 2 && acc.dim() == 2, "A/W/acc must be 2D");
  TORCH_CHECK(A.is_contiguous() && W.is_contiguous() && acc.is_contiguous(),
              "A/W/acc must be contiguous");

  const int64_t M = A.size(0), K = A.size(1), N = W.size(0);
  TORCH_CHECK(W.size(1) == K && acc.size(0) == M && acc.size(1) == N,
              "shape mismatch: A=[", M, ",", K, "] W=[", N, ",", K,
              "] acc=[", acc.size(0), ",", acc.size(1), "]");
  impl_->A = A;
  impl_->W = W;
  impl_->acc = acc;
  impl_->ws = workspace;
  impl_->M = M;
  impl_->N = N;

  std::string err;
  TORCH_CHECK(acblaslt::ensureLoaded(&err), "acblasLt unavailable: ", err);
  impl_->plan = acblaslt::createPlan(A.data_ptr(),
                                     W.data_ptr(),
                                     acc.data_ptr(),
                                     M,
                                     N,
                                     K,
                                     workspace.data_ptr(),
                                     static_cast<size_t>(workspace.numel()),
                                     pick,
                                     &err);
  TORCH_CHECK(impl_->plan != nullptr, "acblasLt plan: ", err);
}

AcblasLtInt8Gemm::~AcblasLtInt8Gemm() {
  acblaslt::destroyPlan(impl_->plan);
  delete impl_;
}

void AcblasLtInt8Gemm::run(torch::Tensor act_scale,
                           torch::Tensor w_scale,
                           torch::Tensor out,
                           int64_t rows,
                           torch::Tensor bias) {
  const int64_t n_cols = impl_->N;
  TORCH_CHECK(rows > 0 && rows <= impl_->M, "rows must be in (0, M], got ", rows,
              " M=", impl_->M);
  TORCH_CHECK(act_scale.is_cuda() && act_scale.scalar_type() == torch::kFloat &&
                  act_scale.is_contiguous() && act_scale.numel() == rows,
              "act_scale must be contiguous fp32 [rows]");
  TORCH_CHECK(w_scale.is_cuda() && w_scale.scalar_type() == torch::kFloat &&
                  w_scale.is_contiguous() && w_scale.numel() == n_cols,
              "w_scale must be contiguous fp32 [N]");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kBFloat16 &&
                  out.is_contiguous() && out.numel() == rows * n_cols,
              "out must be contiguous bf16 [rows, N]");
  const bool has_bias = bias.defined() && bias.numel() > 0;
  if (has_bias) {
    TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == torch::kBFloat16 &&
                    bias.is_contiguous() && bias.numel() == n_cols,
                "bias must be contiguous bf16 [N]");
  }

  std::string err;
  const bool ok = acblaslt::runPlan(impl_->plan,
                                    act_scale.data_ptr(),
                                    w_scale.data_ptr(),
                                    out.data_ptr(),
                                    has_bias ? bias.data_ptr() : nullptr,
                                    has_bias,
                                    rows,
                                    reinterpret_cast<void*>(GET_CURRENT_STREAM()),
                                    &err);
  TORCH_CHECK(ok, err);
}

void AcblasLtInt8Gemm::run_gemm() {
  std::string err;
  const bool ok = acblaslt::runGemm(
      impl_->plan, reinterpret_cast<void*>(GET_CURRENT_STREAM()), &err);
  TORCH_CHECK(ok, err);
}

int64_t AcblasLtInt8Gemm::algo() const {
  return acblaslt::planAlgo(impl_->plan);
}

int64_t AcblasLtInt8Gemm::workspace_required() const {
  return acblaslt::planWorkspaceRequired(impl_->plan);
}

}  // namespace rtp_llm
#endif
