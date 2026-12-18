// Copyright 2026 Alibaba Group Holding Limited.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifdef USE_PPU
#include <torch/extension.h>
#include <utility>

namespace rtp_llm {

// One int8 IMMA GEMM plus the dequantisation epilogue, in a single host call.
// Holds the vendor handle/descriptors so per-step work is matmul + kernel only.
class AcblasLtInt8Gemm {
 public:
  AcblasLtInt8Gemm(torch::Tensor A,
                   torch::Tensor W,
                   torch::Tensor acc,
                   torch::Tensor workspace,
                   int64_t pick);

  // Linear mode: one instance per layer; plans are cached per (thread, M).
  AcblasLtInt8Gemm(torch::Tensor W, torch::Tensor workspace, int64_t pick);
  ~AcblasLtInt8Gemm();

  AcblasLtInt8Gemm(const AcblasLtInt8Gemm&) = delete;
  AcblasLtInt8Gemm& operator=(const AcblasLtInt8Gemm&) = delete;

  // Matmul + fused dequant of the first `rows` accumulator rows into bf16 out.
  void run(torch::Tensor act_scale,
           torch::Tensor w_scale,
           torch::Tensor out,
           int64_t rows,
           torch::Tensor bias);

  // Matmul only; leaves the int32 accumulator live for a fused downstream kernel.
  void run_gemm();

  // Single-call path: pads q, finds/creates the cached plan, runs GEMM+dequant.
  // The optional workspace overrides the one captured at construction so each
  // calling thread can keep its own vendor scratch buffer.
  torch::Tensor run_fast(torch::Tensor q,
                         torch::Tensor q_scale,
                         torch::Tensor w_scale,
                         torch::Tensor acc,
                         torch::Tensor out,
                         torch::Tensor bias,
                         torch::Tensor workspace);

  // Same plan cache as run_fast(), but stops after the matmul so a fused
  // downstream kernel can consume the int32 accumulator.
  void run_gemm_fast(torch::Tensor q, torch::Tensor acc, torch::Tensor workspace);

  // Like run_fast(), but allocates the int32 accumulator in C++ so Python does
  // not create/slice a transient tensor per call.
  torch::Tensor run_fast_alloc(torch::Tensor q,
                               torch::Tensor q_scale,
                               torch::Tensor w_scale,
                               torch::Tensor bias,
                               torch::Tensor workspace);

  // INT8 linear with activation quantization fused in: one host call performs
  // per-token quantization, GEMM and dequant, returning bf16 [rows, N].
  torch::Tensor forward_bf16(torch::Tensor x,
                             torch::Tensor w_scale,
                             torch::Tensor bias,
                             torch::Tensor workspace);
  // RMSNorm+quant fused with GEMM+dequant (QKV / up projections).
  torch::Tensor forward_rmsnorm_bf16(torch::Tensor x,
                                     torch::Tensor gamma,
                                     double        eps,
                                     torch::Tensor w_scale,
                                     torch::Tensor bias,
                                     torch::Tensor workspace);

  // RMSNorm+quant fused with the matmul only; the int32 accumulator feeds the
  // fused MLP tail.
  std::tuple<torch::Tensor, torch::Tensor, int64_t> forward_rmsnorm_int32(
      torch::Tensor x, torch::Tensor gamma, double eps, torch::Tensor workspace);

  // MLP tail on the down projection: SiLU*mul+quant from the up accumulator,
  // down GEMM and dequant+residual, all in one host call.
  torch::Tensor mlp_tail(torch::Tensor acc,
                         torch::Tensor act_scale,
                         torch::Tensor up_w_scale,
                         torch::Tensor up_bias,
                         torch::Tensor residual,
                         torch::Tensor down_w_scale,
                         torch::Tensor down_bias,
                         int64_t       rows,
                         torch::Tensor workspace);

  // Whole MLP block in one host call: rmsnorm+quant+up GEMM on `up`, then the
  // tail on this (down) op. Saves one Python/pybind round trip per layer.
  torch::Tensor mlp_block(AcblasLtInt8Gemm& up,
                          torch::Tensor     x,
                          torch::Tensor     gamma,
                          double            eps,
                          torch::Tensor     up_w_scale,
                          torch::Tensor     up_bias,
                          torch::Tensor     residual,
                          torch::Tensor     down_w_scale,
                          torch::Tensor     down_bias,
                          torch::Tensor     workspace);

  // residual-add + RMSNorm+quant fused with the matmul; returns
  // (acc, act_scale, rows, hidden_bf16) where hidden is bf16(residual + x).
  std::tuple<torch::Tensor, torch::Tensor, int64_t, torch::Tensor>
  add_rmsnorm_int32(torch::Tensor residual,
                    torch::Tensor x,
                    torch::Tensor gamma,
                    double        eps,
                    torch::Tensor workspace);

  // Whole MLP block when the attention residual has not been added yet:
  // add + RMSNorm + up GEMM + tail in one host call.
  torch::Tensor mlp_block_add(AcblasLtInt8Gemm& up,
                              torch::Tensor     residual,
                              torch::Tensor     x,
                              torch::Tensor     gamma,
                              double            eps,
                              torch::Tensor     up_w_scale,
                              torch::Tensor     up_bias,
                              torch::Tensor     down_w_scale,
                              torch::Tensor     down_bias,
                              torch::Tensor     workspace);

  // Entire post-attention path in one host call: o_proj quant + int32 GEMM,
  // fused dequant + residual add + RMSNorm + quant, up GEMM, SiLU*up + quant,
  // down GEMM and dequant + residual.
  torch::Tensor mlp_block_from_attn(AcblasLtInt8Gemm& o,
                                    AcblasLtInt8Gemm& up,
                                    torch::Tensor     x,
                                    torch::Tensor     o_w_scale,
                                    torch::Tensor     o_bias,
                                    torch::Tensor     residual,
                                    torch::Tensor     gamma,
                                    double            eps,
                                    torch::Tensor     up_w_scale,
                                    torch::Tensor     up_bias,
                                    torch::Tensor     down_w_scale,
                                    torch::Tensor     down_bias,
                                    torch::Tensor     workspace);

  std::pair<torch::Tensor, torch::Tensor> mlp_block_from_attn_next(
    AcblasLtInt8Gemm& o, AcblasLtInt8Gemm& up, torch::Tensor x,
    torch::Tensor o_w_scale, torch::Tensor o_bias, torch::Tensor residual,
    torch::Tensor gamma, double eps, torch::Tensor up_w_scale,
    torch::Tensor up_bias, torch::Tensor down_w_scale, torch::Tensor down_bias,
    torch::Tensor workspace, AcblasLtInt8Gemm& next_qkv, torch::Tensor next_gamma,
    double next_eps, torch::Tensor next_w_scale);

  // Allocate complete output tensors; keep temporary INT32 buffers bounded by cap.
  torch::Tensor qwen3_chunked_qkv(
    torch::Tensor x, torch::Tensor gamma, double eps, torch::Tensor w_scale,
    torch::Tensor workspace, int64_t cap);
  std::pair<torch::Tensor, torch::Tensor> qwen3_chunked_block(
    AcblasLtInt8Gemm& o, AcblasLtInt8Gemm& up, torch::Tensor x,
    torch::Tensor o_w_scale, torch::Tensor residual, torch::Tensor gamma,
    double eps, torch::Tensor up_w_scale, torch::Tensor down_w_scale,
    torch::Tensor workspace, int64_t cap, AcblasLtInt8Gemm* next_qkv,
    torch::Tensor next_gamma, double next_eps, torch::Tensor next_w_scale);

  int64_t algo() const;
  int64_t workspace_required() const;
  int64_t num_plans() const;

 private:
  torch::Tensor run_fast_into(
    torch::Tensor q, torch::Tensor q_scale, torch::Tensor w_scale,
    torch::Tensor bias, torch::Tensor workspace, torch::Tensor out);
  torch::Tensor rmsnorm_into(
    torch::Tensor x, torch::Tensor gamma, double eps, torch::Tensor w_scale,
    torch::Tensor bias, torch::Tensor workspace, torch::Tensor out);
  // A call-local continuation. Never retain activation buffers on a layer.
  struct NextProjection {
    AcblasLtInt8Gemm& op;
    torch::Tensor gamma;
    double eps;
    torch::Tensor weight_scale;
    torch::Tensor output;
  };
  torch::Tensor mlp_tail_impl(
    torch::Tensor acc, torch::Tensor act_scale, torch::Tensor up_w_scale,
    torch::Tensor up_bias, torch::Tensor residual, torch::Tensor down_w_scale,
    torch::Tensor down_bias, int64_t rows, torch::Tensor workspace,
    NextProjection* next, torch::Tensor destination = {});
  torch::Tensor mlp_block_from_attn_impl(
    AcblasLtInt8Gemm& o, AcblasLtInt8Gemm& up, torch::Tensor x,
    torch::Tensor o_w_scale, torch::Tensor o_bias, torch::Tensor residual,
    torch::Tensor gamma, double eps, torch::Tensor up_w_scale,
    torch::Tensor up_bias, torch::Tensor down_w_scale, torch::Tensor down_bias,
    torch::Tensor workspace, NextProjection* next, torch::Tensor destination = {});
  struct Impl;
  Impl* impl_;
};

}  // namespace rtp_llm
#endif
