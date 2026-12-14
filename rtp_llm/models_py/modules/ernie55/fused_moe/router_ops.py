"""Fused ERNIE-5.5 split-feature router (cuBLAS BF16->FP32 GEMM + Triton routing).

Reference arithmetic (moe.py:38-69):
  1. ``[g0, g1] = cublas_gemm_bf16_bf16_fp32(x_bf16, [W; W_1]_bf16)`` -> ``[T, 2*E]`` fp32.
  2. ``s = sigmoid(g0) + sigmoid(g1)`` in fp32; ``s_biased = s + expert_bias``.
  3. ``top_indices = topk(s_biased, k)`` (int32).
  4. ``p = s[top_indices]``; if ``topk_norm and k > 1``: ``p = p / (sum(p) + 1e-20)``;
     ``probs = p * rho[top_indices]`` (fp32).
Zero native PyTorch elementwise ops and zero host synchronization.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from rtp_llm.models.ernie55.weight_keys import ErnieW

_TOPK_NORM_EPS = 1e-20
try:
    from rtp_llm.ops.compute_ops import rtp_llm_ops

    _CUBLAS_GEMM_BF16_BF16_FP32 = (
        rtp_llm_ops.cublas_gemm_bf16_bf16_fp32 if rtp_llm_ops is not None else None
    )
    _ERNIE55_ROUTER_TOPK_NORM_RHO = (
        rtp_llm_ops.ernie55_router_topk_norm_rho if rtp_llm_ops is not None else None
    )
except (ImportError, AttributeError):
    _CUBLAS_GEMM_BF16_BF16_FP32 = None
    _ERNIE55_ROUTER_TOPK_NORM_RHO = None


@triton.jit
def _fused_split_feature_topk_norm_rho_kernel(
    logits_ptr,
    bias_ptr,
    rho_ptr,
    probs_out_ptr,
    top_idx_out_ptr,
    stride_l_t,
    stride_p_t,
    stride_i_t,
    num_experts,
    norm_eps,
    TOPK: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    BLOCK_E: tl.constexpr,
    TOPK_NORM: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < num_experts

    row_l = logits_ptr + t * tl.cast(stride_l_t, tl.int64)
    g0 = tl.load(row_l + offs_e, mask=mask_e, other=0.0).to(tl.float32)
    g1 = tl.load(row_l + num_experts + offs_e, mask=mask_e, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)

    s = tl.sigmoid(g0) + tl.sigmoid(g1)
    sb = tl.where(mask_e, s + bias, -float("inf"))

    offs_k = tl.arange(0, TOPK_PAD)
    acc_idx = tl.zeros([TOPK_PAD], dtype=tl.int32)
    acc_s = tl.zeros([TOPK_PAD], dtype=tl.float32)
    sum_p = 0.0

    for j in tl.static_range(TOPK):
        best_idx = tl.argmax(sb, axis=0, tie_break_left=True).to(tl.int32)
        is_sel = offs_e == best_idx
        sel_s = tl.sum(tl.where(is_sel, s, 0.0), axis=0)
        sb = tl.where(is_sel, -float("inf"), sb)

        sum_p = sum_p + sel_s
        slot_mask = offs_k == j
        acc_idx = tl.where(slot_mask, best_idx, acc_idx)
        acc_s = tl.where(slot_mask, sel_s, acc_s)

    mask_k = offs_k < TOPK
    acc_rho = tl.load(rho_ptr + acc_idx.to(tl.int64), mask=mask_k, other=0.0).to(
        tl.float32
    )
    if TOPK_NORM and TOPK > 1:
        probs = (acc_s / (sum_p + norm_eps)) * acc_rho
    else:
        probs = acc_s * acc_rho

    tl.store(
        probs_out_ptr + t * tl.cast(stride_p_t, tl.int64) + offs_k, probs, mask=mask_k
    )
    tl.store(
        top_idx_out_ptr + t * tl.cast(stride_i_t, tl.int64) + offs_k,
        acc_idx,
        mask=mask_k,
    )


def fused_split_feature_route_from_logits(
    logits_01_f32: torch.Tensor,
    expert_bias_f32: torch.Tensor,
    rho_f32: torch.Tensor,
    topk: int = 10,
    topk_norm: bool = True,
    norm_eps: float = _TOPK_NORM_EPS,
    use_two_stage: bool = False,
    use_cuda_kernel: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Route from ``[T, 2*E]`` FP32/BF16 logits to ``(probs_f32 [T, k], top_indices_i32 [T, k])``."""
    assert logits_01_f32.dim() == 2 and logits_01_f32.dtype in (
        torch.float32,
        torch.bfloat16,
    )
    num_tokens, two_e = logits_01_f32.shape
    num_experts = two_e // 2

    if not use_two_stage and num_experts <= 2048 and topk <= 32:
        probs_out = torch.empty(
            (num_tokens, topk), device=logits_01_f32.device, dtype=torch.float32
        )
        idx_out = torch.empty(
            (num_tokens, topk), device=logits_01_f32.device, dtype=torch.int32
        )
        if num_tokens == 0:
            return probs_out, idx_out

        if (
            use_cuda_kernel
            and _ERNIE55_ROUTER_TOPK_NORM_RHO is not None
            and num_experts <= 512
            and _ERNIE55_ROUTER_TOPK_NORM_RHO(
                logits_01_f32,
                expert_bias_f32,
                rho_f32,
                probs_out,
                idx_out,
                bool(topk_norm),
                float(norm_eps),
            )
        ):
            return probs_out, idx_out

        block_e = triton.next_power_of_2(max(num_experts, 16))
        topk_pad = triton.next_power_of_2(max(topk, 16))
        num_warps = 8 if block_e >= 1024 else 1
        grid = (num_tokens,)
        _fused_split_feature_topk_norm_rho_kernel[grid](
            logits_01_f32,
            expert_bias_f32,
            rho_f32,
            probs_out,
            idx_out,
            logits_01_f32.stride(0),
            probs_out.stride(0),
            idx_out.stride(0),
            num_experts,
            float(norm_eps),
            TOPK=topk,
            TOPK_PAD=topk_pad,
            BLOCK_E=block_e,
            TOPK_NORM=topk_norm,
            num_warps=num_warps,
        )
        return probs_out, idx_out

    if num_tokens == 0:
        return (
            torch.empty((0, topk), device=logits_01_f32.device, dtype=torch.float32),
            torch.empty((0, topk), device=logits_01_f32.device, dtype=torch.int32),
        )
    g0, g1 = logits_01_f32.float().split(num_experts, dim=-1)
    s = torch.sigmoid(g0) + torch.sigmoid(g1)
    top_idx = torch.topk(s + expert_bias_f32, k=topk, dim=-1).indices
    p = s.gather(1, top_idx)
    if topk_norm and topk > 1:
        p = p / (p.sum(dim=-1, keepdim=True) + norm_eps)
    return p * rho_f32[top_idx], top_idx.to(torch.int32)


class ErnieFusedSplitFeatureRouter(torch.nn.Module):
    """Fused two-sigmoid split-feature router using cuBLAS BF16->FP32 GEMM + Triton."""

    w01_bf16: torch.Tensor
    expert_bias: torch.Tensor
    rho: torch.Tensor

    def __init__(
        self,
        layer_weights: dict,
        topk: int = 10,
        topk_norm: bool = True,
        norm_eps: float = _TOPK_NORM_EPS,
    ):
        super().__init__()
        if _CUBLAS_GEMM_BF16_BF16_FP32 is None:
            raise RuntimeError("rtp_llm_ops.cublas_gemm_bf16_bf16_fp32 is not built")
        w0 = layer_weights[ErnieW.ernie_router_w].to(torch.bfloat16)
        w1 = layer_weights[ErnieW.ernie_router_w1].to(torch.bfloat16)
        assert w0.dim() == 2 and w0.shape == w1.shape

        self.num_experts, self.hidden_size = w0.shape
        self.topk = int(topk)
        self.topk_norm = bool(topk_norm)
        self.norm_eps = float(norm_eps)

        w01 = torch.cat([w0, w1], dim=0).contiguous()
        bias = layer_weights[ErnieW.ernie_router_bias].to(torch.float32).contiguous()
        rho = layer_weights[ErnieW.ernie_router_rho].to(torch.float32).contiguous()
        assert bias.shape == (self.num_experts,)
        assert rho.shape == (self.num_experts,)

        self.register_buffer("w01_bf16", w01, persistent=False)
        self.register_buffer("expert_bias", bias, persistent=False)
        self.register_buffer("rho", rho, persistent=False)

    def forward(
        self,
        x_bf16: torch.Tensor,
        topk: Optional[int] = None,
        topk_norm: Optional[bool] = None,
        use_two_stage: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(probs_f32 [T, k], top_indices_i32 [T, k])`` from BF16 ``x``."""
        x_2d = x_bf16.reshape(-1, self.hidden_size)
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        logits_01 = _CUBLAS_GEMM_BF16_BF16_FP32(x_2d, self.w01_bf16)
        k_val = self.topk if topk is None else int(topk)
        norm_val = self.topk_norm if topk_norm is None else bool(topk_norm)
        return fused_split_feature_route_from_logits(
            logits_01,
            self.expert_bias,
            self.rho,
            topk=k_val,
            topk_norm=norm_val,
            norm_eps=self.norm_eps,
            use_two_stage=use_two_stage,
        )
