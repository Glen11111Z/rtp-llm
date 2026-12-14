"""Hy4-flash iHC hyper-connection streams (fp32 eager fallback + fused CUDA/Triton)."""

from typing import Dict

import torch
import torch.nn.functional as F

from rtp_llm.models.hy4flash.weight_keys import Hy4W
from rtp_llm.models_py.modules.hy4flash import hc_pre_kernel, ihc_epilogue_kernels
from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm


def _maybe_squeeze_hc_1d(t: torch.Tensor) -> torch.Tensor:
    return t.squeeze(-1) if (t.dim() == 2 and t.shape[-1] == 1) else t


def _inv_rms(flat: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.rsqrt(flat.float().square().mean(dim=-1, keepdim=True) + eps).to(
        flat.dtype
    )


def _flatten_streams(streams: torch.Tensor) -> tuple[torch.Tensor, int]:
    dim = 2 if streams.dim() == 4 else 1
    return streams.flatten(dim).float(), dim


class Hy4HyperConnection:
    """One sublayer's stream gate (attn_hc / ffn_hc)."""

    def __init__(self, args, lw: Dict, sublayer: str):
        self.n, self.c = args.hc_mult, args.dim
        self.eps, self.norm_eps, self.magnitude = (
            args.hc_eps,
            args.norm_eps,
            args.hc_magnitude,
        )
        fn_key, base_key, scale_key = (
            (Hy4W.hy4_hc_attn_fn, Hy4W.hy4_hc_attn_base, Hy4W.hy4_hc_attn_scale)
            if sublayer == "attn"
            else (Hy4W.hy4_hc_ffn_fn, Hy4W.hy4_hc_ffn_base, Hy4W.hy4_hc_ffn_scale)
        )
        self.fn = lw[fn_key].float()
        self.base = lw[base_key].float()
        self.scale = _maybe_squeeze_hc_1d(lw[scale_key].float())
        if self.fn.shape != (2 * self.n, self.n * self.c):
            raise ValueError(
                f"hy4 hc fn shape {tuple(self.fn.shape)} != {(2 * self.n, self.n * self.c)}"
            )

    def __call__(self, streams: torch.Tensor):
        pre, post = self._compute_pre_post(streams)
        sdim = 2 if streams.dim() == 4 else 1
        return post, (pre.unsqueeze(-1) * streams.float()).sum(dim=sdim).to(
            streams.dtype
        )

    def _compute_pre_post(self, streams: torch.Tensor):
        flat, _ = _flatten_streams(streams)
        mixes = F.linear(flat, self.fn) * _inv_rms(flat, self.norm_eps)
        pre_b, post_b = self.base.split(self.n, dim=-1)
        pre_scale, post_scale = self.scale.unbind(0)
        pre_logits, post_logits = mixes.split(self.n, dim=-1)
        pre = torch.sigmoid(pre_logits * pre_scale + pre_b) + self.eps
        post = (
            self.magnitude * torch.sigmoid(post_logits * post_scale + post_b) + self.eps
        )
        return pre, post

    def forward_norm(self, streams: torch.Tensor, gamma: torch.Tensor, eps: float):
        fused = hc_pre_kernel.ihc_pre_mix_rmsnorm(
            streams,
            self.fn,
            self.scale,
            self.base,
            gamma,
            norm_eps=self.norm_eps,
            hc_eps=self.eps,
            rms_eps=eps,
            magnitude=self.magnitude,
            hc_mult=self.n,
        )
        if fused is not None:
            return fused
        post, mixed = self(streams)
        return post, hy4_rmsnorm(mixed, gamma, eps)

    @staticmethod
    def combine(
        post: torch.Tensor, sublayer_out: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        merged = ihc_epilogue_kernels.ihc_post_merge(
            post, sublayer_out, residual, hc_mult=int(residual.shape[-2])
        )
        if merged is not None:
            return merged
        return (
            post.float().unsqueeze(-1) * sublayer_out.float().unsqueeze(-2)
            + residual.float()
        ).to(residual.dtype)


class Hy4HyperHead:
    """Final stream collapse before the shared RMSNorm."""

    def __init__(self, args, gw: Dict):
        self.n, self.eps, self.norm_eps = args.hc_mult, args.hc_eps, args.norm_eps
        self.fn = gw[Hy4W.hy4_hc_head_fn].float()
        self.base = gw[Hy4W.hy4_hc_head_base].float()
        self.scale = _maybe_squeeze_hc_1d(gw[Hy4W.hy4_hc_head_scale].float())

    def __call__(self, streams: torch.Tensor) -> torch.Tensor:
        flat, sdim = _flatten_streams(streams)
        mixes = F.linear(flat, self.fn) * _inv_rms(flat, self.norm_eps)
        pre = torch.sigmoid(mixes * self.scale.float() + self.base) + self.eps
        return (pre.unsqueeze(-1) * streams.float()).sum(dim=sdim).to(streams.dtype)

    def forward_norm(
        self, streams: torch.Tensor, gamma: torch.Tensor, eps: float
    ) -> torch.Tensor:
        fused = hc_pre_kernel.ihc_head_rmsnorm(
            streams,
            self.fn,
            self.scale,
            self.base,
            gamma,
            norm_eps=self.norm_eps,
            hc_eps=self.eps,
            rms_eps=eps,
            hc_mult=self.n,
        )
        return fused if fused is not None else hy4_rmsnorm(self(streams), gamma, eps)
