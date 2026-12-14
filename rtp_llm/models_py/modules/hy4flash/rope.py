"""Hy4-flash 3D interleaved M-RoPE with per-layer-type frequency tables."""

from typing import Dict

import torch
from rtp_llm.models_py.modules.hy4flash._utils import _HAS_TRITON, tl, triton


class Hy4Rope:
    def __init__(self, args):
        self.section = list(args.mrope_section)
        if sum(self.section) * 2 != args.qk_rope:
            raise ValueError(
                f"hy4 mrope section {self.section} must sum to rope dim/2 ({args.qk_rope // 2})"
            )
        dim = args.qk_rope
        ar = torch.arange(0, dim, 2, dtype=torch.float32, device="cpu") / dim
        self.tables: Dict[str, torch.Tensor] = {
            "indexed_attention": 1.0 / (args.rope_theta_indexed**ar),
            "sliding_attention": 1.0 / (args.rope_theta_sliding**ar),
        }
        self._device_tables: Dict[tuple, torch.Tensor] = {}
        self._plane_ids: torch.Tensor | None = None

    def _recompose(self, freq: torch.Tensor) -> torch.Tensor:
        freqs_thw = freq[0]
        for plane, offset in ((1, 1), (2, 2)):
            idx = slice(offset, self.section[plane] * 3, 3)
            freqs_thw[..., idx] = freq[plane][..., idx]
        return torch.cat((freqs_thw, freqs_thw), dim=-1)

    def cos_sin(
        self,
        position_ids: torch.Tensor,
        layer_type: str,
        *,
        allow_broadcast: bool = False,
    ) -> tuple:
        fused = _rope_cos_sin_fused(
            self, position_ids, layer_type, allow_broadcast=allow_broadcast
        )
        if fused is not None:
            return fused
        if position_ids.dim() == 2:
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        freq = self._recompose(
            position_ids[..., None].float()
            * self._inv_for(layer_type, position_ids.device)
        )
        return freq.cos(), freq.sin()

    def _inv_for(self, layer_type: str, device: torch.device) -> torch.Tensor:
        key = (layer_type, device)
        if key not in self._device_tables:
            self._device_tables[key] = self.tables[layer_type].to(device)
        return self._device_tables[key]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    return torch.stack((-x[..., 1::2], x[..., 0::2]), dim=-1).flatten(-2)


def _interleave_dup_halves(t: torch.Tensor) -> torch.Tensor:
    return t[..., : t.shape[-1] // 2].repeat_interleave(2, dim=-1)


def apply_hy4_rope(
    q_rot: torch.Tensor, k_rot: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
):
    from rtp_llm.models_py.modules.hy4flash import fused_kv_write

    if k_rot is q_rot and fused_kv_write._can_use_q_rope(q_rot, None, cos, sin):
        qo, _ = fused_kv_write.fused_q_rope(q_rot, None, cos, sin)
        return qo, qo
    k_arg = k_rot if (k_rot is not None and k_rot.dim() == 4) else None
    if k_arg is not None and fused_kv_write._can_use_q_rope(q_rot, k_arg, cos, sin):
        return fused_kv_write.fused_q_rope(q_rot, k_arg, cos, sin)
    if cos.dim() == 3:
        cos, sin = cos.unsqueeze(2), sin.unsqueeze(2)
    dtype = q_rot.dtype
    cos = _interleave_dup_halves(cos).to(dtype)
    sin = _interleave_dup_halves(sin).to(dtype)
    q_out = (q_rot.float() * cos) + (_rotate_half(q_rot).float() * sin)
    k_out = (k_rot.float() * cos) + (_rotate_half(k_rot).float() * sin)
    return q_out.to(dtype), k_out.to(dtype)


if _HAS_TRITON:

    @triton.jit
    def _hy4_cos_sin_kernel(
        pos_ptr,
        inv_ptr,
        plane_ptr,
        cos_ptr,
        sin_ptr,
        S,
        p_s0,
        p_s1,
        p_s2,
        R: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        p_off = (pid // S) * p_s0 + (pid % S) * p_s1
        pos0 = tl.load(pos_ptr + p_off).to(tl.float32)
        pos1 = tl.load(pos_ptr + p_s2 + p_off).to(tl.float32)
        pos2 = tl.load(pos_ptr + 2 * p_s2 + p_off).to(tl.float32)
        offs = tl.arange(0, BLOCK_R)
        rmask = offs < R // 2
        inv = tl.load(inv_ptr + offs, mask=rmask, other=0.0)
        plane = tl.load(plane_ptr + offs, mask=rmask, other=0)
        freq = tl.where(plane == 1, pos1, tl.where(plane == 2, pos2, pos0)) * inv
        c, sn = tl.cos(freq), tl.sin(freq)
        base = pid * R + offs
        tl.store(cos_ptr + base, c, mask=rmask)
        tl.store(cos_ptr + base + R // 2, c, mask=rmask)
        tl.store(sin_ptr + base, sn, mask=rmask)
        tl.store(sin_ptr + base + R // 2, sn, mask=rmask)

    @triton.jit
    def _hy4_cos_sin_tiled_kernel(
        pos_ptr,
        inv_ptr,
        plane_ptr,
        cos_ptr,
        sin_ptr,
        T,
        S,
        p_s0,
        p_s1,
        p_s2,
        R: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BT: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
        tmask = tok < T
        p_off = (tok // S) * p_s0 + (tok % S) * p_s1
        pos0 = tl.load(pos_ptr + p_off, mask=tmask, other=0).to(tl.float32)
        pos1 = tl.load(pos_ptr + p_s2 + p_off, mask=tmask, other=0).to(tl.float32)
        pos2 = tl.load(pos_ptr + 2 * p_s2 + p_off, mask=tmask, other=0).to(tl.float32)
        offs = tl.arange(0, BLOCK_R)
        rmask = offs < R // 2
        inv = tl.load(inv_ptr + offs, mask=rmask, other=0.0)
        plane = tl.load(plane_ptr + offs, mask=rmask, other=0)
        pos_sel = tl.where(
            plane[None, :] == 1,
            pos1[:, None],
            tl.where(plane[None, :] == 2, pos2[:, None], pos0[:, None]),
        )
        freq = pos_sel * inv[None, :]
        c, sn = tl.cos(freq), tl.sin(freq)
        out_m = tmask[:, None] & rmask[None, :]
        base = tok[:, None] * R + offs[None, :]
        tl.store(cos_ptr + base, c, mask=out_m)
        tl.store(cos_ptr + base + R // 2, c, mask=out_m)
        tl.store(sin_ptr + base, sn, mask=out_m)
        tl.store(sin_ptr + base + R // 2, sn, mask=out_m)


def _rope_cos_sin_fused(
    self,
    position_ids: torch.Tensor,
    layer_type: str,
    *,
    allow_broadcast: bool = False,
):
    if (
        not _HAS_TRITON
        or torch.is_grad_enabled()
        or not position_ids.is_cuda
        or position_ids.dtype != torch.long
        or position_ids.dim() not in (2, 3)
    ):
        return None
    R = sum(self.section) * 2 if self.section else 0
    if R == 0 or R > 512:
        return None
    p = (
        position_ids.unsqueeze(0).expand(3, -1, -1)
        if position_ids.dim() == 2
        else position_ids
    )
    if p.shape[0] != 3:
        return None
    inv = self._inv_for(layer_type, p.device)
    B, S = p.shape[1], p.shape[2]
    if inv.dtype != torch.float32 or inv.numel() != R // 2 or B * S == 0 or S < 1:
        return None
    if self._plane_ids is None or self._plane_ids.device != p.device:
        plane = torch.zeros(R // 2, dtype=torch.int8, device="cpu")
        plane[1 : self.section[1] * 3 : 3] = 1
        plane[2 : self.section[2] * 3 : 3] = 2
        self._plane_ids = plane.to(p.device)
    broadcast_b = allow_broadcast and p.stride(1) == 0 and B > 1
    b_comp = 1 if broadcast_b else B
    cos = torch.empty((b_comp, S, R), dtype=torch.float32, device=p.device)
    sin = torch.empty((b_comp, S, R), dtype=torch.float32, device=p.device)
    BLOCK_R = triton.next_power_of_2(max(R // 2, 16))
    t_comp = b_comp * S
    if t_comp >= 64:
        bt = 16
        _hy4_cos_sin_tiled_kernel[(triton.cdiv(t_comp, bt),)](
            p,
            inv,
            self._plane_ids,
            cos,
            sin,
            t_comp,
            S,
            p.stride(1),
            p.stride(2),
            p.stride(0),
            R=R,
            BLOCK_R=BLOCK_R,
            BT=bt,
            num_warps=4,
        )
    else:
        _hy4_cos_sin_kernel[(t_comp,)](
            p,
            inv,
            self._plane_ids,
            cos,
            sin,
            S,
            p.stride(1),
            p.stride(2),
            p.stride(0),
            R=R,
            BLOCK_R=BLOCK_R,
            num_warps=2,
        )
    if broadcast_b:
        return cos.expand(B, S, R), sin.expand(B, S, R)
    return cos, sin
