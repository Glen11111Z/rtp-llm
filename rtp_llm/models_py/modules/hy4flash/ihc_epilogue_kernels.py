"""Hy4-flash iHC post-merge and attention sigmoid-gate (+ UE8M0 FP8) Triton kernels."""

from __future__ import annotations

import torch
from rtp_llm.models_py.modules.hy4flash._utils import _HAS_TRITON, _can_use_ihc

if _HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _quant_128_ue8m0(val, axis: tl.constexpr):
        amax = tl.maximum(tl.max(tl.abs(val), axis=axis), 1e-4)
        bits = (amax / 448.0).to(tl.int32, bitcast=True)
        exp = ((bits >> 23) & 0xFF) + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
        scale_f = (exp << 23).to(tl.float32, bitcast=True)
        return exp, scale_f

    @triton.jit
    def _hy4_ihc_post_kernel(
        out_ptr,
        res_ptr,
        post_ptr,
        y_ptr,
        hidden_size: tl.constexpr,
        HC_MULT: tl.constexpr,
        HC_POW2: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1)
        m_idx = tl.arange(0, HC_POW2)
        post = tl.load(
            post_ptr + pid_t * HC_MULT + m_idx, mask=m_idx < HC_MULT, other=0.0
        )
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < hidden_size
        out_block = tl.load(
            out_ptr + pid_t * hidden_size + d_offs, mask=d_mask, other=0.0
        ).to(tl.float32)
        res_row = res_ptr + pid_t * HC_MULT * hidden_size
        y_row = y_ptr + pid_t * HC_MULT * hidden_size
        for m in tl.static_range(HC_MULT):
            res_block = tl.load(
                res_row + m * hidden_size + d_offs, mask=d_mask, other=0.0
            )
            post_m = tl.sum(tl.where(m_idx == m, post, 0.0), axis=0)
            y_block = post_m * out_block + res_block.to(tl.float32)
            tl.store(
                y_row + m * hidden_size + d_offs,
                y_block.to(y_ptr.dtype.element_ty),
                mask=d_mask,
            )

    @triton.jit(do_not_specialize=["S"])
    def _hy4_sigmoid_gate_mul_kernel(
        out_ptr,
        attn_ptr,
        gate_ptr,
        S,
        attn_sB,
        attn_sH,
        attn_sS,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        hidden_dim: tl.constexpr,
        BLOCK_H: tl.constexpr,
        ROUND_SIGMOID: tl.constexpr,
    ):
        pid_row = tl.program_id(0).to(tl.int64)
        offsets = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offsets < hidden_dim
        head = (offsets // HEAD_DIM).to(tl.int64)
        d = offsets.to(tl.int64) - head * HEAD_DIM
        b = pid_row // S
        s = pid_row - b * S
        attn = tl.load(
            attn_ptr + b * attn_sB + head * attn_sH + s * attn_sS + d,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        g = tl.load(
            gate_ptr + pid_row * hidden_dim + head * HEAD_DIM + d, mask=mask, other=0.0
        )
        sig = tl.sigmoid(g.to(tl.float32))
        if ROUND_SIGMOID:
            sig = sig.to(gate_ptr.dtype.element_ty).to(tl.float32)
        tl.store(
            out_ptr + pid_row * hidden_dim + offsets,
            (attn * sig).to(out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit(do_not_specialize=["T", "aligned_m"])
    def _hy4_sigmoid_gate_mul_fp8_ue8m0_kernel(
        attn_ptr,
        gate_ptr,
        out_q_ptr,
        out_s_ptr,
        T,
        aligned_m,
        H: tl.constexpr,
        V: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        g4 = tl.program_id(1).to(tl.int64)
        sub = tl.arange(0, 4)
        offs = tl.arange(0, 128)
        h = g4 * 2 + (sub // 2)
        a_off = (h[:, None] * T + t) * V + ((sub % 2) * 128)[:, None] + offs[None, :]
        g_off = t * (H * V) + (g4 * 4 + sub[:, None]) * 128 + offs[None, :]
        a = tl.load(attn_ptr + a_off).to(tl.float32)
        sig = (
            tl.sigmoid(tl.load(gate_ptr + g_off).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        val = (a * sig).to(tl.bfloat16).to(tl.float32)
        exp, scale_f = _quant_128_ue8m0(val, 1)
        tl.store(
            out_q_ptr + g_off,
            tl.clamp(val / scale_f[:, None], -448.0, 448.0).to(tl.float8e4nv),
        )
        tl.store(
            out_s_ptr + g4 * aligned_m + t, tl.sum((exp & 0xFF) << (sub * 8), axis=0)
        )

    @triton.jit(do_not_specialize=["T", "aligned_m"])
    def _hy4_sigmoid_gate_mul_fp8_ue8m0_tiled_kernel(
        attn_ptr,
        gate_ptr,
        out_q_ptr,
        out_s_ptr,
        T,
        aligned_m,
        H: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        g4 = tl.program_id(1).to(tl.int64)
        t = pid_t * BT + tl.arange(0, BT)
        tmask = t < T
        sub = tl.arange(0, 4)
        offs = tl.arange(0, 128)
        h = g4 * 2 + (sub // 2)
        a_off = (
            (h[None, :, None] * T + t[:, None, None]) * V
            + ((sub % 2) * 128)[None, :, None]
            + offs[None, None, :]
        )
        g_off = (
            t[:, None, None] * (H * V)
            + (g4 * 4 + sub[None, :, None]) * 128
            + offs[None, None, :]
        )
        a = tl.load(attn_ptr + a_off, mask=tmask[:, None, None], other=0.0).to(
            tl.float32
        )
        gv = tl.load(gate_ptr + g_off, mask=tmask[:, None, None], other=0.0).to(
            tl.float32
        )
        val = (
            (a * tl.sigmoid(gv).to(tl.bfloat16).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        exp, scale_f = _quant_128_ue8m0(val, 2)
        tl.store(
            out_q_ptr + g_off,
            tl.clamp(val / scale_f[:, :, None], -448.0, 448.0).to(tl.float8e4nv),
            mask=tmask[:, None, None],
        )
        tl.store(
            out_s_ptr + g4 * aligned_m + t,
            tl.sum((exp & 0xFF) << (sub[None, :] * 8), axis=1),
            mask=tmask,
        )

    @triton.jit
    def _splithead_gate_quant(
        attn_ptr,
        gate_ptr,
        out_q_ptr,
        t,
        tmask,
        h_idx,
        g_base,
        s2,
        offs,
        T,
        H: tl.constexpr,
        V: tl.constexpr,
    ):
        a_off = (
            (h_idx * T + t[:, None, None]) * V
            + s2[None, :, None] * 128
            + offs[None, None, :]
        )
        g_off = (
            t[:, None, None] * (H * V)
            + (g_base + s2[None, :, None]) * 128
            + offs[None, None, :]
        )
        a = tl.load(attn_ptr + a_off, mask=tmask[:, None, None], other=0.0).to(
            tl.float32
        )
        gv = tl.load(gate_ptr + g_off, mask=tmask[:, None, None], other=0.0).to(
            tl.float32
        )
        val = (
            (a * tl.sigmoid(gv).to(tl.bfloat16).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        exp, sf = _quant_128_ue8m0(val, 2)
        tl.store(
            out_q_ptr + g_off,
            tl.clamp(val / sf[:, :, None], -448.0, 448.0).to(tl.float8e4nv),
            mask=tmask[:, None, None],
        )
        return exp

    @triton.jit(do_not_specialize=["T", "aligned_m"])
    def _hy4_sigmoid_gate_mul_fp8_ue8m0_splithead_kernel(
        attn_ptr,
        gate_ptr,
        out_q_ptr,
        out_s_ptr,
        T,
        aligned_m,
        H: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        g4 = tl.program_id(1).to(tl.int64)
        t = pid_t * BT + tl.arange(0, BT)
        tmask = t < T
        offs = tl.arange(0, 128)
        s2 = tl.arange(0, 2)
        e0 = _splithead_gate_quant(
            attn_ptr, gate_ptr, out_q_ptr, t, tmask, g4 * 2, g4 * 4, s2, offs, T, H, V
        )
        e1 = _splithead_gate_quant(
            attn_ptr,
            gate_ptr,
            out_q_ptr,
            t,
            tmask,
            g4 * 2 + 1,
            g4 * 4 + 2,
            s2,
            offs,
            T,
            H,
            V,
        )
        p0 = tl.sum((e0 & 0xFF) << (s2[None, :] * 8), axis=1)
        p1 = tl.sum((e1 & 0xFF) << ((s2[None, :] + 2) * 8), axis=1)
        tl.store(out_s_ptr + g4 * aligned_m + t, p0 | p1, mask=tmask)


_POST_BLOCK_D = 1024


def _shape_ctx(t: torch.Tensor, *, extra: str = "") -> str:
    base = (
        f"shape={tuple(t.shape)}, stride={tuple(t.stride())}, "
        f"dtype={t.dtype}, device={t.device}"
    )
    return f"{base}, {extra}" if extra else base


def _launch_ihc_post(
    out2d: torch.Tensor,
    res3d: torch.Tensor,
    post2d: torch.Tensor,
    y3d: torch.Tensor,
    *,
    tokens: int,
    hidden: int,
    hc_mult: int,
    block: int,
    enable_fp_fusion: bool,
):
    if not _HAS_TRITON:
        raise RuntimeError(
            "HY4_IHC_EPI_POST_TRITON: triton unavailable. "
            + _shape_ctx(res3d, extra=f"tokens={tokens}, hidden={hidden}")
        )
    _hy4_ihc_post_kernel[(tokens, triton.cdiv(hidden, block))](
        out2d,
        res3d,
        post2d,
        y3d,
        hidden_size=hidden,
        HC_MULT=hc_mult,
        HC_POW2=triton.next_power_of_2(hc_mult),
        BLOCK_D=block,
        num_warps=4,
        enable_fp_fusion=enable_fp_fusion,
    )


def ihc_post_merge(
    post: torch.Tensor,
    sublayer_out: torch.Tensor,
    residual: torch.Tensor,
    hc_mult: int = 4,
) -> torch.Tensor | None:
    if not _can_use_ihc(residual, hc_mult):
        return None
    lead = tuple(residual.shape[:-2])
    hidden, n = int(residual.shape[-1]), int(residual.shape[-2])
    checks = (
        (
            sublayer_out.dtype != torch.bfloat16,
            "HY4_IHC_EPI_POST_DTYPE",
            f"sublayer_out.dtype={sublayer_out.dtype}",
        ),
        (
            not sublayer_out.is_contiguous(),
            "HY4_IHC_EPI_POST_CONTIG",
            f"sublayer_out.stride={tuple(sublayer_out.stride())}",
        ),
        (
            post.dtype != torch.float32,
            "HY4_IHC_EPI_POST_MIX_DTYPE",
            f"post.dtype={post.dtype}",
        ),
        (
            not post.is_contiguous(),
            "HY4_IHC_EPI_POST_MIX_CONTIG",
            f"post.stride={tuple(post.stride())}",
        ),
        (
            tuple(sublayer_out.shape) != lead + (hidden,),
            "HY4_IHC_EPI_POST_LEAD",
            f"sublayer_out.shape={tuple(sublayer_out.shape)} != {lead + (hidden,)}",
        ),
        (
            tuple(post.shape) != lead + (n,),
            "HY4_IHC_EPI_POST_MIX_SHAPE",
            f"post.shape={tuple(post.shape)} != {lead + (n,)}",
        ),
        (
            sublayer_out.device != residual.device or post.device != residual.device,
            "HY4_IHC_EPI_POST_DEVICE",
            f"devices=({residual.device}, {sublayer_out.device}, {post.device})",
        ),
    )
    for bad, tag, detail in checks:
        if bad:
            raise RuntimeError(f"{tag}: {detail}. " + _shape_ctx(residual))
    tokens = residual.numel() // (n * hidden)
    res_flat = residual.view(tokens, n, hidden)
    try:
        with torch.inference_mode():
            _launch_ihc_post(
                sublayer_out.view(tokens, hidden),
                res_flat,
                post.view(tokens, n),
                res_flat,
                tokens=tokens,
                hidden=hidden,
                hc_mult=n,
                block=_POST_BLOCK_D,
                enable_fp_fusion=False,
            )
    except Exception as e:
        raise RuntimeError(
            "HY4_IHC_EPI_POST_LAUNCH: hy4 ihc_post_merge Triton kernel failed: "
            + _shape_ctx(
                residual,
                extra=(
                    f"sublayer_out.shape={tuple(sublayer_out.shape)}, "
                    f"post.shape={tuple(post.shape)}, tokens={tokens}, "
                    f"hidden={hidden}, hc_mult={n} cause={type(e).__name__}: {e}"
                ),
            )
        ) from e
    return residual


def _can_use_gate_mul(attn: torch.Tensor, gate: torch.Tensor) -> bool:
    return (
        attn.is_cuda
        and gate.is_cuda
        and torch.version.hip is None
        and not torch.is_grad_enabled()
        and attn.dim() == 4
        and gate.dim() == 4
        and attn.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and attn.numel() > 0
        and gate.numel() > 0
        and attn.is_contiguous()
        and gate.is_contiguous()
        and tuple(gate.shape)
        == (
            int(attn.shape[0]),
            int(attn.shape[2]),
            int(attn.shape[1]),
            int(attn.shape[3]),
        )
    )


def _launch_sigmoid_gate_mul(
    out: torch.Tensor,
    attn: torch.Tensor,
    gate: torch.Tensor,
    *,
    S: int,
    tokens: int,
    heads: int,
    head_dim: int,
    hidden: int,
    block: int,
    round_sigmoid: bool,
    attn_sB: int,
    attn_sH: int,
    attn_sS: int,
):
    if not _HAS_TRITON:
        raise RuntimeError(
            "HY4_IHC_EPI_GATE_TRITON: triton unavailable. "
            + _shape_ctx(attn, extra=f"S={S}, heads={heads}, head_dim={head_dim}")
        )
    _hy4_sigmoid_gate_mul_kernel[(tokens, triton.cdiv(hidden, block))](
        out,
        attn,
        gate,
        S,
        attn_sB,
        attn_sH,
        attn_sS,
        H=heads,
        HEAD_DIM=head_dim,
        hidden_dim=hidden,
        BLOCK_H=block,
        ROUND_SIGMOID=round_sigmoid,
        num_warps=4,
    )


def _run_sigmoid_gate_mul(
    attn: torch.Tensor,
    gate: torch.Tensor,
    B: int,
    S: int,
    H: int,
    v: int,
    sB: int,
    sH: int,
    sS: int,
    fn_name: str,
) -> torch.Tensor:
    hidden, tokens = H * v, B * S
    out = torch.empty((B, S, hidden), dtype=attn.dtype, device=attn.device)
    try:
        with torch.inference_mode():
            _launch_sigmoid_gate_mul(
                out,
                attn,
                gate,
                S=S,
                tokens=tokens,
                heads=H,
                head_dim=v,
                hidden=hidden,
                block=1024 if tokens < 1024 else 2048,
                round_sigmoid=True,
                attn_sB=sB,
                attn_sH=sH,
                attn_sS=sS,
            )
    except Exception as e:
        raise RuntimeError(
            f"HY4_IHC_EPI_GATE_LAUNCH: hy4 {fn_name} Triton kernel failed: "
            + _shape_ctx(
                attn,
                extra=(
                    f"gate.shape={tuple(gate.shape)}, B={B}, S={S}, heads={H}, "
                    f"head_dim={v}, hidden={hidden} cause={type(e).__name__}: {e}"
                ),
            )
        ) from e
    return out


def sigmoid_gate_mul(attn: torch.Tensor, gate: torch.Tensor) -> torch.Tensor | None:
    if not _can_use_gate_mul(attn, gate):
        return None
    b, heads, s, head_dim = (int(x) for x in attn.shape)
    return _run_sigmoid_gate_mul(
        attn,
        gate,
        b,
        s,
        heads,
        head_dim,
        attn.stride(0),
        attn.stride(1),
        attn.stride(2),
        "sigmoid_gate_mul",
    )


def sigmoid_gate_mul_flash(
    attn_htv: torch.Tensor, gate: torch.Tensor, B: int, S: int
) -> torch.Tensor | None:
    if (
        not (attn_htv.is_cuda and gate.is_cuda)
        or torch.version.hip is not None
        or torch.is_grad_enabled()
        or attn_htv.dim() != 3
        or attn_htv.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or not (attn_htv.is_contiguous() and gate.is_contiguous())
    ):
        return None
    H, T, v = (int(x) for x in attn_htv.shape)
    if (
        T != B * S
        or gate.dim() not in (3, 4)
        or gate.shape[0] != B
        or gate.shape[1] != S
        or (gate.dim() == 4 and tuple(gate.shape[2:]) != (H, v))
        or (gate.dim() == 3 and gate.shape[2] != H * v)
    ):
        return None
    return _run_sigmoid_gate_mul(
        attn_htv,
        gate,
        B,
        S,
        H,
        v,
        S * v,
        T * v,
        v,
        "sigmoid_gate_mul_flash",
    )


def sigmoid_gate_mul_flash_fp8_ue8m0(
    attn_htv: torch.Tensor,
    gate: torch.Tensor,
    B: int,
    S: int,
    *,
    allow_large_t: bool = False,
):
    if (
        not _HAS_TRITON
        or not (attn_htv.is_cuda and gate.is_cuda)
        or torch.version.hip is not None
        or torch.is_grad_enabled()
        or attn_htv.dim() != 3
        or attn_htv.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or not (attn_htv.is_contiguous() and gate.is_contiguous())
    ):
        return None
    H, T, v = (int(x) for x in attn_htv.shape)
    if (
        T != B * S
        or T == 0
        or (T > 64 and not allow_large_t)
        or v != 256
        or (H % 2) != 0
        or gate.numel() != T * H * v
    ):
        return None
    aligned_m = ((T + 3) // 4) * 4
    num_k4 = H // 2
    out_q = torch.empty((T, H * v), dtype=torch.float8_e4m3fn, device=attn_htv.device)
    out_s_raw = torch.empty(
        (num_k4, aligned_m), dtype=torch.int32, device=attn_htv.device
    )
    gate_2d = gate.reshape(T, H * v)
    if T > 256:
        _hy4_sigmoid_gate_mul_fp8_ue8m0_splithead_kernel[(triton.cdiv(T, 16), num_k4)](
            attn_htv,
            gate_2d,
            out_q,
            out_s_raw,
            T,
            aligned_m,
            H=H,
            V=256,
            BT=16,
            num_warps=4,
        )
    elif T >= 32:
        bt = 4 if T >= 65 else 2
        _hy4_sigmoid_gate_mul_fp8_ue8m0_tiled_kernel[(triton.cdiv(T, bt), num_k4)](
            attn_htv,
            gate_2d,
            out_q,
            out_s_raw,
            T,
            aligned_m,
            H=H,
            V=256,
            BT=bt,
            num_warps=4,
        )
    else:
        _hy4_sigmoid_gate_mul_fp8_ue8m0_kernel[(T, num_k4)](
            attn_htv,
            gate_2d,
            out_q,
            out_s_raw,
            T,
            aligned_m,
            H=H,
            V=256,
            num_warps=4,
        )
    return out_q, out_s_raw.transpose(0, 1)[:T, :]
