"""Fused RMSNorm Triton kernels for hy4flash (bit-exact eager rounding + optional UE8M0 FP8 quant)."""

import torch
from rtp_llm.models_py.modules.hy4flash._utils import (
    _HAS_TRITON,
    _next_pow2,
    _supports_pdl,
)

if _HAS_TRITON:
    import triton
    import triton.language as tl

    try:
        from triton.language.extra.cuda import (
            gdc_launch_dependents as _gdc_launch_dependents,
        )
    except ImportError:  # pragma: no cover - CPU or older Triton
        pass

    @triton.jit
    def _quant_store_ue8m0(
        yb,
        q_fp8_ptr,
        q_s_ptr,
        pid,
        d_off,
        d_mask,
        aligned_m,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        NUM_G4: tl.constexpr = D // 512
        PAD_G4: tl.constexpr = BLOCK_D // 512
        xg = tl.reshape(yb.to(tl.float32), (PAD_G4, 4, 128))
        am = tl.maximum(tl.max(tl.abs(xg), axis=2), 1e-4)
        bits = (am / 448.0).to(tl.int32, bitcast=True)
        exp = ((bits >> 23) & 0xFF) + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
        scale_f = (exp << 23).to(tl.float32, bitcast=True)
        qf = tl.clamp(xg / scale_f[:, :, None], -448.0, 448.0).to(tl.float8e4nv)
        tl.store(q_fp8_ptr + pid * D + d_off, tl.reshape(qf, (BLOCK_D,)), mask=d_mask)
        packed = tl.sum((exp & 0xFF) << (tl.arange(0, 4) * 8)[None, :], axis=1)
        g4 = tl.arange(0, PAD_G4)
        tl.store(q_s_ptr + g4 * aligned_m + pid, packed, mask=g4 < NUM_G4)

    @triton.jit(do_not_specialize=["N", "aligned_m"])
    def _hy4_rmsnorm_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        q_fp8_ptr,
        q_s_ptr,
        eps,
        N,
        row_stride,
        aligned_m,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        QUANT_UE8M0: tl.constexpr,
        OUT_BF16: tl.constexpr,
        USE_GDC: tl.constexpr = False,
    ):
        pid = tl.program_id(0).to(tl.int64)
        d_off = tl.arange(0, BLOCK_D)
        d_mask = d_off < D
        x = tl.load(x_ptr + pid * row_stride + d_off, mask=d_mask, other=0.0).to(
            tl.float32
        )
        w = tl.load(w_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
        if USE_GDC:
            _gdc_launch_dependents()
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        yb = (x * inv * w).to(out_ptr.dtype.element_ty)
        if OUT_BF16:
            tl.store(out_ptr + pid * D + d_off, yb, mask=d_mask)
        if QUANT_UE8M0:
            _quant_store_ue8m0(
                yb, q_fp8_ptr, q_s_ptr, pid, d_off, d_mask, aligned_m, D, BLOCK_D
            )

    @triton.jit(do_not_specialize=["N", "aligned_m"])
    def _hy4_add_rmsnorm_with_sum_kernel(
        a_ptr,
        b_ptr,
        w_ptr,
        pre_norm_ptr,
        sum_ptr,
        out_ptr,
        q_fp8_ptr,
        q_s_ptr,
        eps,
        N,
        aligned_m,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        QUANT_UE8M0: tl.constexpr,
        OUT_BF16: tl.constexpr,
        WRITE_SUM: tl.constexpr = True,
        HAS_PRE_NORM: tl.constexpr = False,
        USE_GDC: tl.constexpr = False,
    ):
        pid = tl.program_id(0).to(tl.int64)
        d_off = tl.arange(0, BLOCK_D)
        d_mask = d_off < D
        b = tl.load(b_ptr + pid * D + d_off, mask=d_mask, other=0.0).to(tl.float32)
        if HAS_PRE_NORM:
            b_inv = tl.rsqrt(tl.sum(b * b, axis=0) / D + eps)
            pw = tl.load(pre_norm_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
            b = (b * b_inv * pw).to(sum_ptr.dtype.element_ty).to(tl.float32)
        a = tl.load(a_ptr + pid * D + d_off, mask=d_mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
        if USE_GDC:
            _gdc_launch_dependents()
        s_bf16 = (a + b).to(sum_ptr.dtype.element_ty)
        if WRITE_SUM:
            tl.store(sum_ptr + pid * D + d_off, s_bf16, mask=d_mask)
        s = s_bf16.to(tl.float32)
        inv = tl.rsqrt(tl.sum(s * s, axis=0) / D + eps)
        yb = (s * inv * w).to(out_ptr.dtype.element_ty)
        if OUT_BF16:
            tl.store(out_ptr + pid * D + d_off, yb, mask=d_mask)
        if QUANT_UE8M0:
            _quant_store_ue8m0(
                yb, q_fp8_ptr, q_s_ptr, pid, d_off, d_mask, aligned_m, D, BLOCK_D
            )

    @triton.jit(do_not_specialize=["N"])
    def _hy4_rmsnorm_3072_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        eps,
        N,
        USE_GDC: tl.constexpr = False,
    ):
        pid = tl.program_id(0).to(tl.int64)
        c = tl.arange(0, 1024)
        xb = x_ptr + pid * 3072
        x0 = tl.load(xb + c).to(tl.float32)
        x1 = tl.load(xb + 1024 + c).to(tl.float32)
        x2 = tl.load(xb + 2048 + c).to(tl.float32)
        w0 = tl.load(w_ptr + c).to(tl.float32)
        w1 = tl.load(w_ptr + 1024 + c).to(tl.float32)
        w2 = tl.load(w_ptr + 2048 + c).to(tl.float32)
        if USE_GDC:
            _gdc_launch_dependents()
        inv = tl.rsqrt(tl.sum(x0 * x0 + x1 * x1 + x2 * x2, axis=0) / 3072.0 + eps)
        ob = out_ptr + pid * 3072
        tl.store(ob + c, (x0 * inv * w0).to(out_ptr.dtype.element_ty))
        tl.store(ob + 1024 + c, (x1 * inv * w1).to(out_ptr.dtype.element_ty))
        tl.store(ob + 2048 + c, (x2 * inv * w2).to(out_ptr.dtype.element_ty))


def _can_use_norm_kernel(x: torch.Tensor, gamma: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and x.is_cuda
        and x.device.type == "cuda"
        and x.dim() > 0
        and x.is_contiguous()
        and 1 <= x.shape[-1] <= 8192
        and gamma.is_contiguous()
        and gamma.dim() == 1
        and gamma.numel() == x.shape[-1]
    )


def _num_warps(block_d: int) -> int:
    if block_d >= 8192:
        return 16
    if block_d >= 2048:
        return 8
    return 1 if block_d <= 128 else 4


def _alloc_ue8m0(n: int, d: int, device, return_bf16: bool, fallback_buf: torch.Tensor):
    aligned_m = ((n + 3) // 4) * 4
    norm_out = (
        torch.empty((n, d), dtype=torch.bfloat16, device=device)
        if return_bf16
        else fallback_buf
    )
    q_fp8 = torch.empty((n, d), dtype=torch.float8_e4m3fn, device=device)
    q_s_raw = torch.empty((d // 512, aligned_m), dtype=torch.int32, device=device)
    return aligned_m, norm_out, q_fp8, q_s_raw


def rmsnorm_fused(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    d = x.shape[-1]
    flat = x.view(-1, d)
    n = flat.shape[0]
    out = torch.empty_like(flat)
    if d == 3072:
        _hy4_rmsnorm_3072_kernel[(n,)](
            flat,
            gamma,
            out,
            eps,
            n,
            USE_GDC=_supports_pdl(x.device),
            num_warps=4 if n >= 1024 else 8,
        )
        return out.view(x.shape)
    block_d = _next_pow2(d)
    _hy4_rmsnorm_kernel[(n,)](
        flat,
        gamma,
        out,
        out,
        out,
        eps,
        n,
        d,
        1,
        D=d,
        BLOCK_D=block_d,
        QUANT_UE8M0=False,
        OUT_BF16=True,
        USE_GDC=_supports_pdl(x.device),
        num_warps=_num_warps(block_d),
    )
    return out.view(x.shape)


def rmsnorm_strided(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    if (
        _HAS_TRITON
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.dim() in (2, 3)
        and x.stride(-1) == 1
        and gamma.is_cuda
        and gamma.dim() == 1
        and gamma.is_contiguous()
        and gamma.numel() == int(x.shape[-1])
        and 1 <= int(x.shape[-1]) <= 8192
    ):
        d = int(x.shape[-1])
        if x.dim() == 2:
            flat = x
        else:
            b, s, _ = x.shape
            flat = (
                x.view(b * s, d)
                if (b == 1 or s == 1 or x.stride(0) == s * x.stride(1))
                else x.reshape(-1, d).contiguous()
            )
        n = int(flat.shape[0])
        out = torch.empty((n, d), dtype=x.dtype, device=x.device)
        if n > 0:
            block_d = _next_pow2(d)
            _hy4_rmsnorm_kernel[(n,)](
                flat,
                gamma,
                out,
                out,
                out,
                eps,
                n,
                int(flat.stride(0)),
                1,
                D=d,
                BLOCK_D=block_d,
                QUANT_UE8M0=False,
                OUT_BF16=True,
                num_warps=_num_warps(block_d),
            )
        return out.view(*x.shape)
    from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm

    return hy4_rmsnorm(x, gamma, eps)


def rmsnorm_ue8m0(
    x: torch.Tensor, gamma: torch.Tensor, eps: float, *, return_bf16: bool = True
):
    if (
        not _can_use_norm_kernel(x, gamma)
        or x.dtype != torch.bfloat16
        or torch.is_grad_enabled()
        or torch.version.hip is not None
    ):
        return None, None, None
    d = int(x.shape[-1])
    if d % 512 != 0:
        return None, None, None
    flat = x.view(-1, d)
    n = int(flat.shape[0])
    if n == 0:
        return None, None, None
    aligned_m, norm_out, q_fp8, q_s_raw = _alloc_ue8m0(
        n, d, x.device, return_bf16, flat
    )
    block_d = _next_pow2(d)
    _hy4_rmsnorm_kernel[(n,)](
        flat,
        gamma,
        norm_out,
        q_fp8,
        q_s_raw,
        eps,
        n,
        d,
        aligned_m,
        D=d,
        BLOCK_D=block_d,
        QUANT_UE8M0=True,
        OUT_BF16=return_bf16,
        num_warps=_num_warps(block_d),
    )
    return (
        norm_out.view(x.shape) if return_bf16 else None,
        q_fp8,
        q_s_raw.transpose(0, 1)[:n, :],
    )


def add_rmsnorm_fused(
    a: torch.Tensor, b: torch.Tensor, gamma: torch.Tensor, eps: float
) -> torch.Tensor:
    d = a.shape[-1]
    fa, fb = a.view(-1, d), b.view(-1, d)
    n = fa.shape[0]
    out = torch.empty_like(fa)
    block_d = _next_pow2(d)
    _hy4_add_rmsnorm_with_sum_kernel[(n,)](
        fa,
        fb,
        gamma,
        gamma,
        out,
        out,
        out,
        out,
        eps,
        n,
        1,
        D=d,
        BLOCK_D=block_d,
        QUANT_UE8M0=False,
        OUT_BF16=True,
        WRITE_SUM=False,
        HAS_PRE_NORM=False,
        USE_GDC=_supports_pdl(a.device),
        num_warps=_num_warps(block_d),
    )
    return out.view(a.shape)


def _pair_norm_eligible(a: torch.Tensor, b: torch.Tensor, gamma: torch.Tensor) -> bool:
    return (
        _can_use_norm_kernel(a, gamma)
        and torch.is_tensor(b)
        and b.shape == a.shape
        and b.dtype == a.dtype
        and b.is_contiguous()
    )


def add_rmsnorm(
    a: torch.Tensor, b: torch.Tensor, gamma: torch.Tensor, eps: float
) -> torch.Tensor:
    if _pair_norm_eligible(a, b, gamma):
        return add_rmsnorm_fused(a, b, gamma, eps)
    from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm

    return hy4_rmsnorm(a + b, gamma, eps)


def add_rmsnorm_with_sum(
    a: torch.Tensor,
    b: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    *,
    return_fp8_ue8m0: bool = False,
    return_bf16: bool = True,
):
    if _pair_norm_eligible(a, b, gamma):
        d = int(a.shape[-1])
        fa, fb = a.view(-1, d), b.view(-1, d)
        n = int(fa.shape[0])
        quant = (
            return_fp8_ue8m0
            and a.dtype == torch.bfloat16
            and (d % 512) == 0
            and n > 0
            and not torch.is_grad_enabled()
            and torch.version.hip is None
        )
        sum_out = torch.empty_like(fa)
        block_d = _next_pow2(d)
        if quant:
            aligned_m, norm_out, q_fp8, q_s_raw = _alloc_ue8m0(
                n, d, a.device, return_bf16, sum_out
            )
            _hy4_add_rmsnorm_with_sum_kernel[(n,)](
                fa,
                fb,
                gamma,
                gamma,
                sum_out,
                norm_out,
                q_fp8,
                q_s_raw,
                eps,
                n,
                aligned_m,
                D=d,
                BLOCK_D=block_d,
                QUANT_UE8M0=True,
                OUT_BF16=return_bf16,
                num_warps=_num_warps(block_d),
            )
            return (
                sum_out.view(a.shape),
                norm_out.view(a.shape) if return_bf16 else None,
                q_fp8,
                q_s_raw.transpose(0, 1)[:n, :],
            )
        norm_out = torch.empty_like(fa)
        _hy4_add_rmsnorm_with_sum_kernel[(n,)](
            fa,
            fb,
            gamma,
            gamma,
            sum_out,
            norm_out,
            norm_out,
            norm_out,
            eps,
            n,
            1,
            D=d,
            BLOCK_D=block_d,
            QUANT_UE8M0=False,
            OUT_BF16=True,
            num_warps=_num_warps(block_d),
        )
        if return_fp8_ue8m0:
            return sum_out.view(a.shape), norm_out.view(a.shape), None, None
        return sum_out.view(a.shape), norm_out.view(a.shape)
    from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm

    combined = a + b
    normed = hy4_rmsnorm(combined, gamma, eps)
    if return_fp8_ue8m0:
        return combined, normed, None, None
    return combined, normed
