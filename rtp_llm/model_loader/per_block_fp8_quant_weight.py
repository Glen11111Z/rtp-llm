import copy
import functools
from typing import Any, Dict, List, Optional, Union

import torch

from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig, QuantizationConfig
from rtp_llm.model_loader.attn_weight import AttnAtomicWeight, MlaAttnAtomicWeight
from rtp_llm.model_loader.ffn_weight import FfnAtomicWeight, MoeAtomicWeight
from rtp_llm.model_loader.linear_attn_weight import (
    LinearAttnAtomicWeight,
    W8A8Fp8PerBlockLinearAttnAtomicWeight,
)
from rtp_llm.model_loader.load_config import LoadConfig
from rtp_llm.model_loader.tensor_source import StackSplitTensorSource, TensorSource
from rtp_llm.model_loader.weight_module import (
    AtomicWeight,
    CompositeWeight,
    QuantWeight,
    WeightModule,
)
from rtp_llm.utils.model_weight import (
    FP8_E4M3_MAX,
    CkptWeightInfo,
    W,
    concat_0,
    convert_down_proj_,
    convert_gate_up_proj_,
    identity,
    is_v4_weight,
    merge_block_scale,
    merge_te_qkv,
    mla_pad,
    mla_pad_scale,
    pad,
    pad_w13,
    sp_0,
    sp_0_w13,
    sp_head_gemm_a8,
    sp_head_s_gemm_a8_block,
    sp_id,
    sp_neg1,
    stack_,
    stack_moe_w1,
    transpose_slice_k,
    transpose_slice_v,
)
from rtp_llm.utils.util import check_with_info

W_SUFFIX = ".weight"
B_SUFFIX = ".bias"
QW_SUFFIX = ".weight"
QS_SUFFIX = ".weight_scale_inv"
APPEND_SUFFIX = "_scale_inv"


def dequant_weight_split_k(
    ts: List[torch.Tensor],
    block_size: int,
    head_num: int,
    nope_head_dim: int,
    v_head_dim: int,
    lora_rank: int,
) -> torch.Tensor:
    from rtp_llm.models.deepseek_dequant import weight_dequant

    return transpose_slice_k(
        [weight_dequant(ts[0], ts[1], block_size)],
        head_num,
        nope_head_dim,
        v_head_dim,
        lora_rank,
    )


def dequant_weight_split_v(
    ts: List[torch.Tensor],
    block_size: int,
    head_num: int,
    nope_head_dim: int,
    v_head_dim: int,
    lora_rank: int,
) -> torch.Tensor:
    from rtp_llm.models.deepseek_dequant import weight_dequant

    return transpose_slice_v(
        [weight_dequant(ts[0], ts[1], block_size)],
        head_num,
        nope_head_dim,
        v_head_dim,
        lora_rank,
    )


def ceil_div(a, b):
    return (a + b - 1) // b


def _unpack_ue8m0_scale_bytes(
    scale: torch.Tensor, k: int, group_size: int
) -> torch.Tensor:
    """Unpack per-weight-row UE8M0 exponent bytes along the K dimension."""
    shifts = torch.arange(0, 32, 8, dtype=torch.int32, device=scale.device)
    unpacked = ((scale.unsqueeze(-1) >> shifts) & 0xFF).flatten(-2)
    return unpacked[..., : ceil_div(k, group_size)]


def _pack_ue8m0_scale_bytes(scale: torch.Tensor) -> torch.Tensor:
    """Pack per-weight-row exponent bytes into DeepGEMM's TMA layout."""
    check_with_info(scale.dim() == 2, "packed UE8M0 scale must be 2D")
    padding = (-scale.shape[-1]) % 4
    if padding:
        scale = torch.cat(
            [
                scale,
                torch.zeros(
                    (scale.shape[0], padding),
                    dtype=scale.dtype,
                    device=scale.device,
                ),
            ],
            dim=-1,
        )
    groups = scale.to(torch.int32).reshape(scale.shape[0], -1, 4)
    packed = (
        groups[..., 0]
        | (groups[..., 1] << 8)
        | (groups[..., 2] << 16)
        | (groups[..., 3] << 24)
    )

    # DeepGEMM consumes packed scales through TMA.  Keep the logical shape,
    # but pad the underlying column-major storage to its required MN stride.
    import deep_gemm

    aligned_mn = deep_gemm.get_tma_aligned_size(packed.shape[0], packed.element_size())
    packed_storage = torch.zeros(
        (packed.shape[1], aligned_mn),
        dtype=packed.dtype,
        device=packed.device,
    )
    packed_aligned = packed_storage.T[: packed.shape[0]]
    packed_aligned.copy_(packed)
    return packed_aligned


def cast_to_fp8(x: torch.Tensor):
    return x.to(torch.float8_e4m3fn)


def per_block_cast_to_fp8(
    x: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    is_2d = x.dim() == 2
    if is_2d:
        x = x.unsqueeze(0)  # (1, m, n)

    b, m, n = x.shape
    m_padded = ceil_div(m, group_size) * group_size
    n_padded = ceil_div(n, group_size) * group_size
    x_padded = torch.zeros(
        (b, m_padded, n_padded), dtype=torch.float32, device=x.device
    )
    x_padded[:, :m, :n] = x
    x_view = x_padded.view(
        b, m_padded // group_size, group_size, n_padded // group_size, group_size
    )
    x_amax = x_view.abs().float().amax(dim=(2, 4), keepdim=True).clamp(1e-4)
    x_scaled = (x_view * (FP8_E4M3_MAX / x_amax)).to(torch.float8_e4m3fn)
    x_quantized = x_scaled.view(b, m_padded, n_padded)[:, :m, :n]
    scales = (x_amax / FP8_E4M3_MAX).to(torch.float32)
    squeeze_dims = []

    if scales.size(2) == 1:
        squeeze_dims.append(2)
    if scales.size(4) == 1:
        squeeze_dims.append(4)
    if squeeze_dims:
        scales = scales.squeeze(dim=squeeze_dims)

    if is_2d:
        x_quantized = x_quantized.squeeze(0)
        scales = scales.squeeze(0)

    return x_quantized.contiguous(), scales.contiguous()


def per_block_cast_to_fp8_expert(
    x: torch.Tensor,
    group_size: int = 128,
    use_ue8m0: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D expert tensor into per-block FP8 weights and float32 scales."""
    check_with_info(
        x.dim() == 2,
        f"per_block_cast_to_fp8_expert expects 2D tensor, got {tuple(x.shape)}",
    )
    if use_ue8m0 and group_size != 128:
        raise ValueError(
            f"UE8M0 per-block expert quantization requires group_size=128, got {group_size}"
        )

    if use_ue8m0:
        from rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel import (
            per_block_cast_to_fp8 as kernel_per_block_cast_to_fp8,
        )

    m, k = x.shape
    out_w = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    out_s = torch.empty(
        (ceil_div(m, group_size), ceil_div(k, group_size)),
        dtype=torch.float32,
        device=x.device,
    )
    target_rows = (
        (16 * 1024 * 1024) // max(1, int(x.shape[1])) // group_size
    ) * group_size
    base_rows = max(group_size, (1024 // group_size) * group_size)
    row_chunk = max(base_rows, target_rows)
    for r0 in range(0, m, row_chunk):
        r1 = min(r0 + row_chunk, m)
        chunk = x[r0:r1]
        if use_ue8m0:
            q_c, s_c = kernel_per_block_cast_to_fp8(chunk, use_ue8m0=True)
        else:
            q_c, s_c = per_block_cast_to_fp8(chunk, group_size)
        out_w[r0:r1].copy_(q_c)
        sr0 = r0 // group_size
        out_s[sr0 : sr0 + s_c.shape[0]].copy_(s_c)
        del q_c, s_c
    return out_w, out_s


def gemm_block_fp8_gpt_style_tp_strategy():
    gemm_block_fp8_weight_tp_strategy: Dict[str, Any] = {
        W.attn_o_w: sp_neg1,
        W.attn_o_s: sp_neg1,
        W.attn_qkv_w: sp_head_gemm_a8,
        W.attn_qkv_s: sp_head_s_gemm_a8_block,
        W.ffn_w1: sp_0,
        W.ffn_s1: sp_0,
        W.ffn_w3: sp_0,
        W.ffn_s3: sp_0,
        W.ffn_w13: sp_0_w13,
        W.ffn_s13: sp_0_w13,
        W.ffn_w2: sp_neg1,
        W.ffn_s2: sp_neg1,
        # mla
        # W.mla_kv_a_w: sp_id,
        W.mla_kv_b_w: sp_0,
        W.mla_kv_b_s: sp_0,
        W.mla_q_b_w: sp_0,
        W.mla_q_b_s: sp_0,
        W.attn_gate_w: sp_0,
        W.attn_gate_s: sp_0,
        W.mla_indexer_qb_w: sp_id,
        W.mla_indexer_qb_s: sp_id,
        W.mla_indexer_k_w: sp_id,
        W.mla_indexer_k_s: sp_id,
        # ---- DSv4 (TP=1 placeholders) ----
        W.v4_attn_wq_a_w: sp_id,
        W.v4_attn_wq_a_s: sp_id,
        W.v4_attn_wq_b_w: sp_id,
        W.v4_attn_wq_b_s: sp_id,
        W.v4_attn_wkv_w: sp_id,
        W.v4_attn_wkv_s: sp_id,
        W.v4_attn_wo_a_w: sp_id,
        W.v4_attn_wo_a_s: sp_id,
        W.v4_attn_wo_b_w: sp_id,
        W.v4_attn_wo_b_s: sp_id,
        W.v4_indexer_wq_b_w: sp_id,
        W.v4_indexer_wq_b_s: sp_id,
        W.v4_shared_w1_w: sp_id,
        W.v4_shared_w1_s: sp_id,
        W.v4_shared_w2_w: sp_id,
        W.v4_shared_w2_s: sp_id,
        W.v4_shared_w3_w: sp_id,
        W.v4_shared_w3_s: sp_id,
        W.v4_shared_w13_w: sp_id,
        W.v4_shared_w13_s: sp_id,
        W.v4_mtp_e_proj_w: sp_id,
        W.v4_mtp_e_proj_s: sp_id,
        W.v4_mtp_h_proj_w: sp_id,
        W.v4_mtp_h_proj_s: sp_id,
        W.v4_dspark_main_proj_w: sp_id,
        W.v4_dspark_main_proj_s: sp_id,
    }
    tp_strategy = copy.deepcopy(W.gpt_style_tp_strategy)
    tp_strategy.update(gemm_block_fp8_weight_tp_strategy)
    return tp_strategy


class W8A8Fp8PerBlockAtomicWeight(AtomicWeight):
    gpt_style_tp_strategy = gemm_block_fp8_gpt_style_tp_strategy()

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)

    def _get_split_func(self):
        if self.name in self.gpt_style_tp_strategy:
            return self.gpt_style_tp_strategy[self.name]
        return W.gpt_style_tp_strategy[self.name]


class W8A8Fp8PerBlockAttnAtomicWeight(AttnAtomicWeight, W8A8Fp8PerBlockAtomicWeight):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)


class W8A8Fp8PerBlockMlaAttnAtomicWeight(
    MlaAttnAtomicWeight, W8A8Fp8PerBlockAtomicWeight
):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)


class W8A8Fp8PerBlockFfnAtomicWeight(FfnAtomicWeight, W8A8Fp8PerBlockAtomicWeight):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)


class W8A8Fp8PerBlockMoeAtomicWeight(MoeAtomicWeight, W8A8Fp8PerBlockAtomicWeight):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)


def create_w8a8_fp8_per_block_weight(
    src_weight_info: WeightModule, *args: Any, **kwargs: Any
) -> W8A8Fp8PerBlockAtomicWeight:
    if isinstance(src_weight_info, MlaAttnAtomicWeight):
        return W8A8Fp8PerBlockMlaAttnAtomicWeight(*args, **kwargs)
    if isinstance(src_weight_info, AttnAtomicWeight):
        return W8A8Fp8PerBlockAttnAtomicWeight(*args, **kwargs)
    if isinstance(src_weight_info, MoeAtomicWeight):
        return W8A8Fp8PerBlockMoeAtomicWeight(*args, **kwargs)
    if isinstance(src_weight_info, FfnAtomicWeight):
        return W8A8Fp8PerBlockFfnAtomicWeight(*args, **kwargs)
    if isinstance(src_weight_info, LinearAttnAtomicWeight):
        return W8A8Fp8PerBlockLinearAttnAtomicWeight(*args, **kwargs)
    if isinstance(src_weight_info, AtomicWeight):
        return W8A8Fp8PerBlockAtomicWeight(*args, **kwargs)
    raise NotImplementedError(f"Unsupported weight type: {src_weight_info}")


class PerBlockFp8Weight(CompositeWeight, QuantWeight):
    w8a8_weight_list: Dict[str, str] = {
        W.attn_qkv_w: W.attn_qkv_s,
        W.attn_o_w: W.attn_o_s,
        W.mla_kv_b_w: W.mla_kv_b_s,
        W.mla_kc: None,
        W.mla_vc: None,
        W.mla_q_b_w: W.mla_q_b_s,
        W.mla_fusedqkrope_w: W.mla_fusedqkrope_s,
        W.ffn_w1: W.ffn_s1,
        W.ffn_w2: W.ffn_s2,
        W.ffn_w3: W.ffn_s3,
        W.ffn_w13: W.ffn_s13,
        W.moe_w1: W.moe_s1,
        W.moe_w2: W.moe_s2,
        W.linear_attn_qkvz_w: W.linear_attn_qkvz_s,
        W.linear_attn_out_w: W.linear_attn_out_s,
        W.attn_gate_w: W.attn_gate_s,
        W.mla_indexer_qb_w: W.mla_indexer_qb_s,
        W.mla_indexer_k_w: W.mla_indexer_k_s,
    }
    _weight_aliases: Dict[str, str] = {}

    @classmethod
    def _canonical_name(cls, name: str) -> str:
        if name in cls._weight_aliases:
            return cls._weight_aliases[name]
        return name

    @classmethod
    def register_weight_alias(
        cls,
        alias_w: str,
        canonical_w: str,
        alias_s: Optional[str] = None,
        tp_strategy_w: Optional[Any] = None,
        tp_strategy_s: Optional[Any] = None,
    ) -> None:
        """Register a model-private weight name as an alias of a canonical FP8 weight."""
        cls._weight_aliases[alias_w] = canonical_w
        cls.w8a8_weight_list[alias_w] = alias_s
        base_s = (
            cls.w8a8_weight_list[canonical_w]
            if canonical_w in cls.w8a8_weight_list
            else None
        )
        tp = W8A8Fp8PerBlockAtomicWeight.gpt_style_tp_strategy
        if tp_strategy_w is not None:
            tp[alias_w] = tp_strategy_w
        elif canonical_w in tp:
            tp[alias_w] = tp[canonical_w]
        if alias_s is not None:
            if tp_strategy_s is not None:
                tp[alias_s] = tp_strategy_s
            elif base_s is not None and base_s in tp:
                tp[alias_s] = tp[base_s]

    @classmethod
    def support(
        cls, quant_config: QuantizationConfig, src_weight_info: WeightModule
    ) -> bool:
        if not quant_config.is_quanted() or not isinstance(
            quant_config, Fp8BlockWiseQuantConfig
        ):
            return False
        name = src_weight_info.name
        if name not in cls.w8a8_weight_list:
            return False
        # V4 names are dispatched to the V4-specific subclass
        # (V4PerBlockFp8Weight) — keep the base class out of contention so the
        # registry's "must be exactly one match" check passes.
        if is_v4_weight(src_weight_info):
            return False
        return True

    @staticmethod
    def _get_scale_dtype(scale_fmt: Optional[str]) -> torch.dtype:
        if scale_fmt in (None, "float32"):
            return torch.float32
        if scale_fmt == "ue8m0":
            return torch.float8_e8m0fnu
        raise ValueError(f"unsupported scale_fmt: {scale_fmt!r}")

    @staticmethod
    def _get_scale_suffix(scale_fmt: Optional[str]) -> str:
        # UE8M0 (glm5 quant / V4-style) stores scales as ``.scale``;
        # legacy DeepSeek FP8 float32 scales use ``.weight_scale_inv``.
        if scale_fmt == "ue8m0":
            return ".scale"
        return QS_SUFFIX

    def __init__(
        self,
        src_weight_info: WeightModule,
        quant_config: QuantizationConfig,
        *args: Any,
        **kwargs: Any,
    ):
        kernel: WeightModule
        scale: WeightModule
        self.group_size = quant_config.group_size()
        self.scale_dtype = self._get_scale_dtype(
            getattr(quant_config, "scale_fmt", None)
        )
        self.qs_suffix = self._get_scale_suffix(
            getattr(quant_config, "scale_fmt", None)
        )
        canonical_name = self._canonical_name(src_weight_info.name)
        if canonical_name == W.attn_qkv_w:
            kernel, scale = self._get_qkv_quant_weight(src_weight_info, self.group_size)
        elif canonical_name == W.attn_o_w:
            if isinstance(src_weight_info, MlaAttnAtomicWeight):
                kernel, scale = self._get_mla_attn_out_quant_weight(
                    src_weight_info, self.group_size
                )
            else:
                kernel, scale = self._get_quant_weight_default(
                    src_weight_info,
                    src_weight_info.name,
                    PerBlockFp8Weight.w8a8_weight_list[src_weight_info.name],
                )
        elif canonical_name == W.mla_kv_b_w:
            kernel, scale = self._get_mla_kv_b_quant_weight(
                src_weight_info, self.group_size
            )
        elif canonical_name in [W.mla_kc, W.mla_vc]:
            kernel, scale = self._get_mla_kv_c(src_weight_info)
        elif canonical_name == W.mla_q_b_w:
            kernel, scale = self._get_mla_q_quant_weight(src_weight_info)
        elif canonical_name == W.mla_fusedqkrope_w:
            kernel, scale = self._get_fusedqkrope_quant_weight(src_weight_info)
        elif canonical_name in [W.ffn_w1, W.ffn_w2, W.ffn_w3, W.ffn_w13]:
            kernel, scale = self._get_ffn_quant_weight(src_weight_info, self.group_size)
        elif canonical_name == W.moe_w1:
            kernel, scale = self._get_moe_w1_quant_weight(src_weight_info)
        elif canonical_name == W.moe_w2:
            kernel, scale = self._get_moe_w2_quant_weight(src_weight_info)
        elif canonical_name == W.linear_attn_qkvz_w:
            if len(src_weight_info.weights) == 1:
                kernel, scale = self._get_quant_weight_linear(
                    src_weight_info,
                    W.linear_attn_qkvz_w,
                    W.linear_attn_qkvz_s,
                )
            else:
                kernel, scale = self._get_quant_weight_linear_qkvz_qwen35(
                    src_weight_info
                )
        elif canonical_name == W.linear_attn_out_w:
            kernel, scale = self._get_quant_weight_linear(
                src_weight_info,
                W.linear_attn_out_w,
                W.linear_attn_out_s,
            )
        elif canonical_name in [
            W.attn_gate_w,
            W.mla_indexer_qb_w,
            W.mla_indexer_k_w,
        ]:
            kernel, scale = self._get_quant_weight_default(
                src_weight_info,
                src_weight_info.name,
                PerBlockFp8Weight.w8a8_weight_list[src_weight_info.name],
            )
        else:
            raise ValueError(f"Unsupported weight name {src_weight_info.name}")

        sub_weights = {kernel.name: kernel}
        if scale is not None:
            sub_weights.update({scale.name: scale})
        super().__init__(sub_weights, quant_config=quant_config, *args, **kwargs)
        self.kernel = sub_weights.get(kernel.name)
        self.scale = sub_weights.get(scale.name) if scale is not None else None

    def _get_qkv_quant_weight(self, src_weight_info: AttnAtomicWeight, group_size: int):
        assert src_weight_info.name == W.attn_qkv_w
        weights: List[CkptWeightInfo] = src_weight_info.weights
        assert len(weights) == 1 or len(weights) == 3
        qkv_w_list = [
            CkptWeightInfo(sub_w.name[: -len(W_SUFFIX)] + QW_SUFFIX, sub_w.merge_fun)
            for sub_w in weights
        ]
        qkv_s_list = [
            CkptWeightInfo(
                sub_w.name[: -len(W_SUFFIX)] + self.qs_suffix, sub_w.merge_fun
            )
            for sub_w in weights
        ]
        kernel = create_w8a8_fp8_per_block_weight(
            src_weight_info,
            W.attn_qkv_w,
            qkv_w_list,
            merge_te_qkv,
            data_type=torch.float8_e4m3fn,
            config=src_weight_info.config,
        )

        scale = create_w8a8_fp8_per_block_weight(
            src_weight_info,
            W.attn_qkv_s,
            qkv_s_list,
            merge_block_scale,
            data_type=self.scale_dtype,
            config=src_weight_info.config,
        )
        return [kernel, scale]

    def _get_quant_weight_linear_qkvz_qwen35(
        self,
        src_weight_info: LinearAttnAtomicWeight,
    ):
        def merge_qkv_z(ts: List[torch.Tensor]) -> torch.Tensor:
            qkv = ts[0]
            z = ts[1]
            return torch.cat([qkv, z], dim=0)

        qkv_name = src_weight_info.weights[0].name[: -len(W_SUFFIX)]
        z_name = src_weight_info.weights[1].name[: -len(W_SUFFIX)]
        kernel = W8A8Fp8PerBlockLinearAttnAtomicWeight(
            W.linear_attn_qkvz_w,
            [
                CkptWeightInfo(qkv_name + QW_SUFFIX, identity),
                CkptWeightInfo(z_name + QW_SUFFIX, identity),
            ],
            merge_qkv_z,
            src_weight_info.config,
            torch.float8_e4m3fn,
        )

        scale = W8A8Fp8PerBlockLinearAttnAtomicWeight(
            W.linear_attn_qkvz_s,
            [
                CkptWeightInfo(qkv_name + self.qs_suffix, identity),
                CkptWeightInfo(z_name + self.qs_suffix, identity),
            ],
            merge_qkv_z,
            src_weight_info.config,
            torch.float32,
        )
        return [kernel, scale]

    def _get_quant_weight_linear(
        self,
        src_weight_info: LinearAttnAtomicWeight,
        weight_key: str,
        scale_key: str,
    ):
        w_name = src_weight_info.weights[0].name[: -len(W_SUFFIX)]

        kernel = W8A8Fp8PerBlockLinearAttnAtomicWeight(
            weight_key,
            [CkptWeightInfo(w_name + QW_SUFFIX, src_weight_info.weights[0].merge_fun)],
            identity,
            src_weight_info.config,
            torch.float8_e4m3fn,
        )

        scale = W8A8Fp8PerBlockLinearAttnAtomicWeight(
            scale_key,
            [
                CkptWeightInfo(
                    w_name + self.qs_suffix, src_weight_info.weights[0].merge_fun
                )
            ],
            identity,
            src_weight_info.config,
            torch.float32,
        )
        return [kernel, scale]

    def _get_quant_weight_default(
        self,
        src_weight_info: AtomicWeight,
        weight_key: str,
        scale_key: str,
    ):
        w_name = src_weight_info.weights[0].name[: -len(W_SUFFIX)]

        kernel = create_w8a8_fp8_per_block_weight(
            src_weight_info,
            weight_key,
            [CkptWeightInfo(w_name + QW_SUFFIX, src_weight_info.weights[0].merge_fun)],
            data_type=torch.float8_e4m3fn,
            config=src_weight_info.config,
        )
        scale = create_w8a8_fp8_per_block_weight(
            src_weight_info,
            scale_key,
            [
                CkptWeightInfo(
                    w_name + self.qs_suffix, src_weight_info.weights[0].merge_fun
                )
            ],
            data_type=self.scale_dtype,
            config=src_weight_info.config,
        )
        return [kernel, scale]

    def _get_mla_attn_out_quant_weight(
        self, src_weight_info: MlaAttnAtomicWeight, group_size: int
    ):
        check_with_info(
            self._canonical_name(src_weight_info.name) == W.attn_o_w,
            "canonical weight name != W.attn_o_w, actual: {}".format(
                src_weight_info.name
            ),
        )
        check_with_info(
            isinstance(src_weight_info, MlaAttnAtomicWeight),
            "src_weight_info is not MlaAttnAtomicWeight, actual: {}".format(
                src_weight_info
            ),
        )
        w_key = src_weight_info.name
        s_key = PerBlockFp8Weight.w8a8_weight_list[w_key]
        w_name = src_weight_info.weights[0].name[: -len(W_SUFFIX)]
        kernel = create_w8a8_fp8_per_block_weight(
            src_weight_info,
            w_key,
            [CkptWeightInfo(w_name + QW_SUFFIX, identity)],
            functools.partial(
                mla_pad,
                head_num=src_weight_info.config.head_num,
                nope_head_dim=src_weight_info.v_head_dim,
                rope_head_dim=0,
            ),
            data_type=torch.float8_e4m3fn,
            config=src_weight_info.config,
        )
        scale = create_w8a8_fp8_per_block_weight(
            src_weight_info,
            s_key,
            [CkptWeightInfo(w_name + self.qs_suffix, identity)],
            functools.partial(
                mla_pad_scale,
                head_num=src_weight_info.config.head_num,
                nope_head_dim=src_weight_info.v_head_dim,
                rope_head_dim=0,
                group_size=group_size,
            ),
            data_type=self.scale_dtype,
            config=src_weight_info.config,
        )

        return [kernel, scale]

    def _get_mla_kv_b_quant_weight(
        self, src_weight_info: MlaAttnAtomicWeight, group_size: int
    ):
        assert self._canonical_name(src_weight_info.name) == W.mla_kv_b_w
        w_key = src_weight_info.name
        s_key = PerBlockFp8Weight.w8a8_weight_list[w_key]
        w_name = src_weight_info.weights[0].name[: -len(W_SUFFIX)]

        kernel = create_w8a8_fp8_per_block_weight(
            src_weight_info,
            w_key,
            [CkptWeightInfo(w_name + QW_SUFFIX, identity)],
            identity,
            data_type=torch.float8_e4m3fn,
            config=src_weight_info.config,
        )
        scale = create_w8a8_fp8_per_block_weight(
            src_weight_info,
            s_key,
            [CkptWeightInfo(w_name + self.qs_suffix, identity)],
            identity,
            data_type=self.scale_dtype,
            config=src_weight_info.config,
        )
        return [kernel, scale]

    def _get_mla_kv_c(self, src_weight_info: MlaAttnAtomicWeight):
        is_k = self._canonical_name(src_weight_info.name) == W.mla_kc
        process_func = dequant_weight_split_k if is_k else dequant_weight_split_v
        w_name = src_weight_info.weights[0].name[: -len(W_SUFFIX)]
        w = src_weight_info.name

        kernel = create_w8a8_fp8_per_block_weight(
            src_weight_info,
            w,
            [
                CkptWeightInfo(w_name + QW_SUFFIX, identity),
                CkptWeightInfo(w_name + self.qs_suffix, identity),
            ],
            functools.partial(
                process_func,
                block_size=128,
                head_num=src_weight_info.config.head_num,
                nope_head_dim=src_weight_info.nope_head_dim,
                v_head_dim=src_weight_info.v_head_dim,
                lora_rank=src_weight_info.kv_lora_rank,
            ),
            config=src_weight_info.config,
        )
        return [kernel, None]

    def _get_mla_q_quant_weight(self, src_weight_info: MlaAttnAtomicWeight):
        assert self._canonical_name(src_weight_info.name) == W.mla_q_b_w
        assert src_weight_info.config.q_use_lora
        w_key = src_weight_info.name
        s_key = PerBlockFp8Weight.w8a8_weight_list[w_key]
        w_name = src_weight_info.weights[0].name[: -len(W_SUFFIX)]

        kernel = create_w8a8_fp8_per_block_weight(
            src_weight_info,
            w_key,
            [CkptWeightInfo(w_name + QW_SUFFIX, src_weight_info.weights[0].merge_fun)],
            identity,
            data_type=torch.float8_e4m3fn,
            config=src_weight_info.config,
        )
        scale = create_w8a8_fp8_per_block_weight(
            src_weight_info,
            s_key,
            [CkptWeightInfo(w_name + self.qs_suffix, identity)],
            identity,
            data_type=self.scale_dtype,
            config=src_weight_info.config,
        )
        return [kernel, scale]

    def _get_fusedqkrope_quant_weight(self, src_weight_info: MlaAttnAtomicWeight):
        assert self._canonical_name(src_weight_info.name) == W.mla_fusedqkrope_w
        assert src_weight_info.config.q_use_lora
        w_key = src_weight_info.name
        s_key = PerBlockFp8Weight.w8a8_weight_list[w_key]
        q_w_name = src_weight_info.weights[0].name[: -len(W_SUFFIX)]
        k_w_name = src_weight_info.weights[1].name[: -len(W_SUFFIX)]
        kernel = create_w8a8_fp8_per_block_weight(
            src_weight_info,
            w_key,
            [
                CkptWeightInfo(q_w_name + QW_SUFFIX, identity),
                CkptWeightInfo(
                    k_w_name + QW_SUFFIX, src_weight_info.weights[1].merge_fun
                ),
            ],
            concat_0,
            data_type=torch.float8_e4m3fn,
            config=src_weight_info.config,
        )
        scale = create_w8a8_fp8_per_block_weight(
            src_weight_info,
            s_key,
            [
                CkptWeightInfo(q_w_name + self.qs_suffix, identity),
                CkptWeightInfo(k_w_name + self.qs_suffix, identity),
            ],
            concat_0,
            data_type=self.scale_dtype,
            config=src_weight_info.config,
        )

        return [kernel, scale]

    def _get_ffn_quant_weight(self, src_weight_info: FfnAtomicWeight, group_size: int):
        canonical = self._canonical_name(src_weight_info.name)
        assert canonical in [W.ffn_w1, W.ffn_w2, W.ffn_w3, W.ffn_w13]
        weights = src_weight_info.weights
        w_name = src_weight_info.weights[0].name[: -len(W_SUFFIX)]
        w = src_weight_info.name
        s = PerBlockFp8Weight.w8a8_weight_list[w]
        if canonical == W.ffn_w13:
            w1_name = weights[0].name[: -len(W_SUFFIX)]
            w3_name = weights[1].name[: -len(W_SUFFIX)]

            return [
                create_w8a8_fp8_per_block_weight(
                    src_weight_info,
                    w,
                    [
                        CkptWeightInfo(w1_name + QW_SUFFIX, identity),
                        CkptWeightInfo(w3_name + QW_SUFFIX, identity),
                    ],
                    functools.partial(
                        pad_w13,
                        align_size=src_weight_info.config.align_size,
                        dim=0,
                    ),
                    data_type=torch.float8_e4m3fn,
                    config=src_weight_info.config,
                ),
                create_w8a8_fp8_per_block_weight(
                    src_weight_info,
                    s,
                    [
                        CkptWeightInfo(w1_name + self.qs_suffix, identity),
                        CkptWeightInfo(w3_name + self.qs_suffix, identity),
                    ],
                    functools.partial(
                        pad_w13,
                        align_size=src_weight_info.config.align_size // group_size,
                        dim=0,
                    ),
                    data_type=self.scale_dtype,
                    config=src_weight_info.config,
                ),
            ]
        elif canonical in [W.ffn_w1, W.ffn_w3]:
            kernel = create_w8a8_fp8_per_block_weight(
                src_weight_info,
                w,
                [CkptWeightInfo(w_name + QW_SUFFIX, identity)],
                functools.partial(
                    pad,
                    align_size=src_weight_info.config.align_size,
                    dim=0,
                ),
                data_type=torch.float8_e4m3fn,
                config=src_weight_info.config,
            )
            scale = create_w8a8_fp8_per_block_weight(
                src_weight_info,
                s,
                [CkptWeightInfo(w_name + self.qs_suffix, identity)],
                functools.partial(
                    pad,
                    align_size=src_weight_info.config.align_size // group_size,
                    dim=0,
                ),
                data_type=self.scale_dtype,
                config=src_weight_info.config,
            )
            return [kernel, scale]
        else:
            kernel = create_w8a8_fp8_per_block_weight(
                src_weight_info,
                w,
                [CkptWeightInfo(w_name + QW_SUFFIX, identity)],
                functools.partial(
                    pad,
                    align_size=src_weight_info.config.align_size,
                    dim=1,
                ),
                data_type=torch.float8_e4m3fn,
                config=src_weight_info.config,
            )
            scale = create_w8a8_fp8_per_block_weight(
                src_weight_info,
                s,
                [CkptWeightInfo(w_name + self.qs_suffix, identity)],
                functools.partial(
                    pad,
                    align_size=src_weight_info.config.align_size // group_size,
                    dim=1,
                ),
                data_type=self.scale_dtype,
                config=src_weight_info.config,
            )
            return [kernel, scale]

    def _get_moe_w2_quant_weight(self, src_weight_info: MoeAtomicWeight):
        assert src_weight_info.name in [W.moe_w2]
        if not src_weight_info.weights[0].name.endswith(W_SUFFIX):
            w_name = src_weight_info.weights[0].name
            kernel_name = w_name
            scale_name = w_name + APPEND_SUFFIX
            opt1 = convert_down_proj_
            opt2 = identity
        else:
            w_name = src_weight_info.weights[0].name[: -len(W_SUFFIX)]
            kernel_name = w_name + QW_SUFFIX
            scale_name = w_name + self.qs_suffix
            opt1 = identity
            opt2 = stack_
        preshard = src_weight_info.enable_pure_tp_preshard and opt1 is identity
        kernel = create_w8a8_fp8_per_block_weight(
            src_weight_info,
            W.moe_w2,
            [CkptWeightInfo(kernel_name, opt1)],
            opt2,
            data_type=torch.float8_e4m3fn,
            config=src_weight_info.config,
            enable_pure_tp_preshard=preshard,
        )
        scale = create_w8a8_fp8_per_block_weight(
            src_weight_info,
            W.moe_s2,
            [
                CkptWeightInfo(
                    scale_name,
                    opt1,
                )
            ],
            opt2,
            data_type=self.scale_dtype,
            config=src_weight_info.config,
            enable_pure_tp_preshard=preshard,
        )
        return [kernel, scale]

    def _get_moe_w1_quant_weight(self, src_weight_info: MoeAtomicWeight):
        assert src_weight_info.name in [W.moe_w1]
        if not src_weight_info.weights[0].name.endswith(W_SUFFIX):
            w_names = [w.name for w in src_weight_info.weights]
            kernel_names = [w_name for w_name in w_names]
            scale_names = [w_name + APPEND_SUFFIX for w_name in w_names]
            opt1 = convert_gate_up_proj_
            opt2 = identity
        else:
            w_names = [w.name[: -len(W_SUFFIX)] for w in src_weight_info.weights]
            kernel_names = [w_name + QW_SUFFIX for w_name in w_names]
            scale_names = [w_name + self.qs_suffix for w_name in w_names]
            opt1 = identity
            opt2 = stack_moe_w1
        preshard = src_weight_info.enable_pure_tp_preshard and opt1 is identity

        kernel = create_w8a8_fp8_per_block_weight(
            src_weight_info,
            W.moe_w1,
            [CkptWeightInfo(kernel_name, opt1) for kernel_name in kernel_names],
            opt2,
            data_type=torch.float8_e4m3fn,
            config=src_weight_info.config,
            enable_pure_tp_preshard=preshard,
        )
        scale = create_w8a8_fp8_per_block_weight(
            src_weight_info,
            W.moe_s1,
            [CkptWeightInfo(scale_name, opt1) for scale_name in scale_names],
            opt2,
            data_type=self.scale_dtype,
            config=src_weight_info.config,
            enable_pure_tp_preshard=preshard,
        )
        return [kernel, scale]

    def _postprocess(
        self,
        tensor: Union[torch.Tensor, Dict[str, torch.Tensor]],
        device: str,
        load_config: LoadConfig,
    ):
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
            is_deep_gemm_e8m0_used,
        )
        from rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel import (
            _transform_scale_ue8m0,
            requant_weight_ue8m0,
        )

        # need reshape for kernel weight
        processed_res = super()._postprocess(tensor, device, load_config)
        kernel_weight = processed_res[self.kernel.name]

        # e8m0 not reshape, weight scale need be non contiguous
        # TODO: rm reshape all time
        if not is_deep_gemm_e8m0_used():
            kernel_weight = (
                kernel_weight.reshape(kernel_weight.shape[-1], -1)
                if kernel_weight.dim() == 2
                else kernel_weight
            )
        processed_res[self.kernel.name] = kernel_weight
        if self.scale is not None:
            scale_weight = processed_res[self.scale.name]
            native_e8m0_dtype = getattr(torch, "float8_e8m0fnu", None)
            if not is_deep_gemm_e8m0_used():
                if (
                    native_e8m0_dtype is not None
                    and scale_weight.dtype == native_e8m0_dtype
                ):
                    scale_weight = scale_weight.float()
                scale_weight = (
                    scale_weight.reshape(scale_weight.shape[-1], -1)
                    if scale_weight.dim() == 2
                    else scale_weight
                )
            kernel_weight = load_config.exported_device.maybe_rewrite_weight_by_key(
                "weight",
                kernel_weight,
                use_swizzle_a=load_config.use_swizzleA,
            )
            scale_weight = load_config.exported_device.maybe_rewrite_weight_by_key(
                "scale",
                scale_weight,
                use_swizzle_a=load_config.use_swizzleA,
            )
            # kernel_weight, scale_weight = load_config.exported_device.convert_fp8_weight_params(kernel_weight, scale_weight)

            skip_moe_scale_repack = self.kernel.name in (
                W.moe_w1,
                W.moe_w2,
            ) and load_config.moe_strategy in ("mega_moe_fp8", "mega_moe_fp8_se")
            if is_deep_gemm_e8m0_used() and not skip_moe_scale_repack:
                if (
                    native_e8m0_dtype is not None
                    and scale_weight.dtype == native_e8m0_dtype
                ):
                    scale_weight = _transform_scale_ue8m0(
                        scale_weight, mn=kernel_weight.shape[-2]
                    )
                elif scale_weight.dtype != torch.int32:
                    kernel_weight, scale_weight = requant_weight_ue8m0(
                        kernel_weight, scale_weight
                    )

            processed_res[self.scale.name] = scale_weight
            processed_res[self.kernel.name] = kernel_weight

        return processed_res


class LoadQuantPerBlockFp8Weight(PerBlockFp8Weight):
    inline_fp8_mode = "per_block"

    @classmethod
    def support(
        cls, quant_config: QuantizationConfig, src_weight_info: WeightModule
    ) -> bool:
        if quant_config.is_quanted() or not isinstance(
            quant_config, Fp8BlockWiseQuantConfig
        ):
            return False
        name = src_weight_info.name
        return name in cls.w8a8_weight_list and cls._canonical_name(name) not in [
            W.mla_kc,
            W.mla_vc,
        ]

    def __init__(
        self,
        src_weight_info: AtomicWeight,
        quant_config: QuantizationConfig,
        *args,
        **kwargs,
    ):
        self.group_size = quant_config.group_size()
        params = src_weight_info.extract_params(
            src_weight_info.__class__, src_weight_info, quant_config
        )
        kernel: AtomicWeight = create_w8a8_fp8_per_block_weight(
            src_weight_info, **params
        )
        sub_weights = {kernel.name: kernel}
        scale_name = self.w8a8_weight_list.get(src_weight_info.name)
        scale = None
        if scale_name:
            scale_params = {**params}
            scale_params["name"] = scale_name
            scale: AtomicWeight = create_w8a8_fp8_per_block_weight(
                src_weight_info, **scale_params
            )
            sub_weights.update({scale.name: scale})

        CompositeWeight.__init__(
            self, sub_weights, quant_config=quant_config, *args, **kwargs
        )
        self.kernel = kernel
        self.scale = scale

    def _split(
        self,
        tensor: Union[torch.Tensor, Dict[str, torch.Tensor]],
        load_config: LoadConfig,
    ):
        if (
            not isinstance(tensor, dict)
            or self.scale is None
            or (
                load_config.tp_size <= 1
                and load_config.dp_size <= 1
                and load_config.ep_size <= 1
            )
        ):
            return super()._split(tensor, load_config)

        kernel = tensor.get(self.kernel.name)
        scale = tensor.get(self.scale.name)
        if (
            kernel is None
            or scale is None
            or kernel.dim() != 2
            or scale.dim() != 2
            or scale.dtype != torch.int32
        ):
            return super()._split(tensor, load_config)

        # Packed UE8M0 stores four K-block scales in each int32 and repeats
        # every logical MN-block scale for its physical weight rows.  Splitting
        # the expanded rows preserves non-block-aligned sp_0 boundaries.
        expanded_scale = _unpack_ue8m0_scale_bytes(
            scale, kernel.shape[-1], self.group_size
        )
        local_kernel = self.kernel._split(kernel, load_config)[self.kernel.name]

        if self.scale.name == W.attn_qkv_s:
            # The QKV scale splitter addresses heads in 128-row blocks.
            block_scale = expanded_scale[:: self.group_size]
            local_scale = self.scale._split(block_scale, load_config)[self.scale.name]
            local_scale = local_scale.repeat_interleave(self.group_size, dim=-2)[
                : local_kernel.shape[-2]
            ]
        else:
            local_scale = self.scale._split(expanded_scale, load_config)[
                self.scale.name
            ]
        return {
            self.kernel.name: local_kernel,
            self.scale.name: _pack_ue8m0_scale_bytes(local_scale),
        }

    def _load_moe_inline_quant(
        self,
        tensor_source: TensorSource,
        layer_id: Optional[int],
        device: str,
        load_config: LoadConfig,
    ):
        """Quantize MoE weights per-expert into pre-allocated FP8 + scale storage."""
        kernel = self.kernel
        if kernel._process_fun_name not in (
            "stack_moe_w1",
            "transpose_stack_moe_w1",
            "stack_",
        ):
            return None

        convert_type = (
            kernel.data_type
            if kernel.data_type is not None
            else load_config.compute_dtype
        )
        selected_experts = load_config.get_selected_experts(
            layer_id, kernel.config.expert_num
        )
        num_experts = len(selected_experts)
        if num_experts == 0:
            return None

        if kernel.stacked_ckpt_keys and tensor_source.has_tensor(
            kernel.weights[0].tensor_name(layer_id)
        ):
            tensor_source = StackSplitTensorSource(
                tensor_source, kernel._build_split_config(layer_id, load_config)
            )
        ckpt_weights = (
            kernel._get_expert_weights() if kernel.stacked_ckpt_keys else kernel.weights
        )
        num_ckpt = len(ckpt_weights)

        first_name, first_tensor = kernel._load_expert_tensor(
            ckpt_weights[0], layer_id, selected_experts[0], tensor_source, convert_type
        )
        if first_tensor.dim() != 2:
            return None

        dim0, dim1 = first_tensor.shape
        if kernel._process_fun_name == "transpose_stack_moe_w1" and (
            dim0 % 2 != 0 or (dim0 // 2) % self.group_size != 0
        ):
            return None

        gpu_device = torch.device(device)
        has_prequant = tensor_source.supports_prequantized_scale
        is_w1 = kernel._process_fun_name == "stack_moe_w1"
        out_rows = dim0 * 2 if is_w1 else dim0

        fp8_out = torch.empty(
            [num_experts, out_rows, dim1], dtype=torch.float8_e4m3fn, device=gpu_device
        )
        scale_out = torch.empty(
            [
                num_experts,
                ceil_div(out_rows, self.group_size),
                ceil_div(dim1, self.group_size),
            ],
            dtype=torch.float32,
            device=gpu_device,
        )

        def _load_one(cw, expert_id):
            return kernel._load_expert_tensor(
                cw,
                layer_id,
                expert_id,
                tensor_source,
                convert_type,
                first_name=first_name,
                first_tensor=first_tensor,
            )

        if is_w1 and dim0 % self.group_size != 0:
            check_with_info(
                num_ckpt == 2, f"stack_moe_w1 expects 2 weights, got {num_ckpt}"
            )
            for local_idx, expert_id in enumerate(selected_experts):
                _, t0 = _load_one(ckpt_weights[0], expert_id)
                _, t1 = _load_one(ckpt_weights[1], expert_id)
                pair = torch.cat([t0, t1], dim=0).to(gpu_device)
                del t0, t1
                q, s = per_block_cast_to_fp8_expert(pair, group_size=self.group_size)
                fp8_out[local_idx].copy_(q)
                scale_out[local_idx].copy_(s)
                del pair, q, s
        else:
            if not is_w1:
                check_with_info(
                    num_ckpt == 1, f"stack_ expects 1 ckpt_weight, got {num_ckpt}"
                )
            scale_rows = dim0 // self.group_size if is_w1 else scale_out.shape[1]
            for cw_idx, ckpt_weight in enumerate(ckpt_weights):
                row_off, scale_off = cw_idx * dim0, cw_idx * scale_rows
                for local_idx, expert_id in enumerate(selected_experts):
                    name, t = _load_one(ckpt_weight, expert_id)
                    if has_prequant and tensor_source.has_prequantized_scale(name):
                        q, s = t, tensor_source.get_scale(name)
                    else:
                        q, s = per_block_cast_to_fp8_expert(
                            t.to(gpu_device), group_size=self.group_size
                        )
                    fp8_out[local_idx, row_off : row_off + dim0].copy_(q)
                    scale_out[local_idx, scale_off : scale_off + scale_rows].copy_(s)
                    del t, q, s
        first_tensor = None

        if kernel._process_fun_name == "transpose_stack_moe_w1":

            def _swap_halves(tensor: torch.Tensor) -> torch.Tensor:
                half = tensor.shape[1] // 2
                swapped = torch.empty_like(tensor)
                swapped[:, :half, :].copy_(tensor[:, half:, :])
                swapped[:, half:, :].copy_(tensor[:, :half, :])
                return swapped

            fp8_out = _swap_halves(fp8_out)
            scale_out = _swap_halves(scale_out)

        return {self.kernel.name: fp8_out, self.scale.name: scale_out}

    def _load_raw_tensor(
        self,
        tensor_source: TensorSource,
        layer_id: Optional[int],
        device: str,
        load_config: LoadConfig,
    ):
        if self.kernel.is_moe_weight and self.scale is not None:
            inline_res = self._load_moe_inline_quant(
                tensor_source, layer_id, device, load_config
            )
            if inline_res is not None:
                return inline_res

        kernel = self.kernel._load_raw_tensor(
            tensor_source, layer_id, device, load_config
        )

        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
            is_deep_gemm_e8m0_used,
        )

        is_dense_weight = self.kernel.name not in (W.moe_w1, W.moe_w2)
        direct_ue8m0 = (
            self.scale is not None and is_dense_weight and is_deep_gemm_e8m0_used()
        )
        if direct_ue8m0 and self.group_size != 128:
            raise ValueError(
                "SM100/SM120 DeepGEMM packed UE8M0 requires group_size=128, "
                f"got {self.group_size} for {self.kernel.name}"
            )

        res = {}
        scale = None
        if direct_ue8m0:
            from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
                quant_weight_ue8m0_packed,
            )

            source_weight = kernel.get(self.kernel.name)
            if source_weight.dim() != 2:
                raise ValueError(
                    "Direct packed UE8M0 dense weight quantization requires a "
                    f"2D tensor, got {tuple(source_weight.shape)} for "
                    f"{self.kernel.name}"
                )
            # AtomicWeight already merged HF Q/K/V [N_i, K] into [K, N].
            # Quantization and the head splitters below consume [N, K].
            source_weight = source_weight.T
            quant_kernel, scale = quant_weight_ue8m0_packed(
                source_weight.contiguous().to(device)
            )
        elif self.scale:
            quant_kernel, scale = per_block_cast_to_fp8(
                kernel.get(self.kernel.name), self.group_size
            )
            if quant_kernel.dim() == 2:
                scale = scale.reshape([scale.shape[0], -1])
        else:
            quant_kernel = cast_to_fp8(kernel.get(self.kernel.name))

        if self.kernel.name == W.moe_w1 or self.kernel.name == W.moe_w2:
            pass
        elif quant_kernel.dim() == 2 and not direct_ue8m0:
            quant_kernel = quant_kernel.T

        res = {self.kernel.name: quant_kernel.contiguous().to(device)}
        if self.scale:
            scale = scale.T if scale.dim() == 2 and not direct_ue8m0 else scale
            # Packed UE8M0 scales intentionally use a non-contiguous TMA
            # layout (stride(-2) == 1).  Do not normalize that layout here.
            scale = scale.to(device) if direct_ue8m0 else scale.contiguous().to(device)
            res.update({self.scale.name: scale})

        return res

    def get_tensor_names(
        self, layer_id: Optional[int], load_config: LoadConfig
    ) -> set[str]:
        return self.kernel.get_tensor_names(layer_id, load_config)


class _ByteExactPerBlockFp8Mixin:
    """Mixin for per-block FP8 weights keeping ckpt kernel/scale tensors byte-exact (no requant round-trip)."""

    _WEIGHT_LIST: Dict[str, str] = {}
    _SCALE_DTYPE: torch.dtype = torch.float32

    def _build_ckpt_infos(
        self, src_weight_info: WeightModule
    ) -> tuple[list[CkptWeightInfo], list[CkptWeightInfo]]:
        raise NotImplementedError

    def __init__(
        self,
        src_weight_info: WeightModule,
        quant_config: QuantizationConfig,
        *args: Any,
        **kwargs: Any,
    ):
        self.group_size = quant_config.group_size()
        scale_name = self._WEIGHT_LIST[src_weight_info.name]
        weight_infos, scale_infos = self._build_ckpt_infos(src_weight_info)
        try:
            cfg = src_weight_info.config
        except AttributeError:
            cfg = None
        kernel = create_w8a8_fp8_per_block_weight(
            src_weight_info,
            src_weight_info.name,
            weight_infos,
            src_weight_info.process_fun,
            data_type=torch.float8_e4m3fn,
            config=cfg,
        )
        scale = create_w8a8_fp8_per_block_weight(
            src_weight_info,
            scale_name,
            scale_infos,
            src_weight_info.process_fun,
            data_type=self._SCALE_DTYPE,
            config=cfg,
        )
        sub_weights = {kernel.name: kernel, scale.name: scale}
        CompositeWeight.__init__(
            self, sub_weights, quant_config=quant_config, *args, **kwargs
        )
        self.kernel = sub_weights[kernel.name]
        self.scale = sub_weights[scale.name]

    def _postprocess(
        self,
        tensor: Union[torch.Tensor, Dict[str, torch.Tensor]],
        device: str,
        load_config: LoadConfig,
    ):
        # Skip base dequant->requant round-trip; DeepGEMM scale repacking is done lazily per-linear.
        return CompositeWeight._postprocess(self, tensor, device, load_config)


_V4_FP8_WEIGHT_LIST: Dict[str, str] = {
    W.v4_attn_wq_a_w: W.v4_attn_wq_a_s,
    W.v4_attn_wq_b_w: W.v4_attn_wq_b_s,
    W.v4_attn_wkv_w: W.v4_attn_wkv_s,
    W.v4_attn_wo_a_w: W.v4_attn_wo_a_s,
    W.v4_attn_wo_b_w: W.v4_attn_wo_b_s,
    W.v4_indexer_wq_b_w: W.v4_indexer_wq_b_s,
    W.v4_shared_w1_w: W.v4_shared_w1_s,
    W.v4_shared_w2_w: W.v4_shared_w2_s,
    W.v4_shared_w3_w: W.v4_shared_w3_s,
    W.v4_shared_w13_w: W.v4_shared_w13_s,
    W.v4_mtp_e_proj_w: W.v4_mtp_e_proj_s,
    W.v4_mtp_h_proj_w: W.v4_mtp_h_proj_s,
    W.v4_dspark_main_proj_w: W.v4_dspark_main_proj_s,
}
PerBlockFp8Weight.w8a8_weight_list.update(_V4_FP8_WEIGHT_LIST)


class V4PerBlockFp8Weight(_ByteExactPerBlockFp8Mixin, PerBlockFp8Weight):
    """DSv4 FP8 per-block (128x128 e4m3 + ``.scale`` UE8M0) byte-exact weight."""

    V4_W_SUFFIX = ".weight"
    V4_S_SUFFIX = ".scale"
    _WEIGHT_LIST = _V4_FP8_WEIGHT_LIST
    _SCALE_DTYPE = torch.float8_e8m0fnu

    @classmethod
    def support(
        cls, quant_config: QuantizationConfig, src_weight_info: WeightModule
    ) -> bool:
        match quant_config:
            case Fp8BlockWiseQuantConfig() if quant_config.is_quanted():
                return (
                    is_v4_weight(src_weight_info)
                    and src_weight_info.name in _V4_FP8_WEIGHT_LIST
                )
            case _:
                return False

    def _build_ckpt_infos(
        self, src_weight_info: WeightModule
    ) -> tuple[list[CkptWeightInfo], list[CkptWeightInfo]]:
        weight_infos, scale_infos = [], []
        for ckpt in src_weight_info.weights:
            assert ckpt.name.endswith(
                self.V4_W_SUFFIX
            ), f"expected V4 FP8 weight ckpt key to end with '{self.V4_W_SUFFIX}', got {ckpt.name}"
            stem = ckpt.name[: -len(self.V4_W_SUFFIX)]
            weight_infos.append(CkptWeightInfo(stem + self.V4_W_SUFFIX, ckpt.merge_fun))
            scale_infos.append(CkptWeightInfo(stem + self.V4_S_SUFFIX, ckpt.merge_fun))
        return weight_infos, scale_infos
