"""Hy4-flash module arguments parsed from ModelConfig + hy4_config."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from rtp_llm.models.hy4flash.weight_keys import Hy4W


def _opt(d: dict, key: str, default=None):
    return d[key] if key in d else default


def _layer_type(layer_types: List[str], layer_idx: int) -> str:
    name = str(layer_types[layer_idx])
    if name in ("indexed_attention", "deepseek_sparse_attention", "full"):
        return "indexed_attention"
    if name in ("sliding_attention", "sliding"):
        return "sliding_attention"
    raise ValueError(f"hy_v4_flash: unknown layer_types[{layer_idx}] = {name!r}")


def _resolve_kv_mode(model_config) -> str:
    try:
        from rtp_llm.models.hy4flash.kv_cache import resolve_hy4_kv_cache_mode

        return resolve_hy4_kv_cache_mode(model_config)
    except Exception:
        try:
            from rtp_llm.ops import KvCacheDataType

            return (
                "fp8"
                if model_config.attn_config.kv_cache_dtype == KvCacheDataType.FP8
                else "bf16"
            )
        except AttributeError:
            return "bf16"


def _resolve_fp8_kv_cache(model_config) -> bool:
    return _resolve_kv_mode(model_config) == "fp8"


def _resolve_nvfp4_kv_cache(model_config) -> bool:
    return _resolve_kv_mode(model_config) == "nvfp4"


@dataclass
class Hy4Args:
    dim: int = 3072
    n_layers: int = 42
    vocab_size: int = 120832
    norm_eps: float = 1e-5
    heads: int = 32
    swa_heads: int = 64
    q_lora_rank: int = 1024
    kv_lora_rank: int = 512
    qk_nope: int = 192
    qk_rope: int = 64
    v_head: int = 256
    sliding_window: int = 512
    mrope_section: List[int] = field(default_factory=lambda: [12, 10, 10])
    rope_theta_indexed: float = 1e7
    rope_theta_sliding: float = 1e4
    use_compressed_indexer: bool = True
    indexer_heads: int = 16
    indexer_head_dim: int = 128
    indexer_group_topk: int = 512
    indexer_compress_ratio: int = 4
    index_topk: int = 2048
    sandwich_norm: bool = True
    n_routed_experts: int = 512
    n_activated_experts: int = 16
    n_shared_experts: int = 1
    moe_inter_dim: int = 1536
    routed_expert_hidden: int = 1536
    route_scale: float = 3.998
    swiglu_limit: float = 10.0
    dense_inter_dim: int = 13824
    masked_max_token_num: int = 256
    fused_moe_executor: bool = True
    fused_moe_cuda_graph: bool = False
    anchor_shard_elems: int = 0
    hc_mult: int = 4
    hc_eps: float = 1e-6
    hc_magnitude: float = 2.0
    engram_layer_ids: List[int] = field(default_factory=list)
    engram_max_ngram: int = 3
    engram_n_head_per_ngram: int = 8
    engram_n_embed_per_ngram: int = 768
    engram_head_vocab_sizes: Dict[int, List[List[int]]] = field(default_factory=dict)
    engram_pad_id: int = 120002
    engram_lookup_table_size: int = 120818
    engram_fp8_embedding: bool = True
    engram_seed: int = 0
    engram_prefetch_lookahead: int = 6
    engram_prefetch_max_ctas: Optional[int] = 8
    fp8_kv_cache: bool = False
    nvfp4_kv_cache: bool = False
    dfly_target_index_layers: Tuple[int, ...] = ()
    dfly_target_index_topk: int = 2048
    layer_types: List[str] = field(default_factory=list)
    indexer_types: List[str] = field(default_factory=list)
    mlp_layer_types: List[str] = field(default_factory=list)
    image_token_id: int = 120120
    video_token_id: int = 120124
    tp_size: int = 1
    tp_rank: int = 0
    ep_size: int = 1
    ep_rank: int = 0
    dp_size: int = 1
    dp_rank: int = 0
    cp_enabled: bool = False
    cp_size: int = 1
    cp_rank: int = 0

    @property
    def is_dfly_args(self) -> bool:
        return False

    def is_indexed(self, layer_id: int) -> bool:
        return self.layer_types[layer_id] == "indexed_attention"

    def has_own_indexer(self, layer_id: int) -> bool:
        if not self.is_indexed(layer_id):
            return False
        return (
            not self.indexer_types
            or layer_id >= len(self.indexer_types)
            or str(self.indexer_types[layer_id]) == "full"
        )

    def is_shared_indexer(self, layer_id: int) -> bool:
        return self.is_indexed(layer_id) and not self.has_own_indexer(layer_id)

    def heads_for(self, layer_id: int) -> int:
        full = self.heads if self.is_indexed(layer_id) else self.swa_heads
        if full % self.tp_size != 0:
            raise ValueError(
                f"HY4_MODULE_TP_HEADS: layer {layer_id} "
                f"({self.layer_types[layer_id]}) has {full} heads, not "
                f"divisible by tp_size={self.tp_size}"
            )
        return full // self.tp_size

    def is_sparse_mlp(self, layer_id: int) -> bool:
        return self.mlp_layer_types[layer_id] == "sparse"

    def has_engram(self, layer_id: int) -> bool:
        return layer_id in self.engram_layer_ids

    @property
    def candidate_topk(self) -> int:
        return (
            self.indexer_group_topk * self.indexer_compress_ratio
            if self.use_compressed_indexer
            else self.index_topk
        )

    def engram_head_vocab_flat(self, layer_id: int) -> List[int]:
        return [
            p for order in self.engram_head_vocab_sizes[layer_id + 1] for p in order
        ]

    def q_b_key(self, layer_id: int):
        return Hy4W.hy4_q_b_w

    def gate_key(self, layer_id: int):
        return Hy4W.hy4_gate_w

    def o_key(self, layer_id: int):
        return Hy4W.hy4_o_w

    @classmethod
    def from_model_config(cls, model_config) -> "Hy4Args":
        text = dict(model_config.hy4_config or {})
        attn = model_config.attn_config
        n_layers = int(model_config.num_layers)

        def _t(key: str, default=None):
            return _opt(text, key, default)

        raw_lt = _t("layer_types") or ["sliding_attention"] * n_layers
        layer_types = [_layer_type(raw_lt, idx) for idx in range(n_layers)]
        raw_it = _t("indexer_types")
        indexer_types = (
            [str(raw_it[i]) if i < len(raw_it) else "full" for i in range(n_layers)]
            if raw_it
            else ["full"] * n_layers
        )
        mlp_types = list(
            (_t("mlp_layer_types") or (["dense"] + ["sparse"] * max(n_layers - 1, 0)))[
                :n_layers
            ]
        )
        rp = _t("rope_parameters") or {}
        indexed_rope = (
            _opt(rp, "deepseek_sparse_attention") or _opt(rp, "indexed_attention") or rp
        )
        sliding_rope = _opt(rp, "sliding_attention") or rp
        use_compressed = (
            bool(text["use_compressed_indexer"])
            if "use_compressed_indexer" in text
            else any(
                k in text
                for k in (
                    "compressed_indexer_compress_ratio",
                    "compressed_indexer_group_topk",
                    "compressed_indexer_num_attention_heads",
                    "compressed_indexer_head_dim",
                )
            )
        )
        sandwich_norm = (
            bool(text["sandwich_norm"])
            if "sandwich_norm" in text
            else (str(_t("model_type") or "") == "hy_v4_flash" or use_compressed)
        )
        if use_compressed:
            idx_h = int(_t("compressed_indexer_num_attention_heads", 16))
            idx_d = int(_t("compressed_indexer_head_dim", 128))
            idx_gk = int(_t("compressed_indexer_group_topk", 512))
            idx_cr = int(_t("compressed_indexer_compress_ratio", 4))
            idx_tk = idx_gk * idx_cr
        else:
            idx_h = int(_t("index_n_heads", 32))
            idx_d = int(_t("index_head_dim", 128))
            idx_tk = idx_gk = int(_t("index_topk", 2048))
            idx_cr = 1
        engram_ids = [
            i
            for i in (int(x) - 1 for x in (_t("engram_layer_ids") or []))
            if 0 <= i < n_layers
        ]
        mm_cfg = model_config.mm_model_config
        default_img_tok = (
            mm_cfg.mm_sep_tokens[0][0]
            if (mm_cfg is not None and mm_cfg.mm_sep_tokens and mm_cfg.mm_sep_tokens[0])
            else 120120
        )
        kv_mode = _resolve_kv_mode(model_config)
        return cls(
            dim=int(model_config.hidden_size),
            n_layers=n_layers,
            vocab_size=int(model_config.vocab_size),
            norm_eps=float(model_config.layernorm_eps),
            heads=int(attn.head_num),
            swa_heads=int(_t("swa_num_attention_heads", 0)) or int(attn.head_num),
            q_lora_rank=int(attn.q_lora_rank),
            kv_lora_rank=int(attn.kv_lora_rank),
            qk_nope=int(attn.nope_head_dim),
            qk_rope=int(attn.rope_head_dim),
            v_head=int(attn.v_head_dim),
            sliding_window=int(_t("sliding_window", 0)),
            mrope_section=list(
                _opt(indexed_rope, "mrope_section")
                or _opt(sliding_rope, "mrope_section")
                or [12, 10, 10]
            ),
            rope_theta_indexed=float(_opt(indexed_rope, "rope_theta", 1e7)),
            rope_theta_sliding=float(_opt(sliding_rope, "rope_theta", 1e4)),
            use_compressed_indexer=use_compressed,
            indexer_heads=idx_h,
            indexer_head_dim=idx_d,
            indexer_group_topk=idx_gk,
            indexer_compress_ratio=idx_cr,
            index_topk=idx_tk,
            sandwich_norm=sandwich_norm,
            n_routed_experts=int(model_config.expert_num),
            n_activated_experts=int(model_config.moe_k),
            n_shared_experts=int(model_config.n_shared_experts),
            moe_inter_dim=int(model_config.moe_inter_size),
            routed_expert_hidden=int(_t("routed_expert_hidden_size") or 0),
            route_scale=float(model_config.routed_scaling_factor),
            swiglu_limit=float(_t("swiglu_limit", 10.0)),
            dense_inter_dim=int(_t("intermediate_size", 13824)),
            hc_mult=int(model_config.hc_mult),
            hc_eps=float(model_config.hc_eps),
            hc_magnitude=float(_t("hc_magnitude", 2.0)),
            engram_layer_ids=engram_ids,
            engram_max_ngram=int(_t("engram_max_ngram_size", 3)),
            engram_n_head_per_ngram=int(_t("engram_n_head_per_ngram", 8)),
            engram_n_embed_per_ngram=int(_t("engram_n_embed_per_ngram", 768)),
            engram_head_vocab_sizes={
                int(lid): sizes
                for lid, sizes in (_t("engram_layer_head_vocab_sizes") or {}).items()
            },
            engram_pad_id=int(_t("engram_pad_id", 120002)),
            engram_lookup_table_size=int(_t("engram_lookup_table_size", 120818)),
            engram_fp8_embedding=bool(_t("engram_fp8_embedding", True)),
            engram_seed=int(_t("engram_seed", 0)),
            fp8_kv_cache=kv_mode == "fp8",
            nvfp4_kv_cache=kv_mode == "nvfp4",
            dfly_target_index_layers=tuple(
                sorted({int(x) for x in (_t("dfly_target_index_layer") or ())})
            ),
            dfly_target_index_topk=int(_t("dfly_target_index_topk") or 2048),
            layer_types=layer_types,
            indexer_types=indexer_types,
            mlp_layer_types=mlp_types,
            image_token_id=int(_t("image_token_id", default_img_tok)),
            video_token_id=int(_t("video_token_id", 120124)),
        )
