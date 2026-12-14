"""Shared test helpers, fixtures, and assertion utilities for hy4flash unit tests."""

import dataclasses
import json
import math
import os
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import torch

from rtp_llm.models.hy4flash.weight_keys import Hy4W
from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.paged import (
    _ALL_TAGS,
    HY_KV_TAG,
    SWA_KV_TAG,
    _entry_elems,
    _layer_tags,
)
from rtp_llm.utils.model_weight import W

torch.manual_seed(0)

DEFAULT_MINI_PRIMES = [
    [101, 103, 107, 109, 113, 127, 131, 137],
    [139, 149, 151, 157, 163, 167, 173, 179],
]

_MINI_ARGS_JSON = (
    '{"dim":16,"n_layers":3,"vocab_size":32,"heads":2,"swa_heads":3,'
    '"q_lora_rank":8,"kv_lora_rank":6,"qk_nope":4,"qk_rope":4,"v_head":6,'
    '"sliding_window":4,"mrope_section":[1,1,0],"rope_theta_indexed":10000.0,'
    '"rope_theta_sliding":100.0,"indexer_heads":2,"indexer_head_dim":8,'
    '"indexer_group_topk":3,"indexer_compress_ratio":2,"n_routed_experts":4,'
    '"n_activated_experts":2,"moe_inter_dim":6,"routed_expert_hidden":5,'
    '"dense_inter_dim":12,"hc_mult":2,"engram_n_head_per_ngram":2,'
    '"engram_n_embed_per_ngram":8,"engram_pad_id":2,"engram_lookup_table_size":10,'
    '"engram_fp8_embedding":false,"image_token_id":7,"video_token_id":8,'
    '"layer_types":["indexed_attention","sliding_attention","indexed_attention"],'
    '"mlp_layer_types":["dense","sparse","sparse"]}'
)

_MINI_HY4_CFG_JSON = (
    '{"architectures":["HYV4FlashForConditionalGeneration"],'
    '"model_type":"hy_v4_flash","dtype":"bfloat16","text_config":{'
    '"attention_bias":false,"bos_token_id":120000,'
    '"compressed_indexer_compress_ratio":4,"compressed_indexer_group_topk":512,'
    '"compressed_indexer_head_dim":128,"compressed_indexer_num_attention_heads":16,'
    '"eos_token_id":120025,"engram_fp8_embedding":true,"engram_layer_ids":[2,4],'
    '"engram_max_ngram_size":3,"engram_n_embed_per_ngram":768,'
    '"engram_n_head_per_ngram":8,"engram_pad_id":120002,"engram_seed":0,'
    '"first_k_dense_replace":1,"hc_eps":1e-6,"hc_magnitude":2.0,"hc_mult":4,'
    '"hidden_size":3072,"intermediate_size":13824,"kv_lora_rank":512,'
    '"learnable_sink_init":0.0,"max_position_embeddings":1048576,'
    '"moe_intermediate_size":1536,"moe_router_enable_expert_bias":true,'
    '"moe_router_use_sigmoid":true,"n_routed_experts":512,"n_shared_experts":1,'
    '"norm_topk_prob":true,"num_attention_heads":32,"num_experts_per_tok":16,'
    '"num_key_value_heads":32,"pad_token_id":120002,"q_lora_rank":1024,'
    '"qk_nope_head_dim":192,"qk_rope_head_dim":64,"rms_norm_eps":1e-5,'
    '"rope_parameters":{"sliding_attention":{"mrope_interleaved":true,'
    '"mrope_section":[12,10,10],"rope_theta":10000},"deepseek_sparse_attention":{'
    '"mrope_interleaved":true,"mrope_section":[12,10,10],"rope_theta":10000000}},'
    '"routed_expert_hidden_size":1536,"routed_scaling_factor":3.998,'
    '"sliding_window":512,"swa_num_attention_heads":64,"swa_qk_nope_head_dim":192,'
    '"swa_qk_rope_head_dim":64,"swa_v_head_dim":256,"swiglu_limit":10.0,'
    '"tie_word_embeddings":false,"v_head_dim":256,"vocab_size":120832},'
    '"vision_config":{"hidden_size":1152,"num_hidden_layers":2},'
    '"dfly_num_hidden_layers":5,"dfly_target_kv_layers":[1,2,3,4,5],'
    '"dfly_target_index_layer":[1,2,3,4,5],"dfly_target_index_topk":2048,'
    '"dfly_mask_token_id":120009,"dfly_mtp_fusion":"slot0",'
    '"dfly_enable_hidden_correction":true}'
)


class OracleKVCache:
    """In-memory reference KV cache for unit and oracle attention tests."""

    cp_plan = K_max = None
    supports_direct_paged = supports_split_kv = False
    supports_paged_indexer = sequential_indexer_positions = False

    def __init__(self):
        self.latent: Dict[int, torch.Tensor] = {}
        self.rope: Dict[int, torch.Tensor] = {}
        self.token_keys: Dict[int, torch.Tensor] = {}
        self.indexer_position_ids: Optional[torch.Tensor] = None

    is_sequential_indexer_pos = swa_needs_cur_kv = lambda self, *_: False
    kv_lens = lambda self, *_: None

    def update(self, layer_id, k_latent, k_rope):
        if layer_id in self.latent:
            k_latent = torch.cat([self.latent[layer_id], k_latent], dim=1)
            k_rope = torch.cat([self.rope[layer_id], k_rope], dim=1)
        self.latent[layer_id], self.rope[layer_id] = k_latent, k_rope
        return k_latent, k_rope

    def update_indexer(self, layer_id, token_keys):
        if layer_id in self.token_keys:
            token_keys = torch.cat([self.token_keys[layer_id], token_keys], dim=1)
        self.token_keys[layer_id] = token_keys
        return token_keys

    def kv_len(self, layer_id) -> int:
        return 0 if layer_id not in self.latent else self.latent[layer_id].shape[1]


class _TestRefKVCache(OracleKVCache):
    packed_plan = None

    def kv_lens(self, layer_id: int) -> Optional[int]:
        return self.kv_len(layer_id) if layer_id in self.latent else None


def _mini_args(**kw) -> Hy4Args:
    base = json.loads(_MINI_ARGS_JSON)
    base["engram_head_vocab_sizes"] = {2: [[3, 5], [7, 11]]}
    base.update(kw)
    return Hy4Args(**base)


def _r(*shape, dtype=torch.float32):
    return torch.randn(*shape, dtype=dtype) * 0.5


def _hidden(args, b, s, device, seed=7) -> torch.Tensor:
    torch.manual_seed(seed)
    return (torch.randn(b, s, args.dim, device=device) * 0.5).to(torch.bfloat16)


def _pos_ids(b, s, device) -> torch.Tensor:
    return torch.arange(s, device=device).repeat(b).reshape(b, s)


class TestLayeredKVCache:
    """Duck-typed LayeredKVCache container wrapping real LayerKVCache objects."""

    def __init__(self, groups: List[List[Any]]):
        self._groups = groups
        self.group_tags = list(dict.fromkeys(g.tag for lg in groups for g in lg))

    @property
    def layer_count(self) -> int:
        return len(self._groups)

    def get_layer_cache_groups(self, layer_id: int) -> List[Any]:
        return self._groups[layer_id]


def build_paged_test_cache(args, tokens_per_block=3, num_blocks=8, device="cpu"):
    from rtp_llm.ops.compute_ops import LayerKVCache

    fp8 = bool(args.fp8_kv_cache)
    groups = []
    for lid in range(args.n_layers):
        l_grps = []
        for tag in _layer_tags(args, lid):
            u8 = fp8 and tag in (HY_KV_TAG, SWA_KV_TAG)
            shp = (num_blocks, tokens_per_block * _entry_elems(args, tag))
            pool = torch.zeros(
                shp, dtype=torch.uint8 if u8 else torch.bfloat16, device=device
            )
            l_grps.append(LayerKVCache(pool, tokens_per_block, lid, tag))
        groups.append(l_grps)
    return TestLayeredKVCache(groups)


def build_paged_test_attention_inputs(
    request_token_counts, tokens_per_block=3, device="cpu", first_block=0, tags=None
):
    from rtp_llm.ops.compute_ops import PyAttentionInputs

    needs = [int(math.ceil(c / tokens_per_block)) for c in request_token_counts]
    width = max(needs, default=1)
    inputs: Dict[str, Any] = {}
    for tag in _ALL_TAGS[:3] if tags is None else tags:
        entry, nxt = PyAttentionInputs(), first_block
        tbl = torch.zeros((len(needs), width), dtype=torch.int32, device=device)
        for r_idx, n in enumerate(needs):
            tbl[r_idx, :n] = torch.arange(nxt, nxt + n, dtype=torch.int32)
            nxt += n
        entry.kv_cache_kernel_block_id_device, entry.kv_cache_kernel_block_id = (
            tbl,
            tbl.cpu(),
        )
        inputs[tag] = entry
    return inputs


def _mk_dc(name: str, fields: str, bools: str = ""):
    bs = set(bools.split())
    return dataclasses.make_dataclass(
        name, [(k, Any, False if k in bs else None) for k in fields.split()]
    )


_FakeAttn = _mk_dc(
    "_FakeAttn",
    "kv_cache_kernel_block_id_device kv_cache_kernel_block_id is_prefill "
    "is_target_verify is_cuda_graph is_s_padded input_lengths input_lengths_device "
    "prefix_lengths prefix_lengths_device sequence_lengths "
    "sequence_lengths_plus_1_device cu_seqlens context_parallel_info "
    "combo_position_ids cache_store_inputs",
    "is_prefill is_target_verify is_cuda_graph is_s_padded",
)
_FakeMM = _mk_dc("_FakeMM", "multimodal_features mm_features_locs")
_FakeInputs = _mk_dc(
    "_FakeInputs",
    "input_ids attention_inputs combo_position_ids engram_token_windows "
    "multimodal_inputs input_hiddens cache_store_inputs",
)


def make_kernel_args(**kw) -> Hy4Args:
    """Production MLA/RoPE dimensions (kv_lora=512, rope=64) with compact width."""
    base = json.loads(
        '{"dim":64,"n_layers":2,"vocab_size":64,"q_lora_rank":96,"v_head":96,'
        '"layer_types":["sliding_attention","indexed_attention"],'
        '"mlp_layer_types":["dense","dense"]}'
    )
    base.update(kw)
    return Hy4Args(**base)


def make_dfly_args(n_layers=2, num_speculative_tokens=3, **kw):
    from rtp_llm.models_py.modules.hy4flash.dfly import Hy4DflyArgs

    lt, mt = ["indexed_attention"] * n_layers, ["dense"] * n_layers
    base = dataclasses.asdict(
        _mini_args(n_layers=n_layers, layer_types=lt, mlp_layer_types=mt)
    )
    tl = [5, 9, 13, 17, 21][:n_layers]
    base.update(
        num_speculative_tokens=num_speculative_tokens,
        mask_token_id=7,
        target_kv_layers=list(tl),
        target_index_layers=list(tl),
        target_index_topk=4,
    )
    base.update(kw)
    return Hy4DflyArgs(**base)


def _fp8_quantize_keys(raw: Dict, pairs, rf, rb) -> None:
    for k, sk in pairs:
        od, id_ = raw[k].shape
        raw[k] = rf(od, id_).to(torch.float8_e4m3fn)
        raw[sk] = rb(max(1, od // 128), max(1, id_ // 128))


def make_attn_weights(
    args,
    layer_id=0,
    device="cpu",
    seed=0,
    sink_scale=0.5,
    *,
    scale=0.05,
    kv_scale=None,
    dtype=torch.bfloat16,
    norm_dtype=torch.float32,
) -> Dict:
    if seed is not None:
        torch.manual_seed(seed)
    h, qk = args.heads_for(layer_id), args.qk_nope + args.qk_rope
    kv_sc = scale if kv_scale is None else kv_scale
    r = lambda *s, sc=scale: (torch.randn(*s, device=device) * sc).to(dtype)
    n1 = lambda n: torch.ones(n, device=device, dtype=norm_dtype)
    return {
        Hy4W.hy4_q_a_w: r(args.q_lora_rank, args.dim),
        W.mla_q_a_ln_gamma: n1(args.q_lora_rank),
        args.q_b_key(layer_id): r(h * qk, args.q_lora_rank),
        Hy4W.hy4_kv_a_w: r(args.kv_lora_rank + args.qk_rope, args.dim),
        W.mla_kv_a_ln_gamma: n1(args.kv_lora_rank),
        Hy4W.hy4_kv_kc: r(h * args.qk_nope * args.kv_lora_rank, sc=kv_sc),
        Hy4W.hy4_kv_vc: r(h * args.v_head * args.kv_lora_rank, sc=kv_sc),
        args.gate_key(layer_id): r(h * args.v_head, args.dim),
        args.o_key(layer_id): r(args.dim, h * args.v_head),
        Hy4W.hy4_post_proj_norm: n1(args.dim),
        Hy4W.hy4_attn_sink: torch.randn(h, device=device, dtype=torch.float32)
        * sink_scale,
    }


def make_indexer_weights(
    args,
    device="cpu",
    seed=11,
    *,
    scale=0.05,
    ape_scale=None,
    dtype=torch.bfloat16,
    token_norm_dtype=torch.float32,
) -> Dict:
    if seed is not None:
        torch.manual_seed(seed)
    ih, hd = args.indexer_heads, args.indexer_head_dim
    rf = lambda *s: torch.randn(*s, device=device) * scale
    asc = scale if ape_scale is None else ape_scale
    return {
        Hy4W.hy4_indexer_wq: rf(ih * hd, args.q_lora_rank).to(dtype),
        Hy4W.hy4_indexer_head_w: rf(ih, args.dim).to(dtype),
        Hy4W.hy4_indexer_wk: rf(hd, args.dim).to(dtype),
        Hy4W.hy4_indexer_token_norm: torch.ones(
            hd, device=device, dtype=token_norm_dtype
        ),
        Hy4W.hy4_indexer_kv_proj: rf(hd, hd),
        Hy4W.hy4_indexer_kgate: rf(hd, hd),
        Hy4W.hy4_indexer_key_norm: torch.ones(hd, device=device),
        Hy4W.hy4_indexer_ape: torch.randn(
            args.indexer_compress_ratio, hd, device=device
        )
        * asc,
    }


def make_dfly_layer_weights(
    args, layer_id, device="cpu", *, scale=0.5, sink_scale=None, dtype=torch.float32
) -> Dict:
    d, inter = args.dim, args.dense_inter_dim
    r = lambda *s: (torch.randn(*s, device=device) * scale).to(dtype)
    ssc = scale if sink_scale is None else sink_scale
    out = make_attn_weights(args, layer_id, device, None, ssc, scale=scale, dtype=dtype)
    o = lambda: torch.ones(d, device=device)
    for k, v in (
        (W.pre_ln_gamma, o()),
        (W.post_ln_gamma, o()),
        (Hy4W.hy4_dense_w1, r(inter, d)),
        (Hy4W.hy4_dense_w2, r(d, inter)),
        (Hy4W.hy4_dense_w3, r(inter, d)),
    ):
        out[k] = v
    return out


def make_dfly_global_weights(
    args,
    vocab=32,
    device="cpu",
    *,
    scale=0.5,
    embed_scale=None,
    dtype=torch.float32,
    corr_inter=None,
    fp32_gate=False,
) -> Dict:
    from rtp_llm.models_py.modules.hy4flash.dfly import DflyW as DW

    d, ci = args.dim, args.dim if corr_inter is None else corr_inter
    rf = lambda *s, sc=scale: (torch.randn(*s, device=device) * sc).to(torch.float32)
    r = lambda *s, sc=scale: rf(*s, sc=sc).to(dtype)
    rg = rf if fp32_gate else r
    esc = scale if embed_scale is None else embed_scale
    out = {
        k: torch.ones(d, device=device)
        for k in (
            W.final_ln_gamma,
            DW.FUSION_ENORM,
            DW.FUSION_HNORM,
            DW.CORR_HIDDEN_NORM,
            DW.CORR_EMBED_NORM,
        )
    }
    out[W.embedding] = r(vocab, d, sc=esc)
    out[DW.FUSION_EH_PROJ], out[DW.FUSION_GATE] = r(d, 2 * d), rg(d)
    out[DW.CORR_GATE_PROJ], out[DW.CORR_UP_PROJ] = r(ci, 2 * d), r(ci, 2 * d)
    out[DW.CORR_DOWN_PROJ], out[DW.CONF_WEIGHT], out[DW.CONF_BIAS] = (
        r(d, ci),
        r(1, d),
        rg(1),
    )
    return out


def make_engram_args(**kw) -> Hy4Args:
    base = json.loads(
        '{"dim":32,"hc_mult":2,"engram_n_head_per_ngram":2,'
        '"engram_n_embed_per_ngram":8,"engram_pad_id":2,"engram_lookup_table_size":10}'
    )
    base["engram_head_vocab_sizes"] = {2: [[3, 5], [7, 11]]}
    base.update(kw)
    return Hy4Args(**base)


def make_engram_weights(args, device="cpu", seed=3) -> Dict:
    n, c = args.hc_mult, args.dim
    hd = args.engram_n_embed_per_ngram // args.engram_n_head_per_ngram
    m = args.engram_max_ngram - 1
    flat, nh = m * args.engram_n_embed_per_ngram, m * args.engram_n_head_per_ngram
    torch.manual_seed(seed)
    r = lambda *s: (torch.randn(*s) * 0.5).to(device)
    o = lambda k: torch.ones(k, device=device)
    return {
        "value_proj_w": r(c, flat),
        "value_proj_b": r(c),
        "key_projs": [r(c, flat) for _ in range(n)],
        "key_biases": [r(c) for _ in range(n)],
        "norm_key": [o(c) for _ in range(n)],
        "norm_query": [o(c) for _ in range(n)],
        "head_norms": [o(hd) for _ in range(nh)],
        "pre_gamma": o(c),
        "per_hc_scales": [r(c) for _ in range(n)],
    }


def banked_reducer(bank: list):
    return lambda t: (bank.append(t), t)[1]


def replay_reducer(bank: list):
    return lambda t: t + bank.pop(0)


def sum_banked_reducer(bank: list):
    def reducer(t):
        while bank:
            t = t + bank.pop(0)
        return t

    return reducer


def make_fake_model_weights(
    args,
    quant_fp8=True,
    device="cpu",
    *,
    fp8_attn=True,
    scale=0.5,
    embed_scale=None,
    sink_scale=None,
):
    from rtp_llm.model_loader.model_weight_info import ModelWeights

    d, n = args.dim, args.hc_mult
    rf = lambda *s, sc=scale: (torch.randn(*s, dtype=torch.float32) * sc).to(device)
    rb = lambda *s, sc=scale: rf(*s, sc=sc).to(torch.bfloat16)
    o = lambda: torch.ones(d, device=device)
    esc = scale if embed_scale is None else embed_scale
    ssc = scale if sink_scale is None else sink_scale
    mw = ModelWeights(args.n_layers, device, torch.bfloat16)
    g = mw.global_weights
    g[W.embedding], g[W.final_ln_gamma] = rb(args.vocab_size, d, sc=esc), o()
    g[Hy4W.hy4_hc_head_fn], g[Hy4W.hy4_hc_head_base], g[Hy4W.hy4_hc_head_scale] = (
        rf(n, n * d),
        rf(n),
        rf(1),
    )
    sk_map = (
        {
            Hy4W.hy4_q_b_w: Hy4W.hy4_q_b_s,
            Hy4W.hy4_o_w: Hy4W.hy4_o_s,
            Hy4W.hy4_gate_w: Hy4W.hy4_gate_s,
        }
        if fp8_attn
        else {}
    )
    hc_ks = (
        (Hy4W.hy4_hc_attn_fn, Hy4W.hy4_hc_attn_base, Hy4W.hy4_hc_attn_scale),
        (Hy4W.hy4_hc_ffn_fn, Hy4W.hy4_hc_ffn_base, Hy4W.hy4_hc_ffn_scale),
    )
    for lid in range(args.n_layers):
        raw = mw.weights[lid]
        raw.update(make_attn_weights(args, lid, device, None, ssc, scale=scale))
        raw[W.pre_ln_gamma], raw[W.post_ln_gamma] = o(), o()
        for k_fn, k_base, k_sc in hc_ks:
            raw[k_fn], raw[k_base], raw[k_sc] = rf(2 * n, n * d), rf(2 * n), rf(2)
        if quant_fp8 and lid != 0:
            aks = (args.q_b_key(lid), args.gate_key(lid), args.o_key(lid))
            _fp8_quantize_keys(
                raw, [(k, sk_map[k]) for k in aks if k in sk_map], rf, rb
            )
        if args.is_indexed(lid):
            raw.update(make_indexer_weights(args, device, None, scale=scale))
        if args.is_sparse_mlp(lid):
            e, mi, reh = (
                args.n_routed_experts,
                args.moe_inter_dim,
                args.routed_expert_hidden,
            )
            dt = torch.float8_e4m3fn if quant_fp8 else torch.bfloat16
            raw[W.moe_gate], raw[W.e_score_correction_b] = rb(e, d), rf(e)
            raw[Hy4W.hy4_moe_gate_up_w] = rf(e, 2 * mi, reh).to(dt)
            raw[Hy4W.hy4_moe_down_w] = rf(e, reh, mi).to(dt)
            if quant_fp8:
                raw[Hy4W.hy4_moe_gate_up_s], raw[Hy4W.hy4_moe_down_s] = rb(e, 1, 1), rb(
                    e, 1, 1
                )
            raw[Hy4W.hy4_routed_expert_down_w], raw[Hy4W.hy4_routed_expert_up_w] = rb(
                reh, d
            ), rb(d, reh)
            (
                raw[Hy4W.hy4_shared_w1],
                raw[Hy4W.hy4_shared_w2],
                raw[Hy4W.hy4_shared_w3],
            ) = (
                rb(mi, d),
                rb(d, mi),
                rb(mi, d),
            )
            raw[Hy4W.hy4_moe_norm] = o()
        else:
            inter = args.dense_inter_dim
            raw[Hy4W.hy4_dense_w1], raw[Hy4W.hy4_dense_w2], raw[Hy4W.hy4_dense_w3] = (
                rb(inter, d),
                rb(d, inter),
                rb(inter, d),
            )
            raw[Hy4W.hy4_post_fc2_norm] = o()
    return mw


def make_bf16_model_weights(args, device="cpu"):
    kw = dict(
        quant_fp8=False, fp8_attn=False, scale=0.05, embed_scale=0.2, sink_scale=0.1
    )
    return make_fake_model_weights(args, device=device, **kw)


def clone_model_weights(src):
    from rtp_llm.model_loader.model_weight_info import ModelWeights

    dst = ModelWeights(len(src.weights), src.device, src._dtype)
    dst.global_weights, dst.weights = dict(src.global_weights), [
        dict(w) for w in src.weights
    ]
    return dst


def make_fake_dfly_model_weights(
    args, device="cpu", *, quant_fp8=True, scale=0.5, corr_inter=64
):
    from rtp_llm.model_loader.model_weight_info import ModelWeights

    rf = lambda *s: (torch.randn(*s, dtype=torch.float32) * scale).to(device)
    rb = lambda *s: rf(*s).to(torch.bfloat16)
    mw = ModelWeights(args.n_layers, device, torch.bfloat16)
    gkw = dict(scale=scale, dtype=torch.bfloat16, corr_inter=corr_inter, fp32_gate=True)
    mw.global_weights.update(
        make_dfly_global_weights(args, args.vocab_size, device, **gkw)
    )
    mw.global_weights[W.lm_head] = rb(args.vocab_size, args.dim)
    for lid in range(args.n_layers):
        raw = mw.weights[lid]
        raw.update(
            make_dfly_layer_weights(
                args, lid, device, scale=scale, dtype=torch.bfloat16
            )
        )
        if quant_fp8:
            pairs = (
                (args.q_b_key(lid), Hy4W.hy4_q_b_s),
                (args.gate_key(lid), Hy4W.hy4_gate_s),
                (args.o_key(lid), Hy4W.hy4_o_s),
                (Hy4W.hy4_dense_w1, Hy4W.hy4_dfly_dense_s1),
                (Hy4W.hy4_dense_w2, Hy4W.hy4_dfly_dense_s2),
                (Hy4W.hy4_dense_w3, Hy4W.hy4_dfly_dense_s3),
            )
            _fp8_quantize_keys(raw, pairs, rf, rb)
    return mw


def _map_fields(src: Dict[str, Any], spec: str) -> Dict[str, Any]:
    return {p.split("=")[0]: src[p.split("=")[-1]] for p in spec.split()}


def make_fake_model_config(args, ckpt_path="/nonexistent", max_seq_len=512):
    from rtp_llm.ops import KvCacheDataType

    a = dataclasses.asdict(args)
    rp = lambda th: {"mrope_section": args.mrope_section, "rope_theta": th}
    text = _map_fields(
        a,
        "layer_types mlp_layer_types swa_num_attention_heads=swa_heads sliding_window "
        "compressed_indexer_num_attention_heads=indexer_heads "
        "compressed_indexer_head_dim=indexer_head_dim "
        "compressed_indexer_group_topk=indexer_group_topk "
        "compressed_indexer_compress_ratio=indexer_compress_ratio index_topk "
        "routed_expert_hidden_size=routed_expert_hidden swiglu_limit "
        "intermediate_size=dense_inter_dim engram_max_ngram_size=engram_max_ngram "
        "engram_n_head_per_ngram engram_n_embed_per_ngram engram_pad_id "
        "engram_lookup_table_size engram_fp8_embedding engram_seed",
    )
    text["rope_parameters"] = {
        "sliding_attention": rp(args.rope_theta_sliding),
        "deepseek_sparse_attention": rp(args.rope_theta_indexed),
    }
    text["engram_layer_ids"] = [layer + 1 for layer in args.engram_layer_ids]
    text["engram_layer_head_vocab_sizes"] = {
        str(k): v for k, v in args.engram_head_vocab_sizes.items()
    }
    kv_dt = KvCacheDataType.FP8 if bool(args.fp8_kv_cache) else KvCacheDataType.BASE
    attn_cfg = SimpleNamespace(
        kv_cache_dtype=kv_dt,
        **_map_fields(
            a,
            "head_num=heads kv_head_num=heads nope_head_dim=qk_nope "
            "rope_head_dim=qk_rope v_head_dim=v_head q_lora_rank kv_lora_rank",
        ),
    )
    return SimpleNamespace(
        capture_aux_hidden_layer_ids=(),
        attn_config=attn_cfg,
        hy4_config=text,
        ckpt_path=ckpt_path,
        max_seq_len=max_seq_len,
        mm_model_config=None,
        gen_num_per_cycle=0,
        is_mtp=False,
        **_map_fields(
            a,
            "hidden_size=dim num_layers=n_layers vocab_size layernorm_eps=norm_eps "
            "expert_num=n_routed_experts moe_k=n_activated_experts "
            "moe_inter_size=moe_inter_dim n_shared_experts "
            "routed_scaling_factor=route_scale hc_mult hc_eps",
        ),
    )


def make_fake_dfly_model_config(
    d_args,
    *,
    target_kv_layers=None,
    target_index_layers=None,
    target_index_topk=8,
    max_seq_len=512,
):
    cfg = make_fake_model_config(d_args, max_seq_len=max_seq_len)
    cfg.num_layers, cfg.moe_layer_index, cfg.is_mtp = d_args.n_layers, [], True
    cfg.gen_num_per_cycle = d_args.num_speculative_tokens
    kv_ls = list(
        d_args.target_kv_layers if target_kv_layers is None else target_kv_layers
    )
    ix_ls = list(
        d_args.target_index_layers
        if target_index_layers is None
        else target_index_layers
    )
    cfg.hy4_config.update(
        _map_fields(
            dataclasses.asdict(d_args),
            "num_hidden_layers=n_layers dfly_num_hidden_layers=n_layers "
            "dfly_mask_token_id=mask_token_id dfly_mtp_fusion=mtp_fusion_mode "
            "dfly_enable_hidden_correction=enable_hidden_correction",
        ),
        dfly_target_kv_layers=kv_ls,
        dfly_target_index_layer=ix_ls,
        dfly_target_index_topk=target_index_topk,
    )
    return cfg


def write_fake_engram_ckpt(
    tmpdir,
    args,
    layer_one_based=2,
    *,
    lookup_vocab=False,
    weight_scale=1.0,
    bias_scale=1.0,
    hc_scale_ones=False,
) -> str:
    from safetensors.torch import save_file

    pfx = f"model.layers.{layer_one_based - 1}.engram_layer."
    flat = (args.engram_max_ngram - 1) * args.engram_n_embed_per_ngram
    hd = args.engram_n_embed_per_ngram // args.engram_n_head_per_ngram
    primes = [p for ord_ in args.engram_head_vocab_sizes[layer_one_based] for p in ord_]
    off = 1.0 if hc_scale_ones else 0.0
    bf = lambda *s, sc=weight_scale, o=0.0: (_r(*s) * sc + o).to(torch.bfloat16)
    n_lut = args.vocab_size if lookup_vocab else 10
    tensors = {
        f"{pfx}value_proj.weight": bf(args.dim, flat),
        f"{pfx}value_proj.bias": bf(args.dim, sc=bias_scale),
        f"{pfx}multi_head_embedding.embedding.weight": bf(sum(primes), hd),
        f"{pfx}lookup_table": torch.arange(n_lut, dtype=torch.int32),
        f"{pfx}unified_pre_gamma": bf(args.dim, o=off),
    }
    for c in range(args.hc_mult):
        tensors[f"{pfx}key_projs.{c}.weight"] = bf(args.dim, flat)
        tensors[f"{pfx}key_projs.{c}.bias"] = bf(args.dim, sc=bias_scale)
        tensors[f"{pfx}norm_key.{c}.weight"] = torch.ones(args.dim)
        tensors[f"{pfx}norm_query.{c}.weight"] = torch.ones(args.dim)
        tensors[f"{pfx}unified_per_hc_scales.{c}"] = bf(args.dim, o=off)
    for h in range(len(primes)):
        tensors[f"{pfx}lookup_per_head_norms.{h}.weight"] = torch.ones(hd)
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, os.path.join(tmpdir, shard))
    with open(os.path.join(tmpdir, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {k: shard for k in tensors}}, f)
    return os.path.join(tmpdir, shard)


def make_engram_windows(full_ids, start, length) -> torch.Tensor:
    ids = full_ids.reshape(-1).cpu()
    win = torch.full((length, 4), -1, dtype=torch.int32)
    for i in range(length):
        for lag in range(min(4, start + i + 1)):
            win[i, lag] = int(ids[start + i - lag].item())
    return win


def make_mini_hy4_config_dict(num_layers=6) -> dict:
    lmap = {"d": "deepseek_sparse_attention", "s": "sliding_attention"}
    cfg = json.loads(_MINI_HY4_CFG_JSON)
    tc = cfg["text_config"]
    tc["num_hidden_layers"] = num_layers
    tc["layer_types"] = [lmap[c] for c in "dssdsd"[:num_layers]]
    tc["mlp_layer_types"] = ["dense"] + ["sparse"] * (num_layers - 1)
    tc["engram_layer_head_vocab_sizes"] = {
        "2": DEFAULT_MINI_PRIMES,
        "4": DEFAULT_MINI_PRIMES,
    }
    return cfg


def write_config_json(tmpdir, config) -> str:
    path = os.path.join(tmpdir, "config.json")
    with open(path, "w") as f:
        f.write(json.dumps(config))
    return path


def max_abs_diff(a, b) -> float:
    return (a.float() - b.float()).abs().max().item()


def assert_bf16_ulp_bounded(
    test,
    got,
    ref,
    *,
    factor=2**-6,
    msg="drift exceeds one bf16 ulp — not the documented reduction-order relaxation",
) -> None:
    mism = got != ref
    if mism.any():
        rel = (got.float() - ref.float()).abs()[mism] / ref.float().abs()[
            mism
        ].clamp_min(1e-6)
        test.assertLess(rel.max().item(), factor, msg)


def capture_cuda_graph(capture_fn, *, warmup_fn=None):
    if warmup_fn is not None:
        warmup_fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = capture_fn()
    return graph, out


def make_fp8_kv_pool_and_deq(device, total_slots, kv_lora=512, rope_d=64, scale=0.15):
    from rtp_llm.models_py.modules.hy4flash import paged_kernels

    lat = (torch.randn(total_slots, kv_lora, device=device) * scale).to(torch.bfloat16)
    rp = (torch.randn(total_slots, rope_d, device=device) * scale).to(torch.bfloat16)
    kv_bf_raw = torch.cat([lat, rp], dim=-1).view(total_slots, 1, -1).contiguous()
    kv_fp8_u8 = paged_kernels.pack_mla_kv_fp8(lat, rp).view(total_slots, 1, 656)
    flat_u8 = kv_fp8_u8.view(-1, 656)
    sc = flat_u8.view(torch.float32)[:, 128:132].repeat_interleave(128, dim=1)
    lat_deq = (flat_u8[:, :512].view(torch.float8_e4m3fn).float() * sc).to(
        torch.bfloat16
    )
    kv_bf_deq = (
        torch.cat([lat_deq, flat_u8.view(torch.bfloat16)[:, 264:328]], dim=-1)
        .view(total_slots, 1, 576)
        .contiguous()
    )
    return kv_fp8_u8, kv_bf_deq, kv_bf_raw


_MLA_SETUP_JSON = (
    '{"dim":128,"n_layers":1,"heads":32,"q_lora_rank":256,"v_head":256,'
    '"mlp_layer_types":["dense"],"indexer_heads":8,"indexer_group_topk":64}'
)


def make_mla_layer_setup(
    device,
    *,
    layer_type="sliding_attention",
    with_indexer=False,
    num_blocks=24,
    tpb=64,
    lw=None,
    **kw,
):
    from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla
    from rtp_llm.models_py.modules.hy4flash.indexer import Hy4CompressedIndexer
    from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope

    cfg = {
        **json.loads(_MLA_SETUP_JSON),
        "mrope_section": (12, 10, 10),
        "layer_types": [layer_type],
        **kw,
    }
    if "swa_heads" not in cfg or cfg["swa_heads"] is None:
        cfg["swa_heads"] = cfg["heads"]
    args = make_kernel_args(**cfg)
    rope = Hy4Rope(args)
    if lw is None:
        lw = make_attn_weights(
            args, 0, device, None, 0.4, kv_scale=0.03, norm_dtype=torch.bfloat16
        )
        if with_indexer:
            lw.update(
                make_indexer_weights(
                    args, device, None, token_norm_dtype=torch.bfloat16
                )
            )
    indexer = Hy4CompressedIndexer(args, lw, rope) if with_indexer else None
    mod = Hy4GatedMla(args, lw, 0, rope, indexer=indexer)
    kv = build_paged_test_cache(args, tpb, num_blocks, str(device))
    return args, lw, rope, indexer, mod, kv
