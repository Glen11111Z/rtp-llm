"""4xSM103 multi-GPU precision test for K3.1 Ulysses Head-Sharded CP Draft.

Verifies numerical parity (max_abs, mean_abs, rel_l2, cosine similarity),
Page-RR KV cache equivalence, Zigzag padding zeroing, sharded W.embedding
AG(ids)+A2A, and rank-local per-request last-hidden handoff between:
  - Baseline Non-CP Draft (24h sharded g_proj/q_b/kv_b/o_proj on TP4)
  - Option 2 Ulysses CP Draft (replicated 96h g_proj/o_proj, 24h sharded
    q_b/kv_b, sharded W.embedding via AG(ids)+A2A, rank-local last-hidden)
across both BF16 (FlashMLA) and FP8 (FlashInfer SM103) KV cache / prefill
modes, covering cold prefill, multi-rank prefix reuse, unaligned 4-request
heterogeneous batches, extreme short-length edge cases, and non-CP fallback.
"""

from __future__ import annotations

import socket
import unittest
from dataclasses import dataclass
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rtp_llm.models_py.distributed.collective_torch import (
    Group,
    all_gather,
    destroy_distributed_environment,
    init_distributed_environment,
)
from rtp_llm.models_py.model_desc.kimi_k3 import KimiK3Model
from rtp_llm.models_py.model_desc.kimi_k3_mtp import KimiK3MtpModel
from rtp_llm.models_py.modules import RMSNorm
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.mla_page_rr_cache_gather import (
    MlaPageRRCacheGather,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.f16_linear import CudaF16Linear
from rtp_llm.models_py.modules.hybrid.query_layout import QueryLayout
from rtp_llm.models_py.modules.kimi_k3.attention import KimiK3MLA
from rtp_llm.models_py.modules.kimi_k3.mla import KimiK3MlaImpl
from rtp_llm.ops import (
    AttentionConfigs,
    CPRotateMethod,
    FMHAConfig,
    KvCacheDataType,
    NcclCommConfig,
    ParallelismConfig,
    RoleType,
)
from rtp_llm.ops.compute_ops import LayerKVCache, concat_and_cache_mla
from rtp_llm.utils.model_weight import W

WORLD = 4
HEADS = 96
LOCAL_HEADS = HEADS // WORLD
HIDDEN = 512
VOCAB = 1024
Q_RANK = 1536
KV_RANK = 512
NOPE = 128
ROPE = 64
V_DIM = 128
PHYSICAL_PAGE = 256
KERNEL_PAGE = 128
MAX_KERNEL_PAGES_PER_REQ = 8


@dataclass(eq=False)
class _PrefillAttentionInputs:
    input_lengths: torch.Tensor
    input_lengths_device: torch.Tensor
    prefix_lengths: torch.Tensor
    prefix_lengths_device: torch.Tensor
    cu_seqlens: torch.Tensor
    cu_seqlens_device: torch.Tensor
    kv_cache_kernel_block_id_device: torch.Tensor
    padding_offset: torch.Tensor | None = None
    context_parallel_info: object = None
    valid_token_mask: torch.Tensor | None = None
    is_prefill: bool = True
    is_target_verify: bool = False
    is_draft_extend: bool = False
    is_cuda_graph: bool = False
    is_warmup: bool = False
    cache_store_inputs: object = None
    cache_store_writer: object = None


def _parallelism(rank: int, *, cp_enabled: bool) -> ParallelismConfig:
    config = ParallelismConfig()
    config.world_size = config.local_world_size = config.tp_size = WORLD
    config.world_rank = config.local_rank = config.tp_rank = rank
    config.dp_size = 1
    config.ep_size = WORLD
    config.pp_size = 1
    config.dp_rank = config.ep_rank = config.pp_rank = 0
    config.role_type = RoleType.PREFILL
    config.prefill_cp_config.kv_cache_sharded = True
    if cp_enabled:
        config.prefill_cp_config.method = CPRotateMethod.ALL_GATHER
        config.prefill_cp_config.preserve_tp_layout = True
    else:
        config.prefill_cp_config.method = CPRotateMethod.DISABLED
        config.prefill_cp_config.preserve_tp_layout = False
    return config


def _make_attention_configs(*, kv_cache_dtype: KvCacheDataType) -> AttentionConfigs:
    cfg = AttentionConfigs()
    cfg.head_num = LOCAL_HEADS
    cfg.kv_head_num = LOCAL_HEADS
    cfg.size_per_head = NOPE + ROPE
    cfg.q_lora_rank = Q_RANK
    cfg.kv_lora_rank = KV_RANK
    cfg.nope_head_dim = NOPE
    cfg.rope_head_dim = ROPE
    cfg.v_head_dim = V_DIM
    cfg.use_mla = True
    cfg.tokens_per_block = PHYSICAL_PAGE
    cfg.kernel_tokens_per_block = KERNEL_PAGE
    cfg.kv_cache_dtype = kv_cache_dtype
    cfg.softmax_extra_scale = 1.0
    return cfg


def _make_model_config(*, kv_cache_dtype: KvCacheDataType) -> SimpleNamespace:
    attn_cfg = _make_attention_configs(kv_cache_dtype=kv_cache_dtype)
    attn_cfg.head_num = HEADS
    return SimpleNamespace(
        num_layers=0,
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        is_mtp=True,
        layernorm_eps=1e-6,
        capture_aux_hidden_layer_ids=[],
        attn_config=attn_cfg,
        k3_runtime_config=SimpleNamespace(
            attn_res_block_size=0,
            dsa=None,
            mla_use_nope=True,
            mla_use_output_gate=True,
            media_placeholder_token_id=None,
        ),
    )


def _build_zigzag_plan(lengths: list[int], prefixes: list[int], device: torch.device):
    """Build exact Zigzag rank-major permutation matching ZigzagTokenLayout.cc."""
    stripe = 2 * WORLD
    rank_natural_slots: list[list[int]] = [[] for _ in range(WORLD)]
    natural_offset = 0
    for length in lengths:
        padded = ((length + stripe - 1) // stripe) * stripe
        chunk = padded // stripe
        for r in range(WORLD):
            for idx in range(r * chunk, (r + 1) * chunk):
                rank_natural_slots[r].append(
                    natural_offset + idx if idx < length else -1
                )
            mirror_start = (stripe - 1 - r) * chunk
            for idx in range(mirror_start, mirror_start + chunk):
                rank_natural_slots[r].append(
                    natural_offset + idx if idx < length else -1
                )
        natural_offset += length

    local_rows = len(rank_natural_slots[0])
    physical_rows = local_rows * WORLD
    true_rows = sum(lengths)
    restore = torch.empty(physical_rows, dtype=torch.int32)
    padding_mask = torch.zeros(physical_rows, dtype=torch.bool)
    nat_to_rm = [0] * true_rows
    pad_cursor = true_rows
    for r in range(WORLD):
        for j, nat in enumerate(rank_natural_slots[r]):
            rm = r * local_rows + j
            if nat >= 0:
                nat_to_rm[nat] = rm
            else:
                restore[pad_cursor] = rm
                pad_cursor += 1
    for nat, rm in enumerate(nat_to_rm):
        restore[nat] = rm
        padding_mask[nat] = True

    cp_info = SimpleNamespace(
        prefill_actual_input_lengths_cpu=torch.tensor(lengths, dtype=torch.int32),
        prefill_prefix_lengths_cpu=torch.tensor(prefixes, dtype=torch.int32),
        prefill_qkv_restore_indice=restore.to(device=device),
        prefill_qkv_padding_mask=padding_mask.to(device=device),
    )
    return cp_info, rank_natural_slots


def _make_kv_cache(
    rank: int,
    device: torch.device,
    lengths: list[int],
    prefixes: list[int],
    prefix_latents: list[torch.Tensor],
    prefix_ropes: list[torch.Tensor],
    *,
    fp8: bool,
):
    batch = len(lengths)
    num_blocks = batch * MAX_KERNEL_PAGES_PER_REQ + 1
    cache_dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    cache_format = "fp8" if fp8 else "auto"
    cache_buf = torch.zeros(
        (num_blocks, KERNEL_PAGE, KV_RANK + ROPE),
        dtype=cache_dtype,
        device=device,
    )
    block_table = torch.arange(
        1, 1 + batch * MAX_KERNEL_PAGES_PER_REQ, dtype=torch.int32, device=device
    ).reshape(batch, MAX_KERNEL_PAGES_PER_REQ)
    adapter = MlaPageRRCacheGather(
        page_tokens=PHYSICAL_PAGE,
        shard_size=WORLD,
        shard_rank=rank,
        kernel_page_tokens=KERNEL_PAGE,
    )
    scale_one = torch.tensor(1.0, dtype=torch.float32, device=device)
    for req_idx, (pre_len, lat, rope) in enumerate(
        zip(prefixes, prefix_latents, prefix_ropes)
    ):
        if pre_len <= 0:
            continue
        pos = torch.arange(pre_len, dtype=torch.int32, device=device)
        reqs = torch.full((pre_len,), req_idx, dtype=torch.int32, device=device)
        slots = adapter.slot_mapping(pos, reqs, block_table)
        concat_and_cache_mla(lat, rope, cache_buf, slots, cache_format, scale_one)
    layer_cache = LayerKVCache()
    layer_cache.kv_cache_base = cache_buf
    return layer_cache, block_table


def _build_attention_inputs(
    lengths: list[int],
    prefixes: list[int],
    block_table: torch.Tensor,
    device: torch.device,
    *,
    cp_info=None,
    valid_mask: torch.Tensor | None = None,
) -> _PrefillAttentionInputs:
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    max_q = max(lengths, default=0)
    pad_offsets = [
        req_idx * max_q - cu[req_idx]
        for req_idx, length in enumerate(lengths)
        for _ in range(length)
    ]
    lengths_cpu = torch.tensor(lengths, dtype=torch.int32)
    prefixes_cpu = torch.tensor(prefixes, dtype=torch.int32)
    cu_cpu = torch.tensor(cu, dtype=torch.int32)
    return _PrefillAttentionInputs(
        input_lengths=lengths_cpu,
        input_lengths_device=lengths_cpu.to(device=device),
        prefix_lengths=prefixes_cpu,
        prefix_lengths_device=prefixes_cpu.to(device=device),
        cu_seqlens=cu_cpu,
        cu_seqlens_device=cu_cpu.to(device=device),
        kv_cache_kernel_block_id_device=block_table,
        padding_offset=(
            None
            if cp_info is not None
            else torch.tensor(pad_offsets, dtype=torch.int32, device=device)
        ),
        context_parallel_info=cp_info,
        valid_token_mask=valid_mask,
    )


def _precision_metrics(actual: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    a = actual.float()
    b = ref.float()
    diff = (a - b).abs()
    denom = b.norm().clamp_min(1e-12)
    cos = torch.nn.functional.cosine_similarity(
        a.reshape(1, -1), b.reshape(1, -1), dim=-1
    ).item()
    return {
        "max_abs": diff.max().item(),
        "mean_abs": diff.mean().item(),
        "rel_l2": (a - b).norm().item() / denom.item(),
        "cos_sim": cos,
    }


def _worker_main(rank: int, port: int):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    cp_parallel = _parallelism(rank, cp_enabled=True)
    non_cp_parallel = _parallelism(rank, cp_enabled=False)
    init_distributed_environment(
        cp_parallel, NcclCommConfig(nccl_ip="127.0.0.1"), port, timeout=300
    )
    try:
        if rank == 0:
            cap = torch.cuda.get_device_capability(device)
            print(
                f"[HARDWARE] host={socket.gethostname()} "
                f"device={torch.cuda.get_device_name(device)} sm={cap[0]}.{cap[1]} "
                f"gpus={torch.cuda.device_count()} tp={WORLD} heads={HEADS} "
                f"local_heads={LOCAL_HEADS} page={PHYSICAL_PAGE}/{KERNEL_PAGE}",
                flush=True,
            )

        torch.manual_seed(20261209)
        h_start = rank * LOCAL_HEADS
        h_end = (rank + 1) * LOCAL_HEADS
        w_q_a = (
            torch.randn((Q_RANK, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
        )
        w_kv_a = (
            torch.randn((KV_RANK + ROPE, HIDDEN), dtype=torch.bfloat16, device=device)
            * 0.02
        )
        w_gate_full = (
            torch.randn((HEADS * V_DIM, HIDDEN), dtype=torch.bfloat16, device=device)
            * 0.02
        )
        w_q_b_full = (
            torch.randn(
                (HEADS * (NOPE + ROPE), Q_RANK), dtype=torch.bfloat16, device=device
            )
            * 0.02
        )
        w_kv_b_full = (
            torch.randn(
                (HEADS * (NOPE + V_DIM), KV_RANK), dtype=torch.bfloat16, device=device
            )
            * 0.02
        )
        w_o_full = (
            torch.randn((HIDDEN, HEADS * V_DIM), dtype=torch.bfloat16, device=device)
            * 0.02
        )
        q_norm_w = torch.ones(Q_RANK, dtype=torch.bfloat16, device=device)
        kv_norm_w = torch.ones(KV_RANK, dtype=torch.bfloat16, device=device)
        w_embed_full = (
            torch.randn((VOCAB, HIDDEN), dtype=torch.bfloat16, device=device) * 0.05
        )
        enorm_w = torch.ones(HIDDEN, dtype=torch.bfloat16, device=device)
        hnorm_w = torch.ones(HIDDEN, dtype=torch.bfloat16, device=device)
        eh_proj_w = (
            torch.randn((HIDDEN, 2 * HIDDEN), dtype=torch.bfloat16, device=device)
            * 0.02
        )

        # Broadcast weights so all ranks start from bit-identical tensors.
        for tensor in (
            w_q_a,
            w_kv_a,
            w_gate_full,
            w_q_b_full,
            w_kv_b_full,
            w_o_full,
            w_embed_full,
            eh_proj_w,
        ):
            dist.broadcast(tensor, src=0)

        w_gate_local = w_gate_full[h_start * V_DIM : h_end * V_DIM]
        w_q_b_local = w_q_b_full[
            h_start * (NOPE + ROPE) : h_end * (NOPE + ROPE)
        ].contiguous()
        w_kv_b_local = w_kv_b_full[
            h_start * (NOPE + V_DIM) : h_end * (NOPE + V_DIM)
        ].contiguous()
        w_o_local = w_o_full[:, h_start * V_DIM : h_end * V_DIM].contiguous()

        # RTP LinearFactory expects [in_features, out_features].
        non_cp_weights = {
            W.mla_fusedqkrope_w: torch.cat([w_q_a, w_kv_a, w_gate_local], dim=0)
            .t()
            .contiguous(),
            W.mla_q_b_w: w_q_b_local.t().contiguous(),
            W.mla_kv_b_w: w_kv_b_local.t().contiguous(),
            W.attn_o_w: w_o_local.t().contiguous(),
            W.mla_q_a_ln_gamma: q_norm_w,
            W.mla_kv_a_ln_gamma: kv_norm_w,
        }
        cp_weights = {
            W.mla_fusedqkrope_w: torch.cat([w_q_a, w_kv_a, w_gate_full], dim=0)
            .t()
            .contiguous(),
            W.mla_q_b_w: w_q_b_local.t().contiguous(),
            W.mla_kv_b_w: w_kv_b_local.t().contiguous(),
            W.attn_o_w: w_o_full.t().contiguous(),
            W.mla_q_a_ln_gamma: q_norm_w,
            W.mla_kv_a_ln_gamma: kv_norm_w,
        }

        shard_w = HIDDEN // WORLD
        w_embed_shard = w_embed_full[
            :, rank * shard_w : (rank + 1) * shard_w
        ].contiguous()

        class _LayerShell(torch.nn.Module):
            def __init__(self, attention):
                super().__init__()
                self.attention = attention

        test_cases = [
            ("cold_1024", [1024], [0]),
            ("reuse_1024_512", [512], [1024]),
            ("multi_unaligned_4reqs", [37, 19, 263, 129], [0, 256, 768, 512]),
            ("short_edge_4reqs", [1, 7, 9, 15], [384, 0, 512, 128]),
        ]

        modes = [
            ("bf16", KvCacheDataType.BASE, False),
            ("fp8", KvCacheDataType.FP8, True),
        ]

        fmha_cfg = FMHAConfig()
        assert KimiK3MlaImpl.support_parallelism_config(cp_parallel)
        assert KimiK3MlaImpl.support_parallelism_config(non_cp_parallel)

        for mode_name, kv_dtype, fp8 in modes:
            model_cfg = _make_model_config(kv_cache_dtype=kv_dtype)
            attn_cfg = _make_attention_configs(kv_cache_dtype=kv_dtype)

            non_cp_mla = KimiK3MLA(
                model_cfg, non_cp_parallel, non_cp_weights, layer_idx=0
            )
            cp_mla = KimiK3MLA(model_cfg, cp_parallel, cp_weights, layer_idx=0)
            assert not non_cp_mla.prefill_query_cp
            assert cp_mla.prefill_query_cp
            assert cp_mla.gate_heads == HEADS
            assert cp_mla.heads == LOCAL_HEADS

            def _build_mtp_shell(parallel, mla):
                global_w = {
                    W.embedding: w_embed_shard,
                    W.final_ln_gamma: torch.ones(
                        HIDDEN, dtype=torch.bfloat16, device=device
                    ),
                }
                m = object.__new__(KimiK3MtpModel)
                KimiK3Model.__init__(
                    m,
                    model_cfg,
                    parallel,
                    SimpleNamespace(weights=[], get_global_weight=global_w.__getitem__),
                    max_generate_batch_size=8,
                    max_moe_tokens=2048,
                )
                m.layers = torch.nn.ModuleList([_LayerShell(mla)])
                m.register_buffer(
                    "_mtp_prefill_last_hidden_buffer", None, persistent=False
                )
                m._mtp_prefill_last_hidden_valid_rows = 0
                m.media_token_id = None
                m.enorm = RMSNorm(enorm_w, model_cfg.layernorm_eps)
                m.hnorm = RMSNorm(hnorm_w, model_cfg.layernorm_eps)
                m.eh_proj = CudaF16Linear(eh_proj_w.t().contiguous())
                return m

            non_cp_mtp = _build_mtp_shell(non_cp_parallel, non_cp_mla)
            cp_mtp = _build_mtp_shell(cp_parallel, cp_mla)
            assert cp_mtp.prefill_query_cp
            assert cp_mtp.has_mtp_hidden_buffer()
            assert cp_mtp.embed_tokens.tp_size == WORLD
            cp_mtp._initialize_mtp_last_handoff(
                SimpleNamespace(max_context_batch_size=8)
            )
            assert cp_mtp._mtp_prefill_hidden_buffer is None
            assert cp_mtp._mtp_prefill_last_hidden_buffer is not None

            for case_idx, (name, lengths, prefixes) in enumerate(test_cases):
                total_tokens = sum(lengths)
                torch.manual_seed(1000 + case_idx * 37 + (100 if fp8 else 0))
                global_ids = torch.randint(
                    0, VOCAB, (total_tokens,), dtype=torch.int32, device=device
                )
                global_hidden = (
                    torch.randn(
                        (total_tokens, HIDDEN), dtype=torch.bfloat16, device=device
                    )
                    * 0.1
                )
                prefix_latents = [
                    torch.randn((p, KV_RANK), dtype=torch.bfloat16, device=device) * 0.1
                    for p in prefixes
                ]
                prefix_ropes = [
                    torch.randn((p, ROPE), dtype=torch.bfloat16, device=device) * 0.1
                    for p in prefixes
                ]
                dist.broadcast(global_ids, src=0)
                dist.broadcast(global_hidden, src=0)
                for t in (*prefix_latents, *prefix_ropes):
                    dist.broadcast(t, src=0)

                # 1) Non-CP Draft baseline (TP4, padded to WORLD multiple for SP)
                sp_total = ((total_tokens + WORLD - 1) // WORLD) * WORLD
                pad_n = sp_total - total_tokens
                if pad_n > 0:
                    sp_ids = torch.cat(
                        [
                            global_ids,
                            torch.zeros(pad_n, dtype=torch.int32, device=device),
                        ]
                    )
                    sp_hidden = torch.cat(
                        [
                            global_hidden,
                            torch.zeros(
                                (pad_n, HIDDEN), dtype=torch.bfloat16, device=device
                            ),
                        ]
                    )
                    sp_valid = torch.cat(
                        [
                            torch.ones(total_tokens, dtype=torch.bool, device=device),
                            torch.zeros(pad_n, dtype=torch.bool, device=device),
                        ]
                    )
                else:
                    sp_ids, sp_hidden, sp_valid = global_ids, global_hidden, None

                non_cp_mtp_inputs = SimpleNamespace(
                    input_ids=sp_ids,
                    combo_position_ids=torch.empty(0, dtype=torch.int32, device=device),
                    input_hiddens=sp_hidden,
                    multimodal_inputs=SimpleNamespace(multimodal_features=[]),
                    embedding_inputs=SimpleNamespace(text_tokens_mask=None),
                )
                non_cp_local_in = non_cp_mtp._project_local_mtp_input(non_cp_mtp_inputs)

                non_cp_cache, non_cp_bt = _make_kv_cache(
                    rank,
                    device,
                    lengths,
                    prefixes,
                    prefix_latents,
                    prefix_ropes,
                    fp8=fp8,
                )
                non_cp_attn_in = _build_attention_inputs(
                    lengths, prefixes, non_cp_bt, device, valid_mask=sp_valid
                )
                non_cp_fmha = KimiK3MlaImpl(
                    attn_cfg,
                    non_cp_attn_in,
                    [non_cp_weights],
                    fmha_config=fmha_cfg,
                    parallelism_config=non_cp_parallel,
                    query_rows=sp_total,
                    fp8_compute=fp8,
                )
                non_cp_local_out = non_cp_mla(
                    non_cp_local_in,
                    non_cp_fmha,
                    non_cp_cache,
                    non_cp_attn_in,
                    SimpleNamespace(is_target_verify=False, query_layout=None),
                )
                non_cp_full_out = all_gather(non_cp_local_out, Group.TP)[:total_tokens]

                # 2) Option 2 Ulysses CP Draft path (TP4/CP4)
                cp_info, rank_slots = _build_zigzag_plan(lengths, prefixes, device)
                layout = QueryLayout(cp_info, WORLD, rank, device)
                layout.prepare_last_hidden_rows()
                cp_mtp._query_layout = layout

                my_slots = rank_slots[rank]
                local_ids = torch.tensor(
                    [int(global_ids[s].item()) if s >= 0 else 0 for s in my_slots],
                    dtype=torch.int32,
                    device=device,
                )
                local_hidden = torch.stack(
                    [
                        (
                            global_hidden[s]
                            if s >= 0
                            else torch.zeros(
                                HIDDEN, dtype=torch.bfloat16, device=device
                            )
                        )
                        for s in my_slots
                    ],
                    dim=0,
                )
                cp_mtp_inputs = SimpleNamespace(
                    input_ids=local_ids,
                    combo_position_ids=torch.empty(0, dtype=torch.int32, device=device),
                    input_hiddens=local_hidden,
                    multimodal_inputs=SimpleNamespace(multimodal_features=[]),
                    embedding_inputs=SimpleNamespace(text_tokens_mask=None),
                )
                cp_local_in = cp_mtp._project_local_mtp_input(cp_mtp_inputs)
                cp_local_in.masked_fill_(~layout.local_valid[:, None], 0)

                cp_cache, cp_bt = _make_kv_cache(
                    rank,
                    device,
                    lengths,
                    prefixes,
                    prefix_latents,
                    prefix_ropes,
                    fp8=fp8,
                )
                cp_raw_attn_in = _build_attention_inputs(
                    [layout.local_rows] * len(lengths),
                    prefixes,
                    cp_bt,
                    device,
                    cp_info=cp_info,
                )
                cp_nat_attn_in = layout.natural_attention(cp_raw_attn_in)
                cp_fmha = KimiK3MlaImpl(
                    attn_cfg,
                    cp_nat_attn_in,
                    [cp_weights],
                    fmha_config=fmha_cfg,
                    parallelism_config=cp_parallel,
                    query_rows=layout.true_rows,
                    fp8_compute=fp8,
                )
                cp_local_out = cp_mla(
                    cp_local_in,
                    cp_fmha,
                    cp_cache,
                    cp_raw_attn_in,
                    SimpleNamespace(is_target_verify=False, query_layout=layout),
                )

                # Padding rows must be zeroed in CP output on every rank.
                if not layout.all_valid:
                    pad_out = cp_local_out[~layout.local_valid]
                    assert (
                        torch.count_nonzero(pad_out).item() == 0
                    ), f"{mode_name}/{name}: nonzero padding on rank {rank}"

                # Restore CP rank-local output to natural order and compare vs TP4 Non-CP.
                cp_all_rm = all_gather(cp_local_out, Group.TP)
                cp_natural_out = layout.gather_natural(cp_all_rm)

                metrics = _precision_metrics(cp_natural_out, non_cp_full_out)
                torch.testing.assert_close(
                    cp_natural_out, non_cp_full_out, rtol=2e-2, atol=2e-2
                )
                assert (
                    metrics["cos_sim"] >= 0.9999
                ), f"{mode_name}/{name}: low cos_sim={metrics['cos_sim']}"
                assert (
                    metrics["rel_l2"] <= 5e-3
                ), f"{mode_name}/{name}: high rel_l2={metrics['rel_l2']}"

                # Page-RR KV cache written on each rank must match Non-CP.
                kv_cp_f = cp_cache.kv_cache_base.float()
                kv_ref_f = non_cp_cache.kv_cache_base.float()
                kv_max_diff = (kv_cp_f - kv_ref_f).abs().max().item()
                torch.testing.assert_close(kv_cp_f, kv_ref_f, rtol=2e-2, atol=2e-2)

                # Per-request last-hidden handoff must match Non-CP per-request last rows.
                cp_mtp._publish_mtp_last_hidden(cp_local_out)
                cp_last = cp_mtp.get_mtp_last_hidden_states(-1)
                expected_last_idx = torch.tensor(
                    [sum(lengths[: i + 1]) - 1 for i in range(len(lengths))],
                    dtype=torch.long,
                    device=device,
                )
                ref_last = non_cp_full_out.index_select(0, expected_last_idx)
                last_max_diff = (cp_last.float() - ref_last.float()).abs().max().item()
                torch.testing.assert_close(cp_last, ref_last, rtol=2e-2, atol=2e-2)

                # 3) Non-CP fallback on CP-configured KimiK3MLA (query_layout=None)
                fb_info = ""
                if name == "cold_1024":
                    fb_cache, fb_bt = _make_kv_cache(
                        rank,
                        device,
                        lengths,
                        prefixes,
                        prefix_latents,
                        prefix_ropes,
                        fp8=fp8,
                    )
                    fb_attn_in = _build_attention_inputs(
                        lengths, prefixes, fb_bt, device, valid_mask=sp_valid
                    )
                    fb_fmha = KimiK3MlaImpl(
                        attn_cfg,
                        fb_attn_in,
                        [cp_weights],
                        fmha_config=fmha_cfg,
                        parallelism_config=cp_parallel,
                        query_rows=sp_total,
                        fp8_compute=fp8,
                    )
                    fb_local_out = cp_mla(
                        non_cp_local_in,
                        fb_fmha,
                        fb_cache,
                        fb_attn_in,
                        SimpleNamespace(is_target_verify=False, query_layout=None),
                    )
                    fb_full_out = all_gather(fb_local_out, Group.TP)[:total_tokens]
                    fb_max_diff = (
                        (fb_full_out.float() - non_cp_full_out.float())
                        .abs()
                        .max()
                        .item()
                    )
                    torch.testing.assert_close(
                        fb_full_out, non_cp_full_out, rtol=1e-2, atol=1e-2
                    )
                    fb_info = f" fb_max_abs={fb_max_diff:.6f}"

                # Aggregate worst KV diff across all 4 ranks so rank 0 reports global worst.
                kv_diff_t = torch.tensor(
                    kv_max_diff, dtype=torch.float32, device=device
                )
                dist.all_reduce(kv_diff_t, op=dist.ReduceOp.MAX)
                if rank == 0:
                    print(
                        f"[PASS] {mode_name}/{name}: "
                        f"max_abs={metrics['max_abs']:.6f} "
                        f"mean_abs={metrics['mean_abs']:.6f} "
                        f"rel_l2={metrics['rel_l2']:.6f} "
                        f"cos_sim={metrics['cos_sim']:.6f} "
                        f"kv_max_abs={kv_diff_t.item():.6f} "
                        f"last_max_abs={last_max_diff:.6f}{fb_info}",
                        flush=True,
                    )
    finally:
        destroy_distributed_environment()


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class K31CpDraftUlyssesTest(unittest.TestCase):
    def test_ulysses_cp_draft_matches_non_cp_on_4x_sm103(self):
        self.assertGreaterEqual(
            torch.cuda.device_count(),
            WORLD,
            f"requires at least {WORLD} CUDA devices",
        )
        port = _pick_free_port()
        mp.spawn(_worker_main, args=(port,), nprocs=WORLD, join=True)


if __name__ == "__main__":
    unittest.main()
