"""Directed K3 JIT preparation after the model's cache resources are bound."""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

import torch

from rtp_llm.models_py.triton_kernels.linear_replay import linear_serial_replay
from rtp_llm.utils.warmup import model_warm_up_enabled


def _inactive_replay_inputs(
    group_id: int, device: torch.device, batch: int = 1, *, unaligned: bool = False
) -> SimpleNamespace:
    """Use inactive leases with both reachable metadata pointer alignments."""
    i32 = lambda value: torch.full((batch,), value, device=device, dtype=torch.int32)
    pitch = (batch + 3) // 4 * 4
    storage = torch.full(
        ((group_id + 1) * pitch + 1,), -1, device=device, dtype=torch.int32
    )
    blocks = storage.as_strided(
        (group_id + 1, batch), (pitch, 1), storage_offset=int(unaligned)
    )
    return SimpleNamespace(
        slot_ids=i32(-1),
        state_read_block_ids=blocks,
        active_block_ids=blocks,
        prev_accept_lengths=i32(0),
        history_valid_lengths=i32(0),
        history_log_banks=i32(0),
        init_kinds=i32(0),
    )


@torch.inference_mode()
def _warmup_replay(model) -> bool:
    """Compile every reachable verify width against the actual replay pool.

    Inactive rows write only scratch output. Production state and logs are
    never changed by this compile preparation.
    """
    try:
        kv_cache = model.kv_cache
    except AttributeError:
        return False
    if kv_cache is None:
        return False
    # The MTP draft updates its own recurrence; target verification owns replay.
    try:
        supports_replay = bool(model.supports_linear_replay_warmup)
    except AttributeError:
        supports_replay = False
    if not supports_replay:
        return False
    max_steps = max(int(model.config.gen_num_per_cycle) + 1, 1)
    prepared = set()
    for layer in model.layers:
        attention = layer.attention
        try:
            attention_kind = attention.attention_kind
        except AttributeError:
            continue
        if attention_kind != "kda":
            continue
        for cache in kv_cache.get_layer_cache_groups(layer.index):
            try:
                replay_cache = cache.linear_replay
            except AttributeError:
                replay_cache = None
            if replay_cache is None:
                continue
            decoder = attention.decode
            kv = cache.kv_cache_base.reshape(cache.kv_cache_base.shape[0], -1)
            state = decoder._get_ssm_states(kv)
            conv = decoder._get_conv_states(kv)
            h, k = decoder.local_num_k_heads, decoder.head_k_dim
            hv, v = decoder.local_num_v_heads, decoder.head_v_dim
            device = state.device
            pool_key = (
                tuple(state.shape),
                tuple(state.stride()),
                str(state.dtype),
                tuple(conv.shape),
                tuple(conv.stride()),
                str(conv.dtype),
                tuple(replay_cache.k.shape),
                tuple(replay_cache.u.shape),
                tuple(replay_cache.g.shape),
                decoder.conv_weights.stride(),
                decoder.gate_lower_bound,
                str(device),
                attention.fa_width,
                str(attention.input.weight.dtype),
                tuple(attention.input.weight.shape),
                str(attention.f_b.weight.dtype),
                tuple(attention.f_b.weight.shape),
            )
            if pool_key in prepared:
                continue
            prepared.add(pool_key)
            if max_steps > replay_cache.k.shape[1]:
                raise ValueError(
                    "K3 verify width exceeds the bound replay log capacity"
                )
            start = time.perf_counter()
            # Metadata group rows can be aligned or unaligned to 16 bytes.
            # Prepare both classes so pool deduplication is independent of group id.
            cases = [(1, steps) for steps in range(1, max_steps + 1)] + [(2, 1)]
            for unaligned, (batch, steps) in (
                (unaligned, case) for unaligned in (False, True) for case in cases
            ):
                inputs = _inactive_replay_inputs(
                    0, device, batch, unaligned=unaligned
                )
                tokens = batch * steps
                # Keep the fused projection's row strides, as in target verify.
                hidden = torch.zeros(
                    (tokens, model.config.hidden_size),
                    device=device,
                    dtype=model.embed_tokens.weight.dtype,
                )
                fused = attention.input(hidden)
                fused = fused[
                    ..., : 4 * attention.width + attention.fa_width + attention.heads
                ]
                qkv, _, fa, beta = fused.split(
                    (
                        3 * attention.width,
                        attention.width,
                        attention.fa_width,
                        attention.heads,
                    ),
                    dim=-1,
                )
                gate = attention._project_forget(fa)
                q, key, value = qkv.split((h * k, h * k, hv * v), dim=-1)
                linear_serial_replay(
                    q,
                    key,
                    value,
                    gate,
                    beta,
                    decoder.conv_weights,
                    decoder.alog,
                    decoder.dt_bias,
                    state,
                    conv,
                    replay_cache,
                    inputs,
                    group_id=0,
                    vector_gate=True,
                    state_v_first=False,
                    lower_bound=decoder.gate_lower_bound,
                )
            torch.cuda.synchronize(device)
            try:
                group_tag = cache.tag
            except AttributeError:
                group_tag = "linear"
            logging.info(
                "K3 LINEAR replay JIT prepared: layer=%d group=%s steps=1..%d "
                "slots=%d blocks=%d capacity=%d state_stride=%d cost=%.3fs",
                layer.index,
                group_tag,
                max_steps,
                replay_cache.u.shape[0],
                state.shape[0],
                replay_cache.k.shape[1],
                state.stride(0),
                time.perf_counter() - start,
            )
    return bool(prepared)


def _get_warmup_state(model):
    try:
        return model._k3_jit_warmup_state
    except AttributeError:
        state = {"base": set(), "replay": False}
        try:
            model._k3_jit_warmup_state = state
        except AttributeError:
            pass
        return state


def warmup_kimi_k3_kernel_jit(model, init_resource) -> None:
    try:
        is_decode_role = bool(init_resource.is_decode_role)
    except AttributeError:
        is_decode_role = False
    try:
        has_kv_cache = model.kv_cache is not None
    except AttributeError:
        has_kv_cache = False
    try:
        has_dsa = model.dsa_workspace is not None
    except AttributeError:
        has_dsa = False

    state = _get_warmup_state(model)
    warmed_base = state["base"]
    base_key = (is_decode_role, has_kv_cache, has_dsa)
    role_warmed = any(
        key[0] == is_decode_role and (not has_dsa or key[2]) for key in warmed_base
    )
    if not has_kv_cache and role_warmed:
        return
    if base_key in warmed_base:
        if state["replay"] or not has_kv_cache:
            return
        if not model_warm_up_enabled() or not torch.cuda.is_available():
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "K3 kernel JIT warmup cannot run during CUDA Graph capture"
            )
        if _warmup_replay(model):
            state["replay"] = True
        return

    # Materialize the packed Decode runner before ranks enter graph warmup.
    # Optional model warmup can be off while graph warmup still runs.
    try:
        layers = model.layers
    except AttributeError:
        layers = ()
    warmed_row = not is_decode_role
    warmed_dual = False
    for layer in layers:
        attention = layer.attention
        if not warmed_row and attention._decode_nvfp4_ag is not None:
            from rtp_llm.models_py.kernels.cuda.fp4_kernel.flashinfer_dual_scale import (
                prepare_row_scale_gemm,
            )

            prepare_row_scale_gemm(attention.input.weight.device)
            warmed_row = True
        if (
            not warmed_dual
            and attention.input.dynamic_input_scale
            and attention.input.weight.is_cuda
            and torch.cuda.get_device_capability(attention.input.weight.device)
            in ((10, 0), (10, 3))
        ):
            from rtp_llm.models_py.kernels.cuda.fp4_kernel.flashinfer_dual_scale import (
                prepare_dual_scale_gemm,
            )

            prepare_dual_scale_gemm(attention.input.weight.device)
            warmed_dual = True
        if warmed_row and warmed_dual:
            break
    if not model_warm_up_enabled() or not torch.cuda.is_available():
        warmed_base.add(base_key)
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("K3 kernel JIT warmup cannot run during CUDA Graph capture")
    from rtp_llm.models_py.modules.kimi_k3.bounded_projection_jit_warmup import (
        warmup_kimi_k3_projection_jit,
    )
    from rtp_llm.models_py.modules.kimi_k3.mla_jit_warmup import warmup_kimi_k3_mla_jit

    warmup_kimi_k3_projection_jit(model, init_resource)
    warmup_kimi_k3_mla_jit(model, init_resource)
    if has_dsa:
        from rtp_llm.models_py.modules.kimi_k3.dsa_jit_warmup import (
            warmup_kimi_k31_dsa_jit,
        )

        warmup_kimi_k31_dsa_jit(model, init_resource)
    if _warmup_replay(model):
        state["replay"] = True
    warmed_base.add(base_key)
