"""K3 attention warmup and scratch-cache regressions."""

import importlib.util
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.models_py.modules.kimi_k3.kernel_jit_warmup import _warmup_replay
from rtp_llm.models_py.triton_kernels.linear_replay import linear_serial_replay


class KimiK3JitWarmupTest(unittest.TestCase):

    def test_replay_warmup_covers_active_multi_request_batches(self):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required")
        import triton

        from rtp_llm.models_py.model_desc.kimi_k3 import KimiK3Model
        from rtp_llm.models_py.modules.hybrid.kda_attention import KdaAttention
        from rtp_llm.models_py.modules.kimi_k3.attention import KimiK3KDA

        torch.manual_seed(67)
        device = torch.device("cuda:0")
        dim, channels, capacity, slots, blocks = 128, 384, 4, 7, 11

        def zeros(shape, dtype=torch.float32):
            return torch.zeros(shape, device=device, dtype=dtype)

        state = torch.ones((blocks, 1, dim, dim), device=device)
        conv = torch.ones((blocks, 3, channels), device=device, dtype=torch.bfloat16)
        replay = SimpleNamespace(
            k=zeros((2 * slots, capacity, 1, dim)),
            u=zeros((slots, capacity, 1, dim)),
            g=zeros((2 * slots, capacity, 1, dim)),
            conv_inputs=zeros((slots, capacity, channels), torch.bfloat16),
        )
        # Bind the production attention through its shared KDA constructor so
        # warmup follows the same projection/decode attributes as the model.
        attention = object.__new__(KimiK3KDA)
        decoder = SimpleNamespace(
            _get_ssm_states=lambda _: state,
            _get_conv_states=lambda _: conv,
            parallelism_config=SimpleNamespace(tp_size=1),
            local_num_k_heads=1,
            local_num_v_heads=1,
            head_k_dim=dim,
            head_v_dim=dim,
            conv_weights=torch.ones((channels, 4), device=device, dtype=torch.bfloat16),
            alog=zeros((1,)),
            dt_bias=zeros((dim,)),
            gate_lower_bound=-5.0,
        )
        KdaAttention.__init__(
            attention,
            input_projection=torch.nn.Linear(
                dim, 4 * dim + dim + 1, device=device, dtype=torch.bfloat16
            ),
            forget_projection=torch.nn.Linear(
                dim, dim, device=device, dtype=torch.bfloat16
            ),
            output_projection=torch.nn.Identity(),
            fa_width=dim,
            norm=torch.nn.Identity(),
            prefill=decoder,
            decode=decoder,
        )
        model = object.__new__(KimiK3Model)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(gen_num_per_cycle=capacity - 1, hidden_size=dim)
        model.embed_tokens = torch.nn.Embedding(
            1, dim, device=device, dtype=torch.bfloat16
        )
        model.layers = [SimpleNamespace(index=0, attention=attention)]
        groups = tuple(
            SimpleNamespace(tag=tag, kv_cache_base=state, linear_replay=replay)
            for tag in ("linear", "linear_aux")
        )
        model.kv_cache = SimpleNamespace(get_layer_cache_groups=lambda _: groups)
        tracked = (state, conv, *vars(replay).values())
        before = [tensor.clone() for tensor in tracked]
        _warmup_replay(model)
        for tensor, expected in zip(tracked, before):
            torch.testing.assert_close(tensor, expected, rtol=0, atol=0)

        compilations = []

        def observe_request(*, cache_hit, **_):
            compilations.append(cache_hit)

        with torch.inference_mode(), triton.knobs.compilation.scope():
            triton.knobs.compilation.listener = observe_request
            for batch in (2, 3):
                inputs = SimpleNamespace(
                    slot_ids=torch.arange(batch, device=device, dtype=torch.int32),
                    state_read_block_ids=torch.ones(
                        (3, batch), device=device, dtype=torch.int32
                    ),
                    active_block_ids=torch.full(
                        (3, batch), 4, device=device, dtype=torch.int32
                    ),
                    prev_accept_lengths=zeros((batch,), torch.int32),
                    history_valid_lengths=zeros((batch,), torch.int32),
                    history_log_banks=zeros((batch,), torch.int32),
                    init_kinds=torch.ones(batch, device=device, dtype=torch.int32),
                )
                inputs.active_block_ids[2] = torch.arange(
                    4, 4 + batch, device=device, dtype=torch.int32
                )
                for steps in (1, capacity):
                    fused = attention.input(zeros((batch * steps, dim), torch.bfloat16))
                    qkv, _, latent, beta = fused.split((channels, dim, dim, 1), dim=-1)
                    q, k, v = qkv.split(dim, dim=-1)
                    result = linear_serial_replay(
                        q,
                        k,
                        v,
                        attention._project_forget(latent),
                        beta,
                        attention.decode.conv_weights,
                        attention.decode.alog,
                        attention.decode.dt_bias,
                        state,
                        conv,
                        replay,
                        inputs,
                        group_id=2,
                        vector_gate=True,
                        state_v_first=False,
                        lower_bound=-5.0,
                    )
                    self.assertTrue(torch.isfinite(result).all().item())
                    self.assertGreater(torch.count_nonzero(result).item(), 0)

        self.assertNotIn(False, compilations)

    def test_initialize_warms_linear_replay_incrementally_without_group_id(self):
        from rtp_llm.models_py.model_desc.kimi_k3 import KimiK3Model
        from rtp_llm.models_py.modules.kimi_k3 import kernel_jit_warmup
        from rtp_llm.models_py.modules.kimi_k3.attention import KimiK3KDA

        attention = object.__new__(KimiK3KDA)
        attention._decode_nvfp4_ag = None
        attention.input = SimpleNamespace(
            dynamic_input_scale=False, weight=SimpleNamespace(is_cuda=False)
        )
        model = object.__new__(KimiK3Model)
        torch.nn.Module.__init__(model)
        model.layers = [SimpleNamespace(index=0, attention=attention)]
        model.kv_cache = None
        model.dsa_workspace = None

        temp_kv = SimpleNamespace(
            get_layer_cache_groups=lambda _: (
                SimpleNamespace(tag="linear", linear_replay=None),
            )
        )
        prod_kv = SimpleNamespace(
            get_layer_cache_groups=lambda _: (
                SimpleNamespace(tag="linear", linear_replay=object()),
            )
        )

        def fake_super_initialize(self_model, init_resource):
            self_model.kv_cache = init_resource.kv_cache
            return True

        events = []

        def fake_replay(target):
            has_replay = any(
                cache.linear_replay is not None
                for cache in target.kv_cache.get_layer_cache_groups(0)
            )
            events.append(("replay", has_replay))
            return has_replay

        with (
            patch(
                "rtp_llm.models_py.model_desc.module_base.GptModelBase.initialize",
                fake_super_initialize,
            ),
            patch.object(model, "_initialize_mtp_hidden_handoff"),
            patch.object(model, "_initialize_natural_outer"),
            patch.object(model, "_initialize_fp8_collective"),
            patch.object(model, "_initialize_bf16_collective"),
            patch.object(model, "_initialize_nvfp4_prefill_ag"),
            patch.object(model, "_initialize_decode_nvfp4_ag"),
            patch.object(kernel_jit_warmup, "model_warm_up_enabled", return_value=True),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
            patch(
                "rtp_llm.models_py.modules.kimi_k3.bounded_projection_jit_warmup.warmup_kimi_k3_projection_jit",
                side_effect=lambda *_: events.append("projection"),
            ),
            patch(
                "rtp_llm.models_py.modules.kimi_k3.mla_jit_warmup.warmup_kimi_k3_mla_jit",
                side_effect=lambda *_: events.append("mla"),
            ),
            patch.object(kernel_jit_warmup, "_warmup_replay", side_effect=fake_replay),
        ):
            # 1. Temp warmup KV cache without linear_replay runs full warmup.
            self.assertTrue(
                model.initialize(
                    SimpleNamespace(
                        kv_cache=temp_kv, is_decode_role=False, is_speculative=True
                    )
                )
            )
            self.assertEqual(events, ["projection", "mla", ("replay", False)])

            # 2. Empty teardown (kv_cache=None) must not re-enter warmup.
            self.assertTrue(
                model.initialize(
                    SimpleNamespace(
                        kv_cache=None, is_decode_role=False, is_speculative=True
                    )
                )
            )
            self.assertEqual(events, ["projection", "mla", ("replay", False)])

            # 3. Binding real linear_replay (tag only, no group_id) runs replay only.
            self.assertTrue(
                model.initialize(
                    SimpleNamespace(
                        kv_cache=prod_kv, is_decode_role=False, is_speculative=True
                    )
                )
            )
            self.assertEqual(
                events, ["projection", "mla", ("replay", False), ("replay", True)]
            )

            # 4. Subsequent re-initialization with replay already warmed is a no-op.
            self.assertTrue(
                model.initialize(
                    SimpleNamespace(
                        kv_cache=prod_kv, is_decode_role=False, is_speculative=True
                    )
                )
            )
            self.assertEqual(
                events, ["projection", "mla", ("replay", False), ("replay", True)]
            )

    def test_dsa_and_mtp_subclasses_excluded_from_mla_and_replay_warmup(self):
        from rtp_llm.models_py.model_desc.kimi_k3 import KimiK3Model
        from rtp_llm.models_py.model_desc.kimi_k3_mtp import KimiK3MtpModel
        from rtp_llm.models_py.modules.kimi_k3.attention import KimiK3KDA, KimiK3MLA
        from rtp_llm.models_py.modules.kimi_k3.bounded_projection_jit_warmup import (
            _kv_up_projections,
        )
        from rtp_llm.models_py.modules.kimi_k3.dsa import KimiK31DSA
        from rtp_llm.models_py.modules.kimi_k3.mla_jit_warmup import _mla_warmup_specs

        self.assertEqual(KimiK31DSA.attention_kind, "dsa")
        self.assertEqual(KimiK3MLA.attention_kind, "mla")
        self.assertEqual(KimiK3KDA.attention_kind, "kda")
        self.assertTrue(KimiK3Model.supports_linear_replay_warmup)
        self.assertFalse(KimiK3MtpModel.supports_linear_replay_warmup)

        dsa = object.__new__(KimiK31DSA)
        dsa.heads, dsa.kv_rank = 96, 512
        dsa.suffix_dim, dsa.q_dim, dsa.v_dim = 64, 192, 128
        indexer_kv = torch.zeros((2, 64, 132), dtype=torch.uint8)
        fp8_full = torch.zeros((2, 64, 656), dtype=torch.uint8)
        caches = [
            SimpleNamespace(
                kv_cache_base=indexer_kv, seq_size_per_block=64, tag="indexer_kv"
            ),
            SimpleNamespace(kv_cache_base=fp8_full, seq_size_per_block=64, tag="full"),
        ]
        model = SimpleNamespace(
            layers=[SimpleNamespace(index=0, attention=dsa)],
            kv_cache=SimpleNamespace(
                get_layer_cache_groups=lambda _index: caches,
                get_seq_size_per_block=lambda _tag: 64,
            ),
            parallelism_config=SimpleNamespace(
                tp_size=8,
                tp_rank=0,
                prefill_cp_config=SimpleNamespace(kv_cache_sharded=True),
            ),
            config=SimpleNamespace(
                attn_config=SimpleNamespace(
                    softmax_extra_scale=1.0,
                    nope_head_dim=128,
                    rope_head_dim=64,
                    v_head_dim=128,
                )
            ),
            weight=SimpleNamespace(weights=[{}]),
        )
        self.assertEqual(list(_mla_warmup_specs(model)), [])
        self.assertEqual(list(_kv_up_projections(model)), [])

        mtp_model = object.__new__(KimiK3MtpModel)
        torch.nn.Module.__init__(mtp_model)
        mtp_model.kv_cache = SimpleNamespace(get_layer_cache_groups=lambda _index: [])
        self.assertFalse(_warmup_replay(mtp_model))


def load_warmup():
    from rtp_llm.models_py.modules.kimi_k3 import mla_jit_warmup

    spec = importlib.util.spec_from_file_location(
        "k3_mla_warmup_under_test", mla_jit_warmup.__file__
    )
    module = importlib.util.module_from_spec(spec)
    missing = object()
    try:
        previous = sys.modules[spec.name]
    except KeyError:
        previous = missing
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        if previous is missing:
            sys.modules.pop(spec.name, None)
        else:
            sys.modules[spec.name] = previous
    return module


def model_fixture(dtype=torch.bfloat16):
    attention = SimpleNamespace(
        attention_kind="mla",
        heads=3,
        kv_rank=16,
        suffix_dim=8,
        q_dim=192,
        v_dim=128,
    )
    storage = torch.ones((7, 64, 48), dtype=dtype)
    live = storage[:, :, :24]
    cache = SimpleNamespace(kv_cache_base=live, seq_size_per_block=64, tag="mla")
    model = SimpleNamespace(
        layers=[SimpleNamespace(index=i, attention=attention) for i in range(2)],
        kv_cache=SimpleNamespace(
            get_layer_cache_groups=lambda _index: [cache],
            get_seq_size_per_block=lambda _tag: 256,
        ),
        parallelism_config=SimpleNamespace(
            tp_size=2,
            tp_rank=1,
            prefill_cp_config=SimpleNamespace(kv_cache_sharded=True),
        ),
        config=SimpleNamespace(attn_config=SimpleNamespace(softmax_extra_scale=1.25)),
    )
    return model, live


class MlaJitWarmupCudaTest(unittest.TestCase):

    def test_scratch_prefix_preparation_preserves_live_cache(self):
        warmup = load_warmup()
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            with self.subTest(dtype=dtype):
                model, live = model_fixture(dtype)
                live_cuda = torch.empty_strided(
                    live.shape, live.stride(), device="cuda", dtype=dtype
                )
                live_cuda.copy_(live)
                model.kv_cache = SimpleNamespace(
                    get_layer_cache_groups=lambda _index: [
                        SimpleNamespace(
                            kv_cache_base=live_cuda,
                            seq_size_per_block=64,
                            tag="mla",
                        )
                    ],
                    get_seq_size_per_block=lambda _tag: 256,
                )
                before = live_cuda.to(torch.float32).clone()
                spec = next(warmup._mla_warmup_specs(model))
                # Exercise private movement/merge independently of Prefill.
                with patch.object(warmup, "_warmup_flashinfer"):
                    warmup._warmup_spec(spec)
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    live_cuda.to(torch.float32), before, rtol=0, atol=0
                )

    def test_page_rr_metadata_changes_preserve_prefix_output(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.mla_page_rr_cache_gather import (
            MlaPageRRCacheGather,
            _restore_mla_page_rr_prefix,
        )

        def launch(requests, blocks, local_pages):
            page, features = 64, 6
            cache = (
                torch.arange(blocks * page * features, device="cuda")
                .remainder(113)
                .reshape(blocks, page, features)
                .to(torch.bfloat16)
            )
            table = (
                torch.arange(requests * local_pages, device="cuda", dtype=torch.int32)
                .reshape(requests, local_pages)
                .remainder(blocks - 1)
                + 1
            )
            adapter = MlaPageRRCacheGather(page, 1, 0)
            payload = adapter._pack_prefix(
                cache, table, (page * local_pages,) * requests
            )
            output = _restore_mla_page_rr_prefix(
                payload.unsqueeze(0), adapter._prefix_descriptor
            )
            expected = torch.cat(
                [torch.cat([cache[int(block)] for block in row]) for row in table.cpu()]
            )
            torch.testing.assert_close(output, expected, rtol=0, atol=0)

        launch(1, 2, 1)
        launch(3, 7, 3)


if __name__ == "__main__":
    unittest.main()
