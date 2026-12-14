"""Checkpoint and workspace boundaries used by the K3.1 runtime."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from rtp_llm.model_loader.load_config import LoadConfig
from rtp_llm.model_loader.weight_manager import WeightManager
from rtp_llm.model_loader.weight_module import AtomicWeight
from rtp_llm.models.kimi_k3.kimi_k31_weight import KimiK31Weight
from rtp_llm.models.kimi_k3.nvfp4_weight import KimiK31Nvfp4Weight
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.dsa_kv_workspace import (
    DsaWorkspaceOwner,
)
from rtp_llm.ops import RoleType
from rtp_llm.utils.model_weight import W


def _manifest(query_cp, role=RoleType.PREFILL):
    manifest = object.__new__(KimiK31Weight)
    manifest.prefill_query_cp = query_cp
    manifest.role_type = role
    manifest.tp_size, manifest.tp_rank = 2, 0
    manifest._head_num = 4
    manifest.nope_head_dim = manifest.v_head_dim = 8
    manifest.rope_head_dim = 0
    manifest.kv_lora_rank = 16
    manifest.model_config = SimpleNamespace(
        attn_config=SimpleNamespace(use_mla=True, q_lora_rank=16),
        indexer_projection_quant_config=None,
    )
    return manifest


def _load_config(rank):
    return LoadConfig.model_construct(
        tp_size=2,
        tp_rank=rank,
        dp_size=1,
        dp_rank=0,
        ep_size=1,
        ep_rank=0,
        ffn_tp_size=2,
        ffn_tp_rank=rank,
        hidden_size=12,
        head_num=4,
        head_num_kv=1,
        size_per_head=8,
        moe_pure_tp_mode=True,
    )


class KimiK31ReviewRegressionTest(unittest.TestCase):
    def test_nvfp4_hot_update_cannot_partially_replace_codes(self):
        descriptor = KimiK31Nvfp4Weight(
            AtomicWeight(W.mla_q_b_w, []), module="dsa.query"
        )
        codes = torch.ones((32, 16), dtype=torch.uint8)
        manager = object.__new__(WeightManager)
        manager._weights = SimpleNamespace(
            weights=[{descriptor.name: codes}], update_layer_weight=Mock()
        )
        manager._weights_loader = SimpleNamespace(
            get_load_config=lambda: SimpleNamespace(num_layers=1, layer_range=[0])
        )
        manager._weight_module = SimpleNamespace(layer_weights=[[descriptor]])
        manager._s_helper = SimpleNamespace(
            build_from_meta=lambda _: torch.ones((32, 32), dtype=torch.bfloat16)
        )
        manager._working_stream = torch.cuda.current_stream()
        manager._device = "cpu"
        with (
            patch("rtp_llm.model_loader.weight_manager.SharedMemIpcMeta.decode"),
            patch.object(
                descriptor,
                "_split",
                side_effect=AssertionError("NVFP4 updates must fail before splitting"),
            ),
            self.assertRaisesRegex(PermissionError, "restart"),
        ):
            manager.update(
                {
                    "name": "model.layers.0." + descriptor.name,
                    "desc": "test",
                    "method": "shm",
                }
            )
        manager._weights.update_layer_weight.assert_not_called()

    def test_mla_manifest_and_bf16_output_projection_by_role(self):
        checkpoint = torch.arange(12 * 32, dtype=torch.float32).reshape(12, 32)
        expected = checkpoint.T.contiguous()
        for role in (RoleType.PREFILL, RoleType.DECODE):
            with self.subTest(role=role):
                query_cp = role == RoleType.PREFILL
                weights = {
                    weight.name: weight
                    for weight in _manifest(query_cp, role)._mla_weights()
                }
                self.assertIn(W.mla_indexer_qb_w, weights)
                output = weights[W.attn_o_w]
                prepared = output.process_fun([checkpoint])
                actual = output._split({output.name: prepared}, _load_config(1))[
                    output.name
                ]
                reference = expected if query_cp else expected.chunk(2, dim=0)[1]
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    def test_query_cp_value_weight_matches_workspace_consumer(self):
        manifest = _manifest(query_cp=True)
        kv_weights = next(
            weight for weight in manifest._mla_weights() if weight.name == W.mla_kv_b_w
        )
        checkpoint = (
            torch.arange(4 * 16 * 16, dtype=torch.float32).reshape(64, 16).bfloat16()
        )
        expected = checkpoint.view(4, 16, 16)[:, 8:, :].permute(0, 2, 1).contiguous()
        prepared = {
            name: source.process_fun([checkpoint])
            for name, source in kv_weights.sub_weights.items()
        }
        loaded = kv_weights._split(prepared, _load_config(1))
        for name in (W.mla_kv_b_w, W.mla_kc):
            torch.testing.assert_close(loaded[name], prepared[name], rtol=0, atol=0)
        owner = object.__new__(DsaWorkspaceOwner)
        owner.heads, owner.latent_dim, owner.value_dim = 4, 16, 8
        owner.tp_size, owner.prefill_query_cp = 2, True
        owner.value_weights = {}
        owner.bind_value_weights([(0, loaded)])
        torch.testing.assert_close(owner.value_weights[0], expected, rtol=0, atol=0)

    def test_gate_sigmoid_mul_triton_and_mask(self):
        from rtp_llm.models_py.triton_kernels.kimi_k3.activation import gate_sigmoid_mul

        device = torch.device("cuda")
        attn = torch.randn((8, 64), device=device, dtype=torch.bfloat16)
        gate = torch.randn((8, 64), device=device, dtype=torch.bfloat16)
        mask = torch.tensor(
            [True, False, True, True, False, False, True, False], device=device
        )
        expected = attn * gate.sigmoid()
        torch.testing.assert_close(
            gate_sigmoid_mul(attn, gate), expected, rtol=1e-2, atol=1e-2
        )
        masked = gate_sigmoid_mul(attn, gate, valid_mask=mask)
        expected_masked = torch.where(mask[:, None], expected, 0)
        torch.testing.assert_close(masked, expected_masked, rtol=1e-2, atol=1e-2)
        self.assertTrue(torch.equal(masked[~mask], torch.zeros_like(masked[~mask])))

    def test_k3_buffer_reinit_and_stale_finalizer_isolation(self):
        import gc

        from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe import k3_buffer

        class _FakeGroup:
            group_name = "0"

        k3_buffer.clear_mega_k3_caches()
        try:
            g1 = _FakeGroup()
            k1 = k3_buffer._group_cache_key(g1)
            k3_buffer._MEGA_K3_BUF_CACHE[(k1, 1)] = "buf1"
            k3_buffer.clear_mega_k3_caches()

            g2 = _FakeGroup()
            k2 = k3_buffer._group_cache_key(g2)
            self.assertNotEqual(k1, k2)
            k3_buffer._MEGA_K3_BUF_CACHE[(k2, 1)] = "buf2"

            del g1
            gc.collect()
            self.assertEqual(k3_buffer._MEGA_K3_BUF_CACHE[(k2, 1)], "buf2")

            del g2
            gc.collect()
            self.assertNotIn((k2, 1), k3_buffer._MEGA_K3_BUF_CACHE)
        finally:
            k3_buffer.clear_mega_k3_caches()

    def test_causal_conv1d_reserved_block_zero_guard(self):
        from rtp_llm.models_py.triton_kernels.causal_conv1d.causal_conv1d import (
            causal_conv1d_fn,
            causal_conv1d_update,
        )

        device = torch.device("cuda")
        dim, width, seq_len, block_size = 16, 4, 8, 4
        sentinel = float("nan")
        weight = torch.ones((dim, width), device=device, dtype=torch.bfloat16) * 0.25

        # Prefill: prefix_length > 0 with block_map pointing to reserved block 0 (NaN)
        x_prefill = torch.ones(
            (seq_len, dim), device=device, dtype=torch.bfloat16
        ).transpose(0, 1)
        conv_state_prefill = torch.full(
            (4, width - 1, dim), sentinel, device=device, dtype=torch.bfloat16
        ).transpose(1, 2)
        block_map_prefill = torch.zeros((1, 4), device=device, dtype=torch.int32)
        cu_seqlens = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
        prefix_lengths = torch.tensor([block_size], device=device, dtype=torch.int32)
        out_prefill = causal_conv1d_fn(
            x_prefill,
            weight,
            bias=None,
            conv_states=conv_state_prefill,
            query_start_loc=cu_seqlens,
            block_map=block_map_prefill,
            prefix_lengths=prefix_lengths,
            seq_size_per_block=block_size,
            reserved_cache_block_id=0,
        )
        self.assertTrue(torch.isfinite(out_prefill).all())
        self.assertTrue(torch.isnan(conv_state_prefill[0]).all())

        # Decode: block_map pointing to reserved block 0 must neither read NaN nor overwrite block 0
        x_decode = torch.ones(
            (1, 1, dim), device=device, dtype=torch.bfloat16
        ).transpose(1, 2)
        conv_state_decode = torch.full(
            (4, width - 1, dim), sentinel, device=device, dtype=torch.bfloat16
        ).transpose(1, 2)
        block_map_decode = torch.zeros((1, 4), device=device, dtype=torch.int32)
        seq_lengths = torch.tensor([block_size], device=device, dtype=torch.int32)
        out_decode = causal_conv1d_update(
            x_decode,
            conv_state_decode,
            weight,
            bias=None,
            block_map=block_map_decode,
            sequence_lengths=seq_lengths,
            seq_size_per_block=block_size,
            reserved_cache_block_id=0,
        )
        self.assertTrue(torch.isfinite(out_decode).all())
        self.assertTrue(torch.isnan(conv_state_decode[0]).all())

    def test_mla_kv_b_proj_cache_model_scoped_and_scale_aware(self):
        import gc
        import weakref

        from rtp_llm.models_py.modules.kimi_k3.mla import KimiK3MlaImpl

        device = torch.device("cuda")
        w0 = torch.randn((32, 16), device=device, dtype=torch.bfloat16)
        s0 = torch.ones((1,), device=device, dtype=torch.float32)
        w_ref = weakref.ref(w0)
        cache = {}
        impl = object.__new__(KimiK3MlaImpl)
        impl.quant_config = None
        impl._kv_b_proj_cache = cache
        impl.weights = [{W.mla_kv_b_w: w0, W.mla_kv_b_s: s0}]

        p1 = impl._make_kv_b_proj(0)
        self.assertIs(impl._make_kv_b_proj(0), p1)

        # Updating scale invalidates cache entry even with same weight tensor.
        s1 = torch.ones((1,), device=device, dtype=torch.float32)
        impl.weights[0][W.mla_kv_b_s] = s1
        p2 = impl._make_kv_b_proj(0)
        self.assertIsNot(p2, p1)

        # Dropping model-scoped cache releases weight without permanent global retention.
        del p1, p2, impl, cache, w0, s0, s1
        gc.collect()
        self.assertIsNone(w_ref())

    def test_attention_mixin_does_not_shadow_registered_indexer_submodule(self):
        from rtp_llm.models_py.modules.kimi_k3.attention import (
            _KimiK3AttentionQuantization,
        )

        class _DummyDSA(torch.nn.Module, _KimiK3AttentionQuantization):
            def __init__(self):
                super().__init__()
                self.indexer = None
                self.indexer = torch.nn.Identity()

        mod = _DummyDSA()
        self.assertIsNotNone(mod.indexer)
        self.assertIn("indexer", mod._modules)
        self.assertIs(mod.indexer, mod._modules["indexer"])

    def test_nvfp4_weight_reexports_scale_keys_for_projection_loader(self):
        from rtp_llm.models.kimi_k3.nvfp4_tensor import (
            nvfp4_scale_keys as canonical_scale_keys,
        )
        from rtp_llm.models.kimi_k3.nvfp4_weight import (
            ATTENTION_PROJECTION_MODULES,
            nvfp4_scale_keys,
        )

        self.assertIs(nvfp4_scale_keys, canonical_scale_keys)
        self.assertIn("dsa.input", ATTENTION_PROJECTION_MODULES.values())

    def test_kda_fused_recurrent_oob_block_id_and_non_inplace_state(self):
        from rtp_llm.models_py.triton_kernels.kda.fused_recurrent import (
            fused_recurrent_kda_fwd,
        )

        device = torch.device("cuda")
        q = torch.randn((1, 2, 1, 16), device=device, dtype=torch.bfloat16)
        k = torch.randn((1, 2, 1, 16), device=device, dtype=torch.bfloat16)
        v = torch.randn((1, 2, 1, 16), device=device, dtype=torch.bfloat16)
        g = -torch.rand((1, 2, 1, 16), device=device, dtype=torch.float32)
        beta = torch.full((1, 2, 1), 0.1, device=device, dtype=torch.float32)
        cache = torch.zeros((4, 1, 16, 16), device=device, dtype=torch.float32)
        block_map_oob = torch.tensor([[99, 99, 99, 99]], device=device, dtype=torch.int32)
        seq_lens = torch.tensor([2], device=device, dtype=torch.int32)

        with self.assertRaises(AssertionError):
            fused_recurrent_kda_fwd(
                q, k, v, g, beta, scale=0.25, initial_state=cache, block_map=block_map_oob
            )

        out_oob, _ = fused_recurrent_kda_fwd(
            q,
            k,
            v,
            g,
            beta,
            scale=0.25,
            initial_state=cache,
            block_map=block_map_oob,
            sequence_lengths=seq_lens,
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out_oob, torch.zeros_like(out_oob)))

        block_map_ok = torch.tensor([[1, 2, 3, 0]], device=device, dtype=torch.int32)
        out_non_inplace, final_state = fused_recurrent_kda_fwd(
            q,
            k,
            v,
            g,
            beta,
            scale=0.25,
            initial_state=cache,
            inplace_final_state=False,
            block_map=block_map_ok,
            sequence_lengths=seq_lens,
        )
        torch.cuda.synchronize()
        self.assertEqual(tuple(final_state.shape), (1, 1, 16, 16))
        self.assertTrue(torch.isfinite(out_non_inplace).all())
        self.assertTrue(torch.isfinite(final_state).all())

    def test_mla_decode_epilogue_rejects_zero_stride_output(self):
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        device = torch.device("cuda")
        q_latent = torch.zeros((2, 1, 512), device=device, dtype=torch.bfloat16)
        q_pos = torch.zeros((2, 1, 64), device=device, dtype=torch.bfloat16)
        kv_latent = torch.zeros((2, 512), device=device, dtype=torch.bfloat16)
        k_pos = torch.zeros((2, 64), device=device, dtype=torch.bfloat16)
        q_out_broadcast = torch.zeros(
            (1, 1, 576), device=device, dtype=torch.bfloat16
        ).expand(2, 1, 576)
        cache = torch.zeros((1, 64, 576), device=device, dtype=torch.bfloat16)
        slot_mapping = torch.tensor([0, 1], device=device, dtype=torch.long)

        with self.assertRaisesRegex(RuntimeError, "positive outer strides"):
            rtp_llm_ops.mla_decode_q_concat_cache_insert(
                q_latent, q_pos, kv_latent, k_pos, q_out_broadcast, cache, slot_mapping
            )

    def test_request_contract_scalar_float_rejects_str_subclass_and_1d_tensor(self):
        from enum import Enum

        from rtp_llm.config.exceptions import FtRuntimeException
        from rtp_llm.openai.renderers.kimi_k3_request_contract import _scalar_float

        class _StrEnum(str, Enum):
            ONE = "1.0"

        with self.assertRaises(FtRuntimeException):
            _scalar_float("temperature", _StrEnum.ONE)
        with self.assertRaises(FtRuntimeException):
            _scalar_float("temperature", torch.tensor([1.0]))
        with self.assertRaises(FtRuntimeException):
            _scalar_float("temperature", torch.tensor(True))
        self.assertEqual(_scalar_float("temperature", torch.tensor(0.5)), 0.5)

    def test_collective_torch_destroy_clears_mega_moe_jit_warmed_keys(self):
        from unittest.mock import patch

        from rtp_llm.models_py.distributed import collective_torch
        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors import (
            mega_moe,
        )

        mega_moe._MEGA_MOE_JIT_WARMED_KEYS.add(("r3_regression_sentinel",))
        with (
            patch("torch.distributed.get_rank", return_value=0),
            patch("torch.distributed.destroy_process_group"),
            patch("torch.distributed.is_initialized", return_value=False),
        ):
            collective_torch.destroy_distributed_environment()
        self.assertNotIn(
            ("r3_regression_sentinel",), mega_moe._MEGA_MOE_JIT_WARMED_KEYS
        )

    def test_normalize_cuda_device_resolves_unindexed_cuda(self):
        from rtp_llm.models_py.distributed.custom_tp_collectives import (
            _normalize_cuda_device,
        )

        resolved = _normalize_cuda_device("cuda")
        self.assertEqual(resolved, torch.device("cuda", torch.cuda.current_device()))
        self.assertEqual(_normalize_cuda_device("cpu"), torch.device("cpu"))

    def test_linear_ops_is_f16_linear_accepts_fp32_indexer_weights_proj(self):
        from rtp_llm.models_py.modules.factory.linear.impl.cuda.f16_linear import (
            CudaF16Linear,
        )
        from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear import (
            CudaFp8GEMMLinear,
        )
        from rtp_llm.models_py.modules.factory.linear.linear_base import LinearBase
        from rtp_llm.models_py.modules.kimi_k3.linear_ops import (
            is_f16_linear,
            is_fp8_gemm_linear,
        )

        class _OtherFp8Linear(LinearBase):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.weight = torch.zeros((8, 16), dtype=torch.float8_e4m3fn)
                self.weight_scales = torch.ones((1, 1), dtype=torch.int32)
                self.bias = None

            def forward(self, input: torch.Tensor) -> torch.Tensor:
                return input

            @classmethod
            def can_handle(cls, *args, **kwargs) -> bool:
                return False

        fp32_proj = CudaF16Linear(
            torch.zeros((8, 16), device="cuda", dtype=torch.float32)
        )
        bf16_proj = CudaF16Linear(
            torch.zeros((8, 16), device="cuda", dtype=torch.bfloat16)
        )
        other_fp8 = _OtherFp8Linear()
        real_fp8 = object.__new__(CudaFp8GEMMLinear)

        self.assertTrue(is_f16_linear(fp32_proj))
        self.assertTrue(is_f16_linear(bf16_proj))
        self.assertFalse(is_f16_linear(other_fp8))
        self.assertFalse(is_f16_linear(real_fp8))
        self.assertFalse(is_fp8_gemm_linear(other_fp8))
        self.assertTrue(is_fp8_gemm_linear(real_fp8))
        self.assertFalse(is_fp8_gemm_linear(fp32_proj))

    def test_destroy_hook_exception_does_not_abort_distributed_teardown(self):
        from unittest.mock import patch

        from rtp_llm.models_py.distributed import collective_torch

        ran = []

        def broken_hook():
            raise RuntimeError("boom")

        def trailing_hook():
            ran.append("ok")

        collective_torch.register_destroy_hook(broken_hook)
        collective_torch.register_destroy_hook(trailing_hook)
        try:
            with (
                patch("torch.distributed.get_rank", return_value=0),
                patch("torch.distributed.destroy_process_group"),
                patch("torch.distributed.is_initialized", return_value=False),
            ):
                collective_torch.destroy_distributed_environment()
            self.assertEqual(ran, ["ok"])
        finally:
            collective_torch._destroy_hooks[:] = [
                h
                for h in collective_torch._destroy_hooks
                if h not in (broken_hook, trailing_hook)
            ]

    def test_kimi_k3_latent_moe_rejects_auto_strategy(self):
        from unittest.mock import patch

        from rtp_llm.models.kimi_k3.kimi_k3 import KimiK3ModelConfig
        from rtp_llm.models.kimi_k3.kimi_k3_weight import KimiK3WeightNames as K3W
        from rtp_llm.models_py.modules.kimi_k3.moe import KimiK3LatentMoE
        from rtp_llm.ops import MoeConfig, ParallelismConfig, RoleType

        hidden = 16
        inter = 8
        latent = 8
        experts = 4
        weights = {
            K3W.MOE_GATE: torch.zeros((experts, hidden), dtype=torch.bfloat16),
            K3W.MOE_CORRECTION_BIAS: torch.zeros((experts,), dtype=torch.float32),
            K3W.MOE_ROUTED_DOWN: torch.zeros((latent, hidden), dtype=torch.bfloat16),
            K3W.MOE_ROUTED_UP: torch.zeros((hidden, latent), dtype=torch.bfloat16),
            K3W.MOE_SHARED_GATE_UP: torch.zeros(
                (2 * inter, hidden), dtype=torch.bfloat16
            ),
            K3W.MOE_SHARED_DOWN: torch.zeros((inter, hidden), dtype=torch.bfloat16),
        }
        config = KimiK3ModelConfig()
        config.hidden_size = hidden
        config.inter_size = inter
        config.moe_k = 2
        config.moe_n_group = 1
        config.moe_topk_group = 1
        config.has_moe_norm = True
        config.routed_scaling_factor = 1.0
        config.expert_num = experts
        config.moe_inter_size = inter
        config.layernorm_eps = 1e-5
        config.is_mtp = False
        config.max_seq_len = 64
        config.moe_prefill_max_tokens_per_rank = 64
        config.k3_runtime_config = SimpleNamespace(
            activation_situ_beta=4.0,
            activation_situ_linear_beta=25.0,
            routed_expert_hidden_size=latent,
            latent_moe_use_norm=False,
        )
        parallel = ParallelismConfig()
        parallel.role_type = RoleType.PDFUSION
        parallel.tp_size = parallel.ep_size = parallel.world_size = 1
        moe_config = MoeConfig()
        self.assertEqual(moe_config.moe_strategy, "auto")
        with (
            patch(
                "rtp_llm.models_py.modules.kimi_k3.moe.LinearFactory.create_linear_from_weights",
                return_value=torch.nn.Identity(),
            ),
            self.assertRaisesRegex(
                ValueError,
                "K3 native MXFP4 requires --moe_strategy mega_moe or mega_moe_se, got 'auto'",
            ),
        ):
            KimiK3LatentMoE(
                config,
                parallel,
                weights,
                layer_idx=0,
                moe_config=moe_config,
                hardware=None,
                moe_capacity=64,
            )


if __name__ == "__main__":
    unittest.main()
