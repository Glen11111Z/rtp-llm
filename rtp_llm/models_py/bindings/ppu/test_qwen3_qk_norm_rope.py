"""PPU parity with FlashInfer and FA3, including the BF16 boundary before RoPE."""

import unittest

import torch

from rtp_llm.device.device_type import DeviceType, get_device_type


@unittest.skipUnless(get_device_type() == DeviceType.Ppu, "requires PPU")
class Qwen3QkRopeTest(unittest.TestCase):
    def setUp(self):
        from librtp_compute_ops.rtp_llm_ops import try_qwen3_qk_norm_rope_

        self.op = try_qwen3_qk_norm_rope_
        torch.manual_seed(733)
        self.qw = (torch.randn(128) * 0.13 + 1).bfloat16().cuda()
        self.kw = (torch.randn(128) * 0.21 + 1).bfloat16().cuda()
        angle = torch.outer(torch.arange(2048), 1e6 ** (-torch.arange(64).float() / 64))
        self.cache = torch.cat([angle.cos(), angle.sin()], dim=1).cuda()

    def test_packed(self):
        import flashinfer

        for rows in (1, 6, 38, 512, 2048, 4097, 8193):
            x = torch.randn(rows, 4096, dtype=torch.bfloat16, device="cuda")
            x[0, :128].zero_()
            pos = torch.randint(2048, (rows + 7,), dtype=torch.int32, device="cuda")
            pos[rows - 1] = 2047
            ref = x.clone()
            q, k, _ = ref.view(rows, 32, 128).split((16, 8, 8), dim=1)
            for t, gamma in ((q, self.qw), (k, self.kw)):
                flashinfer.norm.rmsnorm(t, gamma, eps=1e-6, out=t, enable_pdl=False)
            flashinfer.rope._apply_rope_pos_ids_cos_sin_cache(
                q=q, k=k, q_rope=q, k_rope=k, cos_sin_cache=self.cache,
                pos_ids=pos[:rows], interleave=False,
            )
            self.assertTrue(self.op(x, self.qw, self.kw, self.cache, pos, 1e-6))
            self.assertTrue(torch.equal(x, ref), f"rows={rows}")

    def test_page_append_and_rejection(self):
        from librtp_compute_ops.rtp_llm_ops import try_qwen3_qk_norm_rope_kv_ as append

        def ids(values):
            return torch.tensor(values, device="cuda", dtype=torch.int32)

        for size in (16, 17, 32, 48, 64, 128):
            raw = torch.randn(5, 4096, device="cuda", dtype=torch.bfloat16)
            ref = raw.clone()
            pos = ids([size - 1, size, size + 1, 0, 1, -1])
            self.assertTrue(self.op(ref, self.qw, self.kw, self.cache, pos, 1e-6))
            pages = torch.randn(6, 2, 8, size, 128, dtype=torch.bfloat16, device="cuda")
            expected = pages.clone()
            packed = ref.view(-1, 32, 128)
            args = (raw, self.qw, self.kw, self.cache, pos, 1e-6, pages)
            indices = (ids([0, 0, 0, 1, 1, -1]), ids([0, 2, 3]), ids([4, 2, 0]))
            before = raw.clone()
            self.assertFalse(append(*args[:-1], pages[:, :, :, :0], *indices))
            self.assertFalse(append(*args, indices[0][:4], *indices[1:]))
            self.assertTrue(torch.equal(raw, before) and torch.equal(expected, pages))
            for row, (page, offset) in enumerate([(4, size-1), (2, 0), (2, 1), (0, 0), (0, 1)]):
                expected[page, :, :, offset, :] = packed[row, 16:].view(2, 8, 128)
            self.assertTrue(append(*args, *indices))
            self.assertTrue(torch.equal(raw, ref))
            self.assertTrue(torch.equal(pages, expected))

    def test_prefill_adapter_writes_once(self):
        from types import SimpleNamespace as NS
        from unittest.mock import Mock
        from rtp_llm.models_py.model_desc.qwen3_ppu_int8_attention import (
            supports_prefill,
            try_qwen3_prefill_qk_rope,
        )
        from rtp_llm.models_py.modules.factory.attention.cuda_impl import py_flashinfer_mha as fi
        from rtp_llm.models_py.modules.factory.attention.ppu_impl.fa3_mha import (
            FA3PrefillPagedImpl,
        )

        def ids(*values):
            return torch.tensor(values, device="cuda", dtype=torch.int32)

        params = NS(positions_d=ids(0), batch_indice_d=ids(0),
                    decode_page_indptr_d=ids(0, 1), page_indice_d=ids(0))
        norm = NS(head_num=16, kv_head_num=8, size_per_head=128,
                  q_weight=self.qw, k_weight=self.kw, eps=1e-6)
        rope = object.__new__(fi.MhaRotaryEmbeddingOp)
        rope.num_heads, rope.num_kv_heads, rope.head_size = 16, 8, 128
        rope.params, rope.cos_sin_cache, rope.is_neox_style = params, self.cache, False
        raw = torch.randn(1, 4096, device="cuda", dtype=torch.bfloat16)
        ref = raw.clone()
        self.assertTrue(self.op(ref, self.qw, self.kw, self.cache, params.positions_d, norm.eps))
        for cls, count in (
            (fi.PyFlashinferPrefillImpl, 4),
            (fi.PyFlashinferPagedPrefillImpl, 2),
            (FA3PrefillPagedImpl, 2),
        ):
            attn = object.__new__(cls)
            attn.rope_impl, attn.rope_params, attn.need_rope_kv_cache = rope, params, True
            attn.attn_inputs = NS(is_prefill=True, is_cuda_graph=False)
            attn.attn_configs = NS(kv_cache_dtype=None, dtype=torch.bfloat16)
            self.assertTrue(supports_prefill(attn))
            if cls is FA3PrefillPagedImpl:
                for key, value in (
                    ("is_target_verify", True),
                    ("prefill_cuda_graph_copy_params", object()),
                    ("sequence_lengths", ids(1)),
                ):
                    setattr(attn.attn_inputs, key, value)
                    self.assertFalse(supports_prefill(attn))
                    delattr(attn.attn_inputs, key)
            pages = torch.zeros(1, 2, 8, 16, 128, device="cuda", dtype=torch.bfloat16)
            cache = NS(kv_cache_base=pages)
            for custom in (False, True):
                events = []
                writer = object.__new__(fi.KVCacheWriteOp)
                writer.params = params
                if custom:
                    writer.forward = lambda k, v, c: events.append("write")
                attn.kv_cache_write_op = writer
                attn.write_cache_store_impl = lambda c: events.append("store")
                attn.fmha_impl = Mock()
                attn.fmha_impl.forward.side_effect = lambda *args: events.append("attention") or args[0]
                x = raw.clone()
                pages.zero_()
                q = try_qwen3_prefill_qk_rope(attn, x, norm, cache)
                self.assertIsNotNone(q, cls.__name__)
                self.assertTrue(torch.equal(q, ref.view(1, 32, 128)[:, :16]))
                self.assertEqual(events, (["write"] if custom else []) + ["store", "attention"])
                self.assertEqual(len(attn.fmha_impl.forward.call_args.args), count)
                if custom:
                    self.assertEqual(torch.count_nonzero(pages).item(), 0)
                else:
                    self.assertTrue(torch.equal(pages[0, :, :, 0], ref[:, 2048:].view(2, 8, 128)))
            attn.attn_inputs.is_cuda_graph = True
            x = raw.clone()
            self.assertIsNone(try_qwen3_prefill_qk_rope(attn, x, norm, cache))
            self.assertTrue(torch.equal(x, raw))
        hybrid = object.__new__(fi.PyFlashinferHybridPrefillImpl)
        self.assertIsNone(try_qwen3_prefill_qk_rope(hybrid, raw, norm, cache))

    @staticmethod
    def fa3_case(lengths, prefixes):
        from itertools import accumulate

        from rtp_llm.models_py.modules.factory.attention.ppu_impl.fa3_mha import (
            FA3PrefillPagedImpl,
        )
        from rtp_llm.ops import AttentionConfigs, KvCacheDataType, RopeStyle
        from rtp_llm.ops.compute_ops import PyAttentionInputs, get_typemeta

        config = AttentionConfigs()
        config.head_num, config.kv_head_num, config.size_per_head = 16, 8, 128
        config.tokens_per_block = config.kernel_tokens_per_block = 64
        config.dtype, config.kv_cache_dtype = torch.bfloat16, KvCacheDataType.BASE
        config.need_rope_kv_cache = config.is_causal = True
        config.max_seq_len = 4096
        config.rope_config.style = RopeStyle.Base
        config.rope_config.dim, config.rope_config.base = 128, 1000000
        config.rope_config.max_pos = config.max_seq_len
        inputs = PyAttentionInputs()
        inputs.is_prefill, inputs.is_cuda_graph = True, False
        inputs.input_lengths = torch.tensor(lengths, dtype=torch.int32)
        inputs.prefix_lengths = torch.tensor(prefixes, dtype=torch.int32)
        inputs.sequence_lengths = torch.empty(0, dtype=torch.int32)
        inputs.cu_seqlens = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32)
        inputs.cu_seqlens_device = inputs.cu_seqlens.cuda()
        totals = inputs.input_lengths + inputs.prefix_lengths
        inputs.context_total_kv_length = int(totals.sum())
        width = (int(totals.max()) + 63) // 64
        pages = width * len(lengths)
        table = torch.arange(pages, 0, -1, dtype=torch.int32).view(-1, width)
        if prefixes == [64, 64]:
            table[1, 0] = table[0, 0]
        inputs.kv_cache_kernel_block_id = table
        inputs.kv_cache_kernel_block_id_device = table.cuda()
        inputs.dtype = get_typemeta(torch.zeros(1, dtype=config.dtype))
        return FA3PrefillPagedImpl(config, inputs), pages + 1

    def test_fa3_paged_prefill_parity(self):
        from unittest.mock import patch

        from rtp_llm.models_py.model_desc.qwen3_ppu_int8_attention import (
            try_qwen3_prefill_qk_rope,
        )
        from rtp_llm.models_py.modules.base.cuda.norm import FusedQKRMSNorm
        from rtp_llm.ops.compute_ops import LayerKVCache

        norm = FusedQKRMSNorm(self.qw, self.kw, 16, 8)
        # Include a partially filled page, a shared read-only prefix, and the
        # projection scratch boundary. Page zero is a canary, never a write target.
        for lengths, prefixes in (
            ([38], [0]),
            ([3, 66], [63, 0]),
            ([7, 65], [64, 64]),
            ([1024, 1024], [0, 0]),
            ([1024, 1025], [0, 64]),
        ):
            with self.subTest(lengths=lengths, prefixes=prefixes):
                attn, num_pages = self.fa3_case(lengths, prefixes)
                raw = torch.randn(sum(lengths), 4096, device="cuda", dtype=torch.bfloat16)
                ref, actual = LayerKVCache(), LayerKVCache()
                ref.kv_cache_base = torch.randn(
                    num_pages, 2, 8, 64, 128, device="cuda", dtype=torch.bfloat16
                )
                actual.kv_cache_base = ref.kv_cache_base.clone()
                expected = attn.forward(norm(raw.clone()), ref).clone()
                # A second write could be idempotent, so check the call as well.
                with patch.object(
                    type(attn.kv_cache_write_op), "forward",
                    side_effect=AssertionError("unexpected separate KV write"),
                ):
                    result = try_qwen3_prefill_qk_rope(attn, raw, norm, actual)
                self.assertIsNotNone(result)
                self.assertTrue(torch.equal(actual.kv_cache_base, ref.kv_cache_base))
                self.assertTrue(torch.equal(result, expected))

    def test_zw610e_plan_integer_parity(self):
        from librtp_compute_ops.rtp_llm_ops import AcblasLtInt8Gemm

        ws = torch.empty(1 << 20, device="cuda", dtype=torch.uint8)
        for k, n in [(1024, 4096), (2048, 1024), (1024, 6144), (3072, 1024)]:
            w = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
            for m in (64, 80, 112, 128, 144, 192, 208, 256, 320, 384, 448, 512,
                      576, 640, 704, 768, 832, 896, 960, 1024):
                a = torch.randint(-127, 128, (m, k), device="cuda", dtype=torch.int8)
                ref = torch.empty(m, n, device="cuda", dtype=torch.int32)
                out = torch.empty_like(ref)
                default = AcblasLtInt8Gemm(a, w, ref, ws, 0)
                candidate = AcblasLtInt8Gemm(a, w, out, ws, -2)
                default.run_gemm()
                candidate.run_gemm()
                self.assertTrue(torch.equal(ref, out), (k, n, m))
                if m in (64, 832, 960, 1024):
                    self.assertEqual(default.algo(), candidate.algo())

    def test_next_projection(self):
        from librtp_compute_ops.rtp_llm_ops import AcblasLtInt8Gemm

        ws = torch.empty(1 << 20, device="cuda", dtype=torch.uint8)
        bias = torch.Tensor()

        def linear(n, k):
            weight = torch.randint(-64, 64, (n, k), device="cuda", dtype=torch.int8)
            return AcblasLtInt8Gemm(weight, ws, 0), torch.rand(n, device="cuda") * 0.005

        o, oscale = linear(1024, 2048)
        up, uscale = linear(6144, 1024)
        down, dscale = linear(1024, 3072)
        qkv, qscale = linear(4096, 1024)
        norm = torch.randn(1024, device="cuda", dtype=torch.bfloat16)
        gamma = torch.randn_like(norm)
        for m in (1, 38, 257, 641, 2049, 4096):
            a = torch.randn(m, 2048, device="cuda", dtype=torch.bfloat16)
            r = torch.randn(m, 1024, device="cuda", dtype=torch.bfloat16)
            a[0].zero_()
            args = (o, up, a, oscale, bias, r, norm, 1e-6, uscale, bias, dscale, bias, ws)
            ref = down.mlp_block_from_attn(*args)
            projected = qkv.forward_rmsnorm_bf16(ref, gamma, 1e-6, qscale, bias, ws)
            h, y = down.mlp_block_from_attn_next(*args, qkv, gamma, 1e-6, qscale)
            self.assertTrue(torch.equal(h, ref) and torch.equal(y, projected), f"m={m}")

        # Compare a final partial segment, padded rows and a third segment
        # against the previous explicit cat path. Include the last-layer exit.
        for m, cap in [
            (129, 128), (641, 320), (2049, 2048), (2080, 2048), (4096, 2048),
            (4097, 2048), (4128, 2048), (8193, 2048),
        ]:
            a = torch.randn(m, 2048, device="cuda", dtype=torch.bfloat16)
            r = torch.randn(m, 1024, device="cuda", dtype=torch.bfloat16)
            projected = torch.cat([
                qkv.forward_rmsnorm_bf16(v, gamma, 1e-6, qscale, bias, ws)
                for v in r.split(cap)
            ])
            self.assertTrue(torch.equal(
                projected, qkv.qwen3_chunked_qkv(r, gamma, 1e-6, qscale, ws, cap)
            ))
            pieces = [
                down.mlp_block_from_attn_next(
                    o, up, x, oscale, bias, v, norm, 1e-6, uscale, bias, dscale, bias, ws,
                    qkv, gamma, 1e-6, qscale,
                ) for x, v in zip(a.split(cap), r.split(cap))
            ]
            ref, ref_qkv = [torch.cat(group) for group in zip(*pieces)]
            args = (o, up, a, oscale, r, norm, 1e-6, uscale, dscale, ws, cap)
            h, y = down.qwen3_chunked_block(*args, qkv, gamma, 1e-6, qscale)
            self.assertTrue(torch.equal(h, ref) and torch.equal(y, ref_qkv), f"m={m}")
            h, y = down.qwen3_chunked_block(*args, None, bias, 0.0, bias)
            self.assertTrue(torch.equal(h, ref) and y.numel() == 0)
        with self.assertRaises(RuntimeError):
            qkv.qwen3_chunked_qkv(r, gamma, 1e-6, qscale, ws, 0)

    def test_reject_before_write(self):
        x = torch.randn(2, 4096, device="cuda", dtype=torch.bfloat16)
        original = x.clone()
        pos = torch.zeros(2, device="cuda", dtype=torch.int32)
        for data, weight, cache, ids in (
            (x[:, :-1], self.qw, self.cache, pos),
            (x, self.qw.float(), self.cache, pos),
            (x, self.qw, self.cache[:, :64], pos),
            (x, self.qw, self.cache, pos[:1]),
            (x, self.qw, self.cache, pos.long()),
        ):
            self.assertFalse(self.op(data, weight, self.kw, cache, ids, 1e-6))
            self.assertTrue(torch.equal(x, original))


if __name__ == "__main__":
    unittest.main()
