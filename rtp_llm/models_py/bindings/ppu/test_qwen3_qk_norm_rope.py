"""PPU parity with FlashInfer, including the BF16 boundary before RoPE."""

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
