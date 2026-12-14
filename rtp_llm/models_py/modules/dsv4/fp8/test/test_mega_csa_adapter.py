"""Unit tests for MegaCSAAdapter geometry/ABI checks, weights, and MQA schedule dispatch."""

from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import rtp_kernel
import torch

from rtp_llm.models_py.modules.dsv4.fp8.decode import mega_weights as mw
from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_adapter import MegaCSAAdapter
from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_runtime import (
    _EXTENSION_SYMBOLS_BY_COMPONENT,
    MegaCSARuntime,
    _runtime_unavailable_reason,
)
from rtp_llm.models_py.modules.dsv4.fp8.test import mega_attention_test_utils as mu
from rtp_llm.utils.model_weight import W


class MegaCSAWeightsAndRuntimeTest(unittest.TestCase):
    def test_weights_layout_scales_geometry_and_abi_checks(self) -> None:
        packed = mw.MegaCSAWeights.from_layer_weights(mu.make_meta_layer_weights("csa"))
        self.assertEqual(
            (
                tuple(packed.front_fp8.shape),
                tuple(packed.front_sf.shape),
                tuple(packed.front_bf16.shape),
                tuple(packed.wq_b_fp8.shape),
                tuple(packed.wq_b_sf.shape),
                packed.front_sf.dtype,
            ),
            (
                (2048, mw.DIM),
                (16, 56),
                (2624, mw.DIM),
                (73728, mw.Q_LORA_RANK),
                (576, 12),
                torch.float8_e8m0fnu,
            ),
        )
        weights = mu.make_meta_layer_weights("csa")
        scales = {
            W.v4_attn_wq_a_s: mu.ue8m0_scale((12, 56), None, 0),
            W.v4_attn_wkv_s: mu.ue8m0_scale((4, 56), None, 1),
            W.v4_attn_wq_b_s: mu.ue8m0_scale((512, 12), None, 2),
            W.v4_indexer_wq_b_s: mu.ue8m0_scale((64, 12), None, 3),
        }
        weights.update(scales)
        raw_p = mw.MegaCSAWeights.from_layer_weights(weights)
        weights.update({k: mu.pack_deepgemm_scale(v) for k, v in scales.items()})
        dg_p = mw.MegaCSAWeights.from_layer_weights(weights)
        exp_f = torch.cat((scales[W.v4_attn_wq_a_s], scales[W.v4_attn_wkv_s]), 0).view(
            torch.uint8
        )
        exp_q = torch.cat(
            (scales[W.v4_indexer_wq_b_s], scales[W.v4_attn_wq_b_s]), 0
        ).view(torch.uint8)
        for p in (raw_p, dg_p):
            self.assertTrue(
                torch.equal(p.front_sf.view(torch.uint8), exp_f)
                and torch.equal(p.wq_b_sf.view(torch.uint8), exp_q)
            )
        self.assertEqual(
            mw._cat_rows(
                "rows", (torch.tensor([[1.0], [2.0]]), torch.tensor([[3.0]])), (3, 1)
            )
            .flatten()
            .tolist(),
            [1.0, 2.0, 3.0],
        )

        attn = SimpleNamespace(
            tp_size=2,
            tp_rank=0,
            compress_ratio=4,
            dim=mw.DIM,
            q_lora_rank=mw.Q_LORA_RANK,
            n_heads=mw.MAIN_HEADS,
            head_dim=mw.HEAD_DIM,
            rope_head_dim=mw.ROPE_DIM,
            n_groups=mw.O_GROUPS,
            o_lora_rank=mw.O_LORA_RANK,
            indexer=SimpleNamespace(n_heads=mw.INDEX_HEADS, head_dim=mw.INDEX_HEAD_DIM),
        )
        with self.assertRaisesRegex(ValueError, "tp_size=2"):
            MegaCSAAdapter._validate_geometry(SimpleNamespace(attn=attn))
        syms = (
            "geometry_csa",
            "hc_reduce_fuse_out",
            "front_mixed_gemm_csa",
            "wq_b_proj_gemm_merged_csa",
            "mqa_logits_fp8_decode_out",
            "mla_o_inv_rope_quant",
        )
        old_abi = SimpleNamespace(
            **{n: (lambda: {}) if n == "geometry_csa" else (lambda: None) for n in syms}
        )
        ad = MegaCSAAdapter.__new__(MegaCSAAdapter)
        ad._runtime_checked = False
        with (
            patch.object(rtp_kernel, "dsv4_mega", old_abi, create=True),
            patch("torch.cuda.get_device_capability", return_value=(10, 3)),
        ):
            with self.assertRaisesRegex(RuntimeError, "ABI is incompatible"):
                ad._require_runtime(torch.device("cuda:0"))


class MegaCSARuntimeTest(unittest.TestCase):
    def test_mqa_schedule_dispatches_restored_legacy_metadata_on_sm100_and_sm103(
        self,
    ) -> None:
        from rtp_llm.models_py.utils import legacy_mqa

        modern_sched = torch.ones((2, 2), dtype=torch.int32)
        legacy_sched = torch.full((2, 2), 2, dtype=torch.int32)
        fake_deep_gemm = SimpleNamespace(
            get_num_sms=lambda: 148,
            get_paged_mqa_logits_metadata=MagicMock(return_value=modern_sched),
            get_legacy_paged_mqa_logits_metadata=MagicMock(return_value=legacy_sched),
        )
        context_lens = torch.tensor([[64, 128], [256, 512]], dtype=torch.int32)

        with (
            patch.dict(sys.modules, {"deep_gemm": fake_deep_gemm}),
            patch.object(legacy_mqa, "_device_capability", return_value=(10, 0)),
        ):
            runtime = MegaCSARuntime()
            got = runtime.mqa_schedule(context_lens, 64)
            self.assertIs(got, legacy_sched)
            fake_deep_gemm.get_legacy_paged_mqa_logits_metadata.assert_called_once()
            fake_deep_gemm.get_paged_mqa_logits_metadata.assert_not_called()
            call_kwargs = (
                fake_deep_gemm.get_legacy_paged_mqa_logits_metadata.call_args.kwargs
            )
            self.assertEqual(call_kwargs["indices"].tolist(), [0, 0, 1, 1])

            with self.assertRaisesRegex(
                ValueError, "Unsupported group-128 MQA page size"
            ):
                runtime.mqa_schedule(context_lens, 16)

        fake_deep_gemm.get_paged_mqa_logits_metadata.reset_mock()
        fake_deep_gemm.get_legacy_paged_mqa_logits_metadata.reset_mock()
        with (
            patch.dict(sys.modules, {"deep_gemm": fake_deep_gemm}),
            patch.object(legacy_mqa, "_device_capability", return_value=(10, 3)),
        ):
            runtime = MegaCSARuntime()
            got = runtime.mqa_schedule(context_lens, 64)
            self.assertIs(got, legacy_sched)
            fake_deep_gemm.get_legacy_paged_mqa_logits_metadata.assert_called_once()
            fake_deep_gemm.get_paged_mqa_logits_metadata.assert_not_called()

        fake_deep_gemm.get_paged_mqa_logits_metadata.reset_mock()
        fake_deep_gemm.get_legacy_paged_mqa_logits_metadata.reset_mock()
        with patch.dict(sys.modules, {"deep_gemm": fake_deep_gemm}), patch.object(
            legacy_mqa, "_device_capability", return_value=(12, 0)
        ):
            runtime = MegaCSARuntime()
            got = runtime.mqa_schedule(context_lens, 64)
            self.assertIs(got, modern_sched)
            fake_deep_gemm.get_paged_mqa_logits_metadata.assert_called_once()
            fake_deep_gemm.get_legacy_paged_mqa_logits_metadata.assert_not_called()

    def test_runtime_unavailable_reason_accepts_restored_sm100_and_sm103(
        self,
    ) -> None:
        from rtp_llm.models_py.utils import legacy_mqa

        fake_ext = SimpleNamespace(
            **{
                sym: (lambda *_args, **_kwargs: None)
                for sym in _EXTENSION_SYMBOLS_BY_COMPONENT["csa"]
            }
        )
        no_metadata = SimpleNamespace(
            get_num_sms=lambda: 148,
            tf32_hc_prenorm_gemm=MagicMock(),
        )
        restored_only = SimpleNamespace(
            get_num_sms=lambda: 148,
            get_legacy_paged_mqa_logits_metadata=MagicMock(),
            tf32_hc_prenorm_gemm=MagicMock(),
        )
        restored_and_modern = SimpleNamespace(
            get_num_sms=lambda: 148,
            get_paged_mqa_logits_metadata=MagicMock(),
            get_legacy_paged_mqa_logits_metadata=MagicMock(),
            tf32_hc_prenorm_gemm=MagicMock(),
        )

        for cc in ((10, 0), (10, 3)):
            with (
                self.subTest(cc=cc),
                patch.object(rtp_kernel, "dsv4_mega", fake_ext, create=True),
                patch("torch.cuda.get_device_capability", return_value=cc),
                patch.object(legacy_mqa, "_device_capability", return_value=cc),
            ):
                for wheel in (restored_only, restored_and_modern):
                    with patch.dict(sys.modules, {"deep_gemm": wheel}):
                        reason, dm = _runtime_unavailable_reason(
                            torch.device("cuda:0"), ("csa",)
                        )
                        self.assertIsNone(reason)
                        self.assertIs(dm, fake_ext)
                with patch.dict(sys.modules, {"deep_gemm": no_metadata}):
                    reason, dm = _runtime_unavailable_reason(
                        torch.device("cuda:0"), ("csa",)
                    )
                    self.assertIn("get_paged_mqa_logits_metadata", reason or "")
                    self.assertIsNone(dm)


if __name__ == "__main__":
    unittest.main()
