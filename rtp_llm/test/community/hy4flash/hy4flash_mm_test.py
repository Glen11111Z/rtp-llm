"""Hy4-flash multimodal CPU unit tests: processor, merger, M-RoPE, and ViT loader."""

import io
import json
import os
import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.multimodal.multimodal_mixins.hy4flash import hy4flash_processor as proc
from rtp_llm.multimodal.multimodal_mixins.hy4flash import hy4flash_vision as vis
from rtp_llm.ops import MMPreprocessConfig, MultimodalInput
from rtp_llm.utils.base_model_datatypes import MMUrlType
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as tvF_v1
from torchvision.transforms.v2 import functional as tvF_v2

MCFG = dict(
    hidden_size=8,
    spatial_merge_size=2,
    out_hidden_size=16,
    hidden_act="gelu",
    rms_norm_eps=1e-5,
)


def _cl(a, b, tol=1e-6):
    torch.testing.assert_close(a, b, atol=tol, rtol=tol)


def _rn(x, rh, rw, mean, std, v1=False):
    fn = tvF_v1.resize if v1 else tvF_v2.resize
    v = (
        fn(x, [rh, rw], interpolation=InterpolationMode.BICUBIC, antialias=True).float()
        / 255.0
    )
    sh = (-1, 1, 1) if v.dim() == 3 else (1, -1, 1, 1)
    return (v - torch.tensor(mean).view(*sh)) / torch.tensor(std).view(*sh)


def _ref_patch(vals, rh, rw, c):
    # vals: (1, T, C, rh, rw)
    nf, ch = vals.shape[1], vals.shape[2]
    p, m, tp = c.patch_size, c.merge_size, c.temporal_patch_size
    if pad := -nf % tp:
        vals = torch.cat((vals, vals[:, -1:].expand(-1, pad, -1, -1, -1)), 1)
        nf += pad
    gt, gh, gw = nf // tp, rh // p, rw // p
    pt = vals.view(1, gt, tp, ch, gh // m, m, p, gw // m, m, p).permute(
        0, 1, 4, 5, 7, 8, 3, 2, 6, 9
    )
    return pt.reshape(gt * gh * gw, ch * tp * p * p), torch.tensor(
        [[gt, gh, gw]], dtype=torch.long
    )


def _aimg(h, w, off=0):
    arr = ((np.arange(w * h * 3, dtype=np.uint32).reshape(h, w, 3) + off) % 256).astype(
        np.uint8
    )
    return Image.fromarray(arr, "RGB")


def _ref_vpos(st, g, sm=2):
    gt, gh, gw = g[0], g[1] // sm, g[2] // sm
    pt = torch.arange(gt) * max(gh, gw + 1)
    tg, hg, wg = torch.meshgrid(
        pt, torch.arange(gh), torch.arange(gw + 1), indexing="ij"
    )
    return torch.stack([tg, hg + tg, wg + tg], 0).reshape(3, -1) + st


def _ref_mrg(sd, hs, sz, eps):
    h, w, dt = sz[0], sz[1], hs.dtype
    xf = hs.float()
    hs = sd["norm.weight"] * (
        xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    ).to(dt)
    hs = hs.reshape(-1, h, w, hs.shape[-1]).permute(0, 3, 1, 2)
    h1 = F.gelu(F.conv2d(hs, sd["proj.0.weight"], sd["proj.0.bias"], stride=2))
    hs = F.conv2d(h1, sd["proj.2.weight"], sd["proj.2.bias"])
    b, c, hh, _ = hs.shape
    nl = sd["image_newline"].reshape(1, c, 1, 1).expand(b, c, hh, 1).to(dt)
    return torch.cat([hs, nl], -1).reshape(b, c, -1).permute(0, 2, 1).reshape(1, -1, c)


def _asm(n, locs, mps):
    res, np_, ni, mi = torch.zeros(n, 3, dtype=torch.int32), 0, 0, 0
    while np_ < n:
        if mi >= len(locs) or np_ < locs[mi]:
            res[np_], np_, ni = ni, np_ + 1, ni + 1
        else:
            mp = mps[mi]
            res[np_ : np_ + mp.shape[0]] = mp + ni
            np_, mi = np_ + mp.shape[0], mi + 1
            ni = int(res[np_ - 1].max()) + 1
    return res, ni


def _vids(g):
    ns = SimpleNamespace(spatial_merge_size=2)
    return vis.Hy4FlashVisionEmbedding.get_position_ids(
        ns, torch.tensor([g], dtype=torch.long)
    )[0]


def _fake_av(streams, gen):
    class _C:
        def __init__(self):
            self.streams = SimpleNamespace(video=streams)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def decode(self, video=0):
            assert video == 0
            return gen()

    return SimpleNamespace(open=lambda data: _C())


def _to_chw(img):
    return (
        torch.from_numpy(np.asarray(img, dtype=np.uint8)).permute(2, 0, 1).contiguous()
    )


class Hy4ProcessorAndResizeTest(unittest.TestCase):
    def test_resize_grids_tokens_preprocess_and_config(self):
        eq, c = self.assertEqual, proc.Hy4ProcessorConfig()

        def _sr(h, w, lo=4096):
            return proc.smart_resize(h, w, 32, lo, 4194304)

        for h, w, eh, ew in (
            (64, 96, 64, 96),
            (80, 80, 64, 64),
            (4096, 4096, 2048, 2048),
            (8, 8, 64, 64),
        ):
            eq(_sr(h, w), (eh, ew))
        for h, w, lo in ((1, 201, 4096), (10, 1000, 0)):
            with self.assertRaises(ValueError):
                _sr(h, w, lo)
        for h, w, cu, exp in (
            (32, 32, c, (4, 4)),
            (544, 977, c, (34, 62)),
            (32, 32, replace(c, patch_size=8), (8, 8)),
        ):
            eq(proc.get_image_grid(h, w, cu), exp)
        eq((proc.num_frame_tokens(4, 6), proc.num_media_tokens(3, 4, 4)), (8, 18))

        img = _aimg(64, 96)
        pv, g = proc.preprocess_image(img, c)
        v_in = _rn(_to_chw(img).unsqueeze(0), 64, 96, c.image_mean, c.image_std)
        rpv, rg = _ref_patch(v_in.unsqueeze(1), 64, 96, c)
        eq(
            (tuple(pv.shape), g.tolist(), rg.tolist()),
            ((24, 768), [[1, 4, 6]], [[1, 4, 6]]),
        )
        _cl(pv, rpv)

        i32 = _aimg(32, 32)
        p32, _ = proc.preprocess_image(i32, c)
        nrm = _rn(_to_chw(i32), 64, 64, c.image_mean, c.image_std, v1=True)
        self.assertTrue(torch.equal(p32[0], nrm[:, :16, :16].flatten()))
        self.assertTrue(torch.equal(p32[1], nrm[:, :16, 16:32].flatten()))
        self.assertFalse(torch.equal(p32[1], nrm[:, 16:32, :16].flatten()))

        pm, gm = proc.preprocess_image(i32, c, min_pixels=1024)
        _, gt = proc.preprocess_image(i32, c, target_height=64, target_width=96)
        eq((gm.tolist(), tuple(pm.shape)), ([[1, 2, 2]], (4, 768)))
        eq(gt.tolist(), [[1, 4, 6]])
        ccap = proc.Hy4ProcessorConfig(image_min_pixels=4096, image_max_pixels=16384)
        _, gcap = proc.preprocess_image(_aimg(512, 512), ccap, max_pixels=10_000_000)
        self.assertLessEqual(int(gcap[0, 1]) * int(gcap[0, 2]) * 256, 16384)
        with patch.object(proc, "smart_resize", return_value=(16, 32)):
            with self.assertRaisesRegex(ValueError, "smaller than one merged patch"):
                proc.preprocess_image(_aimg(40, 40), c)

        eq(
            proc.sample_frame_indices(100, 24.0, c, fps=2.0).tolist(),
            [0, 14, 28, 42, 57, 71, 85, 99],
        )
        eq(
            proc.sample_frame_indices(100, None, c, fps=2.0, max_frames=4).tolist(),
            [0, 33, 66, 99],
        )
        eq(proc.sample_frame_indices(10, 0.0, c, fps=-1.0).tolist(), [0, 9])

        vkw = dict(factor=32, max_pixels=61440000, max_image_size=1024 * 1024)
        for h, w, nf in ((720, 1280, 4), (2048, 2048, 1), (96, 64, 3)):
            rh, rw = proc.smart_resize_video(h, w, nf, **vkw)
            eq(proc.smart_resize_video(rh, rw, nf, **vkw), (rh, rw))
            self.assertTrue(rh % 32 == 0 and rw % 32 == 0 and rh <= h and rw <= w)

        raw_v = (np.arange(3 * 3 * 96 * 64, dtype=np.uint32) % 256).astype(np.uint8)
        fr = torch.from_numpy(raw_v).reshape(3, 3, 96, 64)
        vpv, vg = proc.preprocess_video(fr, c)
        rvpv, _ = _ref_patch(
            _rn(fr.unsqueeze(0), 96, 64, c.image_mean, c.image_std), 96, 64, c
        )
        eq((vg.tolist(), tuple(vpv.shape)), ([[3, 6, 4]], (72, 768)))
        _cl(vpv, rvpv)
        pv2, g2 = proc.preprocess_video(
            fr, proc.Hy4ProcessorConfig(temporal_patch_size=2)
        )
        eq((g2.tolist(), tuple(pv2.shape)), ([[2, 6, 4]], (48, 1536)))
        self.assertTrue(torch.equal(pv2[24:48, :768], pv2[24:48, 768:]))

        tids = (
            "image_token_id video_token_id image_start_token_id image_end_token_id "
            "image_newline_token_id video_start_token_id video_end_token_id"
        ).split()
        eq(
            [vars(c)[k] for k in tids],
            [120120, 120124, 120118, 120119, 120121, 120122, 120123],
        )
        vc = {"patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 1}
        m = proc.Hy4ProcessorConfig.from_model_config(
            vc, {k: i + 1 for i, k in enumerate(tids)}
        )
        eq([vars(m)[k] for k in tids], [1, 2, 3, 4, 5, 6, 7])
        eq(proc.Hy4ProcessorConfig.from_model_config({}, {}), c)
        with tempfile.TemporaryDirectory() as tmp:
            ip = dict(min_pixels=4097, max_pixels=8388608, image_mean=[0.4] * 3)
            ip["image_std"] = [0.6] * 3
            vp = dict(min_pixels=16385, max_pixels=61440001, fps=3.0, min_frames=3)
            vp["max_frames"] = 1024
            pl = {"patch_size": 8, "image_processor": ip, "video_processor": vp}
            with open(
                os.path.join(tmp, "processor_config.json"), "w", encoding="utf-8"
            ) as f:
                json.dump(pl, f)
            ld = proc.Hy4ProcessorConfig.from_checkpoint(tmp, vc, {})
        eq((ld.patch_size, ld.image_min_pixels, ld.video_fps), (16, 4097, 3.0))
        eq(ld.image_mean, (0.4,) * 3)
        self.assertEqual(c.identity, proc.Hy4ProcessorConfig().identity)
        self.assertNotEqual(c.identity, replace(c, image_mean=(0.4,) * 3).identity)


class Hy4MropeMergerAttentionAndLoaderTest(unittest.TestCase):
    def test_position_ids_mrope_merger_and_attention(self):
        eq = self.assertEqual
        for g in ((1, 4, 6), (3, 4, 4), (2, 2, 2)):
            o, ref = _vids(g), _ref_vpos(0, g)
            eq(
                (tuple(o.shape), o.dtype),
                ((g[0] * (g[1] // 2) * (g[2] // 2 + 1), 3), torch.int32),
            )
            self.assertTrue(torch.equal(o.t().long(), ref.long()))
        wk = _vids((2, 4, 4)).t().tolist()
        eq(wk[0], [0] * 6 + [3] * 6)
        eq(wk[1], [0, 0, 0, 1, 1, 1, 3, 3, 3, 4, 4, 4])
        eq(wk[2], [0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5])
        op, fi = _asm(13, [0], [_vids((2, 4, 4))])
        eq((op[-1].tolist(), fi), ([6, 6, 6], 7))

        torch.manual_seed(1234)
        mrg = vis.Hy4VisionPatchMerger(dict(MCFG))
        mrg.image_newline.data.normal_(0, 0.25)
        sd = {k: v.detach().clone() for k, v in mrg.state_dict().items()}
        for t, h, w in ((2, 4, 6), (3, 4, 4)):
            hs = torch.randn(1, t * h * w, 8) * 0.3
            got = mrg(hs, size=(h, w))
            eq(tuple(got.shape), (1, t * (h // 2) * (w // 2 + 1), 16))
            _cl(got, _ref_mrg(sd, hs, (h, w), MCFG["rms_norm_eps"]))
        o3 = mrg(torch.randn(1, 48, 8) * 0.3, size=(4, 4)).reshape(3, 2, 3, 16)
        self.assertTrue(torch.equal(o3[1, 0, 2], mrg.image_newline.detach()))
        with self.assertRaisesRegex(ValueError, "greater than 1"):
            mrg(torch.randn(1, 2, 8), size=(1, 2))
        exp_sd = "norm.weight proj.0.weight proj.0.bias proj.2.weight proj.2.bias image_newline"
        eq(set(mrg.state_dict()), set(exp_sd.split()))

        vcfg = dict(MCFG, num_hidden_layers=1, num_attention_heads=1)
        vcfg.update(
            intermediate_size=16, patch_size=16, max_image_size=512, num_channels=3
        )
        tw = vis.Hy4FlashVisionEmbedding(vcfg)
        pv, g = proc.preprocess_image(_aimg(32, 32), proc.Hy4ProcessorConfig())
        em, po, ex = tw.embedding((pv, g))
        eq(
            (len(em), tuple(em[0].shape), ex),
            (1, (proc.num_media_tokens(1, 4, 4, 2), 16), []),
        )
        eq((len(po), po[0].dtype), (1, torch.int32))
        self.assertTrue(
            torch.equal(po[0], vis.Hy4FlashVisionEmbedding.get_position_ids(tw, g)[0])
        )

        torch.manual_seed(0)
        at = vis.Hy4VisionAttention(
            {"hidden_size": 1152, "num_attention_heads": 16}
        ).eval()
        with torch.inference_mode():
            for cl in ([0, 12, 31], [0, 7, 7, 20]):
                tot, cu = cl[-1], torch.tensor(cl, dtype=torch.int32)
                hs = torch.randn(1, tot, 1152)
                ps = (at.q_proj, at.k_proj, at.v_proj)
                qkv = [
                    p(hs).view(1, tot, 16, 72).transpose(1, 2).contiguous() for p in ps
                ]
                sp = (torch.split(t, (cu[1:] - cu[:-1]).tolist(), 2) for t in qkv)
                ch = [
                    at._eager_attention(q, k, v) if q.size(2) > 0 else q.transpose(1, 2)
                    for q, k, v in zip(*sp)
                ]
                _cl(at(hs, cu), at.o_proj(torch.cat(ch, 1).reshape(1, tot, -1)), 1e-5)
            z_cu = torch.tensor([0], dtype=torch.int32)
            eq(tuple(at(torch.empty(1, 0, 1152), z_cu).shape), (1, 0, 1152))

    def test_preprocess_input_dispatches_and_pyav_loader(self):
        vc, fv = VitConfig(), torch.zeros((2, 3, 64, 64), dtype=torch.uint8)
        fgv, fpv = torch.tensor([[2, 4, 4]], dtype=torch.long), torch.zeros((32, 768))
        fgi, fpi = torch.tensor([[1, 4, 4]], dtype=torch.long), torch.zeros((16, 768))

        def _mm(u, mt):
            return MultimodalInput(u, mt, torch.empty(0), MMPreprocessConfig())

        for u, mt, cs in (
            ("https://example.com/clip.MP4?Expires=999", MMUrlType.DEFAULT, True),
            ("data:video/mp4;base64,AAAA", MMUrlType.DEFAULT, True),
            ("blob://no_ext", MMUrlType.VIDEO, False),
        ):
            p1 = patch.object(
                vis, "get_bytes_io_from_url", return_value=io.BytesIO(b"v")
            )
            p2 = patch.object(vis, "load_video_bytes", return_value=fv)
            p3 = patch.object(vis, "preprocess_video", return_value=(fpv, fgv))
            with p1 as mf, p2 as ml, p3 as mp:
                pv, g = vis.Hy4FlashVisionEmbedding.preprocess_input([_mm(u, mt)], vc)
                self.assertTrue(torch.equal(pv, fpv) and torch.equal(g, fgv))
                if cs:
                    self.assertEqual(
                        mf.call_args.kwargs["max_file_size_kb"],
                        vc.mm_video_max_file_size_kb,
                    )
                ml.assert_called_once()
                mp.assert_called_once()

        for u, mt in (
            ("data/model/llava/1.jpg", MMUrlType.DEFAULT),
            ("https://example.com/misnamed.mp4", MMUrlType.IMAGE),
        ):
            p1 = patch.object(
                vis, "get_bytes_io_from_url", return_value=io.BytesIO(b"i")
            )
            p2 = patch.object(
                vis.Image, "open", return_value=Image.new("RGB", (64, 64))
            )
            p3 = patch.object(vis, "preprocess_image", return_value=(fpi, fgi))
            with p1, p2, p3 as mpi:
                pv, g = vis.Hy4FlashVisionEmbedding.preprocess_input([_mm(u, mt)], vc)
                self.assertTrue(torch.equal(pv, fpi) and torch.equal(g, fgi))
                mpi.assert_called_once()
        with self.assertRaises(ValueError):
            vis.Hy4FlashVisionEmbedding.preprocess_input(
                [_mm("clip.wav", MMUrlType.AUDIO)], vc
            )

        cfg, conv = proc.Hy4ProcessorConfig(), []

        class _Fr:
            def __init__(self, idx, sc=1):
                self._i, self._s = idx, sc

            def to_ndarray(self, format="rgb24"):
                assert format == "rgb24"
                conv.append(self._i)
                return np.full((32, 32, 3), (self._i * self._s) % 256, dtype=np.uint8)

        buf = io.BytesIO(b"dummy")
        buf.seek(3)
        av1 = _fake_av(
            [SimpleNamespace(average_rate=24, base_rate=24)],
            lambda: [_Fr(i, 20) for i in range(10)],
        )
        with patch.object(proc, "VideoReader", None), patch.object(proc, "av", av1):
            o1 = proc.load_video_bytes(buf, cfg)
        self.assertEqual(
            (tuple(o1.shape), o1.dtype, int(o1[0, 0, 0, 0]), int(o1[1, 0, 0, 0])),
            ((2, 3, 32, 32), torch.uint8, 0, 180),
        )
        conv.clear()
        av2 = _fake_av(
            [SimpleNamespace(average_rate=24, base_rate=24, frames=100)],
            lambda: (_Fr(i) for i in range(100)),
        )
        with patch.object(proc, "VideoReader", None), patch.object(proc, "av", av2):
            o2 = proc.load_video_bytes(io.BytesIO(b"stream"), cfg)
        self.assertEqual((tuple(o2.shape), len(conv)), ((8, 3, 32, 32), 8))
        for av_v, exc in ((_fake_av([], list), ValueError), (None, ImportError)):
            with patch.object(proc, "VideoReader", None), patch.object(
                proc, "av", av_v
            ):
                with self.assertRaises(exc):
                    proc.load_video_bytes(io.BytesIO(b"x"), cfg)


if __name__ == "__main__":
    unittest.main()
