"""Unit, parity, and contract tests for Inkling-2 vision tower and multimodal mixin."""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.multimodal.multimodal_mixin_register import get_multimodal_mixin_cls
from rtp_llm.multimodal.multimodal_mixins import inkling2 as im
from rtp_llm.ops import MMPreprocessConfig, MultimodalInput
from rtp_llm.utils.base_model_datatypes import MMUrlType, VitParameters

BF16, F32, U8 = torch.bfloat16, torch.float32, torch.uint8
_dz = lambda ks, vs: dict(zip(ks.split(), vs))
_cos = lambda a, b: F.cosine_similarity(
    a.float().flatten(), b.float().flatten(), 0
).item()


def _ref_bpos(pos_tbl, gs, hp, wp, merge):
    grid = pos_tbl.float().reshape(gs, gs, -1)
    d_ar = torch.arange(gs, device=grid.device, dtype=F32)[None, :] + 0.5

    def _w(idx, tgt):
        c = (gs / float(tgt)) * (idx.float() + 0.5)
        w = (1.0 - (d_ar - c[:, None]).abs()).clamp(min=0.0)
        return w / w.sum(dim=1, keepdim=True)

    r, c = hp // merge, wp // merge
    gy, gx = torch.meshgrid(
        torch.arange(hp, device=grid.device),
        torch.arange(wp, device=grid.device),
        indexing="ij",
    )
    fl = lambda t: t.reshape(r, merge, c, merge).permute(0, 2, 1, 3).reshape(-1)
    return torch.einsum("ni,nj,ijd->nd", _w(fl(gy), hp), _w(fl(gx), wp), grid)


def _ref_vision_fwd(model, pv, grid_thw):
    cfg = model.config
    m, p, nc = cfg.spatial_merge_size, cfg.patch_size, cfg.num_channels
    dt, dev = model.proj_out.weight.dtype, model.proj_out.weight.device
    pt = pv.to(device=dev, dtype=dt).reshape(-1, m, p, m, p, nc).transpose(2, 3)
    pe = F.linear(
        pt.reshape(-1, nc * p * p), model.backbone.embeddings.patch_embedding.weight
    )
    pos_e, r_coords, lens, pidxs, off = [], [], [], [], 0
    for _, rows, cols in grid_thw.cpu().tolist():
        hp, wp = rows * m, cols * m
        np_ = hp * wp
        emb_t = model.backbone.embeddings.position_embedding
        pos_e.append(_ref_bpos(emb_t, cfg.posemb_grid_size, hp, wp, m).to(dt))
        gy, gx = torch.meshgrid(
            torch.arange(hp, device=dev) + 1,
            torch.arange(wp, device=dev) + 1,
            indexing="ij",
        )
        co = torch.stack((gy, gx), -1).reshape(rows, m, cols, m, 2)
        co = co.permute(0, 2, 1, 3, 4).reshape(np_, 2)
        r_coords.extend([torch.zeros((1, 2), dtype=torch.long, device=dev), co])
        pidxs.append(torch.arange(off + 1, off + 1 + np_, device=dev))
        lens.append(np_ + 1)
        off += np_ + 1
    eb = model.backbone.embeddings
    hid = (eb.class_embedding + eb.cls_position_embedding).to(dt)[None].repeat(off, 1)
    pidx = torch.cat(pidxs, dim=0)
    hid[pidx] = pe + torch.cat(pos_e, dim=0)
    hid = model.backbone.ln_pre(hid)
    sd = cfg.head_dim // 2
    inv_f = 1.0 / (
        cfg.rope_theta ** (torch.arange(0, sd, 2, dtype=F32, device=dev) / sd)
    )
    fr = torch.cat(r_coords, dim=0)[..., None].float() * inv_f
    cos = torch.cat([fr[:, 1].cos(), fr[:, 0].cos()], -1).repeat_interleave(2, -1)
    sin = torch.cat([fr[:, 1].sin(), fr[:, 0].sin()], -1).repeat_interleave(2, -1)
    rot = lambda t: (lambda x1, x2: torch.stack((-x2, x1), -1).flatten(start_dim=-2))(
        *t.view(*t.shape[:-1], -1, 2).unbind(-1)
    )
    sc = cfg.head_dim**-0.5
    for ly in model.backbone.layers:
        h, sa = ly.ln_1(hid), ly.self_attn
        q, k, v = [
            pr(h).view(-1, cfg.num_attention_heads, cfg.head_dim)
            for pr in (sa.q_proj, sa.k_proj, sa.v_proj)
        ]
        q = (q.float() * cos[:, None, :] + rot(q.float()) * sin[:, None, :]).to(dt)
        k = (k.float() * cos[:, None, :] + rot(k.float()) * sin[:, None, :]).to(dt)
        aos = []
        for qi, ki, vi in zip(q.split(lens), k.split(lens), v.split(lens)):
            s_ = torch.matmul(
                qi.transpose(0, 1).float(), ki.transpose(0, 1).float().transpose(-2, -1)
            )
            pr = F.softmax(s_ * sc, dim=-1).to(dt)
            aos.append(
                torch.matmul(pr.float(), vi.transpose(0, 1).float())
                .to(dt)
                .transpose(0, 1)
            )
        ao = sa.out_proj(torch.cat(aos, dim=0).reshape(-1, cfg.hidden_size))
        hid = hid + ly.ls_1.gamma * ao
        hid = hid + ly.ls_2.gamma * ly.mlp.c_proj(F.gelu(ly.mlp.c_fc(ly.ln_2(hid))))
    merged = hid[pidx].reshape(-1, m**2 * cfg.hidden_size)
    return model.proj_out(F.gelu(model.proj_in(merged)))


def _init_vis(model, seed=42):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "ln_" in n and n.endswith(".weight"):
                p.fill_(1.0)
            elif "ln_" in n and n.endswith(".bias"):
                p.zero_()
            elif n.endswith(".gamma"):
                p.copy_(torch.empty(p.shape).uniform_(0.05, 0.2, generator=gen).to(p))
            else:
                p.copy_(torch.empty(p.shape).normal_(0.0, 0.02, generator=gen).to(p))
    return model.eval().requires_grad_(False)


def _load_vis_dir(model, ckpt_dir, *, device="cpu", dtype=BF16):
    from safetensors.torch import load_file

    pfx, ld = "model.visual.", {}
    for fn in sorted(os.listdir(ckpt_dir)):
        if fn.endswith(".safetensors"):
            for k, v in load_file(os.path.join(ckpt_dir, fn), device=device).items():
                if k.startswith(pfx):
                    ld[k[len(pfx) :]] = v.to(dtype=dtype)
    model.load_state_dict(ld, strict=True)
    return len(ld)


class Inkling2ImageProcessorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.processor = im.Inkling2ImageProcessor()

    def test_rgb_exact_tile_and_normalization(self) -> None:
        arr = np.zeros((40, 80, 3), dtype=np.uint8)
        arr[:, 40:, :] = 255
        pv, gr = self.processor.preprocess_one(Image.fromarray(arr, mode="RGB"))
        assert (tuple(pv.shape), gr.tolist()) == ((2, 40, 40, 3), [[1, 1, 2]])
        assert torch.allclose(pv[0], torch.full((40, 40, 3), -1.0), atol=1e-6)
        assert torch.allclose(pv[1], torch.full((40, 40, 3), 1.0), atol=1e-6)

    def test_non_multiple_dimensions_and_minus_one_padding(self) -> None:
        arr = np.full((50, 65, 3), 127, dtype=np.uint8)
        pv, gr = self.processor.preprocess_one(Image.fromarray(arr, mode="RGB"))
        assert (tuple(pv.shape), gr.tolist()) == ((4, 40, 40, 3), [[1, 2, 2]])
        pad = pv.reshape(2, 2, 40, 40, 3).permute(0, 2, 1, 3, 4).reshape(80, 80, 3)
        er, ep = (127.0 / 255.0 - 0.5) / 0.5, (-1.0 / 255.0 - 0.5) / 0.5
        assert torch.allclose(pad[:50, :65, :], torch.full((50, 65, 3), er), atol=1e-6)
        assert torch.allclose(pad[:50, 65:, :], torch.full((50, 15, 3), ep), atol=1e-6)
        assert torch.allclose(pad[50:, :, :], torch.full((30, 80, 3), ep), atol=1e-6)
        assert ep < -1.0

    def test_rgba_checkerboard_alpha_compositing(self) -> None:
        rgba = torch.zeros((4, 16, 16), dtype=U8)
        rgba[:3, :8, :] = 10
        chs = ((0, 42, 50), (1, 100, 100), (2, 200, 250))
        for ch, fo, fs in chs:
            rgba[ch, 8:, :8], rgba[ch, 8:, 8:] = fo, fs
        rgba[3, 8:, :8], rgba[3, 8:, 8:] = 255, 128
        rgb = im.composite_rgba_on_checkerboard(rgba)
        assert (tuple(rgb.shape), rgb.dtype) == ((3, 16, 16), U8)
        assert torch.all(rgb[:, :8, :8] == 204) and torch.all(rgb[:, :8, 8:] == 153)
        for ch, fo, fs in chs:
            assert torch.all(rgb[ch, 8:, :8] == fo)
            assert torch.all(rgb[ch, 8:, 8:] == (fs * 128 + 204 * 127 + 127) // 255)
        pil = Image.fromarray(rgba.permute(1, 2, 0).numpy(), mode="RGBA")
        pv_p, gr_p = self.processor.preprocess_one(pil)
        pv_t, gr_t = self.processor.preprocess_one(rgba)
        assert (gr_p.tolist(), gr_t.tolist()) == ([[1, 1, 1]], [[1, 1, 1]])
        assert torch.equal(pv_p, pv_t)

    def test_aspect_ratios_and_optional_resize(self) -> None:
        for h, w in ((1, 1), (39, 41), (40, 40), (200, 37), (37, 200)):
            img = Image.fromarray(np.full((h, w, 3), 128, dtype=np.uint8), mode="RGB")
            pv, gr = self.processor.preprocess_one(img)
            er, ec = math.ceil(h / 40), math.ceil(w / 40)
            assert gr.tolist() == [[1, er, ec]]
            assert tuple(pv.shape) == (er * ec, 40, 40, 3)
        big = Image.fromarray(np.full((400, 800, 3), 100, dtype=np.uint8), mode="RGB")
        pvr, grr = self.processor.preprocess_one(big, max_pixels=80 * 160)
        assert (grr.tolist(), tuple(pvr.shape)) == ([[1, 2, 4]], (8, 40, 40, 3))

    def test_unfold_patches_channels_last_layout(self) -> None:
        tile = torch.arange(40 * 40 * 3, dtype=F32).reshape(1, 40, 40, 3)
        nat = im.unfold_token_patches_to_native(tile, 20, 2)
        assert tuple(nat.shape) == (4, 1200)
        qs = [(slice(r, r + 20), slice(c, c + 20)) for r in (0, 20) for c in (0, 20)]
        for i, (r, c) in enumerate(qs):
            assert torch.equal(nat[i], tile[0, r, c, :].reshape(-1))

    def test_config_from_checkpoint_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ik = "do_convert_rgb do_normalize do_rescale image_mean image_std"
            ik += " rescale_factor size"
            iv = [True, True, True, [0.5] * 3, [0.5] * 3, 1.0 / 255.0]
            iv += [{"height": 40, "width": 40}]
            pj = {"image_processor": _dz(ik, iv), "image_token": im.DEFAULT_IMAGE_TOKEN}
            open(os.path.join(td, "processor_config.json"), "w").write(json.dumps(pj))
            cfg = im.Inkling2ImageProcessorConfig.from_checkpoint(td)
            got = (cfg.tile_height, cfg.tile_width, cfg.image_token, cfg.image_token_id)
            assert got == (40, 40, im.DEFAULT_IMAGE_TOKEN, im.DEFAULT_IMAGE_TOKEN_ID)


class Inkling2VisionModelTest(unittest.TestCase):
    def test_checkpoint_state_dict_keys_small_and_mini(self) -> None:
        ks = "backbone.embeddings.patch_embedding.weight backbone.embeddings.position_embedding"
        ks += " backbone.embeddings.class_embedding backbone.embeddings.cls_position_embedding"
        ks += " backbone.ln_pre.weight backbone.layers.0.ls_1.gamma"
        ks += " backbone.layers.22.mlp.c_fc.weight proj_in.weight proj_out.weight"
        for th in (4608, 2304):
            vc = im.Inkling2VisionConfig(text_hidden_size=th)
            sd = im.Inkling2VisionModel(vc, dtype=BF16).state_dict()
            shs = [(1024, 1200), (1024, 1024), (1024,), (1024,), (1024,), (1024,)]
            shs += [(4096, 1024), (4096, 4096), (th, 4096)]
            assert len(sd) == 422 and not any("inv_freq" in k for k in sd)
            assert all(tuple(sd[k].shape) == sh for k, sh in zip(ks.split(), shs))

    def test_numerical_parity_cpu_fp32_batched_and_isolation(self) -> None:
        ck = "hidden_size num_hidden_layers num_attention_heads mlp_ratio"
        ck += " posemb_grid_size projection_hidden_dim text_hidden_size"
        cfg = im.Inkling2VisionConfig(**_dz(ck, [128, 4, 4, 4.0, 8, 256, 192]))
        mod = _init_vis(im.Inkling2VisionModel(cfg, dtype=F32, use_flash_attn=False), 7)
        proc, rng = im.Inkling2ImageProcessor(), np.random.default_rng(123)
        im1 = Image.fromarray(rng.integers(0, 256, (65, 95, 3), dtype=np.uint8), "RGB")
        a2 = rng.integers(0, 256, (40, 120, 4), dtype=np.uint8)
        im2 = Image.fromarray(a2, "RGBA")
        b = proc([im1, im2])
        with torch.no_grad():
            out = mod(b["pixel_values"], b["image_grid_thw"])
            ref = _ref_vision_fwd(mod, b["pixel_values"], b["image_grid_thw"])
            o1, o2 = mod(*proc.preprocess_one(im1)), mod(*proc.preprocess_one(im2))
        assert tuple(out.shape) == (9, 192) and _cos(out, ref) > 0.999999
        assert (out - ref).abs().max().item() < 1e-5
        assert torch.allclose(out[:6], o1, atol=1e-5)
        assert torch.allclose(out[6:], o2, atol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device required")
    def test_full_23l_bf16_cuda_parity_and_flash_vs_sdpa(self) -> None:
        proc = im.Inkling2ImageProcessor()
        for th in (2304, 4608):
            vc = im.Inkling2VisionConfig(text_hidden_size=th)
            mod = _init_vis(im.Inkling2VisionModel(vc, dtype=BF16).to("cuda"), th)
            rng = np.random.default_rng(th)
            mk_i = lambda sh, md: Image.fromarray(
                rng.integers(0, 256, sh, np.uint8), md
            )
            b = proc([mk_i((75, 110, 3), "RGB"), mk_i((40, 40, 4), "RGBA")])
            pv, gr = b["pixel_values"], b["image_grid_thw"]
            with torch.inference_mode():
                of = mod(pv, gr, use_flash_attn=True)
                os_ = mod(pv, gr, use_flash_attn=False)
                ref = _ref_vision_fwd(mod, pv, gr)
            assert (tuple(of.shape), of.dtype) == ((7, th), BF16)
            assert _cos(of, ref) > 0.9999 and _cos(of, os_) > 0.9999

    def test_empty_grid_returns_empty_embeddings(self) -> None:
        ck = "hidden_size num_hidden_layers num_attention_heads"
        ck += " projection_hidden_dim text_hidden_size"
        cfg = im.Inkling2VisionConfig(**_dz(ck, [64, 1, 4, 128, 96]))
        e_p, e_g = torch.empty((0, 40, 40, 3)), torch.empty((0, 3), dtype=torch.int64)
        assert tuple(im.Inkling2VisionModel(cfg, dtype=F32)(e_p, e_g).shape) == (0, 96)


class Inkling2MultimodalMixinTest(unittest.TestCase):
    def test_mixin_registration_and_vit_weight_prefix(self) -> None:
        for mt in ("inkling2", "inkling2_loop"):
            assert get_multimodal_mixin_cls(mt) is im.Inkling2MultimodalMixin
        p = VitParameters()
        vk = "native_patch_size adapter_merge_size hidden_size num_hidden_layers"
        vk += " num_attention_heads mlp_ratio posemb_grid_size projection_hidden_dim"
        vk += " projector_bias layer_norm_eps"
        vv = [20, 2, 1024, 23, 16, 4.0, 32, 4096, False, 1e-5]
        p.config = {"vision_config": _dz(vk, vv), "text_config": {"hidden_size": 4608}}
        mp_ = im.Inkling2ImageEmbedding(p)
        assert mp_.visual.text_hidden_size == 4608
        assert mp_.image_token_id == im.DEFAULT_IMAGE_TOKEN_ID
        vw = im.Inkling2VitWeight({"visual": mp_.visual}, with_prefix=False)
        assert vw.ckpt_prefix == "model.visual." and len(vw.weight_names) == 422
        assert vw.ft_prefix == "self.mm_part.visual."
        assert "backbone.embeddings.patch_embedding.weight" in vw.weight_names
        assert "proj_out.weight" in vw.weight_names

    def test_preprocess_input_preserves_rgba_and_embedding_contract(self) -> None:
        p = VitParameters()
        vk = "hidden_size num_hidden_layers num_attention_heads mlp_ratio"
        vk += " posemb_grid_size projection_hidden_dim projector_bias text_hidden_size"
        p.config = {"vision_config": _dz(vk, [64, 2, 4, 4.0, 8, 128, False, 96])}
        mp_ = im.Inkling2ImageEmbedding(p, use_flash_attn=False)
        _init_vis(mp_.visual, 99)
        with tempfile.TemporaryDirectory() as td:
            rgba = np.zeros((45, 70, 4), dtype=np.uint8)
            rgba[:, :, 0] = 200
            ip = os.path.join(td, "alpha.png")
            Image.fromarray(rgba, mode="RGBA").save(ip)
            mi = MultimodalInput(
                ip, MMUrlType.IMAGE, torch.empty(0), MMPreprocessConfig()
            )
            mp_.validate_inputs([mi])
            data = im.Inkling2ImageEmbedding.preprocess_input(
                [mi], VitConfig(), **mp_.get_preprocess_params()
            )
            pv, gr = data
            assert gr.tolist() == [[1, 2, 2]]
            el = (204.0 / 255.0 - 0.5) / 0.5
            assert torch.allclose(
                pv[0, :8, :8, :], torch.full((8, 8, 3), el), atol=1e-6
            )
            est = mp_.estimate_work(data, MMUrlType.IMAGE)
            assert est is not None and (est.output_tokens, est.input_patches) == (4, 17)
            emb, pos = mp_.embedding(data)
            assert pos is None and tuple(emb.shape) == (4, 96)
            br = mp_.batched_embedding([data, data], [MMUrlType.IMAGE, MMUrlType.IMAGE])
            assert len(br) == 2
            assert all(
                bp is None and torch.allclose(be, emb, atol=1e-5) for be, bp in br
            )
        with self.assertRaises(ValueError):
            bad = MultimodalInput(
                "x.mp4", MMUrlType.VIDEO, torch.empty(0), MMPreprocessConfig()
            )
            mp_.validate_inputs([bad])

    def test_load_weights_from_safetensors_dir(self) -> None:
        from safetensors.torch import save_file

        ck = "hidden_size num_hidden_layers num_attention_heads"
        ck += " posemb_grid_size projection_hidden_dim text_hidden_size"
        cfg = im.Inkling2VisionConfig(**_dz(ck, [64, 2, 4, 8, 128, 96]))
        src = _init_vis(im.Inkling2VisionModel(cfg, dtype=BF16), 11)
        dst = im.Inkling2VisionModel(cfg, dtype=BF16)
        with tempfile.TemporaryDirectory() as td:
            st = {f"model.visual.{k}": v.cpu() for k, v in src.state_dict().items()}
            save_file(st, os.path.join(td, "model-00001-of-00001.safetensors"))
            cnt = _load_vis_dir(dst, td, device="cpu", dtype=BF16)
            assert cnt == len(src.state_dict())
            assert all(
                torch.equal(dst.state_dict()[k], v) for k, v in src.state_dict().items()
            )


if __name__ == "__main__":
    unittest.main()
