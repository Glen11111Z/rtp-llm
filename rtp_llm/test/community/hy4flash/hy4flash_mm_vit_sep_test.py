"""Real Hy4-flash-FP8 ViT separation + attention kernel verification on GPU."""

import base64
import io
import os
import unittest
from concurrent import futures
from unittest.mock import AsyncMock, patch

import grpc
import torch
from PIL import Image

_CKPT = (
    "/mnt/fuse/smoke-test/hf/"
    "Tencent-Hunyuan--Hy4-flash-FP8--02b4409ce1b001a6fea1cf13f58b7b84be00c1eb"
)
_VSTR = (
    "ACT_TYPE=BF16 VIT_SEPARATION=1 TP_SIZE=1 DP_SIZE=1 WORLD_SIZE=1 TMPDIR=/tmp "
    "MM_TRANSPORT_MODE=rdma MM_CACHE_CPU_MAX_BYTES=0 MM_CACHE_GPU_MAX_BYTES=21474836480 "
    "MM_HASH_KEY_CACHE_MAX_BYTES=2147483648 MM_PREPROCESS_MAX_WORKERS=4 TEMP=/tmp "
    "TMP=/tmp VIT_CONCURRENCY=256 VIT_MAX_QUEUE_SIZE=256 VIT_GPU_MAX_BATCH_SIZE=256 "
    "VIT_MAX_BATCH_IMAGES=8 VIT_MAX_BATCH_PATCHES=32768 VIT_BATCH_WAIT_MS=5 "
    "VIT_MAX_CONCURRENT_REQUESTS=32 VIT_GPU_GRAPH_CACHE_MAX_ENTRIES=0"
)
_FSTR = (
    "VIT_SEPARATION=2 ROLE_TYPE=FRONTEND SEQ_SIZE_PER_BLOCK=128 PREFILL_CP_SIZE=4 "
    "PREFILL_CP_KV_CACHE_SHARDED=0 SP_TYPE=dspark SP_MODEL_TYPE=hy_v4_flash_dfly "
    "MAX_SEQ_LEN=131072"
)


def _mk_cfgs(env, **ekw):
    from rtp_llm.config.engine_config import EngineConfig
    from rtp_llm.model_factory import ModelFactory
    from rtp_llm.server.server_args import server_args

    with patch.dict(os.environ, env, clear=False):
        pe = server_args.setup_args([])
        ec = EngineConfig.create(pe, **ekw)
        ks = "model_args lora_config vit_config generate_env_config render_config"
        ks += " embedding_config eplb_config quantization_config"
        kw = {k: vars(pe)[k] for k in ks.split()}
        kw["kv_cache_config"] = ec.kv_cache_config
        kw["profiling_debug_logging_config"] = ec.profiling_debug_logging_config
        return pe, ec, ModelFactory.create_model_config(**kw)


class Hy4VisionAttentionCudaKernelTest(unittest.TestCase):
    @torch.inference_mode()
    def test_sdpa_and_flash_attn_match_eager(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        from rtp_llm.multimodal.multimodal_mixins.hy4flash import hy4flash_vision as v

        torch.manual_seed(0)
        dev, n, dt = "cuda:0", 11776, torch.bfloat16
        at = v.Hy4VisionAttention({"hidden_size": 1152, "num_attention_heads": 16})
        at = at.to(device=dev, dtype=dt).eval()
        cu = torch.tensor([0, 1024, n], dtype=torch.int32, device=dev)
        hid = torch.randn(1, n, 1152, device=dev, dtype=dt)
        ps = (at.q_proj, at.k_proj, at.v_proj)
        qkv = [p(hid).view(1, n, 16, 72).transpose(1, 2).contiguous() for p in ps]
        sp = zip(*(torch.split(t, [1024, 10752], 2) for t in qkv))
        ch = [at._eager_attention(q, k, vv) for q, k, vv in sp]
        ref = at.o_proj(torch.cat(ch, 1).reshape(1, n, -1))
        self.assertLess(float((at(hid, cu) - ref).abs().max().item()), 5e-2)


class Hy4FlashRealCheckpointVitSeparationTest(unittest.IsolatedAsyncioTestCase):
    async def test_real_checkpoint_hashes_routing_and_remote_embedding(self):
        import rtp_llm.config.generate_config as gc
        import rtp_llm.cpp.model_rpc.model_rpc_client as rc
        import rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 as pb
        import rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2_grpc as pbg
        import rtp_llm.frontend.tokenizer_factory.tokenizers as tk
        import rtp_llm.multimodal.multimodal_mixin_factory as mmf
        import rtp_llm.openai.api_datatype as oai
        import rtp_llm.openai.renderers.custom_renderer as cr
        import rtp_llm.openai.renderers.hy4flash_renderer as hr
        import rtp_llm.server.backend_rpc_server_visitor as brv
        import rtp_llm.server.master_client as mcm
        import rtp_llm.server.vit_rpc_server as vrs
        import rtp_llm.utils.base_model_datatypes as bdt
        import rtp_llm.utils.grpc_util as gu

        ek = "HY4FLASH_CKPT_PATH"
        ckpt = os.environ[ek] if ek in os.environ else _CKPT
        if not os.path.isdir(ckpt) or not torch.cuda.is_available():
            self.skipTest(f"{ckpt} or CUDA unavailable")
        cm = dict(MODEL_TYPE="hy_v4_flash", CHECKPOINT_PATH=ckpt, TOKENIZER_PATH=ckpt)
        ve_e = {**cm, **dict(x.split("=", 1) for x in _VSTR.split())}
        ve_e["GREENNET_CONFIG"] = '{"enabled":false}'
        c_js = '{"local":{"cpu_max_bytes":0,"gpu_max_bytes":21474836480},'
        ve_e["MM_EMBEDDING_CACHE_CONFIG"] = c_js + '"remote":{"enable":false}}'
        ve, vec, vmc = _mk_cfgs(ve_e)
        mk = mmf.MultimodalMixinFactory.create_multimodal_process_engine
        kw = dict(model_config=vmc, engine_config=vec, vit_config=ve.vit_config)
        eng = mk(device="cuda:0", **kw)
        self.addCleanup(eng.stop)
        srv = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
        add_s = pbg.add_MultimodalRpcServiceServicer_to_server
        add_s(vrs.MultimodalRpcServer(eng), srv)
        port = srv.add_insecure_port("127.0.0.1:0")
        srv.start()
        self.addCleanup(lambda: srv.stop(0).wait())
        opts = [(f"grpc.max_{d}_message_length", 1 << 30) for d in ("send", "receive")]
        ch = grpc.aio.insecure_channel(f"127.0.0.1:{port}", options=opts)
        stub, cli = pbg.MultimodalRpcServiceStub(ch), mcm.MasterClient()
        try:
            fe_e = {**cm, **dict(x.split("=", 1) for x in _FSTR.split())}
            fe, _, fmc = _mk_cfgs(fe_e, nccl_comm_config=None)
            vis_ = brv.create_backend_rpc_server_visitor(fe, fmc)
            vis_.master_client, tok = cli, tk.BaseTokenizer(ckpt)
            sw = fmc.special_tokens.stop_words_id_list
            rp = cr.RendererParams("hy_v4_flash", fmc.max_seq_len, tok.eos_token_id, sw)
            ge, rc_ = fe.generate_env_config, fe.render_config
            ren_m = hr.Hy4FlashRenderer(tok, rp, ge, rc_)
            buf = io.BytesIO()
            Image.new("RGB", (64, 64), (120, 40, 200)).save(buf, format="JPEG")
            url = f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}"
            ip1, ip2, ra, rt = "127.0.0.1", "127.0.0.2", gc.RoleAddr, gc.RoleType
            va = ra(role=rt.VIT, ip=ip1, http_port=1, grpc_port=port)
            pa = ra(role=rt.PREFILL, ip=ip2, http_port=8000, grpc_port=8001)
            st = dict(role="VIT", server_ip=ip1, http_port=1, grpc_port=port)
            cp, ct, im = oai.ContentPart, oai.ContentPartTypeEnum, oai.ImageURL
            p1 = cp(type=ct.image_url, image_url=im(url=url))
            p2 = cp(type=ct.text, text="D")
            msg = oai.ChatMessage(role=oai.RoleEnum.user, content=[p1, p2])
            ren = ren_m.render_chat(oai.ChatCompletionRequest(messages=[msg]))
            ids = torch.tensor(ren.input_ids, dtype=torch.int32)
            gcfg = gc.GenerateConfig()
            req = bdt.GenerateInput(2001, ids, ren.multimodal_inputs, gcfg)
            r1 = mcm.FlexlbResponse(role_addrs=[va], result={"server_status": [st]})
            r2 = mcm.FlexlbResponse.ok([pa, va])
            cli.get_backend_role_addrs = AsyncMock(side_effect=[r1, r2])
            self.assertIsNone(await vis_.get_master_route_addrs(req))
            wire = pb.MultimodalInputsPB(request_id=2101)
            wire.multimodal_inputs.extend(rc.iter_multimodal_inputs(req, gcfg))
            out = await stub.RemoteMultimodalEmbedding(wire, timeout=120)
            self.assertGreater(gu.trans_tensor(out.multimodal_embedding).shape[0], 0)
        finally:
            await cli.close()
            await ch.close()


if __name__ == "__main__":
    unittest.main()
