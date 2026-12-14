"""Unit tests for Hy4-Flash OpenAI renderer, thinking/tool parsers, and Mint V4.1."""

import json
import os
import random
import shutil
import tempfile
from unittest import IsolatedAsyncioTestCase, main

import rtp_llm.openai.api_datatype as oai
import rtp_llm.openai.reasoning_effort as reff
import rtp_llm.openai.renderers.hy4flash_renderer as hr
import rtp_llm.utils.base_model_datatypes as bdt
import torch
from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import GenerateConfig, ThinkingMode
from rtp_llm.config.py_config_modules import GenerateEnvConfig, RenderConfig
from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer
from rtp_llm.openai.openai_endpoint import OpenaiEndpoint
from rtp_llm.openai.renderer_factory import ChatRendererFactory
from rtp_llm.openai.renderers.custom_renderer import RendererParams, ThinkStatus
from rtp_llm.openai.renderers.hy4flash_renderer import Hy4FlashRenderer
from rtp_llm.openai.renderers.sglang_helpers.entrypoints.openai import protocol as sgl
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

_HYTK = ":opensource"
_SP_RAW = (
    "120000:<｜hy_start{h}｜> 120001:<｜hy_middle{h}｜> 120025:<｜hy_end{h}｜> "
    "120029:<think{h}> 120030:</think{h}> 120033:<tool_call{h}> 120034:</tool_call{h}> "
    "120035:<tool_calls{h}> 120036:</tool_calls{h}> 120037:<tool_response{h}> "
    "120038:</tool_response{h}> 120039:<｜reasoning_mode{h}｜> 120040:<arg_key{h}> "
    "120041:</arg_key{h}> 120042:<arg_value{h}> 120043:</arg_value{h}> "
    "120118:<｜hy_image▁start{h}｜> 120119:<｜hy_image▁end{h}｜> "
    "120120:<｜hy_image▁pad{h}｜> 120122:<｜hy_video▁start{h}｜> "
    "120123:<｜hy_video▁end{h}｜> 120124:<｜hy_video▁pad{h}｜>"
).format(h=_HYTK)
_SPECIAL = {int(k): v for k, v in (s.split(":", 1) for s in _SP_RAW.split())}
_DCKPT = (
    "/mnt/fuse/smoke-test/hf/"
    "Tencent-Hunyuan--Hy4-flash-FP8--02b4409ce1b001a6fea1cf13f58b7b84be00c1eb"
)
_EK = "HY4FLASH_CKPT_PATH"
_CKPT = os.environ[_EK] if _EK in os.environ else _DCKPT
_WORDS = (
    "system user assistant tool hello world Describe Watch and then get_weather "
    "get_time city Hangzhou count flag reasoning answer reasoning_effort:high "
    "reasoning_effort:max reasoning_effort:no_think 1 true"
).split() + ["\n", " "]
_EFFORTS = (
    ("no_think", ("no_think", "none", "minimal")),
    ("high", (None, "low", "medium", "high", 50)),
    ("max", ("xhigh", "max", 95)),
)


def _ax(k, v):
    s = f"{hr._ARG_KEY_START}{k}{hr._ARG_KEY_END}"
    return f"{s}{hr._ARG_VALUE_START}{v}{hr._ARG_VALUE_END}"


def _tx(name, *kvs):
    return f"{hr._TOOL_START}{name}{''.join(_ax(k, v) for k, v in kvs)}{hr._TOOL_END}"


def _txt(t):
    return oai.ContentPart(type=oai.ContentPartTypeEnum.text, text=t)


def _mm(is_vid, url, **pp_kw):
    pp = oai.MMPreprocessConfigPart(**pp_kw) if pp_kw else None
    en, iu = oai.ContentPartTypeEnum, oai.ImageURL(url=url)
    tp = en.video_url if is_vid else en.image_url
    kw = {"video_url": iu} if is_vid else {"image_url": iu}
    return oai.ContentPart(type=tp, preprocess_config=pp, **kw)


def _req(content="hello", *, role=oai.RoleEnum.user, **kw):
    return oai.ChatCompletionRequest(
        messages=[oai.ChatMessage(role=role, content=content)], **kw
    )


def _build_tok(out_dir, tpl):
    os.makedirs(out_dir, exist_ok=True)
    vocab = {"<pad>": 0, "<unk>": 1}
    for w in _WORDS:
        if w not in vocab:
            vocab[w] = len(vocab)
    vocab.update({s: i for i, s in sorted(_SPECIAL.items())})
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r"[ \n]"), behavior="isolated")
    tok.decoder = decoders.Fuse()
    sp = [AddedToken(t, special=True) for t in ("<pad>", "<unk>", *_SPECIAL.values())]
    tok.add_special_tokens(sp)
    kw = dict(pad_token="<pad>", unk_token="<unk>", bos_token=_SPECIAL[120000])
    kw["eos_token"] = _SPECIAL[120025]
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, **kw)
    fast.chat_template = tpl
    fast.save_pretrained(out_dir)
    return out_dir


def _tools(as_sgl=False):
    ps = "city:string count:integer flag:boolean meta:object".split()
    pr = {k: {"type": v} for k, v in (s.split(":") for s in ps)}
    p1 = {"type": "object", "properties": pr, "required": ["city"]}
    p2 = {"type": "object", "properties": {}}
    tc = sgl.Tool if as_sgl else oai.GPTToolDefinition
    fc = sgl.Function if as_sgl else oai.GPTFunctionDefinition
    f1 = fc(name="get_weather", description="w", parameters=p1)
    f2 = fc(name="get_time", description="t", parameters=p2)
    return [tc(type="function", function=f1), tc(type="function", function=f2)]


def _run_det(text, tools, step_fn):
    det, norms, calls, pos = hr.Hy4ToolDetector(), [], {}, 0
    while pos < len(text):
        st = step_fn()
        res = det.parse_streaming_increment(text[pos : pos + st], tools)
        pos += st
        norms.append(res.normal_text or "")
        for c in res.calls:
            sl = calls.setdefault(c.tool_index, {"name": "", "args": ""})
            sl["name"], sl["args"] = c.name or sl["name"], sl["args"] + (
                c.parameters or ""
            )
    norms.append(det.flush("", tools).normal_text or "")
    return "".join(norms), calls


def _mk_lp(ids, sl, ol, fin, lp=-0.3):
    n = len(ids)
    kw = dict(output_ids=torch.tensor([ids], dtype=torch.int32), finished=fin)
    kw.update(aux_info=bdt.AuxInfo(input_len=sl, output_len=ol))
    kw.update(token_logprobs=torch.full((n,), lp), top_logprobs=torch.empty((n, 0)))
    kw["top_logprob_token_ids"] = torch.empty((n, 0), dtype=torch.int32)
    return bdt.GenerateOutput(logprobs_offset=0, logprobs_count=n, **kw)


async def _gen_out(chunks, sl, with_lp=False):
    tot = 0
    for i, ch in enumerate(chunks):
        tot += len(ch)
        fin = i == len(chunks) - 1
        if with_lp:
            out = _mk_lp(ch, sl, tot, fin)
        else:
            aux = bdt.AuxInfo(input_len=sl, output_len=tot)
            ft = torch.full((1,), fin, dtype=torch.bool)
            ids_t = torch.tensor([ch], dtype=torch.int)
            out = bdt.GenerateOutput(output_ids=ids_t, finished=ft, aux_info=aux)
        yield bdt.GenerateOutputs(generate_outputs=[out])


class _CharTok:
    def __init__(self) -> None:
        self.chat_template = None
        ks = (120025, 120029, 120030, 120033, 120034, 120035, 120036)
        self.sp = {_SPECIAL[k]: k for k in (*ks, 120040, 120041, 120042, 120043)}
        self.rev = {v: k for k, v in self.sp.items()}
        self.ssp = sorted(self.sp, key=len, reverse=True)

    def convert_tokens_to_ids(self, tok):
        return self.sp[tok] if tok in self.sp else None

    def encode(self, text, add_special_tokens=True):
        del add_special_tokens
        out, i = [], 0
        while i < len(text):
            hit = next((s for s in self.ssp if text.startswith(s, i)), "")
            out.append(self.sp[hit] if hit else 200 + ord(text[i]))
            i += len(hit) if hit else 1
        return out

    def decode(self, ids, **kwargs):
        del kwargs
        r = self.rev
        return "".join(
            r[t] if t in r else (chr(t - 200) if t >= 200 else "") for t in ids
        )


class Hy4FlashRendererTest(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp(prefix="hy4_renderer_test_")
        self.addCleanup(shutil.rmtree, self.tmp_dir, ignore_errors=True)
        tp = os.path.join(_CKPT, "chat_template.jinja")
        tpl = open(tp).read() if os.path.exists(tp) else None
        self.tok_jinja = BaseTokenizer(_build_tok(f"{self.tmp_dir}/j", tpl))
        self.tok_none = BaseTokenizer(_build_tok(f"{self.tmp_dir}/n", None))

    def _make_renderer(
        self, tokenizer, *, model_type="hy_v4_flash", think_mode=1, via_factory=False
    ) -> Hy4FlashRenderer:
        p = RendererParams(model_type, 4096, 120025, [[120025]])
        ge, rc = GenerateEnvConfig(), RenderConfig()
        ge.think_mode = think_mode
        if via_factory:
            r = ChatRendererFactory.get_renderer(tokenizer, p, ge, render_config=rc)
            assert type(r) is Hy4FlashRenderer
            return r
        return Hy4FlashRenderer(tokenizer, p, ge, render_config=rc)

    async def _run(self, r, req, chunks, *, sl=8, st=True, lp=False, stops=None):
        kw = dict(thinking_mode=ThinkingMode.ENABLED, is_streaming=st)
        gc = GenerateConfig(stop_words_str=stops or [], **kw)
        stream = r.render_response_stream(_gen_out(chunks, sl, lp), req, gc)
        return await OpenaiEndpoint._collect_complete_response(stream, None)

    def test_factory_registration_and_reasoning_format(self) -> None:
        from rtp_llm.config.response_format_compiler import ResponseFormatPlan

        for mtype in (
            "hy_v4_flash",
            "hy_v4_flash_dfly",
            "hy_v4",
            "hy_v4_dfly",
            "hy_v4_vl",
        ):
            renderer = self._make_renderer(
                self.tok_none, model_type=mtype, via_factory=True
            )
            fmt = renderer.get_reasoning_format()
            # Hy4 prompts prefill <think:opensource> in thinking mode, so grammar
            # reasoning envelopes must keep begin="" to avoid duplicating the tag.
            self.assertEqual(fmt.tag_begin, "")
            self.assertEqual(fmt.tag_end, f"</think{_HYTK}>")
            gen_cfg = GenerateConfig(
                thinking_mode=ThinkingMode.ENABLED, in_think_mode=True
            )
            plan = ResponseFormatPlan.compile(gen_cfg, reasoning_format=fmt)
            self.assertIsNotNone(plan.engine_constraint)
            assert plan.engine_constraint is not None
            envelope = plan.engine_constraint.value
            assert type(envelope) is dict
            think_tag = envelope["format"]["elements"][0]
            self.assertEqual(think_tag["begin"], "")
            self.assertEqual(think_tag["end"], f"</think{_HYTK}>")

    def test_reasoning_effort_mint_v41_and_tool_history(self) -> None:
        eq, cm, re_ = self.assertEqual, oai.ChatMessage, oai.RoleEnum
        for want, raws in _EFFORTS:
            for raw in raws:
                eq(reff.normalize_hy4_reasoning_effort(raw), want)
        reff.validate_reasoning_effort_for_model(75, "hy_v4_flash")
        reff.validate_reasoning_effort_for_model("minimal", "hy_v4_flash")
        for bad in (True, False, 0, 101, "invalid"):
            with self.assertRaises(ValueError):
                reff.validate_reasoning_effort_for_model(bad, "hy_v4_flash")

        rj = self._make_renderer(self.tok_jinja)
        r_dis = _req(thinking=oai.ThinkingConfig(type="disabled"))
        eq(rj.resolve_thinking_mode(r_dis), ThinkingMode.DISABLED)
        p_dis = rj.render_chat(r_dis).rendered_prompt
        asst = f"<｜hy_start{_HYTK}｜>assistant<｜hy_middle{_HYTK}｜>"
        self.assertIn("reasoning_effort:no_think", p_dis)
        self.assertTrue(p_dis.endswith(f"{asst}{hr._THINK_START}{hr._THINK_END}"))

        r_num = _req(reasoning_effort=95, thinking=oai.ThinkingConfig(type="enabled"))
        eq(rj.resolve_thinking_mode(r_num), ThinkingMode.ENABLED)
        p_max = self._make_renderer(self.tok_none).render_chat(r_num).rendered_prompt
        self.assertIn("reasoning_effort:max", p_max)
        self.assertTrue(p_max.endswith(f"{asst}{hr._THINK_START}"))

        tools, c2 = _tools(), {"type": "function", "function": {"name": "get_weather"}}
        for ch in ("required", c2):
            rq = _req(tools=tools, tool_choice=ch)
            rj.apply_chat_completion_constraints(rq, GenerateConfig())
        p_none = rj.render_chat(_req(tools=tools, tool_choice="none")).rendered_prompt
        self.assertNotIn("<tools>", p_none)

        arg_s = '{"city": "Hangzhou", "count": 1, "flag": true}'
        fn = oai.FunctionCall(name="get_weather", arguments=arg_s)
        tc = oai.ToolCall(id="c1", type="function", function=fn)
        am = cm(role=re_.assistant, content="", reasoning_content="r", tool_calls=[tc])
        m0, m1 = cm(role=re_.system, content="sys"), cm(role=re_.user, content="hello")
        m3 = cm(role=re_.tool, tool_call_id="c1", content='{"temp": 20}')
        t_req = oai.ChatCompletionRequest(messages=[m0, m1, am, m3], tools=tools)
        tr_e = f"<tool_response{_HYTK}>" + '{"temp": 20}' + f"</tool_response{_HYTK}>"
        for tok in (self.tok_jinja, self.tok_none):
            pr = self._make_renderer(tok).render_chat(t_req).rendered_prompt
            self.assertTrue('"name": "get_weather"' in pr and tr_e in pr)
            self.assertIn(f"{hr._TOOL_START}get_weather", pr)
            for k, v in (("city", "Hangzhou"), ("count", "1"), ("flag", "true")):
                self.assertIn(_ax(k, v), pr)

    def test_multimodal_urls_errors_and_real_ckpt_parity(self) -> None:
        eq = self.assertEqual
        iu, vu = "https://example.com/a.png", "https://example.com/b.mp4"

        def _chk_ids(ids):
            ii, vi = ids.index(120118), ids.index(120122)
            eq(ids[ii : ii + 3], [120118, 120120, 120119])
            eq(ids[vi : vi + 3], [120122, 120124, 120123])

        pts = [_txt("D "), _mm(False, iu, max_pixels=1024), _mm(True, vu, fps=2)]
        req, simg = _req(pts), _req([_mm(False, iu)], role=oai.RoleEnum.system)
        for tok in (self.tok_jinja, self.tok_none):
            r = self._make_renderer(tok)
            out = r.render_chat(req)
            eq([m.url for m in out.multimodal_inputs], [iu, vu])
            mts = [bdt.MMUrlType(int(m.mm_type)) for m in out.multimodal_inputs]
            eq(mts, [bdt.MMUrlType.IMAGE, bdt.MMUrlType.VIDEO])
            m0, m1 = out.multimodal_inputs
            eq(m0.mm_preprocess_config.max_pixels, 1024)
            eq(m1.mm_preprocess_config.fps, 2)
            _chk_ids(out.input_ids)
            with self.assertRaises(FtRuntimeException):
                r.render_chat(simg)

        rj, ct = self._make_renderer(self.tok_jinja), oai.ContentPartTypeEnum
        for pt in (ct.image_url, ct.video_url):
            bad = oai.ContentPart.model_construct(
                type=pt, image_url=None, video_url=None
            )
            with self.assertRaises(FtRuntimeException) as ctx:
                rj.render_chat(_req([bad]))
            eq(ctx.exception.exception_type, ExceptionType.INVALID_PARAMS)

        if os.path.exists(os.path.join(_CKPT, "tokenizer.json")):
            rt = BaseTokenizer(_CKPT)
            req_r = _req([_txt("L "), _mm(False, iu), _mm(True, vu)], tools=_tools())
            out = self._make_renderer(rt, via_factory=True).render_chat(req_r)
            _chk_ids(out.input_ids)
            sid = rt.encode("system", add_special_tokens=False)[0]
            eq(out.input_ids[:2], [120000, sid])

    def test_split_chunk_and_incomplete_arg_detectors(self) -> None:
        eq = self.assertEqual
        rd = hr.Hy4ReasoningDetector(stream_reasoning=True, force_reasoning=True)
        st = f"reasoning{hr._THINK_END}answer"
        rl = [rd.parse_streaming_increment(st[i : i + 2]) for i in range(0, len(st), 2)]
        rl.append(rd.flush(""))
        eq("".join(r.reasoning_text for r in rl), "reasoning")
        eq("".join(r.normal_text for r in rl), "answer")

        ts = _tools(as_sgl=True)
        wx = _tx("get_weather", ("city", "Hangzhou"), ("count", "1"), ("flag", "true"))
        xml = f"pre{hr._TOOLCALLS_START}{wx}{_tx('get_time')}{hr._TOOLCALLS_END}post"
        nm, cs = _run_det(xml, ts, lambda: 3)
        eq((nm, cs[0]["name"]), ("prepost", "get_weather"))
        eq(json.loads(cs[0]["args"]), {"city": "Hangzhou", "count": 1, "flag": True})
        eq((cs[1]["name"], json.loads(cs[1]["args"])), ("get_time", {}))

        bh = f"{hr._TOOL_START}get_weather{_ax('city', 'Hangzhou')}"
        bt = f"{hr._ARG_KEY_START}dangling{hr._TOOL_END}{_tx('get_time')}"
        br = f"{hr._TOOLCALLS_START}{bh}{bt}{hr._TOOLCALLS_END}done"
        rng = random.Random(303)
        for sfn in (lambda: 1, lambda: rng.randint(1, 4)):
            nm, cs = _run_det(br, ts, sfn)
            eq((nm, cs[0]["name"]), ("done", "get_weather"))
            eq(json.loads(cs[0]["args"]), {"city": "Hangzhou"})
            eq((cs[1]["name"], json.loads(cs[1]["args"])), ("get_time", {}))

    async def test_streaming_continuation_stops_logprobs_and_multi_n(self) -> None:
        eq, cm, re_ = self.assertEqual, oai.ChatMessage, oai.RoleEnum
        rj = self._make_renderer(self.tok_jinja, via_factory=True)
        req0 = _req(tools=_tools())
        sl = len(rj.render_chat(req0).input_ids)
        w2 = _tx("get_weather", ("city", "Hangzhou"), ("count", "1"))
        raw = f"reasoning{hr._THINK_END}{hr._TOOLCALLS_START}{w2}{hr._TOOLCALLS_END}"
        oids = self.tok_jinja.tokenizer.encode(raw, add_special_tokens=False) + [120025]
        for sf in (True, False):
            chks = [[i] for i in oids] if sf else [oids]
            ch = (await self._run(rj, req0, chks, sl=sl, st=sf)).choices[0]
            eq(ch.finish_reason, oai.FinisheReason.tool_calls)
            eq(ch.message.reasoning_content, "reasoning")
            tc0 = ch.message.tool_calls[0]
            eq((len(ch.message.tool_calls), tc0.function.name), (1, "get_weather"))
            eq(json.loads(tc0.function.arguments), {"city": "Hangzhou", "count": 1})

        ct = _CharTok()
        rc = self._make_renderer(ct, via_factory=True)
        msgs = [cm(role=re_.user, content="Hi"), cm(role=re_.assistant, content="P")]
        cp = rc._create_reasoning_parser(oai.ChatCompletionRequest(messages=msgs))
        assert cp is not None and not cp.detector._in_reasoning

        req1 = _req("Weather?", tools=_tools(), stop=["STOP_HERE"], logprobs=True)
        wp = _tx("get_weather", ("city", "Paris"))
        r1 = f"plan{hr._THINK_END}{hr._TOOLCALLS_START}{wp}{hr._TOOLCALLS_END}AnsSTOP_HEREt"
        ids, rng, chks, pos = ct.encode(r1), random.Random(404), [], 0
        while pos < len(ids):
            k = rng.randint(1, 4)
            chks.append(ids[pos : pos + k])
            pos += k
        for cl, sf in (([ids], False), (chks, True)):
            resp = await self._run(rc, req1, cl, st=sf, lp=True, stops=["STOP_HERE"])
            ch = resp.choices[0]
            eq((ch.message.reasoning_content, ch.message.content), ("plan", "Ans"))
            assert ch.message.tool_calls and ch.logprobs and ch.logprobs.content
            args_j = json.loads(ch.message.tool_calls[0].function.arguments)
            eq(args_j, {"city": "Paris"})

        st = (await rc._create_status_list(1, req1))[0]
        st.delta_output_string = st.reasoning_logprob_text = "partSTOP_HERE_leaked"
        st.output = _mk_lp([200], 4, 1, True, lp=-0.2)
        cpay = rc._compact_payload(st.output)
        rc._accumulate_compact_logprobs(st, st.output.output_ids, cpay)
        ts_ = [ThinkStatus(enable_think_mode=True, is_streaming=True)]
        d0 = (await rc._flush_buffer([st], ["STOP_HERE"], True, ts_)).choices[0].delta
        eq((d0.reasoning_content, d0.content), ("part", None))
        eq(st.finish_reason, oai.FinisheReason.stop)

        r2 = _req("hi", tools=_tools()[:1], n=2)
        sts = await self._make_renderer(self.tok_jinja)._create_status_list(2, r2)
        eq(len(sts), 2)
        self.assertTrue(sts[0].detector and sts[0].detector is not sts[1].detector)
        rp0, rp1 = sts[0].reasoning_parser, sts[1].reasoning_parser
        self.assertTrue(rp0 and rp0 is not rp1)


if __name__ == "__main__":
    main()
