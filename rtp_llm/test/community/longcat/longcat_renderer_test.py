"""Unit tests for LongCat-2.5 OpenAI ChatRenderer (multimodal, thinking, tool calls)."""

import json
import os
import random
import shutil
import tempfile
from unittest import IsolatedAsyncioTestCase, main

import torch
from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import GenerateConfig, ThinkingMode
from rtp_llm.config.py_config_modules import GenerateEnvConfig, RenderConfig
from rtp_llm.frontend.tokenizer_factory.tokenizer_factory import TokenizerFactory
from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer
from rtp_llm.frontend.tokenizer_factory.tokenizers.longcat_tokenizer import (
    LongCatTokenizer,
)
from rtp_llm.openai import api_datatype as dt
from rtp_llm.openai.openai_endpoint import OpenaiEndpoint
from rtp_llm.openai.renderer_factory import ChatRendererFactory
from rtp_llm.openai.renderers import longcat_renderer as lr
from rtp_llm.openai.renderers.custom_renderer import RendererParams
from rtp_llm.openai.renderers.sglang_helpers.entrypoints.openai import protocol as sg_p
from rtp_llm.utils import base_model_datatypes as bmd
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

LONGCAT_JINJA_TEMPLATE = (
    "{%- for message in messages -%}{%- if message['role'] == 'system' -%}<longcat_system>"
    "{{ message['content'] }}\n{%- elif message['role'] == 'user' -%}<longcat_user>"
    "{%- if message['content'] is string -%}{{ message['content'] }}{%- else -%}"
    "{%- for part in message['content'] -%}{%- if part['type'] == 'text' -%}{{ part['text'] }}"
    "{%- elif part['type'] in ['image', 'image_url'] -%}<longcat_img_start><longcat_img_end>"
    "{%- elif part['type'] in ['video', 'video_url'] -%}<longcat_video_start><longcat_video_end>"
    "{%- endif -%}{%- endfor -%}{%- endif -%}{%- elif message['role'] == 'assistant' -%}"
    "<longcat_assistant>{{ message['content'] or '' }}</longcat_s>{%- endif -%}{%- endfor -%}"
    "{%- if add_generation_prompt -%}<longcat_assistant>{%- endif -%}"
)
_S3 = ("pad", "end", "start")
_SP_MAP = {214 + i: f"<longcat_video_{s}>" for i, s in enumerate(_S3)}
_SP_MAP |= {221 + i: f"<longcat_img_{s}>" for i, s in enumerate(_S3)}
_P4 = ("think", "tool_call", "arg_key", "arg_value")
_TAGS = [t for n in _P4 for t in (f"<longcat_{n}>", f"</longcat_{n}>")]
_TAGS += [f"<longcat_{n}>" for n in ("system", "user", "assistant")]
_W0 = "get_weather city Beijing reasoning answer Describe Watch and hello then"
_WORDS = (_W0 + " summarize").split() + ["\n", " "]
_sp = lambda i: _SP_MAP[i] if i in _SP_MAP else f"<lc_special_{i}>"
_dz = lambda ks, vs: dict(zip(ks.split(), vs))
_u_req = lambda c="hello", **kw: dt.ChatCompletionRequest(
    messages=[dt.ChatMessage(role=dt.RoleEnum.user, content=c)], **kw
)


def _xml_call(fn, kvs=()):
    ak, av = "<longcat_arg_key>", "</longcat_arg_key>\n<longcat_arg_value>"
    body = "".join(f"{ak}{k}{av}{v}</longcat_arg_value>\n" for k, v in kvs)
    return f"<longcat_tool_call>{fn}\n{body}</longcat_tool_call>"


def _gpt_tool(name, props, req=None):
    p = {"type": "object", "properties": props} | ({"required": req} if req else {})
    fn = dt.GPTFunctionDefinition(name=name, description=name, parameters=p)
    return dt.GPTToolDefinition(function=fn)


def _sg_tool(name, props):
    f = sg_p.Function(
        name=name, description=name, parameters={"type": "object", "properties": props}
    )
    return sg_p.Tool(type="function", function=f)


def _build_tok(out_dir, tpl):
    os.makedirs(out_dir, exist_ok=True)
    vocab = {"<pad>": 0, "<longcat_s>": 1, "</longcat_s>": 2, "<unk>": 3}
    for s in _WORDS + _TAGS:
        vocab[s] = len(vocab)
    for i in range(len(vocab), 224):
        vocab[_sp(i)] = i
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r"[ \n]"), behavior="isolated")
    tok.decoder = decoders.Fuse()
    sp = ["<pad>", "<longcat_s>", "</longcat_s>", "<unk>"]
    sp += [_sp(i) for i in range(199, 224)]
    tok.add_special_tokens([AddedToken(t, special=True) for t in sp])
    tok.add_tokens([AddedToken(t, special=False, normalized=False) for t in _TAGS])
    ks = "bos_token eos_token pad_token unk_token"
    vs = ["<longcat_s>", "</longcat_s>", "<pad>", "<unk>"]
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, **_dz(ks, vs))
    fast.chat_template = tpl
    fast.save_pretrained(out_dir)
    return out_dir


class _CharTok:
    SP = {"</longcat_s>": 2, **{t: 100 + i for i, t in enumerate(_TAGS[:8])}}

    def __init__(self):
        self.chat_template, self.rev = None, {v: k for k, v in self.SP.items()}
        self.sps = sorted(self.SP, key=len, reverse=True)

    convert_tokens_to_ids = lambda self, tok: self.SP[tok] if tok in self.SP else None

    def encode(self, text, add_special_tokens=True):
        out, i = [], 0
        while i < len(text):
            m = next((sp for sp in self.sps if text.startswith(sp, i)), None)
            out.append(self.SP[m] if m else 200 + ord(text[i]))
            i += len(m) if m else 1
        return out

    def decode(self, ids, **kw):
        f = lambda t: (
            self.rev[t] if t in self.rev else (chr(t - 200) if t >= 200 else "")
        )
        return "".join(f(t) for t in ids)


async def _gen_out(chunks, seq_len, lp=False):
    tot = 0
    for idx, ch in enumerate(chunks):
        tot, n, fin = tot + len(ch), len(ch), idx == len(chunks) - 1
        aux = bmd.AuxInfo(input_len=seq_len, output_len=tot)
        if lp:
            k1 = "output_ids finished aux_info token_logprobs top_logprob_token_ids"
            k1 += " top_logprobs logprobs_offset logprobs_count"
            t_id, t_lp = torch.tensor([ch], dtype=torch.int32), torch.full((n,), -0.5)
            v1 = [t_id, fin, aux, t_lp, torch.empty((n, 0), dtype=torch.int32)]
            kw = _dz(k1, v1 + [torch.empty((n, 0)), 0, n])
        else:
            k0 = "hidden_states output_ids finished aux_info loss logits"
            t_id = torch.tensor([ch], dtype=torch.int)
            t_f = torch.full((1,), fin, dtype=torch.bool)
            kw = _dz(k0, [None, t_id, t_f, aux, None, None])
        yield bmd.GenerateOutputs(generate_outputs=[bmd.GenerateOutput(**kw)])


class LongCatRendererTest(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp(prefix="lc_renderer_test_")
        self.addCleanup(shutil.rmtree, self.tmp_dir, ignore_errors=True)
        jdir, ndir = os.path.join(self.tmp_dir, "j"), os.path.join(self.tmp_dir, "n")
        self.tok_jinja = BaseTokenizer(_build_tok(jdir, LONGCAT_JINJA_TEMPLATE))
        self.tok_none = BaseTokenizer(_build_tok(ndir, None))

    def _mk_r(self, tok, *, think="disabled", factory=False):
        p = RendererParams("longcat_2_5", 2048, 2, [[2]])
        ge, rc = GenerateEnvConfig(), RenderConfig()
        ge.think_mode = think
        if factory:
            r = ChatRendererFactory.get_renderer(
                tok, p, generate_env_config=ge, render_config=rc
            )
            assert type(r) is lr.LongCatRenderer
            return r
        return lr.LongCatRenderer(tok, p, ge, render_config=rc)

    async def _collect(self, r, req, ids, sl, *, stream, tm=None):
        kw = {"is_streaming": stream}
        if tm is not None:
            kw["thinking_mode"] = tm
        g = _gen_out([[t] for t in ids], sl)
        if not stream:
            g = await r._merge_non_streaming_outputs(g)
        st = r.render_response_stream(g, req, GenerateConfig(**kw))
        cg = OpenaiEndpoint._complete_stream_response(st, None)
        async for _ in cg:
            pass
        return await cg.gen_complete_response_once()

    async def test_multimodal_thinking_tool_call_eos_and_status_isolation(self) -> None:
        iu, vu = "https://example.com/sample.png", "https://example.com/sample.gif"
        CP, E = dt.ContentPart, dt.ContentPartTypeEnum
        p0 = CP(type=E.text, text="Describe ")
        p1 = CP(type=E.image_url, image_url=dt.ImageURL(url=iu))
        p2 = CP(type=E.text, text=" and ")
        p3 = CP(type=E.video_url, video_url=dt.ImageURL(url=vu))
        for r in (self._mk_r(self.tok_jinja, factory=True), self._mk_r(self.tok_none)):
            res = r.render_chat(_u_req([p0, p1, p2, p3]))
            assert "<longcat_img_start><longcat_img_end>" in res.rendered_prompt
            assert "<longcat_video_start><longcat_video_end>" in res.rendered_prompt
            ids = res.input_ids
            for s, e in ((223, 222), (216, 215)):
                assert s in ids and ids[ids.index(s) + 1] == e
            assert [m.url for m in res.multimodal_inputs] == [iu, vu]
            ts_ = [bmd.MMUrlType(int(m.mm_type)) for m in res.multimodal_inputs]
            assert ts_ == [bmd.MMUrlType.IMAGE, bmd.MMUrlType.VIDEO]

        rt = self._mk_r(self.tok_jinja, think="enabled", factory=True)
        tm = ThinkingMode.ENABLED
        req_t = _u_req(extra_configs=GenerateConfig(thinking_mode=tm))
        sl_t, tk_j = len(rt.render_chat(req_t).input_ids), self.tok_jinja.tokenizer
        enc = lambda s: tk_j.encode(s, add_special_tokens=False) + [2]
        ids_t = enc("<longcat_think>reasoning</longcat_think>answer")
        for st in (True, False):
            resp = await self._collect(rt, req_t, ids_t, sl_t, stream=st, tm=tm)
            m = resp.choices[0].message
            assert m.reasoning_content and m.reasoning_content.strip() == "reasoning"
            assert m.content.strip() == "answer"
        rf = self._mk_r(self.tok_jinja, factory=True)
        t_w = _gpt_tool("get_weather", {"city": {"type": "string"}}, ["city"])
        req_f = _u_req(tools=[t_w])
        sl_f = len(rf.render_chat(req_f).input_ids)
        ids_f = enc(_xml_call("get_weather", [("city", "Beijing")]))
        for st in (True, False):
            ch = (await self._collect(rf, req_f, ids_f, sl_f, stream=st)).choices[0]
            assert ch.message.tool_calls and len(ch.message.tool_calls) == 1
            tc = ch.message.tool_calls[0]
            assert ch.finish_reason == dt.FinisheReason.tool_calls
            assert type(tc) is dt.ToolCall and tc.function.name == "get_weather"
            assert json.loads(tc.function.arguments) == {"city": "Beijing"}
        td = _build_tok(os.path.join(self.tmp_dir, "eos"), LONGCAT_JINJA_TEMPLATE)
        pk = "type add_prefix_space trim_offsets use_regex"
        pp = _dz(pk, ["ByteLevel", True, False, True])
        u2 = {"tokenizer_class": "BloomTokenizer", "add_eos_token": True}
        for fn, u in (
            ("tokenizer.json", {"post_processor": pp}),
            ("tokenizer_config.json", u2),
        ):
            p = os.path.join(td, fn)
            merged = json.loads(open(p).read()) | u
            open(p, "w").write(json.dumps(merged))
        tok = TokenizerFactory.create(td, td, "longcat_2_5")
        assert type(tok) is LongCatTokenizer
        assert tok.encode("<longcat_user>hello<longcat_assistant>")[-1] != 2
        mids = tok.encode("hello</longcat_s>answer")
        assert 2 in mids[:-1] and mids[-1] != 2
        r_td = self._mk_r(BaseTokenizer(td), factory=True)
        assert r_td.render_chat(_u_req()).input_ids[-1] != 2
        rn = self._mk_r(self.tok_none, think="enabled")
        part = CP.model_construct(type=E.image_url, image_url=None)
        with self.assertRaises(FtRuntimeException) as ctx:
            rn.render_chat(_u_req([part]))
        assert ctx.exception.exception_type == ExceptionType.INVALID_PARAMS
        req_l = _u_req(tools=[_gpt_tool("lookup", {})], n=2)
        s0, s1 = await rn._create_status_list(2, req_l)
        assert s0.detector and s1.detector and s0.detector is not s1.detector
        assert s0.reasoning_parser and s1.reasoning_parser
        assert s0.reasoning_parser is not s1.reasoning_parser

    async def test_detector_streaming_xml_edges_and_logprobs_parity(self) -> None:
        t_rec = _sg_tool("record", {"date": {}, "payload": {"type": "object"}})
        tools = [t_rec, _sg_tool("ping", {})]
        kvs0 = [("date", "2026-12-05"), ("payload", '{"inner": 1}')]
        xml = _xml_call("record", kvs0) + _xml_call("ping")
        exp0 = {"date": "2026-12-05", "payload": {"inner": 1}}
        ns = lr.LongCatToolDetector().detect_and_parse(xml, tools)
        got0 = [(c.name, json.loads(c.parameters)) for c in ns.calls]
        assert got0 == [("record", exp0), ("ping", {})]
        bad = (("NaN", "NaN"), ("(" * 70 + "1," + ")" * 70, None), ("{1, 2}", None))
        for raw_v, ev in bad:
            v, ok = lr._parse_xml_argument_value(raw_v, None)
            assert not ok and (ev is None or v == ev)
        rng = random.Random(2026)
        for tr in range(4):
            det, args, names, norm, pos = lr.LongCatToolDetector(), {}, {}, [], 0
            while pos < len(xml):
                st = 1 if tr == 0 else rng.randint(1, 4)
                res = det.parse_streaming_increment(xml[pos : pos + st], tools)
                pos += st
                norm += [res.normal_text] if res.normal_text else []
                for c in res.calls:
                    if c.name:
                        names[c.tool_index] = c.name
                    if c.parameters:
                        assert not (c.tool_index == 0 and c.parameters == "2")
                        prev = args[c.tool_index] if c.tool_index in args else ""
                        args[c.tool_index] = prev + c.parameters
            end = det.finish(tools)
            norm += [end.normal_text] if end.normal_text else []
            assert "".join(norm) == "" and names[0] == "record" and names[1] == "ping"
            assert json.loads(args[0]) == exp0 and json.loads(args[1]) == {}

        def spec_b(rows):
            pr = {k: ({"type": t} if t else {}) for k, t, _, _ in rows}
            return pr, [(k, v) for k, _, v, _ in rows], {k: e for k, _, _, e in rows}

        r1 = (("day", "", "2026-12-05", "2026-12-05"), ("count", "integer", "42", 42))
        r1 += (("active", "boolean", "true", True),)
        r1 += (("items", "array", "[1, 2]", [1, 2]), ("note", "null", "null", None))
        props, kvs, exp = spec_b(r1 + (("meta", "object", '{"k": 1}', {"k": 1}),))
        ct = _CharTok()
        r = self._mk_r(ct, think="enabled", factory=True)
        req = _u_req("Book 2026-12-05", tools=[_gpt_tool("book", props)], logprobs=True)
        raw_s = "<longcat_think>plan</longcat_think>Ready" + _xml_call("book", kvs)
        ids = ct.encode(raw_s) + [2]
        rng2, rch, pos = random.Random(77), [], 0
        while pos < len(ids):
            st = rng2.randint(1, 4)
            rch.append(ids[pos : pos + st])
            pos += st
        for chunks, st in (([ids], False), (rch, True)):
            gen = _gen_out(chunks, 8, True)
            g = r.render_response_stream(gen, req, GenerateConfig(is_streaming=st))
            ch = (await OpenaiEndpoint._collect_complete_response(g, None)).choices[0]
            assert ch.message.tool_calls and ch.logprobs and ch.logprobs.content
            assert ch.message.reasoning_content == "plan"
            assert ch.message.content == "Ready"
            assert len(ch.message.tool_calls) == 1
            assert json.loads(ch.message.tool_calls[0].function.arguments) == exp
        r2 = (("expr", "string", "x <", "x <"), ("prefix_lt", "string", "</lo", "</lo"))
        r2 += (("flag", "boolean", "True", True),)
        r2 += (
            ("tags", "array", "['a', 'b']", ["a", "b"]),
            ("limit", "integer", "7", 7),
        )
        p2, k2, e2 = spec_b(r2)
        t2, x2 = [_sg_tool("eval_expr", p2)], _xml_call("eval_expr", k2)
        ns2 = lr.LongCatToolDetector().detect_and_parse(x2, t2)
        assert (len(ns2.calls), json.loads(ns2.calls[0].parameters)) == (1, e2)
        det2, ps2 = lr.LongCatToolDetector(), []
        for ch_ in x2:
            inc = det2.parse_streaming_increment(ch_, t2)
            ps2.extend(c.parameters for c in inc.calls)
        assert json.loads("".join(ps2)) == e2


if __name__ == "__main__":
    main()
