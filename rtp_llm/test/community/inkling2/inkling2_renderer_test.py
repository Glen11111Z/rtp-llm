"""Golden prompt rendering and streaming parser tests for Inkling2Renderer."""

from __future__ import annotations

import asyncio
import json
import random
import unittest

import torch
from rtp_llm.config.exceptions import FtRuntimeException
from rtp_llm.config.generate_config import GenerateConfig, ThinkingMode
from rtp_llm.config.py_config_modules import GenerateEnvConfig
from rtp_llm.openai import api_datatype as ad
from rtp_llm.openai.openai_endpoint import OpenaiEndpoint
from rtp_llm.openai.renderer_factory_register import (
    _renderer_factory,
    ensure_renderer_registered,
)
from rtp_llm.openai.renderers import inkling2_renderer as ir
from rtp_llm.openai.renderers.custom_renderer import RendererParams
from rtp_llm.utils.base_model_datatypes import (
    AuxInfo,
    GenerateOutput,
    GenerateOutputs,
    MMUrlType,
)
from transformers.utils.chat_template_utils import _compile_jinja_template

# Authoritative Inkling-2 chat_template.jinja used as golden oracle in unit tests.
INKLING2_CHAT_TEMPLATE_JINJA = r"""
{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}
{%- set role_token = {"user": "<|message_user|>", "assistant": "<|message_model|>",
 "system": "<|message_system|>", "tool": "<|message_tool|>"} -%}
{%- macro emit_thinking_effort() -%}
{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}
{%- if eff is string -%}{%- set key = eff | trim -%}{%- if key not in effort_map -%}
{{- raise_exception("Unknown reasoning_effort: " ~ eff) -}}{%- endif -%}{%- set num = effort_map[key] -%}
{%- else -%}{%- set num = eff | float -%}{%- endif -%}{%- if num < 0.0 or num > 0.99 -%}
{{- raise_exception("reasoning_effort must be in [0.0, 0.99]") -}}{%- endif -%}
{{- "<|message_system|><|content_text|>Thinking effort level: " -}}
{%- if num == 0.0 -%}0{%- else -%}{{ num }}{%- endif -%}{{- "<|end_message|>" -}}{%- endmacro -%}
{%- if tools -%}{%- set tool_state = namespace(specs=[]) -%}{%- for tool in tools -%}
{%- set fn = tool.function if tool.function is defined else tool -%}
{%- set spec = {"description": (fn.description if fn.description is defined and fn.description else ""),
 "name": fn.name, "parameters": (fn.parameters if fn.parameters is defined and fn.parameters else {}),
 "type": (tool.type if tool.type is defined and tool.type else "function")} -%}
{%- set tool_state.specs = tool_state.specs + [spec] -%}{%- endfor -%}
{{- "<|message_system|>tool_declare<|content_xml|>" -}}
{{- tool_state.specs | tojson(sort_keys=true, separators=(",", ":")) -}}{{- "<|end_message|>" -}}{%- endif -%}
{%- set state = namespace(effort_emitted=false) -%}{%- for message in messages -%}
{%- if message.role not in role_token -%}{{- raise_exception("Unknown message role: " ~ message.role) -}}
{%- endif -%}{%- if not state.effort_emitted and message.role != "system" -%}{{- emit_thinking_effort() -}}
{%- set state.effort_emitted = true -%}{%- endif -%}
{%- set header = namespace(text=role_token[message.role]) -%}{%- if message.role == "tool" -%}
{%- if message.name is defined and message.name -%}{%- set header.text = header.text ~ message.name -%}
{%- elif message.tool_call_id is defined and message.tool_call_id -%}{%- for prev in messages -%}
{%- if prev.role == "assistant" and prev.tool_calls -%}{%- for tc in prev.tool_calls -%}
{%- if tc.id is defined and tc.id == message.tool_call_id and tc.function.name is defined -%}
{%- set header.text = header.text ~ tc.function.name -%}{%- endif -%}{%- endfor -%}{%- endif -%}{%- endfor -%}
{%- endif -%}{%- elif message.role == "assistant" and message.name is defined and message.name -%}
{%- set header.text = header.text ~ message.name -%}{%- endif -%}{%- set rtok = header.text -%}
{%- set rendered -%}
{%- if message.role == "assistant" and message.reasoning_content is defined and message.reasoning_content -%}
{{- rtok ~ "<|content_thinking|>" ~ message.reasoning_content ~ "<|end_message|>" -}}{%- endif -%}
{%- if message.content is string and (message.content or not (message.role == "assistant"
 and (message.tool_calls or message.reasoning_content))) -%}
{{- rtok ~ "<|content_text|>" ~ message.content ~ "<|end_message|>" -}}{%- elif message.content -%}
{%- for part in message.content -%}{%- if part is string -%}
{{- rtok ~ "<|content_text|>" ~ part ~ "<|end_message|>" -}}
{%- elif part.type is not defined or part.type in ("text", "input_text") -%}
{%- set text_part = (part.text if part.text is defined and part.text is string else "") -%}
{{- rtok ~ "<|content_text|>" ~ text_part ~ "<|end_message|>" -}}
{%- elif part.type in ("image", "input_image", "image_url") -%}{%- if message.role not in ("user", "tool") -%}
{{- raise_exception("Image content is only supported for user and tool messages") -}}{%- endif -%}
{{- rtok ~ "<|content_image|><|unused_200054|><|end_message|>" -}}
{%- elif part.type in ("audio", "input_audio", "audio_url") -%}
{{- raise_exception("Inkling 2 does not accept audio input") -}}{%- else -%}
{{- raise_exception("Unsupported content part type: " ~ part.type) -}}{%- endif -%}{%- endfor -%}{%- endif -%}
{%- if message.role == "assistant" and message.tool_calls -%}{%- for tc in message.tool_calls -%}
{%- set fn = tc.function -%}{%- if fn.name is not defined or fn.name is not string -%}
{{- raise_exception("tool call function name must be a string") -}}{%- endif -%}
{%- if message.name is defined and message.name and message.name != fn.name -%}
{{- raise_exception("assistant name " ~ message.name ~ " does not match its tool call " ~ fn.name) -}}
{%- endif -%}{%- set args = fn.arguments if fn.arguments is defined and fn.arguments else {} -%}
{%- if args is string -%}
{{- raise_exception("tool call arguments must be a parsed object, not a JSON string; canonicalize upstream") -}}
{%- endif -%}{%- if args is not mapping -%}{{- raise_exception("tool call arguments must be an object") -}}
{%- endif -%}{{- "<|message_model|>" ~ fn.name ~ "<|content_invoke_tool_json|>" -}}
{{- '{"name":' ~ (fn.name | tojson(sort_keys=true, separators=(",", ":"))) ~ ',"args":' -}}{{- "{" -}}
{%- for key, value in args | dictsort(case_sensitive=true) -%}
{{- (key | tojson) ~ ":" ~ (value | tojson(separators=(",", ":"))) -}}{%- if not loop.last -%},{%- endif -%}
{%- endfor -%}{{- "}}<|end_message|>" -}}{%- endfor -%}{%- endif -%}{%- if message.role == "assistant" -%}
{{- "<|content_model_end_sampling|>" -}}{%- endif -%}{%- endset -%}{%- if message.role == "assistant" -%}
{%- generation -%}{{- rendered -}}{%- endgeneration -%}{%- else -%}{{- rendered -}}{%- endif -%}{%- endfor -%}
{%- if not state.effort_emitted -%}{{- emit_thinking_effort() -}}{%- endif -%}
""".strip()

_MM, _MT, _CT = ir.MESSAGE_MODEL_TOKEN, ir.MESSAGE_TOOL_TOKEN, ir.CONTENT_TEXT_TOKEN
_CK, _CI = ir.CONTENT_THINKING_TOKEN, ir.CONTENT_IMAGE_TOKEN
_CJ, _CX = ir.CONTENT_INVOKE_TOOL_JSON_TOKEN, ir.CONTENT_INVOKE_TOOL_TEXT_TOKEN
_CE, _EM = ir.CONTENT_TOOL_ERROR_TOKEN, ir.END_MESSAGE_TOKEN
_EOS, _IP = ir.EOS_TOKEN, ir.IMAGE_PLACEHOLDER_TOKEN
_Req, _Role = ad.ChatCompletionRequest, ad.RoleEnum
_msg = lambda role, content, **kw: ad.ChatMessage(role=role, content=content, **kw)
_dz = lambda ks, vs: dict(zip(ks.split(), vs))


class _StubTok:
    _SP_N = "MESSAGE_USER_TOKEN MESSAGE_MODEL_TOKEN MESSAGE_SYSTEM_TOKEN"
    _SP_N += " MESSAGE_TOOL_TOKEN CONTENT_TEXT_TOKEN CONTENT_IMAGE_TOKEN EOS_TOKEN"
    _SP_N += " CONTENT_THINKING_TOKEN END_MESSAGE_TOKEN CONTENT_TOOL_ERROR_TOKEN"
    _SP_N += " CONTENT_XML_TOKEN BEGIN_OF_TEXT_TOKEN CONTENT_INVOKE_TOOL_JSON_TOKEN"
    _SP_N += " IMAGE_PLACEHOLDER_TOKEN CONTENT_INVOKE_TOOL_TEXT_TOKEN"
    _SP_V = [199999, 200000, 200001, 200002, 200003, 200004, 200005, ir.EOS_TOKEN_ID]
    _SP_V += [200008, ir.END_MESSAGE_TOKEN_ID, 200022, 200024, 200028, 200049]
    _SP_V += [ir.IMAGE_PLACEHOLDER_TOKEN_ID, 200057]
    SPECIAL = dict(
        zip(["<|endoftext|>"] + [ir.__dict__[k] for k in _SP_N.split()], _SP_V)
    )

    def __init__(self) -> None:
        self.chat_template, self.pad_token_id = None, 199999
        self.eos_token_id, self.eos_token = ir.EOS_TOKEN_ID, _EOS
        self._id2sp = {v: k for k, v in self.SPECIAL.items()}
        self._sps = sorted(self.SPECIAL.keys(), key=len, reverse=True)

    def convert_tokens_to_ids(self, t):
        return self.SPECIAL[t] if t in self.SPECIAL else None

    def encode(self, text, add_special_tokens=True):
        del add_special_tokens
        ids, i, n = [], 0, len(text)
        while i < n:
            for sp in self._sps:
                if text.startswith(sp, i):
                    ids.append(self.SPECIAL[sp])
                    i += len(sp)
                    break
            else:
                ids.extend(100 + b for b in text[i].encode("utf-8"))
                i += 1
        return ids

    def decode(self, tids, skip_special_tokens=False):
        tids = [tids] if type(tids) is int else tids
        parts, buf = [], bytearray()
        for tid in tids:
            if tid in self._id2sp:
                if buf:
                    parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                if not skip_special_tokens:
                    parts.append(self._id2sp[tid])
            elif 100 <= tid < 356:
                buf.append(tid - 100)
        if buf:
            parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    tokenize = lambda self, text: self.encode(text, add_special_tokens=False)


def _mk_r(mt="inkling2"):
    tok = _StubTok()
    p = RendererParams(mt, 32768, ir.EOS_TOKEN_ID, [])
    return ir.Inkling2Renderer(tok, p, GenerateEnvConfig()), tok  # type: ignore[arg-type]


def _to_jinja_msgs(messages):
    out = []
    for m in messages:
        d = m.model_dump(exclude_none=True, mode="json")
        for tc in d["tool_calls"] if "tool_calls" in d else ():
            a = tc["function"]["arguments"]
            if type(a) is str:
                tc["function"]["arguments"] = json.loads(a)
        out.append(d)
    return out


def _collect(r, tok, req, chunks, *, stream=True, max_new=512, eos=True, lp=False):
    async def _gen():
        tot, all_c = 0, list(chunks) + ([_EOS] if eos else [])
        for idx, ch in enumerate(all_c):
            ids = tok.encode(ch, add_special_tokens=False)
            if not ids:
                continue
            tot += len(ids)
            kw = {
                "output_ids": torch.tensor([ids], dtype=torch.int32),
                "aux_info": AuxInfo(input_len=16, output_len=tot, reuse_len=0),
            }
            if lp:
                n_ = len(ids)
                lk = "finished token_logprobs top_logprob_token_ids top_logprobs"
                lk += " logprobs_offset logprobs_count"
                lv = [idx == len(all_c) - 1, torch.full((n_,), -0.25)]
                lv += [torch.empty((n_, 0), dtype=torch.int32), torch.empty((n_, 0))]
                kw.update(_dz(lk, lv + [0, n_]))
            yield GenerateOutputs(generate_outputs=[GenerateOutput(**kw)])

    async def _run():
        gc = GenerateConfig(is_streaming=stream, max_new_tokens=max_new)
        st = r.render_response_stream(_gen(), req, gc)
        return await OpenaiEndpoint._collect_complete_response(st, debug_info=None)

    return asyncio.run(_run())


def _parse(text, step=None):
    p, evs = ir.Inkling2StreamParser(), []
    n = max(len(text), 1) if step is None else step
    for i in range(0, max(len(text), 1), n):
        evs.extend(p.feed(text[i : i + n]))
    evs.extend(p.finish())
    j_ = lambda k: "".join(e.text for e in evs if e.kind == k) or None
    tc = lambda e: _dz(
        "index name arguments", [e.tool_index, e.tool_name, e.tool_arguments]
    )
    tcs = [tc(e) for e in evs if e.kind == "tool_call"] or None
    return _dz(
        "content reasoning_content tool_calls stopped",
        [j_("content"), j_("reasoning"), tcs, p.stopped],
    )


class Inkling2RendererRegistrationAndStopWordsTest(unittest.TestCase):
    def test_registered_for_both_small_and_mini(self) -> None:
        for nm in ("inkling2", "inkling2_loop"):
            assert ensure_renderer_registered(nm)
            assert _renderer_factory[nm] is ir.Inkling2Renderer

    def test_stop_words_exclude_end_message_and_include_eos(self) -> None:
        r, _ = _mk_r()
        eids = r.get_all_extra_stop_word_ids_list()
        assert [ir.EOS_TOKEN_ID] in eids and [ir.END_MESSAGE_TOKEN_ID] not in eids
        assert _EOS in r.extra_stop_words and _EM not in r.extra_stop_words


class Inkling2PromptRenderingGoldenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.jinja_tpl = _compile_jinja_template(INKLING2_CHAT_TEMPLATE_JINJA)

    def _chk_j(self, req, eff=None):
        r, tok = _mk_r()
        res = r.render_chat(req)
        kw = {"messages": _to_jinja_msgs(req.messages)}
        if req.tools:
            kw["tools"] = [
                t.model_dump(exclude_none=True, mode="json") for t in req.tools
            ]
        if eff is not None:
            kw["reasoning_effort"] = eff
        exp = self.jinja_tpl.render(**kw)
        assert res.rendered_prompt == exp
        assert ir.BEGIN_OF_TEXT_TOKEN not in res.rendered_prompt
        assert 200028 not in res.input_ids
        assert res.input_ids == tok.encode(exp, add_special_tokens=False)
        return res.rendered_prompt

    def test_single_turn_default_and_system_placement(self) -> None:
        self._chk_j(_Req(messages=[_msg(_Role.user, "Hello")]))
        ms = [_msg(_Role.system, "Sys A"), _msg(_Role.system, "Sys B")]
        p = self._chk_j(_Req(messages=ms + [_msg(_Role.user, "Hi")]))
        assert p.index("Sys B") < p.index("Thinking effort level: 0.9") < p.index("Hi")
        ps = self._chk_j(_Req(messages=[_msg(_Role.system, "Only sys")]))
        assert ps.endswith("Thinking effort level: 0.9<|end_message|>")

    def test_reasoning_effort_enums_floats_and_zero_rendering(self) -> None:
        q = [_msg(_Role.user, "Q")]
        effs = (("none", "0"), ("minimal", "0.1"), ("low", "0.2"), ("medium", "0.7"))
        effs += (("high", "0.9"), ("xhigh", "0.99"), ("max", "0.99"), (0, "0"))
        effs += ((0.0, "0"), (0.35, "0.35"), (0.99, "0.99"))
        for eff, ev in effs:
            p = self._chk_j(_Req(messages=q, reasoning_effort=eff), eff=eff)
            assert f"Thinking effort level: {ev}<|end_message|>" in p
        r, _ = _mk_r()
        for bad in (-0.01, 1.0, "invalid"):
            with self.assertRaises(FtRuntimeException):
                r.render_chat(_Req(messages=q, reasoning_effort=bad))
        roff = _Req(messages=q, thinking=ad.ThinkingConfig(type="disabled"))
        assert r.resolve_thinking_mode(roff) == ThinkingMode.DISABLED
        p0 = r.render_chat(roff).rendered_prompt
        assert "Thinking effort level: 0<|end_message|>" in p0

    def test_multiturn_tools_reasoning_history_and_unicode(self) -> None:
        ps = {"city": {"type": "string"}, "unit": {"type": "string"}}
        pars = {"type": "object", "properties": ps, "required": ["city"]}
        fk = "name description parameters"
        fn = ad.GPTFunctionDefinition(
            **_dz(fk, ["get_weather", "Get weather for 城市", pars])
        )
        tool = ad.GPTToolDefinition(type="function", function=fn)
        ad_ = {"z": 1, "city": "北京 <CN>", "Meta": {"b": 2, "a": 1}}
        fc = ad.FunctionCall(
            name="get_weather", arguments=json.dumps(ad_, ensure_ascii=False)
        )
        tc = ad.ToolCall(id="call_abc", type="function", function=fc)
        ms = [
            _msg(_Role.system, "You are helpful."),
            _msg(_Role.user, "Weather in Beijing?"),
        ]
        rc1, rc2 = "Need to call get_weather.", "25C is pleasant."
        ms += [_msg(_Role.assistant, "", reasoning_content=rc1, tool_calls=[tc])]
        ms += [_msg(_Role.tool, '{"temp": 25}', tool_call_id="call_abc")]
        ms += [_msg(_Role.assistant, "It is 25°C in Beijing.", reasoning_content=rc2)]
        ms += [_msg(_Role.user, "Thanks!")]
        req = _Req(messages=ms, tools=[tool], reasoning_effort="medium")
        p = self._chk_j(req, eff="medium")
        assert f"{_MT}get_weather{_CT}" in p and f"{_CK}{rc1}{_EM}" in p
        r, _ = _mk_r()
        p_no = r.render_chat(
            req.model_copy(update={"tool_choice": "none"})
        ).rendered_prompt
        assert "tool_declare" not in p_no

    def test_multimodal_images_in_user_and_tool_and_rejections(self) -> None:
        cp_t, Img, Txt = ad.ContentPartTypeEnum, ad.ImageURL, ad.ContentPart
        img = lambda u, **kw: Txt(type=cp_t.image_url, image_url=Img(url=u), **kw)
        txt = lambda t: Txt(type=cp_t.text, text=t)
        pp = ad.MMPreprocessConfigPart(max_pixels=65536)
        u_a, u_b = "https://example.com/a.png", "https://example.com/b.png"
        fc = ad.FunctionCall(name="render_plot", arguments={})
        tc = ad.ToolCall(id="tc_1", type="function", function=fc)
        u_p = [img(u_a, preprocess_config=pp), txt("Compare with tool image.")]
        ms = [_msg(_Role.user, u_p), _msg(_Role.assistant, "", tool_calls=[tc])]
        ms += [_msg(_Role.tool, [img(u_b), txt("Rendered.")], tool_call_id="tc_1")]
        req = _Req(messages=ms)
        self._chk_j(req)
        r, _ = _mk_r()
        res = r.render_chat(req)
        m = res.multimodal_inputs
        assert len(m) == 2 and m[0].url == u_a and m[0].mm_type == MMUrlType.IMAGE
        assert m[0].mm_preprocess_config.max_pixels == 65536
        assert m[1].url == u_b and m[1].mm_type == MMUrlType.IMAGE
        assert res.rendered_prompt.count(f"{_CI}{_IP}{_EM}") == 2
        au = ad.AudioURL(url="https://example.com/a.wav")
        aud = Txt(type=cp_t.audio_url, audio_url=au)
        b1 = _msg(_Role.system, [img("https://example.com/x.png")])
        for bad in (b1, _msg(_Role.user, [aud])):
            with self.assertRaises(FtRuntimeException):
                r.render_chat(_Req(messages=[bad]))


class Inkling2StreamingParserTest(unittest.TestCase):
    def test_thinking_text_and_multiple_tool_calls_across_chunk_sizes(self) -> None:
        j1 = '{"name":"get_weather","args":{"city":"Tokyo","units":"c"}}'
        j2 = '{"name":"get_time","args":{"tz":"Asia/Tokyo"}}'
        rt = "Step 1: a < b & check <tag>.\nStep 2: call tools."
        s = f"{_MM}{_CK}{rt}{_EM}{_MM}{_CT}Checking now... {_EM}"
        s += f"{_MM}get_weather{_CJ}{j1}{_EM}{_MM}get_time{_CJ}{j2}{_EM}{_EOS}trailing_ignored"
        tk_ = "index name arguments"
        et1 = _dz(tk_, [0, "get_weather", '{"city":"Tokyo","units":"c"}'])
        et2 = _dz(tk_, [1, "get_time", '{"tz":"Asia/Tokyo"}'])
        for cs in (1, 2, 3, 7, 19, len(s)):
            res = _parse(s, cs)
            assert res["stopped"] and res["content"] == "Checking now... "
            assert res["reasoning_content"] == rt and res["tool_calls"] == [et1, et2]

    def test_repeated_blocks_and_tool_error_variants(self) -> None:
        s = f"{_MM}{_CK}T1{_EM}{_MM}{_CK}T2{_EM}{_MM}{_CT}A{_EM}"
        s += f"{_MM}{_CE}B{_EM}{_MM}{_CX}C{_EM}{_EOS}"
        p = _parse(s)
        got = (p["reasoning_content"], p["content"], p["tool_calls"])
        assert got == ("T1T2", "ABC", None)

    def test_end_to_end_render_response_stream_and_complete_collection(self) -> None:
        r, tok = _mk_r()
        req = _Req(messages=[_msg(_Role.user, "Weather?")], stream=True)
        cs = ["<|message_", "model|><|content_think", "ing|>Let's ", "check.<|end_"]
        cs += ["message|><|message_model|>get_weather<|content_invoke_tool_js"]
        cs += ['on|>{"name":"get_weather","args":{"city":"NYC"}}<|end_mes', "sage|>"]
        ch = _collect(r, tok, req, cs).choices[0]
        assert ch.message.reasoning_content == "Let's check."
        assert ch.message.content is None
        assert ch.finish_reason == ad.FinisheReason.tool_calls
        tcs = ch.message.tool_calls
        assert tcs is not None and len(tcs) == 1
        assert tcs[0].function.name == "get_weather"
        assert json.loads(tcs[0].function.arguments) == {"city": "NYC"}

    def test_non_streaming_text_only_and_length_truncation(self) -> None:
        r, tok = _mk_r()
        req = _Req(messages=[_msg(_Role.user, "Hi")], reasoning_effort="none")
        raw = f"{_MM}{_CT}Part 1.{_EM}{_MM}{_CT} Part 2.{_EM}"
        c1 = _collect(r, tok, req, [raw], stream=False, max_new=256).choices[0]
        assert c1.message.content == "Part 1. Part 2."
        assert c1.message.reasoning_content is None
        assert c1.finish_reason == ad.FinisheReason.stop
        tr = f"{_MM}{_CK}Partial thought"
        mn = len(tok.encode(tr, add_special_tokens=False))
        c2 = _collect(r, tok, req, [tr], max_new=mn, eos=False).choices[0]
        assert c2.message.reasoning_content == "Partial thought"
        assert c2.finish_reason == ad.FinisheReason.length

    def test_think_off_structured_output_prefills_content_header_and_streams(self):
        r, tok = _mk_r()
        ms = [_msg(_Role.system, "Answer with a single JSON object only.")]
        ms += [_msg(_Role.user, 'Return JSON with city="Beijing", weather="sunny".')]
        req = _Req(messages=ms, reasoning_effort="none", response_format={"type": "json_object"})  # type: ignore[arg-type]
        assert r.render_chat(req).rendered_prompt.endswith(f"{_EM}{_MM}{_CT}")
        for eff, rf in (("none", {"type": "text"}), ("low", {"type": "json_object"})):
            rq = _Req(messages=ms, reasoning_effort=eff, response_format=rf)  # type: ignore[arg-type]
            assert r.render_chat(rq).rendered_prompt.endswith(_EM)
        for st in (True, False):
            cs = ['{"city":"Bei', 'jing","weather":"sunny"}']
            ch = _collect(r, tok, req, cs, stream=st, max_new=64).choices[0]
            assert ch.message.content == '{"city":"Beijing","weather":"sunny"}'
            assert ch.message.reasoning_content is None
            assert ch.finish_reason == ad.FinisheReason.stop

    def test_untagged_eos_disable_thinking_precedence_reasoning_tokens_and_logprobs(
        self,
    ) -> None:
        r, tok = _mk_r()
        hi, th_d = [_msg(_Role.user, "Hi")], ad.ThinkingConfig(type="disabled")
        r1 = _Req(messages=hi, enable_thinking=False, reasoning_effort="high")
        r2 = _Req(messages=hi, thinking=th_d, reasoning_effort="max")
        ctk = {"thinking_mode": "disabled", "reasoning_effort": "high"}
        r3 = _Req(messages=hi, chat_template_kwargs=ctk)
        for rq in (r1, r2, r3):
            got = (r._resolve_reasoning_effort(rq), r.resolve_thinking_mode(rq))
            assert got == (0.0, ThinkingMode.DISABLED)
        p1 = f"{_MM}{_CK}T{_EM}Direct ans{_EOS}"
        p2 = f"{_MM}{_CK}T{_EM}{_MM}Direct ans{_EOS}"
        assert all(_parse(p)["content"] == "Direct ans" for p in (p1, p2, "Direct ans"))
        pt = ir.Inkling2StreamParser()
        evs = pt.feed(f"{_MM}<|content_") + pt.finish()
        assert [e for e in evs if e.kind == "content"] == []
        j0 = '{"name":"get_weather","args":{"city":"NYC"}}'
        raw = f"{_MM}{_CK}Think step 1{_EM}{_MM}{_CT}Done.{_EM}{_MM}get_weather{_CJ}{j0}{_EM}"
        rng, rcs, pos = random.Random(505), [], 0
        while pos < len(raw):
            step = rng.randint(1, 4)
            rcs.append(raw[pos : pos + step])
            pos += step
        wm = [_msg(_Role.user, "Weather?")]
        for chunks, st in (([raw], False), (rcs, True)):
            rq = _Req(messages=wm, logprobs=True, stream=st)
            resp = _collect(r, tok, rq, chunks, stream=st, lp=True)
            ch = resp.choices[0]
            assert ch.message.reasoning_content == "Think step 1"
            assert ch.message.content == "Done."
            tcs, ctd = ch.message.tool_calls, resp.usage.completion_tokens_details
            assert tcs is not None
            assert json.loads(tcs[0].function.arguments) == {"city": "NYC"}
            assert ctd is not None and (ctd.reasoning_tokens or 0) > 0
            assert ch.logprobs is not None and ch.logprobs.content


if __name__ == "__main__":
    unittest.main()
