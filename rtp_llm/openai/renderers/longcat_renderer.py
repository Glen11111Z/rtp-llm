"""OpenAI thinking and tool-call renderer for LongCat-2.5."""

from __future__ import annotations

import ast
import json
import logging
import re
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from rtp_llm.openai.api_datatype import ChatCompletionRequest
from rtp_llm.openai.renderer_factory_register import register_renderer
from rtp_llm.openai.renderers.reasoning_tool_base_renderer import (
    ThinkXmlToolRenderer,
    flatten_mm_fallback_content,
    longest_suffix_prefix_len,
    opt,
    parse_json_dict,
    reject_json_constant,
)
from rtp_llm.openai.renderers.sglang_helpers.entrypoints.openai.protocol import Tool
from rtp_llm.openai.renderers.sglang_helpers.function_call.base_format_detector import (
    BaseFormatDetector,
    _forward_unknown_tools,
)
from rtp_llm.openai.renderers.sglang_helpers.function_call.core_types import (
    StreamingParseResult,
    ToolCallItem,
    _GetInfoFunc,
)
from rtp_llm.openai.renderers.sglang_helpers.function_call.utils import (
    infer_type_from_json_schema,
)
from rtp_llm.openai.renderers.sglang_helpers.reasoning_parser import (
    BaseReasoningFormatDetector,
    ReasoningParser,
)
from typing_extensions import override

logger = logging.getLogger(__name__)

_EOS_STOP_WORD = "</longcat_s>"
_THINK_START, _THINK_END = "<longcat_think>", "</longcat_think>"
_TOOL_START, _TOOL_END = "<longcat_tool_call>", "</longcat_tool_call>"
_ARG_KEY_START, _ARG_KEY_END = "<longcat_arg_key>", "</longcat_arg_key>"
_ARG_VALUE_START, _ARG_VALUE_END = "<longcat_arg_value>", "</longcat_arg_value>"
_IMG_PLACEHOLDER = "<longcat_img_start><longcat_img_end>"
_VIDEO_PLACEHOLDER = "<longcat_video_start><longcat_video_end>"


class _XmlStreamState(str, Enum):
    INIT = "INIT"
    BETWEEN = "BETWEEN"
    IN_KEY = "IN_KEY"
    WAITING_VALUE = "WAITING_VALUE"
    IN_VALUE = "IN_VALUE"


class LongCatReasoningDetector(BaseReasoningFormatDetector):
    """Reasoning format detector for LongCat ``<longcat_think>...</longcat_think>``."""

    def __init__(self, stream_reasoning: bool = True, force_reasoning: bool = False):
        super().__init__(
            _THINK_START,
            _THINK_END,
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
        )


class LongCatReasoningParser(ReasoningParser):
    """``ReasoningParser`` adapter using ``LongCatReasoningDetector``."""

    def __init__(self, stream_reasoning: bool = True, force_reasoning: bool = False):
        self.detector = LongCatReasoningDetector(
            stream_reasoning=stream_reasoning, force_reasoning=force_reasoning
        )


def _get_argument_type(
    func_name: str, arg_key: str, defined_tools: List[Tool]
) -> Optional[str]:
    for tool in defined_tools:
        if tool.function.name != func_name:
            continue
        params = tool.function.parameters
        if type(params) is not dict or "properties" not in params:
            return None
        props = params["properties"]
        if type(props) is not dict or arg_key not in props:
            return None
        spec = props[arg_key]
        return infer_type_from_json_schema(spec) if type(spec) is dict else None
    return None


def _convert_to_number(value: str) -> Any:
    try:
        return float(value) if ("." in value or "e" in value.lower()) else int(value)
    except (ValueError, AttributeError):
        return value


_MAX_LITERAL_LEN = 8192
_MAX_LITERAL_DEPTH = 64


def _exceeds_bracket_depth(raw_value: str, max_depth: int) -> bool:
    depth = 0
    quote: Optional[str] = None
    escaped = False
    for ch in raw_value:
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in ('"', "'"):
            quote = ch
        elif ch in ("(", "[", "{"):
            depth += 1
            if depth > max_depth:
                return True
        elif ch in (")", "]", "}") and depth > 0:
            depth -= 1
    return False


def _safe_literal_eval(raw_value: str) -> Tuple[Any, bool]:
    if len(raw_value) > _MAX_LITERAL_LEN or _exceeds_bracket_depth(
        raw_value, _MAX_LITERAL_DEPTH
    ):
        return raw_value, False
    try:
        parsed = ast.literal_eval(raw_value)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return raw_value, False
    try:
        json.dumps(parsed, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        return raw_value, False
    return parsed, True


def _parse_xml_argument_value(
    raw_value: str, arg_type: Optional[str] = None
) -> Tuple[Any, bool]:
    if arg_type == "string":
        if (
            len(raw_value) >= 2
            and raw_value.startswith('"')
            and raw_value.endswith('"')
        ):
            try:
                parsed = json.loads(raw_value, parse_constant=reject_json_constant)
                if type(parsed) is str:
                    return parsed, True
            except (json.JSONDecodeError, ValueError):
                pass
        return raw_value, True
    for loader in (
        lambda s: json.loads(s, parse_constant=reject_json_constant),
        lambda s: json.loads(
            json.loads('{"tmp": "' + s + '"}', parse_constant=reject_json_constant)[
                "tmp"
            ],
            parse_constant=reject_json_constant,
        ),
    ):
        try:
            parsed = loader(raw_value)
            if arg_type in ("number", "integer") and type(parsed) is str:
                parsed = _convert_to_number(parsed)
            json.dumps(parsed, ensure_ascii=False, allow_nan=False)
            return parsed, True
        except (json.JSONDecodeError, ValueError, TypeError, KeyError, RecursionError):
            pass
    return _safe_literal_eval(raw_value)


class LongCatToolDetector(BaseFormatDetector):
    """Streaming and non-streaming detector for LongCat XML tool calls."""

    def __init__(self) -> None:
        super().__init__()
        self._tool_indices: Optional[Dict[str, int]] = None
        self.bot_token, self.eot_token = _TOOL_START, _TOOL_END
        self.arg_key_start, self.arg_key_end = _ARG_KEY_START, _ARG_KEY_END
        self.arg_value_start, self.arg_value_end = _ARG_VALUE_START, _ARG_VALUE_END
        self.func_call_regex = re.compile(
            re.escape(self.bot_token) + r".*?" + re.escape(self.eot_token), re.DOTALL
        )
        self.func_detail_regex = re.compile(
            re.escape(self.bot_token)
            + r"(.*?)("
            + re.escape(self.arg_key_start)
            + r".*?)?"
            + re.escape(self.eot_token),
            re.DOTALL,
        )
        self.func_arg_regex = re.compile(
            re.escape(self.arg_key_start)
            + r"(.*?)"
            + re.escape(self.arg_key_end)
            + r"(?:\\n|\s)*"
            + re.escape(self.arg_value_start)
            + r"(.*?)"
            + re.escape(self.arg_value_end),
            re.DOTALL,
        )
        self.partial_call_regex = re.compile(
            re.escape(self.bot_token)
            + r"(.*?)(?:(<longcat_arg_key.*?))?(?:("
            + re.escape(self.eot_token)
            + r")|$)",
            re.DOTALL,
        )
        self._last_arguments = ""
        self._streamed_raw_length = 0
        self._reset_streaming_state()

    def _reset_streaming_state(self) -> None:
        self._stream_state = _XmlStreamState.INIT
        self._current_key = ""
        self._current_value = ""
        self._xml_tag_buffer = ""
        self._is_first_param = True
        self._value_started = False
        self._cached_value_type: Optional[str] = None
        self._tool_call_completed = False
        self._sent_empty_object = False

    def has_tool_call(self, text: str) -> bool:
        return self.bot_token in text

    def _parse_argument_pairs(
        self, pairs: List[Tuple[str, str]], func_name: str, tools: List[Tool]
    ) -> Dict[str, Any]:
        arguments: Dict[str, Any] = {}
        for arg_key, arg_value in pairs:
            arg_key, arg_value = arg_key.strip(), arg_value.strip()
            arg_type = _get_argument_type(func_name, arg_key, tools)
            parsed_value, is_good = _parse_xml_argument_value(arg_value, arg_type)
            if arg_type == "string":
                if type(parsed_value) is str:
                    arguments[arg_key] = parsed_value
                elif type(parsed_value) in (dict, list):
                    arguments[arg_key] = json.dumps(parsed_value, ensure_ascii=False)
                else:
                    arguments[arg_key] = str(parsed_value)
            else:
                arguments[arg_key] = parsed_value if is_good else arg_value
        return arguments

    @override
    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        if self.bot_token not in text:
            return StreamingParseResult(normal_text=text, calls=[])
        normal_parts: List[str] = []
        last_end = 0
        matches = list(self.func_call_regex.finditer(text))
        for match in matches:
            if match.start() > last_end:
                normal_parts.append(text[last_end : match.start()])
            last_end = match.end()
        if last_end < len(text):
            normal_parts.append(text[last_end:])
        normal_text = "".join(normal_parts).strip()
        calls: List[ToolCallItem] = []
        try:
            for match in matches:
                detail = self.func_detail_regex.search(match.group(0))
                if detail is None:
                    continue
                func_name = (detail.group(1) or "").strip().removesuffix("\n")
                func_args = detail.group(2) or ""
                arguments = (
                    self._parse_argument_pairs(
                        self.func_arg_regex.findall(func_args), func_name, tools
                    )
                    if func_args
                    else {}
                )
                calls.extend(
                    self.parse_base_json(
                        {"name": func_name, "parameters": arguments},
                        tools,
                        start_index=len(calls),
                    )
                )
            return StreamingParseResult(normal_text=normal_text, calls=calls)
        except Exception as exc:
            logger.error(f"Error in LongCatToolDetector.detect_and_parse: {exc}")
            return StreamingParseResult(normal_text=text)

    def _format_value_complete(self, value: str, value_type: str) -> str:
        if value_type == "string":
            return json.dumps(value, ensure_ascii=False)
        if value_type in ("number", "integer"):
            num = _convert_to_number(value.strip() if value else "")
            if type(num) in (int, float):
                return str(num)
            return json.dumps(str(value) if value else "", ensure_ascii=False)
        raw_s = value.strip() if value else ""
        if not raw_s:
            return json.dumps("", ensure_ascii=False)
        parsed_val, is_good = _parse_xml_argument_value(raw_s, value_type)
        return json.dumps(
            parsed_val if is_good else raw_s, ensure_ascii=False, allow_nan=False
        )

    def _process_xml_to_json_streaming(
        self, raw_increment: str, func_name: str, tools: List[Tool]
    ) -> str:
        json_output = ""
        key_end_len, val_end_len = len(self.arg_key_end), len(self.arg_value_end)
        for char in raw_increment:
            self._xml_tag_buffer += char
            if self._stream_state in (_XmlStreamState.INIT, _XmlStreamState.BETWEEN):
                if self._xml_tag_buffer.endswith(self.arg_key_start):
                    self._stream_state = _XmlStreamState.IN_KEY
                    self._current_key = ""
                    self._xml_tag_buffer = ""
                    json_output += "{" if self._is_first_param else ", "
                    self._is_first_param = False
            elif self._stream_state == _XmlStreamState.IN_KEY:
                if self._xml_tag_buffer.endswith(self.arg_key_end):
                    self._current_key = self._xml_tag_buffer[:-key_end_len].strip()
                    self._xml_tag_buffer = ""
                    self._stream_state = _XmlStreamState.WAITING_VALUE
                    json_output += (
                        json.dumps(self._current_key, ensure_ascii=False) + ": "
                    )
            elif self._stream_state == _XmlStreamState.WAITING_VALUE:
                if self._xml_tag_buffer.endswith(self.arg_value_start):
                    self._stream_state = _XmlStreamState.IN_VALUE
                    self._current_value = ""
                    self._xml_tag_buffer = ""
                    self._value_started = False
                    self._cached_value_type = _get_argument_type(
                        func_name, self._current_key, tools
                    )
            elif self._stream_state == _XmlStreamState.IN_VALUE:
                if self._xml_tag_buffer.endswith(self.arg_value_end):
                    final_value = self._xml_tag_buffer[:-val_end_len]
                    self._current_value += final_value
                    value_type = self._cached_value_type
                    if value_type is None:
                        raw_s = self._current_value.strip()
                        parsed_val, is_good = _parse_xml_argument_value(raw_s, None)
                        json_output += json.dumps(
                            parsed_val if is_good else raw_s,
                            ensure_ascii=False,
                            allow_nan=False,
                        )
                    elif self._value_started:
                        if final_value:
                            json_output += (
                                json.dumps(final_value, ensure_ascii=False)[1:-1]
                                if value_type == "string"
                                else final_value
                            )
                        if value_type == "string":
                            json_output += '"'
                    else:
                        json_output += self._format_value_complete(
                            self._current_value, value_type
                        )
                    self._xml_tag_buffer = ""
                    self._stream_state = _XmlStreamState.BETWEEN
                    self._current_value = ""
                    self._value_started = False
                    self._cached_value_type = None
                elif not (
                    len(self._xml_tag_buffer) <= val_end_len
                    and self.arg_value_end.startswith(self._xml_tag_buffer)
                ):
                    keep = longest_suffix_prefix_len(
                        self._xml_tag_buffer, (self.arg_value_end,)
                    )
                    emit_len = len(self._xml_tag_buffer) - keep
                    content = self._xml_tag_buffer[:emit_len]
                    self._xml_tag_buffer = self._xml_tag_buffer[emit_len:]
                    value_type = self._cached_value_type
                    if value_type is None or value_type != "string":
                        if content:
                            self._current_value += content
                    else:
                        if not self._value_started:
                            json_output += '"'
                            self._value_started = True
                        if content:
                            json_output += json.dumps(content, ensure_ascii=False)[1:-1]
                            self._current_value += content
        return json_output

    def _finalize_tool_call(
        self,
        func_name: str,
        func_args_raw: str,
        tools: List[Tool],
        match_end_pos: int,
        current_text: str,
    ) -> List[ToolCallItem]:
        calls: List[ToolCallItem] = []
        suffix = (
            "{}"
            if (self._is_first_param and not self._sent_empty_object)
            else ("}" if not self._sent_empty_object else "")
        )
        if suffix:
            calls.append(
                ToolCallItem(
                    tool_index=self.current_tool_id, name=None, parameters=suffix
                )
            )
            self._last_arguments += suffix
            self.streamed_args_for_tool[self.current_tool_id] += suffix
            self._sent_empty_object = True
        if func_args_raw:
            try:
                pairs = self.func_arg_regex.findall(func_args_raw)
                if pairs:
                    self.prev_tool_call_arr[self.current_tool_id]["arguments"] = (
                        self._parse_argument_pairs(pairs, func_name, tools)
                    )
            except Exception as exc:
                logger.debug(f"Failed to finalize LongCat tool arguments: {exc}")
        self._buffer = current_text[match_end_pos:]
        self._tool_call_completed = True
        self.current_tool_id += 1
        self._last_arguments = ""
        self.current_tool_name_sent = False
        self._streamed_raw_length = 0
        self._reset_streaming_state()
        return calls

    @override
    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        if self._discarding_unknown_tool:
            self._buffer += new_text
            eot_pos = self._buffer.find(self.eot_token)
            if eot_pos == -1:
                return StreamingParseResult()
            remaining = self._buffer[eot_pos + len(self.eot_token) :]
            self._buffer, self._discarding_unknown_tool = "", False
            return (
                self.parse_streaming_increment(remaining, tools)
                if remaining
                else StreamingParseResult()
            )

        self._buffer += new_text
        if self._tool_indices is None:
            self._tool_indices = self._get_tool_indices(tools)

        normal_parts: List[str] = []
        all_calls: List[ToolCallItem] = []

        while self._buffer:
            current_text = self._buffer
            first_bot = current_text.find(self.bot_token)
            if first_bot == -1:
                partial_len = self._ends_with_partial_token(
                    current_text, self.bot_token
                )
                if partial_len == 0:
                    out_text = current_text.replace(self.eot_token, "")
                    self._buffer = ""
                    if self.current_tool_id > 0:
                        out_text = out_text.lstrip()
                    if out_text:
                        normal_parts.append(out_text)
                elif len(current_text) > partial_len:
                    normal_parts.append(current_text[:-partial_len])
                    self._buffer = current_text[-partial_len:]
                break

            if first_bot > 0:
                normal_parts.append(current_text[:first_bot])
                current_text = self._buffer = current_text[first_bot:]

            partial_match = self.partial_call_regex.search(current_text)
            if not partial_match:
                break

            func_name = (partial_match.group(1) or "").strip().removesuffix("\n")
            func_args_raw = partial_match.group(2) or ""
            is_tool_end = partial_match.group(3) or ""
            is_func_name_complete = ("<longcat_arg_key" in current_text) or (
                is_tool_end == self.eot_token
            )

            if (
                is_func_name_complete
                and func_name
                and (
                    func_name not in self._tool_indices and not _forward_unknown_tools()
                )
            ):
                logger.warning(
                    f"Model attempted to call undefined function: {func_name}"
                )
                self._discarding_unknown_tool = True
                self.current_tool_name_sent = False
                self._streamed_raw_length = 0
                self._reset_streaming_state()
                eot_pos = current_text.find(self.eot_token)
                if eot_pos == -1:
                    break
                self._buffer = current_text[eot_pos + len(self.eot_token) :]
                self._discarding_unknown_tool = False
                continue

            if self.current_tool_id == -1:
                (
                    self.current_tool_id,
                    self.prev_tool_call_arr,
                    self.streamed_args_for_tool,
                ) = (0, [], [""])
                self._streamed_raw_length, self.current_tool_name_sent = 0, False
                self._reset_streaming_state()

            while len(self.prev_tool_call_arr) <= self.current_tool_id:
                self.prev_tool_call_arr.append({})
            while len(self.streamed_args_for_tool) <= self.current_tool_id:
                self.streamed_args_for_tool.append("")

            if not self.current_tool_name_sent:
                if not is_func_name_complete or not func_name:
                    break
                self.current_tool_name_sent = True
                self._streamed_raw_length = 0
                self._reset_streaming_state()
                self.prev_tool_call_arr[self.current_tool_id] = {
                    "name": func_name,
                    "arguments": {},
                }
                all_calls.append(
                    ToolCallItem(
                        tool_index=self.current_tool_id, name=func_name, parameters=""
                    )
                )

            if self.current_tool_name_sent:
                current_raw_len = len(func_args_raw)
                if current_raw_len > self._streamed_raw_length:
                    json_inc = self._process_xml_to_json_streaming(
                        func_args_raw[self._streamed_raw_length :], func_name, tools
                    )
                    self._streamed_raw_length = current_raw_len
                    if json_inc:
                        self._last_arguments += json_inc
                        self.streamed_args_for_tool[self.current_tool_id] += json_inc
                        all_calls.append(
                            ToolCallItem(
                                tool_index=self.current_tool_id,
                                name=None,
                                parameters=json_inc,
                            )
                        )
                if is_tool_end == self.eot_token and not self._tool_call_completed:
                    all_calls.extend(
                        self._finalize_tool_call(
                            func_name,
                            func_args_raw,
                            tools,
                            partial_match.end(),
                            current_text,
                        )
                    )
                    continue
            break

        return StreamingParseResult(normal_text="".join(normal_parts), calls=all_calls)

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        """Drain residual buffered text outside an open tool call at stream EOF."""
        del tools
        leftover = ""
        if (
            not self._discarding_unknown_tool
            and self._buffer
            and self.bot_token not in self._buffer
        ):
            leftover = self._buffer.replace(self.eot_token, "")
            if self.current_tool_id > 0:
                leftover = leftover.lstrip()
        self._buffer = ""
        self._discarding_unknown_tool = False
        return StreamingParseResult(normal_text=leftover)

    def supports_structural_tag(self) -> bool:
        return False

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError()


class LongCatRenderer(ThinkXmlToolRenderer):
    """OpenAI chat renderer for LongCat-2.5 (thinking, tools, chat templates)."""

    _stop_word = _EOS_STOP_WORD
    _think_start = _THINK_START
    _rstrip_think = False
    _forbid_system_media = False
    _fill_tool_name = True
    _include_ckpt_path = False
    _template_label = "LongCat"
    _detector_cls = LongCatToolDetector
    _parser_cls = LongCatReasoningParser

    @override
    def _has_tools(self, request: ChatCompletionRequest) -> bool:
        return bool(request.tools and request.tool_choice != "none")

    @staticmethod
    def _flatten_fallback_content(content: Any) -> str:
        return flatten_mm_fallback_content(
            content, _IMG_PLACEHOLDER, _VIDEO_PLACEHOLDER
        )

    def _fallback_render_prompt(self, context: Dict[str, Any]) -> str:
        """Fallback prompt formatter when tokenizer lacks a Jinja ``chat_template``."""

        parts: List[str] = []
        tools = opt(context, "tools") or []
        if tools and opt(context, "tool_choice", "auto") != "none":
            parts.append(
                "<longcat_tool_declare>\n# Tools\nYou have access to the following tools:\n\n"
            )
            seen_types: List[str] = []
            for tool in tools:
                ttype = opt(tool, "type", "function")
                if ttype not in seen_types:
                    seen_types.append(ttype)
                    parts.append(f"## Tool namespace: {ttype}\n\n")
                fn = opt(tool, "function") or {}
                parts.append(
                    f"### Tool name: {opt(fn, 'name', '')}\nDescription: {opt(fn, 'description', '')}\n\n"
                )
                parts.append(
                    f"InputSchema: {json.dumps(opt(fn, 'parameters') or {}, ensure_ascii=False)}\n\n"
                )
            parts.append(
                "**Note**: For each function call, output the function name and arguments within the following XML format:\n"
                "<longcat_tool_call>{function-name}\n<longcat_arg_key>{arg-key-1}</longcat_arg_key>\n"
                "<longcat_arg_value>{arg-value-1}</longcat_arg_value>\n...\n</longcat_tool_call>\n</longcat_tool_declare>"
            )

        enable_thinking = bool(opt(context, "enable_thinking", False))
        thinking_budget = opt(context, "thinking_budget")
        messages = opt(context, "messages") or []
        prev_role: Optional[str] = None
        for msg in messages:
            role, text = opt(msg, "role", "user"), self._flatten_fallback_content(
                opt(msg, "content")
            )
            if role == "system":
                parts.append(f"<longcat_system>{text}")
            elif role == "user":
                parts.append(f"<longcat_user>{text}")
            elif role == "assistant":
                parts.append("<longcat_assistant>")
                reasoning = (opt(msg, "reasoning_content") or "").strip()
                if enable_thinking:
                    parts.append(
                        f"{_THINK_START}\n{reasoning}\n{_THINK_END}\n"
                        if reasoning
                        else f"{_THINK_START}\n\n{_THINK_END}\n"
                    )
                if text:
                    parts.append(text)
                for tc in opt(msg, "tool_calls") or []:
                    fn = opt(tc, "function") or {}
                    parts.append(f"{_TOOL_START}{opt(fn, 'name', '')}\n")
                    for k, v in parse_json_dict(opt(fn, "arguments")).items():
                        val_str = (
                            v if type(v) is str else json.dumps(v, ensure_ascii=False)
                        )
                        parts.append(
                            f"{_ARG_KEY_START}{k}{_ARG_KEY_END}\n{_ARG_VALUE_START}{val_str}{_ARG_VALUE_END}\n"
                        )
                    parts.append(f"{_TOOL_END}\n")
                parts.append(_EOS_STOP_WORD)
            elif role == "tool":
                if prev_role != "tool":
                    parts.append("<longcat_observation>")
                parts.append(
                    f"<longcat_tool_response>{opt(msg, 'name', '')}\n{text}</longcat_tool_response>"
                )
            prev_role = role

        if opt(context, "add_generation_prompt", True):
            think_prefix = ""
            if not (messages and opt(messages[-1], "role") == "assistant"):
                if enable_thinking:
                    think_prefix = (
                        " /think_on"
                        + (
                            f"\nthinking_budget: < {max(int(thinking_budget), 1024)}."
                            if thinking_budget
                            else ""
                        )
                        + " "
                    )
                else:
                    think_prefix = " /think_off "
            parts.append(
                f"{think_prefix}<longcat_assistant>{_THINK_START}"
                if enable_thinking
                else f"{think_prefix}<longcat_assistant>{_THINK_START}\n\n{_THINK_END}\n"
            )
        return "".join(parts)

    @override
    def _finish_template_context(
        self, request: ChatCompletionRequest, context: Dict[str, Any]
    ) -> None:
        context.setdefault("enable_thinking", self.in_think_mode(request))


register_renderer("longcat_2_5", LongCatRenderer)
