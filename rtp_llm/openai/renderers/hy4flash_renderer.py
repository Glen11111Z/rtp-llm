"""OpenAI chat renderer, reasoning parser, and XML tool-call detector for Hy4-Flash."""

import json
import logging
import re
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

from jinja2 import Environment
from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import GenerateConfig, ThinkingMode
from rtp_llm.config.response_format_compiler import ReasoningFormat
from rtp_llm.openai.api_datatype import (
    ChatCompletionRequest,
    DeltaMessage,
    FinisheReason,
    GPTToolDefinition,
)
from rtp_llm.openai.reasoning_effort import (
    normalize_hy4_reasoning_effort,
    resolve_request_reasoning_effort,
)
from rtp_llm.openai.renderer_factory_register import register_renderer
from rtp_llm.openai.renderers.custom_renderer import (
    OutputDelta,
    StreamStatus,
    truncate_response_with_stop_words,
)
from rtp_llm.openai.renderers.reasoning_tool_base_renderer import (
    ThinkXmlToolRenderer,
    flatten_mm_fallback_content,
    longest_suffix_prefix_len,
    opt,
    parse_json_dict,
)
from rtp_llm.openai.renderers.sglang_helpers.entrypoints.openai.protocol import Tool
from rtp_llm.openai.renderers.sglang_helpers.format_convert_helper import (
    rtp_tools_to_sglang_tools,
    streaming_parse_result_to_tool_calls,
)
from rtp_llm.openai.renderers.sglang_helpers.function_call.base_format_detector import (
    BaseFormatDetector,
    _forward_unknown_tools,
)
from rtp_llm.openai.renderers.sglang_helpers.function_call.core_types import (
    StreamingParseResult as ToolStreamingParseResult,
)
from rtp_llm.openai.renderers.sglang_helpers.function_call.core_types import (
    ToolCallItem,
    _GetInfoFunc,
)
from rtp_llm.openai.renderers.sglang_helpers.reasoning_parser import (
    BaseReasoningFormatDetector,
    ReasoningParser,
)
from rtp_llm.openai.renderers.sglang_helpers.reasoning_parser import (
    StreamingParseResult as ReasoningStreamingParseResult,
)
from typing_extensions import override

logger = logging.getLogger(__name__)
_HYTK = ":opensource"
_HY_START = f"<｜hy_start{_HYTK}｜>"
_HY_MIDDLE = f"<｜hy_middle{_HYTK}｜>"
_HY_END = f"<｜hy_end{_HYTK}｜>"
_IMG_PLACEHOLDER = (
    f"<｜hy_image▁start{_HYTK}｜><｜hy_image▁pad{_HYTK}｜><｜hy_image▁end{_HYTK}｜>"
)
_VIDEO_PLACEHOLDER = (
    f"<｜hy_video▁start{_HYTK}｜><｜hy_video▁pad{_HYTK}｜><｜hy_video▁end{_HYTK}｜>"
)
_THINK_START = f"<think{_HYTK}>"
_THINK_END = f"</think{_HYTK}>"
_TOOLCALLS_START = f"<tool_calls{_HYTK}>"
_TOOLCALLS_END = f"</tool_calls{_HYTK}>"
_TOOL_START = f"<tool_call{_HYTK}>"
_TOOL_END = f"</tool_call{_HYTK}>"
_ARG_KEY_START = f"<arg_key{_HYTK}>"
_ARG_KEY_END = f"</arg_key{_HYTK}>"
_ARG_VALUE_START = f"<arg_value{_HYTK}>"
_ARG_VALUE_END = f"</arg_value{_HYTK}>"
_TOOLRESPONSE_START = f"<tool_response{_HYTK}>"
_TOOLRESPONSE_END = f"</tool_response{_HYTK}>"
_REASONING_MODE_PREFIX = f"<｜reasoning_mode{_HYTK}｜>reasoning_effort:"
_HY4_MODEL_TYPES = (
    "hy_v4_flash",
    "hy_v4_flash_dfly",
    "hy_v4",
    "hy_v4_dfly",
    "hy_v4_vl",
)


def _schema_param_types(
    func_name: str, arg_key: str, tools: Sequence[Tool]
) -> List[str]:
    for tool in tools:
        if tool.function.name != func_name:
            continue
        params = tool.function.parameters
        props = (
            params["properties"]
            if type(params) is dict and "properties" in params
            else None
        )
        spec = props[arg_key] if type(props) is dict and arg_key in props else None
        raw_type = spec["type"] if type(spec) is dict and "type" in spec else None
        if type(raw_type) is str:
            return [raw_type.lower()]
        if type(raw_type) is list:
            return [t.lower() for t in raw_type if t is not None]
        return []
    return []


def _convert_typed_value(raw_value: str, param_type: str) -> Tuple[Any, bool]:
    s = raw_value.strip()
    if param_type in ("string", "str", "text"):
        return raw_value, True
    if param_type in ("integer", "int"):
        try:
            return int(s), True
        except ValueError:
            return raw_value, False
    if param_type in ("number", "float"):
        try:
            parsed = float(s)
            return (
                int(parsed) if parsed.is_integer() and "." not in raw_value else parsed
            ), True
        except ValueError:
            return raw_value, False
    if param_type in ("boolean", "bool"):
        low = s.lower()
        return (
            (True, True)
            if low in ("true", "1")
            else ((False, True) if low in ("false", "0") else (raw_value, False))
        )
    if param_type in ("null", "none"):
        return (None, True) if s.lower() == "null" else (raw_value, False)
    if param_type in ("object", "array"):
        try:
            return json.loads(raw_value), True
        except json.JSONDecodeError:
            return raw_value, False
    return raw_value, False


def _convert_hy4_arg_value(
    raw_value: str, func_name: str, arg_key: str, tools: Sequence[Tool]
) -> Any:
    param_types = _schema_param_types(func_name, arg_key, tools)
    if param_types:
        for param_type in param_types:
            converted, ok = _convert_typed_value(raw_value, param_type)
            if ok:
                return converted
    stripped = raw_value.strip()
    if not stripped:
        return raw_value
    try:
        parsed = json.loads(stripped)
        match parsed:
            case dict() | list() | bool() | int() | float() | None:
                return parsed
    except json.JSONDecodeError:
        pass
    return raw_value


class _ToolStreamState(str, Enum):
    OUTSIDE = "OUTSIDE"
    BETWEEN_CALLS = "BETWEEN_CALLS"
    WAIT_NAME = "WAIT_NAME"
    IN_ARGS = "IN_ARGS"


class Hy4ReasoningDetector(BaseReasoningFormatDetector):
    """Reasoning parser for ``<think:opensource>...</think:opensource>`` with partial-tag buffering."""

    def __init__(self, stream_reasoning: bool = True, force_reasoning: bool = False):
        super().__init__(
            _THINK_START,
            _THINK_END,
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
        )

    @override
    def detect_and_parse(self, text: str) -> ReasoningStreamingParseResult:
        res = super().detect_and_parse(text)
        if self.think_end_token in text:
            self._in_reasoning = False
        return res

    @override
    def parse_streaming_increment(self, new_text: str) -> ReasoningStreamingParseResult:
        self._buffer += new_text
        current = self._buffer
        if not self._in_reasoning:
            if _THINK_START in current:
                start_idx = current.find(_THINK_START)
                prefix = current[:start_idx]
                after_start = current[start_idx + len(_THINK_START) :]
                self.stripped_think_start = True
                self._in_reasoning = True
                if _THINK_END in after_start:
                    end_idx = after_start.find(_THINK_END)
                    self._in_reasoning = False
                    self._buffer = ""
                    return ReasoningStreamingParseResult(
                        normal_text=prefix + after_start[end_idx + len(_THINK_END) :],
                        reasoning_text=after_start[:end_idx],
                    )
                hold = longest_suffix_prefix_len(after_start, (_THINK_END,))
                emit_len = len(after_start) - hold
                self._buffer = (
                    after_start[emit_len:] if self.stream_reasoning else after_start
                )
                reasoning = after_start[:emit_len] if self.stream_reasoning else ""
                return ReasoningStreamingParseResult(
                    normal_text=prefix, reasoning_text=reasoning
                )
            hold = (
                0
                if self.stripped_think_start
                else longest_suffix_prefix_len(current, (_THINK_START,))
            )
            emit_len = len(current) - hold
            self._buffer = current[emit_len:]
            return ReasoningStreamingParseResult(normal_text=current[:emit_len])
        if _THINK_END in current:
            end_idx = current.find(_THINK_END)
            reasoning_text = current[:end_idx]
            normal_text = current[end_idx + len(_THINK_END) :]
            self._buffer = ""
            self._in_reasoning = False
            return ReasoningStreamingParseResult(
                normal_text=normal_text, reasoning_text=reasoning_text
            )
        hold = longest_suffix_prefix_len(current, (_THINK_END,))
        if self.stream_reasoning:
            emit_len = len(current) - hold
            self._buffer = current[emit_len:]
            return ReasoningStreamingParseResult(reasoning_text=current[:emit_len])
        return ReasoningStreamingParseResult()

    def flush(self, pending_text: str = "") -> ReasoningStreamingParseResult:
        """Drain any buffered text at stream EOF."""
        tail = self._buffer + pending_text
        self._buffer = ""
        if not tail:
            return ReasoningStreamingParseResult()
        if self._in_reasoning and _THINK_END in tail:
            end_idx = tail.find(_THINK_END)
            self._in_reasoning = False
            return ReasoningStreamingParseResult(
                normal_text=tail[end_idx + len(_THINK_END) :],
                reasoning_text=tail[:end_idx],
            )
        if self._in_reasoning:
            self._in_reasoning = False
            return ReasoningStreamingParseResult(reasoning_text=tail)
        return ReasoningStreamingParseResult(normal_text=tail)


class Hy4ReasoningParser(ReasoningParser):
    """``ReasoningParser`` wrapper backed by ``Hy4ReasoningDetector``."""

    def __init__(self, stream_reasoning: bool = True, force_reasoning: bool = False):
        self.detector = Hy4ReasoningDetector(
            stream_reasoning=stream_reasoning,
            force_reasoning=force_reasoning,
        )

    def flush(self, pending_text: str = "") -> Tuple[str, str]:
        ret = self.detector.flush(pending_text)
        return ret.reasoning_text, ret.normal_text


class Hy4ToolDetector(BaseFormatDetector):
    """Streaming and non-streaming detector for Hy4 ``<tool_calls:opensource>`` XML blocks."""

    def __init__(self):
        super().__init__()
        self.bot_token = _TOOLCALLS_START
        self.eot_token = _TOOLCALLS_END
        self._state = _ToolStreamState.OUTSIDE
        self._has_outer_wrapper = False
        self._cur_tool_name = ""
        self._cur_tool_valid = False
        self._cur_args: Dict[str, Any] = {}
        self._arg_pair_regex = re.compile(
            re.escape(_ARG_KEY_START)
            + r"(.*?)"
            + re.escape(_ARG_KEY_END)
            + r"\s*"
            + re.escape(_ARG_VALUE_START)
            + r"(.*?)"
            + re.escape(_ARG_VALUE_END),
            re.DOTALL,
        )
        self._call_regex = re.compile(
            re.escape(_TOOL_START) + r"(.*?)" + re.escape(_TOOL_END),
            re.DOTALL,
        )
        self._calls_block_regex = re.compile(
            re.escape(_TOOLCALLS_START) + r"(.*?)" + re.escape(_TOOLCALLS_END),
            re.DOTALL,
        )

    @override
    def has_tool_call(self, text: str) -> bool:
        return _TOOLCALLS_START in text or _TOOL_START in text

    def _parse_single_call_body(
        self, body: str, tools: Sequence[Tool]
    ) -> Tuple[str, Dict[str, Any]]:
        first_arg = body.find(_ARG_KEY_START)
        raw_name = body if first_arg == -1 else body[:first_arg]
        func_name = raw_name.strip()
        args: Dict[str, Any] = {}
        for key_match, val_match in self._arg_pair_regex.findall(body):
            key = key_match.strip()
            args[key] = _convert_hy4_arg_value(val_match, func_name, key, tools)
        return func_name, args

    @override
    def detect_and_parse(
        self, text: str, tools: List[Tool]
    ) -> ToolStreamingParseResult:
        if not self.has_tool_call(text):
            return ToolStreamingParseResult(normal_text=text, calls=[])
        tool_indices = self._get_tool_indices(tools)
        forward_unknown = _forward_unknown_tools()
        calls: List[ToolCallItem] = []
        stripped_parts: List[str] = []
        last_end = 0

        def _append_call(body: str) -> None:
            func_name, args = self._parse_single_call_body(body, tools)
            if func_name and (func_name in tool_indices or forward_unknown):
                calls.append(
                    ToolCallItem(
                        tool_index=len(calls),
                        name=func_name,
                        parameters=json.dumps(args, ensure_ascii=False),
                    )
                )

        blocks_found = list(self._calls_block_regex.finditer(text))
        outer_matches = blocks_found or list(self._call_regex.finditer(text))
        for match in outer_matches:
            if match.start() > last_end:
                stripped_parts.append(text[last_end : match.start()])
            last_end = match.end()
            if blocks_found:
                for call_match in self._call_regex.finditer(match.group(1)):
                    _append_call(call_match.group(1))
            else:
                _append_call(match.group(1))
        if last_end < len(text):
            stripped_parts.append(text[last_end:])
        normal_text = (
            "".join(stripped_parts)
            .replace(_TOOLCALLS_START, "")
            .replace(_TOOLCALLS_END, "")
        )
        return ToolStreamingParseResult(normal_text=normal_text.strip(), calls=calls)

    def _begin_call(self) -> None:
        self._cur_tool_name = ""
        self._cur_tool_valid = False
        self._cur_args = {}

    def _step_outside(self, normal_chunks: List[str]) -> bool:
        pos_calls = self._buffer.find(_TOOLCALLS_START)
        pos_call = self._buffer.find(_TOOL_START)
        pos_end = self._buffer.find(_TOOLCALLS_END)
        candidates = [
            (pos, kind)
            for pos, kind in (
                (pos_calls, "calls"),
                (pos_call, "call"),
                (pos_end, "end"),
            )
            if pos != -1
        ]
        if not candidates:
            hold = longest_suffix_prefix_len(
                self._buffer, (_TOOLCALLS_START, _TOOL_START, _TOOLCALLS_END)
            )
            emit_len = len(self._buffer) - hold
            if emit_len > 0:
                normal_chunks.append(self._buffer[:emit_len])
                self._buffer = self._buffer[emit_len:]
            return False
        idx, kind = min(candidates, key=lambda item: item[0])
        if idx > 0:
            normal_chunks.append(self._buffer[:idx])
        if kind == "calls":
            self._buffer = self._buffer[idx + len(_TOOLCALLS_START) :]
            self._has_outer_wrapper = True
            self._state = _ToolStreamState.BETWEEN_CALLS
        elif kind == "call":
            self._buffer = self._buffer[idx + len(_TOOL_START) :]
            self._has_outer_wrapper = False
            self._begin_call()
            self._state = _ToolStreamState.WAIT_NAME
        else:
            self._buffer = self._buffer[idx + len(_TOOLCALLS_END) :]
        return True

    def _step_between_calls(self, normal_chunks: List[str]) -> bool:
        pos_call = self._buffer.find(_TOOL_START)
        pos_end = self._buffer.find(_TOOLCALLS_END)
        candidates = [
            (pos, kind)
            for pos, kind in ((pos_call, "call"), (pos_end, "end"))
            if pos != -1
        ]
        if not candidates:
            hold = longest_suffix_prefix_len(
                self._buffer, (_TOOL_START, _TOOLCALLS_END)
            )
            non_ws = self._buffer[: len(self._buffer) - hold].strip()
            if non_ws:
                normal_chunks.append(non_ws)
            self._buffer = self._buffer[len(self._buffer) - hold :]
            return False
        idx, kind = min(candidates, key=lambda item: item[0])
        non_ws = self._buffer[:idx].strip()
        if non_ws:
            normal_chunks.append(non_ws)
        if kind == "call":
            self._buffer = self._buffer[idx + len(_TOOL_START) :]
            self._begin_call()
            self._state = _ToolStreamState.WAIT_NAME
        else:
            self._buffer = self._buffer[idx + len(_TOOLCALLS_END) :]
            self._has_outer_wrapper = False
            self._state = _ToolStreamState.OUTSIDE
        return True

    def _step_wait_name(
        self,
        tool_indices: Dict[str, int],
        forward_unknown: bool,
        calls: List[ToolCallItem],
    ) -> bool:
        pos_key = self._buffer.find(_ARG_KEY_START)
        pos_end = self._buffer.find(_TOOL_END)
        pos_outer = self._buffer.find(_TOOLCALLS_END) if self._has_outer_wrapper else -1
        candidates = [p for p in (pos_key, pos_end, pos_outer) if p != -1]
        if not candidates:
            return False
        idx = min(candidates)
        func_name = self._buffer[:idx].strip()
        self._buffer = self._buffer[idx:]
        self._cur_tool_name = func_name
        self._cur_tool_valid = bool(
            func_name and (func_name in tool_indices or forward_unknown)
        )
        if self._cur_tool_valid:
            self.current_tool_id += 1
            while len(self.streamed_args_for_tool) <= self.current_tool_id:
                self.streamed_args_for_tool.append("")
            while len(self.prev_tool_call_arr) <= self.current_tool_id:
                self.prev_tool_call_arr.append({})
            self.current_tool_name_sent = True
            self.prev_tool_call_arr[self.current_tool_id] = {
                "name": func_name,
                "arguments": {},
            }
            calls.append(
                ToolCallItem(
                    tool_index=self.current_tool_id,
                    name=func_name,
                    parameters="",
                )
            )
        self._state = _ToolStreamState.IN_ARGS
        return True

    def _emit_cur_tool_args(self, calls: List[ToolCallItem]) -> None:
        if self._cur_tool_valid:
            args_json = json.dumps(self._cur_args, ensure_ascii=False)
            self.prev_tool_call_arr[self.current_tool_id] = {
                "name": self._cur_tool_name,
                "arguments": dict(self._cur_args),
            }
            self.streamed_args_for_tool[self.current_tool_id] = args_json
            calls.append(
                ToolCallItem(
                    tool_index=self.current_tool_id,
                    name=None,
                    parameters=args_json,
                )
            )

    def _skip_to_stop(self, stop_pos: int) -> bool:
        if stop_pos == -1:
            return False
        self._buffer = self._buffer[stop_pos:]
        return True

    def _step_in_args(self, tools: List[Tool], calls: List[ToolCallItem]) -> bool:
        pos_key = self._buffer.find(_ARG_KEY_START)
        pos_end = self._buffer.find(_TOOL_END)
        pos_outer = (
            self._buffer.find(_TOOLCALLS_END)
            if (pos_end == -1 and self._has_outer_wrapper)
            else -1
        )
        stop_pos = pos_end if pos_end != -1 else pos_outer
        if pos_key != -1 and (stop_pos == -1 or pos_key < stop_pos):
            key_body_start = pos_key + len(_ARG_KEY_START)
            pos_key_end = self._buffer.find(_ARG_KEY_END, key_body_start)
            next_key = self._buffer.find(_ARG_KEY_START, key_body_start)
            if (
                next_key != -1
                and (pos_key_end == -1 or next_key < pos_key_end)
                and (stop_pos == -1 or next_key < stop_pos)
            ):
                self._buffer = self._buffer[next_key:]
                return True
            if pos_key_end == -1 or (stop_pos != -1 and pos_key_end > stop_pos):
                return self._skip_to_stop(stop_pos)
            after_key = pos_key_end + len(_ARG_KEY_END)
            pos_val_start = self._buffer.find(_ARG_VALUE_START, after_key)
            next_key_after = self._buffer.find(_ARG_KEY_START, after_key)
            if (
                next_key_after != -1
                and (pos_val_start == -1 or next_key_after < pos_val_start)
                and (stop_pos == -1 or next_key_after < stop_pos)
            ):
                self._buffer = self._buffer[next_key_after:]
                return True
            if pos_val_start == -1 or (stop_pos != -1 and pos_val_start > stop_pos):
                return self._skip_to_stop(stop_pos)
            val_body_start = pos_val_start + len(_ARG_VALUE_START)
            pos_val_end = self._buffer.find(_ARG_VALUE_END, val_body_start)
            if pos_val_end == -1 or (stop_pos != -1 and pos_val_end > stop_pos):
                return self._skip_to_stop(stop_pos)
            arg_key = self._buffer[key_body_start:pos_key_end].strip()
            raw_val = self._buffer[val_body_start:pos_val_end]
            if self._cur_tool_valid and arg_key:
                self._cur_args[arg_key] = _convert_hy4_arg_value(
                    raw_val, self._cur_tool_name, arg_key, tools
                )
            self._buffer = self._buffer[pos_val_end + len(_ARG_VALUE_END) :]
            return True
        if pos_end != -1:
            self._emit_cur_tool_args(calls)
            self._buffer = self._buffer[pos_end + len(_TOOL_END) :]
            self._state = (
                _ToolStreamState.BETWEEN_CALLS
                if self._has_outer_wrapper
                else _ToolStreamState.OUTSIDE
            )
            return True
        if pos_outer != -1:
            self._emit_cur_tool_args(calls)
            self._buffer = self._buffer[pos_outer:]
            self._state = _ToolStreamState.BETWEEN_CALLS
            return True
        return False

    @override
    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> ToolStreamingParseResult:
        self._buffer += new_text
        normal_chunks: List[str] = []
        calls: List[ToolCallItem] = []
        tool_indices = self._get_tool_indices(tools)
        forward_unknown = _forward_unknown_tools()
        while self._buffer:
            if self._state == _ToolStreamState.OUTSIDE:
                progressed = self._step_outside(normal_chunks)
            elif self._state == _ToolStreamState.BETWEEN_CALLS:
                progressed = self._step_between_calls(normal_chunks)
            elif self._state == _ToolStreamState.WAIT_NAME:
                progressed = self._step_wait_name(tool_indices, forward_unknown, calls)
            else:
                progressed = self._step_in_args(tools, calls)
            if not progressed:
                break
        return ToolStreamingParseResult(normal_text="".join(normal_chunks), calls=calls)

    def flush(self, pending_text: str, tools: List[Tool]) -> ToolStreamingParseResult:
        """Drain residual buffered text at stream EOF."""
        res = self.parse_streaming_increment(pending_text, tools)
        calls = list(res.calls)
        leftover = ""
        if self._state == _ToolStreamState.OUTSIDE and self._buffer:
            leftover = self._buffer.replace(_TOOLCALLS_END, "")
            self._buffer = ""
        elif self._state == _ToolStreamState.BETWEEN_CALLS and self._buffer:
            self._buffer = ""
        elif self._state == _ToolStreamState.IN_ARGS:
            if (
                self._cur_tool_valid
                and self.current_tool_id >= 0
                and not self.streamed_args_for_tool[self.current_tool_id]
            ):
                self._emit_cur_tool_args(calls)
            self._buffer = ""
            self._has_outer_wrapper = False
            self._state = _ToolStreamState.OUTSIDE
        elif self._state == _ToolStreamState.WAIT_NAME:
            self._buffer = ""
            self._has_outer_wrapper = False
            self._state = _ToolStreamState.OUTSIDE
        combined = res.normal_text + leftover
        return ToolStreamingParseResult(normal_text=combined, calls=calls)

    @override
    def supports_structural_tag(self) -> bool:
        return False

    @override
    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError()


class Hy4FlashRenderer(ThinkXmlToolRenderer):
    """OpenAI chat renderer for Tencent Hy4-Flash (text, thinking, XML tools, image/video URLs)."""

    _stop_word = _HY_END
    _think_start = _THINK_START
    _rstrip_think = True
    _forbid_system_media = True
    _fill_tool_name = False
    _include_ckpt_path = True
    _template_label = "Hy4"
    _detector_cls = Hy4ToolDetector
    _parser_cls = Hy4ReasoningParser

    @override
    def get_reasoning_format(self) -> ReasoningFormat:
        return ReasoningFormat(tag_begin="", tag_end=_THINK_END, suffix="")

    @override
    def _effective_tools(
        self, request: ChatCompletionRequest
    ) -> Optional[List[GPTToolDefinition]]:
        if request.tool_choice == "none":
            return None
        if request.tools:
            return request.tools
        if request.functions:
            return [
                GPTToolDefinition(type="function", function=fn)
                for fn in request.functions
            ]
        return None

    @override
    def _has_tools(self, request: ChatCompletionRequest) -> bool:
        return bool(self._effective_tools(request))

    @override
    def apply_chat_completion_constraints(
        self, request: ChatCompletionRequest, generate_config: GenerateConfig
    ) -> None:
        self._resolve_reasoning_effort(request)

    def _resolve_reasoning_effort(self, request: ChatCompletionRequest) -> str:
        try:
            return resolve_request_reasoning_effort(
                request,
                normalize_hy4_reasoning_effort,
                disabled_value="no_think",
                enabled_value="high",
                default_disabled=(self.default_thinking_mode == ThinkingMode.DISABLED),
            )
        except ValueError as exc:
            raise FtRuntimeException(ExceptionType.INVALID_PARAMS, str(exc)) from exc

    @override
    def resolve_thinking_mode(self, request: ChatCompletionRequest) -> ThinkingMode:
        effort = self._resolve_reasoning_effort(request)
        return ThinkingMode.DISABLED if effort == "no_think" else ThinkingMode.ENABLED

    @override
    def in_think_mode(self, request: ChatCompletionRequest) -> bool:
        return self.resolve_thinking_mode(request) == ThinkingMode.ENABLED

    @override
    def _customize_jinja_env(self, env: Environment) -> None:
        def _tojson(value, **kwargs):
            kwargs.setdefault("sort_keys", False)
            kwargs.setdefault("ensure_ascii", False)
            return json.dumps(value, **kwargs)

        def _raise_exception(message: str):
            raise FtRuntimeException(ExceptionType.INVALID_PARAMS, str(message))

        env.filters["tojson"] = _tojson
        env.globals["raise_exception"] = _raise_exception

    @staticmethod
    def _fallback_tool_json(tool: Dict[str, Any]) -> str:
        raw_fn = opt(tool, "function")
        raw = raw_fn if type(raw_fn) is dict else tool
        return json.dumps(
            {
                k: v
                for k, v in raw.items()
                if k not in ("defer_loading", "strict") and v is not None
            },
            ensure_ascii=False,
        )

    @classmethod
    def _fallback_render_content(cls, content: Any) -> str:
        return flatten_mm_fallback_content(
            content, _IMG_PLACEHOLDER, _VIDEO_PLACEHOLDER
        )

    @classmethod
    def _fallback_tools_header(cls, tools: Sequence[Dict[str, Any]]) -> str:
        def _is_deferred(t: Dict[str, Any]) -> bool:
            fn = opt(t, "function") or t
            return bool(opt(fn, "defer_loading", False))

        tool_lines = [cls._fallback_tool_json(t) for t in tools if not _is_deferred(t)]
        return (
            "# Tools\n\nYou may call one or more functions to assist with the user query."
            "\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            + "\n".join(tool_lines)
            + "\n</tools>\n\n"
            + f"For function call returns, you should first print {_TOOLCALLS_START}\nFor each function call, you should return object like:\n"
            + f"{_TOOL_START}{{function-name}}{_ARG_KEY_START}{{arg-key-1}}{_ARG_KEY_END}{_ARG_VALUE_START}{{arg-value-1}}{_ARG_VALUE_END}"
            + f"{_ARG_KEY_START}{{arg-key-2}}{_ARG_KEY_END}{_ARG_VALUE_START}{{arg-value-2}}{_ARG_VALUE_END}...{_TOOL_END}"
            + f"\nAt the end of function call returns, you should print {_TOOLCALLS_END}"
        )

    @classmethod
    def _fallback_render_assistant(
        cls,
        msg: Dict[str, Any],
        *,
        idx: int,
        last_user_index: int,
        reasoning_effort: str,
        preserved_thinking: bool,
    ) -> str:
        content_body = cls._fallback_render_content(opt(msg, "content"))
        r_text = opt(msg, "reasoning") or opt(msg, "reasoning_content") or ""
        keep_r = (
            reasoning_effort != "no_think"
            and (preserved_thinking or idx > last_user_index)
            and bool(r_text)
        )
        think_block = (
            f"{_THINK_START}{r_text}{_THINK_END}"
            if keep_r
            else f"{_THINK_START}{_THINK_END}"
        )
        chunks = [_HY_START, "assistant", _HY_MIDDLE, think_block, content_body]
        if "tool_calls" in msg and msg["tool_calls"]:
            chunks.append(_TOOLCALLS_START)
            for tc in msg["tool_calls"]:
                fn = opt(tc, "function") or tc
                chunks.append(_TOOL_START + (opt(fn, "name") or ""))
                for k, v in parse_json_dict(opt(fn, "arguments")).items():
                    val_str = v if type(v) is str else json.dumps(v, ensure_ascii=False)
                    chunks.append(
                        f"{_ARG_KEY_START}{k}{_ARG_KEY_END}{_ARG_VALUE_START}{val_str}{_ARG_VALUE_END}"
                    )
                chunks.append(_TOOL_END)
            chunks.append(_TOOLCALLS_END)
        chunks.append(_HY_END)
        return "".join(chunks)

    @classmethod
    def _fallback_render_prompt(cls, context: Dict[str, Any]) -> str:
        messages = opt(context, "messages") or []
        tools = opt(context, "tools") or []
        effort = opt(context, "reasoning_effort", "high")
        preserved = opt(context, "preserved_thinking", bool(tools))
        tools_header = cls._fallback_tools_header(tools) if tools else ""
        last_user = max(
            (i for i, m in enumerate(messages) if "role" in m and m["role"] == "user"),
            default=-1,
        )
        parts: List[str] = []
        if not (messages and "role" in messages[0] and messages[0]["role"] == "system"):
            parts.append(
                f"{_HY_START}system{_HY_MIDDLE}{tools_header}{_REASONING_MODE_PREFIX}{effort}{_HY_END}"
            )
        idx = 0
        while idx < len(messages):
            msg = messages[idx]
            role = opt(msg, "role", "")
            if role == "system":
                sys_c = cls._fallback_render_content(opt(msg, "content"))
                sep = "\n\n" if (tools_header and sys_c) else ""
                body = (
                    f"{tools_header}{sep}{sys_c}{_REASONING_MODE_PREFIX}{effort}"
                    if idx == 0
                    else sys_c
                )
                parts.append(f"{_HY_START}system{_HY_MIDDLE}{body}{_HY_END}")
            elif role == "assistant":
                parts.append(
                    cls._fallback_render_assistant(
                        msg,
                        idx=idx,
                        last_user_index=last_user,
                        reasoning_effort=effort,
                        preserved_thinking=preserved,
                    )
                )
            elif role == "tool":
                tchunks = [f"{_HY_START}tool{_HY_MIDDLE}"]
                while (
                    idx < len(messages)
                    and "role" in messages[idx]
                    and messages[idx]["role"] == "tool"
                ):
                    tc_msg = messages[idx]
                    tchunks.append(
                        f"{_TOOLRESPONSE_START}{cls._fallback_render_content(tc_msg['content'] if 'content' in tc_msg else None)}{_TOOLRESPONSE_END}"
                    )
                    idx += 1
                tchunks.append(_HY_END)
                parts.append("".join(tchunks))
                continue
            else:
                parts.append(
                    f"{_HY_START}{role}{_HY_MIDDLE}{cls._fallback_render_content(msg['content'] if 'content' in msg else None)}{_HY_END}"
                )
            idx += 1
        add_gen = opt(context, "add_generation_prompt", True)
        if add_gen and not (
            messages and "role" in messages[-1] and messages[-1]["role"] == "assistant"
        ):
            think_suffix = (
                f"{_THINK_START}{_THINK_END}" if effort == "no_think" else _THINK_START
            )
            parts.append(f"{_HY_START}assistant{_HY_MIDDLE}{think_suffix}")
        return "".join(parts)

    @override
    def _init_template_context(
        self, request: ChatCompletionRequest, context: Dict[str, Any]
    ) -> None:
        effective_tools = self._effective_tools(request)
        if effective_tools:
            context["tools"] = [
                tool.model_dump(exclude_none=True, mode="json")
                for tool in effective_tools
            ]
        else:
            context.pop("tools", None)

    @override
    def _finish_template_context(
        self, request: ChatCompletionRequest, context: Dict[str, Any]
    ) -> None:
        context["reasoning_effort"] = self._resolve_reasoning_effort(request)

    @override
    async def _flush_buffer(
        self,
        buffer_list: List[StreamStatus],
        stop_words_str: List[str],
        is_streaming: bool,
        think_status_list: List[Any],
    ):
        if not is_streaming:
            return await super()._flush_buffer(
                buffer_list, stop_words_str, is_streaming, think_status_list
            )
        output_items: List[OutputDelta] = []
        for status in buffer_list:
            if status.output is None:
                raise RuntimeError("last output should not be None")
            aux_info = status.output.aux_info
            pending = self._decode_trailing_logprobs_pending(status, is_streaming)
            trunc_pending = truncate_response_with_stop_words(
                pending, stop_words_str, is_streaming=False
            )
            if len(trunc_pending) < len(pending):
                status.finish_reason = FinisheReason.stop
                if status.matched_stop_sequence is None:
                    status.matched_stop_sequence = self._match_user_stop_sequence(
                        status.request,
                        pending,
                        len(trunc_pending),
                    )
                if status.compact_logprobs:
                    status.reasoning_logprob_text = status.reasoning_logprob_text[
                        : -(len(pending) - len(trunc_pending))
                    ]
            try:
                reasoning_parser = status.reasoning_parser
                detector = status.detector
            except AttributeError:
                reasoning_parser = None
                detector = None
            reasoning_text = ""
            remaining = trunc_pending
            if reasoning_parser is not None:
                match reasoning_parser:
                    case Hy4ReasoningParser():
                        reasoning_text, remaining = reasoning_parser.flush(remaining)
                    case _:
                        r_res, remaining = self._extract_reasoning_content(
                            reasoning_parser, remaining, is_streaming=False
                        )
                        reasoning_text = r_res
            tool_calls = None
            effective_tools = self._effective_tools(status.request)
            if detector is not None and effective_tools:
                sglang_tools = rtp_tools_to_sglang_tools(effective_tools)
                match detector:
                    case Hy4ToolDetector():
                        parse_res = detector.flush(remaining, sglang_tools)
                    case _:
                        parse_res = detector.detect_and_parse(remaining, sglang_tools)
                tool_calls, remaining = streaming_parse_result_to_tool_calls(parse_res)
                if tool_calls:
                    status.generating_tool_call = True
            trunc_normal = truncate_response_with_stop_words(
                remaining, stop_words_str, is_streaming=False
            )
            if len(trunc_normal) < len(remaining):
                status.finish_reason = FinisheReason.stop
                if status.matched_stop_sequence is None:
                    status.matched_stop_sequence = self._match_user_stop_sequence(
                        status.request,
                        remaining,
                        len(trunc_normal),
                    )
            has_any_output = bool(reasoning_text or tool_calls or trunc_normal)
            if reasoning_text or tool_calls:
                delta_out: Any = DeltaMessage(
                    content=trunc_normal if trunc_normal else None,
                    tool_calls=tool_calls if tool_calls else None,
                    reasoning_content=reasoning_text if reasoning_text else None,
                )
            else:
                delta_out = trunc_normal
            if status.compact_logprobs:
                if has_any_output and status.reasoning_logprob_text:
                    status.reasoning_logprob_ready_text = status.reasoning_logprob_text
                    logprobs = self._take_reasoning_compact_logprobs(status)
                elif has_any_output:
                    self._trim_compact_logprobs(status, trunc_normal)
                    logprobs = self._take_compact_logprobs(status)
                else:
                    logprobs = None
            else:
                logprobs = (
                    await self._generate_log_probs(status, status.output)
                    if has_any_output
                    else None
                )
            output_items.append(
                OutputDelta(
                    delta_out,
                    logprobs,
                    aux_info.input_len,
                    aux_info.output_len,
                    aux_info.reuse_len,
                    multimodal_lengths=aux_info.multimodal_lengths,
                )
            )
        return await self._generate_stream_response(output_items, think_status_list)


for _model_type in _HY4_MODEL_TYPES:
    register_renderer(_model_type, Hy4FlashRenderer)
