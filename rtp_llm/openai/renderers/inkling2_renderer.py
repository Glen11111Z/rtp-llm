"""OpenAI chat, thinking, tool-calling, and vision renderer for Inkling-2."""

from __future__ import annotations

import json
import logging
import re
from enum import Enum
from typing import Any, Dict, List, Sequence, Tuple

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import ThinkingMode
from rtp_llm.config.response_format_compiler import ReasoningFormat
from rtp_llm.openai.api_datatype import ChatCompletionRequest, ChatMessage
from rtp_llm.openai.reasoning_effort import (
    normalize_inkling2_reasoning_effort,
    resolve_request_reasoning_effort,
)
from rtp_llm.openai.renderer_factory_register import register_renderer
from rtp_llm.openai.renderers.basic_renderer import PromptWithMMInput
from rtp_llm.openai.renderers.custom_renderer import StreamStatus
from rtp_llm.openai.renderers.llava_renderer import get_preprocess_config
from rtp_llm.openai.renderers.reasoning_tool_base_renderer import (
    EventStreamReasoningToolRenderer,
    EventStreamStatus,
    PreparedPromptMixin,
    StreamEvent,
    longest_suffix_prefix_len,
    merge_stream_events,
    opt,
    request_tool_dicts,
)
from rtp_llm.ops import MMPreprocessConfig
from rtp_llm.utils.base_model_datatypes import MMUrlType
from typing_extensions import override

logger = logging.getLogger(__name__)

MESSAGE_USER_TOKEN = "<|message_user|>"
MESSAGE_MODEL_TOKEN = "<|message_model|>"
MESSAGE_SYSTEM_TOKEN = "<|message_system|>"
MESSAGE_TOOL_TOKEN = "<|message_tool|>"
CONTENT_TEXT_TOKEN = "<|content_text|>"
CONTENT_IMAGE_TOKEN = "<|content_image|>"
CONTENT_THINKING_TOKEN = "<|content_thinking|>"
CONTENT_TOOL_ERROR_TOKEN = "<|content_tool_error|>"
CONTENT_XML_TOKEN = "<|content_xml|>"
CONTENT_INVOKE_TOOL_JSON_TOKEN = "<|content_invoke_tool_json|>"
CONTENT_INVOKE_TOOL_TEXT_TOKEN = "<|content_invoke_tool_text|>"
END_MESSAGE_TOKEN = "<|end_message|>"
EOS_TOKEN = "<|content_model_end_sampling|>"
BEGIN_OF_TEXT_TOKEN = "<|begin_of_text|>"
IMAGE_PLACEHOLDER_TOKEN = "<|unused_200054|>"
EOS_TOKEN_ID = 200006
END_MESSAGE_TOKEN_ID = 200010
IMAGE_PLACEHOLDER_TOKEN_ID = 200054

_ROLE_TOKENS: Dict[str, str] = {
    "user": MESSAGE_USER_TOKEN,
    "assistant": MESSAGE_MODEL_TOKEN,
    "system": MESSAGE_SYSTEM_TOKEN,
    "tool": MESSAGE_TOOL_TOKEN,
}
_OPEN_TAG_TO_KIND: Tuple[Tuple[str, str], ...] = (
    (CONTENT_THINKING_TOKEN, "reasoning"),
    (CONTENT_TEXT_TOKEN, "content"),
    (CONTENT_TOOL_ERROR_TOKEN, "content"),
    (CONTENT_INVOKE_TOOL_TEXT_TOKEN, "content"),
    (CONTENT_INVOKE_TOOL_JSON_TOKEN, "tool_json"),
)
_CLOSE_TAGS: Tuple[str, ...] = (END_MESSAGE_TOKEN, EOS_TOKEN)
_MODEL_HEADER_RE = re.compile(r"<\|message_model\|>([^<]*)$")


def _format_thinking_effort_value(num: float) -> str:
    return "0" if num == 0.0 else str(num)


def _format_thinking_effort_block(num: float) -> str:
    return f"{MESSAGE_SYSTEM_TOKEN}{CONTENT_TEXT_TOKEN}Thinking effort level: {_format_thinking_effort_value(num)}{END_MESSAGE_TOKEN}"


def _format_tool_declare_block(tools: Sequence[Dict[str, Any]]) -> str:
    specs = []
    for tool in tools:
        raw_fn = opt(tool, "function")
        fn = raw_fn if type(raw_fn) is dict else tool
        specs.append(
            {
                "description": opt(fn, "description", "") or "",
                "name": fn["name"],
                "parameters": opt(fn, "parameters") or {},
                "type": opt(tool, "type", "") or "function",
            }
        )
    payload = json.dumps(
        specs, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return f"{MESSAGE_SYSTEM_TOKEN}tool_declare{CONTENT_XML_TOKEN}{payload}{END_MESSAGE_TOKEN}"


def _canonicalize_tool_arguments(arguments: Any) -> Dict[str, Any]:
    if arguments is None or arguments == "":
        return {}
    if type(arguments) is dict:
        return arguments
    if type(arguments) is str:
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS,
                f"tool call arguments must be valid JSON object: {exc}",
            ) from exc
        if type(parsed) is dict:
            return parsed
    raise FtRuntimeException(
        ExceptionType.INVALID_PARAMS, "tool call arguments must be an object"
    )


def _format_tool_call_block(fn_name: str, args: Dict[str, Any]) -> str:
    name_json = json.dumps(
        fn_name, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    items = [
        f"{json.dumps(k, ensure_ascii=False)}:{json.dumps(args[k], ensure_ascii=False, separators=(',', ':'))}"
        for k in sorted(args.keys())
    ]
    return f'{MESSAGE_MODEL_TOKEN}{fn_name}{CONTENT_INVOKE_TOOL_JSON_TOKEN}{{"name":{name_json},"args":{{{",".join(items)}}}}}{END_MESSAGE_TOKEN}'


class _ParseStage(str, Enum):
    SEEK_OPEN = "seek_open"
    IN_THINKING = "in_thinking"
    IN_CONTENT = "in_content"
    IN_TOOL_JSON = "in_tool_json"
    FINISHED = "finished"


class Inkling2StreamParser:
    def __init__(self, initial_stage: _ParseStage = _ParseStage.SEEK_OPEN) -> None:
        self._stage = initial_stage
        self._buf = ""
        self._current_header_name = ""
        self._tool_index = -1
        self.stopped = False
        self._closed = False

    @property
    def has_tool_calls(self) -> bool:
        return self._tool_index >= 0

    def _emit_tool_json(self, raw_payload: str, events: List[StreamEvent]) -> None:
        payload = raw_payload.strip()
        if not payload:
            return
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            logger.warning(
                "Inkling2StreamParser failed to parse tool JSON payload: %r",
                payload[:200],
            )
            return
        if type(parsed) is not dict:
            logger.warning(
                "Inkling2StreamParser expected JSON object in tool payload, got %s",
                type(parsed).__name__,
            )
            return
        raw_name = opt(parsed, "name")
        name = (
            raw_name
            if type(raw_name) is str and raw_name
            else self._current_header_name
        )
        if not name:
            logger.warning("Inkling2StreamParser tool payload missing function name")
            return
        args = parsed["args"] if "args" in parsed else opt(parsed, "arguments", {})
        args_str = (
            args
            if type(args) is str
            else json.dumps(args, ensure_ascii=False, separators=(",", ":"))
        )
        self._tool_index += 1
        events.append(
            StreamEvent(
                kind="tool_call",
                tool_index=self._tool_index,
                tool_name=name,
                tool_arguments=args_str,
            )
        )

    @staticmethod
    def _extract_untagged_text(raw: str) -> str:
        text = (
            raw[len(MESSAGE_MODEL_TOKEN) :]
            if raw.startswith(MESSAGE_MODEL_TOKEN)
            else raw
        )
        if not text or text.lstrip().startswith("<|"):
            return ""
        return text

    def _step_seek_open(self, events: List[StreamEvent]) -> bool:
        best_pos, best_tag, best_kind = -1, "", ""
        eos_pos = self._buf.find(EOS_TOKEN)
        if eos_pos != -1:
            best_pos, best_tag, best_kind = eos_pos, EOS_TOKEN, "eos"
        for tag, kind in _OPEN_TAG_TO_KIND:
            pos = self._buf.find(tag)
            if pos != -1 and (best_pos == -1 or pos < best_pos):
                best_pos, best_tag, best_kind = pos, tag, kind
        if best_pos == -1:
            stray_end = self._buf.find(END_MESSAGE_TOKEN)
            if stray_end != -1:
                if stray_end > 0:
                    untagged = self._extract_untagged_text(self._buf[:stray_end])
                    if untagged:
                        events.append(StreamEvent(kind="content", text=untagged))
                self._buf = self._buf[stray_end + len(END_MESSAGE_TOKEN) :]
                return True
            return False
        if best_kind == "eos":
            if best_pos > 0:
                untagged = self._extract_untagged_text(self._buf[:best_pos])
                if untagged:
                    events.append(StreamEvent(kind="content", text=untagged))
            self._buf, self._stage, self.stopped = "", _ParseStage.FINISHED, True
            return False
        header_match = _MODEL_HEADER_RE.search(self._buf[:best_pos])
        self._current_header_name = (
            header_match.group(1).strip() if header_match is not None else ""
        )
        self._buf = self._buf[best_pos + len(best_tag) :]
        stage_map = {
            "reasoning": _ParseStage.IN_THINKING,
            "content": _ParseStage.IN_CONTENT,
        }
        self._stage = (
            stage_map[best_kind] if best_kind in stage_map else _ParseStage.IN_TOOL_JSON
        )
        return True

    def _find_earliest_close(self) -> Tuple[int, str]:
        end_pos, eos_pos = self._buf.find(END_MESSAGE_TOKEN), self._buf.find(EOS_TOKEN)
        if end_pos != -1 and (eos_pos == -1 or end_pos <= eos_pos):
            return end_pos, END_MESSAGE_TOKEN
        return (eos_pos, EOS_TOKEN) if eos_pos != -1 else (-1, "")

    def _step_in_body(self, events: List[StreamEvent]) -> bool:
        close_pos, close_tag = self._find_earliest_close()
        if close_pos != -1:
            body = self._buf[:close_pos]
            if self._stage == _ParseStage.IN_THINKING and body:
                events.append(StreamEvent(kind="reasoning", text=body))
            elif self._stage == _ParseStage.IN_CONTENT and body:
                events.append(StreamEvent(kind="content", text=body))
            elif self._stage == _ParseStage.IN_TOOL_JSON:
                self._emit_tool_json(body, events)
            if close_tag == EOS_TOKEN:
                self._buf, self._stage, self.stopped = "", _ParseStage.FINISHED, True
                return False
            self._buf = self._buf[close_pos + len(close_tag) :]
            self._current_header_name, self._stage = "", _ParseStage.SEEK_OPEN
            return True
        if self._stage in (_ParseStage.IN_THINKING, _ParseStage.IN_CONTENT):
            emit_len = len(self._buf) - longest_suffix_prefix_len(
                self._buf, _CLOSE_TAGS
            )
            if emit_len > 0:
                kind = (
                    "reasoning" if self._stage == _ParseStage.IN_THINKING else "content"
                )
                events.append(StreamEvent(kind=kind, text=self._buf[:emit_len]))
                self._buf = self._buf[emit_len:]
        return False

    def feed(self, text: str) -> List[StreamEvent]:
        if self._closed:
            raise ValueError("Cannot feed a finished Inkling2StreamParser")
        if not text or self._stage == _ParseStage.FINISHED:
            return []
        self._buf += text
        events: List[StreamEvent] = []
        while self._stage != _ParseStage.FINISHED and self._buf:
            if not (
                self._step_seek_open(events)
                if self._stage == _ParseStage.SEEK_OPEN
                else self._step_in_body(events)
            ):
                break
        return merge_stream_events(events)

    def finish(self) -> List[StreamEvent]:
        if self._closed:
            return []
        self._closed = True
        events: List[StreamEvent] = []
        if self._buf:
            if self._stage == _ParseStage.IN_THINKING:
                events.append(StreamEvent(kind="reasoning", text=self._buf))
            elif self._stage == _ParseStage.IN_CONTENT:
                events.append(StreamEvent(kind="content", text=self._buf))
            elif self._stage == _ParseStage.IN_TOOL_JSON:
                self._emit_tool_json(self._buf, events)
            elif self._stage == _ParseStage.SEEK_OPEN:
                untagged = self._extract_untagged_text(self._buf)
                if untagged:
                    events.append(StreamEvent(kind="content", text=untagged))
        self._buf = ""
        return merge_stream_events(events)


class Inkling2Renderer(PreparedPromptMixin, EventStreamReasoningToolRenderer):
    @override
    def _setup_stop_words(self) -> None:
        self.add_extra_stop_words([EOS_TOKEN])

    @override
    def _setup_chat_template(
        self, template_file_name: str = "chat_template.jinja"
    ) -> None:
        try:
            self.chat_template = self.tokenizer.chat_template
        except AttributeError:
            self.chat_template = None

    @override
    def get_reasoning_format(self) -> ReasoningFormat:
        return ReasoningFormat(
            tag_begin=CONTENT_THINKING_TOKEN, tag_end=END_MESSAGE_TOKEN, suffix=""
        )

    @staticmethod
    def _resolve_reasoning_effort(request: ChatCompletionRequest) -> float:
        try:
            return resolve_request_reasoning_effort(
                request,
                normalize_inkling2_reasoning_effort,
                disabled_value=0.0,
                strip_str=True,
            )
        except ValueError as exc:
            raise FtRuntimeException(ExceptionType.INVALID_PARAMS, str(exc)) from exc

    @override
    def resolve_thinking_mode(self, request: ChatCompletionRequest) -> ThinkingMode:
        return (
            ThinkingMode.DISABLED
            if self._resolve_reasoning_effort(request) == 0.0
            else ThinkingMode.ENABLED
        )

    @override
    def in_think_mode(self, request: ChatCompletionRequest) -> bool:
        return self.resolve_thinking_mode(request) == ThinkingMode.ENABLED

    @override
    def should_process_think(self, request: ChatCompletionRequest) -> bool:
        return False

    @staticmethod
    def _resolve_tool_header_name(
        msg: ChatMessage, all_messages: Sequence[ChatMessage]
    ) -> str:
        if msg.name:
            return msg.name
        if not msg.tool_call_id:
            return ""
        matched: List[str] = []
        for prev in all_messages:
            if prev.role.value == "assistant" and prev.tool_calls:
                for tc in prev.tool_calls:
                    if (
                        tc.id is not None
                        and tc.id == msg.tool_call_id
                        and tc.function is not None
                        and tc.function.name is not None
                    ):
                        matched.append(tc.function.name)
        return "".join(matched)

    def _render_content_parts(
        self,
        role: str,
        rtok: str,
        parts: Sequence[Any],
        urls: List[str],
        mm_types: List[MMUrlType],
        preprocess_configs: List[MMPreprocessConfig],
    ) -> List[str]:
        rendered: List[str] = []
        for part in parts:
            if type(part) is str:
                rendered.append(f"{rtok}{CONTENT_TEXT_TOKEN}{part}{END_MESSAGE_TOKEN}")
                continue
            ptype = part.type.value
            if ptype in ("text", "input_text"):
                rendered.append(
                    f"{rtok}{CONTENT_TEXT_TOKEN}{part.text or ''}{END_MESSAGE_TOKEN}"
                )
            elif ptype in ("image", "input_image", "image_url"):
                if role not in ("user", "tool"):
                    raise FtRuntimeException(
                        ExceptionType.INVALID_PARAMS,
                        "Image content is only supported for user and tool messages",
                    )
                if part.image_url is None or not part.image_url.url:
                    raise FtRuntimeException(
                        ExceptionType.INVALID_PARAMS,
                        "Image content part is missing image_url.url",
                    )
                urls.append(part.image_url.url)
                mm_types.append(MMUrlType.IMAGE)
                preprocess_configs.append(
                    get_preprocess_config(part.preprocess_config)
                    if part.preprocess_config is not None
                    else MMPreprocessConfig()
                )
                rendered.append(
                    f"{rtok}{CONTENT_IMAGE_TOKEN}{IMAGE_PLACEHOLDER_TOKEN}{END_MESSAGE_TOKEN}"
                )
            elif ptype in ("audio", "input_audio", "audio_url"):
                raise FtRuntimeException(
                    ExceptionType.INVALID_PARAMS,
                    "Inkling 2 does not accept audio input",
                )
            else:
                raise FtRuntimeException(
                    ExceptionType.INVALID_PARAMS,
                    f"Unsupported content part type: {ptype}",
                )
        return rendered

    def _render_assistant_tool_calls(self, msg: ChatMessage) -> List[str]:
        rendered: List[str] = []
        for tc in msg.tool_calls or []:
            fn = tc.function
            if fn is None or not fn.name:
                raise FtRuntimeException(
                    ExceptionType.INVALID_PARAMS,
                    "tool call function name must be a string",
                )
            if msg.name and msg.name != fn.name:
                raise FtRuntimeException(
                    ExceptionType.INVALID_PARAMS,
                    f"assistant name {msg.name} does not match its tool call {fn.name}",
                )
            rendered.append(
                _format_tool_call_block(
                    fn.name, _canonicalize_tool_arguments(fn.arguments)
                )
            )
        return rendered

    def _build_message_header(
        self, role: str, msg: ChatMessage, all_messages: Sequence[ChatMessage]
    ) -> str:
        rtok = _ROLE_TOKENS[role]
        if role == "tool":
            return rtok + self._resolve_tool_header_name(msg, all_messages)
        if role == "assistant" and msg.name:
            return rtok + msg.name
        return rtok

    def _render_single_message(
        self,
        msg: ChatMessage,
        all_messages: Sequence[ChatMessage],
        urls: List[str],
        mm_types: List[MMUrlType],
        preprocess_configs: List[MMPreprocessConfig],
    ) -> List[str]:
        role = msg.role.value
        rtok = self._build_message_header(role, msg, all_messages)
        is_assistant = role == "assistant"
        parts_out: List[str] = []
        if is_assistant and msg.reasoning_content:
            parts_out.append(
                f"{rtok}{CONTENT_THINKING_TOKEN}{msg.reasoning_content}{END_MESSAGE_TOKEN}"
            )
        content = msg.content
        if type(content) is str:
            if content or not (
                is_assistant and bool(msg.tool_calls or msg.reasoning_content)
            ):
                parts_out.append(
                    f"{rtok}{CONTENT_TEXT_TOKEN}{content}{END_MESSAGE_TOKEN}"
                )
        elif type(content) is list and content:
            parts_out.extend(
                self._render_content_parts(
                    role, rtok, content, urls, mm_types, preprocess_configs
                )
            )
        if is_assistant:
            parts_out.extend(self._render_assistant_tool_calls(msg))
            parts_out.append(EOS_TOKEN)
        return parts_out

    def _needs_structured_content_prefix(self, request: ChatCompletionRequest) -> bool:
        if self.resolve_thinking_mode(request) != ThinkingMode.DISABLED:
            return False
        if request.json_format:
            return True
        rf = request.response_format
        return rf is not None and rf.type != "text"

    def _prepare_prompt_and_mm(
        self, request: ChatCompletionRequest
    ) -> Tuple[str, PromptWithMMInput]:
        effort = self._resolve_reasoning_effort(request)
        tools = [] if request.tool_choice == "none" else request_tool_dicts(request)
        out: List[str] = [_format_tool_declare_block(tools)] if tools else []
        urls: List[str] = []
        mm_types: List[MMUrlType] = []
        preprocess_configs: List[MMPreprocessConfig] = []
        effort_emitted = False
        for msg in request.messages:
            role = msg.role.value
            if role not in _ROLE_TOKENS:
                raise FtRuntimeException(
                    ExceptionType.INVALID_PARAMS, f"Unknown message role: {role}"
                )
            if not effort_emitted and role != "system":
                out.append(_format_thinking_effort_block(effort))
                effort_emitted = True
            out.extend(
                self._render_single_message(
                    msg, request.messages, urls, mm_types, preprocess_configs
                )
            )
        if not effort_emitted:
            out.append(_format_thinking_effort_block(effort))
        if self._needs_structured_content_prefix(request):
            out.append(f"{MESSAGE_MODEL_TOKEN}{CONTENT_TEXT_TOKEN}")
        prompt = "".join(out)
        return prompt, PromptWithMMInput(
            prompt=prompt,
            urls=urls,
            mm_types=mm_types,
            preprocess_configs=preprocess_configs,
        )

    @override
    async def _create_status_list(
        self, n: int, request: ChatCompletionRequest
    ) -> List[StreamStatus]:
        stage = (
            _ParseStage.IN_CONTENT
            if self._needs_structured_content_prefix(request)
            else _ParseStage.SEEK_OPEN
        )
        return [
            EventStreamStatus(request, Inkling2StreamParser(initial_stage=stage))
            for _ in range(n)
        ]


register_renderer("inkling2", Inkling2Renderer)
register_renderer("inkling2_loop", Inkling2Renderer)
