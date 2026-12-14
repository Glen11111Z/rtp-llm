import copy
import functools
import json
import logging
import os
import uuid
from abc import ABC
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from jinja2 import BaseLoader, Environment
from typing_extensions import override

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer
from rtp_llm.openai.api_datatype import (
    ChatCompletionRequest,
    ChatMessage,
    ContentPartTypeEnum,
    DeltaMessage,
    FinisheReason,
    FunctionCall,
    GPTToolDefinition,
    RoleEnum,
    ToolCall,
)
from rtp_llm.openai.renderers.custom_renderer import (
    CustomChatRenderer,
    OutputDelta,
    RenderedInputs,
    RendererParams,
    StreamResponseObject,
    StreamStatus,
    ThinkStatus,
)
from rtp_llm.openai.renderers.sglang_helpers.format_convert_helper import (
    rtp_tools_to_sglang_tools,
    streaming_parse_result_to_tool_calls,
)
from rtp_llm.openai.renderers.sglang_helpers.function_call.base_format_detector import (
    BaseFormatDetector,
)
from rtp_llm.openai.renderers.sglang_helpers.function_call.core_types import (
    StreamingParseResult,
)
from rtp_llm.openai.renderers.sglang_helpers.reasoning_parser import ReasoningParser
from rtp_llm.openai.renderers.sglang_helpers.token_normalizer import (
    TokenNormalizer,
    expand_prev_window,
)
from rtp_llm.utils.base_model_datatypes import GenerateOutput
from rtp_llm.utils.word_util import truncate_response_with_stop_words


class ReasoningToolStreamStatus(StreamStatus):
    generating_tool_call: bool = False
    detector: Optional[BaseFormatDetector] = None
    reasoning_parser: Optional[ReasoningParser] = None

    def __init__(
        self,
        request: ChatCompletionRequest,
        detector: Optional[BaseFormatDetector],
        reasoning_parser: Optional[ReasoningParser],
    ):
        super().__init__(request)
        self.generating_tool_call = False
        self.detector = detector
        self.reasoning_parser = reasoning_parser


class ReasoningToolBaseRenderer(CustomChatRenderer, ABC):
    """
    工具调用渲染器基类
    提供工具调用的通用逻辑，子类需要实现具体的检测器创建逻辑
    """

    def __init__(
        self,
        tokenizer: BaseTokenizer,
        renderer_params: RendererParams,
        generate_env_config,
        render_config=None,
        ckpt_path=None,
        misc_config=None,
        vit_config=None,
    ):
        super().__init__(
            tokenizer,
            renderer_params,
            generate_env_config,
            render_config,
            ckpt_path,
            misc_config,
            vit_config,
        )
        self._setup_stop_words()
        self._setup_chat_template()

    def _setup_stop_words(self):
        """设置额外的停止词，子类可以重写"""

    def _create_detector(
        self, request: ChatCompletionRequest
    ) -> Optional[BaseFormatDetector]:
        """创建Tools解析器，子类可选实现"""
        return None

    def _create_reasoning_parser(
        self, request: ChatCompletionRequest
    ) -> Optional[ReasoningParser]:
        """创建Resoning解析器，子类可选实现"""
        return None

    def _effective_tools(
        self, request: ChatCompletionRequest
    ) -> Optional[List[GPTToolDefinition]]:
        return request.tools

    def _filter_extracted_tool_calls(
        self,
        request: ChatCompletionRequest,
        tool_calls: Optional[List[ToolCall]],
    ) -> Optional[List[ToolCall]]:
        return tool_calls

    def _flush_reasoning_content(
        self,
        reasoning_parser: Optional[ReasoningParser],
    ) -> Tuple[str, str]:
        if not reasoning_parser:
            return "", ""
        flush_fn = getattr(reasoning_parser, "flush_stream", None)
        if not callable(flush_fn):
            return "", ""
        try:
            return flush_fn()
        except Exception as e:
            logging.error(f"推理文本刷新失败: {e}")
            return "", ""

    async def _flush_tool_calls_content(
        self,
        detector: Optional[BaseFormatDetector],
        tools: Optional[List[GPTToolDefinition]],
        text: str,
    ) -> Tuple[Optional[List[ToolCall]], str]:
        if not detector:
            return None, text
        finish_fn = getattr(detector, "finish", None)
        if not tools:
            if callable(finish_fn):
                try:
                    parse_result = (
                        detector.parse_streaming_increment(text, [])
                        if text
                        else StreamingParseResult()
                    )
                    finish_result = finish_fn([])
                    combined = StreamingParseResult(
                        normal_text=(parse_result.normal_text or "")
                        + (finish_result.normal_text or ""),
                        calls=[],
                    )
                    _, remaining = streaming_parse_result_to_tool_calls(combined)
                    return None, remaining
                except Exception as e:
                    logging.error(f"工具调用刷新失败: {e}, 当前文本: {text}")
                    return None, text
            remaining_buf = detector._buffer if getattr(detector, "_buffer", "") else ""
            detector._buffer = ""
            return None, remaining_buf + text

        sglang_tools = rtp_tools_to_sglang_tools(tools)
        try:
            normal_parts: List[str] = []
            calls = []
            if text:
                inc_result = detector.parse_streaming_increment(text, sglang_tools)
                if inc_result.normal_text:
                    normal_parts.append(inc_result.normal_text)
                if inc_result.calls:
                    calls.extend(inc_result.calls)
            if callable(finish_fn):
                finish_result = finish_fn(sglang_tools)
                if finish_result.normal_text:
                    normal_parts.append(finish_result.normal_text)
                if finish_result.calls:
                    calls.extend(finish_result.calls)
            if not normal_parts and not calls:
                return None, ""
            tool_calls, remaining_text = streaming_parse_result_to_tool_calls(
                StreamingParseResult(
                    normal_text="".join(normal_parts),
                    calls=calls,
                )
            )
            return tool_calls or None, remaining_text
        except Exception as e:
            logging.error(f"工具调用刷新失败: {e}, 当前文本: {text}")
            return None, text

    @override
    async def _flush_buffer(
        self,
        buffer_list: List[StreamStatus],
        stop_words_str: List[str],
        is_streaming: bool,
        think_status_list: List[ThinkStatus],
    ):
        has_stream_parsers = is_streaming and any(
            isinstance(buf, ReasoningToolStreamStatus)
            and (buf.detector is not None or buf.reasoning_parser is not None)
            for buf in buffer_list
        )
        if not has_stream_parsers:
            return await super()._flush_buffer(
                buffer_list, stop_words_str, is_streaming, think_status_list
            )

        output_items: List[OutputDelta] = []
        for buffer, think_status in zip(buffer_list, think_status_list):
            if buffer.output is None:
                raise Exception("last output should not be None")
            aux_info = buffer.output.aux_info
            pending_output = buffer.delta_output_string
            buffer.delta_output_string = ""
            if (
                buffer.request.logprobs
                and not pending_output
                and len(buffer.output_ids) > len(buffer.last_output_ids)
            ):
                decoded_string, _ = self._prepare_decoded_string_for_emit(
                    buffer,
                    self.tokenizer.decode(buffer.tokens_to_decode),
                    is_streaming,
                    is_final=True,
                )
                pending_output = decoded_string[
                    len(self.tokenizer.decode(buffer.prev_token_id)) :
                ]
            if not think_status.decision_made:
                pending_output = think_status.think_buffer + pending_output
                think_status.decision_made = True
                think_status.in_think_mode = False
                think_status.think_buffer = ""
                think_status.decision_token_ids = []

            if isinstance(buffer, ReasoningToolStreamStatus) and (
                buffer.detector is not None or buffer.reasoning_parser is not None
            ):
                trunc_pending = truncate_response_with_stop_words(
                    pending_output, stop_words_str, is_streaming
                )
                if len(trunc_pending) < len(pending_output):
                    buffer.finish_reason = FinisheReason.stop
                    if buffer.matched_stop_sequence is None:
                        buffer.matched_stop_sequence = self._match_user_stop_sequence(
                            buffer.request, pending_output, len(trunc_pending)
                        )

                chunk_r, chunk_n = (
                    self._extract_reasoning_content(
                        buffer.reasoning_parser, trunc_pending, is_streaming=True
                    )
                    if trunc_pending
                    else ("", "")
                )
                flush_r, flush_n = self._flush_reasoning_content(
                    buffer.reasoning_parser
                )
                flushed_r = chunk_r + flush_r
                after_reasoning = chunk_n + flush_n

                tool_calls, remaining_after_tools = (
                    await self._flush_tool_calls_content(
                        buffer.detector,
                        self._effective_tools(buffer.request),
                        after_reasoning,
                    )
                )
                tool_calls = self._filter_extracted_tool_calls(
                    buffer.request, tool_calls
                )
                trunc_normal = truncate_response_with_stop_words(
                    remaining_after_tools, stop_words_str, is_streaming
                )
                if len(trunc_normal) < len(remaining_after_tools):
                    buffer.finish_reason = FinisheReason.stop
                    if buffer.matched_stop_sequence is None:
                        buffer.matched_stop_sequence = self._match_user_stop_sequence(
                            buffer.request,
                            remaining_after_tools,
                            len(trunc_normal),
                        )

                self._trim_compact_logprobs(buffer, trunc_normal)
                if tool_calls:
                    buffer.generating_tool_call = True

                has_any_output = bool(flushed_r or tool_calls or trunc_normal)
                if flushed_r or tool_calls:
                    output_val = DeltaMessage(
                        content=trunc_normal or None,
                        tool_calls=tool_calls or None,
                        reasoning_content=flushed_r or None,
                    )
                else:
                    output_val = trunc_normal

                output_items.append(
                    OutputDelta(
                        output_val,
                        (
                            self._take_compact_logprobs(buffer)
                            if buffer.compact_logprobs
                            else (
                                await self._generate_log_probs(buffer, buffer.output)
                                if has_any_output
                                else None
                            )
                        ),
                        aux_info.input_len,
                        aux_info.output_len,
                        aux_info.reuse_len,
                        multimodal_lengths=aux_info.multimodal_lengths,
                    )
                )
                continue

            trunc_string = truncate_response_with_stop_words(
                pending_output, stop_words_str, is_streaming
            )
            self._trim_compact_logprobs(buffer, trunc_string)
            if (
                len(trunc_string) < len(pending_output)
                and buffer.matched_stop_sequence is None
            ):
                buffer.matched_stop_sequence = self._match_user_stop_sequence(
                    buffer.request, pending_output, len(trunc_string)
                )
            output_items.append(
                OutputDelta(
                    trunc_string,
                    (
                        self._take_compact_logprobs(buffer)
                        if buffer.compact_logprobs
                        else (
                            await self._generate_log_probs(buffer, buffer.output)
                            if trunc_string
                            else None
                        )
                    ),
                    aux_info.input_len,
                    aux_info.output_len,
                    aux_info.reuse_len,
                    multimodal_lengths=aux_info.multimodal_lengths,
                )
            )
        return await self._generate_stream_response(output_items, think_status_list)

    @override
    def should_process_think(self, request: ChatCompletionRequest):
        # 避免在父类中也处理Think
        return False

    @override
    async def _create_status_list(
        self, n: int, request: ChatCompletionRequest
    ) -> List[StreamStatus]:
        """创建状态列表"""
        if (request.tools or self.in_think_mode(request)) and not request.logprobs:
            return [
                ReasoningToolStreamStatus(
                    request,
                    self._create_detector(request),
                    self._create_reasoning_parser(request),
                )
                for _ in range(n)
            ]
        else:
            return [StreamStatus(request) for _ in range(n)]

    @override
    def render_chat(self, request: ChatCompletionRequest) -> RenderedInputs:
        """渲染聊天请求"""
        prompt: str = self._build_prompt(request)
        input_ids: List[int] = self.tokenizer.encode(prompt)
        return RenderedInputs(input_ids=input_ids, rendered_prompt=prompt)

    def _build_prompt(self, request: ChatCompletionRequest) -> str:
        """
        构建提示文本
        Args:
            request: 聊天完成请求
        Returns:
            str: 格式化后的提示文本
        """
        context = request.model_dump(exclude_none=True, mode="json")

        # 默认添加生成提示
        context["add_generation_prompt"] = True

        messages = self._preprocess_messages(context["messages"])
        context.update({"messages": messages})

        # 合并chat_template_kwargs
        if request.chat_template_kwargs is not None:
            context.update(request.chat_template_kwargs)

        if (
            request.extra_configs is not None
            and request.extra_configs.chat_template_kwargs is not None
            and isinstance(request.extra_configs.chat_template_kwargs, dict)
        ):
            context.update(request.extra_configs.chat_template_kwargs)

        try:
            template = self._get_compiled_template()
            rendered_prompt = template.render(**context)
            return rendered_prompt
        except Exception as e:
            logging.error(f"构建提示文本失败: {str(e)}")
            raise ValueError(f"Error rendering prompt template: {str(e)}")

    def _get_compiled_template(self):
        """Compile the chat template once per renderer instance and reuse it.

        Rebuilding the Jinja2 Environment and recompiling the template on every
        request costs ~10ms per call for large chat templates and blocks the
        frontend event loop at high QPS. The template is immutable for a
        renderer instance, so compile lazily on first use and cache it, keyed by
        the template source to stay correct if `chat_template` is ever swapped.
        """
        src = self.chat_template
        cached = getattr(self, "_compiled_template", None)
        if cached is not None and getattr(self, "_compiled_template_src", None) == src:
            return cached
        env = Environment(
            loader=BaseLoader(),
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=["jinja2.ext.do", "jinja2.ext.loopcontrols"],
        )
        # 允许子类自定义环境（tojson / smart_items 等过滤器）
        self._customize_jinja_env(env)
        template = env.from_string(src)
        self._compiled_template = template
        self._compiled_template_src = src
        return template

    def _preprocess_messages(self, messages: List[dict]) -> List[dict]:
        """
        预处理消息，子类可以重写
        """
        return messages

    def _customize_jinja_env(self, env: Environment) -> None:
        """
        自定义Jinja2环境，子类可以重写此方法来添加自定义过滤器、函数等

        Args:
            env: Jinja2环境对象
            request: 聊天完成请求
            context: 模板渲染上下文
        """

        # 设置默认的tojson过滤器
        # 透传 json.dumps 支持的关键字参数（如 separators / indent / ensure_ascii），
        # Kimi-K2 等模板会调用 `tojson(separators=(',', ':'))`。
        def _tojson(value, **kwargs):
            if isinstance(value, str):
                return value
            kwargs.setdefault("sort_keys", False)
            kwargs.setdefault("ensure_ascii", False)
            return json.dumps(value, **kwargs)

        env.filters["tojson"] = _tojson

    async def _process_single_token_delta(
        self,
        status: StreamStatus,
        delta_text: str,
        output: GenerateOutput,
        stop_words_str: List[str],
        stop_word_slice_list: List[str],
        is_streaming: bool,
    ) -> Optional[OutputDelta]:
        """
        Process a single token's decoded text delta through stop words and detector.

        Returns OutputDelta if content is ready, None if buffering.
        """
        if status.compact_logprobs:
            status.reasoning_logprob_text += delta_text
        delta_text = status.delta_output_string + delta_text
        status.delta_output_string = delta_text

        status.delta_output_string, should_buffer = self._process_stop_words(
            status.delta_output_string,
            stop_words_str,
            stop_word_slice_list,
            is_streaming,
            status,
        )
        if status.compact_logprobs and len(status.delta_output_string) < len(
            delta_text
        ):
            removed = len(delta_text) - len(status.delta_output_string)
            status.reasoning_logprob_text = status.reasoning_logprob_text[:-removed]
            status.reasoning_logprob_stopped = True

        if should_buffer:
            return None

        if not status.delta_output_string and status.finish_reason:
            return None

        if isinstance(status, ReasoningToolStreamStatus) and (
            status.detector or status.reasoning_parser
        ):
            tool_delta = await self._process_reasoning_and_tool_calls(
                status, output, is_streaming
            )
            if tool_delta is not None:
                if status.compact_logprobs:
                    status.reasoning_logprob_ready_text = status.reasoning_logprob_text
                # _process_reasoning_and_tool_calls may include remaining normal text
                # in DeltaMessage.content (streaming mode). Clear delta_output_string
                # to avoid re-prepending already-emitted content in subsequent tokens.
                # In non-streaming mode we intentionally keep delta_output_string so
                # that the final flush can emit the remaining normal content.
                if is_streaming:
                    status.delta_output_string = ""
                return tool_delta

        if status.delta_output_string:
            if status.compact_logprobs:
                status.reasoning_logprob_ready_text = status.reasoning_logprob_text
            delta = OutputDelta(
                output_str=status.delta_output_string,
                logprobs=(
                    None
                    if status.compact_logprobs
                    else await self._generate_log_probs(status, output)
                ),
                input_length=output.aux_info.input_len,
                output_length=output.aux_info.output_len,
                reuse_length=output.aux_info.reuse_len,
            )
            status.delta_output_string = ""
            return delta

        return None

    def _take_reasoning_compact_logprobs(self, status: StreamStatus):
        emitted = copy.copy(status)
        emitted.last_output_ids = status.reasoning_logprob_context_ids
        ready_text = status.reasoning_logprob_ready_text

        def decode_visible(ids):
            text = self.tokenizer.decode(ids)
            # The normalizer can emit the next valid token without an orphan byte's replacement character.
            return text if "\ufffd" in ready_text else text.replace("\ufffd", "")

        self._trim_compact_logprobs(emitted, ready_text, decode=decode_visible)
        positions = set(emitted.pending_logprob_positions)
        if positions:
            context_ids = status.output_ids[: max(positions) + 1]
            consumed_text = len(decode_visible(context_ids)) - len(
                decode_visible(status.reasoning_logprob_context_ids)
            )
            status.reasoning_logprob_text = status.reasoning_logprob_text[
                consumed_text:
            ]
            status.reasoning_logprob_context_ids = context_ids
        status.reasoning_logprob_ready_text = ""
        pending = [
            (position, record)
            for position, record in zip(
                status.pending_logprob_positions, status.pending_logprobs
            )
            if position not in positions and status.finish_reason is None
        ]
        status.pending_logprob_positions = [position for position, _ in pending]
        status.pending_logprobs = [record for _, record in pending]
        return self._take_compact_logprobs(emitted)

    def _merge_deltas(self, deltas: List[OutputDelta]) -> Optional[OutputDelta]:
        """
        Merge multiple OutputDeltas into a single delta.

        Combines tool calls, normal text, and reasoning content from multiple token deltas.
        """
        if not deltas:
            return None

        merged = deltas[0]
        if len(deltas) == 1:
            return merged

        for delta in deltas[1:]:
            self._merge_output_str(merged, delta)
            if delta.logprobs is not None:
                merged.logprobs = delta.logprobs

        return merged

    def _merge_output_str(self, merged: OutputDelta, delta: OutputDelta) -> None:
        """Merge output_str from delta into merged (mutates merged in place)."""
        merged_str = merged.output_str
        delta_str = delta.output_str

        if isinstance(merged_str, DeltaMessage) and isinstance(delta_str, DeltaMessage):
            self._merge_delta_messages(merged_str, delta_str)
        elif isinstance(merged_str, str) and isinstance(delta_str, str):
            # Type checker: both are strings here
            merged.output_str = merged_str + delta_str
        elif isinstance(merged_str, str) and isinstance(delta_str, DeltaMessage):
            merged.output_str = DeltaMessage(
                content=merged_str + (delta_str.content or ""),
                tool_calls=delta_str.tool_calls,
                reasoning_content=delta_str.reasoning_content,
            )
        elif isinstance(merged_str, DeltaMessage) and isinstance(delta_str, str):
            merged_str.content = (merged_str.content or "") + delta_str

    def _merge_delta_messages(self, merged: DeltaMessage, delta: DeltaMessage) -> None:
        """Merge DeltaMessage fields (mutates merged in place)."""
        if delta.content:
            merged.content = (merged.content or "") + delta.content

        if delta.tool_calls:
            if merged.tool_calls:
                for new_tool in delta.tool_calls:
                    existing_tool = next(
                        (t for t in merged.tool_calls if t.index == new_tool.index),
                        None,
                    )
                    if existing_tool:
                        self._merge_tool_calls(existing_tool, new_tool)
                    else:
                        merged.tool_calls.append(new_tool)
            else:
                merged.tool_calls = delta.tool_calls

        if delta.reasoning_content:
            merged.reasoning_content = (
                merged.reasoning_content or ""
            ) + delta.reasoning_content

    def _merge_tool_calls(self, existing: ToolCall, new: ToolCall) -> None:
        """Merge new tool call into existing (mutates existing in place)."""
        if new.id and not existing.id:
            existing.id = new.id
        if new.type and not existing.type:
            existing.type = new.type

        if new.function:
            if not existing.function:
                existing.function = new.function
            else:
                if new.function.name and not existing.function.name:
                    existing.function.name = new.function.name
                if new.function.arguments:
                    existing.function.arguments = (
                        existing.function.arguments or ""
                    ) + new.function.arguments

    @override
    def _should_yield_stream_response(
        self, response: StreamResponseObject, is_final: bool = False
    ) -> bool:
        # EOS may have no text but still carry the requested cached logits or
        # other final tensors. Dropping it leaves callers with an earlier step.
        if is_final or response.extra_outputs is not None:
            return True

        for choice in response.choices:
            if choice.finish_reason is not None or choice.logprobs is not None:
                return True

            delta = choice.delta
            if (
                delta.role is not None
                or delta.function_call is not None
                or delta.tool_calls
                or delta.content
                or delta.reasoning_content
            ):
                return True

        return False

    @override
    async def _update_single_status(
        self,
        status: StreamStatus,
        output: GenerateOutput,
        max_new_tokens: int,
        stop_words_str: List[str],
        stop_word_slice_list: List[str],
        is_streaming: bool,
    ) -> OutputDelta:
        if status.finish_reason != None:
            return await self._create_empty_delta(status.output.aux_info)
        self._update_status_output(
            status,
            output,
            functools.partial(self._check_finish_reason, max_new_tokens=max_new_tokens),
            self._remove_stop_word_ids,
        )

        # NOTE: With multi-token stop words (e.g., tokenized from extra_stop_words),
        # `_remove_stop_word_ids()` may truncate `status.output_ids` to an earlier position
        # once a stop-word sequence completes. If we have already advanced `last_output_ids`
        # past a buffered stop-word prefix, `output_ids` can become shorter than
        # `last_output_ids`. In this case we must:
        # 1) realign `last_output_ids` to the truncated output,
        # 2) drop any buffered stop-word prefix from `delta_output_string`,
        # otherwise `_flush_buffer()` may leak partial stop words.
        if len(status.output_ids) < len(status.last_output_ids):
            status.finish_reason = FinisheReason.stop
            status.last_output_ids = status.output_ids
            if stop_word_slice_list and status.delta_output_string:
                longest_suffix = ""
                for slice_candidate in stop_word_slice_list:
                    if not slice_candidate:
                        continue
                    if status.delta_output_string.endswith(slice_candidate) and len(
                        slice_candidate
                    ) > len(longest_suffix):
                        longest_suffix = slice_candidate
                if longest_suffix:
                    status.delta_output_string = status.delta_output_string[
                        : -len(longest_suffix)
                    ]
                    if status.compact_logprobs:
                        status.reasoning_logprob_text = status.reasoning_logprob_text[
                            : -len(longest_suffix)
                        ]
            flushed = await self._process_single_token_delta(
                status,
                "",
                output,
                stop_words_str,
                stop_word_slice_list,
                is_streaming,
            )
            if status.compact_logprobs:
                logprobs = self._take_reasoning_compact_logprobs(status)
                if flushed is not None:
                    flushed.logprobs = logprobs
            if flushed is not None:
                return flushed
            status.delta_output_string = ""
            return await self._create_empty_delta(output.aux_info)

        # Extract new token IDs from this iteration
        new_token_ids = status.output_ids[len(status.last_output_ids) :]
        normalizer = TokenNormalizer(self.tokenizer)

        collected_deltas, normalizer_yielded = await self._process_normalized_tokens(
            normalizer,
            status,
            new_token_ids,
            output,
            stop_words_str,
            stop_word_slice_list,
            is_streaming,
        )
        if status.compact_logprobs:
            logprobs = self._take_reasoning_compact_logprobs(status)
            if collected_deltas:
                collected_deltas[-1].logprobs = logprobs

        # Update last_output_ids based on what the NORMALIZER yielded, not what we emitted.
        # If normalizer yielded content but detector buffered it (collected_deltas empty),
        # we still consumed the tokens and should update.
        # If normalizer didn't yield anything (buffered for \uFFFD resolution),
        # don't update so next iteration has full context for sliding window.
        if normalizer_yielded and new_token_ids:
            status.last_token_length = len(new_token_ids)
            status.last_output_ids = status.output_ids
            status.last_token_length = expand_prev_window(
                self.tokenizer, status.last_output_ids, status.last_token_length
            )

        if collected_deltas:
            merged_delta = self._merge_deltas(collected_deltas)
            return merged_delta or await self._create_empty_delta(output.aux_info)

        return await self._create_empty_delta(output.aux_info)

    async def _process_normalized_tokens(
        self,
        normalizer: TokenNormalizer,
        status: StreamStatus,
        new_token_ids: List[int],
        output: GenerateOutput,
        stop_words_str: List[str],
        stop_word_slice_list: List[str],
        is_streaming: bool,
    ) -> Tuple[List[OutputDelta], bool]:
        """Normalize tokens and feed them through the detector pipeline.

        Returns:
            (collected_deltas, normalizer_yielded): the output deltas and whether
            the normalizer emitted any text (used to decide state advancement).
        """
        normalizer_yielded = False

        if is_streaming:
            collected_deltas = []
            for delta_text in normalizer.normalize_tokens(
                status.prev_token_id, new_token_ids
            ):
                normalizer_yielded = True
                token_delta = await self._process_single_token_delta(
                    status,
                    delta_text,
                    output,
                    stop_words_str,
                    stop_word_slice_list,
                    is_streaming=True,
                )
                if token_delta is not None:
                    collected_deltas.append(token_delta)
                if status.compact_logprobs and status.reasoning_logprob_stopped:
                    break
            return collected_deltas, normalizer_yielded

        # Non-streaming: accumulate all text first, then process once
        all_text = "".join(
            normalizer.normalize_tokens(status.prev_token_id, new_token_ids)
        )
        if not all_text:
            return [], False

        complete_delta = await self._process_single_token_delta(
            status,
            all_text,
            output,
            stop_words_str,
            stop_word_slice_list,
            is_streaming=False,
        )
        return ([complete_delta] if complete_delta is not None else []), True

    async def _process_reasoning_and_tool_calls(
        self,
        status: ReasoningToolStreamStatus,
        output: GenerateOutput,
        is_streaming: bool,
    ) -> Optional[OutputDelta]:
        """
        Process reasoning text and tool calls from delta_output_string.

        Extracts reasoning content and tool calls, updates status.delta_output_string
        with remaining text, and returns OutputDelta if anything was parsed.

        Returns None if no reasoning/tool content found (caller uses default logic).
        """
        reasoning_text, remaining_after_reasoning = self._extract_reasoning_content(
            status.reasoning_parser, status.delta_output_string, is_streaming
        )

        tool_calls, remaining_after_tools = await self._extract_tool_calls_content(
            status.detector,
            self._effective_tools(status.request),
            remaining_after_reasoning,
            is_streaming,
        )

        status.delta_output_string = remaining_after_tools

        has_reasoning = bool(reasoning_text)
        has_tool_calls = tool_calls and len(tool_calls) > 0

        if not has_reasoning and not has_tool_calls:
            return None

        if has_tool_calls:
            status.generating_tool_call = True

        remaining_content = (
            remaining_after_tools if is_streaming and remaining_after_tools else None
        )

        return OutputDelta(
            output_str=DeltaMessage(
                content=remaining_content,
                tool_calls=tool_calls if has_tool_calls else None,
                reasoning_content=reasoning_text if has_reasoning else None,
            ),
            logprobs=(
                None
                if status.compact_logprobs
                else await self._generate_log_probs(status, output)
            ),
            input_length=output.aux_info.input_len,
            output_length=output.aux_info.output_len,
            reuse_length=output.aux_info.reuse_len,
        )

    def _extract_reasoning_content(
        self,
        reasoning_parser: Optional[ReasoningParser],
        text: str,
        is_streaming: bool,
    ) -> Tuple[str, str]:
        """
        Extract reasoning content from text.

        Returns (reasoning_text, remaining_text).
        """
        if not reasoning_parser:
            return "", text

        try:
            if is_streaming:
                return reasoning_parser.parse_stream_chunk(text)
            else:
                return reasoning_parser.parse_non_stream(text)
        except Exception as e:
            logging.error(f"推理文本解析失败: {e}")
            return "", text

    async def _extract_tool_calls_content(
        self,
        detector: Optional[BaseFormatDetector],
        tools: Optional[List[GPTToolDefinition]],
        text: str,
        is_streaming: bool,
    ) -> tuple[Optional[List[ToolCall]], str]:
        """
        Extract tool calls from text.

        Returns (tool_calls, remaining_text).
        """
        if not detector or not tools:
            return None, text

        # 转换工具格式
        sglang_tools = rtp_tools_to_sglang_tools(tools)

        try:
            if is_streaming:
                parse_result = detector.parse_streaming_increment(text, sglang_tools)
            else:
                cleaned_text = self._clean_stop_words(text)
                parse_result = detector.detect_and_parse(cleaned_text, sglang_tools)

            tool_calls, remaining_text = streaming_parse_result_to_tool_calls(
                parse_result
            )

            if not is_streaming:
                for i, tool_call in enumerate(tool_calls):
                    tool_call.index = i

            return tool_calls, remaining_text
        except Exception as e:
            logging.error(f"工具调用解析失败: {e}, 当前文本: {text}")
            return None, text

    def _clean_stop_words(self, text: str) -> str:
        """Clean stop words from text (default: no cleaning)."""
        return text

    def _load_chat_template_from_dirs(
        self,
        template_file_name: str = "chat_template.jinja",
        *,
        include_ckpt_path: bool = False,
    ) -> None:
        try:
            self.chat_template = self.tokenizer.chat_template
        except AttributeError:
            self.chat_template = None
        if self.chat_template:
            return
        dirs: List[str] = []
        try:
            if self.tokenizer.path:
                dirs.append(self.tokenizer.path)
        except AttributeError:
            pass
        if include_ckpt_path and self.ckpt_path:
            dirs.append(self.ckpt_path)
        for directory in dirs:
            template_path = os.path.join(directory, template_file_name)
            if os.path.exists(directory) and os.path.exists(template_path):
                with open(template_path, "r") as handle:
                    self.chat_template = handle.read()
                return

    def _render_jinja_or_fallback(
        self,
        context: Dict[str, Any],
        fallback_fn: Callable[[Dict[str, Any]], str],
        label: str,
    ) -> str:
        if not self.chat_template:
            return fallback_fn(context)
        env = Environment(
            loader=BaseLoader(),
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=["jinja2.ext.do", "jinja2.ext.loopcontrols"],
        )
        self._customize_jinja_env(env)
        try:
            return env.from_string(self.chat_template).render(**context)
        except FtRuntimeException:
            raise
        except Exception as exc:
            logging.error(f"Failed to render {label} chat template: {exc}")
            raise ValueError(f"Error rendering {label} prompt template: {exc}") from exc

    def _encode_rendered_inputs(self, prompt: str, mm_input: Any) -> RenderedInputs:
        try:
            input_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        except TypeError:
            input_ids = self.tokenizer.encode(prompt)
        return RenderedInputs(
            input_ids=list(input_ids),
            input_urls=mm_input.urls,
            input_urls_type=mm_input.mm_types,
            preprocess_configs=mm_input.preprocess_configs,
            rendered_prompt=prompt,
        )

    def _decode_trailing_logprobs_pending(
        self, status: StreamStatus, is_streaming: bool
    ) -> str:
        pending, status.delta_output_string = status.delta_output_string, ""
        if (
            status.request.logprobs
            and not pending
            and len(status.output_ids) > len(status.last_output_ids)
        ):
            decoded_string, _ = self._prepare_decoded_string_for_emit(
                status,
                self.tokenizer.decode(status.tokens_to_decode),
                is_streaming,
                is_final=True,
            )
            pending = decoded_string[len(self.tokenizer.decode(status.prev_token_id)) :]
            if status.compact_logprobs and pending:
                status.reasoning_logprob_text += pending
        return pending


def longest_suffix_prefix_len(text: str, markers: Sequence[str]) -> int:
    """Return length of longest non-empty suffix of ``text`` matching a strict prefix of any marker."""
    best, text_len = 0, len(text)
    for marker in markers:
        for k in range(min(len(marker) - 1, text_len), best, -1):
            if text.endswith(marker[:k]):
                best = k
                break
    return best


def opt(mapping: Any, key: str, default: Any = None) -> Any:
    return mapping[key] if key in mapping else default


def request_tool_dicts(request: ChatCompletionRequest) -> List[Dict[str, Any]]:
    if request.tools:
        return [t.model_dump(mode="json", exclude_none=True) for t in request.tools]
    if request.functions:
        return [
            {
                "type": "function",
                "function": f.model_dump(mode="json", exclude_none=True),
            }
            for f in request.functions
        ]
    return []


def reject_json_constant(token: str) -> Any:
    raise ValueError(f"Unsupported JSON constant: {token!r}")


def parse_json_dict(raw: Any) -> Dict[str, Any]:
    if type(raw) is dict:
        return raw
    if type(raw) is str:
        try:
            parsed = json.loads(raw)
            if type(parsed) is dict:
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def preprocess_tool_call_messages(
    messages: List[dict], *, fill_tool_name: bool = False
) -> List[dict]:
    processed: List[dict] = []
    for msg in messages:
        item = msg.copy()
        if (
            fill_tool_name
            and ("role" in item and item["role"] == "tool")
            and ("name" not in item or item["name"] is None)
        ):
            item["name"] = ""
        if "tool_calls" in item and item["tool_calls"]:
            new_tcs = []
            for tc in item["tool_calls"]:
                tc_copy = tc.copy()
                fn = opt(tc_copy, "function")
                if type(fn) is dict:
                    fn_copy = fn.copy()
                    fn_copy["arguments"] = parse_json_dict(opt(fn_copy, "arguments"))
                    tc_copy["function"] = fn_copy
                new_tcs.append(tc_copy)
            item["tool_calls"] = new_tcs
        processed.append(item)
    return processed


def collect_mm_messages(
    messages: Sequence[ChatMessage], *, forbid_system_media: bool = False
) -> Tuple[List[dict], Any]:
    from rtp_llm.openai.renderers.basic_renderer import PromptWithMMInput
    from rtp_llm.openai.renderers.llava_renderer import get_preprocess_config
    from rtp_llm.ops import MMPreprocessConfig
    from rtp_llm.utils.base_model_datatypes import MMUrlType

    urls: List[str] = []
    mm_types: List[MMUrlType] = []
    preprocess_configs: List[MMPreprocessConfig] = []
    rewritten: List[dict] = []
    for msg in messages:
        msg_dict = msg.model_dump(exclude_none=True, mode="json")
        if type(msg.content) is list:
            is_system = msg.role.value == "system"
            new_parts: List[dict] = []
            for part in msg.content:
                if part.type == ContentPartTypeEnum.text:
                    new_parts.append({"type": "text", "text": part.text or ""})
                elif part.type in (
                    ContentPartTypeEnum.image_url,
                    ContentPartTypeEnum.video_url,
                ):
                    is_img = part.type == ContentPartTypeEnum.image_url
                    if forbid_system_media and is_system:
                        raise FtRuntimeException(
                            ExceptionType.INVALID_PARAMS,
                            f"System message cannot contain {'images' if is_img else 'videos'}.",
                        )
                    media, key = (
                        (part.image_url, "image_url")
                        if is_img
                        else (part.video_url, "video_url")
                    )
                    if media is None:
                        raise FtRuntimeException(
                            ExceptionType.INVALID_PARAMS,
                            f"Missing {key} in content part.",
                        )
                    urls.append(media.url)
                    mm_types.append(MMUrlType.IMAGE if is_img else MMUrlType.VIDEO)
                    preprocess_configs.append(
                        get_preprocess_config(part.preprocess_config)
                        if part.preprocess_config is not None
                        else MMPreprocessConfig()
                    )
                    new_parts.append({"type": key, key: {"url": ""}})
                else:
                    new_parts.append({"type": part.type.value})
            msg_dict["content"] = new_parts
        rewritten.append(msg_dict)
    return rewritten, PromptWithMMInput(
        prompt="", urls=urls, mm_types=mm_types, preprocess_configs=preprocess_configs
    )


def flatten_mm_fallback_content(
    content: Any, img_placeholder: str, video_placeholder: str
) -> str:
    if content is None or type(content) is str:
        return content or ""
    if type(content) is not list:
        return str(content)
    chunks: List[str] = []
    for part in content:
        if type(part) is str:
            chunks.append(part)
        elif type(part) is dict:
            ptype = opt(part, "type")
            if ptype == "text":
                chunks.append(opt(part, "text", "") or "")
            elif ptype == "image_url" or "image_url" in part:
                chunks.append(img_placeholder)
            elif ptype == "video_url" or "video_url" in part:
                chunks.append(video_placeholder)
    return "".join(chunks)


def merge_stream_events(events: List[Any]) -> List[Any]:
    merged: List[Any] = []
    for event in events:
        if (
            merged
            and event.kind in ("reasoning", "content")
            and merged[-1].kind == event.kind
        ):
            prev = merged.pop()
            event = type(event)(kind=event.kind, text=prev.text + event.text)
        merged.append(event)
    return merged


class PreparedPromptMixin:
    """Tokenizes the ``(prompt, mm_input)`` pair returned by ``_prepare_prompt_and_mm``."""

    def _build_prompt(self, request: ChatCompletionRequest) -> str:
        return self._prepare_prompt_and_mm(request)[0]

    def render_chat(self, request: ChatCompletionRequest) -> RenderedInputs:
        prompt, mm_input = self._prepare_prompt_and_mm(request)
        return self._encode_rendered_inputs(prompt, mm_input)


class ThinkXmlToolRenderer(PreparedPromptMixin, ReasoningToolBaseRenderer, ABC):
    """Shared plumbing for XML tool-call renderers with a ``<think>`` parser (Hy4-Flash, LongCat)."""

    _stop_word: str
    _think_start: str
    _rstrip_think: bool
    _forbid_system_media: bool
    _fill_tool_name: bool
    _include_ckpt_path: bool
    _template_label: str
    _detector_cls: Callable[[], BaseFormatDetector]
    _parser_cls: Callable[..., ReasoningParser]

    def _has_tools(self, request: ChatCompletionRequest) -> bool:
        raise NotImplementedError

    def _fallback_render_prompt(self, context: Dict[str, Any]) -> str:
        raise NotImplementedError

    def _init_template_context(
        self, request: ChatCompletionRequest, context: Dict[str, Any]
    ) -> None:
        """Hook run before messages are rewritten."""

    def _finish_template_context(
        self, request: ChatCompletionRequest, context: Dict[str, Any]
    ) -> None:
        """Hook run after chat_template_kwargs are merged."""

    @override
    def _setup_stop_words(self) -> None:
        self.add_extra_stop_words([self._stop_word])

    @override
    def _setup_chat_template(
        self, template_file_name: str = "chat_template.jinja"
    ) -> None:
        self._load_chat_template_from_dirs(
            template_file_name, include_ckpt_path=self._include_ckpt_path
        )

    @override
    def _clean_stop_words(self, text: str) -> str:
        return text.replace(self._stop_word, "").strip() if text else text

    @override
    def _preprocess_messages(self, messages: List[dict]) -> List[dict]:
        return preprocess_tool_call_messages(
            messages, fill_tool_name=self._fill_tool_name
        )

    def _prompt_ends_with_think_start(
        self, request: ChatCompletionRequest, caller: str
    ) -> bool:
        try:
            prompt = self._build_prompt(request)
            return (prompt.rstrip() if self._rstrip_think else prompt).endswith(
                self._think_start
            )
        except Exception as exc:
            logging.error(f"Failed to build prompt in {caller}: {exc}")
            return False

    @override
    def _create_detector(
        self, request: ChatCompletionRequest
    ) -> Optional[BaseFormatDetector]:
        return self._detector_cls() if self._has_tools(request) else None

    @override
    def _create_reasoning_parser(
        self, request: ChatCompletionRequest
    ) -> Optional[ReasoningParser]:
        if not self.in_think_mode(request):
            return None
        return self._parser_cls(
            stream_reasoning=True,
            force_reasoning=self._prompt_ends_with_think_start(
                request, "_create_reasoning_parser"
            ),
        )

    @override
    async def _create_status_list(
        self, n: int, request: ChatCompletionRequest
    ) -> List[StreamStatus]:
        in_think = self.in_think_mode(request)
        has_tools = self._has_tools(request)
        if not has_tools and not in_think:
            return [StreamStatus(request) for _ in range(n)]
        force_r = in_think and self._prompt_ends_with_think_start(
            request, "_create_status_list"
        )
        return [
            ReasoningToolStreamStatus(
                request,
                self._detector_cls() if has_tools else None,
                (
                    self._parser_cls(stream_reasoning=True, force_reasoning=force_r)
                    if in_think
                    else None
                ),
            )
            for _ in range(n)
        ]

    def _prepare_prompt_and_mm(
        self, request: ChatCompletionRequest
    ) -> Tuple[str, Any]:
        context = request.model_dump(
            exclude={"messages"}, exclude_none=True, mode="json"
        )
        context["add_generation_prompt"] = True
        self._init_template_context(request, context)
        rewritten, mm_input = collect_mm_messages(
            request.messages, forbid_system_media=self._forbid_system_media
        )
        context["messages"] = self._preprocess_messages(rewritten)
        if request.chat_template_kwargs is not None:
            context.update(request.chat_template_kwargs)
        if (
            request.extra_configs is not None
            and type(request.extra_configs.chat_template_kwargs) is dict
        ):
            context.update(request.extra_configs.chat_template_kwargs)
        self._finish_template_context(request, context)
        return (
            self._render_jinja_or_fallback(
                context, self._fallback_render_prompt, self._template_label
            ),
            mm_input,
        )


@dataclass(frozen=True)
class StreamEvent:
    kind: str
    text: str = ""
    tool_index: int = -1
    tool_name: Optional[str] = None
    tool_arguments: Optional[str] = None


class EventStreamStatus(StreamStatus):
    def __init__(self, request: ChatCompletionRequest, parser: Any) -> None:
        super().__init__(request)
        self.call_prefix = uuid.uuid4().hex[:16]
        self.parser = parser


class EventStreamReasoningToolRenderer(ReasoningToolBaseRenderer, ABC):
    """Shared streaming/flush/token-counting base for event-parser renderers (Inkling-2, ERNIE-5.5)."""

    def _count_text_tokens(self, text: str) -> int:
        if not text:
            return 0
        try:
            return len(self.tokenizer.tokenize(text))
        except AttributeError:
            try:
                return len(self.tokenizer.encode(text, add_special_tokens=False))
            except TypeError:
                return len(self.tokenizer.encode(text))

    @override
    def _split_reasoning_text_and_content(
        self, item: OutputDelta, think_status: Any
    ) -> DeltaMessage:
        if type(item.output_str) is not DeltaMessage:
            return DeltaMessage(content=item.output_str or None)
        msg = item.output_str
        if think_status.enable_think_mode and msg.reasoning_content:
            if (
                think_status.is_streaming
                and not msg.content
                and not msg.tool_calls
                and item.output_length > 0
            ):
                think_status.think_tokens = max(
                    think_status.think_tokens, item.output_length
                )
            else:
                updated = think_status.think_tokens + self._count_text_tokens(
                    msg.reasoning_content
                )
                if item.output_length > 0:
                    updated = min(item.output_length, updated)
                think_status.think_tokens = (
                    max(think_status.think_tokens, updated)
                    if think_status.is_streaming
                    else updated
                )
        return msg

    @staticmethod
    def _events_to_delta_message(status: Any, events: List[Any]) -> DeltaMessage:
        content_parts, reasoning_parts, tool_calls = [], [], []
        for ev in events:
            if ev.kind == "content":
                content_parts.append(ev.text)
            elif ev.kind == "reasoning":
                reasoning_parts.append(ev.text)
            elif ev.kind == "tool_call":
                tool_calls.append(
                    ToolCall(
                        index=ev.tool_index,
                        id=f"call_{status.call_prefix}_{ev.tool_index}",
                        type="function",
                        function=FunctionCall(
                            name=ev.tool_name, arguments=ev.tool_arguments or "{}"
                        ),
                    )
                )
        return DeltaMessage(
            content="".join(content_parts) or None,
            reasoning_content="".join(reasoning_parts) or None,
            tool_calls=tool_calls or None,
        )

    @override
    async def _process_single_token_delta(
        self,
        status: Any,
        delta_text: str,
        output: GenerateOutput,
        stop_words_str: List[str],
        stop_word_slice_list: List[str],
        is_streaming: bool,
    ) -> Optional[OutputDelta]:
        if status.compact_logprobs:
            status.reasoning_logprob_text += delta_text
        raw_text = status.delta_output_string + delta_text
        original_len = len(raw_text)
        text, should_buffer = self._process_stop_words(
            raw_text, stop_words_str, stop_word_slice_list, is_streaming, status
        )
        if status.compact_logprobs and len(text) < original_len:
            status.reasoning_logprob_text = status.reasoning_logprob_text[
                : -(original_len - len(text))
            ]
            status.reasoning_logprob_stopped = True
        if should_buffer:
            status.delta_output_string = text
            return None
        status.delta_output_string = ""
        events = status.parser.feed(text)
        if status.parser.stopped and status.finish_reason is None:
            status.finish_reason = FinisheReason.stop
        if not events:
            return None
        if status.compact_logprobs:
            status.reasoning_logprob_ready_text = status.reasoning_logprob_text
        aux = output.aux_info
        return OutputDelta(
            output_str=self._events_to_delta_message(status, events),
            logprobs=(
                None
                if status.compact_logprobs
                else await self._generate_log_probs(status, output)
            ),
            input_length=aux.input_len,
            output_length=aux.output_len,
            reuse_length=aux.reuse_len,
            multimodal_lengths=aux.multimodal_lengths,
        )

    @override
    async def _flush_buffer(
        self,
        buffer_list: List[Any],
        stop_words_str: List[str],
        is_streaming: bool,
        think_status_list: List[Any],
    ):
        items: List[OutputDelta] = []
        for status in buffer_list:
            if status.output is None:
                raise RuntimeError("last output should not be None")
            pending = self._decode_trailing_logprobs_pending(status, is_streaming)
            if pending:
                raw_len = len(pending)
                pending, _ = self._process_stop_words(
                    pending, stop_words_str, [], False, status
                )
                if status.compact_logprobs and len(pending) < raw_len:
                    status.reasoning_logprob_text = status.reasoning_logprob_text[
                        : -(raw_len - len(pending))
                    ]
            events = status.parser.feed(pending) + status.parser.finish()
            if status.parser.stopped and status.finish_reason is None:
                status.finish_reason = FinisheReason.stop
            has_any = bool(events)
            if status.compact_logprobs:
                if has_any and status.reasoning_logprob_text:
                    status.reasoning_logprob_ready_text = status.reasoning_logprob_text
                logprobs = (
                    self._take_reasoning_compact_logprobs(status) if has_any else None
                )
            else:
                logprobs = (
                    await self._generate_log_probs(status, status.output)
                    if has_any
                    else None
                )
            aux = status.output.aux_info
            items.append(
                OutputDelta(
                    output_str=self._events_to_delta_message(status, events),
                    logprobs=logprobs,
                    input_length=aux.input_len,
                    output_length=aux.output_len,
                    reuse_length=aux.reuse_len,
                    multimodal_lengths=aux.multimodal_lengths,
                )
            )
        return await self._generate_stream_response(items, think_status_list)

    @override
    async def _generate_final(
        self,
        buffer_list: List[Any],
        request: ChatCompletionRequest,
        think_status_list: List[Any],
    ):
        for status in buffer_list:
            if status.parser.has_tool_calls and status.finish_reason in (
                None,
                FinisheReason.stop,
            ):
                status.finish_reason = FinisheReason.tool_calls
        return await super()._generate_final(buffer_list, request, think_status_list)
