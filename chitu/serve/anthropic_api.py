# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import json
import os
import time
from typing import Any, Annotated, Optional, Literal
from functools import partial
from logging import getLogger

from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from chitu.serve.api_docs import DocField
from chitu.serve.model_names import resolve_model_name
from chitu.tool_call.type_def import ChoiceToolCall, ToolConfig
from chitu.serve.request_id import gen_req_id
from chitu.finish_reason import FinishReason

DOC_GENERATION = os.environ.get("CHITU_GENERATING_DOCS") == "1"

if not DOC_GENERATION:
    from chitu.backend import Backend
    from chitu.global_vars import get_global_args
    from chitu.task import UserRequest, RequestParams, PromptTooLongError
    from chitu.output_parser import OutputState, REASONING_OUTPUT_STATES
    from chitu.tool_call import (
        get_tool_parser_cls,
        parse_stream_by_parser,
        safe_parse_string,
        InvalidToolCallArgumentsError,
        warn_unparsed_tool_channel_text,
        warn_plain_tool_channel_text,
    )
    from chitu.serve.common import (
        build_chat_template_kwargs,
        require_reportable,
        PreparedRequest,
    )

logger = getLogger(__name__)


class AnthropicThinking(BaseModel):
    """Subset of Anthropic 'thinking' parameter."""

    model_config = ConfigDict(extra="allow")
    type: Literal["enabled", "disabled", "adaptive"] = DocField(
        en='Thinking mode: "enabled", "disabled", or "adaptive". "adaptive" is currently treated as "enabled".',
        zh='思考模式："enabled"、"disabled" 或 "adaptive"。当前 "adaptive" 会按 "enabled" 处理。',
    )
    budget_tokens: Optional[int] = DocField(
        None,
        en="Optional token budget hint for extended thinking. Accepted only for Anthropic compatibility and current ignored. Please use thinking.type to enable or disable thinking.",
        zh="扩展思考的可选 token 预算提示。仅为兼容 Anthropic 接口而接受，当前被忽略。请通过 thinking.type 启用或关闭 thinking。",
    )


class AnthropicTextBlock(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["text"] = DocField(
        "text", en="Text content block.", zh="文本内容块。"
    )
    text: str = DocField(en="Text content.", zh="文本内容。")


class AnthropicThinkingBlock(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["thinking"] = DocField(
        "thinking",
        en="Thinking content block.",
        zh="思考内容块。",
    )
    thinking: str = DocField(en="Thinking content.", zh="思考内容。")
    signature: str = DocField(
        "",
        en="Compatibility placeholder; Chitu does not validate thinking signatures.",
        zh="兼容占位字段；Chitu 不验证 thinking 签名。",
    )


class AnthropicToolUseBlock(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["tool_use"] = DocField(
        "tool_use",
        en="Tool-use content block emitted by an assistant message.",
        zh="assistant 消息发出的工具调用内容块。",
    )
    id: str | None = DocField(None, en="Tool-use identifier.", zh="工具调用 ID。")
    name: str = DocField(en="Tool name.", zh="工具名称。")
    input: dict[str, Any] = DocField(
        default_factory=dict,
        en="Tool input arguments.",
        zh="工具输入参数。",
    )


class AnthropicToolResultBlock(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["tool_result"] = DocField(
        "tool_result",
        en="Tool-result content block returned to the model.",
        zh="返回给模型的工具结果内容块。",
    )
    tool_use_id: str | None = DocField(
        None,
        en="Identifier of the tool_use block this result responds to.",
        zh="该结果所回复的 tool_use 内容块 ID。",
    )
    tool_call_id: str | None = DocField(
        None,
        en="OpenAI-compatible alias of tool_use_id.",
        zh="tool_use_id 的 OpenAI 兼容别名。",
    )
    content: str | list[str | AnthropicTextBlock] = DocField(
        "",
        en="Tool result content as text or text blocks.",
        zh="工具结果内容，可以是文本或文本块。",
    )


AnthropicContentBlock = Annotated[
    AnthropicTextBlock
    | AnthropicThinkingBlock
    | AnthropicToolUseBlock
    | AnthropicToolResultBlock,
    Field(discriminator="type"),
]


def _content_block_to_dict(item):
    if isinstance(item, BaseModel):
        return item.model_dump(exclude_none=True)
    return item


class AnthropicMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: Literal["user", "assistant"] | str = DocField(
        en='Message role, normally "user" or "assistant".',
        zh='消息角色，通常为 "user" 或 "assistant"。',
    )
    content: str | list[str | AnthropicContentBlock] = DocField(
        en="Message content as a string or a list of content blocks.",
        zh="消息内容，可以是字符串或内容块列表。",
    )


class AnthropicToolChoice(BaseModel):
    type: Literal["auto", "any", "tool", "none"] = DocField(
        en='Tool choice mode: "auto", "any", "tool", or "none". "any" maps to a required tool call.',
        zh='工具选择模式："auto"、"any"、"tool" 或 "none"。"any" 会映射为强制工具调用。',
    )
    disable_parallel_tool_use: bool | None = DocField(
        False,
        en="Whether to disable parallel tool use.",
        zh="是否禁用并行工具调用。",
    )
    name: str | None = DocField(
        None,
        en='Tool name required when type is "tool".',
        zh='当 type 为 "tool" 时必填的工具名称。',
    )

    @model_validator(mode="after")
    def validate_tool_choice_params(self):
        if self.type == "tool" and not self.name:
            raise ValueError("tool_choice.name must be provided when `type` is 'tool'")
        else:
            return self


class AnthropicMessagesRequest(BaseModel):
    """
    Minimal subset of Anthropic Messages API request, sufficient for official SDK.
    Unknown fields are ignored (extra=allow) to maximize compatibility.
    """

    model_config = ConfigDict(extra="allow")
    model: Optional[str] = DocField(
        None,
        en="Model identifier. Defaults to the loaded model when omitted and supports configured model aliases.",
        zh="模型标识符。省略时默认使用已加载模型，并支持配置的模型别名。",
    )
    messages: list[AnthropicMessage] = DocField(
        en='List of messages with role and content. Roles are normally "user" or "assistant".',
        zh='消息列表，每条消息包含 role 和 content。role 通常为 "user" 或 "assistant"。',
    )
    system: Optional[str | list[str | AnthropicContentBlock]] = DocField(
        None,
        en="System prompt as a string or content blocks.",
        zh="系统提示词，可以是字符串或内容块列表。",
    )
    max_tokens: int = DocField(
        en="Maximum number of tokens to generate.",
        zh="最大生成 token 数。",
    )
    stream: bool = DocField(
        False,
        en="Whether to stream the response using SSE.",
        zh="是否使用 SSE 流式返回响应。",
    )
    temperature: Optional[float] = DocField(
        None,
        en="Sampling temperature. Uses the server default when omitted.",
        zh="采样温度。省略时使用服务端默认值。",
    )
    top_p: Optional[float] = DocField(
        None,
        en="Nucleus sampling threshold. Uses the server default when omitted.",
        zh="核采样阈值。省略时使用服务端默认值。",
    )
    top_k: Optional[int] = DocField(
        None,
        en="Top-k sampling value. Uses the server default when omitted.",
        zh="Top-k 采样值。省略时使用服务端默认值。",
    )
    stop_sequences: Optional[list[str]] = DocField(
        None,
        en="Sequences that stop generation. Applied by post-generation string truncation.",
        zh="停止生成的序列列表。通过生成后字符串截断实现。",
    )
    thinking: Optional[AnthropicThinking] = DocField(
        None,
        en="Extended thinking configuration.",
        zh="扩展思考配置。",
    )
    tools: Optional[list[dict]] = DocField(
        None,
        en="Tool definitions in Anthropic format, or already normalized OpenAI function tool format.",
        zh="Anthropic 格式的工具定义，或已归一化的 OpenAI function tool 格式。",
    )
    tool_choice: Optional[AnthropicToolChoice] = DocField(
        None,
        en="Tool calling behavior.",
        zh="工具调用行为。",
    )
    ttft_timeout_s: Optional[float] = DocField(
        None,
        en="Time-to-first-token timeout in seconds. Requests that wait too long to satisfy their TTFT requirement can be terminated to leave capacity for other requests that may still return in time.",
        zh="首 token 延迟超时时间，单位为秒。若请求等待过久且已无法满足 TTFT 要求，可终止该请求以便为仍可能及时返回的其他请求留出处理能力。",
    )


class AnthropicCompletionRequest(BaseModel):
    """
    Minimal subset of Anthropic Text Completions API (legacy) for code completion.
    Supports optional suffix for fill-in-the-middle when tokenizer provides FIM tokens.
    """

    model_config = ConfigDict(extra="allow")
    model: Optional[str] = DocField(
        None,
        en="Model identifier. Defaults to the loaded model when omitted and supports configured model aliases.",
        zh="模型标识符。省略时默认使用已加载模型，并支持配置的模型别名。",
    )
    prompt: str = DocField(
        en="Text prompt for completion.",
        zh="文本补全的输入提示。",
    )
    suffix: Optional[str] = DocField(
        None,
        en="Optional suffix for fill-in-the-middle completion when the tokenizer supports FIM tokens.",
        zh="用于 fill-in-the-middle 补全的可选后缀，需要分词器支持 FIM token。",
    )
    max_tokens_to_sample: int = DocField(
        en="Maximum number of tokens to generate.",
        zh="最大生成 token 数。",
    )
    stream: bool = DocField(
        False,
        en="Whether to stream the response using SSE.",
        zh="是否使用 SSE 流式返回响应。",
    )
    temperature: Optional[float] = DocField(
        None, en="Sampling temperature.", zh="采样温度。"
    )
    top_p: Optional[float] = DocField(
        None, en="Nucleus sampling threshold.", zh="核采样阈值。"
    )
    top_k: Optional[int] = DocField(
        None, en="Top-k sampling value.", zh="Top-k 采样值。"
    )
    stop_sequences: Optional[list[str]] = DocField(
        None,
        en="Sequences that stop generation. Applied by post-generation string truncation.",
        zh="停止生成的序列列表。通过生成后字符串截断实现。",
    )
    ttft_timeout_s: Optional[float] = DocField(
        None,
        en="Time-to-first-token timeout in seconds. Requests that wait too long to satisfy their TTFT requirement can be terminated to leave capacity for other requests that may still return in time.",
        zh="首 token 延迟超时时间，单位为秒。若请求等待过久且已无法满足 TTFT 要求，可终止该请求以便为仍可能及时返回的其他请求留出处理能力。",
    )


def anthropic_error(status_code: int, error_type: str, message: str):
    return JSONResponse(
        status_code=status_code,
        content={
            "type": "error",
            "error": {
                "type": error_type,
                "message": message,
            },
        },
    )


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _sse_data(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def resolve_requested_model_or_error(requested_model: Optional[str]) -> str:
    return resolve_model_name(requested_model, get_global_args())


def anthropic_content_to_text(content: str | list[str | AnthropicContentBlock]) -> str:
    """
    Convert Anthropic-style content blocks into plain text to be compatible with
    tokenizers/chat templates that only accept string content.
    """
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for item in content:
        item = _content_block_to_dict(item)
        if isinstance(item, str):
            parts.append(item)
            continue
        if not isinstance(item, dict):
            raise ValueError("Invalid content block type")
        t = item.get("type")
        if t == "text":
            parts.append(str(item.get("text", "")))
        elif t == "thinking":
            parts.append(str(item.get("thinking", "")))
        else:
            raise ValueError(f"Unsupported content block type: {t}")
    return "".join(parts)


def apply_stop_sequences_weak(text: str, stop_sequences: Optional[list[str]]):
    """
    Weak stop_sequences support: apply string truncation post-generation.
    Returns (new_text, stop_reason, stop_sequence).
    """
    if not stop_sequences:
        return text, None, None
    earliest_pos = None
    earliest_seq = None
    for seq in stop_sequences:
        if not seq:
            continue
        pos = text.find(seq)
        if pos == -1:
            continue
        if earliest_pos is None or pos < earliest_pos:
            earliest_pos = pos
            earliest_seq = seq
    if earliest_pos is None:
        return text, None, None
    return text[:earliest_pos], "stop_sequence", earliest_seq


def normalize_anthropic_tools(tools: Optional[list[dict]]) -> list[dict]:
    if not tools:
        return []
    normalized: list[dict] = []
    for tool in tools:
        if "function" in tool:
            normalized.append(tool)
            continue
        name = tool.get("name", "")
        if not name:
            raise ValueError("Tool name is required")
        schema = tool.get("input_schema") or tool.get("parameters") or {}
        normalized.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool.get("description", ""),
                    "parameters": schema,
                },
            }
        )
    return normalized


def map_anthropic_tool_choice(
    tool_choice: Optional[AnthropicToolChoice],
) -> ToolConfig:
    if tool_choice is None:
        return ToolConfig("auto")

    t = tool_choice.type
    no_parallel = bool(tool_choice.disable_parallel_tool_use)

    if t in {"none", "auto"}:
        return ToolConfig(t, no_parallel)
    if t == "any":
        return ToolConfig("required", no_parallel)
    if t == "tool":
        return ToolConfig("required", no_parallel, [tool_choice.name])
    return ToolConfig("auto", no_parallel)


def tool_calls_to_anthropic_blocks(tool_calls: list[ChoiceToolCall]) -> list[dict]:
    blocks: list[dict] = []
    for tool_call in tool_calls:
        fn = tool_call.function
        args = fn.arguments or ""
        try:
            input_obj = json.loads(args) if args else {}
        except Exception:
            input_obj = {"_raw": args}
        blocks.append(
            {
                "type": "tool_use",
                "id": tool_call.id,
                "name": fn.name,
                "input": input_obj,
            }
        )
    return blocks


def anthropic_message_to_internal(message: AnthropicMessage) -> list[dict]:
    if isinstance(message.content, str):
        return [{"role": message.role, "content": message.content}]

    results: list[dict] = []
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: list[dict] = []

    def flush_message():
        if not text_parts and not reasoning_parts and not tool_calls:
            return
        msg = {"role": message.role, "content": "".join(text_parts)}
        if reasoning_parts:
            msg["reasoning_content"] = "".join(reasoning_parts)
        if tool_calls:
            msg["tool_calls"] = list(tool_calls)
        results.append(msg)
        text_parts.clear()
        reasoning_parts.clear()
        tool_calls.clear()

    for item in message.content:
        item = _content_block_to_dict(item)
        if isinstance(item, str):
            text_parts.append(item)
            continue
        if not isinstance(item, dict):
            raise ValueError("Invalid content block type")
        t = item.get("type")
        if t == "text":
            text_parts.append(str(item.get("text", "")))
            continue
        if t == "thinking":
            # Thinking blocks of an assistant message are the reasoning that
            # this server returned as thinking blocks. They go to
            # `reasoning_content`, the same field the Chat Completions API
            # uses, so the chat template renders them inside the reasoning
            # delimiters (or drops them for earlier turns) instead of as the
            # answer text.
            if message.role == "assistant":
                reasoning_parts.append(str(item.get("thinking", "")))
            else:
                text_parts.append(str(item.get("thinking", "")))
            continue
        if t == "tool_use":
            name = str(item.get("name", ""))
            if not name:
                raise ValueError("tool_use.name is required")
            input_obj = item.get("input", {})
            arguments = json.dumps(input_obj, ensure_ascii=False)
            tool_calls.append(
                {
                    "id": str(item.get("id") or gen_req_id()),
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            )
            continue
        if t == "tool_result":
            flush_message()
            tool_use_id = item.get("tool_use_id") or item.get("tool_call_id")
            if not tool_use_id:
                raise ValueError("tool_result.tool_use_id is required")
            content = item.get("content", "")
            tool_text = anthropic_content_to_text(content)
            results.append(
                {"role": "tool", "tool_call_id": tool_use_id, "content": tool_text}
            )
            continue
        raise ValueError(f"Unsupported content block type: {t}")

    flush_message()
    return results


def build_tool_use_block(
    tool_call_id: Optional[str], name: str, input_obj: dict
) -> dict:
    return {
        "type": "tool_use",
        "id": tool_call_id,
        "name": name,
        "input": input_obj,
    }


def build_tool_use_delta(index: int, partial_json: str) -> dict:
    return {
        "type": "content_block_delta",
        "index": index,
        "delta": {"type": "input_json_delta", "partial_json": partial_json},
    }


async def collect_reasoning_and_text(async_stream) -> tuple[str, str, str]:
    """Collect the reasoning text, the response text and the tools-channel
    text separately (the tools-channel text is non-empty only for a model
    with separated tool calling)."""
    chunks: list[str] = []
    rchunks: list[str] = []
    tchunks: list[str] = []
    async for data, state, (_top_logprobs, _top_tokens) in async_stream:
        if data:
            if state in REASONING_OUTPUT_STATES:
                rchunks.append(data)
            elif state == OutputState.TOOL:
                tchunks.append(data)
            else:
                chunks.append(data)
    return "".join(rchunks), "".join(chunks), "".join(tchunks)


# Only what differs from both endpoints' defaults ("end_turn" / "stop_sequence").
_STOP_REASON_OVERRIDES: dict[FinishReason, str] = {FinishReason.LENGTH: "max_tokens"}


def _stop_reason(finish_reason: FinishReason, default: str) -> str:
    """Map a reportable reason to ``default`` unless this endpoint overrides it."""
    return _STOP_REASON_OVERRIDES.get(finish_reason, default)


def map_finish_reason_to_stop_reason(
    finish_reason: FinishReason, has_tool_calls: bool = False
) -> str:
    """Anthropic messages: "the model finished on its own" is ``end_turn``.

    The default lives here rather than at the call site so the endpoint's value
    is written once and the tests can pin it.

    A tool call outranks ``end_turn`` even when text precedes it: clients run
    the tools and continue the conversation only on ``tool_use``. A truncated
    response keeps ``max_tokens``, which the client uses to decide whether to
    continue the generation.
    """
    stop_reason = _stop_reason(finish_reason, "end_turn")
    return "tool_use" if has_tool_calls and stop_reason == "end_turn" else stop_reason


def map_finish_reason_to_completion_stop_reason(finish_reason: FinishReason) -> str:
    """The legacy completions API spells the same thing ``stop_sequence``."""
    return _stop_reason(finish_reason, "stop_sequence")


def _sse_error_event(message: str) -> str:
    """Anthropic's error event, for failures discovered after the stream began."""
    return _sse_event(
        "error",
        {"type": "error", "error": {"type": "api_error", "message": message}},
    )


def _token_exists(tokenizer, token: str) -> bool:
    try:
        token_id = tokenizer.convert_tokens_to_ids(token)
    except Exception:
        return False
    if token_id is None:
        return False
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if unk_id is not None and token_id == unk_id:
        return False
    return True


def build_fim_prompt(prefix: str, suffix: str) -> str:
    tokenizer = Backend.tokenizer.model
    token_sets = [
        ("<fim_prefix>", "<fim_suffix>", "<fim_middle>"),
        ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"),
    ]
    for pre, suf, mid in token_sets:
        if (
            _token_exists(tokenizer, pre)
            and _token_exists(tokenizer, suf)
            and _token_exists(tokenizer, mid)
        ):
            return f"{pre}{prefix}{suf}{suffix}{mid}"
    raise ValueError("Tokenizer does not support FIM tokens for suffix completion.")


def _messages_usage(user_req: UserRequest, output_tokens: int) -> dict:
    cached = user_req.async_stream.input_cached_tokens
    usage = {
        "input_tokens": user_req.prompt_len,
        "output_tokens": output_tokens,
    }
    if cached is not None:
        usage["input_tokens"] -= cached
        usage["cache_read_input_tokens"] = cached
    # Prefix-cache writes do not implement Anthropic cache_control/TTL billing.
    # Omit the optional cache_creation_input_tokens rather than inventing it.
    return usage


async def anthropic_stream_from_async_stream(
    *, user_req: UserRequest, response_model: str
):
    """
    Convert Chitu async token stream to Anthropic SSE event stream.
    Exposes thinking via a separate content block when possible.
    """
    async_stream = user_req.async_stream
    msg_id = f"msg_{user_req.request_id}"
    await async_stream.wait_input_cached_tokens()

    yield _sse_event(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": response_model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": _messages_usage(user_req, 0),
            },
        },
    )

    if user_req.tool_call_params:
        parser_cls = get_tool_parser_cls()
        tools = user_req.tool_call_params.tools
        tool_parser = parser_cls(tools)
        stream = parse_stream_by_parser(
            async_stream, tool_parser, request_id=user_req.request_id
        )
    else:
        stream = async_stream
        tool_parser = None

    block_index = -1
    current_block_type: Optional[str] = None  # "thinking" | "text"
    tool_call_buffers: dict[int, dict[str, str | None]] = {}

    def _close_content_block():
        if current_block_type == "thinking":
            yield _sse_event(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": block_index,
                    "delta": {"type": "signature_delta", "signature": ""},
                },
            )
        yield _sse_event(
            "content_block_stop",
            {"type": "content_block_stop", "index": block_index},
        )

    async def _emit_text_delta(text: str, is_thinking: bool):
        nonlocal block_index, current_block_type
        new_type = "thinking" if is_thinking else "text"
        if current_block_type is None:
            block_index = 0
            current_block_type = new_type
            content_block = (
                {"type": "thinking", "thinking": "", "signature": ""}
                if current_block_type == "thinking"
                else {"type": "text", "text": ""}
            )
            yield _sse_event(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": block_index,
                    "content_block": content_block,
                },
            )
        elif new_type != current_block_type:
            for event in _close_content_block():
                yield event
            block_index += 1
            current_block_type = new_type
            content_block = (
                {"type": "thinking", "thinking": "", "signature": ""}
                if current_block_type == "thinking"
                else {"type": "text", "text": ""}
            )
            yield _sse_event(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": block_index,
                    "content_block": content_block,
                },
            )

        delta = (
            {"type": "thinking_delta", "thinking": text}
            if current_block_type == "thinking"
            else {"type": "text_delta", "text": text}
        )
        yield _sse_event(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": block_index,
                "delta": delta,
            },
        )

    if tool_parser:
        async for data, _state, _extra in stream:
            if not data:
                continue
            if data.reasoning_content:
                async for event in _emit_text_delta(data.reasoning_content, True):
                    yield event
            if data.content:
                async for event in _emit_text_delta(data.content, False):
                    yield event
            if data.tool_calls:
                for tool_call in data.tool_calls:
                    buf = tool_call_buffers.setdefault(
                        tool_call.index,
                        {"id": tool_call.id, "name": "", "arguments": ""},
                    )
                    if tool_call.id:
                        buf["id"] = tool_call.id
                    if tool_call.function.name:
                        buf["name"] += tool_call.function.name
                    if tool_call.function.arguments:
                        buf["arguments"] += tool_call.function.arguments
    else:
        async for data, state, (_top_logprobs, _top_tokens) in stream:
            if not data:
                continue
            if state == OutputState.TOOL:
                warn_unparsed_tool_channel_text(data, request_id=user_req.request_id)
            async for event in _emit_text_delta(data, state in REASONING_OUTPUT_STATES):
                yield event

    if current_block_type is not None:
        for event in _close_content_block():
            yield event

    if tool_call_buffers:
        next_index = block_index + 1
        for tool_index in sorted(tool_call_buffers):
            buf = tool_call_buffers[tool_index]
            args = buf.get("arguments") or ""
            try:
                input_obj = json.loads(args) if args else {}
            except Exception:
                input_obj = {"_raw": args}
            content_block = build_tool_use_block(
                buf.get("id"), buf.get("name") or "", input_obj
            )
            yield _sse_event(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": next_index,
                    "content_block": content_block,
                },
            )
            if args:
                yield _sse_event(
                    "content_block_delta",
                    build_tool_use_delta(next_index, args),
                )
            yield _sse_event(
                "content_block_stop",
                {"type": "content_block_stop", "index": next_index},
            )
            next_index += 1
            block_index = next_index - 1

    try:
        stop_reason = map_finish_reason_to_stop_reason(
            require_reportable(user_req), bool(tool_call_buffers)
        )
    except RuntimeError as exc:
        yield _sse_error_event(str(exc))
        return
    yield _sse_event(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": stop_reason,
                "stop_sequence": None,
            },
            "usage": _messages_usage(user_req, async_stream.tokens_len),
        },
    )
    yield _sse_event("message_stop", {"type": "message_stop"})


async def anthropic_completion_stream_from_async_stream(
    *, req: UserRequest, response_model: str
):
    async_stream = req.async_stream
    async for data, _top_logprobs, _top_tokens in async_stream:
        if not data:
            continue
        yield _sse_data(
            {
                "type": "completion",
                "completion": data,
                "stop_reason": None,
                "stop_sequence": None,
                "model": response_model,
            }
        )

    try:
        stop_reason = map_finish_reason_to_completion_stop_reason(
            require_reportable(req)
        )
    except RuntimeError as exc:
        yield _sse_error_event(str(exc))
        return
    yield _sse_data(
        {
            "type": "completion",
            "completion": "",
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "model": response_model,
        }
    )


async def prepare_messages(
    request: AnthropicMessagesRequest, priority: int, request_id: str
) -> JSONResponse | PreparedRequest:
    """Prepare an Anthropic Messages request with its scheduling priority and engine ID.

    Return a protocol validation error or the request and its response callbacks.
    """
    arrival_ts = time.monotonic()
    try:
        tools = normalize_anthropic_tools(request.tools)
        tool_config = map_anthropic_tool_choice(request.tool_choice)
    except ValueError as e:
        return anthropic_error(400, "invalid_request_error", str(e))

    try:
        response_model = resolve_requested_model_or_error(request.model)
    except ValueError as e:
        return anthropic_error(404, "not_found_error", str(e))

    args = get_global_args()

    try:
        internal_messages: list[dict] = []
        if request.system is not None:
            internal_messages.append(
                {
                    "role": "system",
                    "content": anthropic_content_to_text(request.system),
                }
            )
        for m in request.messages:
            internal_messages.extend(anthropic_message_to_internal(m))
    except ValueError as e:
        return anthropic_error(400, "invalid_request_error", str(e))

    max_new_tokens = (
        request.max_tokens
        if request.max_tokens is not None
        else args.serve.default_max_new_tokens
    )
    temperature = request.temperature if request.temperature is not None else 0.8
    top_p = request.top_p if request.top_p is not None else 0.9
    top_k = request.top_k if request.top_k is not None else 50
    frequency_penalty = 0.0

    enable_thinking = bool(
        request.thinking is not None
        and (request.thinking.type in ["enabled", "adaptive"])
    )
    chat_template_kwargs = build_chat_template_kwargs(enable_thinking)

    req_params = RequestParams(
        messages=internal_messages,
        request_id=request_id,
        logprobs=False,
        top_logprobs=None,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        frequency_penalty=frequency_penalty,
        chat_template_kwargs=chat_template_kwargs,
        tools=tools,
        tool_config=tool_config,
        enable_thinking=enable_thinking,
        save_trace_dir=args.debug.save_trace_dir,
        priority=priority,
        ttft_timeout_s=request.ttft_timeout_s,
    )
    try:
        user_req = UserRequest.from_request_params(req_params)
    except (PromptTooLongError, InvalidToolCallArgumentsError) as e:
        return anthropic_error(400, "invalid_request_error", str(e))

    user_req.router_arrival_ts = arrival_ts
    return PreparedRequest(
        user_request=user_req,
        stream_events=partial(
            anthropic_stream_from_async_stream,
            user_req=user_req,
            response_model=response_model,
        ),
        collect_response_body=partial(
            _collect_messages_body, user_req, response_model, request.stop_sequences
        ),
    )


async def _collect_messages_body(
    user_req: UserRequest, response_model: str, stop_sequences: list[str] | None
) -> dict[str, Any]:
    """Collect engine output using the requested stop sequences and encode the messages body."""
    reasoning_text, response_text, tool_text = await collect_reasoning_and_text(
        user_req.async_stream
    )
    output_text, stop_reason_override, stop_sequence = apply_stop_sequences_weak(
        response_text, stop_sequences
    )
    tool_calls = []

    if user_req.tool_call_params:
        parser_cls = get_tool_parser_cls()
        parser = parser_cls(user_req.tool_call_params.tools)
        if user_req.async_stream.output_parser.params.separated_tool_calling:
            tool_content, tool_calls = safe_parse_string(parser, tool_text)
            if tool_content:
                warn_plain_tool_channel_text(
                    tool_content, request_id=user_req.request_id
                )
            output_text += tool_content
        else:
            output_text, tool_calls = safe_parse_string(parser, output_text)
    elif tool_text:
        warn_unparsed_tool_channel_text(tool_text, request_id=user_req.request_id)
        output_text += tool_text

    stop_reason = stop_reason_override or map_finish_reason_to_stop_reason(
        require_reportable(user_req), bool(tool_calls)
    )

    content_blocks: list[dict] = []
    if reasoning_text:
        content_blocks.append(
            {"type": "thinking", "thinking": reasoning_text, "signature": ""}
        )
    if output_text:
        content_blocks.append({"type": "text", "text": output_text})
    if tool_calls:
        content_blocks.extend(tool_calls_to_anthropic_blocks(tool_calls))
    return {
        "id": f"msg_{user_req.request_id}",
        "type": "message",
        "role": "assistant",
        "model": response_model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": stop_sequence,
        "usage": _messages_usage(user_req, user_req.async_stream.tokens_len),
    }


async def collect_text(async_stream) -> str:
    """Join every chunk's text — the raw continuation, no state-based split
    (the raw-output stream carries plain text only)."""
    chunks: list[str] = []
    async for data, _state, (_top_logprobs, _top_tokens) in async_stream:
        if data:
            chunks.append(data)
    return "".join(chunks)


async def prepare_completion(
    request: AnthropicCompletionRequest, priority: int, request_id: str
) -> JSONResponse | PreparedRequest:
    """Prepare a legacy Anthropic completion request with its scheduling priority and engine ID.

    Return a protocol validation error or the request and its response callbacks.
    """
    arrival_ts = time.monotonic()
    try:
        response_model = resolve_requested_model_or_error(request.model)
    except ValueError as e:
        return anthropic_error(404, "not_found_error", str(e))

    args = get_global_args()
    prompt_text = request.prompt or ""
    if request.suffix:
        try:
            prompt_text = build_fim_prompt(prompt_text, request.suffix)
        except ValueError as e:
            return anthropic_error(400, "invalid_request_error", str(e))

    # The same raw-prompt construction as /v1/completions
    # (``UserRequest.from_prompt_text``): the client's text is sent as-is
    # (bos=False, eos=False, no chat template), and the OUTPUT is the raw
    # continuation — not parsed by the model's structural delimiters.
    try:
        user_req = UserRequest.from_prompt_text(
            prompt_text,
            request_id,
            max_new_tokens=(
                request.max_tokens_to_sample
                if request.max_tokens_to_sample is not None
                else args.serve.default_max_new_tokens
            ),
            top_p=request.top_p if request.top_p is not None else 0.9,
            top_k=request.top_k if request.top_k is not None else 50,
            temperature=request.temperature if request.temperature is not None else 0.8,
            stop_with_eos=True,
            priority=priority,
            save_trace_dir=args.debug.save_trace_dir,
            ttft_timeout_s=request.ttft_timeout_s,
        )
    except PromptTooLongError as e:
        return anthropic_error(400, "invalid_request_error", str(e))
    except Exception as e:
        return anthropic_error(400, "invalid_request_error", f"Tokenize error: {e}")

    user_req.router_arrival_ts = arrival_ts
    return PreparedRequest(
        user_request=user_req,
        stream_events=partial(
            anthropic_completion_stream_from_async_stream,
            req=user_req,
            response_model=response_model,
        ),
        collect_response_body=partial(
            _collect_completion_body, user_req, response_model, request.stop_sequences
        ),
    )


async def _collect_completion_body(
    user_req: UserRequest, response_model: str, stop_sequences: list[str] | None
) -> dict[str, Any]:
    """Collect engine output using the requested stop sequences and encode the completion body."""
    output_text = await collect_text(user_req.async_stream)
    output_text, stop_reason_override, stop_sequence = apply_stop_sequences_weak(
        output_text, stop_sequences
    )
    stop_reason = stop_reason_override or map_finish_reason_to_completion_stop_reason(
        require_reportable(user_req)
    )
    return {
        "type": "completion",
        "completion": output_text,
        "stop_reason": stop_reason,
        "stop_sequence": stop_sequence,
        "model": response_model,
    }
