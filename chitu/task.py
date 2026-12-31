# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

import json
import os
import time
import functools
from collections import deque
from dataclasses import dataclass, field, asdict, fields
from datetime import datetime
from enum import Enum
from logging import getLogger
from typing import Any, ClassVar, Deque, Optional, Union
from functools import cached_property
import random
import threading

import torch

from chitu.finish_reason import FinishReason
from chitu.models.registry import ModelType
from chitu.async_stream import AsyncDataStream
from chitu.backend import Backend
from chitu.global_vars import (
    get_slot_handle,
    get_global_args,
    is_classic_pd_disagg,
    is_pd_prefill_only,
    get_instance_id,
)
from chitu.mm_identity import build_mm_cache_identity
from chitu.task_type import TaskType
from chitu.tool_call import (
    ToolCallParams,
    ToolConfig,
    ResponseFormatParams,
    adjust_message_for_tool_calls,
    build_grammar,
)
from chitu.tokenizer import pin_assistant_reasoning_content
from chitu.trace import Trace, TraceLevel
from chitu.utils import dataclass_to_dict, dataclass_from_dict, max_alloc_seq_len
from chitu.output_parser import (
    update_chat_template_kwargs_reasoning,
)
from chitu.sampling.utils import submit_grammar_compile

logger = getLogger(__name__)


class PromptTooLongError(ValueError):
    """Raised when a prompt is too long for an inference request."""


class TaskStatus(Enum):
    Stopped = -1
    AvailableForSchedule = 0
    Waiting = 1
    PDPrefillIncoming = 2
    PDDecodeIncoming = 3
    PDDecodePrealloc = 4


@dataclass
class SampleParams:
    temperature: float
    top_p: float
    top_k: int
    frequency_penalty: float

    def __post_init__(self):
        if self.temperature == 0:
            # Canonical greedy encoding: neutral temperature (logits / 0 is
            # undefined) plus top_k == 1, i.e. argmax.
            self.temperature = 1
            self.top_k = 1
        else:
            max_top_k = max(int(get_global_args().infer.max_top_k_samples), 1)
            self.top_k = (
                max_top_k if self.top_k < 0 else max(1, min(self.top_k, max_top_k))
            )

    @property
    def is_greedy(self) -> bool:
        """True iff decoding this request is deterministic argmax.

        Greedy is ``temperature == 0`` or ``top_k == 1``. Both temperature
        zero and top-k zero are normalized to ``top_k == 1``.
        """
        return self.temperature == 0 or self.top_k == 1

    def resolved_top_k(self, vocab_size: int) -> int:
        """``top_k`` as a concrete candidate count in ``[1, vocab_size]``.

        Values past the vocabulary are limited to ``vocab_size``.
        """
        return min(self.top_k, vocab_size)


@dataclass
class RequestParams:
    messages: list
    request_id: str
    logprobs: bool = False
    top_logprobs: int | None = None
    max_new_tokens: int = 128
    top_p: float = 0.9
    top_k: int = 50
    temperature: float = 0.8
    frequency_penalty: float = 0.0
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    enable_thinking: bool = True
    tools: list[dict] = field(default_factory=list)
    tool_config: ToolConfig = field(default_factory=ToolConfig)
    response_format: dict | None = None
    save_trace_dir: str | None = None
    priority: int = 1
    stop_with_eos: bool = True
    ttft_timeout_s: Optional[float] = None

    def create_trace_data(self):
        return {
            "id": self.request_id,
            "message": self.messages,
            "sample_params": {
                "temperature": self.temperature,
                "top_p": self.top_p,
                "top_k": self.top_k,
                "frequency_penalty": self.frequency_penalty,
            },
            "chat_template_kwargs": self.chat_template_kwargs,
            "tools": self.tools,
            "max_new_tokens": self.max_new_tokens,
        }


@dataclass
class UserRequest:
    """Incoming inference request with full lifecycle state.

    A UserRequest encapsulates the server-side state needed to process one
    conversation turn: prompt tokens, sampling parameters, tool-call
    configuration, and streaming output buffer (``AsyncDataStream``).

    Lifecycle:
    1. Created from a client request via ``from_request_params`` (parse, tokenize,
       apply chat template, and store tool-call configuration when enabled).
    2. Wrapped in a ``Task`` for scheduling.
    3. Receives generated tokens via ``add_tokens()``, which pushes into the
       async stream for delivery to the client.
    4. ``stop_stream()`` marks the request complete and optionally writes
       a trace file.
    """

    # ============ Serialization fields ==============

    request_id: str
    enable_thinking: bool
    logprobs: bool
    top_logprobs: int | None
    save_trace_dir: str | None
    priority: int
    stop_with_eos: bool

    sample_params: SampleParams
    tool_call_params: ToolCallParams | None
    prompt_tokens: list[int]
    pixel_values: Any | None
    grid_thw: Any | None
    prompt_len: int
    max_new_tokens: int
    mm_fingerprint: Optional[str] = None
    mm_hashes: tuple[str, ...] = field(default_factory=tuple)
    mm_token_spans: tuple[tuple[int, int], ...] = field(default_factory=tuple)
    mm_placeholder_token_ids: tuple[int, ...] = field(default_factory=tuple)
    prefix_cache_shareable: bool = True
    response_format_params: ResponseFormatParams | None = None
    generated_tokens: list[int] = field(default_factory=list)
    ttft_deadline_ts: Optional[float] = None
    # Raw continuation (the text-completion APIs): the output is NOT parsed
    # by the model's structural delimiters — every generated token is plain
    # text and the markers surface verbatim.
    raw_output: bool = False

    # ============ Serialization fields end ==========

    def __post_init__(self):
        # response related
        self.output = ""
        self.async_stream = AsyncDataStream(self.enable_thinking, self.raw_output)
        self.finish_reason: FinishReason = FinishReason.UNKNOWN
        self.num_output_tokens = 0
        # Cache hits in the current prefill attempt; reset on eviction before
        # first output and freeze once output begins.
        self.num_hit_tokens: Optional[int] = 0

        # test information related
        self._test_flag = False
        self._test_topk_logits = []
        self._test_topk_tokens = []
        self._test_tokens = []
        self._test_standard_tokens = None
        self._test_standard_it = 0

        self.trace_data: Trace = Trace(
            self.request_id,
            trace_level=TraceLevel.DEBUG if self.save_trace_dir else TraceLevel.NOTRACE,
        )
        self.trace_data.info(
            {
                "id": self.request_id,
                "sample_params": {
                    "temperature": self.sample_params.temperature,
                    "top_p": self.sample_params.top_p,
                    "top_k": self.sample_params.top_k,
                    "frequency_penalty": self.sample_params.frequency_penalty,
                },
                "tools": self.tool_call_params and self.tool_call_params.tools,
                "max_new_tokens": self.max_new_tokens,
            },
            "Request Initialize",
        )

        # performance metrics
        self.timestamp: str = datetime.now().strftime("%H:%M:%S:%f")
        self.start_time: float = time.monotonic()
        # Monotonic timestamp of the HTTP handler entry for this request. It is
        # the anchor for every Router-side stage histogram; unlike
        # ``start_time`` (set when this object is constructed, i.e. *after*
        # tokenization) it also covers the tokenizer, which is the dominant
        # Router cost for long prompts. The HTTP layer overwrites it; the
        # default keeps non-HTTP callers (offline, tests) working.
        self.router_arrival_ts: float = self.start_time
        self.prefill_end_time: float = 0
        self.completion_time: float = 0
        # Only the HTTP-facing request records latency. Serialized worker copies
        # and warmup requests leave this disabled.
        self.collect_latency_metrics = False
        self.first_output_time: float | None = None
        self.last_output_time: float | None = None
        self.ttft_timeout_s: Optional[float] = None

    @staticmethod
    def _chat_template_state(params: RequestParams):
        """Resolve the template and output constraints for both build paths."""
        chat_template_kwargs = params.chat_template_kwargs.copy()
        update_chat_template_kwargs_reasoning(
            chat_template_kwargs, params.enable_thinking
        )
        response_format_params = ResponseFormatParams.from_dict(params.response_format)
        if response_format_params is not None:
            # The API layer's flat dict does not carry enable_thinking; the
            # grammar's reasoning wrapper must follow the request's setting.
            response_format_params.enable_thinking = params.enable_thinking
            if params.tools and params.tool_config.choice != "none":
                # response_fomat and tools cannot be combined. Already checked
                # in HTTP API layer. Raise here again as defense.
                raise ValueError(
                    "response_format cannot be combined with tools: only one "
                    "output constraint can be enforced per request"
                )
            else:
                tool_call_params = None
        elif params.tools and params.tool_config.choice != "none":
            chat_template_kwargs["tools"] = params.tools
            tool_call_params = ToolCallParams(
                tools=params.tools,
                config=params.tool_config,
                enable_thinking=params.enable_thinking,
            )
        else:
            tool_call_params = None
        return chat_template_kwargs, tool_call_params, response_format_params

    @staticmethod
    def encode_request_params(params: RequestParams):
        """Tokenize without constructing the event-loop-owned UserRequest."""
        chat_template_kwargs, _, _ = UserRequest._chat_template_state(params)
        messages = adjust_message_for_tool_calls(params.messages)
        messages = pin_assistant_reasoning_content(messages)
        encoded = Backend.formatter.encode_dialog_prompt(
            messages, chat_template_kwargs=chat_template_kwargs
        )
        if isinstance(encoded, tuple):
            return encoded
        return encoded, None, None

    @staticmethod
    def from_request_params(
        params: RequestParams, max_prompt_len: int | None = None, encoded=None
    ):
        sample_params = SampleParams(
            temperature=params.temperature,
            top_p=params.top_p,
            top_k=params.top_k,
            frequency_penalty=params.frequency_penalty,
        )
        _, tool_call_params, response_format_params = UserRequest._chat_template_state(
            params
        )
        if encoded is None:
            encoded = UserRequest.encode_request_params(params)
        prompt_tokens, pixel_values, grid_thw = encoded
        prompt_len = len(prompt_tokens)
        truncated = False
        if max_prompt_len is not None and prompt_len > max_prompt_len:
            prompt_tokens = prompt_tokens[:max_prompt_len]
            prompt_len = max_prompt_len
            truncated = True

        (
            mm_fingerprint,
            mm_hashes,
            mm_token_spans,
            mm_placeholder_token_ids,
            prefix_cache_shareable,
        ) = build_mm_cache_identity(
            prompt_tokens,
            pixel_values,
            grid_thw,
            truncated=truncated,
        )

        max_new_tokens = UserRequest.cap_max_new_tokens(
            params.max_new_tokens, prompt_len
        )

        req = UserRequest(
            request_id=params.request_id,
            enable_thinking=params.enable_thinking,
            logprobs=params.logprobs,
            top_logprobs=params.top_logprobs,
            save_trace_dir=params.save_trace_dir,
            priority=params.priority,
            stop_with_eos=params.stop_with_eos,
            sample_params=sample_params,
            tool_call_params=tool_call_params,
            prompt_tokens=prompt_tokens,
            pixel_values=pixel_values,
            grid_thw=grid_thw,
            mm_fingerprint=mm_fingerprint,
            mm_hashes=mm_hashes,
            mm_token_spans=mm_token_spans,
            mm_placeholder_token_ids=mm_placeholder_token_ids,
            prefix_cache_shareable=prefix_cache_shareable,
            prompt_len=prompt_len,
            max_new_tokens=max_new_tokens,
            response_format_params=response_format_params,
        )
        req.ttft_timeout_s = params.ttft_timeout_s
        return req

    @staticmethod
    def cap_max_new_tokens(max_new_tokens: int, prompt_len: int) -> int:
        max_seq_len = get_global_args().infer.max_seq_len
        if prompt_len >= max_seq_len:
            raise PromptTooLongError(
                f"prompt length({prompt_len}) cannot be greater than max_seq_len({max_seq_len})"
            )
        max_new_tokens = min(max_new_tokens, max_seq_len - prompt_len)
        return max_new_tokens

    @staticmethod
    def encode_prompt_text(prompt: Union[str, list[int]]) -> list[int]:
        """Tokenize a raw completion prompt without adding special tokens."""
        if isinstance(prompt, list):
            return list(prompt)
        return Backend.tokenizer.encode(prompt, bos=False, eos=False)

    @staticmethod
    def from_prompt_text(
        prompt: Union[str, list[int]],
        request_id: str,
        *,
        max_new_tokens: int = 128,
        top_p: float = 0.9,
        top_k: int = 50,
        temperature: float = 0.8,
        frequency_penalty: float = 0.0,
        logprobs: bool = False,
        top_logprobs: Optional[int] = None,
        stop_with_eos: bool = True,
        priority: int = 1,
        save_trace_dir: Optional[str] = None,
        ttft_timeout_s: Optional[float] = None,
        encoded: Optional[list[int]] = None,
    ):
        """Build a UserRequest from a raw prompt, bypassing the chat template.
        Unlike ``from_request_params``, this does NOT call ``encode_dialog_prompt``
        / ``apply_chat_template``. The prompt is tokenized directly (no special
        tokens, no role markers, no assistant suffix), so the model receives
        exactly the content tokens the client sent. This is the /v1/completions
        (text completion) semantics, suitable for raw throughput benchmarking
        where you want prompt length to be exactly what you sent.

        The OUTPUT is raw too (``raw_output``): no chat structure is assumed,
        so the generated text is not parsed by the model's delimiters — the
        reasoning markers and channel markers surface verbatim.

        ``prompt`` may be a string (re-tokenized server-side) or a list of token
        ids (used verbatim, giving exact length control with no decode/encode
        round-trip drift).
        """
        prompt_tokens = (
            encoded if encoded is not None else UserRequest.encode_prompt_text(prompt)
        )
        prompt_len = len(prompt_tokens)

        max_new_tokens = UserRequest.cap_max_new_tokens(max_new_tokens, prompt_len)
        sample_params = SampleParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            frequency_penalty=frequency_penalty,
        )

        req = UserRequest(
            request_id=request_id,
            enable_thinking=False,
            logprobs=logprobs,
            top_logprobs=top_logprobs,
            save_trace_dir=save_trace_dir,
            priority=priority,
            stop_with_eos=stop_with_eos,
            sample_params=sample_params,
            tool_call_params=None,
            prompt_tokens=prompt_tokens,
            pixel_values=None,
            grid_thw=None,
            prompt_len=prompt_len,
            max_new_tokens=max_new_tokens,
            raw_output=True,
        )
        req.ttft_timeout_s = ttft_timeout_s
        return req

    @staticmethod
    def create(messages: list, request_id: str, max_prompt_len=None, **kwargs):
        """simple creation with compatibility"""
        params = RequestParams(messages, request_id, **kwargs)
        return UserRequest.from_request_params(params, max_prompt_len=max_prompt_len)

    @staticmethod
    def create_mock(
        input_len: int,
        request_id: str,
        logprobs=False,
        top_logprobs=None,
        max_new_tokens=50,
        top_p=0.9,
        top_k=50,
        temperature=0.8,
        frequency_penalty=0.0,
        enable_thinking: bool = True,
        random_tokens: bool = False,
    ):
        if random_tokens:
            args = get_global_args()
            vocab_size = args.models.vocab_size
            prompt_tokens = random.choices(range(vocab_size), k=input_len)
        else:
            prompt_tokens = [1] * input_len

        sample_params = SampleParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            frequency_penalty=frequency_penalty,
        )

        return UserRequest(
            request_id=request_id,
            enable_thinking=enable_thinking,
            logprobs=logprobs,
            top_logprobs=top_logprobs,
            save_trace_dir=None,
            priority=1,
            stop_with_eos=False,
            sample_params=sample_params,
            tool_call_params=None,
            prompt_tokens=prompt_tokens,
            pixel_values=None,
            grid_thw=None,
            prompt_len=input_len,
            max_new_tokens=max_new_tokens,
        )

    @staticmethod
    def from_dict(data: dict) -> "UserRequest":
        data = dict(data)
        visual_keys = ("pixel_values", "grid_thw")
        if any(isinstance(data.get(key), dict) for key in visual_keys):
            from chitu.metadata_serializer import (
                TENSOR_MSGPACK_MARKER,
                _tensor_from_msg,
            )

            for key in visual_keys:
                value = data.get(key)
                if isinstance(value, dict) and value.get(TENSOR_MSGPACK_MARKER):
                    data[key] = _tensor_from_msg(value)
        return dataclass_from_dict(data, UserRequest)

    def to_dict(self) -> dict:
        return dataclass_to_dict(self)

    def ttft_expired(self, now: Optional[float] = None) -> bool:
        return (
            self.ttft_deadline_ts is not None
            and (time.time() if now is None else now) >= self.ttft_deadline_ts
        )

    def save_trace_data(self):
        prefill_duration = self.prefill_end_time - self.start_time
        all_duration = self.completion_time - self.start_time
        tps = self.async_stream.tokens_len / all_duration

        self.trace_data.info(
            {
                "input_length": self.prompt_len,
                "timestamp": self.timestamp,
                "output_length": self.async_stream.tokens_len,
                "prefill_duration": round(prefill_duration, 6),
                "all_duration": round(all_duration, 6),
                "tps": round(tps, 6),
            },
            "Request Stopped",
        )
        if get_instance_id() < 0:
            # Router save trace result
            self.trace_data.sort(key="time")
            trace_data = self.trace_data.dump()
            trace_str = json.dumps(trace_data)

            os.makedirs(self.save_trace_dir, exist_ok=True)
            path = f"{self.save_trace_dir}/trace_{datetime.now().strftime('%Y_%m_%d')}.jsonl"
            with open(path, "a") as file:
                file.write(trace_str + "\n")

    @property
    def finished(self):
        return self.async_stream.stop_signal

    def set_finish_reason(self, reason: FinishReason) -> None:
        """Record why this request ended; the first real reason wins.

        ``UNKNOWN`` is only the "nobody said" placeholder, so the first real
        reason replaces it. After that a later writer is ignored: an abort that
        arrives after ``max_new_tokens`` cut the sequence must not relabel
        ``length`` as ``aborted``.
        """
        if self.finish_reason is FinishReason.UNKNOWN:
            self.finish_reason = reason
        elif self.finish_reason != reason:
            logger.warning(
                "request %s already has finish_reason=%r, ignoring %r",
                self.request_id,
                self.finish_reason,
                reason,
            )

    def stop_stream(self, reason: FinishReason, error: Optional[str] = None):
        """End the request's stream, recording why."""
        if self.finished:
            return
        self.set_finish_reason(reason)
        self.output = repr("".join(self.async_stream.seqs))
        self.completion_time = time.monotonic()
        if (
            self.collect_latency_metrics
            and self.finish_reason.is_reportable()
            and error is None
        ):
            from chitu.metrics.prometheus_collector import (
                observe_e2e_duration,
                observe_tpot,
            )

            observe_e2e_duration(self.completion_time - self.router_arrival_ts)
            if self.first_output_time is not None and self.async_stream.tokens_len > 1:
                assert self.last_output_time is not None
                observe_tpot(
                    (self.last_output_time - self.first_output_time)
                    / (self.async_stream.tokens_len - 1)
                )
        if self.save_trace_dir:
            self.save_trace_data()
        if self.num_hit_tokens is not None:
            self.async_stream.set_input_cached_tokens(self.num_hit_tokens)
        self.async_stream.send_stop_signal(error=error)

    def record_prompt_cache_hit(self, start: int, end: int):
        if self.async_stream.input_cached_tokens is not None:
            return
        end = min(end, self.prompt_len)
        if start >= end:
            return
        if self.num_hit_tokens is not None:
            self.num_hit_tokens += end - start

    def add_tokens(
        self,
        tokens: list[int],
        top_logprobs=None,
        top_token_idx=None,
        *,
        notify_server: bool = True,
    ):
        if self.finished or not tokens:
            return
        # All tokens in this batch arrive together, before stream parsing.
        arrival = time.monotonic() if self.collect_latency_metrics else None
        previous_tokens = self.async_stream.tokens_len if arrival is not None else 0
        if self.num_hit_tokens is not None:
            self.async_stream.set_input_cached_tokens(self.num_hit_tokens)

        # Speculative decoding can accept more tokens than the remaining budget.
        # Count EOS in the generated sequence but exclude it from the stream.
        for i, token in enumerate(tokens):
            if self.num_output_tokens >= self.max_new_tokens:
                tokens = tokens[:i]
                break
            self.generated_tokens.append(token)
            self.num_output_tokens += 1
            if self.stop_with_eos and token in Backend.tokenizer.stop_tokens:
                tokens = tokens[:i]
                break

        if tokens:
            logger.debug("Request %s delivers tokens %s", self.request_id, tokens)
            self.async_stream.add_tokens(
                tokens, top_logprobs, top_token_idx, notify_server=notify_server
            )
        if arrival is not None and self.async_stream.tokens_len > previous_tokens:
            from chitu.metrics.prometheus_collector import (
                observe_inter_token_intervals,
                observe_ttft,
            )

            observe_inter_token_intervals(
                (
                    arrival - self.last_output_time
                    if self.last_output_time is not None
                    else None
                ),
                self.async_stream.tokens_len - previous_tokens,
            )
            self.last_output_time = arrival
            if self.first_output_time is None:
                self.first_output_time = arrival
                observe_ttft(arrival - self.router_arrival_ts)

    def notify_server_data_added_from_server_thread(self):
        self.async_stream.notify_server_from_server_thread()

    def notify_server_data_added_threadsafe(self):
        self.async_stream.notify_server_threadsafe()

    def _test_add_logit(self, logit: torch.Tensor):
        # Only use top100 logits to compare in single_req_compare to save disk footprint.
        topk_logits, topk_tokens = torch.topk(logit, k=100, dim=-1)
        self._test_topk_logits.append(topk_logits)
        self._test_topk_tokens.append(topk_tokens)

    def _test_add_token(self, tokens: list[int]):
        self._test_tokens.extend(tokens)


class Task:
    """A schedulable unit of inference work — one request going through prefill -> decode.

    Tasks are the bridge between the scheduler and the executor.  They carry all
    the metadata the scheduler needs for admission decisions (prefix cache
    locality, DP rank assignment, KV cache block allocation) and all the state
    the executor needs to run the forward pass (token buffers, chunk boundaries,
    MTP acceptance indices).

    Lifecycle:
    - Created in ``TaskType.Prefill`` state.
    - After all prompt tokens have been consumed by ``consume_req_tokens()``,
      transitions to ``TaskType.Decode``.
    - Stopped when request stop conditions are met or the scheduler evicts it.
    """

    def __init__(
        self,
        task_id: str,
        req: Optional[UserRequest],
        sample_params: SampleParams = None,
        prefix_tokens=None,
        prompt_len=None,
        tool_call_params: ToolCallParams | None = None,
        response_format_params: ResponseFormatParams | None = None,
        priority: int = 1,
        stop_with_eos: bool = True,
        block_length: int = 32,
        initial_output_tokens: list[int] | None = None,
    ):
        from chitu.distributed.pd_disaggregation.pd_scheduler import PDSchedulerInfo

        logger.debug(f"Create Task {task_id} with priority {priority}")

        # Task meta
        self.task_id = task_id
        self.task_type = TaskType.Prefill  # New Task object is always a prefill task
        self.stop_with_eos = stop_with_eos
        self.sample_params = (
            sample_params if sample_params is not None else req.sample_params
        )
        self.dp_rank: Optional[int] = None  # The actual dp rank of the task
        self.preferred_dp_rank: Optional[int] = (
            None  # Preferred rank from prefix-cache locality and DP load.
        )
        self.prefix_tokens = (
            prefix_tokens
            if prefix_tokens is not None
            else (req.prompt_tokens + req.generated_tokens if req is not None else [])
        )
        self.prompt_len = (
            prompt_len if prompt_len is not None else len(self.prefix_tokens)
        )
        # Eviction folds prior output into the new prefill. Snapshot it for
        # sampling-state replay, separately from subsequently generated tokens.
        self.initial_output_tokens = (
            self.prefix_tokens[len(req.prompt_tokens) : self.prompt_len]
            if req is not None
            else list(initial_output_tokens or [])
        )
        self.mtp_accept_index: int = -1
        """ last mtp accept index, equals to (number of last accept token) - 1, -1 means last round is not mtp decode """

        # Decode worker 可能只携带 prompt_len 而不携带 prefix_tokens，
        # 需要用 base_len 还原真实 prefix 长度。
        # 计算 prefix_token_len 会同时考虑到 prefix_tokens 和 prefix_token_base_len，
        # 当 prefix_tokens 不为空时，设置 prefix_tokens_base_len 为 0，避免重复计算
        self._prefix_tokens_base_len = (
            self.prompt_len if (self.prefix_tokens == [] and self.prompt_len) else 0
        )

        ## for DLLM task
        self.decoding_start = 0
        # DLLM decode: payload is the full block (not single token). Set when transitioning prefill->decode.
        self.next_block: Optional[list[int]] = None
        self.block_length = block_length

        # Request
        self.req = req
        # Multimodal MRoPE offset computed by Prefill and forwarded to Decode.
        # Kept on Task as well as req because DP/TP worker ranks reconstruct
        # Tasks from metadata without a full UserRequest.
        self.mm_rope_delta: int | None = (
            getattr(req, "mm_rope_delta", None) if req is not None else None
        )

        # Grammar. The grammar is defined entirely by grammar_params (a
        # ToolCallParams for tool calls, a ResponseFormatParams for
        # response_format requests, or None when unconstrained). We ship these
        # tiny params across PP/PD boundaries and compile locally only on the rank
        # that samples. The compile itself is a cached background Future (grammar_future),
        # submitted by submit_grammar() ahead of sampling.
        if req is not None:
            self.grammar_params = req.response_format_params or req.tool_call_params
        else:
            self.grammar_params = response_format_params or tool_call_params
        self.grammar_future = None

        self.prefill_chunk_size: Optional[int] = (
            None  # Dynamic in Task, but adds up to be no higher than a static bound in PackedTasks
        )
        self.consumed_req_tokens = 0

        self.new_cache_ids: dict[str, list[int]] = {}

        # prefix caching
        self.inc_hit_tokens: int = 0  # 该任务在每个step中被击中的token数（增量）

        # Response
        self.num_new_tokens: int = 0
        self.next_tokens: list[int] = []  # (K,) next verify input tokens for MTP

        # task states
        # has_unsync_new_token is used to estimate num_unsync_tokens / prefix_tokens_len
        # True if a new token is generated and not synchronized to CPU
        self.has_unsync_new_token: bool = False
        # TaskStatus.Waiting is only meaningful in pipeline parallelism. It means either of:
        # 1) waiting logits to return from another node, or
        # 2) waiting for a prefill task to end to begin a decode task
        # Data parallelism and tensor parallelism do not need this, because they only call scheduler after finishing a task
        self.status: TaskStatus = TaskStatus.AvailableForSchedule

        # logprobs and test flag
        if req:
            self.return_logprobs = req.logprobs
            self._test_flag = req._test_flag
            self.grid_thw = req.grid_thw
            self.pixel_values = req.pixel_values
            self.mm_fingerprint = req.mm_fingerprint
            self.mm_hashes = tuple(getattr(req, "mm_hashes", ()))
            self.mm_token_spans = tuple(
                (int(start), int(end)) for start, end in req.mm_token_spans
            )
            self.mm_placeholder_token_ids = tuple(
                int(token_id) for token_id in req.mm_placeholder_token_ids
            )
            self.prefix_cache_shareable = bool(req.prefix_cache_shareable)
        else:
            self.return_logprobs = False
            self._test_flag = False
            self.pixel_values = None
            self.grid_thw = None
            self.mm_fingerprint = None
            self.mm_hashes = ()
            self.mm_token_spans = ()
            self.mm_placeholder_token_ids = ()
            self.prefix_cache_shareable = True
        self.logprobs = None
        self.token_idxs = None
        self._test_standard_tokens = None
        if self._test_flag and self.req._test_standard_tokens is not None:
            self._test_standard_tokens = (
                self.req._test_standard_tokens.flatten().tolist()
            )

        # Scheduling priority
        self.arrv_ts = time.perf_counter_ns()
        self.sched_ts = self.arrv_ts
        self.priority = priority
        self.sched_score = 0
        self.max_output_tokens = 1024  # TODO: replace hardcode by parameter
        self.sched_ddl = (
            time.perf_counter_ns()
            + self.prefix_tokens_len * 1000 * 1000
            + self.max_output_tokens * 1000 * 1000
        )

        # Scheduler group
        self.sched_group_id = None

        # Warmup bookkeeping: ensure each task participates in at most one prefill schedule per warmup
        self._warmup_prefill_seen = False

        # PD related
        self.pd_prefill_engine_rank: Optional[int] = None
        # Preserve the bounded KV release grace after transfer bookkeeping is
        # removed. Cleared on known completion; otherwise it lives with the
        # task until cache finalization permits removal.
        self.kv_transfer_pending = False

        # PD scheduler runtime information
        self.pd_scheduler_info: PDSchedulerInfo = PDSchedulerInfo()

    def set_inc_hit_tokens(self, num: int) -> None:
        # Per-step incremental hit tokens; clamp negatives to avoid metric drift.
        self.inc_hit_tokens = max(0, int(num))
        if self.inc_hit_tokens > 0 and self.req is not None:
            self.req.record_prompt_cache_hit(
                self.consumed_req_tokens,
                self.consumed_req_tokens + self.inc_hit_tokens,
            )

    def need_remove(self):
        # reserved as interface
        return self.status == TaskStatus.Stopped

    def can_schedule(self):
        # reserved as interface
        return self.status == TaskStatus.AvailableForSchedule

    def submit_grammar(self) -> None:
        """Launch (or reuse) the background compile of this task's tool-call
        grammar.
        Should be call ahead of sampling. non-blocking.
        """
        if self.grammar_future is None and self.grammar_params is not None:
            self.grammar_future = submit_grammar_compile(self.grammar_params)

    @property
    def grammar(self):
        """The CompiledGrammar for this task, or None if it has no tools."""
        if self.grammar_params is None:
            return None
        if self.grammar_future is None:
            logger.warning(
                f"task[{self.task_id}]: 'grammar' was called before 'submit_grammar'. "
                f"This violates the expected call order and may cause undefined behavior."
            )
            self.submit_grammar()
        return self.grammar_future.result()

    def is_pd_status(self):
        return self.status in [
            TaskStatus.PDPrefillIncoming,
            TaskStatus.PDDecodeIncoming,
            TaskStatus.PDDecodePrealloc,
        ]

    def user_request_finished(self):
        if not self.status == TaskStatus.Stopped:
            return False
        if self.req is None or self.req.finish_reason == FinishReason.STOP:
            return True
        if DPTaskCollector.available():
            return not DPTaskCollector.is_current_running(self.task_id)
        else:
            return not TaskCollector.is_current_running(self.task_id)

    def update_decode_status(self, tokens: list[int]):
        if self.status == TaskStatus.Stopped:
            return
        # PD Prefill completion is driven by KV transfer, not decode length.
        if is_pd_prefill_only():
            return
        if self.req is None:
            return
        remaining = max(
            0, self.req.max_new_tokens - (self.num_new_tokens - len(tokens))
        )
        tokens = tokens[:remaining]
        if self.stop_with_eos and (set(tokens) & Backend.tokenizer.stop_tokens):
            self.set_stopped()
            self.req.set_finish_reason(FinishReason.STOP)
        elif (
            self.synced_seq_len + (1 if self.num_unsync_tokens >= 1 else 0)
            >= self.max_seq_len
        ):
            self.set_stopped()
            self.req.set_finish_reason(FinishReason.LENGTH)
        if self.status == TaskStatus.Stopped:
            if (
                is_classic_pd_disagg()
                and self.task_type == TaskType.Decode
                and getattr(self, "req", None) is not None
                and not getattr(self, "pd_exec_end_logged", False)
            ):
                self.pd_exec_end_logged = True
                request_id = self.req.request_id
                logger.info(
                    "[PD_STAGE][decode.exec.end] req_id=%s finish_reason=%s",
                    request_id,
                    self.req.finish_reason,
                )

    def update_response_sync(self, tokens: list[int]):
        assert tokens, "tokens cannot be empty"
        self.next_tokens = list(tokens)
        self.num_new_tokens += len(tokens)
        self.prefix_tokens.extend(tokens)
        self.has_unsync_new_token = False
        mtp_size = Backend.executor.mtp_size
        if mtp_size > 1 and len(self.next_tokens) < mtp_size:
            self.next_tokens = (self.next_tokens + [0] * mtp_size)[:mtp_size]

    def wait(self):
        if self.status == TaskStatus.AvailableForSchedule:
            self.status = TaskStatus.Waiting

    def unwait(self):
        if self.status == TaskStatus.Waiting:
            logger.debug(f"unwait {self.task_id}")
            self.status = TaskStatus.AvailableForSchedule

    def set_stopped(self):
        if self.status != TaskStatus.Stopped:
            logger.debug(f"Task {self.task_id} is stopped")
            self.status = TaskStatus.Stopped

    @property
    def prefix_tokens_len(self):
        # if not sync, compute the prefix tokens length after sync
        return self.synced_seq_len + self.num_unsync_tokens

    def set_prefill_chunk_size_for_one_step(self, prefill_chunk_size: int):
        """
        Set the chunk size for the next prefill iteration.

        This determines how many tokens to process in the next prefill forward pass.
        The value is automatically reset to None after consume_req_tokens() is called.

        Args:
            prefill_chunk_size: Number of tokens to process in next iteration

        Example:
            task.set_prefill_chunk_size_for_one_step(128)
            tokens = task.next_req_tokens()  # Returns 128 tokens
            # ... run model ...
            task.consume_req_tokens()  # Resets chunk size to None
        """
        self.prefill_chunk_size = prefill_chunk_size

    @property
    def next_req_tokens_len(self):
        if (
            self.prefill_chunk_size is None
            or self.consumed_req_tokens + self.prefill_chunk_size
            >= self.prefix_tokens_len
        ):
            return self.prefix_tokens_len - self.consumed_req_tokens
        return self.prefill_chunk_size

    def next_req_tokens(self):
        """
        Get the tokens to process in the next prefill iteration.

        Returns:
            - If chunk size is set: Returns the next chunk of tokens
            - If chunk size is None or would complete prefill: Returns all remaining tokens

        Example:
            # With 1000 total tokens, 500 already consumed, chunk size 128:
            tokens = task.next_req_tokens()  # Returns tokens[500:628] (128 tokens)

            # With 1000 total tokens, 950 already consumed, chunk size 128:
            tokens = task.next_req_tokens()  # Returns tokens[950:1000] (50 tokens, completes prefill)
        """

        return self.prefix_tokens[
            self.consumed_req_tokens : self.consumed_req_tokens
            + self.next_req_tokens_len
        ]

    def consume_req_tokens(self):
        """
        Advance prefill progress after processing tokens.

        This method:
        1. Updates consumed_req_tokens counter
        2. Transitions to Decode phase if prefill is complete
        3. Resets prefill_chunk_size to None for next iteration

        State Transitions:
            - If prefill incomplete: consumed_req_tokens += chunk_size, stays in Prefill
            - If prefill complete: consumed_req_tokens = total, transitions to Decode

        Example:
            # Start: consumed=0, total=1000, chunk=128
            task.consume_req_tokens()
            # After: consumed=128, still in Prefill

            # ... several iterations ...

            # Last iteration: consumed=896, total=1000, chunk=128
            task.consume_req_tokens()
            # After: consumed=1000, transitioned to Decode
        """
        if (
            self.prefill_chunk_size is None
            or self.consumed_req_tokens + self.prefill_chunk_size
            >= self.prefix_tokens_len
        ):
            # Complete prefill and transition to decode
            self.consumed_req_tokens = self.prefix_tokens_len
            self.task_type = TaskType.Decode

            if self.req is not None:
                self.req.prefill_end_time = time.monotonic()
            if (
                hasattr(Backend.args, "models")
                and Backend.args.models.type == ModelType.LLADA2
            ):
                self.next_block = self.prefix_tokens[
                    self.decoding_start : self.decoding_start + self.block_length
                ]
                # 如果 next_block 不足 block_length，则用 mask_id 补足
                if (
                    self.next_block is not None
                    and len(self.next_block) < self.block_length
                ):
                    pad_len = self.block_length - len(self.next_block)
                    decoder = getattr(Backend.model, "decoder", None)
                    if decoder is not None:
                        mask_id = decoder.mask_id
                    else:
                        mask_id = 0  # Fallback, ideally should never hit
                    self.next_block = self.next_block + [mask_id] * pad_len
            logger.debug(
                f"[task.consume] task={self.task_id} prefill->decode "
                f"consumed={self.consumed_req_tokens}/{self.prefix_tokens_len}"
            )
        else:
            self.consumed_req_tokens += self.prefill_chunk_size

        # Reset chunk size for next iteration
        self.prefill_chunk_size = None

    def has_output(self):
        return (
            self.task_type == TaskType.Prefill
            and (
                self.prefill_chunk_size is None
                or self.consumed_req_tokens + self.prefill_chunk_size
                >= self.prefix_tokens_len
            )
        ) or self.task_type == TaskType.Decode

    @property
    def prompt_seq_len(self) -> int:
        """prompt 的 token 数（含 prefix cache 命中的部分）"""
        return self.prompt_len

    @property
    def max_seq_len(self) -> int:
        """本 task 允许达到的最大序列长度（prompt + 生成长度上限）。

        计算层统一用它与 `synced_seq_len` 比较来做长度判断：`max_new_tokens`
        只是请求层的量（`UserRequest.max_new_tokens`，交付层截取用），在这里换算一次。
        """
        limit = get_global_args().infer.max_seq_len
        if self.req is None:
            return limit
        return min(limit, self.prompt_seq_len + self.req.max_new_tokens)

    @property
    def synced_seq_len(self) -> int:
        """已同步&接收的 token 数（prompt + 已接收的生成 token）"""
        return self._prefix_tokens_base_len + len(self.prefix_tokens)

    @property
    def num_unsync_tokens(self) -> int:
        """已计算但尚未同步&接收的 token 数（估计上界）"""
        if self.has_unsync_new_token and self.task_type == TaskType.Decode:
            return Backend.executor.mtp_size
        return 0

    @property
    def cached_seq_len(self) -> int:
        """在以往step中已经缓存到kv cache中的token长度（不含会被回退的推测段）"""
        if self.task_type == TaskType.Prefill:
            return self.consumed_req_tokens
        elif self.task_type == TaskType.Decode:
            # For DLLM decode, use decoding_start as cached length
            if (
                hasattr(Backend.args, "models")
                and Backend.args.models.type == ModelType.LLADA2
            ):
                return self.decoding_start
            return self.synced_seq_len - 1
        else:
            assert False

    @property
    def alloc_seq_len(self) -> int:
        """在下一个step完成后缓存到kv cache中的token长度"""

        # Deciding reservations for MTP:
        # - The main model needs `mtp_size` tokens reserved, because it needs
        #   to verify + generate this number of tokens. This is only for decoding.
        # - The draft model needs an extra `mtp_size - 1` tokens reserved,
        #   because it needs to generate an extra draft tokens in this number.
        #   This is both for the last step of prefilling, and decoding.
        mtp_size = get_global_args().infer.mtp_size
        main_model_window = mtp_size
        draft_model_window = mtp_size - 1 if mtp_size > 1 else 0

        if self.task_type == TaskType.Prefill:
            # Only the FINAL prefill chunk (the one that completes the prompt and
            # transitions to decode) reserves MTP draft lookahead pages.
            completes_prompt = (
                self.consumed_req_tokens + self.next_req_tokens_len
                >= self.prefix_tokens_len
            )
            return (
                self.consumed_req_tokens
                + self.next_req_tokens_len
                + (draft_model_window if completes_prompt else 0)
            )
        elif self.task_type == TaskType.Decode:
            # For DLLM decode, need decoding_start + block_length
            if (
                hasattr(Backend.args, "models")
                and Backend.args.models.type == ModelType.LLADA2
            ):
                # DLLM 按 block 写 cache，末块可越过序列末尾（既有问题，见 SPEC §5 第 9 条）；
                # 这里 clamp 到与通用路径共用的容量上界，保证分配不超出 kv cache 容量
                return min(
                    self.decoding_start + self.block_length,
                    max_alloc_seq_len(get_global_args().infer.max_seq_len),
                )
            # Clamp to the addressable upper bound: the length check in
            # update_decode_status stops scheduling one synced step before
            # max_seq_len, so the clamp is normally not hit; it only
            # guarantees the allocation always fits the block-table row width.
            return min(
                self.cached_seq_len
                + self.num_unsync_tokens
                + main_model_window
                + draft_model_window,
                max_alloc_seq_len(get_global_args().infer.max_seq_len),
            )
        else:
            assert False


@dataclass
class BatchResult:
    """
    param of postprocess_async_part,
    stored in CPU, synchronized from GPU by batch_sync.
    """

    num_tasks: int = 0
    tasks: list[Task] = field(default_factory=list)

    tokens: list[list[int]] = field(default_factory=list)
    return_logprobs: bool = False
    logprobs: Optional[torch.Tensor] = None
    token_idxs: Optional[torch.Tensor] = None

    @property
    def task_ids(self):
        return [task.task_id for task in self.tasks]


class TaskPool:
    """Global registry of all active (running + waiting) tasks on this rank.

    Tasks are stored in a dict keyed by ``task_id`` for O(1) lookup, with an
    ordered ``id_list`` for deterministic iteration.

    The ``pending_queue`` holds tasks that have been submitted by the router
    but not yet promoted into the main pool (e.g. during a concurrent decode
    step).
    """

    pool: dict[str, Task] = {}
    id_list: list[str] = []
    pending_queue: deque[Task] = Deque()
    pending_remove: set[str] = set()  # task_ids to delete, drained by add_all_queued
    # Guards pending_queue/pending_remove. add_all_queued runs on the compute
    # thread while enqueue()/mark_pending_remove() run on the scheduler-service
    # thread; deque/set *iteration* is not safe against concurrent mutation, so
    # all reads and writes of these two containers must hold this lock.
    _lock = threading.Lock()

    def __bool__(self):
        return len(self.pool) > 0

    def __len__(self):
        return len(self.pool)

    @classmethod
    def reset(cls):
        cls.pool = {}
        cls.id_list = []
        cls.pending_remove.clear()

    @classmethod
    def is_empty(cls):
        return len(cls.pool) == 0

    @classmethod
    def all_finished(cls):
        return (
            len(cls.pool) == 0
            and len(cls.pending_queue) == 0
            and TaskCollector.all_finished()
            and DPTaskCollector.all_finished()
        )

    @classmethod
    def add(cls, task: Task):
        if task.task_id in cls.pool:
            return False  # Task already exists, failed to add
        cls.pool[task.task_id] = task
        cls.id_list.append(task.task_id)
        return True

    @classmethod
    def enqueue(cls, task: Task):
        with cls._lock:
            cls.pending_queue.append(task)

    @classmethod
    def find_queued(cls, task_id: str) -> Optional[Task]:
        """Enqueued (not yet promoted) task for ``task_id``, if any.

        Enqueueing happens on the serve / scheduler-service thread while
        ``add_all_queued()`` drains the queue on the compute thread, so the
        lookup takes ``_lock``.
        """
        with cls._lock:
            return next((t for t in cls.pending_queue if t.task_id == task_id), None)

    @classmethod
    def _drain_pending_pool_removals(cls):
        """Compute thread: apply marks for tasks already resident in ``pool``.

        ``pending_remove`` marks a task for removal; the actual removal is only
        performed on the compute thread so a scheduler never sees a task vanish
        underneath it. Tasks still in ``pending_queue`` are dropped by
        add_all_queued() itself before promotion; this pass only handles ids
        already in the pool (skipping any that also still sit in the pending
        queue, so a re-sent duplicate is not resurrected).
        """
        with cls._lock:
            queued_ids = {t.task_id for t in cls.pending_queue}
            to_remove = [
                tid
                for tid in cls.pending_remove
                if tid in cls.pool and tid not in queued_ids
            ]
        for tid in to_remove:
            # remove() re-acquires _lock to clear the pending_remove mark.
            cls.remove(tid)

    @classmethod
    def add_all_queued(cls):
        cls._drain_pending_pool_removals()
        with cls._lock:
            # Collect pending_queue task IDs into a set before the stale scan.
            # pending_queue is deque[Task]; direct string-in-deque comparison falls
            # through to object identity (Task has no __eq__) and always returns
            # False—so we collect IDs into a plain set first.
            pending_queue_ids = {t.task_id for t in cls.pending_queue}
            # Clean up stale pending_remove entries that no longer exist in either
            # pool or pending_queue (the task was removed by another path while the
            # mark was still pending). Must run BEFORE the while loop — otherwise
            # a retried request carrying the same task_id would be silently dropped
            # by the pending_remove check below.
            stale = [
                tid
                for tid in cls.pending_remove
                if tid not in cls.pool and tid not in pending_queue_ids
            ]
            for tid in stale:
                cls.pending_remove.discard(tid)

            while cls.pending_queue:
                cur_task = cls.pending_queue.popleft()
                if cur_task.task_id in cls.pool:
                    # A task that is already in the pool must not also sit in the
                    # pending_queue — this is a router-resend duplicate. Drop the
                    # duplicate silently; the original is already being processed.
                    logger.warning(
                        "Task %s found in both pool and pending_queue — dropping duplicate",
                        cur_task.task_id,
                    )
                    continue
                if cur_task.task_id in cls.pending_remove:
                    cls.pending_remove.discard(cur_task.task_id)
                    continue  # marked for removal — drop silently
                cls.add(cur_task)

    @classmethod
    def mark_pending_remove(cls, task_id: str):
        """Mark a task for removal; applied on the compute thread.

        ``add_all_queued()`` drains pool-resident ids and drops pending-queue ids
        before promotion, so this is safe to call from any thread (incl. the
        scheduler-service thread). Idempotent — repeated calls for the same
        task_id are harmless.
        """
        with cls._lock:
            cls.pending_remove.add(task_id)

    @classmethod
    def remove(cls, task_id: str):
        """Remove a task from the pool. Idempotent: removing an unknown/already
        removed task is a no-op (design principle 5 — repeated cleanup from
        multiple trigger paths must be harmless)."""
        cls.pool.pop(task_id, None)
        try:
            cls.id_list.remove(task_id)
        except ValueError:
            pass
        with cls._lock:
            cls.pending_remove.discard(task_id)


def _stop_aborted_request(task: Task, finish_reason: FinishReason) -> None:
    """End the user-facing stream of a task that is being aborted.

    Single-instance mode wakes the HTTP handler awaiting the stream; on a DP/PD
    instance the token sender turns it into a ``finish`` frame for the Router.
    Without it a handler whose request never runs would wait forever.
    """
    req = getattr(task, "req", None)
    if req is None or req.finished:
        return
    req.stop_stream(finish_reason)


def abort_task(
    task_id: str, *, finish_reason: FinishReason = FinishReason.ABORTED
) -> bool:
    """Stop engine-side processing of ``task_id`` and drop it from the pool.

    Used when the user is gone before the request completed (client
    disconnect): the request must stop occupying batch slots and KV blocks
    instead of running to ``max_new_tokens``.

    Safe to call from any thread (the caller is normally the scheduler-service
    thread). The pool removal / KV release itself stays on the compute thread:
    running tasks leave through ``Scheduler.update()`` (they are still in
    ``TaskPool.id_list``), while a task that never entered the pool is dropped
    by the ``pending_remove`` mark when the pending queue is drained (its stream
    is ended here either way, so no handler keeps waiting).

    Idempotent: returns ``True`` when a task was found (queued or running) and
    ``False`` when the request is already gone.
    """
    task = TaskPool.pool.get(task_id)
    if task is None:
        # Not running (yet). The serve path may still have it queued in
        # TaskPool.pending_queue, where the pending-remove mark keeps it from
        # being promoted; that copy still has to be stopped here, otherwise the
        # handler waiting on its stream would never wake up.
        queued = TaskPool.find_queued(task_id)
        TaskPool.mark_pending_remove(task_id)
        if queued is None:
            return False
        queued.set_stopped()
        _stop_aborted_request(queued, finish_reason)
        return True

    # Snapshot before set_stopped() rewrites the status: a task still in the PD
    # incoming/prealloc stages must leave through the pending-remove path below.
    was_pd_incoming = task.is_pd_status()
    task.set_stopped()
    if was_pd_incoming:
        # PD incoming/prealloc stages own no local KV blocks yet, so there is
        # nothing for Scheduler.update() to release; drain them instead.
        TaskPool.mark_pending_remove(task_id)
    else:
        # Let the post-step update pass finalize the KV metadata and remove the
        # task.
        TaskCollector.add_update_task_ids([task_id])

    _stop_aborted_request(task, finish_reason)
    return True


class SerializedPackedTasksPayloadType(Enum):
    NoneType = -1
    Prefill = 1
    Decode = 2
    Empty = 3
    TerminateBackend = 4
    EndTask = 5


def is_empty_payload(payload_type: SerializedPackedTasksPayloadType):
    return payload_type in [
        SerializedPackedTasksPayloadType.TerminateBackend,
        SerializedPackedTasksPayloadType.Empty,
    ]


def is_normal_payload(payload_type: SerializedPackedTasksPayloadType):
    return payload_type in [
        SerializedPackedTasksPayloadType.Prefill,
        SerializedPackedTasksPayloadType.Decode,
    ]


@dataclass
class PackedTasksResult:
    tokens: torch.Tensor
    """ sampled tokens, (bs, mtp_size) of int32 """
    accept_indices: torch.Tensor | None = None
    """ accept indices for mtp tokens, (bs,) of int32 if mtp decode, otherwise None. Equals to number of accepted tokens - 1 """
    next_tokens: torch.Tensor | None = None
    """ next verify input tokens, (bs, K) int64. """
    logprobs: torch.Tensor | None = None
    """ logprobs, (bs, vocab_size) of float32 """
    token_idxs: torch.Tensor | None = None
    """ token_idxs, (bs, vocab_size) of int32 """
    logits: torch.Tensor | None = None
    """ logits, (bs, vocab_size) of int32 """
    synced: bool | torch.cuda.Event = False
    """ False: data on gpu; True: data on cpu; Event: data is transferring to cpu and need synchronize """

    def _sync(self, non_blocking: bool):
        to_cpu = lambda t: (
            t.to("cpu", non_blocking=non_blocking) if t is not None else None
        )
        result = PackedTasksResult(
            tokens=to_cpu(self.tokens),
            accept_indices=to_cpu(self.accept_indices),
            next_tokens=to_cpu(self.next_tokens),
            logprobs=to_cpu(self.logprobs),
            token_idxs=to_cpu(self.token_idxs),
            logits=to_cpu(self.logits),
            synced=True,
        )
        if non_blocking:
            result.record_sync_event()
        return result

    def start_sync(self):
        if self.synced is not False:
            return self
        return self._sync(True)

    def finish_sync(self):
        assert self.synced is not False
        if self.synced is True:
            return self
        self.synced.synchronize()
        self.synced = True
        return self

    def sync(self):
        if self.synced is True:
            return self
        elif self.synced is False:
            return self._sync(False)
        return self.finish_sync()

    def record_sync_event(self):
        self.synced = torch.cuda.current_stream().record_event()
        return self

    @cached_property
    def accepted_tokens(self) -> list[list[int]]:
        tokens = self.tokens.tolist()
        if self.accept_indices is None:
            return tokens
        accept_lens = (self.accept_indices + 1).tolist()
        return [t[:l] for t, l in zip(tokens, accept_lens)]


@dataclass
class PackedTasksBase:
    """
    Base class for PackedTasks with serializable fields.

    Used for:
    - TP metadata dispatch (via MetadataSerializer)
    - PP/DP metadata dispatch (via MetadataSerializer)
    """

    # Class variables (please mark them with ClassVar)
    configured: ClassVar[bool] = False
    max_num_tasks: ClassVar[Optional[int]] = None

    # Object fields
    num_tasks: int = 0
    task_ids: list[str] = field(default_factory=list)
    task_type: TaskType = TaskType.Special
    tokens: list[list[int]] = field(default_factory=list)
    payload_type: SerializedPackedTasksPayloadType = (
        SerializedPackedTasksPayloadType.NoneType
    )
    num_tokens: int = 0
    has_outputs: list[int] = field(default_factory=list)

    # Used to pass index data from KVCacheManager to KVCache. This is populated
    # only when KVCacheManager allocates new KV cache indices; otherwise it is [].
    new_cache_ids_list: list[dict[str, list[int]]] = field(default_factory=list)
    # Used to pass the newly added prefix-cache hit lengths from the current step
    # from KVCacheManager to KVCache. This is populated only when new hits are
    # added; otherwise it is [].
    inc_hit_tokens_list: list[int] = field(default_factory=list)
    # Used by PD Decode KV pull. Stores the prefix length of each request in the
    # current batch.
    prefix_lens: list[int] = field(default_factory=list)
    # Image placeholder spans per task. Each span is ``[start, end)`` in the
    # request's prompt token coordinates. Kept alongside batch metadata because
    # MRoPE fast-forwarding and MM-cache cursor priming run on every TP rank.
    mm_token_spans_list: list[list[list[int]]] = field(default_factory=list)
    # Per-image identities used by the vision-embedding cache. Kept alongside
    # the other multimodal batch metadata so every TP/PP rank makes the same
    # hit/miss decision.
    mm_hashes_list: list[list[str]] = field(default_factory=list)

    @property
    def req_ids(self):
        return self.task_ids

    @functools.cached_property
    def output_task_ids(self):
        return [self.task_ids[i] for i in range(self.num_tasks) if self.has_outputs[i]]

    @classmethod
    def configure(cls, max_num_tasks: int):
        assert not PackedTasksBase.configured, "PackedTasksBase cannot be reconfigured"
        PackedTasksBase.configured = True
        PackedTasksBase.max_num_tasks = max_num_tasks

    def is_empty_tasks(self):
        return self.payload_type == SerializedPackedTasksPayloadType.Empty


class PackedTasks(PackedTasksBase):
    """A batch of tasks ready for model execution, constructed from task IDs.

    PackedTasks is created by rank 0 from the scheduler output and serialized
    (via ``MetadataSerializer``) for ZMQ dispatch to all TP/PP/DP ranks.
    It pre-computes everything the executor needs:

    - Token lists (for prefill) or next-token indices (for decode).
    - KV cache block assignments (``new_cache_ids_list``).
    - Prefix cache hit metadata (``inc_hit_tokens_list``).
    - Multimodal payloads (pixel values and grid dimensions for VL models).

    When ``metadata_only`` is True, the object carries only metadata fields
    (no tensor data), used for DP worker ranks that just need task descriptors.
    """

    def __init__(
        self,
        task_ids: list[str],
        rank="cuda",
        task_type: Optional[TaskType] = None,
        tasks: Optional[list[Task]] = None,
        metadata_only: bool = False,
        payload_type: Optional[SerializedPackedTasksPayloadType] = None,
    ):
        super().__init__()

        self.tasks: list[Task] = [TaskPool.pool[tid] for tid in task_ids]
        if tasks is not None:
            task_ids = [task.task_id for task in tasks]
            self.tasks = tasks
        self.output_tasks = [task for task in self.tasks if task.has_output()]
        self.return_logprobs = any(
            task.req.logprobs for task in self.output_tasks if task.req
        )

        # test only
        self._test_flag = any(task._test_flag for task in self.tasks)

        # user request related
        self.generated_result: PackedTasksResult | None = None
        self.generated_result_device: PackedTasksResult | None = None

        if not task_ids:  # empty PackedTasks, only dp/dp+pp use this method
            self.task_type = (
                task_type
                if task_type is not None
                else DPTaskCollector.get_current_task_type()
            )
            self.payload_type = (
                payload_type
                if payload_type is not None
                else SerializedPackedTasksPayloadType(self.task_type.value)
            )
            return

        # metadata
        self.rank = rank
        args = get_global_args()
        if args.infer.op_impl == "cpu":
            self.rank = "cpu"
        self.task_ids = task_ids
        self.num_tasks = len(task_ids)
        assert self.num_tasks > 0, "No tasks provided"

        self.reqs = [task.req for task in self.tasks]

        self.task_type = self.tasks[0].task_type
        # TODO: reformat PackedTasks for better support of DP+PP
        assert all(task.task_type == self.task_type for task in self.tasks)

        if self.task_type == TaskType.Prefill:
            self.tokens = [task.next_req_tokens() for task in self.tasks]

        if any(task.new_cache_ids for task in self.tasks):
            self.new_cache_ids_list = [task.new_cache_ids for task in self.tasks]
        if any(task.inc_hit_tokens for task in self.tasks):
            self.inc_hit_tokens_list = [task.inc_hit_tokens for task in self.tasks]
        self.prefix_lens = [int(task.prefix_tokens_len) for task in self.tasks]
        if any(task.mm_token_spans for task in self.tasks):
            self.mm_token_spans_list = [
                [[int(start), int(end)] for start, end in task.mm_token_spans]
                for task in self.tasks
            ]
        if any(task.mm_hashes for task in self.tasks):
            self.mm_hashes_list = [list(task.mm_hashes) for task in self.tasks]

        self.payload_type = (
            payload_type
            if payload_type is not None
            else SerializedPackedTasksPayloadType(self.task_type.value)
        )

        # additional modifications are required when adapting to MTP or Hybrid.
        # also need to be handle in deserialize
        self.num_tokens = (
            sum(len(tokens) for tokens in self.tokens)
            if self.task_type == TaskType.Prefill
            else self.num_tasks
        )
        self.has_outputs = [task.has_output() for task in self.tasks]

        slot_handle = get_slot_handle()
        sched_group_id = self.tasks[0].sched_group_id
        if slot_handle and sched_group_id is not None:
            slot_handle.set_slot_idx(
                sched_group_id
            )  # To inform kvcache the current dealing sgroup_id

        # metadata_only: will not create tensors that used for model running, DP rank0 only
        if metadata_only:
            return

        self.pixel_values = []
        self.grid_thw = []
        for idx, task in enumerate(self.tasks):
            if task.pixel_values is not None:
                self.pixel_values.append(task.pixel_values)
            if task.grid_thw is not None:
                grid = task.grid_thw
                model_type = getattr(getattr(args, "models", None), "type", None)
                if model_type in (ModelType.GLM_5_4, ModelType.GLM_5_NEXT):
                    # Preserve request ownership when concatenating image and video grids.
                    grid = torch.cat((grid, grid.new_full((len(grid), 1), idx)), dim=1)
                self.grid_thw.append(grid)

    def batch_update_test_result(self):
        if not self._test_flag:
            return
        result = self.generated_result
        for it, task in enumerate(self.output_tasks):
            task.req._test_add_logit(result.logits[it])
            task.req._test_add_token(result.accepted_tokens[it])

    def batch_update_mtp_accept_index(
        self, accept_indices_list: list[int] | None = None
    ):
        if self.generated_result.accept_indices is None:
            return
        accept_indices = (
            [int(v) for v in self.generated_result.accept_indices.tolist()]
            if accept_indices_list is None
            else accept_indices_list
        )
        for i, task in enumerate(self.output_tasks):
            # A Prefill step's accept is the prefill->decode boundary value: it
            # is not backed by a K-wide decode window, so mark it -1 and let
            # update_mtp_cache_accept skip the rewind for the first decode
            # window (see KVCacheBase comment).
            task.mtp_accept_index = (
                -1 if self.task_type == TaskType.Prefill else accept_indices[i]
            )

    def batch_update_response_sync(self):
        accepted_tokens = self.generated_result.accepted_tokens
        for i, task in enumerate(self.output_tasks):
            tokens = accepted_tokens[i]
            task.update_response_sync(tokens)

    def create_batch_result(self):
        result = self.generated_result
        return BatchResult(
            num_tasks=len(self.output_tasks),
            tasks=self.output_tasks,
            tokens=result.accepted_tokens,
            return_logprobs=result.logprobs is not None,
            logprobs=result.logprobs,
            token_idxs=result.token_idxs,
        )

    def batch_update_decode_status(self):
        accepted_tokens = self.generated_result.accepted_tokens
        for i, task in enumerate(self.output_tasks):
            task.update_decode_status(accepted_tokens[i])


class DPPackedTasks(PackedTasks):
    """PackedTasks subclass for DP parallelism, carrying per-rank batch info."""

    def set_dp_info(self, task_ids_list: list[list[str]]):
        self.dp_task_ids = task_ids_list
        self.dp_tasks = [[TaskPool.pool[tid] for tid in ids] for ids in task_ids_list]
        self.dp_output_tasks = [
            [task for task in tasks if task.has_output()] for tasks in self.dp_tasks
        ]
        self.dp_num_tasks = [len(tasks) for tasks in self.dp_tasks]
        self.dp_num_output_tasks = [len(tasks) for tasks in self.dp_output_tasks]


class TaskCollector:
    """
    Used to handle global tasks lists / queues
    - Store all tasks of the last step (or all pp running steps), which should be synchronize in current step.
    - Collect all BatchResult for user requests
    """

    _total_waiting_steps: int = -1
    _waiting_queue: Deque[Optional[PackedTasks]] = deque()
    _last_batch_results: list[BatchResult] = []
    _update_task_ids: set[str] = set()
    _postprocess_tasks: PackedTasks | None = None

    @staticmethod
    def init(length: int):
        TaskCollector._total_waiting_steps = length
        TaskCollector._waiting_queue = deque(
            [None] * TaskCollector._total_waiting_steps
        )

    @staticmethod
    def available():
        return TaskCollector._total_waiting_steps >= 0

    @staticmethod
    def all_finished():
        executor = getattr(Backend, "executor", None)
        has_pending_pp_results = getattr(executor, "has_pending_pp_results", None)
        if has_pending_pp_results is not None and has_pending_pp_results():
            return False
        return len(TaskCollector._last_batch_results) == 0 and all(
            (tasks is None or tasks.num_tasks == 0)
            for tasks in TaskCollector._waiting_queue
        )

    # Running tasks
    @staticmethod
    def step(new_tasks: Optional[PackedTasks] = None):
        if not TaskCollector.available():
            return None

        if not isinstance(new_tasks, PackedTasksBase):
            new_tasks = None
        if len(TaskCollector._waiting_queue) == 0:
            TaskCollector._postprocess_tasks = new_tasks
            return
        collect_tasks = TaskCollector._waiting_queue[-1]
        TaskCollector._waiting_queue.rotate()
        TaskCollector._waiting_queue[0] = new_tasks
        TaskCollector._postprocess_tasks = collect_tasks

    @staticmethod
    def pop():
        tasks = TaskCollector._waiting_queue[-1]
        TaskCollector._waiting_queue[-1] = None
        return tasks

    @staticmethod
    def is_current_running(task_id):
        if TaskCollector._total_waiting_steps <= 0:
            return False
        target_tasks = TaskCollector._waiting_queue[0]
        if target_tasks is None:
            return False
        return task_id in target_tasks.task_ids

    # Last batch results
    @staticmethod
    def has_batch_results():
        return len(TaskCollector._last_batch_results) > 0

    @staticmethod
    def append_to_last_batch_results(result: BatchResult):
        TaskCollector._last_batch_results.append(result)

    @staticmethod
    def process_last_batch_results(_):
        for tasks in TaskCollector._last_batch_results:
            Backend.executor.postprocess_async_part(tasks)
        TaskCollector._last_batch_results.clear()

    # Update (remove taskpool & remove kvcache)
    @staticmethod
    def get_update_task_ids():
        task_ids = TaskCollector._update_task_ids
        TaskCollector._update_task_ids = set()
        return list(task_ids)

    @staticmethod
    def add_update_task_ids(task_ids: list[str]):
        TaskCollector._update_task_ids.update(task_ids)

    @staticmethod
    def get_postprocess_tasks():
        return TaskCollector._postprocess_tasks


class DPTaskCollector:
    """
    Used to aggregate all tasks into a PackedTasks object during DP parallelism, making it convenient for unified response processing of multiple requests later.
    - After obtaining task_ids in DP scheduler, call prepare_dp_tasks to pack the tasks and set task_ids_list.
    - DataDispatcher obtains the task_ids corresponding to each rank through DPTaskCollector; during prefill, serialized task data is sent, and during decode, only task_ids are sent.
    - In chitu_main, responses are processed based on total_packedtasks.

    Different from TaskCollector, the DPTaskCollector needs to store the last PackedTasks.
    """

    _total_waiting_steps: int = -1
    _total_packedtasks_queue: Deque[Optional[DPPackedTasks]] = deque()
    _task_ids_list: Optional[list[list[str]]] = None

    @staticmethod
    def init(length: int):
        DPTaskCollector._total_waiting_steps = length + 1
        DPTaskCollector._total_packedtasks_queue = deque(
            [None] * DPTaskCollector._total_waiting_steps
        )
        DPTaskCollector._task_ids_list = None

    @staticmethod
    def available():
        if DPTaskCollector._total_waiting_steps == -1:
            return False
        return get_global_args().infer.dp_size > 1

    @staticmethod
    def all_finished():
        return all(
            (tasks is None or tasks.num_tasks == 0)
            for tasks in DPTaskCollector._total_packedtasks_queue
        )

    @staticmethod
    def prepare_dp_tasks(task_ids_list: list[list[str]]):
        if not DPTaskCollector.available():
            return
        if any(len(task_ids) > 0 for task_ids in task_ids_list):
            all_tasks = DPPackedTasks(
                [task_id for task_ids in task_ids_list for task_id in task_ids],
                metadata_only=True,
            )
            all_tasks.set_dp_info(task_ids_list)
            if all_tasks.return_logprobs:
                # Defense in depth: the API entry rejects logprobs requests in
                # DP mode with HTTP 400. If a direct or non-HTTP caller still
                # reaches the engine, drop the unsupported flag instead of
                # killing the compute worker.
                logger.warning(
                    "DP mode does not support return logprobs; dropping logprobs "
                    "for tasks %s",
                    [t.task_id for t in all_tasks.tasks if t.req and t.req.logprobs],
                )
                for t in all_tasks.tasks:
                    if t.req:
                        t.req.logprobs = False
                all_tasks.return_logprobs = False
        else:
            all_tasks = None
        DPTaskCollector._total_packedtasks_queue.rotate()
        DPTaskCollector._total_packedtasks_queue[0] = all_tasks
        DPTaskCollector._task_ids_list = task_ids_list

    @staticmethod
    def is_current_running(task_id):
        if DPTaskCollector._total_waiting_steps <= 0:
            return False
        target_tasks = DPTaskCollector._total_packedtasks_queue[0]
        if target_tasks is None:
            return False
        return task_id in target_tasks.task_ids

    @staticmethod
    def get_total_packedtasks(index: int = 0):
        if DPTaskCollector.available():
            return DPTaskCollector._total_packedtasks_queue[index]

    @staticmethod
    def get_task_ids_list():
        return DPTaskCollector._task_ids_list

    @staticmethod
    def get_current_task_type(index: int = 0):
        return DPTaskCollector._total_packedtasks_queue[index].task_type

    @staticmethod
    def get_last_packedtasks():
        if DPTaskCollector.available():
            return DPTaskCollector._total_packedtasks_queue[-1]

    @staticmethod
    def clear_last_packedtasks():
        if DPTaskCollector.available():
            DPTaskCollector._total_packedtasks_queue[-1] = None

    @staticmethod
    def has_available_tasks(index: int = 0):
        return DPTaskCollector._total_packedtasks_queue[index] is not None

    @staticmethod
    def clear():
        if DPTaskCollector.available():
            DPTaskCollector._total_packedtasks_queue = deque(
                [None] * DPTaskCollector._total_waiting_steps
            )
            DPTaskCollector._task_ids_list = None
