# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest
import torch

from chitu.finish_reason import FinishReason
from chitu.async_stream import AsyncDataStream
from chitu.executor import Executor
from chitu.output_parser import OutputState
from chitu.serve.openai_api import AsyncResponse


class SequenceTokenizer:
    force_full_seq_decode = False

    def decode(self, token_ids):
        assert isinstance(token_ids, list)
        return "".join(str(token_id) for token_id in token_ids)


class StaticAsyncStream:
    def __init__(self, items):
        self.items = list(items)
        self.tokens_len = len(self.items)
        self.reasoning_tokens = 0
        self.input_cached_tokens = 0
        self.index = 0
        self.output_parser = SimpleNamespace(
            params=SimpleNamespace(enable_reasoning=False)
        )

    def __aiter__(self):
        self.index = 0
        return self

    async def __anext__(self):
        if self.index >= len(self.items):
            raise StopAsyncIteration
        item = self.items[self.index]
        self.index += 1
        return item


class RecordingTokenSink:
    def emit_batch(
        self, task_list, token_list, logprobs_list=None, token_idxs_list=None
    ):
        self.task_list = task_list
        self.token_list = token_list
        self.logprobs_list = logprobs_list
        self.token_idxs_list = token_idxs_list


def make_data_stream():
    stream = AsyncDataStream.__new__(AsyncDataStream)
    stream.tokenizer = SequenceTokenizer()
    stream.seqs = []
    stream.tokens_len = 0
    stream.reasoning_tokens = 0
    stream.chars_len = 0
    stream.cache_tokens = []
    stream.stop_signal = False
    stream.lock = threading.Lock()
    stream.data_event = asyncio.Event()
    stream.top_logprobs_list = []
    stream.top_tokens_list = []
    stream._latest_logprobs = None
    stream.output_parser = SimpleNamespace(
        update=lambda token_id: [(token_id, OutputState.OUTPUT_OR_TOOL)],
        flush=lambda: [],
    )
    stream.output_states = []
    stream.cached_output_state = OutputState.OUTPUT_OR_TOOL
    stream._text_pending = False
    stream.callbacks_on_stop = []
    stream.error_message = None
    stream.input_cached_tokens = None
    return stream


def make_response(top_logprobs=None):
    entries = 2 if top_logprobs is not None and top_logprobs > 0 else 1
    async_stream = StaticAsyncStream(
        [("2", False, ([-0.1] * entries, ["2"] * entries))]
    )
    req = SimpleNamespace(
        request_id="req-logprobs",
        async_stream=async_stream,
        tool_call_params=None,
        logprobs=True,
        top_logprobs=top_logprobs,
        finish_reason=FinishReason.STOP,
        output="2",
        prompt_len=1,
        num_hit_tokens=0,
    )
    return AsyncResponse(req, response_model="test-model", created=1700000000)


def test_top_logprob_tokens_are_decoded_as_sequences():
    stream = make_data_stream()

    stream.add_tokens([1], [-0.1], [2], notify_server=False)

    assert stream.top_tokens_list == [["2"]]


def test_executor_accepts_omitted_top_logprobs():
    task = SimpleNamespace(req=SimpleNamespace(top_logprobs=None))
    batch_result = SimpleNamespace(
        tasks=[task],
        tokens=[[2]],
        return_logprobs=True,
        logprobs=torch.tensor([[-0.1, -0.2]], dtype=torch.bfloat16),
        token_idxs=torch.tensor([[2, 3]]),
    )
    sink = RecordingTokenSink()
    executor = Executor.__new__(Executor)
    executor.get_token_sink = lambda: sink

    executor.postprocess_async_part(batch_result)

    assert sink.task_list == [task]
    assert sink.token_list == [[2]]
    assert sink.logprobs_list == [[batch_result.logprobs[0, 0].item()]]
    assert sink.token_idxs_list == [[2]]


@pytest.mark.parametrize(
    "top_logprobs, expected_count",
    [(None, 0), (0, 0), (-1, 0), (1, 1)],
)
def test_stream_response_handles_top_logprobs(top_logprobs, expected_count):
    async def collect_chunks():
        return [
            chunk
            async for chunk in make_response(top_logprobs).stream_generator(
                include_usage=False
            )
        ]

    chunks = asyncio.run(collect_chunks())
    response = json.loads(chunks[0].removeprefix("data: ").strip())

    response_top_logprobs = response["choices"][0]["logprobs"]["content"][0][
        "top_logprobs"
    ]
    assert len(response_top_logprobs) == expected_count


@pytest.mark.parametrize(
    "top_logprobs, expected_count",
    [(None, 0), (0, 0), (-1, 0), (1, 1)],
)
def test_full_response_handles_top_logprobs(top_logprobs, expected_count):
    response = asyncio.run(make_response(top_logprobs).full_generator())

    response_top_logprobs = response.choices[0]["logprobs"]["content"][0][
        "top_logprobs"
    ]
    assert len(response_top_logprobs) == expected_count


@pytest.mark.parametrize("accepted_prefix", [[], [1]])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("top_logprobs", [None, 0, 1, 2])
@pytest.mark.parametrize("sampled_token, sampled_logprob", [(2, -0.2), (3, -2.4)])
def test_response_final_token_logprob_matches_sampled_token(
    accepted_prefix, streaming, top_logprobs, sampled_token, sampled_logprob
):
    """The retained probability row describes the last accepted token."""
    response = make_response(top_logprobs)
    stream = make_data_stream()
    stream.output_parser.params = SimpleNamespace(enable_reasoning=False)
    response.req.async_stream = stream
    accepted_tokens = accepted_prefix + [sampled_token]
    expected_text = "".join(str(token) for token in accepted_tokens)
    response.req.output = expected_text
    batch_result = SimpleNamespace(
        tasks=[SimpleNamespace(req=response.req)],
        tokens=[accepted_tokens],
        return_logprobs=True,
        logprobs=torch.tensor([[-0.2, -1.7, -2.4]], dtype=torch.float64),
        token_idxs=torch.tensor([[2, 1, 3]]),
    )
    sink = RecordingTokenSink()
    executor = Executor.__new__(Executor)
    executor.get_token_sink = lambda: sink
    executor.postprocess_async_part(batch_result)
    for token in sink.token_list[0]:
        stream.add_tokens(
            [token],
            sink.logprobs_list[0],
            sink.token_idxs_list[0],
            notify_server=False,
        )
    stream.stop_signal = True

    async def collect_choice():
        if streaming:
            chunks = [
                chunk async for chunk in response.stream_generator(include_usage=False)
            ]
            choices = [
                json.loads(chunk.removeprefix("data: "))["choices"][0]
                for chunk in chunks[:-2]
            ]
            assert "".join(c["delta"]["content"] for c in choices) == expected_text
            choice = choices[-1]
        else:
            choice = (await response.full_generator()).choices[0]
            assert choice["message"]["content"] == expected_text
        return choice

    choice = asyncio.run(collect_choice())
    token_logprob = choice["logprobs"]["content"][-1]
    assert token_logprob["token"] == str(sampled_token)
    assert token_logprob["logprob"] == pytest.approx(sampled_logprob)
    expected_candidates = [
        {"token": "2", "logprob": -0.2},
        {"token": "1", "logprob": -1.7},
    ][: top_logprobs or 0]
    assert token_logprob["top_logprobs"] == expected_candidates


class PartialCharTokenizer:
    """Token 9 is the leading byte of a multi-byte character: alone it decodes
    to U+FFFD, like a byte-level BPE token of an emoji."""

    force_full_seq_decode = False

    def decode(self, token_ids):
        pieces = {1: "Hi", 2: " there", DELIMITER_TOKEN: "<|end|>", 9: "\ufffd"}
        return "".join(pieces[token_id] for token_id in token_ids)


DELIMITER_TOKEN = 5


def make_partial_char_response(token_logprobs):
    """A finished request whose chunks were fed one token per step, with the
    given (token, logprob) pairs; DELIMITER_TOKEN is a structural marker."""
    stream = make_data_stream()
    stream.tokenizer = PartialCharTokenizer()
    stream.output_parser = SimpleNamespace(
        update=lambda token_id: [
            (
                token_id,
                (
                    OutputState.CLOSING_OUTPUT
                    if token_id == DELIMITER_TOKEN
                    else OutputState.OUTPUT_OR_TOOL
                ),
            )
        ],
        flush=lambda: [],
        params=SimpleNamespace(enable_reasoning=False),
    )
    for token, logprob in token_logprobs:
        stream.add_tokens([token], [logprob], [token], notify_server=False)
    stream.stop_signal = True
    with stream.lock:
        stream._flush()
    response = make_response()
    response.req.async_stream = stream
    response.req.finish_reason = FinishReason.LENGTH
    return response


async def _collect_logprobs(response, streaming):
    """(chunk text, logprob of the chunk's token) pairs as the client sees them."""
    if streaming:
        chunks = [
            json.loads(chunk.removeprefix("data: "))
            for chunk in [
                c async for c in response.stream_generator(include_usage=False)
            ]
            if chunk != "data: [DONE]\n\n"
        ]
        assert all("detail" not in c for c in chunks), chunks
        choices = [c["choices"][0] for c in chunks if c["choices"][0].get("delta")]
        choices = [c for c in choices if "content" in c["delta"]]
        return [
            (c["delta"]["content"], c["logprobs"]["content"][-1]["logprob"])
            for c in choices
        ]
    choice = (await response.full_generator()).choices[0]
    return [
        (
            choice["message"]["content"],
            [e["logprob"] for e in choice["logprobs"]["content"]],
        )
    ]


@pytest.mark.parametrize("streaming", [False, True])
def test_logprobs_survive_partial_character_flushed_at_stop(streaming):
    """max_tokens can cut generation inside a multi-byte character; the final
    flush emits the held-back bytes and the response still carries logprobs."""
    response = make_partial_char_response([(1, -0.1), (9, -0.2)])
    result = asyncio.run(_collect_logprobs(response, streaming))
    if streaming:
        assert result == [("Hi", -0.1), ("\ufffd", -0.2)]
    else:
        assert result == [("Hi\ufffd", [-0.1, -0.2])]


@pytest.mark.parametrize("streaming", [False, True])
def test_logprobs_stay_aligned_after_delimiter_flushes_pending_text(streaming):
    """A delimiter emits held-back text as its own chunk; later chunks must
    keep their own logprobs."""
    response = make_partial_char_response(
        [(9, -0.3), (DELIMITER_TOKEN, -0.4), (2, -0.5)]
    )
    result = asyncio.run(_collect_logprobs(response, streaming))
    if streaming:
        assert result == [("\ufffd", -0.3), (" there", -0.5)]
    else:
        # The delimiter token's empty chunk keeps its own entry.
        assert result == [("\ufffd there", [-0.3, -0.4, -0.5])]


@pytest.mark.parametrize("streaming", [False, True])
def test_chunk_without_logprobs_is_skipped(streaming):
    """Tokens delivered without logprobs (the Prefill first token in PD
    disaggregation) yield a chunk without a logprobs entry, not an error."""
    response = make_partial_char_response([])
    stream = response.req.async_stream
    stream.stop_signal = False
    stream.add_tokens([1], notify_server=False)
    stream.add_tokens([2], [-0.5], [2], notify_server=False)
    stream.stop_signal = True

    async def collect():
        if streaming:
            chunks = [
                json.loads(c.removeprefix("data: "))
                async for c in response.stream_generator(include_usage=False)
                if c != "data: [DONE]\n\n"
            ]
            assert all("detail" not in c for c in chunks), chunks
            return [c["choices"][0].get("logprobs") for c in chunks[:2]]
        choice = (await response.full_generator()).choices[0]
        return choice["logprobs"]["content"]

    result = asyncio.run(collect())
    if streaming:
        assert result[0] is None
        assert result[1]["content"][-1]["logprob"] == -0.5
    else:
        assert [e["logprob"] for e in result] == [-0.5]
