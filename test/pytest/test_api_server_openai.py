import asyncio
import json
import threading
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import chitu.serve.anthropic_api as anthropic_api
import chitu.serve.api_server as api_server
import chitu.serve.api_app as api_app
import chitu.serve.common as serve_common
import chitu.serve.middleware as serve_middleware
import chitu.serve.openai_api as openai_api
import chitu.serve.responses_api as responses_api
import chitu.task as task
from chitu.finish_reason import FinishReason
import chitu.tool_call.utils as tool_call_utils


class DummyFormatter:
    def encode_dialog_prompt(self, messages, chat_template_kwargs):
        return [1, 2, 3, 4, 5]


class RecordingFormatter(DummyFormatter):
    def __init__(self):
        self.calls = []

    def encode_dialog_prompt(self, messages, chat_template_kwargs):
        self.calls.append(messages)
        return [1, 2, 3, 4, 5]


class StaticAsyncStream:
    """A finished stream for endpoint tests that must not reach the scheduler."""

    def __init__(self, items):
        self.items = list(items)
        self.tokens_len = len(self.items)
        self.reasoning_tokens = 0
        self.input_cached_tokens = 0
        self.output_parser = SimpleNamespace(
            params=SimpleNamespace(enable_reasoning=False)
        )
        self._index = 0

    def __aiter__(self):
        self._index = 0
        return self

    async def __anext__(self):
        if self._index >= len(self.items):
            raise StopAsyncIteration
        item = self.items[self._index]
        self._index += 1
        return item


class _DummyInnerTokenizer:
    """Stands in for the HF tokenizer behind Backend.tokenizer.model.

    build_fim_prompt() reaches for convert_tokens_to_ids on this object, so
    the attribute has to exist. Tokenization itself must NOT go through here;
    see test_complete_uses_tokenizer_encode_not_the_inner_model.
    """

    encode_calls = 0

    def encode(self, s, add_special_tokens=False):
        _DummyInnerTokenizer.encode_calls += 1
        return [1, 2, 3, 4, 5]


class DummyTokenizer:
    model = _DummyInnerTokenizer()

    def encode(self, s, *, bos, eos, **kwargs):
        # Always 5 tokens, matching DummyFormatter, so both endpoint families
        # trip the same max_seq_len=4 limit.
        return [1, 2, 3, 4, 5]


async def unexpected_submit_request(_request):
    raise AssertionError("oversized request reached submit_request")


def create_client(
    monkeypatch,
    *,
    max_seq_len=4,
    formatter=None,
    n_insts=1,
    max_concurrent_requests=None,
):
    args = SimpleNamespace(
        infer=SimpleNamespace(
            max_seq_len=max_seq_len,
            max_concurrent_requests=max_concurrent_requests,
        ),
        debug=SimpleNamespace(save_trace_dir=None),
        models=SimpleNamespace(name="test-model"),
        serve=SimpleNamespace(
            api_keys=[],
            validate_api_key=False,
            default_max_new_tokens=1024,
        ),
        multi_inst=SimpleNamespace(n_insts=n_insts),
    )
    monkeypatch.setattr(api_server.Backend, "formatter", formatter or DummyFormatter())
    monkeypatch.setattr(api_server.Backend, "tokenizer", DummyTokenizer())
    monkeypatch.setattr(task, "get_global_args", lambda: args)
    monkeypatch.setattr(openai_api, "get_global_args", lambda: args)
    monkeypatch.setattr(anthropic_api, "get_global_args", lambda: args)
    monkeypatch.setattr(responses_api, "get_global_args", lambda: args)
    monkeypatch.setattr(serve_common, "get_global_args", lambda: args)
    monkeypatch.setattr(serve_middleware, "get_global_args", lambda: args)
    monkeypatch.setattr(api_app, "get_server_status", lambda: True)
    monkeypatch.setattr(serve_common, "min_batch_size", 1)
    monkeypatch.setattr(
        task,
        "update_chat_template_kwargs_reasoning",
        lambda kwargs, enable_thinking: None,
    )
    monkeypatch.setattr(
        tool_call_utils,
        "get_tool_parser_cls",
        lambda: tool_call_utils.DummyToolParser,
    )
    monkeypatch.setattr(serve_common, "submit_request", unexpected_submit_request)
    return TestClient(api_server.app, raise_server_exceptions=False)


def post_chat_completion(client):
    return client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "too long"}],
            "max_tokens": 1,
            "min_batch_size": 7,
        },
    )


def test_oversized_chat_prompt_returns_bad_request(monkeypatch):
    client = create_client(monkeypatch)

    response = post_chat_completion(client)

    assert response.status_code == 400
    assert response.json() == {
        "detail": "prompt length(5) cannot be greater than max_seq_len(4)"
    }
    assert serve_common.min_batch_size == 1


class _SubmitReached(Exception):
    """Stops the handler at submit_request instead of waiting for a batch."""


def post_min_batch_size(client, *, completion, value):
    if completion:
        return client.post(
            "/v1/completions",
            json={
                "model": "test-model",
                "prompt": "hi",
                "max_tokens": 1,
                "min_batch_size": value,
            },
        )
    return client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "min_batch_size": value,
        },
    )


def record_submit_until_batch(monkeypatch):
    submitted = []

    async def record_submit(user_req):
        submitted.append(user_req)
        raise _SubmitReached

    monkeypatch.setattr(serve_common, "submit_request", record_submit)
    return submitted


@pytest.mark.parametrize("completion", [False, True])
def test_min_batch_size_above_admission_capacity_is_rejected(monkeypatch, completion):
    client = create_client(monkeypatch, max_seq_len=64, max_concurrent_requests=1)

    response = post_min_batch_size(client, completion=completion, value=2)

    assert response.status_code == 400
    assert response.json()["error"]["param"] == "min_batch_size"
    # A rejected threshold must not reach the scheduler's global, or every later
    # request would wait for a batch that admission can never let form.
    assert serve_common.min_batch_size == 1


def test_chat_tool_parser_failure_preserves_min_batch_size(monkeypatch):
    create_client(monkeypatch, max_seq_len=64)

    def failing_tool_parser(tools):
        raise ValueError("invalid tool definition")

    monkeypatch.setattr(openai_api, "get_tool_parser_cls", lambda: failing_tool_parser)
    request = openai_api.ChatRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "lookup"}}],
        min_batch_size=2,
    )
    with pytest.raises(ValueError, match="invalid tool definition"):
        asyncio.run(openai_api.prepare_chat_completion(request, 0, "req-test"))

    assert serve_common.min_batch_size == 1


@pytest.mark.parametrize("completion", [False, True])
def test_min_batch_size_within_admission_capacity_reaches_submit(
    monkeypatch, completion
):
    client = create_client(monkeypatch, max_seq_len=64, max_concurrent_requests=2)
    submitted = record_submit_until_batch(monkeypatch)

    post_min_batch_size(client, completion=completion, value=2)

    assert len(submitted) == 1
    assert serve_common.min_batch_size == 2


@pytest.mark.parametrize("completion", [False, True])
def test_min_batch_size_without_capacity_bound_reaches_submit(monkeypatch, completion):
    client = create_client(monkeypatch, max_seq_len=64, max_concurrent_requests=None)
    submitted = record_submit_until_batch(monkeypatch)

    post_min_batch_size(client, completion=completion, value=4)

    assert len(submitted) == 1


@pytest.mark.parametrize("completion", [False, True])
def test_request_builder_offloads_tokenization(monkeypatch, completion):
    create_client(monkeypatch, max_seq_len=64)
    if completion:
        request = openai_api.CompletionsRequest(
            prompt="hello", max_tokens=16, ttft_timeout_s=2
        )
        builder = openai_api.build_completion_user_request
        owner, method = api_server.Backend.tokenizer, "encode"
    else:
        request = openai_api.ChatRequest(
            messages=[{"role": "user", "content": "hello"}],
            max_completion_tokens=16,
            ttft_timeout_s=2,
        )
        builder = openai_api.build_user_request
        owner, method = api_server.Backend.formatter, "encode_dialog_prompt"

    encode = getattr(owner, method)
    event_loop_thread = threading.get_ident()

    def encode_off_event_loop(*args, **kwargs):
        assert threading.get_ident() != event_loop_thread
        return encode(*args, **kwargs)

    monkeypatch.setattr(owner, method, encode_off_event_loop)
    construct = task.UserRequest.__post_init__

    def construct_on_event_loop(user_req):
        assert threading.get_ident() == event_loop_thread
        construct(user_req)

    monkeypatch.setattr(task.UserRequest, "__post_init__", construct_on_event_loop)
    arrival_ts = 1.0
    actual = asyncio.run(
        builder(request, arrival_ts=arrival_ts, request_id="test-request")
    )
    assert actual.request_id == "test-request"
    assert actual.prompt_tokens == [1, 2, 3, 4, 5]
    assert actual.prompt_len == 5
    assert actual.max_new_tokens == 16
    assert actual.ttft_timeout_s == 2
    assert actual.router_arrival_ts == arrival_ts


@pytest.mark.parametrize(
    "path,api,payload",
    [
        ("/v1/responses", responses_api, {"input": "hi", "max_output_tokens": 1}),
        ("/v1/complete", anthropic_api, {"prompt": "hi", "max_tokens_to_sample": 1}),
        (
            "/v1/messages",
            anthropic_api,
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1},
        ),
    ],
)
def test_submit_preserves_arrival_before_request_preparation(
    monkeypatch, path, api, payload
):
    client = create_client(monkeypatch, max_seq_len=64)
    submitted = record_submit_until_batch(monkeypatch)
    now = 10.0
    monkeypatch.setattr(
        api, "time", SimpleNamespace(monotonic=lambda: now, time=lambda: 100.0)
    )

    def resolve_model(model):
        nonlocal now
        now = 20.0
        return model

    monkeypatch.setattr(api, "resolve_requested_model_or_error", resolve_model)
    client.post(path, json={"model": "test-model", **payload})
    assert [req.router_arrival_ts for req in submitted] == [10.0]


@pytest.mark.parametrize("completion", [False, True])
def test_internal_value_error_remains_server_error(monkeypatch, completion):
    client = create_client(monkeypatch)

    def raise_internal_error(*args):
        raise ValueError("internal failure")

    monkeypatch.setattr(
        task.UserRequest,
        "encode_prompt_text" if completion else "encode_request_params",
        staticmethod(raise_internal_error),
    )
    response = (
        client.post("/v1/completions", json={"prompt": "hello", "model": "test-model"})
        if completion
        else post_chat_completion(client)
    )

    assert response.status_code == 500
    assert response.json() == {"detail": "internal failure"}


def test_completion_uses_server_id_for_submission_abort_and_response(monkeypatch):
    client = create_client(monkeypatch, max_seq_len=64)
    submitted = []
    registered = []

    async def submit(user_req):
        submitted.append(user_req.request_id)
        user_req.async_stream = StaticAsyncStream([("ok", False, (None, None))])
        user_req.finish_reason = FinishReason.STOP

    monkeypatch.setattr(serve_common, "submit_request", submit)
    monkeypatch.setattr(
        serve_common, "register_client_abort", lambda _, rid: registered.append(rid)
    )
    for stream in (False, True):
        response = client.post(
            "/v1/completions",
            json={"prompt": "hi", "conversation_id": "client-id", "stream": stream},
        )
        assert response.status_code == 200
        if stream:
            ids = [
                json.loads(line[6:])["id"]
                for line in response.text.splitlines()
                if line.startswith("data: ") and line != "data: [DONE]"
            ]
        else:
            ids = [response.json()["id"]]
        assert set(ids) == {submitted[-1]}

    assert len(submitted) == len(set(submitted)) == 2
    assert "client-id" not in submitted
    assert registered == submitted


def test_common_submit_request_rejection_returns_503(monkeypatch):
    real_submit = serve_common.submit_request
    client = create_client(monkeypatch, max_seq_len=4096, n_insts=2)

    class RejectingRequestRouter:
        async def add_request(self, request):
            return False

    monkeypatch.setattr(
        serve_common, "get_request_router", lambda: RejectingRequestRouter()
    )
    monkeypatch.setattr(serve_common, "get_token_router", lambda: None)
    monkeypatch.setattr(serve_common, "submit_request", real_submit)

    response = post_chat_completion(client)

    assert response.status_code == 503
    assert response.json() == {
        "error": {
            "message": "Service is shutting down",
            "type": "shutting_down",
        }
    }


def test_broken_tool_call_history_is_replayed_in_completions_api(monkeypatch):
    """
    A replayed history whose tool-call arguments are not valid JSON is served
    instead of rejected, so one broken turn does not end the conversation.

    This test is for the /v1/chat/completions endpoint.
    """

    formatter = RecordingFormatter()
    client = create_client(monkeypatch, max_seq_len=4096, formatter=formatter)
    # Test with GLM parser
    monkeypatch.setattr(
        tool_call_utils,
        "get_tool_parser_cls",
        lambda: tool_call_utils._registere_parsers["GLM47ToolParser"],
    )

    async def submit(user_req):
        user_req.async_stream = StaticAsyncStream([("ok", False, (None, None))])
        user_req.finish_reason = FinishReason.STOP

    monkeypatch.setattr(serve_common, "submit_request", submit)

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "max_tokens": 1,
            "messages": [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "my_func_1",
                                "arguments": '{"newText": "unterminated',  # bad: truncated
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": "tool error",
                },
            ],
        },
    )

    assert response.status_code == 200
    messages = formatter.calls[0]
    assert messages[0]["tool_calls"][0]["function"]["arguments"] == {
        "_raw": '{"newText": "unterminated'
    }
    # The tool result stays paired with the call it answers.
    assert messages[1]["tool_call_id"] == "call_1"


def test_broken_tool_call_history_is_replayed_in_responses_api(monkeypatch):
    """
    A replayed history whose tool-call arguments are not valid JSON is served
    instead of rejected, so one broken turn does not end the conversation.

    This test is for the /v1/responses endpoint.
    """

    formatter = RecordingFormatter()
    client = create_client(monkeypatch, max_seq_len=4096, formatter=formatter)
    # Test with GLM parser
    monkeypatch.setattr(
        tool_call_utils,
        "get_tool_parser_cls",
        lambda: tool_call_utils._registere_parsers["GLM47ToolParser"],
    )

    real_from_request_params = responses_api.UserRequest.from_request_params

    def from_params_with_static_stream(params):
        user_req = real_from_request_params(params)
        user_req.async_stream = StaticAsyncStream([("ok", False, (None, None))])
        user_req.finish_reason = FinishReason.STOP
        return user_req

    monkeypatch.setattr(
        responses_api.UserRequest,
        "from_request_params",
        from_params_with_static_stream,
    )

    async def submit(_request):
        return None

    monkeypatch.setattr(serve_common, "submit_request", submit)

    response = client.post(
        "/v1/responses",
        json={
            "model": "test-model",
            "max_output_tokens": 1,
            "input": [
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "my_func_1",
                    "arguments": '{"newText": "unterminated',
                }
            ],
        },
    )

    assert response.status_code == 200
    messages = formatter.calls[0]
    assert messages[0]["tool_calls"][0]["function"]["arguments"] == {
        "_raw": '{"newText": "unterminated'
    }


def post_completion(client):
    return client.post(
        "/v1/completions",
        json={
            "model": "test-model",
            "prompt": "too long",
            "max_tokens": 1,
            "min_batch_size": 7,
        },
    )


def test_oversized_completion_prompt_returns_bad_request(monkeypatch):
    client = create_client(monkeypatch)

    response = post_completion(client)

    assert response.status_code == 400
    assert response.json() == {
        "detail": "prompt length(5) cannot be greater than max_seq_len(4)"
    }

    assert serve_common.min_batch_size == 1


def test_oversized_messages_prompt_returns_bad_request(monkeypatch):
    """Anthropic /v1/messages keeps its own error envelope."""
    client = create_client(monkeypatch)

    response = client.post(
        "/v1/messages",
        json={
            "model": "test-model",
            "max_tokens": 1,
            "messages": [{"role": "user", "content": "too long"}],
        },
    )

    assert response.status_code == 400
    assert response.json() == {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": "prompt length(5) cannot be greater than max_seq_len(4)",
        },
    }


def test_oversized_responses_prompt_returns_bad_request(monkeypatch):
    """Responses /v1/responses keeps its own error envelope."""
    client = create_client(monkeypatch)

    response = client.post(
        "/v1/responses",
        json={
            "model": "test-model",
            "max_output_tokens": 1,
            "input": [{"role": "user", "content": "too long"}],
        },
    )

    assert response.status_code == 400
    assert response.json() == {
        "error": {
            "message": "prompt length(5) cannot be greater than max_seq_len(4)",
            "type": "invalid_request_error",
            "param": None,
            "code": None,
        },
    }


def test_oversized_complete_prompt_returns_bad_request(monkeypatch):
    """The legacy Anthropic /v1/complete path is a 400 too, not a 500."""
    client = create_client(monkeypatch)

    response = client.post(
        "/v1/complete",
        json={
            "model": "test-model",
            "prompt": "too long",
            "max_tokens_to_sample": 1,
        },
    )

    assert response.status_code == 400
    assert response.json() == {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": "prompt length(5) cannot be greater than max_seq_len(4)",
        },
    }


def test_complete_uses_tokenizer_encode_not_the_inner_model(monkeypatch):
    """/v1/complete must tokenize through Backend.tokenizer.encode().

    It used to call Backend.tokenizer.model.encode(text,
    add_special_tokens=False). That only works when the backend tokenizer is
    TokenizerHF; the tiktoken Tokenizer exposes a tiktoken.Encoding as .model,
    which has no add_special_tokens argument, so the call raised TypeError and
    was swallowed into a vague "Tokenize error" 400. Routing through the
    tokenizer's own encode() also keeps the long-input splitting that
    tokenizer.py does before handing substrings to tiktoken.
    """
    monkeypatch.setattr(_DummyInnerTokenizer, "encode_calls", 0)
    client = create_client(monkeypatch)

    response = client.post(
        "/v1/complete",
        json={
            "model": "test-model",
            "prompt": "too long",
            "max_tokens_to_sample": 1,
        },
    )

    assert response.status_code == 400
    assert response.json()["error"]["message"].startswith("prompt length(")
    assert _DummyInnerTokenizer.encode_calls == 0
