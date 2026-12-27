# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from chitu.global_vars import set_global_args
from pydantic import ValidationError

import chitu.serve.responses_api as responses_api
from chitu.encoding_dsv4 import encode_messages as encode_messages_dsv4
from chitu.serve.responses_api import (
    ResponsesCreateRequest,
    ResponsesTextConfig,
    flatten_response_content,
    normalize_response_tools,
    normalize_text_config,
    reasoning_effort_from_request,
    responses_input_to_internal,
)


def _patch_model_name(monkeypatch, name):
    set_global_args(
        OmegaConf.create({"models": {"name": name}}),
        need_ensure=False,
        need_preprocess=False,
    )


class TestResponsesCreateRequest:
    def test_minimal_request(self):
        req = ResponsesCreateRequest(model="test-model", input="hello")
        assert req.model == "test-model"
        assert req.input == "hello"
        assert req.stream is False

    def test_input_required(self):
        with pytest.raises(ValidationError, match="input is required"):
            ResponsesCreateRequest(model="test-model")

    def test_stream_initializes_stream_options(self):
        req = ResponsesCreateRequest(model="test-model", input="hello", stream=True)
        assert req.stream is True
        assert req.stream_options is not None


def test_flatten_response_content_supports_multimodal_placeholders():
    text = flatten_response_content(
        [
            {"type": "input_text", "text": "Describe this"},
            {"type": "input_image", "image_url": "https://example.com/cat.png"},
            {"type": "input_file", "filename": "report.pdf"},
        ]
    )

    assert "Describe this" in text
    assert "[input_image omitted: image_url]" in text
    assert "[input_file omitted: report.pdf]" in text


def test_responses_input_to_internal_supports_tool_roundtrip_items():
    internal = responses_input_to_internal(
        [
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "get_weather",
                "arguments": '{"city":"Paris"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "sunny",
            },
        ]
    )

    assert internal == [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city":"Paris"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
    ]


def test_responses_input_to_internal_reasoning_between_tool_calls():
    call_a = {
        "type": "function_call",
        "call_id": "call_a",
        "name": "get_val",
        "arguments": '{"k":"a"}',
    }
    call_b = {
        "type": "function_call",
        "call_id": "call_b",
        "name": "get_val",
        "arguments": '{"k":"b"}',
    }
    reasoning = {"type": "reasoning", "id": "rs_1", "summary": []}
    out_a = {"type": "function_call_output", "call_id": "call_a", "output": "1"}
    out_b = {"type": "function_call_output", "call_id": "call_b", "output": "2"}
    user = {"type": "message", "role": "user", "content": "Check a and b."}

    baseline = responses_input_to_internal([user, call_a, call_b, out_a, out_b])
    with_reasoning_between = responses_input_to_internal(
        [user, call_a, reasoning, call_b, out_a, out_b]
    )
    with_reasoning_before = responses_input_to_internal(
        [user, reasoning, call_a, call_b, out_a, out_b]
    )

    assert with_reasoning_between == baseline
    assert with_reasoning_before == baseline
    assert [m["role"] for m in with_reasoning_between] == [
        "user",
        "assistant",
        "tool",
        "tool",
    ]
    assert len(with_reasoning_between[1]["tool_calls"]) == 2


def test_responses_input_to_internal_text_and_tool_calls_are_one_message():
    # One assistant turn comes back from the Responses API as a message item
    # followed by function_call items. Codex replays both in the next request.
    user = {"type": "message", "role": "user", "content": "Weather in Paris?"}
    text = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Let me check."}],
    }
    call = {
        "type": "function_call",
        "call_id": "call_1",
        "name": "get_weather",
        "arguments": '{"city":"Paris"}',
    }
    output = {"type": "function_call_output", "call_id": "call_1", "output": "18C"}

    internal = responses_input_to_internal([user, text, call, output])

    assert internal == [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "content": "Let me check.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city":"Paris"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "18C"},
    ]

    # The prompt has no end-of-sentence token between the text and the calls.
    prompt = encode_messages_dsv4(
        messages=internal, thinking_mode="chat", drop_thinking=False
    )
    assert "Let me check.\n\n<｜DSML｜tool_calls>" in prompt


def test_responses_input_to_internal_keeps_answered_turns_apart():
    # Calls after a tool result start a new assistant message; they do not
    # join an assistant message from before the result.
    text = {"type": "message", "role": "assistant", "content": "Checking."}
    call_a = {
        "type": "function_call",
        "call_id": "call_a",
        "name": "get_val",
        "arguments": "{}",
    }
    out_a = {"type": "function_call_output", "call_id": "call_a", "output": "1"}
    call_b = dict(call_a, call_id="call_b")

    internal = responses_input_to_internal([text, call_a, out_a, call_b])

    assert [m["role"] for m in internal] == ["assistant", "tool", "assistant"]
    assert [c["id"] for c in internal[0]["tool_calls"]] == ["call_a"]
    assert [c["id"] for c in internal[2]["tool_calls"]] == ["call_b"]


def test_normalize_response_tools_accepts_flat_shape():
    tools = [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {"type": "object", "properties": {}},
            "strict": True,
        }
    ]
    internal_tools, public_tools, tool_names = normalize_response_tools(tools)

    assert tool_names == {"get_weather": {"name": "get_weather"}}

    assert internal_tools == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    assert public_tools == [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {"type": "object", "properties": {}},
            "strict": True,
        }
    ]


@pytest.mark.parametrize(
    "effort,expected",
    [
        ("none", None),  # thinking disabled -> no header
        # GLM template recognises only "high" (lighter) vs "max" (heavier).
        # OpenAI's ascending scale maps monotonically onto those two tiers.
        ("low", "high"),  # lighter half -> GLM "high"
        ("medium", "high"),
        ("high", "max"),  # heavier half -> GLM "max"
        ("max", "max"),
        ("totally-unknown", "max"),  # unknown values fall through to max
    ],
)
def test_reasoning_effort_from_request_maps_openai_to_glm(
    monkeypatch, effort, expected
):
    _patch_model_name(monkeypatch, "GLM-5.2-FP8")
    request = ResponsesCreateRequest(
        model="m", input="hi", reasoning={"effort": effort}
    )
    assert reasoning_effort_from_request(request) == expected


def test_reasoning_effort_from_request_no_reasoning_block(monkeypatch):
    _patch_model_name(monkeypatch, "GLM-5.2-FP8")
    request = ResponsesCreateRequest(model="m", input="hi")
    assert request.reasoning is None
    assert reasoning_effort_from_request(request) is None


def test_reasoning_effort_unsupported_model_returns_none(monkeypatch):
    _patch_model_name(monkeypatch, "GLM-5.1-FP8")
    request = ResponsesCreateRequest(model="m", input="hi", reasoning={"effort": "max"})
    assert reasoning_effort_from_request(request) is None


def test_normalize_text_config_keeps_json_schema_shape():
    normalized, internal = normalize_text_config(
        ResponsesTextConfig.model_validate(
            {
                "format": {
                    "type": "json_schema",
                    "name": "recipe",
                    "schema": {
                        "type": "object",
                        "properties": {"title": {"type": "string"}},
                        "required": ["title"],
                    },
                    "strict": True,
                }
            }
        )
    )

    assert normalized["format"]["type"] == "json_schema"
    assert normalized["format"]["name"] == "recipe"
    assert internal["schema"]["required"] == ["title"]


@pytest.mark.parametrize(
    "tools",
    [
        [{"type": "function"}],
        [{"type": "function", "name": "sql"}, {"type": "custom", "name": "sql"}],
        [{"type": "custom"}],
        [{"type": "custom", "name": "sql", "format": {"type": "grammar"}}],
    ],
)
def test_invalid_function_and_custom_tools_are_rejected(tools):
    with pytest.raises(ValueError):
        normalize_response_tools(tools)


@pytest.mark.parametrize("description", [False, 0, [], {}])
@pytest.mark.parametrize("tool_type", ["function", "custom", "namespace"])
def test_tool_descriptions_reject_non_string_values(description, tool_type):
    tool = {"type": tool_type, "name": "example", "description": description}
    if tool_type == "namespace":
        tool["tools"] = []
    with pytest.raises(ValueError, match="description must be a string"):
        normalize_response_tools([tool])
