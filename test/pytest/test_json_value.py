# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from chitu.tool_call.grammar.argument import ArgumentGrammar
from chitu.tool_call.grammar.arg_value import (
    JsonArgValueGrammar,
    PlainTextArgValueGrammar,
)
from chitu.tool_call.parse.context import ParseContext
from chitu.tool_call.parse.json_value import JsonStringState, iter_json_value
from chitu.tool_call.parse.reader import READ_MORE, Reader
from chitu.tool_call.parse.type_def import ToolsInfo
from xgrammar.structural_tag import AnyTextFormat, JSONSchemaFormat


def _read_value(text: str, tag: str = "</arg_value>"):
    """Run ``iter_json_value`` over the whole string and return (value, reader)."""
    reader = Reader()
    reader.push(text)
    reader.finish()
    ctx = ParseContext(ToolsInfo([]), reader, streaming=False)
    with reader.add_stop(tag, ignore_outer_stop=True):
        pieces = list(iter_json_value(ctx))
    return "".join(piece for piece in pieces if isinstance(piece, str)), reader


def _stream_value(chunks: list[str], tag: str = "</arg_value>"):
    """Drive ``iter_json_value`` chunk by chunk, like ``parse_stream`` does."""
    reader = Reader()
    ctx = ParseContext(ToolsInfo([]), reader, streaming=True)
    reader_iter = iter_json_value(ctx)
    pieces: list[str] = []
    with reader.add_stop(tag, ignore_outer_stop=True):
        for chunk in chunks:
            reader.push(chunk)
            while True:
                try:
                    item = next(reader_iter)
                except StopIteration:
                    return "".join(pieces), reader
                if item is READ_MORE:
                    break
                pieces.append(item)
        reader.finish()
        while True:
            try:
                item = next(reader_iter)
            except StopIteration:
                return "".join(pieces), reader
            if item is READ_MORE:
                raise AssertionError("READ_MORE after the stream ended")
            pieces.append(item)


def test_json_string_state_tracks_quotes_and_escapes():
    state = JsonStringState()
    assert not state.in_string
    state.feed('["')
    assert state.in_string
    state.feed('a\\"b')
    assert state.in_string  # the quote is escaped
    state.feed('"]')
    assert not state.in_string


def test_json_string_state_handles_a_backslash_at_a_chunk_boundary():
    state = JsonStringState()
    state.feed('"a\\')
    state.feed('"')
    assert state.in_string  # the quote was escaped
    state.feed('"')
    assert not state.in_string


def test_json_string_state_is_chunk_boundary_independent():
    value = '{"a": ["x</arg_value>", "a\\"b"]}'
    whole = JsonStringState()
    whole.feed(value)
    assert not whole.in_string
    for size in (1, 2, 3, 5, 7):
        state = JsonStringState()
        for start in range(0, len(value), size):
            state.feed(value[start : start + size])
        assert not state.in_string, size


def test_iter_json_value_leaves_the_end_tag_for_the_caller():
    value, reader = _read_value('["</arg_value>"]</arg_value>tail')
    assert value == '["</arg_value>"]'
    assert reader.at_stop("</arg_value>")


def test_iter_json_value_handles_a_top_level_json_string():
    value, reader = _read_value('"a</arg_value>b"</arg_value>tail')
    assert value == '"a</arg_value>b"'
    assert reader.at_stop("</arg_value>")


def test_iter_json_value_reads_a_non_json_value_up_to_the_tag():
    value, reader = _read_value("soon</arg_value>")
    assert value == "soon"
    assert reader.at_stop("</arg_value>")


def test_iter_json_value_streams_across_token_like_chunks():
    # The first chunk ends with the opening quote of the JSON string; the argument's
    # closing tag is split across two chunks while it is still string content.
    chunks = ['["', "</arg_", 'value>"]', "</arg_value>"]
    value, reader = _stream_value(chunks)
    assert value == '["</arg_value>"]'
    assert reader.at_stop("</arg_value>")


def _argument_template() -> str:
    return "<arg_key>{}</arg_key><arg_value>{}</arg_value>"


def test_plain_text_value_excludes_the_enclosing_end_tag():
    tag = ArgumentGrammar(
        _argument_template(), arg_value=PlainTextArgValueGrammar()
    ).build("k", {"type": "string"})
    assert isinstance(tag.content, AnyTextFormat)
    assert tag.content.excludes == ["</arg_value>"]


def test_plain_text_value_keeps_extra_excludes():
    tag = ArgumentGrammar(
        _argument_template(),
        arg_value=PlainTextArgValueGrammar(excludes=["<|close|>"]),
    ).build("k", {"type": "string"})
    assert tag.content.excludes == ["<|close|>", "</arg_value>"]


def test_plain_text_value_merges_context_excludes():
    fmt = PlainTextArgValueGrammar(excludes=["<|close|>"]).build(
        {}, excludes=["</arg_value>", "<|close|>"]
    )
    assert fmt.excludes == ["<|close|>", "</arg_value>"]


def test_argument_grammar_strips_whitespace_from_the_value_exclude():
    tag = ArgumentGrammar(
        "<arg_key>{}</arg_key>\n<arg_value>{}\nSTOP\n",
        arg_value=PlainTextArgValueGrammar(),
    ).build("k", {"type": "string"})
    assert tag.content.excludes == ["STOP"]


def test_json_value_does_not_exclude_the_end_tag():
    tag = ArgumentGrammar(_argument_template(), arg_value=JsonArgValueGrammar()).build(
        "k", {"type": "array"}
    )
    assert isinstance(tag.content, JSONSchemaFormat)


def _walk_dicts(node):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk_dicts(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk_dicts(value)


def test_glm47_string_arguments_exclude_their_end_tag():
    from chitu.tool_call import ToolCallParams, ToolConfig
    from chitu.tool_call.glm47_parser import GLM47GrammarImpl
    from chitu.tool_call.grammar.utils import process_tool_call_params

    tools = [
        {
            "type": "function",
            "function": {
                "name": "log",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "items": {"type": "array", "items": {"type": "string"}},
                        "note": {"type": "string"},
                    },
                    "required": ["items"],
                },
            },
        }
    ]
    constraint = process_tool_call_params(
        ToolCallParams(
            tools=tools,
            enable_thinking=False,
            config=ToolConfig(choice="required", at_most_one=True),
        )
    )
    tree = GLM47GrammarImpl.tools.build(constraint).model_dump()
    any_text = [node for node in _walk_dicts(tree) if node.get("type") == "any_text"]
    json_values = [
        node for node in _walk_dicts(tree) if node.get("type") == "json_schema"
    ]
    assert any_text
    assert all("</arg_value>" in node["excludes"] for node in any_text)
    assert json_values
    assert all(node["excludes"] == [] for node in json_values)


def test_kimi_k3_permissive_value_excludes_its_end_tag():
    from chitu.tool_call.kimi_k3_parser import (
        ARGUMENT_CLOSE,
        KimiK3PermissiveArgumentGrammar,
    )

    tag = KimiK3PermissiveArgumentGrammar().build("k", {})
    any_text = [
        node for node in _walk_dicts(tag.model_dump()) if node.get("type") == "any_text"
    ]
    assert any_text
    assert any_text[0]["excludes"] == ["<|close|>", ARGUMENT_CLOSE]


def test_raw_string_value_excludes_cover_the_parser_stop_tag():
    from chitu.tool_call.deepseekv32_parser import (
        DeepSeekV32GrammarImpl,
        DeepSeekV32ParserImpl,
    )
    from chitu.tool_call.deepseekv4_parser import (
        DeepSeekV4GrammarImpl,
        DeepSeekV4ParserImpl,
    )
    from chitu.tool_call.glm45_parser import GLM45GrammarImpl, GLM45ParserImpl
    from chitu.tool_call.glm47_parser import GLM47GrammarImpl, GLM47ParserImpl
    from chitu.tool_call.kimi_k3_parser import KimiK3GrammarImpl, KimiK3ParserImpl
    from chitu.tool_call.qwen3_coder_parser import (
        Qwen3CoderGrammarImpl,
        Qwen3CoderParserImpl,
    )

    for name, grammar, parser in (
        ("GLM45", GLM45GrammarImpl, GLM45ParserImpl),
        ("GLM47", GLM47GrammarImpl, GLM47ParserImpl),
        ("Qwen3Coder", Qwen3CoderGrammarImpl, Qwen3CoderParserImpl),
        ("DeepSeekV32", DeepSeekV32GrammarImpl, DeepSeekV32ParserImpl),
        ("DeepSeekV4", DeepSeekV4GrammarImpl, DeepSeekV4ParserImpl),
        ("KimiK3", KimiK3GrammarImpl, KimiK3ParserImpl),
    ):
        argument = grammar.argument.mapping["string"]
        content = argument.build("k", {"type": "string"}).content
        assert isinstance(content, AnyTextFormat), name
        assert argument.end.strip() in parser.arguments.end, name
        assert argument.end.strip() in content.excludes, name
