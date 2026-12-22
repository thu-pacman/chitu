# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from .utils import register
from .abstract_parser import AbstractToolParser

from .grammar import (
    JsonArgValueGrammar,
    PlainTextArgValueGrammar,
    ArgumentGrammar,
    TypeDispatchArgumentGrammar,
    ArgumentsGrammar,
    ToolGrammar,
    TriggeredMultipleToolsGrammar,
    GrammarImplBase,
)

from .parse import (
    FallbackTriggeredParser,
    TriggeredParser,
    SequenceParser,
    ArgNameParser,
    JsonArgValueParser,
    StringArgValueParser,
    TypeDispatchParser,
    NameParser,
    FunctionParser,
    ContentParser,
    ToolParserImplBase,
)


def dsml_grammar(calls: str, prefix: str = "｜DSML｜") -> TriggeredMultipleToolsGrammar:
    argument_string = ArgumentGrammar(
        f'<{prefix}parameter name="{{}}" string="true">{{}}</{prefix}parameter>\n',
        arg_value=PlainTextArgValueGrammar(),
    )
    argument_json = ArgumentGrammar(
        f'<{prefix}parameter name="{{}}" string="false">{{}}</{prefix}parameter>\n',
        arg_value=JsonArgValueGrammar(),
    )
    argument = TypeDispatchArgumentGrammar(
        {"string": argument_string}, default=argument_json
    )
    arguments = ArgumentsGrammar(argument=argument, separator="")
    tool = ToolGrammar(
        f'<{prefix}invoke name="{{}}">\n{{}}</{prefix}invoke>',
        arguments=arguments,
    )
    tag = prefix + calls
    return TriggeredMultipleToolsGrammar(
        f"<{tag}>\n{{}}\n{{}}\n</{tag}>", tool=tool, trigger=f"<{tag}>"
    )


def dsml_parser(calls: str, prefix: str = "｜DSML｜") -> FallbackTriggeredParser:
    arg_type = TypeDispatchParser(
        {"string": SequenceParser("true")}, default=SequenceParser("false")
    )
    arg_value = TypeDispatchParser(
        {"string": StringArgValueParser()}, default=JsonArgValueParser()
    )
    argument = SequenceParser(
        'name="{}" string="{}">{}',
        parsers=[ArgNameParser(), arg_type, arg_value],
    )

    arguments = TriggeredParser(
        f"<{prefix}parameter {{}}</{prefix}parameter>",
        parser=argument,
    )
    tool = SequenceParser('name="{}">\n{}', parsers=[NameParser(), arguments])
    tools = TriggeredParser(
        f"<{prefix}invoke {{}}</{prefix}invoke>",
        parser=FunctionParser(parser=tool),
    )
    tag = prefix + calls
    return FallbackTriggeredParser(
        f"<{tag}>{{}}</{tag}>", parser=tools, outside_parser=ContentParser()
    )


class DeepSeekV32GrammarImpl(GrammarImplBase):
    root_grammar = dsml_grammar("function_calls")
    tool = root_grammar.tool


class DeepSeekV32ParserImpl(ToolParserImplBase):
    root_parser = dsml_parser("function_calls")
    tools = root_parser.parser


@register
class DeepSeekV32ToolParser(
    DeepSeekV32ParserImpl, DeepSeekV32GrammarImpl, AbstractToolParser
):
    pass
