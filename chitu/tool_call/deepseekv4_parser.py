# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from .utils import register
from .abstract_parser import JsonMessageToolParserMixin
from .deepseekv32_parser import DeepSeekV32ToolParser, dsml_grammar, dsml_parser


@register
class DeepSeekV4ToolParser(DeepSeekV32ToolParser):
    root_grammar = dsml_grammar("tool_calls")
    root_parser = dsml_parser("tool_calls")


@register
class DeepSeekV41ToolParser(DeepSeekV4ToolParser, JsonMessageToolParserMixin):
    """The 1214 chat template inserts a space after every DSML marker."""

    root_grammar = dsml_grammar("calls", prefix="｜DSML｜ ")
    root_parser = dsml_parser("calls", prefix="｜DSML｜ ")
