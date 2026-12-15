# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from abc import ABC
from xgrammar.structural_tag import (
    Format,
    JSONSchemaFormat,
    AnyTextFormat,
)


def argument_value_excludes(end: str) -> list[str]:
    """The close-tag excludes for a raw text argument value.

    Some format templates put whitespace in the grammar's closing literal while the
    parser stops at the close tag without it. GLM45's template ends with
    ``</arg_value>\\n`` and its parser stops at ``</arg_value>``; DeepSeekV32/V4
    end with ``</...parameter>\\n`` and their parsers stop at
    ``</...parameter>``. Qwen3Coder's template and parser stop both include the
    leading newline (``\\n</parameter>\\n``); stripping still leaves
    ``</parameter>``, which is a substring of that parser stop. GLM47 and Kimi K3
    have no surrounding whitespace. This covers the raw-text formats that use
    ``PlainTextArgValueGrammar``: GLM45ToolParser, GLM47ToolParser,
    Qwen3CoderToolParser, DeepSeekV32ToolParser, DeepSeekV4ToolParser and
    KimiK3ToolParser. ``JsonArgValueGrammar`` ignores the list because the close
    tag can be JSON string content.
    """
    end = end.strip()
    return [end] if end else []


class AbstractArgValueGrammar(ABC):
    def build(self, arg_schema: dict, *, excludes: list[str] | None = None) -> Format:
        """Build the content format.

        ``excludes`` are substrings the enclosing argument tag forbids in the
        content; ``ArgumentGrammar`` passes its closing literal through
        ``argument_value_excludes`` here. A grammar that can apply them (raw text)
        merges them with its own list. A grammar whose syntax can contain the
        closing tag (JSON strings) ignores them.
        """
        raise NotImplementedError


class JsonArgValueGrammar(AbstractArgValueGrammar):
    def build(self, arg_schema: dict, *, excludes: list[str] | None = None) -> Format:
        # A JSON value may contain the closing tag as string content, so the tag's
        # close cannot be excluded here. The parser knows the value's end from the
        # JSON string state instead.
        return JSONSchemaFormat(json_schema=arg_schema)


class PlainTextArgValueGrammar(AbstractArgValueGrammar):
    """A free-text argument value.

    ``excludes`` are extra substrings forbidden in the value. ``build`` also merges
    the ``excludes`` passed by the enclosing argument tag (its closing literal with
    surrounding whitespace stripped): a raw text value has no escape syntax for the
    close, so allowing it inside the value would leave the grammar with two parses
    and the parser would have to guess. Write the close tag only in the argument
    template; callers list extra forbidden substrings here.
    """

    def __init__(self, *, excludes: list[str] | None = None):
        self.excludes = excludes

    def build(self, arg_schema: dict, *, excludes: list[str] | None = None) -> Format:
        forbidden = list(self.excludes or [])
        for item in excludes or []:
            if item and item not in forbidden:
                forbidden.append(item)
        return AnyTextFormat(excludes=forbidden)
