# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""Where a JSON argument value ends, from its string-literal state.

A closing tag inside a JSON string is content; anywhere else it ends the value. So the
only thing the value reader needs from JSON syntax is whether it is inside a string —
quotes and backslashes, not a full parse. The state is carried across pieces, so the
value is read in one streaming pass and the closing tag is left for the caller.

A JSON grammar parse gives the same answer, but it costs several times more: the
grammar has to be compiled once and every character of the value goes through it. This
scanner is a single pass over the text with no compilation, and the value is parsed by
``json.loads`` only where the caller normalizes it.
"""

from typing import Iterator

from .context import ParseContext
from .reader import READ_MORE


class JsonStringState:
    """Whether a text ends inside a JSON string literal, across arbitrary chunks.

    ``feed`` only looks for quotes and backslashes. A backslash that ends a chunk stays
    pending, so an escaped quote split across two chunks does not close the string.
    """

    def __init__(self):
        self.in_string = False
        self._escaped = False

    def feed(self, text: str) -> None:
        for ch in text:
            if self._escaped:
                self._escaped = False
            elif self.in_string and ch == "\\":
                self._escaped = True
            elif ch == '"':
                self.in_string = not self.in_string


def iter_json_value(ctx: ParseContext) -> Iterator[object]:
    """Yield the text of one JSON value, leaving its closing tag for the caller.

    Every piece is yielded as it is read (``READ_MORE`` included), so a streaming caller
    does not buffer the value. A stop tag found while the state is inside a JSON string
    is content: it is consumed and yielded, and reading continues. Otherwise the tag is
    the value's end and stays in the reader for the enclosing parser to consume.
    """
    state = JsonStringState()
    reader = ctx.reader
    while True:
        text, tag, need_more = reader.take()
        if text:
            state.feed(text)
            yield text
        if need_more:
            yield READ_MORE
            continue
        if tag is None:
            if not text:
                return
            continue
        if not state.in_string:
            return
        if not reader.consume_stop(tag):
            return
        state.feed(tag)
        yield tag
