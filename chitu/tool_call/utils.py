# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

import json
import logging
import functools
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterable,
    AsyncGenerator,
    Collection,
    TypeVar,
)

from .abstract_parser import (
    AbstractToolParser,
    JsonMessageToolParserMixin,
    PatchTemplateToolParserMixin,
)
from .type_def import ChoiceDelta, ToolCallParams, ResponseFormatParams
from .grammar.utils import build_response_format_grammar
from .dummy_parser import DummyToolParser
from chitu.global_vars import get_global_args
from chitu.output_parser import (
    OutputState,
    DELIMITER_STATES,
    REASONING_OUTPUT_STATES,
)

if TYPE_CHECKING:
    from chitu.async_stream import AsyncDataStream

logger = logging.getLogger(__name__)

_registere_parsers: dict[str, type[AbstractToolParser]] = {}

T = TypeVar("T")


def register(cls: T) -> T:
    assert issubclass(cls, AbstractToolParser)
    _registere_parsers[cls.__name__] = cls
    return cls


@functools.cache
def get_tool_parser_cls() -> type[AbstractToolParser]:
    args = get_global_args()
    name = getattr(args.models, "tool_parser", "MISSING")
    cls = _registere_parsers.get(name, DummyToolParser)
    logger.info(f"using tool parser {cls.__name__} from config {repr(name)}")
    return cls


class StreamAdapter:
    def __init__(self, stream: AsyncIterable[tuple[str, OutputState, tuple[Any, Any]]]):
        self.stream = aiter(stream)
        self.chunk = None
        self.not_end = True
        self.delivered = False  # current chunk already handed to a consumer

    async def filtered(self, states: Collection[OutputState]):
        """Yield the text of chunks classified in ``states``.

        A chunk in another text state stops the generator and stays pending,
        so the next phase (reasoning / output) can pick it up. Structural
        chunks (delimiter markers) never carry text (``AsyncDataStream``
        keeps structural token ids out of the decode buffer), so they are
        consumed transparently in any phase instead of blocking the stream
        forever. Empty chunks are skipped for the same reason: parsers
        would no-op on them.
        """
        while self.not_end:
            if self.chunk:
                chunk_state = self.chunk[1]
                if chunk_state not in states and chunk_state not in DELIMITER_STATES:
                    return
                if self.chunk[0] and not self.delivered:
                    self.delivered = True
                    yield self.chunk[0]
            try:
                self.chunk = await anext(self.stream)
                self.delivered = False
            except StopAsyncIteration:
                self.not_end = False

    def wrap(self, content: ChoiceDelta):
        assert self.chunk is not None
        return content, self.chunk[1], self.chunk[2]


def _warning_snippet(text: str, limit: int = 200) -> str:
    """The text as a warning message shows it, truncated to keep the log
    line sane."""
    return text if len(text) <= limit else text[:limit] + "..."


def warn_unparsed_tool_channel_text(text: str, *, request_id: str | None = None):
    logger.warning_once(
        "Request %s: the model emitted text into the tools channel, but no "
        "tool parser is active for the request; the text is appended to the "
        "content: %r",
        request_id,
        _warning_snippet(text),
    )


def warn_plain_tool_channel_text(text: str, *, request_id: str | None = None):
    logger.warning_once(
        "Request %s: the tools channel contains plain text outside tool "
        "calls; the text is appended to the content: %r",
        request_id,
        _warning_snippet(text),
    )


async def parse_stream_by_parser(
    stream: "AsyncDataStream",
    parser: AbstractToolParser,
    *,
    request_id: str | None = None,
) -> AsyncGenerator[tuple[ChoiceDelta, OutputState, tuple[Any, Any]], None]:
    # What reaches the text-level tool parser is decided by the token layer:
    # - a classic model has ONE output region, so the parser receives all of
    #   its text (OUTPUT_OR_TOOL) and splits content vs tool calls itself;
    #   its plain-text returns are the normal content, not an anomaly.
    # - a separated model's regions are already split at token level, so the
    #   response text (OUTPUT) is content as-is and ONLY the tools channel
    #   (TOOL) goes to the parser — tool-call-looking text in the response
    #   body stays text. Plain text the parser then returns from the channel
    #   is anomalous and warned about; it still flows to the serve layer as
    #   content.
    # Structural chunks (delimiter markers) never carry text and pass
    # transparently through every phase.
    separated = stream.output_parser.params.separated_tool_calling
    adapter = StreamAdapter(stream)

    def warn_plain_text(delta: ChoiceDelta):
        # Only a separated model's tools channel can hold anomalous plain
        # text (a classic model's parser content is its normal text split);
        # warning_once emits it a single time however many deltas carry it.
        if separated and delta.content:
            warn_plain_tool_channel_text(delta.content, request_id=request_id)

    while adapter.not_end:
        async for chunk in adapter.filtered(REASONING_OUTPUT_STATES):
            yield adapter.wrap(ChoiceDelta(reasoning_content=chunk))
        if separated:
            async for chunk in adapter.filtered((OutputState.OUTPUT,)):
                yield adapter.wrap(ChoiceDelta(content=chunk))
            parser_states = (OutputState.TOOL,)
        else:
            parser_states = (OutputState.OUTPUT_OR_TOOL,)
        try:
            async for item in parser.parse_stream(adapter.filtered(parser_states)):
                if isinstance(item, ChoiceDelta):
                    warn_plain_text(item)
                    yield adapter.wrap(item)
                else:
                    async for chunk in item:
                        warn_plain_text(chunk)
                        yield adapter.wrap(chunk)
        except Exception:
            # A tool-call parse failure must never drop the response (and its
            # usage): log it and pass the rest of the output through as content.
            logger.exception(
                "tool parser %s failed; passing remaining output through as content",
                type(parser).__name__,
            )
            async for chunk in adapter.filtered(parser_states):
                yield adapter.wrap(ChoiceDelta(content=chunk))


def safe_parse_string(parser: AbstractToolParser, content: str):
    """``parser.parse_string`` that falls back to plain content on failure."""
    try:
        return parser.parse_string(content)
    except Exception:
        logger.exception(
            "tool parser %s failed on a full response; returning it as content",
            type(parser).__name__,
        )
        return content, []


class InvalidToolCallArgumentsError(ValueError):
    """Raised when a tool call in the message history cannot be rendered.

    Chat templates may iterate ``tool_calls[].function.arguments`` as a mapping,
    so the OpenAI-format JSON string must be parsed into an object before
    templating. A tool call whose ``function`` is not an object cannot be
    rendered and is rejected as an invalid request (HTTP 400) instead of a
    server error (HTTP 500). Unparsable ``arguments`` are replayed instead of
    rejected, see ``_arguments_as_mapping``.
    """


# Key under which tool-call arguments that are not a JSON object are replayed.
# Chat templates iterate ``arguments`` as a mapping, so the original text has
# to travel as a value. ``_raw`` is the same sentinel the response side uses
# when the arguments cannot be decoded (see
# ``anthropic_api.tool_calls_to_anthropic_blocks``).
_RAW_ARGUMENTS_KEY = "_raw"


def _arguments_as_mapping(arguments: Any) -> dict:
    """Turn OpenAI-style tool-call arguments into something a template can iterate.

    A JSON object passes through unchanged, and a call without arguments
    becomes ``{}``. Anything else is carried as ``{"_raw": <original text>}``.
    The history may contain a tool call that the server itself truncated at
    ``max_tokens`` and the client replayed verbatim, so rejecting the request
    would make the rest of the conversation unusable; dropping the text would
    hide what the model produced.
    """
    if isinstance(arguments, dict):
        return arguments
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments, ensure_ascii=False)
    if not arguments.strip():
        return {}
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        return {_RAW_ARGUMENTS_KEY: arguments}
    return parsed if isinstance(parsed, dict) else {_RAW_ARGUMENTS_KEY: arguments}


def adjust_message_for_tool_calls(message: list):
    """Make assistant ``tool_calls[].function.arguments`` a mapping for templates.

    The OpenAI API carries ``arguments`` as a JSON string, but chat templates
    for ``JsonMessageToolParserMixin`` parsers (e.g. GLM-5.x calls
    ``tc.arguments.items()``) expect a mapping. Parse the string for those
    parsers. Other parsers, such as DeepSeek's DSV32/DSV4 encoders, expect the
    original JSON string. A dict is kept as is; invalid text is replayed as
    ``{"_raw": ...}`` so a truncated history does not break the request.
    """
    parser_cls = get_tool_parser_cls()
    if not issubclass(parser_cls, JsonMessageToolParserMixin):
        return message
    for msg_idx, chunk in enumerate(message):
        if not isinstance(chunk, dict):
            continue
        tools = chunk.get("tool_calls") or []
        for call_idx, tool in enumerate(tools):
            function = tool.get("function") if isinstance(tool, dict) else None
            if not isinstance(function, dict):
                raise InvalidToolCallArgumentsError(
                    f"Invalid tool call at messages[{msg_idx}].tool_calls[{call_idx}]: "
                    f"missing or malformed 'function' object."
                )
            function["arguments"] = _arguments_as_mapping(function.get("arguments", ""))
    return message


def patch_chat_template(model):
    parser_cls = get_tool_parser_cls()
    if not issubclass(parser_cls, PatchTemplateToolParserMixin):
        return
    try:
        model.chat_template = parser_cls.patch_chat_template(model.chat_template)
    except Exception:
        logger.exception(f"patch chat template failed, tool call may be incorrect!")


def build_grammar(params: ToolCallParams | ResponseFormatParams):
    if isinstance(params, ResponseFormatParams):
        return build_response_format_grammar(params)
    parser_cls = get_tool_parser_cls()
    return parser_cls.build_grammar(params)
