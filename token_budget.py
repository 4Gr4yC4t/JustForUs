"""Token counting and input-budget enforcement helpers (TS-05).

The :class:`TokenCounter` is the single owner of "how many tokens is this
input?". It prefers the ``tiktoken`` package for a precise count when it is
installed, and otherwise falls back to a conservative characters-per-token
estimate so the bot never depends on a specific tokenizer.

The helpers here are deliberately dependency-light and deterministic: exact
counting is best-effort, but the *enforcement* (truncating context to a budget,
failing closed on an impossible budget) always runs in application code and
never depends on the model or the provider.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

logger = logging.getLogger(__name__)

# Conservative overhead assumed per chat message for role labels and the JSON
# framing the provider adds around every message. Using a slightly high value
# here keeps us from under-counting when a provider's overhead is larger than
# expected.
PER_MESSAGE_OVERHEAD_TOKENS = 4

DEFAULT_CHARS_PER_TOKEN = 4

# cl100k_base is the encoding used by modern OpenAI chat models. It is only a
# best-effort match for arbitrary OpenAI-compatible or locally hosted models,
# which is why the fallback and provider-side ``max_tokens`` remain in place.
_TIKTOKEN_ENCODING = "cl100k_base"

_VALID_BACKENDS = frozenset({"auto", "tiktoken", "chars"})


def _load_tiktoken_encoding():
    """Return a tiktoken ``Encoding``, or ``None`` when tiktoken is unavailable."""
    try:
        import tiktoken
    except ImportError:
        return None
    try:
        return tiktoken.get_encoding(_TIKTOKEN_ENCODING)
    except Exception:
        logger.warning(
            "Could not load tiktoken encoding %r; using the character fallback.",
            _TIKTOKEN_ENCODING,
            exc_info=True,
        )
        return None


class TokenCounter:
    """Count tokens for text and for OpenAI-compatible chat message lists."""

    def __init__(
        self,
        backend: str = "auto",
        chars_per_token: int = DEFAULT_CHARS_PER_TOKEN,
    ) -> None:
        self._chars_per_token = max(1, chars_per_token)

        backend = backend.lower()
        if backend not in _VALID_BACKENDS:
            logger.warning("Unknown token counter backend %r; using 'auto'.", backend)
            backend = "auto"
        self._backend = backend

        self._encoding = None
        if backend == "chars":
            return

        self._encoding = _load_tiktoken_encoding()
        if backend == "tiktoken" and self._encoding is None:
            raise ImportError(
                "TOKEN_COUNTER_BACKEND=tiktoken requires the 'tiktoken' package. "
                "Install it, or set TOKEN_COUNTER_BACKEND=auto to use the "
                "character-based fallback."
            )

    @property
    def exact(self) -> bool:
        """Whether counts come from a real tokenizer (True) or the estimate."""
        return self._encoding is not None

    def count_tokens(self, text: str) -> int:
        """Count the tokens in a single string."""
        if self._encoding is not None:
            return len(self._encoding.encode(text))
        # Conservative fallback: ceil(len / chars_per_token), never zero.
        return (len(text) + self._chars_per_token - 1) // self._chars_per_token

    def count_messages(self, messages: Sequence[dict[str, str]]) -> int:
        """Count the complete input for a list of chat messages.

        Includes each message's content plus a fixed per-message overhead for
        role/framing metadata, as required by TS-05.
        """
        total = 0
        for message in messages:
            total += PER_MESSAGE_OVERHEAD_TOKENS
            content = message.get("content", "")
            if content:
                total += self.count_tokens(str(content))
        return total


def truncate_context_to_tokens(
    context: str,
    max_tokens: int,
    counter: TokenCounter | None = None,
) -> str:
    """Drop the oldest lines of a transcript until it fits ``max_tokens``.

    ``context`` is a newline-joined transcript in oldest-to-newest order, as
    produced by :func:`utils.format_transcript`. Oldest lines (the front) are
    removed first; the newest messages are always kept. Returns the empty string
    when the budget is non-positive or even the newest line exceeds it.
    """
    if max_tokens <= 0 or not context:
        return ""

    counter = counter if counter is not None else TokenCounter()

    keep: list[str] = []
    used = 0
    for line in reversed(context.splitlines()):
        # Reserve one token for the newline that will join this line to the
        # ones kept after it. Charging a full token is exact for tiktoken (a
        # newline is its own token) and a safe over-estimate for the chars
        # fallback, so the re-joined string never exceeds the budget.
        separator = 1 if keep else 0
        line_tokens = counter.count_tokens(line)
        if used + line_tokens + separator > max_tokens:
            break
        keep.append(line)
        used += line_tokens + separator

    keep.reverse()
    return "\n".join(keep)
