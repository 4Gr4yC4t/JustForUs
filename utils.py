"""Small helpers shared by the bot and its tests."""

from __future__ import annotations

import re
import time
from collections.abc import Iterable
from dataclasses import dataclass

from history import ChatMessage

# Matches "/nc", "/reset", "/image", "/video", "/file", "/search", "/audio",
# "/speech", "/ai", or "/ac" (all-context) at the start of the message or
# after whitespace. The optional "@BotName" suffix is supported for groups with
# several bots.
COMMAND_RE = re.compile(
    r"(?:^|\s)/(nc|reset|image|video|file|search|audio|speech|ai|ac)(?:@([A-Za-z0-9_]+))?(?=\s|$)",
    re.IGNORECASE,
)

# Matches an "@username" mention anywhere in the message.
MENTION_RE = re.compile(r"@([A-Za-z0-9_]+)")

TELEGRAM_MESSAGE_LIMIT = 4096
MAX_SINGLE_MESSAGE_CHARS = 4000


@dataclass(frozen=True)
class Trigger:
    mode: str  # "ai", "nc", "reset", "image", "video", "file", "search", "audio", "speech" or "ai"
    prompt: str


def _strip_mention(text: str, bot_username: str | None) -> str:
    """Remove ``@botusername`` (and a trailing punctuation mark) from *text*."""
    if not bot_username:
        return text.strip()
    pattern = re.compile(r"@" + re.escape(bot_username) + r"[,:!?]?", re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", pattern.sub(" ", text)).strip()


def parse_trigger(
    text: str,
    bot_username: str | None = None,
    chat_type: str | None = None,
) -> Trigger | None:
    """Find the first usable trigger in *text*.

    ``/nc`` and ``/reset`` are matched first. An ``@botusername`` mention is the
    context-mode trigger in groups. In a private chat, any non-command message
    is a context-mode trigger.

    A command that mentions a different bot (``/nc@OtherBot``) is skipped so
    multiple bots can share a group.
    """
    for match in COMMAND_RE.finditer(text):
        mention = match.group(2)
        if mention and bot_username and mention.lower() != bot_username.lower():
            continue

        mode = match.group(1).lower()
        if mode == "reset":
            return Trigger(mode=mode, prompt="")
        if mode in {"image", "video", "file", "search", "audio", "speech", "ai", "ac"}:
            after = text[match.end():].strip()
            return Trigger(mode=mode, prompt=after)

        after = text[match.end() :].strip()
        before = text[: match.start()].strip()
        # Normally the prompt follows the command. If the command is at the
        # end ("what is this /nc"), fall back to the text before it.
        prompt = after or before
        return Trigger(mode=mode, prompt=prompt)

    for match in MENTION_RE.finditer(text):
        if bot_username and match.group(1).lower() == bot_username.lower():
            return Trigger(mode="ai", prompt=_strip_mention(text, bot_username))

    if chat_type == "private":
        return Trigger(mode="ai", prompt=text.strip())

    return None


def split_message(text: str, limit: int = TELEGRAM_MESSAGE_LIMIT) -> list[str]:
    """Split text into Telegram-sized chunks without cutting lines if possible."""
    if len(text) <= limit:
        return [text]

    parts: list[str] = []
    current = ""

    for line in text.splitlines(keepends=True):
        while len(line) > limit:
            if current:
                parts.append(current.rstrip())
                current = ""
            parts.append(line[:limit])
            line = line[limit:]

        if len(current) + len(line) > limit:
            parts.append(current.rstrip())
            current = line
        else:
            current += line

    if current.strip():
        parts.append(current.rstrip())

    return [part for part in parts if part] or [text[:limit]]


def format_author(message: ChatMessage) -> str:
    """Render an unambiguous author label for a single message.

    Includes the numeric Telegram user ID when known so users with the same
    display name (or spoofed names) cannot be confused, and marks forwarded
    messages with their origin.
    """
    label = message.author or "Unknown"
    if message.user_id is not None:
        label = f"{label} (id {message.user_id})"
    if message.forwarded:
        label = f"{label} [forwarded from {message.forward_origin or 'unknown'}]"
    return label


# Rough characters-per-token ratio used to bound context before the precise
# tokenizer accounting from TS-05 lands.
CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """Coarse token estimate (about 4 characters per token).

    Deliberately cheap and dependency-free; TS-05 replaces this with
    tokenizer-based counting.
    """
    return (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def _format_timestamp(created_at: float) -> str:
    """Render a compact UTC timestamp, or an empty string when unknown.

    ``created_at <= 0`` means the timestamp is unknown (for example a synthetic
    test message) and is omitted rather than rendered as an epoch near 1970.
    """
    if created_at <= 0:
        return ""
    return time.strftime("[%Y-%m-%d %H:%M:%S]", time.gmtime(created_at))


def format_transcript(
    messages: Iterable[ChatMessage],
    max_chars: int,
    max_tokens: int | None = None,
) -> str:
    """Render messages as timestamped "Author: text" lines, newest first.

    Older lines are dropped first when the character budget or the optional
    (coarse, chars/4) token budget is exceeded.
    """
    lines: list[str] = []
    total_chars = 0
    total_tokens = 0

    ordered = sorted(messages, key=lambda message: message.message_id)
    for message in reversed(ordered):
        text = message.text.strip()
        if not text:
            continue
        if len(text) > MAX_SINGLE_MESSAGE_CHARS:
            text = text[:MAX_SINGLE_MESSAGE_CHARS] + " [...]"

        author = format_author(message)
        stamp = _format_timestamp(message.created_at)
        line = f"{stamp} {author}: {text}" if stamp else f"{author}: {text}"

        separator = 1 if lines else 0
        if total_chars + len(line) + separator > max_chars:
            break
        line_tokens = estimate_tokens(line)
        if max_tokens is not None and total_tokens + line_tokens > max_tokens:
            break
        lines.append(line)
        total_chars += len(line) + separator
        total_tokens += line_tokens

    lines.reverse()
    return "\n".join(lines)
