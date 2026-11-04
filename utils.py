"""Small helpers shared by the bot and its tests."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from history import ChatMessage

# Matches "/ai" or "/nc" at the start of the message or after whitespace.
# The optional "@BotName" suffix is supported for groups with several bots.
TRIGGER_RE = re.compile(
    r"(?:^|\s)/(ai|nc)(?:@([A-Za-z0-9_]+))?(?=\s|$)",
    re.IGNORECASE,
)

TELEGRAM_MESSAGE_LIMIT = 4096
MAX_SINGLE_MESSAGE_CHARS = 4000


@dataclass(frozen=True)
class Trigger:
    mode: str  # "ai" or "nc"
    prompt: str
    mentioned_bot: str | None


def parse_trigger(text: str, bot_username: str | None = None) -> Trigger | None:
    """Find the first usable ``/ai`` or ``/nc`` trigger in *text*.

    If the trigger mentions a different bot (``/ai@OtherBot``), that trigger is
    skipped so multiple bots can share a group.
    """
    for match in TRIGGER_RE.finditer(text):
        mention = match.group(2)
        if mention and bot_username and mention.lower() != bot_username.lower():
            continue

        mode = match.group(1).lower()
        after = text[match.end() :].strip()
        before = text[: match.start()].strip()
        # Normally the prompt follows the command. If the command is at the
        # end ("what is this /ai"), fall back to the text before it.
        prompt = after or before
        return Trigger(mode=mode, prompt=prompt, mentioned_bot=mention)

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


def format_transcript(messages: Iterable[ChatMessage], max_chars: int) -> str:
    """Render messages as "Author: text" lines, keeping the newest ones.

    Older lines are dropped first when the character budget is exceeded.
    """
    lines: list[str] = []
    total = 0

    ordered = sorted(messages, key=lambda message: message.message_id)
    for message in reversed(ordered):
        text = message.text.strip()
        if not text:
            continue
        if len(text) > MAX_SINGLE_MESSAGE_CHARS:
            text = text[:MAX_SINGLE_MESSAGE_CHARS] + " [...]"

        line = f"{message.author}: {text}"
        separator = 1 if lines else 0
        if total + len(line) + separator > max_chars:
            break
        lines.append(line)
        total += len(line) + separator

    lines.reverse()
    return "\n".join(lines)
