"""In-memory per-chat message history.

The Telegram Bot API does not expose chat history, so the bot records the
messages it receives and uses that buffer as context for the context mode.

History is intentionally kept in memory: restarting the bot clears it.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ChatMessage:
    message_id: int
    author: str
    text: str
    is_bot: bool = False
    created_at: float = field(default_factory=time.time)
    # -- provenance (TS-02) -------------------------------------------------
    # Numeric Telegram identity so display names (changeable/spoofable) never
    # determine "who said what".
    user_id: int | None = None
    chat_id: int | None = None
    # "text" or "caption".
    content_type: str = "text"
    # Whether the message was forwarded, and the human-readable origin it was
    # forwarded from (e.g. "user Bob (id 2)" or "channel @chan").
    forwarded: bool = False
    forward_origin: str | None = None


class ChatHistory:
    def __init__(self, max_messages_per_chat: int = 300) -> None:
        self._max = max_messages_per_chat
        self._chats: dict[int, deque[ChatMessage]] = defaultdict(
            lambda: deque(maxlen=self._max)
        )

    def add(self, chat_id: int, message: ChatMessage) -> None:
        chat = self._chats[chat_id]
        # Protect against duplicate processing of the same Telegram message.
        if chat and chat[-1].message_id == message.message_id:
            return
        chat.append(message)

    def before(self, chat_id: int, message_id: int) -> list[ChatMessage]:
        """Return messages older than ``message_id``, oldest first."""
        messages = [
            message
            for message in self._chats.get(chat_id, ())
            if message.message_id < message_id
        ]
        messages.sort(key=lambda message: message.message_id)
        return messages

    def clear(self, chat_id: int) -> None:
        self._chats.pop(chat_id, None)
