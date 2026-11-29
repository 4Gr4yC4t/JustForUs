"""Bounded conversation-context assembly for the context mode.

The :class:`ContextManager` is the single owner of message selection, reply-chain
inclusion, the model-assisted sufficiency loop, and transcript rendering. Model
adapters (:class:`ai_client.AIClient`) never fetch Telegram history themselves;
they only receive the prebuilt transcript string produced here.

Implements TS-04 — Conversation History and Context Management.
"""

from __future__ import annotations

import logging
import time

from ai_client import AIClient, AIError, TokenUsage, ZERO_USAGE
from config import Settings
from history import ChatHistory, ChatMessage
from utils import estimate_tokens, format_transcript

logger = logging.getLogger(__name__)


class ContextManager:
    """Assemble a bounded transcript of recent chat context for one request.

    The manager is stateless: it holds only references to configuration and the
    AI client. History is supplied per request so a single instance can serve
    every chat.
    """

    def __init__(self, settings: Settings, ai: AIClient) -> None:
        self._settings = settings
        self._ai = ai

    def _within_age(self, message: ChatMessage, now: float) -> bool:
        max_age = self._settings.context_max_age_seconds
        if max_age <= 0:
            return True
        # created_at <= 0 means "timestamp unknown" (for example a synthetic
        # test message); include it rather than drop it.
        if message.created_at <= 0:
            return True
        return now - message.created_at <= max_age

    def _is_full(self, context: str) -> bool:
        if len(context) >= self._settings.context_max_chars:
            return True
        return estimate_tokens(context) >= self._settings.context_max_tokens

    async def build(
        self,
        *,
        chat_id: int,
        trigger_message_id: int,
        reply_chain: list[ChatMessage],
        prompt: str,
        author: str,
        user_id: int | None,
        history: ChatHistory,
    ) -> tuple[str, TokenUsage]:
        """Assemble the context transcript for a single context-mode request.

        Returns ``(context, usage)`` where ``usage`` is the token usage consumed
        by any model-assisted sufficiency checks, so the caller can account it
        against daily quotas (TS-06).
        """
        now = time.time()
        usage = ZERO_USAGE
        candidates = [
            message
            for message in history.before(chat_id, trigger_message_id)
            if self._within_age(message, now)
        ]
        if len(candidates) > self._settings.context_max_messages:
            candidates = candidates[-self._settings.context_max_messages :]

        selected: dict[int, ChatMessage] = {}

        # A direct reply is strong context; include the whole reply chain first.
        for message in reply_chain:
            selected[message.message_id] = message

        def render() -> str:
            ordered = [selected[key] for key in sorted(selected)]
            return format_transcript(
                ordered,
                max_chars=self._settings.context_max_chars,
                max_tokens=self._settings.context_max_tokens,
            )

        # Without the AI check, just take the most recent messages.
        if not self._settings.context_check_with_ai:
            for message in candidates:
                selected.setdefault(message.message_id, message)
            return render(), usage

        async def is_enough() -> bool:
            nonlocal usage
            context = render()
            if not context:
                return False
            try:
                sufficient, check_usage = await self._ai.is_context_sufficient(
                    prompt, author, context, user_id=user_id, chat_id=chat_id
                )
            except AIError:
                # If the check fails, stop checking and let the main request try.
                logger.exception("Context sufficiency check failed; using what we have")
                return True
            usage = usage + check_usage
            return sufficient

        # The reply chain alone may already answer the question.
        if selected and await is_enough():
            return render(), usage

        # Otherwise walk backwards from the newest message. After each chunk we
        # ask the model whether the accumulated context is sufficient.
        remaining = list(reversed(candidates))  # newest first
        rounds = 0

        while remaining and rounds < self._settings.context_max_check_rounds:
            chunk = remaining[: self._settings.context_chunk_size]
            remaining = remaining[self._settings.context_chunk_size :]
            for message in chunk:
                selected.setdefault(message.message_id, message)

            rounds += 1
            context = render()
            if self._is_full(context):
                break
            if await is_enough():
                break

        return render(), usage
