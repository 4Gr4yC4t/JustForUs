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

    def _within_age(self, message: ChatMessage, now: float, max_age: int) -> bool:
        if max_age <= 0:
            return True
        # created_at <= 0 means "timestamp unknown" (for example a synthetic
        # test message); include it rather than drop it.
        if message.created_at <= 0:
            return True
        return now - message.created_at <= max_age

    def _is_full(self, context: str, max_chars: int, max_tokens: int) -> bool:
        if len(context) >= max_chars:
            return True
        return estimate_tokens(context) >= max_tokens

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
        max_messages: int | None = None,
        max_age_seconds: int | None = None,
        max_check_rounds: int | None = None,
        max_tokens: int | None = None,
        max_chars: int | None = None,
        check_sufficiency: bool = True,
    ) -> tuple[str, TokenUsage]:
        """Assemble the context transcript for a single context-mode request.

        The optional ``max_*`` arguments override the global configuration for
        this call (used by the security-profile resolver, TS-11); ``None`` keeps
        the configured value.

        When ``check_sufficiency`` is ``True`` (default), the method iteratively
        builds context and asks the model after each chunk whether the context
        is sufficient. When ``False``, it gathers all available context up to
        the hard limits in a single pass (no extra AI calls).

        Returns ``(context, usage)`` where ``usage`` is the token usage consumed
        by any model-assisted sufficiency checks, so the caller can account it
        against daily quotas (TS-06).
        """
        settings = self._settings
        max_messages = (
            settings.context_max_messages if max_messages is None else max_messages
        )
        max_age_seconds = (
            settings.context_max_age_seconds
            if max_age_seconds is None
            else max_age_seconds
        )
        max_check_rounds = (
            settings.context_max_check_rounds
            if max_check_rounds is None
            else max_check_rounds
        )
        max_tokens = settings.context_max_tokens if max_tokens is None else max_tokens
        max_chars = settings.context_max_chars if max_chars is None else max_chars

        now = time.time()
        usage = ZERO_USAGE
        candidates = [
            message
            for message in history.before(chat_id, trigger_message_id)
            if self._within_age(message, now, max_age_seconds)
        ]
        if len(candidates) > max_messages:
            candidates = candidates[-max_messages:]

        selected: dict[int, ChatMessage] = {}

        # A direct reply is strong context; include the whole reply chain first.
        for message in reply_chain:
            selected[message.message_id] = message

        def render() -> str:
            ordered = [selected[key] for key in sorted(selected)]
            return format_transcript(
                ordered,
                max_chars=max_chars,
                max_tokens=max_tokens,
            )

        # All-context mode: gather everything up to hard limits, no AI checks.
        if not check_sufficiency:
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

        while remaining and rounds < max_check_rounds:
            chunk = remaining[: settings.context_chunk_size]
            remaining = remaining[settings.context_chunk_size :]
            for message in chunk:
                selected.setdefault(message.message_id, message)

            rounds += 1
            context = render()
            if self._is_full(context, max_chars, max_tokens):
                break
            if await is_enough():
                break

        return render(), usage
