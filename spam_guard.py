"""Spam protection: per-chat busy gating, cooldowns, and a global AI cap."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field


@dataclass
class SpamGuard:
    """In-memory request guard for one bot process.

    - While a chat has an accepted request in flight, further prompts are
      rejected instead of queued.
    - Each user has a cooldown that starts when their request finishes.
    - A semaphore limits how many requests may use the AI API at once.
    """

    reject_while_busy: bool = True
    busy_notice_cooldown: float = 15.0
    user_cooldown_seconds: float = 5.0
    max_concurrent_requests: int = 4

    _busy_chats: set[int] = field(default_factory=set, init=False, repr=False)
    _last_notice_at: dict[int, float] = field(
        default_factory=dict, init=False, repr=False
    )
    _last_request_at: dict[int, float] = field(
        default_factory=dict, init=False, repr=False
    )
    _semaphore: asyncio.Semaphore | None = field(default=None, init=False, repr=False)

    def is_busy(self, chat_id: int) -> bool:
        return chat_id in self._busy_chats

    def try_begin(
        self,
        chat_id: int,
        user_id: int | None,
        *,
        now: float | None = None,
    ) -> str | None:
        """Reserve a request slot.

        Returns ``None`` when accepted, or ``"busy"`` / ``"cooldown"`` when the
        prompt should be rejected. This method is synchronous and must stay
        that way so the check-and-reserve step is atomic in the event loop.
        """
        current = time.monotonic() if now is None else now

        if self.reject_while_busy and chat_id in self._busy_chats:
            return "busy"

        if user_id and self.user_cooldown_seconds > 0:
            last_request = self._last_request_at.get(user_id)
            if (
                last_request is not None
                and current - last_request < self.user_cooldown_seconds
            ):
                return "cooldown"

        if self.reject_while_busy:
            self._busy_chats.add(chat_id)

        return None

    def finish(
        self,
        chat_id: int,
        user_id: int | None,
        *,
        now: float | None = None,
    ) -> None:
        """Release the chat and start the user's post-request cooldown."""
        self._busy_chats.discard(chat_id)
        if user_id:
            self._last_request_at[user_id] = time.monotonic() if now is None else now

    def cancel(self, chat_id: int) -> None:
        """Release a chat's busy slot *without* starting a cooldown.

        Used when a request is reserved by :meth:`try_begin` but then rejected by
        a later gate (rate limiting), so the user is not penalized with a
        cooldown for a request that never reached the model.
        """
        self._busy_chats.discard(chat_id)

    def allow_notice(self, chat_id: int, *, now: float | None = None) -> bool:
        """Return True at most once per notice cooldown window per chat."""
        current = time.monotonic() if now is None else now

        if self.busy_notice_cooldown <= 0:
            return True

        last_notice = self._last_notice_at.get(chat_id)
        if (
            last_notice is not None
            and current - last_notice < self.busy_notice_cooldown
        ):
            return False

        self._last_notice_at[chat_id] = current
        return True

    @property
    def semaphore(self) -> asyncio.Semaphore:
        """Lazily create the semaphore inside the running event loop."""
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.max_concurrent_requests)
        return self._semaphore
