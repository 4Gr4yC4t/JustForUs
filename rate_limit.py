"""Rate limiting and daily usage quotas (TS-06).

Three independent levels of control — user, chat, and global — each enforcing
request frequency, concurrent generations, and daily token budgets. All state is
kept in memory and resets on restart, matching the repository's dependency-light,
no-database philosophy. This is a deliberate deviation from the spec's
centralized-store note, recorded alongside the TS-04 deviation in the README.

Enforcement happens in synchronous ``reserve``/``release``/``account`` steps so
the check-and-consume operation is atomic in the event loop, the same pattern as
:mod:`spam_guard`. Like every other control in the bot, limits are enforced by
application code — never by the model.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date, datetime
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

# Stable rejection reason codes. Distinct from spam_guard's "busy"/"cooldown"
# so callers and tests can tell *which* limit rejected a request.
REASON_EMERGENCY_SHUTDOWN = "emergency_shutdown"
REASON_USER_RATE_LIMITED = "user_rate_limited"
REASON_CHAT_RATE_LIMITED = "chat_rate_limited"
REASON_GLOBAL_RATE_LIMITED = "global_rate_limited"
REASON_USER_CONCURRENCY = "user_concurrency"
REASON_USER_DAILY_BUDGET = "user_daily_budget"
REASON_CHAT_DAILY_BUDGET = "chat_daily_budget"
REASON_GLOBAL_DAILY_BUDGET = "global_daily_budget"


@dataclass(frozen=True)
class RateLimitDecision:
    """Result of a rate-limit check.

    ``allowed`` is the verdict, ``reason`` a stable code (empty when allowed),
    and ``retry_after`` the seconds until a frequency-limited key may retry
    (``0.0`` when not applicable).
    """

    allowed: bool
    reason: str = ""
    retry_after: float = 0.0


class SlidingWindowLimiter:
    """Sliding-window request frequency per key.

    A request is recorded only when it is accepted, so rejected attempts do not
    consume capacity. Once a request is recorded it always counts — including
    requests that later fail — which is the documented counting policy.
    """

    def __init__(self, requests_per_window: int, window_seconds: float) -> None:
        self._limit = max(0, requests_per_window)
        self._window = max(0.0, window_seconds)
        self._events: dict[int, deque[float]] = defaultdict(deque)

    @property
    def enabled(self) -> bool:
        return self._limit > 0 and self._window > 0

    def _prune(self, key: int, now: float) -> None:
        events = self._events[key]
        cutoff = now - self._window
        while events and events[0] <= cutoff:
            events.popleft()

    def would_allow(self, key: int, *, now: float | None = None) -> tuple[bool, float]:
        """Return ``(allowed, retry_after)`` without consuming a slot."""
        if not self.enabled:
            return True, 0.0
        current = time.monotonic() if now is None else now
        self._prune(key, current)
        events = self._events[key]
        if len(events) >= self._limit:
            retry_after = events[0] + self._window - current
            return False, max(0.0, retry_after)
        return True, 0.0

    def record(self, key: int, *, now: float | None = None) -> None:
        """Consume a slot for an accepted request."""
        if not self.enabled:
            return
        current = time.monotonic() if now is None else now
        self._prune(key, current)
        self._events[key].append(current)


class ConcurrencyLimiter:
    """In-flight generation counter per key."""

    def __init__(self, limit: int) -> None:
        self._limit = max(0, limit)
        self._inflight: dict[int, int] = defaultdict(int)

    @property
    def enabled(self) -> bool:
        return self._limit > 0

    def would_allow(self, key: int) -> bool:
        if not self.enabled:
            return True
        return self._inflight.get(key, 0) < self._limit

    def reserve(self, key: int) -> None:
        if self.enabled:
            self._inflight[key] += 1

    def release(self, key: int) -> None:
        if not self.enabled:
            return
        count = self._inflight.get(key, 0)
        if count <= 1:
            self._inflight.pop(key, None)
        else:
            self._inflight[key] = count - 1


@dataclass
class _DayCounters:
    day: date
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


class DailyQuota:
    """Daily token budget per key, resetting at local midnight in a timezone.

    Input and output tokens are tracked separately for observability, but the
    budget itself is a single combined number (matching TS-06's example table).
    """

    def __init__(self, limit: int, timezone_name: str) -> None:
        self._limit = max(0, limit)
        self._tz = ZoneInfo(timezone_name)
        self._counters: dict[int, _DayCounters] = {}

    @property
    def limit(self) -> int:
        return self._limit

    def _today(self, now_dt: datetime | None) -> date:
        return (now_dt or datetime.now(self._tz)).date()

    def remaining(self, key: int, *, now_dt: datetime | None = None) -> int | None:
        """Remaining combined tokens today, or ``None`` when the quota is disabled."""
        if self._limit <= 0:
            return None
        today = self._today(now_dt)
        counter = self._counters.get(key)
        if counter is None or counter.day != today:
            return self._limit
        return max(0, self._limit - counter.total)

    def add(
        self,
        key: int,
        input_tokens: int,
        output_tokens: int,
        *,
        now_dt: datetime | None = None,
    ) -> None:
        """Debit usage against today's quota. No-op when disabled or non-positive."""
        if self._limit <= 0:
            return
        if input_tokens + output_tokens <= 0:
            return
        today = self._today(now_dt)
        counter = self._counters.get(key)
        if counter is None or counter.day != today:
            counter = _DayCounters(day=today)
            self._counters[key] = counter
        counter.input_tokens += input_tokens
        counter.output_tokens += output_tokens


class RateLimiter:
    """Orchestrate user, chat, and global rate limits and daily token quotas.

    The owner may be exempted from user/chat limits via ``exempt_owner``, but
    the global limits (global request rate, global daily budget) and the
    emergency shutdown always apply — they are owner-enforced global safety
    limits, per the spec.
    """

    def __init__(
        self,
        *,
        user_requests_per_minute: int = 0,
        chat_requests_per_minute: int = 0,
        global_requests_per_minute: int = 0,
        user_max_concurrent: int = 1,
        user_daily_tokens: int = 0,
        chat_daily_tokens: int = 0,
        global_daily_tokens: int = 0,
        timezone_name: str = "UTC",
        exempt_owner: bool = True,
    ) -> None:
        self._user_freq = SlidingWindowLimiter(user_requests_per_minute, 60.0)
        self._chat_freq = SlidingWindowLimiter(chat_requests_per_minute, 60.0)
        self._global_freq = SlidingWindowLimiter(global_requests_per_minute, 60.0)
        self._user_concurrency = ConcurrencyLimiter(user_max_concurrent)
        self._user_daily = DailyQuota(user_daily_tokens, timezone_name)
        self._chat_daily = DailyQuota(chat_daily_tokens, timezone_name)
        self._global_daily = DailyQuota(global_daily_tokens, timezone_name)
        self._exempt_owner = bool(exempt_owner)
        self._emergency_shutdown = False

    @property
    def emergency_shutdown(self) -> bool:
        return self._emergency_shutdown

    def set_emergency_shutdown(self, on: bool) -> None:
        self._emergency_shutdown = bool(on)

    def reserve(
        self,
        user_id: int | None,
        chat_id: int | None,
        *,
        owner: bool = False,
        now: float | None = None,
    ) -> RateLimitDecision:
        """Check every limit and, if allowed, atomically consume the slots.

        Synchronous on purpose (see module docstring). When this returns an
        allowed decision, ``release`` must be called exactly once afterwards.
        """
        if self._emergency_shutdown:
            return RateLimitDecision(False, REASON_EMERGENCY_SHUTDOWN)

        exempt = owner and self._exempt_owner

        if user_id is not None and not exempt:
            if not self._user_concurrency.would_allow(user_id):
                return RateLimitDecision(False, REASON_USER_CONCURRENCY)
            allowed, retry_after = self._user_freq.would_allow(user_id, now=now)
            if not allowed:
                return RateLimitDecision(False, REASON_USER_RATE_LIMITED, retry_after)
            if self._exhausted(self._user_daily, user_id):
                return RateLimitDecision(False, REASON_USER_DAILY_BUDGET)

        if chat_id is not None and not exempt:
            allowed, retry_after = self._chat_freq.would_allow(chat_id, now=now)
            if not allowed:
                return RateLimitDecision(False, REASON_CHAT_RATE_LIMITED, retry_after)
            if self._exhausted(self._chat_daily, chat_id):
                return RateLimitDecision(False, REASON_CHAT_DAILY_BUDGET)

        allowed, retry_after = self._global_freq.would_allow(0, now=now)
        if not allowed:
            return RateLimitDecision(False, REASON_GLOBAL_RATE_LIMITED, retry_after)
        if self._exhausted(self._global_daily, 0):
            return RateLimitDecision(False, REASON_GLOBAL_DAILY_BUDGET)

        # All checks passed — consume slots. No ``await`` has run since the
        # checks above, so this reserve-and-consume is atomic in the event loop.
        if user_id is not None and not exempt:
            self._user_concurrency.reserve(user_id)
            self._user_freq.record(user_id, now=now)
        if chat_id is not None and not exempt:
            self._chat_freq.record(chat_id, now=now)
        self._global_freq.record(0, now=now)

        return RateLimitDecision(True)

    def release(self, user_id: int | None, chat_id: int | None) -> None:
        """Release the concurrency slot reserved by :meth:`reserve`.

        Idempotent for exempt owners and when a slot was never reserved.
        """
        if user_id is not None:
            self._user_concurrency.release(user_id)

    def account(
        self,
        user_id: int | None,
        chat_id: int | None,
        *,
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        """Debit actual token usage against today's quotas."""
        if user_id is not None:
            self._user_daily.add(user_id, input_tokens, output_tokens)
        if chat_id is not None:
            self._chat_daily.add(chat_id, input_tokens, output_tokens)
        self._global_daily.add(0, input_tokens, output_tokens)

    @staticmethod
    def _exhausted(quota: DailyQuota, key: int) -> bool:
        remaining = quota.remaining(key)
        return remaining is not None and remaining <= 0
