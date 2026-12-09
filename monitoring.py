"""Security monitoring and anomaly detection (TS-10).

Records the minimum necessary per-request metadata in memory (no database,
matching the repository's philosophy), emits a structured log line per request
that never includes message content or credentials, and raises configured
anomaly alerts. Administrative reporting is exposed through the owner-only
``/stats`` command.

Full conversation content is never logged by default, and no credential ever
appears in a log line or in a recorded event.
"""

from __future__ import annotations

import itertools
import logging
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

_request_counter = itertools.count(1)


def new_request_id() -> str:
    """A process-unique request id (monotonic + millisecond timestamp)."""
    return f"req-{int(time.time() * 1000)}-{next(_request_counter):06d}"


@dataclass(frozen=True)
class RequestRecord:
    """Minimum necessary metadata for one request. Never contains content."""

    request_id: str
    user_id: int | None
    chat_id: int | None
    model: str
    provider: str
    started_at: float
    completed_at: float
    status: str = "completed"  # "completed" | "rejected" | "failed"
    reason: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost: float | None = None
    actual_cost: float | None = None
    context_chars: int | None = None
    context_messages: int | None = None
    injection_outcome: str | None = None
    rate_limit_reason: str | None = None
    budget_reason: str | None = None
    task_category: str | None = None
    route: str | None = None
    input_type: str | None = None
    detected_format: str | None = None
    input_bytes: int | None = None
    output_bytes: int | None = None

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.completed_at - self.started_at)


@dataclass(frozen=True)
class Alert:
    """A configured anomaly that was detected."""

    name: str
    detail: str
    at: float


@dataclass(frozen=True)
class AnomalyThresholds:
    """Configurable anomaly thresholds. A non-positive value disables a rule."""

    max_requests_per_minute: float = 0.0
    max_error_rate: float = 0.0
    max_injection_rate: float = 0.0
    max_cost_per_minute: float = 0.0


class MetricsStore:
    """Bounded in-memory ring buffer of :class:`RequestRecord` (retention)."""

    def __init__(self, max_events: int = 1000) -> None:
        self._events: deque[RequestRecord] = deque(maxlen=max(1, max_events))

    def add(self, record: RequestRecord) -> None:
        self._events.append(record)

    def recent(self, limit: int | None = None) -> list[RequestRecord]:
        events = list(self._events)
        return events[-limit:] if limit else events

    def __len__(self) -> int:
        return len(self._events)

    def clear(self) -> None:
        self._events.clear()


def summarize(records: list[RequestRecord]) -> dict:
    """Aggregate request metadata by status, model, user, and chat."""
    totals = {
        "requests": len(records),
        "input_tokens": 0,
        "output_tokens": 0,
        "estimated_cost": 0.0,
        "actual_cost": 0.0,
    }
    by_status: Counter = Counter()
    by_model: dict[str, dict] = defaultdict(
        lambda: {"requests": 0, "input_tokens": 0, "output_tokens": 0, "actual_cost": 0.0}
    )
    by_user: dict[int, dict] = defaultdict(
        lambda: {"requests": 0, "input_tokens": 0, "output_tokens": 0, "actual_cost": 0.0}
    )
    by_chat: dict[int, dict] = defaultdict(
        lambda: {"requests": 0, "input_tokens": 0, "output_tokens": 0, "actual_cost": 0.0}
    )

    for record in records:
        input_tokens = record.input_tokens or 0
        output_tokens = record.output_tokens or 0
        actual_cost = record.actual_cost or 0.0

        totals["input_tokens"] += input_tokens
        totals["output_tokens"] += output_tokens
        totals["actual_cost"] += actual_cost
        if record.estimated_cost:
            totals["estimated_cost"] += record.estimated_cost

        by_status[record.status] += 1
        for bucket in (by_model[record.model],):
            bucket["requests"] += 1
            bucket["input_tokens"] += input_tokens
            bucket["output_tokens"] += output_tokens
            bucket["actual_cost"] += actual_cost
        if record.user_id is not None:
            user = by_user[record.user_id]
            user["requests"] += 1
            user["input_tokens"] += input_tokens
            user["output_tokens"] += output_tokens
            user["actual_cost"] += actual_cost
        if record.chat_id is not None:
            chat = by_chat[record.chat_id]
            chat["requests"] += 1
            chat["input_tokens"] += input_tokens
            chat["output_tokens"] += output_tokens
            chat["actual_cost"] += actual_cost

    return {
        "totals": totals,
        "by_status": dict(by_status),
        "by_model": dict(by_model),
        "by_user": dict(by_user),
        "by_chat": dict(by_chat),
    }


class AnomalyDetector:
    """Sliding-window anomaly rules with a per-rule alert cooldown."""

    def __init__(
        self,
        thresholds: AnomalyThresholds,
        *,
        window_seconds: float = 60.0,
        alert_cooldown_seconds: float = 60.0,
        min_samples: int = 5,
    ) -> None:
        self._thresholds = thresholds
        self._window_seconds = max(1.0, window_seconds)
        self._alert_cooldown_seconds = max(0.0, alert_cooldown_seconds)
        self._min_samples = max(1, min_samples)
        self._last_alert_at: dict[str, float] = {}

    def check(
        self, record: RequestRecord, records: list[RequestRecord]
    ) -> list[Alert]:
        now = record.completed_at
        window = [
            r for r in records if now - r.completed_at <= self._window_seconds
        ]
        if len(window) < self._min_samples:
            return []

        alerts: list[Alert] = []
        threshold = self._thresholds

        if threshold.max_requests_per_minute > 0:
            rate = len(window) / self._window_seconds * 60.0
            if rate > threshold.max_requests_per_minute:
                self._emit(alerts, "high_request_rate", f"{rate:.1f}/min", now)

        if threshold.max_error_rate > 0:
            errors = sum(1 for r in window if r.status != "completed")
            if errors / len(window) > threshold.max_error_rate:
                self._emit(
                    alerts, "high_error_rate", f"{errors}/{len(window)}", now
                )

        if threshold.max_injection_rate > 0:
            injected = sum(1 for r in window if r.injection_outcome == "blocked")
            if injected / len(window) > threshold.max_injection_rate:
                self._emit(
                    alerts, "high_injection_rate", f"{injected}/{len(window)}", now
                )

        if threshold.max_cost_per_minute > 0:
            cost = sum(
                (r.actual_cost if r.actual_cost is not None else r.estimated_cost or 0.0)
                for r in window
            )
            cost_rate = cost / self._window_seconds * 60.0
            if cost_rate > threshold.max_cost_per_minute:
                self._emit(alerts, "high_cost", f"{cost_rate:.6f}/min", now)

        return alerts

    def _emit(self, alerts: list[Alert], name: str, detail: str, now: float) -> None:
        last = self._last_alert_at.get(name)
        if last is not None and now - last < self._alert_cooldown_seconds:
            return
        self._last_alert_at[name] = now
        alerts.append(Alert(name=name, detail=detail, at=now))


class Monitor:
    """Record, aggregate, and alert on request metadata (TS-10)."""

    def __init__(
        self,
        *,
        model: str,
        provider: str,
        max_events: int = 1000,
        thresholds: AnomalyThresholds = AnomalyThresholds(),
        window_seconds: float = 60.0,
        alert_cooldown_seconds: float = 60.0,
    ) -> None:
        self._model = model
        self._provider = provider
        self._store = MetricsStore(max_events)
        self._detector = AnomalyDetector(
            thresholds,
            window_seconds=window_seconds,
            alert_cooldown_seconds=alert_cooldown_seconds,
        )
        self._alerts: deque[Alert] = deque(maxlen=200)

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return self._provider

    def tracker(self, *, user_id: int | None, chat_id: int | None) -> RequestTracker:
        return RequestTracker(self, user_id=user_id, chat_id=chat_id)

    def record(self, record: RequestRecord) -> None:
        self._store.add(record)
        self._log_record(record)
        for alert in self._detector.check(record, self._store.recent()):
            logger.warning("monitor alert name=%s detail=%s", alert.name, alert.detail)
            self._alerts.append(alert)

    def summary(self) -> dict:
        return summarize(self._store.recent())

    def recent(self, limit: int | None = None) -> list[RequestRecord]:
        return self._store.recent(limit)

    def alerts(self) -> list[Alert]:
        return list(self._alerts)

    def clear(self) -> None:
        self._store.clear()
        self._alerts.clear()

    @staticmethod
    def _log_record(record: RequestRecord) -> None:
        # Metadata only — never message content or credentials.
        logger.info(
            "request id=%s user=%s chat=%s model=%s provider=%s status=%s "
            "duration=%.3f in=%s out=%s est_cost=%s act_cost=%s context_chars=%s "
            "task=%s route=%s input_type=%s format=%s in_bytes=%s out_bytes=%s",
            record.request_id,
            record.user_id,
            record.chat_id,
            record.model,
            record.provider,
            record.status,
            record.duration_seconds,
            record.input_tokens,
            record.output_tokens,
            _fmt_cost(record.estimated_cost),
            _fmt_cost(record.actual_cost),
            record.context_chars,
            record.task_category,
            record.route,
            record.input_type,
            record.detected_format,
            record.input_bytes,
            record.output_bytes,
        )


def _fmt_cost(value: float | None) -> str:
    return f"{value:.6f}" if value is not None else "-"


class RequestTracker:
    """Mutable builder that finalizes a request into a :class:`RequestRecord`."""

    __slots__ = ("_monitor", "request_id", "user_id", "chat_id", "started_at")

    def __init__(self, monitor: Monitor, *, user_id: int | None, chat_id: int | None):
        self._monitor = monitor
        self.request_id = new_request_id()
        self.user_id = user_id
        self.chat_id = chat_id
        self.started_at = time.time()

    def finish(self, *, status: str, **fields) -> RequestRecord:
        """Build and record the completed request. Returns the record."""
        record = RequestRecord(
            request_id=self.request_id,
            user_id=self.user_id,
            chat_id=self.chat_id,
            model=self._monitor.model,
            provider=self._monitor.provider,
            started_at=self.started_at,
            completed_at=time.time(),
            status=status,
            **fields,
        )
        self._monitor.record(record)
        return record
