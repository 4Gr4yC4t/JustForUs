"""Environment-based configuration.

Copy ``.env.example`` to ``.env`` and fill in the two empty API variables:

    TELEGRAM_BOT_TOKEN=...
    AI_API_KEY=...
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = _env(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise SystemExit(f"{name} must be an integer, got {raw!r}") from exc
    return max(minimum, value)


def _float_env(name: str, default: float) -> float:
    raw = _env(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise SystemExit(f"{name} must be a number, got {raw!r}") from exc


def _bool_env(name: str, default: bool) -> bool:
    raw = _env(name)
    if not raw:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


def _int_set_env(name: str) -> frozenset[int]:
    """Parse a comma/space-separated list of integers.

    Unset or empty returns an empty frozenset. A malformed value aborts the
    process, since silently ignoring it would quietly open (or close) access.
    """
    raw = _env(name)
    if not raw:
        return frozenset()
    values: set[int] = set()
    for part in raw.replace(",", " ").split():
        try:
            values.add(int(part))
        except ValueError as exc:
            raise SystemExit(
                f"{name} must be a comma/space-separated list of integers, "
                f"got {raw!r}"
            ) from exc
    return frozenset(values)


def _optional_int_env(name: str) -> int | None:
    """Parse an optional integer, returning ``None`` when unset or empty.

    Unlike :func:`_int_env`, the value is not clamped to a positive minimum, so
    it can represent an absent value (``None``) or a negative chat ID.
    """
    raw = _env(name)
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise SystemExit(f"{name} must be an integer, got {raw!r}") from exc


def _str_set_env(name: str, default: frozenset[str]) -> frozenset[str]:
    """Parse a comma/space-separated list of strings into a lowercased set.

    Unset or empty returns *default*. Values are lowercased so chat types such
    as "Private" and "private" compare equal.
    """
    raw = _env(name)
    if not raw:
        return default
    return frozenset(part.lower() for part in raw.replace(",", " ").split())


def _timezone_env(name: str, default: str) -> str:
    """Parse and validate an IANA timezone name, aborting on a bad value.

    A malformed timezone would silently reset daily quotas at the wrong time, so
    it is rejected at startup (fail fast) like other malformed configuration.
    """
    raw = _env(name) or default
    try:
        ZoneInfo(raw)
    except Exception as exc:
        raise SystemExit(f"{name} must be a valid IANA timezone, got {raw!r}") from exc
    return raw


@dataclass(frozen=True)
class Settings:
    telegram_bot_token: str
    ai_api_key: str
    ai_base_url: str
    ai_model: str
    ai_system_prompt: str
    ai_max_tokens: int
    ai_max_input_tokens: int
    ai_max_generation_seconds: float
    input_token_reserve: int
    token_counter_backend: str
    estimate_chars_per_token: int
    ai_temperature: float
    ai_provider: str
    pricing_version: str
    ai_input_price_per_mtok: float
    ai_output_price_per_mtok: float
    ai_cached_input_price_per_mtok: float
    budget_user: float
    budget_chat: float
    budget_global: float
    context_check_with_ai: bool
    context_max_messages: int
    context_chunk_size: int
    context_max_check_rounds: int
    context_max_chars: int
    context_max_tokens: int
    context_max_age_seconds: int
    history_max_messages: int
    reject_while_busy: bool
    busy_notice_cooldown: float
    user_cooldown_seconds: float
    max_concurrent_requests: int
    rate_limit_user_requests_per_minute: int
    rate_limit_chat_requests_per_minute: int
    rate_limit_global_requests_per_minute: int
    rate_limit_user_max_concurrent: int
    rate_limit_user_daily_tokens: int
    rate_limit_chat_daily_tokens: int
    rate_limit_global_daily_tokens: int
    rate_limit_timezone: str
    rate_limit_exempt_owner: bool
    allowed_user_ids: frozenset[int]
    allowed_chat_ids: frozenset[int]
    owner_user_id: int | None
    allowlist_file: str
    require_user_and_chat: bool
    allowlist_reload_seconds: int
    reset_chat_types: frozenset[str]
    prompt_injection_enabled: bool
    prompt_injection_block: bool
    prompt_injection_strip_context: bool
    prompt_injection_max_chars: int
    tool_max_argument_chars: int
    monitor_max_events: int
    monitor_alert_cooldown_seconds: float
    monitor_anomaly_window_seconds: float
    monitor_anomaly_max_requests_per_minute: float
    monitor_anomaly_max_error_rate: float
    monitor_anomaly_max_injection_rate: float
    monitor_anomaly_max_cost_per_minute: float
    log_level: str

    @classmethod
    def from_env(cls) -> Settings:
        token = _env("TELEGRAM_BOT_TOKEN")
        ai_key = _env("AI_API_KEY")

        missing = []
        if not token:
            missing.append("TELEGRAM_BOT_TOKEN")
        if not ai_key:
            missing.append("AI_API_KEY")
        if missing:
            raise SystemExit(
                "Missing required environment variable(s): "
                + ", ".join(missing)
                + ". Copy .env.example to .env and fill them in."
            )

        default_url = "https://api.openai.com/v1"
        default_prompt = (
            "You are a helpful assistant in a Telegram group chat. "
            "Be concise and clear."
        )

        return cls(
            telegram_bot_token=token,
            ai_api_key=ai_key,
            ai_base_url=(_env("AI_BASE_URL") or default_url).rstrip("/"),
            ai_model=_env("AI_MODEL") or "gpt-4o-mini",
            ai_system_prompt=_env("AI_SYSTEM_PROMPT") or default_prompt,
            ai_max_tokens=_int_env("AI_MAX_TOKENS", 1024),
            ai_max_input_tokens=_int_env("AI_MAX_INPUT_TOKENS", 12_000),
            ai_max_generation_seconds=max(
                1.0, _float_env("AI_MAX_GENERATION_SECONDS", 60.0)
            ),
            input_token_reserve=_int_env("INPUT_TOKEN_RESERVE", 500, minimum=0),
            token_counter_backend=_env("TOKEN_COUNTER_BACKEND", "auto").lower(),
            estimate_chars_per_token=_int_env("ESTIMATE_CHARS_PER_TOKEN", 4),
            ai_temperature=_float_env("AI_TEMPERATURE", 0.7),
            ai_provider=_env("AI_PROVIDER") or "default",
            pricing_version=_env("PRICING_VERSION") or "1",
            ai_input_price_per_mtok=max(
                0.0, _float_env("AI_INPUT_PRICE_PER_MTOK", 0.15)
            ),
            ai_output_price_per_mtok=max(
                0.0, _float_env("AI_OUTPUT_PRICE_PER_MTOK", 0.60)
            ),
            ai_cached_input_price_per_mtok=max(
                0.0, _float_env("AI_CACHED_INPUT_PRICE_PER_MTOK", 0.0)
            ),
            budget_user=_float_env("BUDGET_USER", 0.0),
            budget_chat=_float_env("BUDGET_CHAT", 0.0),
            budget_global=_float_env("BUDGET_GLOBAL", 0.0),
            context_check_with_ai=_bool_env("CONTEXT_CHECK_WITH_AI", True),
            context_max_messages=_int_env("CONTEXT_MAX_MESSAGES", 60),
            context_chunk_size=_int_env("CONTEXT_CHUNK_SIZE", 12),
            context_max_check_rounds=_int_env("CONTEXT_MAX_CHECK_ROUNDS", 6),
            context_max_chars=_int_env("CONTEXT_MAX_CHARS", 12_000),
            context_max_tokens=_int_env("CONTEXT_MAX_TOKENS", 2_500),
            context_max_age_seconds=_int_env(
                "CONTEXT_MAX_AGE_SECONDS", 86_400, minimum=0
            ),
            history_max_messages=_int_env("HISTORY_MAX_MESSAGES", 300),
            reject_while_busy=_bool_env("REJECT_WHILE_BUSY", True),
            busy_notice_cooldown=max(0.0, _float_env("BUSY_NOTICE_COOLDOWN", 15.0)),
            user_cooldown_seconds=max(0.0, _float_env("USER_COOLDOWN_SECONDS", 5.0)),
            max_concurrent_requests=_int_env("MAX_CONCURRENT_REQUESTS", 4),
            rate_limit_user_requests_per_minute=_int_env(
                "RATE_LIMIT_USER_REQUESTS_PER_MINUTE", 10, minimum=0
            ),
            rate_limit_chat_requests_per_minute=_int_env(
                "RATE_LIMIT_CHAT_REQUESTS_PER_MINUTE", 30, minimum=0
            ),
            rate_limit_global_requests_per_minute=_int_env(
                "RATE_LIMIT_GLOBAL_REQUESTS_PER_MINUTE", 0, minimum=0
            ),
            rate_limit_user_max_concurrent=_int_env(
                "RATE_LIMIT_USER_MAX_CONCURRENT", 1, minimum=0
            ),
            rate_limit_user_daily_tokens=_int_env(
                "RATE_LIMIT_USER_DAILY_TOKENS", 100_000, minimum=0
            ),
            rate_limit_chat_daily_tokens=_int_env(
                "RATE_LIMIT_CHAT_DAILY_TOKENS", 500_000, minimum=0
            ),
            rate_limit_global_daily_tokens=_int_env(
                "RATE_LIMIT_GLOBAL_DAILY_TOKENS", 0, minimum=0
            ),
            rate_limit_timezone=_timezone_env("RATE_LIMIT_TIMEZONE", "UTC"),
            rate_limit_exempt_owner=_bool_env("RATE_LIMIT_EXEMPT_OWNER", True),
            allowed_user_ids=_int_set_env("ALLOWED_USER_IDS"),
            allowed_chat_ids=_int_set_env("ALLOWED_CHAT_IDS"),
            owner_user_id=_optional_int_env("OWNER_USER_ID"),
            allowlist_file=_env("ALLOWLIST_FILE") or "allowlist.json",
            require_user_and_chat=_bool_env("REQUIRE_USER_AND_CHAT", False),
            allowlist_reload_seconds=_int_env("ALLOWLIST_RELOAD_SECONDS", 5, minimum=0),
            reset_chat_types=_str_set_env("RESET_CHAT_TYPES", frozenset({"private"})),
            prompt_injection_enabled=_bool_env("PROMPT_INJECTION_ENABLED", True),
            prompt_injection_block=_bool_env("PROMPT_INJECTION_BLOCK", True),
            prompt_injection_strip_context=_bool_env(
                "PROMPT_INJECTION_STRIP_CONTEXT", True
            ),
            prompt_injection_max_chars=_int_env("PROMPT_INJECTION_MAX_CHARS", 4000),
            tool_max_argument_chars=_int_env("TOOL_MAX_ARGUMENT_CHARS", 256, minimum=1),
            monitor_max_events=_int_env("MONITOR_MAX_EVENTS", 1000, minimum=1),
            monitor_alert_cooldown_seconds=max(
                0.0, _float_env("MONITOR_ALERT_COOLDOWN_SECONDS", 60.0)
            ),
            monitor_anomaly_window_seconds=max(
                1.0, _float_env("MONITOR_ANOMALY_WINDOW_SECONDS", 60.0)
            ),
            monitor_anomaly_max_requests_per_minute=_float_env(
                "MONITOR_ANOMALY_MAX_REQUESTS_PER_MINUTE", 0.0
            ),
            monitor_anomaly_max_error_rate=_float_env(
                "MONITOR_ANOMALY_MAX_ERROR_RATE", 0.0
            ),
            monitor_anomaly_max_injection_rate=_float_env(
                "MONITOR_ANOMALY_MAX_INJECTION_RATE", 0.0
            ),
            monitor_anomaly_max_cost_per_minute=_float_env(
                "MONITOR_ANOMALY_MAX_COST_PER_MINUTE", 0.0
            ),
            log_level=_env("LOG_LEVEL", "INFO").upper(),
        )
