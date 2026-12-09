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


_CHAT_TYPE_POSITIONS = ("private", "group", "supergroup", "channel")


@dataclass(frozen=True)
class ChatTypeSwitch:
    """Per-chat-type feature switch in fixed order ``private, group,
    supergroup, channel``.

    A bare boolean toggle is deliberately not used: generation is expensive and
    can stall a busy group, so each chat type is opted in explicitly.
    """

    values: tuple[bool, bool, bool, bool] = (True, False, False, False)

    @classmethod
    def parse(cls, name: str, raw: str | None, default: "ChatTypeSwitch") -> "ChatTypeSwitch":
        raw = (raw or "").strip()
        if not raw:
            return default
        parts = [part.strip().lower() for part in raw.split(",")]
        if len(parts) != len(_CHAT_TYPE_POSITIONS):
            raise SystemExit(
                f"{name} must have exactly {len(_CHAT_TYPE_POSITIONS)} "
                f"comma-separated booleans in the order "
                f"{', '.join(_CHAT_TYPE_POSITIONS)}, got {raw!r}"
            )
        parsed: list[bool] = []
        for part in parts:
            if part in {"1", "true", "yes", "on"}:
                parsed.append(True)
            elif part in {"0", "false", "no", "off"}:
                parsed.append(False)
            else:
                raise SystemExit(
                    f"{name} entries must be booleans "
                    f"(true/false), got {part!r} in {raw!r}"
                )
        return cls((parsed[0], parsed[1], parsed[2], parsed[3]))

    def allows(self, chat_type: str | None) -> bool:
        if not chat_type:
            return self.values[0]
        try:
            index = _CHAT_TYPE_POSITIONS.index(chat_type.lower())
        except ValueError:
            # Unknown chat type: fail closed. A supergroup is still a group for
            # the purposes of grouping only if Telegram reports it as such;
            # anything unrecognised gets the strictest (private) slot denied.
            return False
        return self.values[index]

    @property
    def any_enabled(self) -> bool:
        return any(self.values)


def _chat_switch_env(name: str, default: ChatTypeSwitch) -> ChatTypeSwitch:
    return ChatTypeSwitch.parse(name, _env(name), default)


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
    # -- multimodal / routing / feature switches (TS ext) ---------------------
    text_model: str
    text_provider: str
    text_base_url: str
    text_api_key: str
    vision_model: str
    vision_provider: str
    vision_base_url: str
    vision_api_key: str
    document_model: str
    document_provider: str
    document_base_url: str
    document_api_key: str
    audio_transcription_model: str
    audio_transcription_provider: str
    audio_transcription_base_url: str
    audio_transcription_api_key: str
    audio_understanding_model: str
    audio_understanding_provider: str
    audio_understanding_base_url: str
    audio_understanding_api_key: str
    image_generation_model: str
    image_generation_provider: str
    image_generation_base_url: str
    image_generation_api_key: str
    video_generation_model: str
    video_generation_provider: str
    video_generation_base_url: str
    video_generation_api_key: str
    audio_generation_enabled: bool
    audio_generation_model: str
    audio_generation_provider: str
    audio_generation_base_url: str
    audio_generation_api_key: str
    audio_generation_voice: str
    audio_generation_format: str
    audio_generation_cost_estimate: float
    audio_generation_max_output_bytes: int
    audio_other_enabled: bool
    audio_processing_timeout_seconds: float
    image_processing_timeout_seconds: float
    document_processing_timeout_seconds: float
    max_document_input_tokens: int
    max_images_per_request: int
    max_files_per_request: int
    max_video_bytes: int
    web_search_enabled: bool
    web_search_mode: str
    web_search_provider: str
    web_search_base_url: str
    web_search_api_key: str
    web_search_max_results: int
    web_search_max_fetches: int
    web_search_max_bytes: int
    web_search_timeout_seconds: float
    web_search_fetch_pages: bool
    file_generation_enabled: ChatTypeSwitch
    image_generation_enabled: ChatTypeSwitch
    video_generation_enabled: ChatTypeSwitch
    max_image_bytes: int
    max_audio_bytes: int
    max_audio_duration_seconds: int
    max_document_bytes: int
    max_extracted_text_chars: int
    max_document_pages: int
    max_image_dimension: int
    attachment_download_timeout_seconds: float
    document_text_extensions: frozenset[str]
    document_code_extensions: frozenset[str]
    image_generation_cost_estimate: float
    video_generation_cost_estimate: float
    attachment_cost_estimate: float
    web_search_cost_estimate: float
    generated_file_max_bytes: int
    generated_file_extension_allowlist: frozenset[str]
    image_generation_size: str
    image_generation_timeout_seconds: float
    video_generation_timeout_seconds: float
    video_generation_poll_seconds: float
    video_generation_max_seconds: int
    video_generation_size: str
    max_generation_prompt_chars: int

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
            text_model=_env("TEXT_MODEL") or _env("AI_MODEL") or "gpt-4o-mini",
            text_provider=_env("TEXT_PROVIDER") or _env("AI_PROVIDER") or "default",
            text_base_url=(_env("TEXT_BASE_URL") or _env("AI_BASE_URL") or "https://api.openai.com/v1").rstrip("/"),
            text_api_key=_env("TEXT_API_KEY") or ai_key,
            vision_model=_env("VISION_MODEL"),
            vision_provider=_env("VISION_PROVIDER"),
            vision_base_url=(_env("VISION_BASE_URL") or _env("AI_BASE_URL") or "https://api.openai.com/v1").rstrip("/"),
            vision_api_key=_env("VISION_API_KEY") or ai_key,
            document_model=_env("DOCUMENT_MODEL"),
            document_provider=_env("DOCUMENT_PROVIDER"),
            document_base_url=(_env("DOCUMENT_BASE_URL") or _env("AI_BASE_URL") or "https://api.openai.com/v1").rstrip("/"),
            document_api_key=_env("DOCUMENT_API_KEY") or ai_key,
            audio_transcription_model=_env("TRANSCRIPTION_MODEL"),
            audio_transcription_provider=_env("TRANSCRIPTION_PROVIDER"),
            audio_transcription_base_url=(_env("TRANSCRIPTION_BASE_URL") or _env("AI_BASE_URL") or "https://api.openai.com/v1").rstrip("/"),
            audio_transcription_api_key=_env("TRANSCRIPTION_API_KEY") or ai_key,
            audio_understanding_model=_env("AUDIO_MODEL"),
            audio_understanding_provider=_env("AUDIO_PROVIDER"),
            audio_understanding_base_url=(_env("AUDIO_BASE_URL") or _env("AI_BASE_URL") or "https://api.openai.com/v1").rstrip("/"),
            audio_understanding_api_key=_env("AUDIO_API_KEY") or ai_key,
            image_generation_model=_env("IMAGE_GENERATION_MODEL"),
            image_generation_provider=_env("IMAGE_GENERATION_PROVIDER"),
            image_generation_base_url=(_env("IMAGE_GENERATION_BASE_URL") or _env("AI_BASE_URL") or "https://api.openai.com/v1").rstrip("/"),
            image_generation_api_key=_env("IMAGE_GENERATION_API_KEY") or ai_key,
            video_generation_model=_env("VIDEO_GENERATION_MODEL"),
            video_generation_provider=_env("VIDEO_GENERATION_PROVIDER"),
            video_generation_base_url=(_env("VIDEO_GENERATION_BASE_URL") or _env("AI_BASE_URL") or "https://api.openai.com/v1").rstrip("/"),
            video_generation_api_key=_env("VIDEO_GENERATION_API_KEY") or ai_key,
            audio_generation_enabled=_bool_env("AUDIO_GENERATION_ENABLED", False),
            audio_generation_model=_env("AUDIO_GENERATION_MODEL"),
            audio_generation_provider=_env("AUDIO_GENERATION_PROVIDER"),
            audio_generation_base_url=(_env("AUDIO_GENERATION_BASE_URL") or _env("AI_BASE_URL") or "https://api.openai.com/v1").rstrip("/"),
            audio_generation_api_key=_env("AUDIO_GENERATION_API_KEY") or ai_key,
            audio_generation_voice=_env("AUDIO_GENERATION_VOICE") or "alloy",
            audio_generation_format=_env("AUDIO_GENERATION_FORMAT") or "mp3",
            audio_generation_cost_estimate=max(
                0.0, _float_env("AUDIO_GENERATION_COST_ESTIMATE", 0.0)
            ),
            audio_generation_max_output_bytes=_int_env("AUDIO_GENERATION_MAX_OUTPUT_BYTES", 10 * 1024 * 1024, minimum=1024),
            audio_other_enabled=_bool_env("AUDIO_OTHER_ENABLED", False),
            audio_processing_timeout_seconds=max(
                1.0, _float_env("AUDIO_PROCESSING_TIMEOUT_SECONDS", 300.0)
            ),
            image_processing_timeout_seconds=max(
                1.0, _float_env("IMAGE_PROCESSING_TIMEOUT_SECONDS", 120.0)
            ),
            document_processing_timeout_seconds=max(
                1.0, _float_env("DOCUMENT_PROCESSING_TIMEOUT_SECONDS", 120.0)
            ),
            max_document_input_tokens=_int_env("MAX_DOCUMENT_INPUT_TOKENS", 12_000, minimum=100),
            max_images_per_request=_int_env("MAX_IMAGES_PER_REQUEST", 1, minimum=1),
            max_files_per_request=_int_env("MAX_FILES_PER_REQUEST", 1, minimum=1),
            max_video_bytes=_int_env("MAX_VIDEO_BYTES", 50 * 1024 * 1024, minimum=1024),
            web_search_enabled=_bool_env("WEB_SEARCH_ENABLED", False),
            web_search_mode=(_env("WEB_SEARCH_MODE") or "explicit").lower(),
            web_search_provider=_env("WEB_SEARCH_PROVIDER"),
            web_search_base_url=(_env("WEB_SEARCH_BASE_URL") or "").rstrip("/"),
            web_search_api_key=_env("WEB_SEARCH_API_KEY"),
            web_search_max_results=_int_env("WEB_SEARCH_MAX_RESULTS", 5, minimum=1),
            web_search_max_fetches=_int_env("WEB_SEARCH_MAX_FETCHES", 2, minimum=0),
            web_search_max_bytes=_int_env("WEB_SEARCH_MAX_BYTES", 200_000, minimum=1024),
            web_search_timeout_seconds=max(
                1.0, _float_env("WEB_SEARCH_TIMEOUT_SECONDS", 15.0)
            ),
            web_search_fetch_pages=_bool_env("WEB_SEARCH_FETCH_PAGES", True),
            file_generation_enabled=_chat_switch_env(
                "FILE_GENERATION_ENABLED", ChatTypeSwitch((True, False, False, False))
            ),
            image_generation_enabled=_chat_switch_env(
                "IMAGE_GENERATION_ENABLED", ChatTypeSwitch((True, False, False, False))
            ),
            video_generation_enabled=_chat_switch_env(
                "VIDEO_GENERATION_ENABLED", ChatTypeSwitch((True, False, False, False))
            ),
            max_image_bytes=_int_env("MAX_IMAGE_BYTES", 10 * 1024 * 1024, minimum=1024),
            max_audio_bytes=_int_env("MAX_AUDIO_BYTES", 20 * 1024 * 1024, minimum=1024),
            max_audio_duration_seconds=_int_env("MAX_AUDIO_DURATION_SECONDS", 600, minimum=1),
            max_document_bytes=_int_env("MAX_DOCUMENT_BYTES", 10 * 1024 * 1024, minimum=1024),
            max_extracted_text_chars=_int_env("MAX_EXTRACTED_TEXT_CHARS", 20000, minimum=1000),
            max_document_pages=_int_env("MAX_DOCUMENT_PAGES", 50, minimum=1),
            max_image_dimension=_int_env("MAX_IMAGE_DIMENSION", 4096, minimum=64),
            attachment_download_timeout_seconds=max(1.0, _float_env("ATTACHMENT_DOWNLOAD_TIMEOUT_SECONDS", 60.0)),
            document_text_extensions=_str_set_env(
                "DOCUMENT_TEXT_EXTENSIONS",
                frozenset({".txt", ".md", ".markdown", ".rst"}),
            ),
            document_code_extensions=_str_set_env(
                "DOCUMENT_CODE_EXTENSIONS",
                frozenset({".py", ".js", ".ts", ".java", ".go", ".rs", ".c", ".cpp", ".h", ".json", ".yaml", ".yml", ".toml", ".xml", ".html", ".css", ".sql", ".sh", ".diff"}),
            ),
            image_generation_cost_estimate=max(
                0.0, _float_env("IMAGE_GENERATION_COST_ESTIMATE", 0.0)
            ),
            video_generation_cost_estimate=max(
                0.0, _float_env("VIDEO_GENERATION_COST_ESTIMATE", 0.0)
            ),
            attachment_cost_estimate=max(
                0.0, _float_env("ATTACHMENT_COST_ESTIMATE", 0.0)
            ),
            web_search_cost_estimate=max(
                0.0, _float_env("WEB_SEARCH_COST_ESTIMATE", 0.0)
            ),
            generated_file_max_bytes=_int_env("GENERATED_FILE_MAX_BYTES", 5 * 1024 * 1024, minimum=1024),
            generated_file_extension_allowlist=_str_set_env(
                "GENERATED_FILE_EXTENSIONS",
                frozenset({".txt", ".md", ".py", ".js", ".ts", ".json", ".yaml", ".yml", ".toml", ".csv", ".docx", ".pdf", ".html", ".css", ".sql", ".sh", ".xml"}),
            ),
            image_generation_size=_env("IMAGE_GENERATION_SIZE") or "1024x1024",
            image_generation_timeout_seconds=max(
                1.0, _float_env("IMAGE_GENERATION_TIMEOUT_SECONDS", 120.0)
            ),
            video_generation_timeout_seconds=max(
                1.0, _float_env("VIDEO_GENERATION_TIMEOUT_SECONDS", 600.0)
            ),
            video_generation_poll_seconds=max(
                0.5, _float_env("VIDEO_GENERATION_POLL_SECONDS", 5.0)
            ),
            video_generation_max_seconds=_int_env("VIDEO_GENERATION_MAX_SECONDS", 8, minimum=1),
            video_generation_size=_env("VIDEO_GENERATION_SIZE") or "1280x720",
            max_generation_prompt_chars=_int_env("MAX_GENERATION_PROMPT_CHARS", 1000, minimum=1),
        )


def validate_settings(settings: Settings) -> None:
    """Validate cross-field feature configuration and fail fast on contradictions."""
    if settings.web_search_mode not in {"off", "explicit", "automatic"}:
        raise SystemExit("WEB_SEARCH_MODE must be off, explicit or automatic")
    if settings.audio_generation_format not in {"mp3", "opus", "aac", "flac", "wav", "pcm"}:
        raise SystemExit("AUDIO_GENERATION_FORMAT must be a supported speech format")
    if settings.audio_generation_enabled and not settings.audio_generation_model:
        raise SystemExit("AUDIO_GENERATION_ENABLED=true requires AUDIO_GENERATION_MODEL")
    for task, model, provider in (
        ("vision", settings.vision_model, settings.vision_provider),
        ("document", settings.document_model, settings.document_provider),
        ("transcription", settings.audio_transcription_model, settings.audio_transcription_provider),
        ("audio understanding", settings.audio_understanding_model, settings.audio_understanding_provider),
        ("image generation", settings.image_generation_model, settings.image_generation_provider),
        ("video generation", settings.video_generation_model, settings.video_generation_provider),
        ("speech generation", settings.audio_generation_model, settings.audio_generation_provider),
    ):
        if model and not provider:
            raise SystemExit(f"{task} route requires its *_PROVIDER setting when *_MODEL is set")
