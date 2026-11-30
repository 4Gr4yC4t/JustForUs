"""Configurable security profiles (TS-11).

Named profiles (``STRICT``, ``STANDARD``, ``RELAXED``) let different chats use
different operational limits, while global owner-enforced hard limits always
take precedence. The resolver computes the *most restrictive* effective value:
for numeric ceilings it is the minimum of the global hard limit and the profile
value; a lower-level profile can never raise a global ceiling.

Profiles are assigned to chats at runtime (owner-only) and updates are validated
and applied atomically (synchronous, in-memory, so no request can observe a
partially-updated configuration). Every change is audited.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Any

from config import Settings

logger = logging.getLogger(__name__)

DEFAULT_PROFILE_NAME = "STANDARD"

PROFILE_STRICT = "STRICT"
PROFILE_STANDARD = "STANDARD"
PROFILE_RELAXED = "RELAXED"


class ProfileError(ValueError):
    """Raised for an invalid or unknown profile operation."""


@dataclass(frozen=True)
class Profile:
    """A named set of operational limits. ``None`` means inherit the global value."""

    name: str = ""
    description: str = ""
    # Numeric ceilings (None = inherit the global hard limit).
    max_output_tokens: int | None = None
    max_input_tokens: int | None = None
    context_max_messages: int | None = None
    context_max_age_seconds: int | None = None
    context_max_check_rounds: int | None = None
    context_max_tokens: int | None = None
    context_max_chars: int | None = None
    user_requests_per_minute: int | None = None
    chat_requests_per_minute: int | None = None
    user_daily_tokens: int | None = None
    chat_daily_tokens: int | None = None
    user_max_concurrent: int | None = None
    # Booleans (None = inherit). ``prompt_injection_block=True`` tightens.
    prompt_injection_block: bool | None = None
    # Tool availability (None = no profile-level restriction; a set restricts to
    # exactly those tools, further constrained by the global tool allowlist).
    tools_allowed: frozenset[str] | None = None


# Map a Profile numeric field to the global Settings attribute it is bounded by.
_NUMERIC_FIELDS: tuple[tuple[str, str], ...] = (
    ("max_output_tokens", "ai_max_tokens"),
    ("max_input_tokens", "ai_max_input_tokens"),
    ("context_max_messages", "context_max_messages"),
    ("context_max_age_seconds", "context_max_age_seconds"),
    ("context_max_check_rounds", "context_max_check_rounds"),
    ("context_max_tokens", "context_max_tokens"),
    ("context_max_chars", "context_max_chars"),
    ("user_requests_per_minute", "rate_limit_user_requests_per_minute"),
    ("chat_requests_per_minute", "rate_limit_chat_requests_per_minute"),
    ("user_daily_tokens", "rate_limit_user_daily_tokens"),
    ("chat_daily_tokens", "rate_limit_chat_daily_tokens"),
    ("user_max_concurrent", "rate_limit_user_max_concurrent"),
)

# Built-in profiles. STANDARD inherits the operator's global configuration;
# STRICT tightens it; RELAXED relaxes only the non-ceiling settings (numeric
# ceilings can never exceed the global hard limits).
BUILTIN_PROFILES: dict[str, Profile] = {
    PROFILE_STRICT: Profile(
        name=PROFILE_STRICT,
        description="Tight budgets, low limits, conservative injection handling.",
        max_output_tokens=512,
        max_input_tokens=4000,
        context_max_messages=20,
        context_max_age_seconds=3600,
        context_max_check_rounds=2,
        context_max_tokens=1000,
        context_max_chars=4000,
        user_requests_per_minute=3,
        chat_requests_per_minute=10,
        user_daily_tokens=20_000,
        chat_daily_tokens=100_000,
        user_max_concurrent=1,
        prompt_injection_block=True,
        tools_allowed=frozenset({"list", "budget_status", "ratelimit_status"}),
    ),
    PROFILE_STANDARD: Profile(
        name=PROFILE_STANDARD,
        description="Inherit the operator's global configuration.",
    ),
    PROFILE_RELAXED: Profile(
        name=PROFILE_RELAXED,
        description="Balanced limits with relaxed injection handling (never above global ceilings).",
        prompt_injection_block=False,
    ),
}


def _min_ceiling(global_value: int, profile_value: int | None) -> int:
    """Resolve a numeric ceiling as the most restrictive applicable value.

    ``profile_value=None`` means inherit the global value. A global value of 0
    means "unlimited" (no ceiling), so a positive profile value then applies
    directly (tightening is always allowed); otherwise the profile value cannot
    exceed the global ceiling.
    """
    if profile_value is None:
        return global_value
    if global_value <= 0:
        return max(0, profile_value)
    return min(global_value, profile_value)


def validate_profile(name: str, profile: Profile, settings: Settings) -> list[str]:
    """Return a list of validation errors for ``profile`` (empty means valid).

    A profile ceiling must be a positive integer and must never exceed the
    corresponding global hard limit.
    """
    errors: list[str] = []
    for field, attr in _NUMERIC_FIELDS:
        value = getattr(profile, field)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            errors.append(f"{field} must be a positive integer")
            continue
        global_value = getattr(settings, attr, 0)
        if global_value > 0 and value > global_value:
            errors.append(f"{field}={value} exceeds global hard limit {global_value}")
    if profile.prompt_injection_block is not None and not isinstance(
        profile.prompt_injection_block, bool
    ):
        errors.append("prompt_injection_block must be a boolean")
    return errors


@dataclass(frozen=True)
class EffectiveProfile:
    """A fully-resolved configuration for one chat (most-restrictive values)."""

    profile_name: str
    max_output_tokens: int
    max_input_tokens: int
    context_max_messages: int
    context_max_age_seconds: int
    context_max_check_rounds: int
    context_max_tokens: int
    context_max_chars: int
    user_requests_per_minute: int
    chat_requests_per_minute: int
    user_daily_tokens: int
    chat_daily_tokens: int
    user_max_concurrent: int
    prompt_injection_block: bool
    tools_allowed: frozenset[str] | None


class ProfileManager:
    """Own profile definitions and chat assignments, and resolve effective limits.

    All mutations are synchronous, so they are atomic in the event loop: a
    request either sees the old or the new configuration, never a partial one.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._profiles: dict[str, Profile] = dict(BUILTIN_PROFILES)
        self._assignments: dict[int, str] = {}

    # -- reads ----------------------------------------------------------------

    def list_profiles(self) -> dict[str, Profile]:
        return dict(self._profiles)

    def profile_for(self, chat_id: int) -> str:
        return self._assignments.get(chat_id, DEFAULT_PROFILE_NAME)

    def get_profile(self, name: str) -> Profile:
        try:
            return self._profiles[name]
        except KeyError as exc:
            raise ProfileError(f"unknown profile {name!r}") from exc

    def resolve(self, chat_id: int) -> EffectiveProfile:
        profile = self._profiles[self.profile_for(chat_id)]
        settings = self._settings

        def ceiling(profile_field: str, settings_attr: str) -> int:
            return _min_ceiling(
                getattr(settings, settings_attr, 0), getattr(profile, profile_field)
            )

        resolved = {
            field: ceiling(field, attr) for field, attr in _NUMERIC_FIELDS
        }
        injection_block = getattr(settings, "prompt_injection_block", True) or (
            profile.prompt_injection_block is True
        )

        return EffectiveProfile(
            profile_name=profile.name,
            **resolved,
            prompt_injection_block=injection_block,
            tools_allowed=profile.tools_allowed,
        )

    # -- mutations (owner-only) ----------------------------------------------

    def assign_profile(self, chat_id: int, name: str) -> None:
        if name not in self._profiles:
            raise ProfileError(f"unknown profile {name!r}")
        self._assignments[chat_id] = name
        logger.info("audit profile_assign chat=%s profile=%s", chat_id, name)

    def update_profile(self, name: str, **overrides: Any) -> Profile:
        if name not in self._profiles:
            raise ProfileError(f"unknown profile {name!r}")
        merged = replace(self._profiles[name], **overrides)
        errors = validate_profile(name, merged, self._settings)
        if errors:
            raise ProfileError("; ".join(errors))
        self._profiles[name] = merged
        logger.info("audit profile_update profile=%s", name)
        return merged
