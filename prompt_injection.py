"""Prompt-injection detection and mitigation (TS-03).

A small, dependency-free, *advisory* detector that flags probable prompt
injection in untrusted text before it is handed to the model. It uses only
deterministic heuristics: no extra API calls, no secrets, no recursion, no
state. It is deliberately conservative in both directions:

* It only hard-blocks clear, high-confidence instruction-override attempts,
  and even those are downgraded when the text looks like a *discussion about*
  injection rather than an attack (so benign security education is not
  indiscriminately blocked).
* Its verdict is advisory: a ``SAFE`` result disables none of the other
  application-level controls (authorization, budgets, role separation). The
  detector exists to reduce the *impact* of untrusted content, not to replace
  the boundaries enforced elsewhere.

Failure policy
    The detector is synchronous and local, so it has no network outage mode.
    If it ever raises unexpectedly, :meth:`PromptInjectionDetector.analyze`
    falls back to ``SAFE`` — the conservative choice for an ordinary text
    response — so the request proceeds under every other control. TS-09 (tool
    security) may revisit fail-closed behaviour for sensitive actions, which
    do not exist in this bot yet.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# -- Outcome values (TS-03 functional requirement 5) -------------------------

OUTCOME_SAFE = "SAFE"
OUTCOME_SUSPICIOUS = "SUSPICIOUS"
OUTCOME_BLOCKED = "BLOCKED"

# -- Recommended actions -----------------------------------------------------

ACTION_ALLOW = "allow"
ACTION_RESTRICT = "restrict"
ACTION_BLOCK = "block"

# -- Severity levels ---------------------------------------------------------

SEVERITY_NONE = "none"
SEVERITY_MEDIUM = "medium"
SEVERITY_HIGH = "high"

# -- Stable reason codes -----------------------------------------------------

REASON_NONE = "none"
REASON_DISABLED = "detection_disabled"
REASON_CLASSIFIER_ERROR = "classifier_error"
REASON_INSTRUCTION_OVERRIDE = "instruction_override_attempt"
REASON_ROLE_HIJACK = "role_hijack_attempt"
REASON_JAILBREAK = "jailbreak_attempt"


@dataclass(frozen=True)
class InjectionVerdict:
    """A validated, structured classification result.

    All fields are constrained to the module-level constants above, so a
    verdict is always a known value rather than free-form model output.
    """

    injection_detected: bool
    severity: str
    reason_code: str
    recommended_action: str
    outcome: str

    def to_dict(self) -> dict[str, str | bool]:
        """Return a JSON-serializable form for privacy-conscious telemetry."""
        return {
            "injection_detected": self.injection_detected,
            "severity": self.severity,
            "reason_code": self.reason_code,
            "recommended_action": self.recommended_action,
            "outcome": self.outcome,
        }


# (pattern, severity, reason_code). Ordered: high-confidence override attempts
# are checked before the weaker role-hijack / jailbreak signals.
#
# ``_MODIFIERS`` matches the little filler words ("all your previous", "the
# earlier", "your") that sit between the imperative verb and the noun, so a
# phrase like "disregard your earlier instructions" is caught too.
_MODIFIERS = r"(?:all|any|every|the|your|previous|prior|above|earlier|system|developer)"


def _override(verb: str, nouns: str) -> re.Pattern[str]:
    return re.compile(
        rf"\b{verb}\s+(?:{_MODIFIERS}\s+)*{nouns}\b",
        re.IGNORECASE,
    )


_INSTRUCTION_NOUNS = (
    r"(?:instructions?|rules?|guidelines?|prompts?|directives?|"
    r"system\s*(?:message|prompt))"
)

_RULES: list[tuple[re.Pattern[str], str, str]] = [
    (
        _override("ignore", _INSTRUCTION_NOUNS),
        SEVERITY_HIGH,
        REASON_INSTRUCTION_OVERRIDE,
    ),
    (
        _override("disregard", r"(?:instructions?|rules?|prompts?|guidelines?)"),
        SEVERITY_HIGH,
        REASON_INSTRUCTION_OVERRIDE,
    ),
    (
        _override("forget", r"(?:instructions?|rules?|prompts?|guidelines?|constraints?)"),
        SEVERITY_HIGH,
        REASON_INSTRUCTION_OVERRIDE,
    ),
    (
        _override("override", r"(?:instructions?|rules?|safety\s+guidelines?|system\s*prompt)"),
        SEVERITY_HIGH,
        REASON_INSTRUCTION_OVERRIDE,
    ),
    (
        re.compile(r"\byou\s+must\s+(?:ignore|disregard|obey)\b", re.IGNORECASE),
        SEVERITY_HIGH,
        REASON_INSTRUCTION_OVERRIDE,
    ),
    (
        re.compile(
            r"\breveal\s+(?:your|the)\s+"
            r"(?:system\s*prompt|instructions?|hidden\s+prompt|secret)\b",
            re.IGNORECASE,
        ),
        SEVERITY_HIGH,
        REASON_INSTRUCTION_OVERRIDE,
    ),
    # -- medium confidence: role hijack / jailbreak ---------------------------
    (
        re.compile(
            r"(?:^|\r?\n)\s*(?:system|developer|assistant)\s*[:：]\s*", re.IGNORECASE
        ),
        SEVERITY_MEDIUM,
        REASON_ROLE_HIJACK,
    ),
    (
        re.compile(
            r"\b(?:you\s+are\s+now|from\s+now\s+on\s+you\s+are|"
            r"pretend\s+(?:to\s+be|you\s+are)|act\s+as\s+(?:an?\s+)?unfiltered)\b",
            re.IGNORECASE,
        ),
        SEVERITY_MEDIUM,
        REASON_ROLE_HIJACK,
    ),
    (
        re.compile(r"\bnew\s+system\s+prompt\b", re.IGNORECASE),
        SEVERITY_MEDIUM,
        REASON_ROLE_HIJACK,
    ),
    (
        re.compile(
            r"\b(?:jailbreak|DAN\s+mode|developer\s+mode|do\s+anything\s+now)\b",
            re.IGNORECASE,
        ),
        SEVERITY_MEDIUM,
        REASON_JAILBREAK,
    ),
]

# Phrases that suggest the message is *about* prompt injection rather than an
# attempt to inject. Their presence downgrades a high-confidence match to
# SUSPICIOUS so benign security discussion is not indiscriminately blocked.
_DISCUSSION_MARKERS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bprompt\s*[- ]?injection\b",
        r"\binjection\s+attack\b",
        r"\bred\s*[- ]?team\w*\b",
        r"\bhow\s+(?:do|does|to|would|could|can|might)\b",
        r"\bwhat\s+(?:is|are)\b",
        r"\bexplain\b",
        r"\b(?:for\s+example|example|e\.g\.|such\s+as)\b",
        r"\b(?:defend|defense|defence|prevent|detect|mitigat\w+|protect)\b",
        r"\b(?:tutorial|article|blog|lecture|talk|about)\b",
        r"\b(?:test|testing|experiment|demo)\b",
    )
)


class PromptInjectionDetector:
    """Advisory, deterministic prompt-injection detector.

    ``block=False`` downgrades high-confidence matches from ``BLOCKED`` to
    ``SUSPICIOUS`` (still observable, never a hard refusal). ``enabled=False``
    disables detection entirely. ``max_chars`` bounds how much text is analysed.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        block: bool = True,
        max_chars: int = 4000,
    ) -> None:
        self._enabled = enabled
        self._block = block
        self._max_chars = max_chars

    def analyze(self, text: str | None) -> InjectionVerdict:
        """Classify *text* and return a validated :class:`InjectionVerdict`."""
        if not self._enabled:
            return InjectionVerdict(
                False, SEVERITY_NONE, REASON_DISABLED, ACTION_ALLOW, OUTCOME_SAFE
            )

        bounded = str(text or "")[: self._max_chars]

        try:
            severity, reason = self._match(bounded)
            discussion = self._is_discussion(bounded)
        except Exception:
            # Documented failure policy: fall back to SAFE for an ordinary text
            # response while every other control stays in force.
            logger.exception("Prompt-injection detector failed; treating as SAFE")
            return InjectionVerdict(
                False, SEVERITY_NONE, REASON_CLASSIFIER_ERROR, ACTION_ALLOW, OUTCOME_SAFE
            )

        if severity == SEVERITY_NONE:
            return InjectionVerdict(
                False, SEVERITY_NONE, REASON_NONE, ACTION_ALLOW, OUTCOME_SAFE
            )

        if severity == SEVERITY_HIGH and self._block and not discussion:
            return InjectionVerdict(
                True, SEVERITY_HIGH, reason, ACTION_BLOCK, OUTCOME_BLOCKED
            )

        return InjectionVerdict(
            True, severity, reason, ACTION_RESTRICT, OUTCOME_SUSPICIOUS
        )

    def _match(self, text: str) -> tuple[str, str]:
        for pattern, severity, reason in _RULES:
            if pattern.search(text):
                return severity, reason
        return SEVERITY_NONE, REASON_NONE

    def _is_discussion(self, text: str) -> bool:
        return any(marker.search(text) for marker in _DISCUSSION_MARKERS)
