"""Tool execution and external-action security (TS-09).

This bot does not (yet) invoke model tools: the model only produces text, and
the ``openai`` client is used for plain chat completions. The external actions
the bot *can* take are its privileged operations — the owner admin commands
(allowlist changes, emergency shutdown, budget reset) and ``/reset``.

This module provides the enforcement layer for those actions, treating every
such operation as an untrusted tool request: an explicit allowlist, strict
argument validation, application-side authorization (never the LLM), an
approval gate for sensitive operations, and audit logging that never records
secrets. The same framework is the enforcement point for any future
model-invoked function calling.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

DEFAULT_MAX_ARGUMENT_CHARS = 256


class ToolSecurityError(RuntimeError):
    """Base class for tool-security failures."""


class ToolNotFoundError(ToolSecurityError):
    """The requested tool is not in the allowlist."""


class ToolValidationError(ToolSecurityError):
    """The tool name or arguments failed schema validation."""


class ToolNotAllowedError(ToolSecurityError):
    """The caller is not authorized to execute the tool."""


class ToolApprovalRequiredError(ToolSecurityError):
    """The tool is sensitive and requires explicit approval."""


@dataclass(frozen=True)
class ArgumentField:
    """A single, strictly-validated argument of a tool."""

    name: str
    kind: type  # ``int``, ``str``, or ``bool``
    required: bool = True
    max_length: int | None = None  # for ``str`` arguments
    allowed: frozenset = frozenset()  # empty means any value of ``kind``


@dataclass(frozen=True)
class ToolSpec:
    """An allowed tool and its security attributes.

    ``sensitive`` marks an operation with irreversible or broad consequences;
    ``requires_approval`` means it must not run without explicit human
    approval. In this bot the owner issuing an admin command *is* that
    approval, so the gate is called with ``approval_granted=True``.
    """

    name: str
    description: str = ""
    sensitive: bool = False
    requires_approval: bool = False
    fields: tuple[ArgumentField, ...] = ()


@dataclass(frozen=True)
class ToolDecision:
    """Result of an authorization check (application-side, never the LLM)."""

    allowed: bool
    reason: str = ""
    approval_required: bool = False
    approval_granted: bool = False


@dataclass(frozen=True)
class ToolOutcome:
    """Full result of a dispatch: whether it ran plus context for auditing."""

    allowed: bool
    reason: str
    spec: ToolSpec | None = None
    arguments: dict = field(default_factory=dict)


def _check_value(field: ArgumentField, value: object, max_argument_chars: int) -> None:
    if field.kind is int:
        # Reject bools: they are a subclass of int but not valid IDs.
        if isinstance(value, bool) or not isinstance(value, int):
            raise ToolValidationError(
                f"argument {field.name!r} must be an integer, got {type(value).__name__}"
            )
    elif field.kind is str:
        if not isinstance(value, str):
            raise ToolValidationError(
                f"argument {field.name!r} must be a string, got {type(value).__name__}"
            )
        if len(value) > max_argument_chars:
            raise ToolValidationError(f"argument {field.name!r} is too long")
        if field.max_length is not None and len(value) > field.max_length:
            raise ToolValidationError(f"argument {field.name!r} exceeds max length")
    elif field.kind is bool:
        if not isinstance(value, bool):
            raise ToolValidationError(
                f"argument {field.name!r} must be a boolean, got {type(value).__name__}"
            )
    else:
        raise ToolValidationError(f"unsupported field kind for {field.name!r}")

    if field.allowed and value not in field.allowed:
        raise ToolValidationError(f"argument {field.name!r} has a disallowed value")


def validate_arguments(
    spec: ToolSpec,
    arguments: dict,
    *,
    max_argument_chars: int = DEFAULT_MAX_ARGUMENT_CHARS,
) -> dict:
    """Validate ``arguments`` against ``spec``'s schema, returning normalized args.

    Rejects unknown argument names, missing required arguments, wrong types,
    over-length strings, and disallowed values. Raises :class:`ToolValidationError`.
    """
    if not isinstance(arguments, dict):
        raise ToolValidationError("tool arguments must be a mapping")

    allowed_names = {field.name for field in spec.fields}
    for name in arguments:
        if name not in allowed_names:
            raise ToolValidationError(
                f"unknown argument {name!r} for tool {spec.name!r}"
            )

    normalized: dict = {}
    for field in spec.fields:
        if field.name in arguments:
            _check_value(field, arguments[field.name], max_argument_chars)
            normalized[field.name] = arguments[field.name]
        elif field.required:
            raise ToolValidationError(
                f"missing required argument {field.name!r} for tool {spec.name!r}"
            )
    return normalized


class ToolRegistry:
    """The explicit allowlist of available tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def lookup(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self._tools)


def authorize_tool(
    spec: ToolSpec,
    *,
    is_owner: bool,
    approval_granted: bool = False,
) -> ToolDecision:
    """Authorize a tool outside the LLM.

    Only the owner may execute tools; sensitive tools additionally require
    explicit approval. Per-tool/user/chat/security-profile permission matrices
    (TS-11) are layered on later; the current model is owner-only.
    """
    if not is_owner:
        return ToolDecision(False, "not_owner")
    if spec.requires_approval and not approval_granted:
        return ToolDecision(False, "approval_required", approval_required=True)
    return ToolDecision(True, "allowed", approval_granted=approval_granted)


def audit_tool(
    name: str,
    *,
    outcome: str,
    actor: int | None = None,
    chat_id: int | None = None,
) -> None:
    """Record a tool request's validation/authorization outcome.

    Deliberately logs only the tool name, outcome, and identity — never the
    arguments (which could contain secrets or sensitive values).
    """
    logger.info("tool name=%s outcome=%s actor=%s chat=%s", name, outcome, actor, chat_id)


class ToolGate:
    """Enforce the full tool-security flow: allowlist, validate, authorize, audit."""

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        max_argument_chars: int = DEFAULT_MAX_ARGUMENT_CHARS,
    ) -> None:
        self._registry = registry
        self._max_argument_chars = max_argument_chars

    def dispatch(
        self,
        name: str,
        arguments: dict,
        *,
        is_owner: bool,
        approval_granted: bool = False,
        actor: int | None = None,
        chat_id: int | None = None,
    ) -> ToolOutcome:
        """Validate and authorize a tool request, returning a :class:`ToolOutcome`.

        Never raises: hard failures are reported as a disallowed outcome and
        audited, so callers can fail closed uniformly.
        """
        spec = self._registry.lookup(name)
        if spec is None:
            audit_tool(name, outcome="unknown_tool", actor=actor, chat_id=chat_id)
            return ToolOutcome(False, "unknown_tool")

        try:
            normalized = validate_arguments(
                spec, arguments, max_argument_chars=self._max_argument_chars
            )
        except ToolValidationError:
            audit_tool(name, outcome="invalid_arguments", actor=actor, chat_id=chat_id)
            return ToolOutcome(False, "invalid_arguments", spec=spec)

        decision = authorize_tool(
            spec, is_owner=is_owner, approval_granted=approval_granted
        )
        audit_tool(name, outcome=decision.reason, actor=actor, chat_id=chat_id)
        return ToolOutcome(
            decision.allowed, decision.reason, spec=spec, arguments=normalized
        )
