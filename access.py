"""Access control: allowlists, authorization policy, and owner admin commands.

Implements TS-01. Authorization decisions are made entirely by application
code (never by an LLM) and fail closed whenever the backing store is
unavailable or the caller's identity cannot be established.

The allowlist lives in a small JSON file so entries can be updated at runtime
(owner-only Telegram commands) and survive restarts. Environment variables
``ALLOWED_USER_IDS`` and ``ALLOWED_CHAT_IDS`` seed the file on first run only;
afterwards the file is authoritative.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

POLICY_VERSION = "ts-01-v1"

# Stable reason codes returned by :func:`authorize`.
REASON_OWNER = "owner"
REASON_USER_ALLOWLISTED = "user_allowlisted"
REASON_CHAT_ALLOWLISTED = "chat_allowlisted"
REASON_DENIED_NOT_ALLOWLISTED = "denied_not_allowlisted"
REASON_DENIED_NOT_OWNER = "denied_not_owner"
REASON_DENIED_MISSING_IDENTITY = "denied_missing_identity"
REASON_DENIED_STORE_UNAVAILABLE = "denied_store_unavailable"


@dataclass(frozen=True)
class AuthorizationDecision:
    """Result of an authorization check.

    ``allowed`` is the boolean verdict, ``reason`` is a stable reason code, and
    ``version`` identifies the policy version that produced the decision.
    """

    allowed: bool
    reason: str
    version: str = POLICY_VERSION


class AllowlistStoreError(RuntimeError):
    """Raised when the allowlist backing file cannot be read or parsed."""


class AllowlistStore:
    """File-backed allowlist of Telegram user IDs and chat IDs.

    A malformed file marks the store *unavailable*, which makes
    :func:`authorize` fail closed for every non-owner. The owner can recover by
    fixing or deleting the file and issuing ``/reload``.
    """

    def __init__(self, path: str) -> None:
        self._path = path
        self._users: set[int] = set()
        self._chats: set[int] = set()
        self._available = True

    # -- read-only views ----------------------------------------------------

    @property
    def users(self) -> frozenset[int]:
        return frozenset(self._users)

    @property
    def chats(self) -> frozenset[int]:
        return frozenset(self._chats)

    @property
    def available(self) -> bool:
        return self._available

    def contains_user(self, user_id: int) -> bool:
        return user_id in self._users

    def contains_chat(self, chat_id: int) -> bool:
        return chat_id in self._chats

    # -- persistence ---------------------------------------------------------

    def load(
        self,
        seed_users: frozenset[int] | set[int] = frozenset(),
        seed_chats: frozenset[int] | set[int] = frozenset(),
    ) -> None:
        """Load the allowlist from disk, seeding it on first run.

        If the file exists it is authoritative and the seeds are ignored. If it
        is missing, the seeds become the initial allowlist and are persisted.
        A malformed file raises :class:`AllowlistStoreError` and marks the
        store unavailable (fail closed).
        """
        if os.path.exists(self._path):
            try:
                users, chats = self._read()
            except AllowlistStoreError:
                self._available = False
                raise
            self._users, self._chats = users, chats
            self._available = True
            return

        self._users = set(seed_users)
        self._chats = set(seed_chats)
        self._available = True
        self._persist()

    def reload(self) -> None:
        """Re-read the allowlist from disk (for out-of-band edits).

        A missing file clears the allowlist. A malformed file marks the store
        unavailable so that :func:`authorize` fails closed.
        """
        if not os.path.exists(self._path):
            self._users = set()
            self._chats = set()
            self._available = True
            logger.warning("Allowlist file missing on reload; allowlist cleared")
            return

        try:
            users, chats = self._read()
        except AllowlistStoreError:
            self._available = False
            logger.exception("Allowlist reload failed; failing closed")
            return

        self._users, self._chats = users, chats
        self._available = True

    def add_user(self, user_id: int) -> None:
        self._users.add(user_id)
        self._persist()

    def remove_user(self, user_id: int) -> None:
        self._users.discard(user_id)
        self._persist()

    def add_chat(self, chat_id: int) -> None:
        self._chats.add(chat_id)
        self._persist()

    def remove_chat(self, chat_id: int) -> None:
        self._chats.discard(chat_id)
        self._persist()

    # -- internals -----------------------------------------------------------

    def _read(self) -> tuple[set[int], set[int]]:
        try:
            with open(self._path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except AllowlistStoreError:
            raise
        except Exception as exc:
            raise AllowlistStoreError(
                f"Cannot read allowlist file {self._path!r}: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise AllowlistStoreError("Allowlist file must contain a JSON object")

        return _parse_int_list(data.get("users")), _parse_int_list(data.get("chats"))

    def _persist(self) -> None:
        payload = {"users": sorted(self._users), "chats": sorted(self._chats)}
        tmp = f"{self._path}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self._path)
        except Exception:
            logger.error("Could not persist allowlist to %s", self._path, exc_info=True)


def _parse_int_list(value: object) -> set[int]:
    """Parse a JSON allowlist list, rejecting anything that is not an int."""
    if value is None:
        return set()
    if not isinstance(value, list):
        raise AllowlistStoreError("Allowlist 'users'/'chats' must be lists of integers")
    result: set[int] = set()
    for item in value:
        # Reject bools: they are a subclass of int but not valid Telegram IDs.
        if isinstance(item, bool) or not isinstance(item, int):
            raise AllowlistStoreError("Allowlist entries must be integers")
        result.add(item)
    return result


def authorize(
    *,
    user_id: int | None,
    chat_id: int | None,
    chat_type: str | None,
    operation: str,
    owner_id: int | None,
    store: AllowlistStore,
    require_user_and_chat: bool = False,
) -> AuthorizationDecision:
    """Decide whether a caller may perform *operation*.

    ``operation="admin"`` is granted only to the owner. Any other operation
    (``"invoke_model"``, ``"reset"``) is governed by the allowlists:

    - The owner is always allowed.
    - An unavailable store or a missing user identity denies (fail closed).
    - Otherwise the user and/or chat allowlists apply, combined by
      ``require_user_and_chat`` (``True`` = both required, ``False`` = either).

    ``chat_type`` is reserved for chat-type-specific policies layered on later;
    allowlisting by chat ID covers private, group, and supergroup chats alike.
    """
    if operation == "admin":
        if owner_id is None:
            return AuthorizationDecision(False, REASON_DENIED_NOT_OWNER)
        if user_id is not None and user_id == owner_id:
            return AuthorizationDecision(True, REASON_OWNER)
        return AuthorizationDecision(False, REASON_DENIED_NOT_OWNER)

    if owner_id is not None and user_id is not None and user_id == owner_id:
        return AuthorizationDecision(True, REASON_OWNER)

    if not store.available:
        return AuthorizationDecision(False, REASON_DENIED_STORE_UNAVAILABLE)

    if user_id is None:
        return AuthorizationDecision(False, REASON_DENIED_MISSING_IDENTITY)

    user_allowed = store.contains_user(user_id)
    chat_allowed = chat_id is not None and store.contains_chat(chat_id)

    if require_user_and_chat:
        allowed = user_allowed and chat_allowed
    else:
        allowed = user_allowed or chat_allowed

    if not allowed:
        return AuthorizationDecision(False, REASON_DENIED_NOT_ALLOWLISTED)

    if user_allowed:
        return AuthorizationDecision(True, REASON_USER_ALLOWLISTED)
    return AuthorizationDecision(True, REASON_CHAT_ALLOWLISTED)


# ---------------------------------------------------------------------------
# Owner admin command parsing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdminCommand:
    action: str  # "allow_user", "allow_chat", "deny_user", "deny_chat", "list", "reload", "ratelimit_*", "budget_*"
    target_id: int | None = None


_ADMIN_ACTIONS = {
    "allow": "allow_user",
    "allowchat": "allow_chat",
    "deny": "deny_user",
    "denychat": "deny_chat",
    "list": "list",
    "reload": "reload",
}

# /ratelimit toggles the global emergency-shutdown / degraded mode (TS-06), and
# /budget inspects or resets the financial budgets (TS-07). Both take a word
# argument ("on"/"off"/"status" and "status"/"reset") rather than the numeric ID
# the other admin commands accept, so they are parsed separately.
_WORD_COMMANDS = [
    (
        re.compile(r"^\s*/ratelimit(?:@([A-Za-z0-9_]+))?(?:\s+(on|off|status))?(?=\s|$)", re.IGNORECASE),
        {"on": "ratelimit_on", "off": "ratelimit_off", "status": "ratelimit_status"},
    ),
    (
        re.compile(r"^\s*/budget(?:@([A-Za-z0-9_]+))?(?:\s+(status|reset))?(?=\s|$)", re.IGNORECASE),
        {"status": "budget_status", "reset": "budget_reset"},
    ),
    (
        re.compile(r"^\s*/stats(?:@([A-Za-z0-9_]+))?(?:\s+(status))?(?=\s|$)", re.IGNORECASE),
        {"status": "stats"},
    ),
    (
        re.compile(r"^\s*/features(?:@([A-Za-z0-9_]+))?(?:\s+(status))?(?=\s|$)", re.IGNORECASE),
        {"status": "features"},
    ),
]

# Admin commands must start the message (optional leading whitespace). The
# optional ``@BotName`` suffix lets several bots share a group.
_ADMIN_COMMAND_RE = re.compile(
    r"^\s*/(allowchat|denychat|allow|deny|list|reload)"
    r"(?:@([A-Za-z0-9_]+))?"
    r"(?:\s+(-?\d+))?"
    r"(?=\s|$)",
    re.IGNORECASE,
)


def _parse_word_command(
    text: str,
    bot_username: str | None,
    regex: re.Pattern[str],
    actions: dict[str, str],
) -> AdminCommand | None:
    """Parse a word-argument admin command, or ``None`` if it does not match."""
    match = regex.search(text)
    if match is None:
        return None
    mention = match.group(1)
    if mention and bot_username and mention.lower() != bot_username.lower():
        return None
    word = (match.group(2) or "status").lower()
    return AdminCommand(action=actions[word])


def parse_admin_command(
    text: str,
    bot_username: str | None = None,
) -> AdminCommand | None:
    """Parse an owner admin command, or return ``None``.

    A command that mentions a different bot (``/allow@OtherBot``) is skipped so
    multiple bots can share a group.
    """
    for regex, actions in _WORD_COMMANDS:
        command = _parse_word_command(text, bot_username, regex, actions)
        if command is not None:
            return command

    match = _ADMIN_COMMAND_RE.search(text)
    if match is None:
        return None

    mention = match.group(2)
    if mention and bot_username and mention.lower() != bot_username.lower():
        return None

    action = _ADMIN_ACTIONS[match.group(1).lower()]
    raw_id = match.group(3)
    target_id = int(raw_id) if raw_id is not None else None
    return AdminCommand(action=action, target_id=target_id)


# ---------------------------------------------------------------------------
# Security-profile command parsing (TS-11)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProfileCommand:
    action: str  # "profile_list", "profile_show", "profile_set"
    profile_name: str | None = None
    chat_id: int | None = None


_PROFILE_RE = re.compile(
    r"^\s*/profile(?:@([A-Za-z0-9_]+))?(?:\s+(.*))?$",
    re.IGNORECASE,
)


def parse_profile_command(
    text: str,
    bot_username: str | None = None,
) -> ProfileCommand | None:
    """Parse an owner security-profile command, or return ``None``.

    ``/profile`` shows the current chat's effective profile; ``/profile list``
    lists the profiles; ``/profile show [chat_id]`` shows a chat's effective
    configuration; ``/profile set <name>`` assigns the current chat, and
    ``/profile set <chat_id> <name>`` assigns a specific chat.
    """
    match = _PROFILE_RE.match(text)
    if match is None:
        return None
    mention = match.group(1)
    if mention and bot_username and mention.lower() != bot_username.lower():
        return None

    args = (match.group(2) or "").split()
    if not args:
        return ProfileCommand("profile_show")

    sub = args[0].lower()
    if sub == "list":
        return ProfileCommand("profile_list")
    if sub == "show":
        chat_id = (
            int(args[1])
            if len(args) >= 2 and args[1].lstrip("-").isdigit()
            else None
        )
        return ProfileCommand("profile_show", chat_id=chat_id)
    if sub == "set" and len(args) == 2:
        return ProfileCommand("profile_set", profile_name=args[1].upper())
    if sub == "set" and len(args) == 3 and args[1].lstrip("-").isdigit():
        return ProfileCommand(
            "profile_set", profile_name=args[2].upper(), chat_id=int(args[1])
        )
    return None
