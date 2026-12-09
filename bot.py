"""A small Telegram bot with context-aware and no-context modes.

Context mode
    Triggered by an ``@bot`` mention in groups, or by any message in a private
    chat. The bot collects earlier chat messages newest-first, asks the AI
    after each chunk whether the context is already enough, stops as soon as it
    is, and answers.

``/nc <question>``
    Answers with no conversation context (no-context mode).

``/reset``
    Clears the chat's recorded history.

Attachments
    Images, documents and voice messages are analysed when the message carries
    a caption/question and either (a) it is sent in a private chat, or (b) it
    triggers the bot in a group. Replying with a question to an attachment
    analyses that attachment under the same addressing rules.

``/image <prompt>`` / ``/video <prompt>``
    Generate an image or video. Available only in the chat types enabled by
    the owner (private chats by default).

Run with::

    cp .env.example .env   # fill in TELEGRAM_BOT_TOKEN and AI_API_KEY
    pip install -r requirements.txt
    python bot.py
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import suppress

from telegram import Message, Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    ContextTypes,
    MessageHandler,
    filters,
)

from access import (
    AllowlistStore,
    AllowlistStoreError,
    AdminCommand,
    ProfileCommand,
    authorize,
    parse_admin_command,
    parse_profile_command,
)
from ai_client import AIClient, AIError, TokenUsage, ZERO_USAGE
from attachments import (
    select_attachment,
    select_attachment_for_message,
)
from config import Settings, validate_settings
from context import ContextManager
from documents import (
    ExtractionError,
    build_generated_file,
    extract_text,
    sanitise_filename,
)
from finance import BudgetExceeded, FinancialBudget, Pricing
from history import ChatHistory, ChatMessage
from monitoring import AnomalyThresholds, Monitor
from multimodal import (
    TASK_AUDIO_GENERATION,
    TASK_AUDIO_TRANSCRIPTION,
    TASK_AUDIO_UNDERSTANDING,
    TASK_DOCUMENT,
    TASK_TEXT,
    TASK_IMAGE_GENERATION,
    TASK_VIDEO_GENERATION,
    TASK_VISION,
    ProviderError,
    RoutingError,
    build_adapters,
    detect_format,
    resolve_route,
    sniff_image_size,
)
from profiles import EffectiveProfile, ProfileError, ProfileManager
from prompt_injection import (
    OUTCOME_BLOCKED,
    OUTCOME_SUSPICIOUS,
    PromptInjectionDetector,
)
from rate_limit import (
    REASON_EMERGENCY_SHUTDOWN,
    RateLimitDecision,
    RateLimiter,
)
from spam_guard import SpamGuard
from tool_security import ArgumentField, ToolGate, ToolRegistry, ToolSpec
from utils import parse_trigger, split_message
from websearch import SearchError, build_search_provider, fetch_page, format_results

logger = logging.getLogger(__name__)

class AttachmentContentError(RuntimeError):
    """The attachment was readable as a file but its text could not be extracted."""


class AttachmentTooLarge(RuntimeError):
    """The attachment exceeded the configured size limit."""


class AttachmentDownloadError(RuntimeError):
    """The attachment could not be downloaded from Telegram."""


MAX_REPLY_CHAIN_DEPTH = 20
BUSY_NOTICE = "⏳ Still working on the previous request. Please wait."
COOLDOWN_NOTICE = "⏳ Please wait a few seconds before sending another request."
RATE_LIMIT_NOTICE = "⏳ Rate limit reached. Please try again later."
EMERGENCY_SHUTDOWN_NOTICE = "🛑 The bot is temporarily paused by the owner."
BUDGET_NOTICE = "💳 The budget for this request has been reached. Please try again later."
INJECTION_REFUSAL = "I can't help with that request."
FEATURE_DISABLED_NOTICE = "This feature is not available in this chat."
UNSUPPORTED_NOTICE = "Sorry, I can't process that file yet."
FILE_TOO_LARGE_NOTICE = "That file is too large for me to process."
NO_TEXT_NOTICE = "No extractable text was found in that file."
UNSUPPORTED_IMAGE_NOTICE = "That image format isn't supported."
VOICE_TOO_LONG_NOTICE = "That voice message is too long for me to process."
ATTACHMENT_FAILED_NOTICE = "Sorry, I couldn't process that attachment."
GENERATION_FAILED_NOTICE = "Sorry, the generation failed. Please try again later."
WEB_SEARCH_UNAVAILABLE_NOTICE = "Web search is not available right now."
ASK_WHAT_TO_DO_NOTICE = "What would you like to know?"


# ---------------------------------------------------------------------------
# Telegram message helpers
# ---------------------------------------------------------------------------


def _message_text(message: Message) -> str:
    return (message.text or message.caption or "").strip()


def _author_name(message: Message) -> str:
    if message.from_user is not None:
        return (
            message.from_user.full_name
            or message.from_user.username
            or str(message.from_user.id)
        )
    if message.sender_chat is not None:
        return message.sender_chat.title or "Unknown"
    return "Unknown"


def _user_id(message: Message) -> int | None:
    if message.from_user is not None:
        return message.from_user.id
    if message.sender_chat is not None:
        return message.sender_chat.id
    return None


def _user_display(user: object) -> str:
    name = getattr(user, "full_name", None) or getattr(user, "username", None)
    if name:
        return name
    uid = getattr(user, "id", None)
    return str(uid) if uid is not None else "unknown"


def _chat_display(chat: object) -> str:
    title = getattr(chat, "title", None) or getattr(chat, "username", None)
    if title:
        return title
    cid = getattr(chat, "id", None)
    return str(cid) if cid is not None else "unknown"


def _forward_origin_label(origin: object) -> str:
    """Render a short, unambiguous label for a forwarded message's origin."""
    kind = getattr(origin, "type", None)

    if kind == "user":
        user = getattr(origin, "sender_user", None)
        if user is None:
            return "user unknown"
        uid = getattr(user, "id", None)
        if uid is not None:
            return f"user {_user_display(user)} (id {uid})"
        return f"user {_user_display(user)}"

    if kind == "hidden_user":
        name = getattr(origin, "sender_user_name", None) or "unknown"
        return f"user {name}"

    if kind == "chat":
        chat = getattr(origin, "sender_chat", None)
        return f"chat {_chat_display(chat)}" if chat is not None else "chat unknown"

    if kind == "channel":
        chat = getattr(origin, "chat", None)
        label = f"channel {_chat_display(chat)}" if chat is not None else "channel unknown"
        signature = getattr(origin, "author_signature", None)
        if signature:
            label += f" (by {signature})"
        return label

    return "unknown source"


# ---------------------------------------------------------------------------
# Owner admin commands
# ---------------------------------------------------------------------------


def _resolve_admin_target(message: Message, cmd: AdminCommand) -> int | None:
    """Return the numeric target of an admin command.

    The command may carry an explicit ID, or (for ``allow``/``deny``) a reply
    whose author's ID is used.
    """
    if cmd.target_id is not None:
        return cmd.target_id
    reply = message.reply_to_message
    if reply is not None and reply.from_user is not None:
        return reply.from_user.id
    return None


def _build_tool_gate(max_argument_chars: int) -> ToolGate:
    """Register the bot's privileged operations as tools (TS-09 allowlist).

    Each admin action is an external action, treated as an untrusted request
    and gated by the tool-security layer. Sensitive/irreversible actions require
    approval (in this bot, the owner issuing the command *is* that approval).
    """
    registry = ToolRegistry()
    target_field = (ArgumentField("target_id", int, required=False),)

    for action in ("allow_user", "allow_chat"):
        registry.register(ToolSpec(action, fields=target_field))
    for action in ("deny_user", "deny_chat"):
        registry.register(
            ToolSpec(
                action,
                sensitive=True,
                requires_approval=True,
                fields=target_field,
            )
        )
    for action in ("list", "budget_status", "ratelimit_status", "stats", "features"):
        registry.register(ToolSpec(action))
    for action in ("reload", "ratelimit_on", "ratelimit_off", "budget_reset"):
        registry.register(
            ToolSpec(action, sensitive=True, requires_approval=True)
        )

    return ToolGate(registry, max_argument_chars=max_argument_chars)


def _format_stats(summary: dict) -> str:
    """Render a monitoring summary for the owner-only /stats command.

    Shows only the global view (plus top users/chats), since the caller is the
    owner. Costs are formatted compactly.
    """
    totals = summary["totals"]
    lines = [
        f"📊 Requests: {totals['requests']}",
        f"Tokens: in={totals['input_tokens']} out={totals['output_tokens']}",
        f"Cost: est={totals['estimated_cost']:.6f} act={totals['actual_cost']:.6f}",
    ]

    statuses = summary.get("by_status", {})
    if statuses:
        lines.append(
            "Status: " + ", ".join(f"{k}={v}" for k, v in sorted(statuses.items()))
        )

    models = summary.get("by_model", {})
    if models:
        lines.append(
            "Models: "
            + ", ".join(
                f"{name} ({info['requests']}, {info['actual_cost']:.6f})"
                for name, info in sorted(models.items())
            )
        )

    top_users = sorted(
        summary.get("by_user", {}).items(),
        key=lambda kv: kv[1]["requests"],
        reverse=True,
    )[:5]
    if top_users:
        lines.append(
            "Top users: "
            + ", ".join(f"{uid} ({info['requests']})" for uid, info in top_users)
        )

    return "\n".join(lines)


def _format_features(settings: Settings, adapters: dict, chat_type: str | None) -> str:
    """Report effective feature availability without exposing credentials."""
    lines = []
    
    # Generation features with per-chat-type switches
    for label, switch_name, task in (
        ("file generation", "file_generation_enabled", TASK_TEXT),
        ("image generation", "image_generation_enabled", TASK_IMAGE_GENERATION),
        ("video generation", "video_generation_enabled", TASK_VIDEO_GENERATION),
        ("speech generation", "audio_generation_enabled", TASK_AUDIO_GENERATION),
    ):
        switch = getattr(settings, switch_name, None)
        enabled = switch.allows(chat_type) if hasattr(switch, "allows") else False
        route = task in adapters or _route_ok(settings, "text" if switch_name == "file_generation_enabled" else None)
        lines.append(f"{label}: {'enabled' if enabled and route else 'disabled'}")

    # Capability features (model-based, no per-chat-type switch)
    for label, model_attr, task in (
        ("vision", "vision_model", TASK_VISION),
        ("documents", "document_model", TASK_DOCUMENT),
        ("transcription", "audio_transcription_model", TASK_AUDIO_TRANSCRIPTION),
        ("audio understanding", "audio_understanding_model", TASK_AUDIO_UNDERSTANDING),
        ("speech generation", "audio_generation_model", TASK_AUDIO_GENERATION),
    ):
        has_model = bool(getattr(settings, model_attr, ""))
        route = task in adapters
        lines.append(f"{label}: {'enabled' if has_model and route else 'disabled'}")

    lines.append(f"web search: {'enabled' if _web_search_allowed(settings) else 'disabled'}")
    return "\n".join(lines)


def _format_effective(effective: EffectiveProfile) -> str:
    """Render a resolved security profile for the owner /profile command."""
    tools = (
        ", ".join(sorted(effective.tools_allowed))
        if effective.tools_allowed is not None
        else "all"
    )
    return (
        f"Profile: {effective.profile_name}\n"
        f"Tokens: out={effective.max_output_tokens} in={effective.max_input_tokens}\n"
        f"Context: msgs={effective.context_max_messages} "
        f"age={effective.context_max_age_seconds}s "
        f"rounds={effective.context_max_check_rounds} "
        f"tokens={effective.context_max_tokens} chars={effective.context_max_chars}\n"
        f"Rate: user={effective.user_requests_per_minute}/min "
        f"chat={effective.chat_requests_per_minute}/min "
        f"concurrent={effective.user_max_concurrent}\n"
        f"Daily tokens: user={effective.user_daily_tokens} "
        f"chat={effective.chat_daily_tokens}\n"
        f"Injection block: {effective.prompt_injection_block}\n"
        f"Tools: {tools}"
    )


async def _handle_profile_command(
    message: Message,
    cmd: ProfileCommand,
    store: AllowlistStore,
    settings: Settings,
    profiles: ProfileManager,
) -> None:
    """Execute an owner-only security-profile command."""
    decision = authorize(
        user_id=_user_id(message),
        chat_id=message.chat_id,
        chat_type=message.chat.type,
        operation="admin",
        owner_id=settings.owner_user_id,
        store=store,
    )
    if not decision.allowed:
        return

    actor = _user_id(message)

    if cmd.action == "profile_list":
        names = ", ".join(sorted(profiles.list_profiles()))
        await message.reply_text(f"Profiles: {names}")
        return

    if cmd.action == "profile_show":
        chat_id = cmd.chat_id if cmd.chat_id is not None else message.chat_id
        await message.reply_text(_format_effective(profiles.resolve(chat_id)))
        return

    if cmd.action == "profile_set":
        chat_id = cmd.chat_id if cmd.chat_id is not None else message.chat_id
        name = cmd.profile_name
        try:
            profiles.assign_profile(chat_id, name)
        except ProfileError as exc:
            await message.reply_text(f"⚠ {exc}")
            return
        await message.reply_text(f"✅ Chat {chat_id} set to profile {name}.")
        logger.info("audit profile_set chat=%s profile=%s by=%s", chat_id, name, actor)
        return


async def _handle_admin_command(
    message: Message,
    cmd: AdminCommand,
    store: AllowlistStore,
    owner_id: int | None,
    rate_limiter: RateLimiter,
    budget: FinancialBudget,
    tool_gate: ToolGate,
    monitor: Monitor,
    settings: Settings,
    adapters: dict,
) -> None:
    """Execute an owner-only admin command, silently ignoring non-owners."""
    decision = authorize(
        user_id=_user_id(message),
        chat_id=message.chat_id,
        chat_type=message.chat.type,
        operation="admin",
        owner_id=owner_id,
        store=store,
    )
    if not decision.allowed:
        logger.debug("Denied admin command %s (reason=%s)", cmd.action, decision.reason)
        return

    actor = _user_id(message)

    # TS-09: route the action through the tool-security gate (explicit allowlist,
    # strict argument validation, authorization, and audit). The authorize()
    # call above already established the caller is the owner, so the owner
    # issuing this command is the required approval for sensitive actions.
    tool_args: dict = {}
    if cmd.target_id is not None:
        tool_args["target_id"] = cmd.target_id
    outcome = tool_gate.dispatch(
        cmd.action,
        tool_args,
        is_owner=True,
        approval_granted=True,
        actor=actor,
        chat_id=message.chat_id,
    )
    if not outcome.allowed:
        logger.warning(
            "Admin tool rejected action=%s reason=%s", cmd.action, outcome.reason
        )
        return

    if cmd.action == "ratelimit_on":
        rate_limiter.set_emergency_shutdown(True)
        await message.reply_text(
            "🛑 Emergency shutdown enabled: all model calls are now rejected."
        )
        logger.info("audit ratelimit_on by=%s", actor)
        return
    if cmd.action == "ratelimit_off":
        rate_limiter.set_emergency_shutdown(False)
        await message.reply_text("✅ Emergency shutdown disabled.")
        logger.info("audit ratelimit_off by=%s", actor)
        return
    if cmd.action == "ratelimit_status":
        state = "on" if rate_limiter.emergency_shutdown else "off"
        await message.reply_text(f"Rate-limit emergency shutdown is {state}.")
        logger.info("audit ratelimit_status by=%s state=%s", actor, state)
        return

    if cmd.action == "budget_status":
        status = budget.global_status()
        if status.unlimited:
            await message.reply_text("ℹ️ No global budget configured (unlimited).")
        else:
            await message.reply_text(
                f"💳 Budget: {status.spent:.4f} spent, "
                f"{status.available:.4f} remaining (limit {status.limit:.4f})."
            )
        logger.info("audit budget_status by=%s", actor)
        return
    if cmd.action == "budget_reset":
        budget.reset()
        await message.reply_text("🔄 Budgets reset.")
        logger.info("audit budget_reset by=%s", actor)
        return

    if cmd.action == "features":
        await message.reply_text(_format_features(settings, adapters, message.chat.type))
        logger.info("audit features by=%s", actor)
        return

    if cmd.action == "stats":
        await message.reply_text(_format_stats(monitor.summary()))
        logger.info("audit stats by=%s", actor)
        return

    if cmd.action == "list":
        users = sorted(store.users)
        chats = sorted(store.chats)
        await message.reply_text(
            "✅ Allowlist\n"
            f"Users ({len(users)}): {', '.join(map(str, users)) or '—'}\n"
            f"Chats ({len(chats)}): {', '.join(map(str, chats)) or '—'}"
        )
        logger.info("audit list by=%s", actor)
        return

    if cmd.action == "reload":
        store.reload()
        await message.reply_text(
            "🔄 Allowlist reloaded." if store.available else "⚠ Reload failed; failing closed."
        )
        logger.info("audit reload by=%s available=%s", actor, store.available)
        return

    target = _resolve_admin_target(message, cmd)
    if target is None:
        await message.reply_text(
            "Usage:\n"
            "/allow <user_id>  or  reply to a message and /allow\n"
            "/deny <user_id>   or  reply to a message and /deny\n"
            "/allowchat <chat_id>\n"
            "/denychat <chat_id>\n"
            "/list\n"
            "/reload"
        )
        return

    if cmd.action == "allow_user":
        store.add_user(target)
        await message.reply_text(f"✅ Allowed user {target}.")
        logger.info("audit allow_user id=%s by=%s", target, actor)
    elif cmd.action == "deny_user":
        store.remove_user(target)
        await message.reply_text(f"🚫 Denied user {target}.")
        logger.info("audit deny_user id=%s by=%s", target, actor)
    elif cmd.action == "allow_chat":
        store.add_chat(target)
        await message.reply_text(f"✅ Allowed chat {target}.")
        logger.info("audit allow_chat id=%s by=%s", target, actor)
    elif cmd.action == "deny_chat":
        store.remove_chat(target)
        await message.reply_text(f"🚫 Denied chat {target}.")
        logger.info("audit deny_chat id=%s by=%s", target, actor)


def _to_chat_message(message: Message, *, text: str | None = None) -> ChatMessage | None:
    content = text if text is not None else _message_text(message)
    if not content:
        return None
    origin = getattr(message, "forward_origin", None)
    return ChatMessage(
        message_id=message.message_id,
        author=_author_name(message),
        text=content,
        is_bot=bool(message.from_user and message.from_user.is_bot),
        created_at=message.date.timestamp() if message.date else 0.0,
        user_id=_user_id(message),
        chat_id=getattr(message, "chat_id", None),
        content_type="caption" if message.caption else "text",
        forwarded=origin is not None,
        forward_origin=_forward_origin_label(origin) if origin is not None else None,
    )


def _reply_chain(message: Message) -> list[ChatMessage]:
    """Walk the Telegram reply chain, oldest first."""
    chain: list[ChatMessage] = []
    current = message.reply_to_message

    while current is not None and len(chain) < MAX_REPLY_CHAIN_DEPTH:
        converted = _to_chat_message(current)
        if converted is not None:
            chain.append(converted)
        current = current.reply_to_message

    chain.reverse()
    return chain


# ---------------------------------------------------------------------------
# Sending answers
# ---------------------------------------------------------------------------


async def _keep_typing(bot, chat_id: int) -> None:
    try:
        while True:
            await bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
            await asyncio.sleep(4)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.debug("Could not send typing indicator", exc_info=True)


async def _send_answer(bot, message: Message, text: str) -> list[Message]:
    sent: list[Message] = []
    for index, part in enumerate(split_message(text)):
        if index == 0:
            sent.append(await message.reply_text(part))
        else:
            sent.append(await bot.send_message(chat_id=message.chat_id, text=part))
    return sent


async def _send_rejection_notice(
    message: Message,
    guard: SpamGuard,
    text: str,
) -> None:
    """Send at most one rejection notice per chat per cooldown window."""
    if not guard.allow_notice(message.chat_id):
        return
    try:
        await message.reply_text(text)
    except Exception:
        logger.warning("Could not send rejection notice", exc_info=True)


def _rate_limit_notice(decision: RateLimitDecision) -> str:
    """Render a clear, non-sensitive notice for a rate-limit rejection."""
    if decision.reason == REASON_EMERGENCY_SHUTDOWN:
        return EMERGENCY_SHUTDOWN_NOTICE
    if decision.retry_after > 0:
        seconds = max(1, int(decision.retry_after + 0.999))
        return f"⏳ Rate limit reached. Try again in {seconds}s."
    return RATE_LIMIT_NOTICE




# ---------------------------------------------------------------------------
# Attachment and generation helpers
# ---------------------------------------------------------------------------

_IMAGE_FORMATS = {".png", ".jpg", ".jpeg", ".gif", ".webp"}


def _attachment_marker(message: Message) -> str:
    """Placeholder text recorded in history for an attachment message."""
    attachment = select_attachment(message)
    if attachment is None:
        target = getattr(message, "reply_to_message", None)
        attachment = select_attachment(target) if target is not None else None
    if attachment is None:
        return "[attachment]"
    return f"[{attachment.kind} attachment]"


def _switch_allows(settings, name: str, chat_type: str | None) -> bool:
    switch = getattr(settings, name, None)
    if switch is None:
        return False
    return bool(switch.allows(chat_type))


def _setting(settings: Settings, name: str, default):
    return getattr(settings, name, default)


def _web_search_allowed(settings: Settings) -> bool:
    if not settings.web_search_enabled:
        return False
    if settings.web_search_mode not in {"explicit", "automatic"}:
        return False
    return bool(settings.web_search_provider and settings.web_search_base_url)


def _validate_image_bytes(data: bytes, settings: Settings) -> str | None:
    """Validate image payload; return an error message or ``None`` if OK."""
    if len(data) > settings.max_image_bytes:
        return FILE_TOO_LARGE_NOTICE
    ext = detect_format(None, data, _IMAGE_FORMATS)
    if ext not in _IMAGE_FORMATS:
        return UNSUPPORTED_IMAGE_NOTICE
    dims = sniff_image_size(data)
    if dims is None:
        return UNSUPPORTED_IMAGE_NOTICE
    width, height = dims
    if width <= 0 or height <= 0:
        return UNSUPPORTED_IMAGE_NOTICE
    if max(width, height) > settings.max_image_dimension:
        return FILE_TOO_LARGE_NOTICE
    return None


def _sniff_image_mime(data: bytes) -> str:
    ext = detect_format(None, data, _IMAGE_FORMATS) or ".png"
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }.get(ext, "image/png")


async def _download_attachment(
    bot, attachment, settings: Settings
) -> bytes:
    """Download an attachment within the configured size cap."""
    try:
        tg_file = await bot.get_file(attachment.file_id)
    except Exception as exc:
        logger.warning("Telegram getFile failed: %s", exc)
        raise AttachmentDownloadError("could not fetch the file from Telegram") from exc
    declared = getattr(tg_file, "file_size", None) or attachment.declared_size
    if declared is not None and declared > _max_attachment_bytes(attachment, settings):
        raise AttachmentTooLarge("declared attachment size exceeds the configured limit")
    try:
        data = await asyncio.wait_for(
            tg_file.download_as_bytearray(),
            timeout=getattr(settings, "attachment_download_timeout_seconds", 60.0),
        )
    except Exception as exc:
        logger.warning("Telegram file download failed: %s", exc)
        raise AttachmentDownloadError("could not download the attachment") from exc
    if len(data) > _max_attachment_bytes(attachment, settings):
        raise AttachmentTooLarge("attachment exceeds the configured size limit")
    return bytes(data)


def _attachment_timeout(attachment, settings: Settings) -> float:
    if attachment.kind == "image":
        return getattr(settings, "image_processing_timeout_seconds", 120.0)
    if attachment.kind in {"voice", "audio"}:
        return getattr(settings, "audio_processing_timeout_seconds", 300.0)
    return getattr(settings, "document_processing_timeout_seconds", 120.0)


def _max_attachment_bytes(attachment, settings: Settings) -> int:
    if attachment.kind == "image":
        return settings.max_image_bytes
    if attachment.kind in {"voice", "audio"}:
        return settings.max_audio_bytes
    return settings.max_document_bytes


async def _send_document_bytes(
    message: Message,
    data: bytes,
    filename: str,
    caption: str | None = None,
) -> None:
    from telegram import InputFile

    await message.reply_document(
        document=InputFile(data, filename=filename),
        caption=caption,
    )


async def _send_photo_bytes(
    message: Message,
    data: bytes,
    filename: str = "image.png",
    caption: str | None = None,
) -> None:
    from telegram import InputFile

    await message.reply_photo(photo=InputFile(data, filename=filename), caption=caption)


async def _send_video_bytes(
    message: Message,
    data: bytes,
    filename: str = "video.mp4",
    caption: str | None = None,
) -> None:
    from telegram import InputFile

    await message.reply_video(video=InputFile(data, filename=filename), caption=caption)


async def _send_audio_bytes(
    message: Message,
    data: bytes,
    filename: str = "audio.mp3",
    caption: str | None = None,
) -> None:
    from telegram import InputFile

    await message.reply_audio(audio=InputFile(data, filename=filename), caption=caption)


# ---------------------------------------------------------------------------
# File / image / video generation helpers
# ---------------------------------------------------------------------------

# Extensions the file generator accepts, in the order the usage message shows them.
_FILE_GENERATION_HINT = (
    "Supported file types: .txt, .md, source code, .docx, .pdf"
)


def _parse_file_request(prompt: str) -> tuple[str, str, str] | None:
    """Split "<filename> <content request>" into (filename, extension, request).

    The filename must be the first whitespace-delimited token and carry an
    extension. Returns ``None`` when no usable filename is given.
    """
    parts = prompt.strip().split(None, 1)
    if len(parts) != 2:
        return None
    candidate, rest = parts
    if candidate.startswith("."):
        return None
    dot = candidate.rfind(".")
    if dot <= 0:
        return None
    ext = candidate[dot:].lower()
    if not ext.isalnum() and not (len(ext) > 1 and ext[1:].isalnum()):
        return None
    return candidate, ext, rest


def _sanitise_requested_filename(name: str, default_stem: str = "file") -> str:
    cleaned = sanitise_filename(name, default_stem)
    if "." not in cleaned:
        cleaned += ".txt"
    return cleaned


# ---------------------------------------------------------------------------
# Update handler
# ---------------------------------------------------------------------------


async def _answer_attachment_impl(
    *,
    settings: Settings,
    adapters: dict,
    ai: AIClient,
    attachment,
    prompt: str,
    message: Message,
    user_id: int | None,
    chat_id: int,
    injection: PromptInjectionDetector,
    bot,
    budget: FinancialBudget,
) -> tuple[str, "TokenUsage", dict]:
    """Analyse an attachment. Raises ProviderError/RoutingError/AIError."""
    flat_cost = getattr(settings, "attachment_cost_estimate", 0.0) or 0.0
    reserved = False
    if flat_cost:
        if not budget.reserve(user_id, chat_id, flat_cost):
            raise BudgetExceeded("The configured budget would be exceeded.")
        reserved = True

    try:
        data = await _download_attachment(bot, attachment, settings)

        if attachment.kind == "image":
            problem = _validate_image_bytes(data, settings)
            if problem == FILE_TOO_LARGE_NOTICE:
                raise AttachmentTooLarge("image is too large")
            if problem:
                raise AttachmentContentError("unsupported or invalid image")
            mime = _sniff_image_mime(data)
            route = resolve_route(settings, TASK_VISION)
            result = await ai.analyze_image(
                data,
                mime,
                prompt,
                model=route.model,
                base_url=route.base_url,
                api_key=route.api_key,
                user_id=user_id,
                chat_id=chat_id,
            ) + ({"task": TASK_VISION, "bytes": len(data), "input_type": "image"},)
        elif attachment.kind in {"voice", "audio"}:
            duration = attachment.duration_seconds
            if duration is not None and duration > settings.max_audio_duration_seconds:
                raise AttachmentContentError("audio too long")
            ext = ".ogg" if (attachment.filename or "").lower().endswith((".ogg", ".oga")) else None
            ext = ext or ("." + (attachment.filename or "audio.ogg").rsplit(".", 1)[-1].lower())
            transcription = adapters.get(TASK_AUDIO_TRANSCRIPTION)
            understanding = resolve_route(settings, TASK_AUDIO_UNDERSTANDING) if _route_ok(settings, TASK_AUDIO_UNDERSTANDING) else None

            if understanding is not None:
                audio_format = (ext.lstrip(".") or "ogg")
                if audio_format not in {"ogg", "oga", "mp3", "wav", "flac", "m4a", "mp4"}:
                    raise AttachmentContentError("unsupported file type")
                result = await ai.analyze_audio(
                    data,
                    prompt,
                    model=understanding.model,
                    base_url=understanding.base_url,
                    api_key=understanding.api_key,
                    mime=f"audio/{audio_format}",
                    audio_format=audio_format,
                    user_id=user_id,
                    chat_id=chat_id,
                ) + ({"task": TASK_AUDIO_UNDERSTANDING, "bytes": len(data), "input_type": "audio"},)
            elif transcription is not None:
                text = await transcription.transcribe(data, filename=attachment.filename or "audio.ogg")
                verdict = injection.analyze(text)
                if verdict.outcome == OUTCOME_BLOCKED:
                    logger.warning("injection blocked in voice transcript")
                    raise AttachmentContentError("the transcript contained disallowed instructions")
                doc_route = (
                    resolve_route(settings, TASK_DOCUMENT)
                    if _route_ok(settings, TASK_DOCUMENT)
                    else resolve_route(settings, TASK_TEXT)
                )
                answer, usage = await ai.analyze_document(
                    f"Voice transcript:\n{text}",
                    prompt,
                    model=doc_route.model,
                    base_url=doc_route.base_url,
                    api_key=doc_route.api_key,
                    provenance="voice transcript",
                    user_id=user_id,
                    chat_id=chat_id,
                )
                result = answer, usage, {"task": TASK_AUDIO_TRANSCRIPTION, "bytes": len(data), "input_type": "audio"}
            else:
                raise RoutingError("no audio route configured")

        else:
            # documents
            ext = detect_format(
                attachment.filename,
                data,
                settings.document_text_extensions | settings.document_code_extensions | {".pdf", ".docx"},
            )
            if ext is None:
                raise AttachmentContentError("unsupported file type")
            try:
                text, meta = extract_text(
                    data, ext,
                    max_chars=settings.max_extracted_text_chars,
                    max_pages=settings.max_document_pages,
                )
            except ExtractionError as exc:
                raise AttachmentContentError(str(exc)) from exc

            verdict = injection.analyze(text)
            if verdict.outcome == OUTCOME_BLOCKED:
                logger.warning("injection blocked in document text ext=%s", ext)
                raise AttachmentContentError("the document contained disallowed instructions")

            route = (
                resolve_route(settings, TASK_DOCUMENT)
                if _route_ok(settings, TASK_DOCUMENT)
                else resolve_route(settings, TASK_TEXT)
            )
            provenance = f"{attachment.filename or 'attachment'} ({ext})"
            answer, usage = await ai.analyze_document(
                text,
                prompt,
                model=route.model,
                base_url=route.base_url,
                api_key=route.api_key,
                provenance=provenance,
                user_id=user_id,
                chat_id=chat_id,
            )
            token_limit = getattr(settings, "max_document_input_tokens", 0)
            if token_limit and ai.count_input_tokens([{"role": "user", "content": text}]) > token_limit:
                from token_budget import truncate_context_to_tokens
                text = truncate_context_to_tokens(text, token_limit, ai._counter)
                meta["truncated"] = True
            if meta.get("truncated") or meta.get("page_limit_reached"):
                answer += "\n\n[Note: the document was truncated before analysis.]"
            result = answer, usage, {
                "task": TASK_DOCUMENT,
                "bytes": len(data),
                "ext": ext,
                "input_type": "document",
            }


    except (AttachmentContentError, AttachmentTooLarge, AttachmentDownloadError):
        if reserved:
            budget.release(user_id, chat_id, flat_cost)
        raise
    except BaseException:
        # A provider was invoked: keep the configured flat charge and reconcile it.
        if reserved:
            budget.reconcile(user_id, chat_id, flat_cost, flat_cost)
        raise
    if reserved:
        budget.reconcile(user_id, chat_id, flat_cost, flat_cost)
    return result


async def _answer_attachment(**kwargs) -> tuple[str, TokenUsage, dict]:
    """Bound download, extraction and provider time for one attachment."""
    return await asyncio.wait_for(
        _answer_attachment_impl(**kwargs),
        timeout=_attachment_timeout(kwargs["attachment"], kwargs["settings"]),
    )


def _route_ok(settings: Settings, task: str) -> bool:
    try:
        resolve_route(settings, task)
    except RoutingError:
        return False
    return True


async def _run_special_command(
    mode: str,
    *,
    message: Message,
    prompt: str,
    settings: Settings,
    adapters: dict,
    ai: AIClient,
    user_id: int | None,
    chat_id: int,
    bot,
    budget: FinancialBudget,
    injection: PromptInjectionDetector,
) -> dict:
    """Handle /file, /search, /image and /video. Sends its own replies."""
    if mode == "image":
        return await _generate_image(
            adapters, message, prompt, settings,
            user_id=user_id, chat_id=chat_id, budget=budget,
        )
    if mode == "video":
        return await _generate_video(
            adapters, message, prompt, settings,
            user_id=user_id, chat_id=chat_id, budget=budget,
        )
    if mode == "file":
        return await _generate_file(message, prompt, settings, ai, user_id, chat_id)
    if mode == "search":
        return await _run_web_search(
            message, prompt, settings, ai, user_id, chat_id,
            author=_author_name(message), bot=bot, budget=budget, injection=injection,
        )
    if mode in {"audio", "speech"}:
        return await _generate_audio(
            adapters, message, prompt, settings,
            user_id=user_id, chat_id=chat_id, budget=budget,
        )
    return {"task_category": mode}


async def _generate_image(
    adapters,
    message: Message,
    prompt: str,
    settings: Settings,
    *,
    user_id: int | None,
    chat_id: int,
    budget: FinancialBudget,
) -> dict:
    adapter = adapters.get(TASK_IMAGE_GENERATION)
    if adapter is None:
        await message.reply_text(FEATURE_DISABLED_NOTICE)
        return {"task_category": TASK_IMAGE_GENERATION, "input_bytes": len(prompt.encode()), "status": "rejected"}
    if not prompt.strip():
        await message.reply_text("Usage: /image <prompt>")
        return {"task_category": TASK_IMAGE_GENERATION, "input_bytes": 0, "status": "rejected"}
    if len(prompt) > settings.max_generation_prompt_chars:
        await message.reply_text(
            f"That prompt is too long (max {settings.max_generation_prompt_chars} characters)."
        )
        return {"task_category": TASK_IMAGE_GENERATION, "input_bytes": len(prompt.encode()), "status": "rejected"}
    cost = settings.image_generation_cost_estimate
    if cost and not budget.reserve(user_id, chat_id, cost):
        await message.reply_text(BUDGET_NOTICE)
        return {"task_category": TASK_IMAGE_GENERATION, "input_bytes": len(prompt.encode()), "status": "rejected"}
    try:
        image_bytes, url = await adapter.generate(prompt, size=settings.image_generation_size)
    except ProviderError:
        if cost:
            budget.release(user_id, chat_id, cost)
        logger.exception("image generation failed")
        await message.reply_text(GENERATION_FAILED_NOTICE)
        return {"task_category": TASK_IMAGE_GENERATION, "input_bytes": len(prompt.encode()), "status": "failed"}
    if cost:
        budget.reconcile(user_id, chat_id, cost, cost)
    if image_bytes is not None:
        problem = _validate_image_bytes(image_bytes, settings)
        if problem:
            await message.reply_text(problem)
            return {"task_category": TASK_IMAGE_GENERATION, "input_bytes": len(prompt.encode()), "status": "failed"}
        await _send_photo_bytes(message, image_bytes, filename="generated.png")
    elif url:
        # Provider-hosted URLs may be signed/internal; do not echo them to users.
        await message.reply_text(GENERATION_FAILED_NOTICE)
        return {"task_category": TASK_IMAGE_GENERATION, "input_bytes": len(prompt.encode()), "status": "failed"}
    else:
        await message.reply_text(GENERATION_FAILED_NOTICE)
        return {"task_category": TASK_IMAGE_GENERATION, "input_bytes": len(prompt.encode()), "status": "failed"}
    return {"task_category": TASK_IMAGE_GENERATION, "input_bytes": len(prompt.encode()), "status": "completed"}


async def _generate_video(
    adapters,
    message: Message,
    prompt: str,
    settings: Settings,
    *,
    user_id: int | None,
    chat_id: int,
    budget: FinancialBudget,
) -> dict:
    adapter = adapters.get(TASK_VIDEO_GENERATION)
    if adapter is None:
        await message.reply_text(FEATURE_DISABLED_NOTICE)
        return {"task_category": TASK_VIDEO_GENERATION, "input_bytes": len(prompt.encode()), "status": "rejected"}
    if not prompt.strip():
        await message.reply_text("Usage: /video <prompt>")
        return {"task_category": TASK_VIDEO_GENERATION, "input_bytes": 0, "status": "rejected"}
    if len(prompt) > settings.max_generation_prompt_chars:
        await message.reply_text(
            f"That prompt is too long (max {settings.max_generation_prompt_chars} characters)."
        )
        return {"task_category": TASK_VIDEO_GENERATION, "input_bytes": len(prompt.encode()), "status": "rejected"}
    cost = settings.video_generation_cost_estimate
    if cost and not budget.reserve(user_id, chat_id, cost):
        await message.reply_text(BUDGET_NOTICE)
        return {"task_category": TASK_VIDEO_GENERATION, "input_bytes": len(prompt.encode()), "status": "rejected"}
    try:
        job_id = await adapter.create_job(
            prompt,
            seconds=settings.video_generation_max_seconds,
            size=settings.video_generation_size,
        )
    except ProviderError:
        if cost:
            budget.release(user_id, chat_id, cost)
        logger.warning("video job could not be started")
        await message.reply_text(GENERATION_FAILED_NOTICE)
        return {"task_category": TASK_VIDEO_GENERATION, "input_bytes": len(prompt.encode()), "status": "failed"}

    await message.reply_text("🎬 Working on your video… I'll send it when it's ready.")
    try:
        await adapter.wait_for_completion(job_id)
        data = await adapter.download(job_id)
    except ProviderError:
        # The provider may already have charged us; keep the reservation
        # (reconcile at full cost) so budgets reflect reality.
        if cost:
            budget.reconcile(user_id, chat_id, cost, cost)
        logger.warning("video generation failed for job %s", job_id)
        await message.reply_text(GENERATION_FAILED_NOTICE)
        return {"task_category": TASK_VIDEO_GENERATION, "input_bytes": len(prompt.encode()), "status": "failed"}
    if cost:
        budget.reconcile(user_id, chat_id, cost, cost)
    if len(data) > settings.max_video_bytes:
        await message.reply_text(FILE_TOO_LARGE_NOTICE)
        return {"task_category": TASK_VIDEO_GENERATION, "input_bytes": len(prompt.encode()), "status": "failed"}
    await _send_video_bytes(message, data, filename="video.mp4")
    return {"task_category": TASK_VIDEO_GENERATION, "input_bytes": len(prompt.encode()), "status": "completed"}


async def _generate_file(
    message: Message,
    prompt: str,
    settings: Settings,
    ai: AIClient,
    user_id: int | None,
    chat_id: int,
) -> dict:
    parsed = _parse_file_request(prompt)
    if parsed is None:
        await message.reply_text(
            "Usage: /file <name.ext> <what the file should contain>\n" + _FILE_GENERATION_HINT
        )
        return {"task_category": "file", "input_bytes": len(prompt.encode()), "status": "rejected"}
    filename, ext, content_request = parsed
    allowed = set(settings.generated_file_extension_allowlist)
    if ext not in allowed:
        await message.reply_text(
            f"Sorry, I can't generate `{ext}` files. " + _FILE_GENERATION_HINT
        )
        return {"task_category": "file", "input_bytes": len(prompt.encode()), "status": "rejected"}
    filename = _sanitise_requested_filename(filename)

    try:
        content, usage = await ai.generate_text_for_file(
            content_request, user_id=user_id, chat_id=chat_id
        )
    except BudgetExceeded:
        await message.reply_text(BUDGET_NOTICE)
        return {"task_category": "file", "input_bytes": len(prompt.encode()), "status": "rejected"}
    except AIError:
        logger.exception("file content generation failed")
        await message.reply_text(GENERATION_FAILED_NOTICE)
        return {"task_category": "file", "input_bytes": len(prompt.encode()), "status": "failed"}

    try:
        data, _mime = build_generated_file(ext, content, title=filename.rsplit(".", 1)[0])
    except ExtractionError:
        logger.exception("file build failed")
        await message.reply_text(GENERATION_FAILED_NOTICE)
        return {"task_category": "file", "input_bytes": len(prompt.encode()), "status": "failed"}

    if len(data) > settings.generated_file_max_bytes:
        await message.reply_text(FILE_TOO_LARGE_NOTICE)
        return {"task_category": "file", "input_bytes": len(prompt.encode()), "status": "rejected"}

    await _send_document_bytes(message, data, filename, caption=None)
    return {
        "task_category": "file",
        "input_bytes": len(prompt.encode()),
        "input_type": ext.lstrip("."),
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "status": "completed",
    }


async def _generate_audio(
    adapters,
    message: Message,
    prompt: str,
    settings: Settings,
    *,
    user_id: int | None,
    chat_id: int,
    budget: FinancialBudget,
) -> dict:
    """Generate speech audio from text."""
    adapter = adapters.get(TASK_AUDIO_GENERATION)
    if adapter is None:
        await message.reply_text(FEATURE_DISABLED_NOTICE)
        return {"task_category": TASK_AUDIO_GENERATION, "input_bytes": len(prompt.encode()), "status": "rejected"}
    if not prompt.strip():
        await message.reply_text("Usage: /speech <text> or /audio <text>")
        return {"task_category": TASK_AUDIO_GENERATION, "input_bytes": 0, "status": "rejected"}
    if len(prompt) > settings.max_generation_prompt_chars:
        await message.reply_text(
            f"That prompt is too long (max {settings.max_generation_prompt_chars} characters)."
        )
        return {"task_category": TASK_AUDIO_GENERATION, "input_bytes": len(prompt.encode()), "status": "rejected"}
    cost = settings.audio_generation_cost_estimate
    if cost and not budget.reserve(user_id, chat_id, cost):
        await message.reply_text(BUDGET_NOTICE)
        return {"task_category": TASK_AUDIO_GENERATION, "input_bytes": len(prompt.encode()), "status": "rejected"}
    try:
        audio_bytes, mime = await adapter.generate(
            prompt, voice=settings.audio_generation_voice, response_format=settings.audio_generation_format
        )
    except ProviderError:
        if cost:
            budget.release(user_id, chat_id, cost)
        logger.exception("audio generation failed")
        await message.reply_text(GENERATION_FAILED_NOTICE)
        return {"task_category": TASK_AUDIO_GENERATION, "input_bytes": len(prompt.encode()), "status": "failed"}
    if cost:
        budget.reconcile(user_id, chat_id, cost, cost)
    if not audio_bytes:
        await message.reply_text(GENERATION_FAILED_NOTICE)
        return {"task_category": TASK_AUDIO_GENERATION, "input_bytes": len(prompt.encode()), "status": "failed"}
    if len(audio_bytes) > settings.audio_generation_max_output_bytes:
        await message.reply_text(FILE_TOO_LARGE_NOTICE)
        return {"task_category": TASK_AUDIO_GENERATION, "input_bytes": len(prompt.encode()), "status": "failed"}
    await _send_audio_bytes(message, audio_bytes, filename=f"audio.{settings.audio_generation_format}")
    return {"task_category": TASK_AUDIO_GENERATION, "input_bytes": len(prompt.encode()), "status": "completed"}

async def _run_web_search(

    message: Message,
    prompt: str,
    settings: Settings,
    ai: AIClient,
    user_id: int | None,
    chat_id: int,
    *,
    author: str,
    bot,
    budget: FinancialBudget,
    injection: PromptInjectionDetector,
) -> dict:
    if not prompt.strip():
        await message.reply_text("Usage: /search <query>")
        return {"task_category": "web_search", "input_bytes": 0, "status": "rejected"}
    if len(prompt) > settings.max_generation_prompt_chars:
        await message.reply_text("That search query is too long.")
        return {"task_category": "web_search", "input_bytes": len(prompt.encode()), "status": "rejected"}
    provider = build_search_provider(settings)
    if provider is None:
        await message.reply_text(WEB_SEARCH_UNAVAILABLE_NOTICE)
        return {"task_category": "web_search", "input_bytes": len(prompt.encode()), "status": "failed"}

    # Reserve the configured flat cost for the search before any network call.
    search_cost = settings.web_search_cost_estimate
    if search_cost and not budget.reserve(user_id, chat_id, search_cost):
        await message.reply_text(BUDGET_NOTICE)
        return {"task_category": "web_search", "input_bytes": len(prompt.encode()), "status": "failed"}
    reconciled = False
    try:
        try:
            results = await provider.search(prompt, max_results=settings.web_search_max_results)
        except SearchError:
            logger.warning("web search failed", exc_info=True)
            await message.reply_text(WEB_SEARCH_UNAVAILABLE_NOTICE)
            if search_cost:
                budget.release(user_id, chat_id, search_cost)
            reconciled = True
            return {"task_category": "web_search", "input_bytes": len(prompt.encode()), "status": "failed"}

        if search_cost:
            budget.reconcile(user_id, chat_id, search_cost, search_cost)
            reconciled = True

        if not results:
            await message.reply_text("No sources found for that query.")
            return {"task_category": "web_search", "input_bytes": len(prompt.encode()), "status": "failed"}

        if settings.web_search_fetch_pages and settings.web_search_max_fetches > 0:
            for index, result in enumerate(results[: settings.web_search_max_fetches]):
                try:
                    _, page_text = await fetch_page(
                        result.url,
                        max_bytes=settings.web_search_max_bytes,
                        timeout=settings.web_search_timeout_seconds,
                    )
                except SearchError:
                    continue
                if page_text:
                    # Screen fetched page text before handing it to the model.
                    verdict = injection.analyze(page_text)
                    if verdict.outcome == OUTCOME_BLOCKED:
                        logger.info("web page blocked by injection filter")
                        page_text = "[page omitted: contained disallowed instructions]"
                    results[index] = type(result)(
                        title=result.title,
                        url=result.url,
                        snippet=(result.snippet + "\n" + page_text[:1500]).strip(),
                    )

        context_text = format_results(results)
        if injection.analyze(context_text).outcome == OUTCOME_BLOCKED:
            await message.reply_text(INJECTION_REFUSAL)
            return {"task_category": "web_search", "input_bytes": len(prompt.encode()), "status": "rejected"}
        answer, usage = await ai.answer_with_search(
            prompt,
            author,
            context_text,
            user_id=user_id,
            chat_id=chat_id,
        )
        # Always append the source list: the model is instructed to cite, but we
        # do not rely on it to do so (spec: never invent citations, always link).
        sources = "\n".join(
            f"[{i}] {r.title} — {r.url}" for i, r in enumerate(results, start=1)
        )
        await _send_answer(bot, message, answer)
        await _send_answer(bot, message, f"Sources:\n{sources}")
        return {
            "task_category": "web_search",
            "input_bytes": len(prompt.encode()),
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "status": "completed",
        }
    finally:
        if search_cost and not reconciled:
            budget.release(user_id, chat_id, search_cost)


async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # Only handle fresh messages; edited messages are ignored.
    if update.edited_message is not None:
        return

    message = update.effective_message
    if message is None:
        return

    # Never react to bots (including ourselves).
    if message.from_user is not None and message.from_user.is_bot:
        return

    text = _message_text(message)
    has_attachment = select_attachment_for_message(message) is not None
    if not text and not has_attachment:
        return

    chat_id = message.chat_id
    settings: Settings = context.application.bot_data["settings"]
    history: ChatHistory = context.application.bot_data["history"]
    ai: AIClient = context.application.bot_data["ai"]
    context_manager: ContextManager = context.application.bot_data["context"]
    chat_locks: dict[int, asyncio.Lock] = context.application.bot_data["chat_locks"]
    guard: SpamGuard = context.application.bot_data["spam_guard"]
    rate_limiter: RateLimiter = context.application.bot_data["rate_limiter"]
    budget: FinancialBudget = context.application.bot_data["budget"]
    tool_gate: ToolGate = context.application.bot_data["tool_gate"]
    monitor: Monitor = context.application.bot_data["monitor"]
    profiles: ProfileManager = context.application.bot_data["profiles"]
    store: AllowlistStore = context.application.bot_data["allowlist"]

    user_id = _user_id(message)

    # Owner-only admin commands are handled before anything else and are never
    # recorded as chatter.
    admin_cmd = parse_admin_command(text, context.bot.username)
    if admin_cmd is not None:
        await _handle_admin_command(
            message, admin_cmd, store, settings.owner_user_id, rate_limiter, budget,
            tool_gate, monitor, settings, context.application.bot_data.get("adapters", {}),
        )
        return

    profile_cmd = parse_profile_command(text, context.bot.username)
    if profile_cmd is not None:
        await _handle_profile_command(message, profile_cmd, store, settings, profiles)
        return

    trigger = parse_trigger(text, context.bot.username, message.chat.type)
    author = _author_name(message)

    # In private chats, don't auto-reply to forwarded messages.
    # This lets users forward a message first, then send a follow-up with instructions.
    if message.chat.type == "private" and getattr(message, "forward_date", None) is not None:
        converted = _to_chat_message(message)
        if converted is not None:
            history.add(chat_id, converted)
        elif select_attachment_for_message(message) is not None:
            converted = _to_chat_message(message, text=_attachment_marker(message))
            if converted is not None:
                history.add(chat_id, converted)
        return

    if trigger is None:
        # Keep normal group chatter for future requests, but stay silent.
        converted = _to_chat_message(message)
        if converted is not None:
            history.add(chat_id, converted)
        elif select_attachment_for_message(message) is not None:
            converted = _to_chat_message(message, text=_attachment_marker(message))
            if converted is not None:
                history.add(chat_id, converted)
        return

    # Authorization: only allowlisted users/chats (or the owner) may trigger
    # the bot. Unauthorized triggers are silently ignored; their chatter is
    # still recorded above so authorized users' requests can see the full
    # conversation.
    decision = authorize(
        user_id=user_id,
        chat_id=chat_id,
        chat_type=message.chat.type,
        operation="invoke_model",
        owner_id=settings.owner_user_id,
        store=store,
        require_user_and_chat=settings.require_user_and_chat,
    )
    if not decision.allowed:
        logger.debug("Denied %s in chat %s (reason=%s)", user_id, chat_id, decision.reason)
        return

    # /reset clears the recorded history for this chat and needs no AI call.
    if trigger.mode == "reset":
        if message.chat.type not in settings.reset_chat_types:
            await message.reply_text("⚠ /reset is not available in this chat.")
            return
        history.clear(chat_id)
        await message.reply_text("🗑 History cleared.")
        return

    # Reject early if this chat is already processing a request. This check is
    # synchronous, so it cannot race with another update claiming the chat.
    if guard.is_busy(chat_id):
        await _send_rejection_notice(message, guard, BUSY_NOTICE)
        return

    attachment = select_attachment_for_message(message)

    prompt = trigger.prompt
    if not prompt and message.reply_to_message is not None:
        prompt = _message_text(message.reply_to_message)
    prompt = prompt.strip()

    if not prompt and attachment is not None and trigger.mode not in {"image", "video", "file", "search"}:
        # A triggered attachment with no question: ask what the user wants
        # (spec §5.2). In a group this is only reachable when the message
        # itself triggered the bot (e.g. it @-mentions us).
        await message.reply_text(
            f"{ASK_WHAT_TO_DO_NOTICE}\n"
            "Send a question with the attachment, or reply to it with a question."
        )
        return

    if not prompt and attachment is None:
        if trigger.mode in {"image", "video", "file", "search"}:
            await message.reply_text(f"Usage: /{trigger.mode} <prompt>")
            return
        await message.reply_text(
            "Usage:\n"
            f"@{context.bot.username} <question> - answer using recent chat context (iterative)\n"
            "/ac <question> - answer using ALL available chat context (no iterative checks)\n"
            "/nc <question> - answer without any context\n"
            "/reset - clear this chat's history\n"
            "/image <prompt> - generate an image (if enabled)\n"
            "/video <prompt> - generate a video (if enabled)\n"
            "/file <name.ext> <what to write> - generate a file (if enabled)\n"
            "/search <query> - search the web (if enabled)\n"
            "/audio <text> - generate speech audio (if enabled)\n"
            "/speech <text> - generate speech audio (if enabled)\n"
            "/ai <question> - answer using recent chat context (iterative)\n\n"
            "In a private chat, just type your message or use /ai."
        )
        return

    # Feature switches for generation commands. The per-chat-type list decides
    # whether the command may run at all; this happens before any reservation.
    if trigger.mode == "file" and not _switch_allows(settings, "file_generation_enabled", message.chat.type):
        await message.reply_text(FEATURE_DISABLED_NOTICE)
        return
    if trigger.mode == "image" and not _switch_allows(settings, "image_generation_enabled", message.chat.type):
        await message.reply_text(FEATURE_DISABLED_NOTICE)
        return
    if trigger.mode == "video" and not _switch_allows(settings, "video_generation_enabled", message.chat.type):
        await message.reply_text(FEATURE_DISABLED_NOTICE)
        return
    if trigger.mode == "search" and not _web_search_allowed(settings):
        await message.reply_text(FEATURE_DISABLED_NOTICE)
        return
    if trigger.mode in {"audio", "speech"} and not _switch_allows(settings, "audio_generation_enabled", message.chat.type):
        await message.reply_text(FEATURE_DISABLED_NOTICE)
        return

    attachment_mode = None
    if attachment is not None:
        if attachment.kind == "image":
            attachment_mode = TASK_VISION
        elif attachment.kind in {"voice", "audio"}:
            attachment_mode = TASK_AUDIO_UNDERSTANDING
        else:
            attachment_mode = TASK_DOCUMENT

    adapters: dict = context.application.bot_data.get("adapters", {})

    if attachment is not None:
        # message.photo is a list of size variants for ONE photo, not multiple images.
        # The limit applies to media groups (separate messages), not size variants.
        if attachment.kind == "document" and len([x for x in (getattr(message, "document", None),) if x is not None]) > getattr(settings, "max_files_per_request", 1):
            await message.reply_text(FILE_TOO_LARGE_NOTICE)
            return
        if attachment.kind in {"audio"} and not getattr(settings, "audio_other_enabled", False):
            await message.reply_text(FEATURE_DISABLED_NOTICE)
            return
        if attachment.kind in {"voice", "audio"} and attachment.declared_mime:
            allowed_audio = {"audio/ogg", "audio/mpeg", "audio/mp4", "audio/mp3", "audio/wav", "audio/x-wav", "audio/flac", "audio/webm"}
            if attachment.declared_mime.lower().split(";", 1)[0] not in allowed_audio and attachment.kind == "audio":
                await message.reply_text(UNSUPPORTED_NOTICE)
                return

    # Monitoring (TS-10): start a request record once we are committed to a
    # possible model invocation. Each terminal path below finalizes it.
    tracker = monitor.tracker(user_id=user_id, chat_id=chat_id)

    # Prompt-injection screening (advisory). Run before reserving a spam slot so
    # a blocked request costs nothing. A BLOCKED verdict refuses the request; a
    # SUSPICIOUS verdict strips the conversation context (restrict) instead of
    # dropping the whole request.
    injection: PromptInjectionDetector = context.application.bot_data["injection"]
    prompt_verdict = injection.analyze(prompt)
    if prompt_verdict.outcome == OUTCOME_BLOCKED:
        logger.warning(
            "Prompt injection blocked (severity=%s reason=%s) user=%s chat=%s",
            prompt_verdict.severity,
            prompt_verdict.reason_code,
            user_id,
            chat_id,
        )
        await message.reply_text(INJECTION_REFUSAL)
        tracker.finish(
            status="rejected",
            reason="injection_blocked",
            injection_outcome=OUTCOME_BLOCKED,
        )
        return

    strip_context = (
        prompt_verdict.outcome == OUTCOME_SUSPICIOUS
        and settings.prompt_injection_strip_context
    )
    if prompt_verdict.outcome == OUTCOME_SUSPICIOUS:
        logger.info(
            "Prompt injection suspicious (severity=%s reason=%s) user=%s chat=%s",
            prompt_verdict.severity,
            prompt_verdict.reason_code,
            user_id,
            chat_id,
        )

    rejection = guard.try_begin(chat_id, user_id)
    if rejection is not None:
        notice = BUSY_NOTICE if rejection == "busy" else COOLDOWN_NOTICE
        logger.debug("Rejected request in chat %s: %s", chat_id, rejection)
        await _send_rejection_notice(message, guard, notice)
        tracker.finish(status="rejected", reason=rejection)
        return

    # Rate limiting (TS-06): request frequency, per-user concurrency, daily
    # token budgets, and the emergency shutdown. Checked after the spam guard
    # so a busy/cooldown rejection stays cheap; the busy slot is released
    # without a cooldown if a rate limit rejects the request.
    is_owner = (
        user_id is not None
        and settings.owner_user_id is not None
        and user_id == settings.owner_user_id
    )
    decision = rate_limiter.reserve(user_id, chat_id, owner=is_owner)
    if not decision.allowed:
        guard.cancel(chat_id)
        logger.debug(
            "Rate limited chat=%s reason=%s retry_after=%.1f",
            chat_id,
            decision.reason,
            decision.retry_after,
        )
        await _send_rejection_notice(message, guard, _rate_limit_notice(decision))
        tracker.finish(
            status="rejected",
            reason=decision.reason,
            rate_limit_reason=decision.reason,
        )
        return

    effective = profiles.resolve(chat_id)

    try:
        # Remember the user's request. The context builder only looks at
        # messages older than this one.
        converted = _to_chat_message(
            message, text=prompt or _attachment_marker(message)
        )
        if converted is not None:
            history.add(chat_id, converted)

        lock = chat_locks.setdefault(chat_id, asyncio.Lock())

        async with lock:
            typing_task = asyncio.create_task(_keep_typing(context.bot, chat_id))

            try:
                async with guard.semaphore:
                    total_usage = ZERO_USAGE
                    # Determine whether to use sufficiency checks.
                    # Default "ai" mode uses iterative sufficiency checks.
                    # "ac" (all-context) mode gathers all context at once, no checks.
                    use_sufficiency = trigger.mode == "ai"
                    if (
                        trigger.mode == "nc"
                        or strip_context
                        or attachment_mode is not None
                        or trigger.mode in {"file", "search", "image", "video"}
                    ):
                        context_text = None
                    else:
                        context_text, check_usage = await context_manager.build(
                            chat_id=chat_id,
                            trigger_message_id=message.message_id,
                            reply_chain=_reply_chain(message),
                            prompt=prompt,
                            author=author,
                            user_id=user_id,
                            history=history,
                            max_messages=effective.context_max_messages,
                            max_age_seconds=effective.context_max_age_seconds,
                            max_check_rounds=effective.context_max_check_rounds,
                            max_tokens=effective.context_max_tokens,
                            max_chars=effective.context_max_chars,
                            check_sufficiency=use_sufficiency,
                        )
                        total_usage = total_usage + check_usage
                    # Contain any injection that surfaced from the gathered
                    # context by dropping it (answer without context instead).
                    if context_text:
                        context_verdict = injection.analyze(context_text)
                        if (
                            context_verdict.outcome
                            in (OUTCOME_BLOCKED, OUTCOME_SUSPICIOUS)
                            and settings.prompt_injection_strip_context
                        ):
                            logger.info(
                                "Prompt injection in context (severity=%s reason=%s); "
                                "stripping context chat=%s",
                                context_verdict.severity,
                                context_verdict.reason_code,
                                chat_id,
                            )
                            context_text = None
                    if trigger.mode in {"file", "search", "image", "video"}:
                        # Special commands send their own replies; they are
                        # accounted here and skip the answer pipeline.
                        generated = await _run_special_command(
                            trigger.mode,
                            message=message,
                            prompt=prompt,
                            settings=settings,
                            adapters=adapters,
                            ai=ai,
                            user_id=user_id,
                            chat_id=chat_id,
                            bot=context.bot,
                            budget=budget,
                            injection=injection,
                        )
                        tracker.finish(
                            status=generated.get("status", "completed"),
                            input_tokens=generated.get("input_tokens", 0),
                            output_tokens=generated.get("output_tokens", 0),
                            task_category=generated.get("task_category", trigger.mode),
                            input_type=generated.get("input_type"),
                            input_bytes=generated.get("input_bytes"),
                            injection_outcome=prompt_verdict.outcome,
                        )
                        rate_limiter.account(
                            user_id,
                            chat_id,
                            input_tokens=generated.get("input_tokens", 0),
                            output_tokens=generated.get("output_tokens", 0),
                        )
                        return
                    if attachment_mode is not None:
                        answer, answer_usage, route_info = await _answer_attachment(
                            settings=settings,
                            adapters=adapters,
                            ai=ai,
                            attachment=attachment,
                            prompt=prompt or "Please describe this.",
                            message=message,
                            user_id=user_id,
                            chat_id=chat_id,
                            injection=injection,
                            bot=context.bot,
                            budget=budget,
                        )
                    else:
                        route_info = None
                        answer, answer_usage = await ai.answer(
                            prompt,
                            author,
                            context=context_text,
                            user_id=user_id,
                            chat_id=chat_id,
                            max_tokens=effective.max_output_tokens,
                        )
                    total_usage = total_usage + answer_usage
                    rate_limiter.account(
                        user_id,
                        chat_id,
                        input_tokens=total_usage.input_tokens,
                        output_tokens=total_usage.output_tokens,
                    )
                    tracker.finish(
                        status="completed",
                        input_tokens=total_usage.input_tokens,
                        output_tokens=total_usage.output_tokens,
                        estimated_cost=budget.pricing.cost(
                            input_tokens=total_usage.input_tokens,
                            output_tokens=settings.ai_max_tokens,
                        ),
                        actual_cost=budget.pricing.cost(
                            input_tokens=total_usage.input_tokens,
                            output_tokens=total_usage.output_tokens,
                            cached_input_tokens=total_usage.cached_input_tokens,
                        ),
                        context_chars=len(context_text) if context_text else 0,
                        context_messages=(
                            len(context_text.splitlines()) if context_text else 0
                        ),
                        injection_outcome=prompt_verdict.outcome,
                        task_category=(route_info or {}).get("task", "text"),
                        input_type=(route_info or {}).get("input_type"),
                        detected_format=(route_info or {}).get("ext"),
                        input_bytes=(route_info or {}).get("bytes"),
                    )
            except BudgetExceeded:
                logger.info(
                    "Budget exhausted user=%s chat=%s", user_id, chat_id
                )
                await message.reply_text(BUDGET_NOTICE)
                tracker.finish(status="rejected", reason="budget_exceeded",
                               budget_reason="budget_exceeded")
                return
            except AIError:
                logger.exception("AI request failed")
                await message.reply_text(
                    "Sorry, the AI service is unavailable right now. "
                    "Please try again later."
                )
                tracker.finish(status="failed", reason="ai_error")
                return
            except asyncio.TimeoutError:
                logger.warning("Request timed out user=%s chat=%s", user_id, chat_id)
                await message.reply_text("Sorry, the request timed out. Please try again later.")
                tracker.finish(status="failed", reason="timeout")
                return
            except RoutingError:
                logger.exception("Required model route is not configured")
                await message.reply_text(FEATURE_DISABLED_NOTICE)
                tracker.finish(status="rejected", reason="capability_unavailable")
                return
            except AttachmentContentError as exc:
                detail = str(exc)
                if detail == "audio too long":
                    await message.reply_text(VOICE_TOO_LONG_NOTICE)
                    reason = "audio_too_long"
                elif detail == "unsupported file type":
                    await message.reply_text(UNSUPPORTED_NOTICE)
                    reason = "unsupported_file_type"
                elif detail in {
                    "the transcript contained disallowed instructions",
                    "the document contained disallowed instructions",
                }:
                    await message.reply_text(INJECTION_REFUSAL)
                    reason = "injection_blocked"
                elif detail.startswith("unsupported or invalid image"):
                    await message.reply_text(UNSUPPORTED_IMAGE_NOTICE)
                    reason = "unsupported_image"
                else:
                    await message.reply_text(NO_TEXT_NOTICE)
                    reason = "no_extractable_text"
                tracker.finish(status="rejected", reason=reason)
                return
            except AttachmentTooLarge:
                await message.reply_text(FILE_TOO_LARGE_NOTICE)
                tracker.finish(status="rejected", reason="attachment_too_large")
                return
            except AttachmentDownloadError:
                await message.reply_text(ATTACHMENT_FAILED_NOTICE)
                tracker.finish(status="failed", reason="attachment_download_failed")
                return
            except ProviderError as exc:
                logger.warning("Provider failed: %s", exc)
                await message.reply_text(GENERATION_FAILED_NOTICE)
                tracker.finish(status="failed", reason="provider_error")
                return
            finally:
                typing_task.cancel()
                with suppress(asyncio.CancelledError):
                    await typing_task

            sent_messages = await _send_answer(context.bot, message, answer)

            # Store our own answer so later requests can see it too.
            for sent in sent_messages:
                converted = _to_chat_message(sent)
                if converted is not None:
                    history.add(chat_id, converted)
    finally:
        rate_limiter.release(user_id, chat_id)
        guard.finish(chat_id, user_id)


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error("Unhandled exception", exc_info=context.error)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    settings = Settings.from_env()
    validate_settings(settings)

    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.info(
        "Starting bot (model=%s, base_url=%s)",
        settings.ai_model,
        settings.ai_base_url,
    )

    application = (
        Application.builder()
        .token(settings.telegram_bot_token)
        .concurrent_updates(True)
        .build()
    )

    application.bot_data["settings"] = settings
    application.bot_data["history"] = ChatHistory(settings.history_max_messages)

    pricing = Pricing(
        model=settings.ai_model,
        provider=settings.ai_provider,
        version=settings.pricing_version,
        input_per_mtok=settings.ai_input_price_per_mtok,
        output_per_mtok=settings.ai_output_price_per_mtok,
        cached_input_per_mtok=settings.ai_cached_input_price_per_mtok,
    )
    budget = FinancialBudget(
        pricing,
        user_limit=settings.budget_user,
        chat_limit=settings.budget_chat,
        global_limit=settings.budget_global,
    )
    application.bot_data["budget"] = budget
    application.bot_data["tool_gate"] = _build_tool_gate(settings.tool_max_argument_chars)
    application.bot_data["monitor"] = Monitor(
        model=settings.ai_model,
        provider=settings.ai_provider,
        max_events=settings.monitor_max_events,
        thresholds=AnomalyThresholds(
            max_requests_per_minute=settings.monitor_anomaly_max_requests_per_minute,
            max_error_rate=settings.monitor_anomaly_max_error_rate,
            max_injection_rate=settings.monitor_anomaly_max_injection_rate,
            max_cost_per_minute=settings.monitor_anomaly_max_cost_per_minute,
        ),
        window_seconds=settings.monitor_anomaly_window_seconds,
        alert_cooldown_seconds=settings.monitor_alert_cooldown_seconds,
    )
    application.bot_data["profiles"] = ProfileManager(settings)
    application.bot_data["ai"] = AIClient(settings, budget=budget)
    application.bot_data["context"] = ContextManager(
        settings, application.bot_data["ai"]
    )
    application.bot_data["chat_locks"] = {}
    application.bot_data["spam_guard"] = SpamGuard(
        reject_while_busy=settings.reject_while_busy,
        busy_notice_cooldown=settings.busy_notice_cooldown,
        user_cooldown_seconds=settings.user_cooldown_seconds,
        max_concurrent_requests=settings.max_concurrent_requests,
    )
    application.bot_data["rate_limiter"] = RateLimiter(
        user_requests_per_minute=settings.rate_limit_user_requests_per_minute,
        chat_requests_per_minute=settings.rate_limit_chat_requests_per_minute,
        global_requests_per_minute=settings.rate_limit_global_requests_per_minute,
        user_max_concurrent=settings.rate_limit_user_max_concurrent,
        user_daily_tokens=settings.rate_limit_user_daily_tokens,
        chat_daily_tokens=settings.rate_limit_chat_daily_tokens,
        global_daily_tokens=settings.rate_limit_global_daily_tokens,
        timezone_name=settings.rate_limit_timezone,
        exempt_owner=settings.rate_limit_exempt_owner,
    )
    application.bot_data["injection"] = PromptInjectionDetector(
        enabled=settings.prompt_injection_enabled,
        block=settings.prompt_injection_block,
        max_chars=settings.prompt_injection_max_chars,
    )
    # Provider adapters for the optional capabilities. Missing routes simply
    # mean the corresponding feature is unavailable (fail closed with a clear
    # user-facing message); nothing is inferred from model names.
    application.bot_data["adapters"] = build_adapters(settings)
    logger.info(
        "capability routes configured: text=%s vision=%s document=%s "
        "audio_transcription=%s audio_understanding=%s image_generation=%s "
        "video_generation=%s video_generation=%s web_search=%s audio_generation=%s",
        bool(settings.text_model),
        bool(settings.vision_model),
        bool(settings.document_model),
        bool(settings.audio_transcription_model),
        bool(settings.audio_understanding_model),
        bool(settings.image_generation_model),
        bool(settings.video_generation_model),
        bool(settings.web_search_enabled and settings.web_search_provider),
        bool(settings.audio_generation_enabled and settings.audio_generation_model),
    )

    # Startup capability check for openai version (video/speech need openai>=2.0)
    try:
        import openai
        openai_version = tuple(map(int, openai.__version__.split('.')[:2]))
        if openai_version < (2, 0):
            if settings.video_generation_model or settings.audio_generation_enabled:
                logger.critical(
                    "openai version %s is too old for video/speech generation (need >=2.0). "
                    "Please upgrade: pip install 'openai>=2.0,<3'",
                    openai.__version__
                )
                raise SystemExit("openai version too old for video/speech features")
    except Exception as exc:
        logger.warning("Could not check openai version: %s", exc)

    store = AllowlistStore(settings.allowlist_file)
    try:
        store.load(
            seed_users=settings.allowed_user_ids,
            seed_chats=settings.allowed_chat_ids,
        )
    except AllowlistStoreError:
        logger.critical(
            "Allowlist store could not be loaded; failing closed "
            "(denying all non-owners). Fix %s and send /reload.",
            settings.allowlist_file,
        )
    application.bot_data["allowlist"] = store

    async def _reload_allowlist(context: ContextTypes.DEFAULT_TYPE) -> None:
        store.reload()

    if settings.allowlist_reload_seconds > 0:
        application.job_queue.run_repeating(
            _reload_allowlist,
            interval=settings.allowlist_reload_seconds,
            first=settings.allowlist_reload_seconds,
        )

    attachment_filter = (
        filters.PHOTO
        | filters.Document.ALL
        | filters.VOICE
        | filters.AUDIO
        | filters.VIDEO_NOTE
    )
    application.add_handler(
        MessageHandler(filters.TEXT | filters.CAPTION | attachment_filter, on_message)
    )
    application.add_error_handler(on_error)

    application.run_polling(
        allowed_updates=["message"],
        drop_pending_updates=True,
    )


if __name__ == "__main__":
    main()
