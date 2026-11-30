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
from ai_client import AIClient, AIError, ZERO_USAGE
from config import Settings
from context import ContextManager
from finance import BudgetExceeded, FinancialBudget, Pricing
from history import ChatHistory, ChatMessage
from monitoring import AnomalyThresholds, Monitor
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

logger = logging.getLogger(__name__)

MAX_REPLY_CHAIN_DEPTH = 20
BUSY_NOTICE = "⏳ Still working on the previous request. Please wait."
COOLDOWN_NOTICE = "⏳ Please wait a few seconds before sending another request."
RATE_LIMIT_NOTICE = "⏳ Rate limit reached. Please try again later."
EMERGENCY_SHUTDOWN_NOTICE = "🛑 The bot is temporarily paused by the owner."
BUDGET_NOTICE = "💳 The budget for this request has been reached. Please try again later."
INJECTION_REFUSAL = "I can't help with that request."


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
    for action in ("list", "budget_status", "ratelimit_status", "stats"):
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
# Update handler
# ---------------------------------------------------------------------------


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
    if not text:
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
            tool_gate, monitor,
        )
        return

    profile_cmd = parse_profile_command(text, context.bot.username)
    if profile_cmd is not None:
        await _handle_profile_command(message, profile_cmd, store, settings, profiles)
        return

    trigger = parse_trigger(text, context.bot.username, message.chat.type)
    author = _author_name(message)

    if trigger is None:
        # Keep normal group chatter for future requests, but stay silent.
        converted = _to_chat_message(message)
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

    prompt = trigger.prompt
    if not prompt and message.reply_to_message is not None:
        prompt = _message_text(message.reply_to_message)
    prompt = prompt.strip()

    if not prompt:
        await message.reply_text(
            "Usage:\n"
            f"@{context.bot.username} <question> - answer using recent chat context\n"
            "/nc <question> - answer without any context\n"
            "/reset - clear this chat's history\n\n"
            "In a private chat, just type your message."
        )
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
        converted = _to_chat_message(message, text=prompt)
        if converted is not None:
            history.add(chat_id, converted)

        lock = chat_locks.setdefault(chat_id, asyncio.Lock())

        async with lock:
            typing_task = asyncio.create_task(_keep_typing(context.bot, chat_id))

            try:
                async with guard.semaphore:
                    total_usage = ZERO_USAGE
                    if trigger.mode == "nc" or strip_context:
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

    application.add_handler(MessageHandler(filters.TEXT | filters.CAPTION, on_message))
    application.add_error_handler(on_error)

    application.run_polling(
        allowed_updates=["message"],
        drop_pending_updates=True,
    )


if __name__ == "__main__":
    main()
