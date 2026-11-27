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
    authorize,
    parse_admin_command,
)
from ai_client import AIClient, AIError
from config import Settings
from history import ChatHistory, ChatMessage
from prompt_injection import (
    OUTCOME_BLOCKED,
    OUTCOME_SUSPICIOUS,
    PromptInjectionDetector,
)
from spam_guard import SpamGuard
from utils import format_transcript, parse_trigger, split_message

logger = logging.getLogger(__name__)

MAX_REPLY_CHAIN_DEPTH = 20
BUSY_NOTICE = "⏳ Still working on the previous request. Please wait."
COOLDOWN_NOTICE = "⏳ Please wait a few seconds before sending another request."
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


async def _handle_admin_command(
    message: Message,
    cmd: AdminCommand,
    store: AllowlistStore,
    owner_id: int | None,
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
# Context gathering
# ---------------------------------------------------------------------------


async def _build_context(
    *,
    chat_id: int,
    trigger_message: Message,
    prompt: str,
    author: str,
    user_id: int | None,
    history: ChatHistory,
    ai: AIClient,
    settings: Settings,
) -> str:
    candidates = history.before(chat_id, trigger_message.message_id)
    if len(candidates) > settings.context_max_messages:
        candidates = candidates[-settings.context_max_messages :]

    selected: dict[int, ChatMessage] = {}

    # A direct reply is strong context; include the whole reply chain first.
    for message in _reply_chain(trigger_message):
        selected[message.message_id] = message

    def render() -> str:
        ordered = [selected[key] for key in sorted(selected)]
        return format_transcript(ordered, settings.context_max_chars)

    # Without the AI check, just take the most recent messages.
    if not settings.context_check_with_ai:
        for message in candidates:
            selected.setdefault(message.message_id, message)
        return render()

    async def is_enough() -> bool:
        context = render()
        if not context:
            return False
        try:
            return await ai.is_context_sufficient(prompt, author, context, user_id=user_id)
        except AIError:
            # If the check fails, stop checking and let the main request try.
            logger.exception("Context sufficiency check failed; using what we have")
            return True

    # The reply chain alone may already answer the question.
    if selected and await is_enough():
        return render()

    # Otherwise walk backwards from the newest message. After each chunk we
    # ask the model whether the accumulated context is sufficient.
    remaining = list(reversed(candidates))  # newest first
    rounds = 0

    while remaining and rounds < settings.context_max_check_rounds:
        chunk = remaining[: settings.context_chunk_size]
        remaining = remaining[settings.context_chunk_size :]
        for message in chunk:
            selected.setdefault(message.message_id, message)

        rounds += 1
        context = render()
        if len(context) >= settings.context_max_chars:
            break
        if await is_enough():
            break

    return render()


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
    chat_locks: dict[int, asyncio.Lock] = context.application.bot_data["chat_locks"]
    guard: SpamGuard = context.application.bot_data["spam_guard"]
    store: AllowlistStore = context.application.bot_data["allowlist"]

    user_id = _user_id(message)

    # Owner-only admin commands are handled before anything else and are never
    # recorded as chatter.
    admin_cmd = parse_admin_command(text, context.bot.username)
    if admin_cmd is not None:
        await _handle_admin_command(message, admin_cmd, store, settings.owner_user_id)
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
        return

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
                    context_text = (
                        None
                        if trigger.mode == "nc" or strip_context
                        else await _build_context(
                            chat_id=chat_id,
                            trigger_message=message,
                            prompt=prompt,
                            author=author,
                            user_id=user_id,
                            history=history,
                            ai=ai,
                            settings=settings,
                        )
                    )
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
                    answer = await ai.answer(
                        prompt, author, context=context_text, user_id=user_id
                    )
            except AIError:
                logger.exception("AI request failed")
                await message.reply_text(
                    "Sorry, the AI service is unavailable right now. "
                    "Please try again later."
                )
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
    application.bot_data["ai"] = AIClient(settings)
    application.bot_data["chat_locks"] = {}
    application.bot_data["spam_guard"] = SpamGuard(
        reject_while_busy=settings.reject_while_busy,
        busy_notice_cooldown=settings.busy_notice_cooldown,
        user_cooldown_seconds=settings.user_cooldown_seconds,
        max_concurrent_requests=settings.max_concurrent_requests,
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
