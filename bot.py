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

from ai_client import AIClient, AIError
from config import Settings
from history import ChatHistory, ChatMessage
from spam_guard import SpamGuard
from utils import format_transcript, parse_trigger, split_message

logger = logging.getLogger(__name__)

MAX_REPLY_CHAIN_DEPTH = 20
BUSY_NOTICE = "⏳ Still working on the previous request. Please wait."
COOLDOWN_NOTICE = "⏳ Please wait a few seconds before sending another request."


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


def _is_authorized(user_id: int | None, allowed: frozenset[int]) -> bool:
    """Return True only for users on the allowlist.

    An empty allowlist denies everyone (fail-closed). ``user_id`` may be None
    for anonymous senders (e.g. a group admin posting as the channel); those
    cannot be matched and are denied.
    """
    return user_id is not None and user_id in allowed


def _to_chat_message(message: Message) -> ChatMessage | None:
    text = _message_text(message)
    if not text:
        return None
    return ChatMessage(
        message_id=message.message_id,
        author=_author_name(message),
        text=text,
        is_bot=bool(message.from_user and message.from_user.is_bot),
        created_at=message.date.timestamp() if message.date else 0.0,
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
            return await ai.is_context_sufficient(prompt, author, context)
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

    trigger = parse_trigger(text, context.bot.username, message.chat.type)
    author = _author_name(message)
    user_id = _user_id(message)

    if trigger is None:
        # Keep normal group chatter for future requests, but stay silent.
        converted = _to_chat_message(message)
        if converted is not None:
            history.add(chat_id, converted)
        return

    # Authorization: only allowlisted users may trigger the bot. Unauthorized
    # users are silently ignored; their chatter is still recorded above so
    # authorized users' requests can see the full conversation.
    if not _is_authorized(user_id, settings.allowed_user_ids):
        logger.debug("Denied unauthorized user %s in chat %s", user_id, chat_id)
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

    rejection = guard.try_begin(chat_id, user_id)
    if rejection is not None:
        notice = BUSY_NOTICE if rejection == "busy" else COOLDOWN_NOTICE
        logger.debug("Rejected request in chat %s: %s", chat_id, rejection)
        await _send_rejection_notice(message, guard, notice)
        return

    try:
        # Remember the user's request. The context builder only looks at
        # messages older than this one.
        history.add(
            chat_id,
            ChatMessage(
                message_id=message.message_id,
                author=author,
                text=prompt,
                is_bot=False,
                created_at=message.date.timestamp() if message.date else 0.0,
            ),
        )

        lock = chat_locks.setdefault(chat_id, asyncio.Lock())

        async with lock:
            typing_task = asyncio.create_task(_keep_typing(context.bot, chat_id))

            try:
                async with guard.semaphore:
                    context_text = (
                        None
                        if trigger.mode == "nc"
                        else await _build_context(
                            chat_id=chat_id,
                            trigger_message=message,
                            prompt=prompt,
                            author=author,
                            history=history,
                            ai=ai,
                            settings=settings,
                        )
                    )
                    answer = await ai.answer(prompt, author, context=context_text)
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

    application.add_handler(MessageHandler(filters.TEXT | filters.CAPTION, on_message))
    application.add_error_handler(on_error)

    application.run_polling(
        allowed_updates=["message"],
        drop_pending_updates=True,
    )


if __name__ == "__main__":
    main()
