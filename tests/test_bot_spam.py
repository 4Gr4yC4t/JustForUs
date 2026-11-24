import asyncio
import os
import sys
import time
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bot
from history import ChatHistory
from spam_guard import SpamGuard


class FakeAI:
    def __init__(self):
        self.calls = 0

    async def answer(self, prompt, author, *, context):
        self.calls += 1
        return "fake answer"

    async def is_context_sufficient(self, question, author, context):
        return True


class FakeBot:
    def __init__(self):
        self.username = "TestBot"
        self.actions = 0

    async def send_chat_action(self, **kwargs):
        self.actions += 1

    async def send_message(self, **kwargs):
        return FakeMessage(text=kwargs["text"], message_id=999, is_bot=True)


class FakeMessage:
    def __init__(
        self,
        text: str,
        *,
        message_id: int = 1,
        chat_id: int = 1,
        user_id: int = 100,
        is_bot: bool = False,
        reply_to_message=None,
        chat_type: str = "group",
    ):
        self.message_id = message_id
        self.text = text
        self.caption = None
        self.chat_id = chat_id
        self.chat = SimpleNamespace(type=chat_type)
        self.from_user = SimpleNamespace(
            id=user_id,
            full_name="Alice",
            username="alice",
            is_bot=is_bot,
        )
        self.sender_chat = None
        self.date = None
        self.reply_to_message = reply_to_message
        self.replies: list[str] = []

    async def reply_text(self, text):
        self.replies.append(text)
        return FakeMessage(
            text,
            message_id=self.message_id + 1000,
            chat_id=self.chat_id,
            user_id=0,
            is_bot=True,
        )


def make_context(ai, guard, allowed_user_ids=frozenset({100})):
    return SimpleNamespace(
        application=SimpleNamespace(
            bot_data={
                "settings": SimpleNamespace(allowed_user_ids=allowed_user_ids),
                "history": ChatHistory(50),
                "ai": ai,
                "chat_locks": {},
                "spam_guard": guard,
            }
        ),
        bot=FakeBot(),
    )


def run_message(context, message):
    update = SimpleNamespace(edited_message=None, effective_message=message)
    asyncio.run(bot.on_message(update, context))


class BotSpamIntegrationTests(unittest.TestCase):
    def test_busy_chat_rejects_without_calling_ai(self):
        ai = FakeAI()
        guard = SpamGuard(busy_notice_cooldown=15.0)
        context = make_context(ai, guard)

        # Another accepted request owns this chat.
        self.assertIsNone(guard.try_begin(1, 999))

        first = FakeMessage("/nc hello")
        run_message(context, first)
        self.assertEqual(ai.calls, 0)
        self.assertEqual(first.replies, [bot.BUSY_NOTICE])

        second = FakeMessage("/nc again", message_id=2)
        run_message(context, second)
        self.assertEqual(ai.calls, 0)
        self.assertEqual(second.replies, [])

    def test_user_cooldown_rejects_without_calling_ai(self):
        ai = FakeAI()
        guard = SpamGuard()
        context = make_context(ai, guard)

        guard.finish(1, 100, now=time.monotonic())

        message = FakeMessage("/nc hello")
        run_message(context, message)
        self.assertEqual(ai.calls, 0)
        self.assertEqual(message.replies, [bot.COOLDOWN_NOTICE])

    def test_accepted_request_runs_and_releases_chat(self):
        ai = FakeAI()
        guard = SpamGuard()
        context = make_context(ai, guard)

        message = FakeMessage("/nc hello")
        run_message(context, message)

        self.assertEqual(ai.calls, 1)
        self.assertIn("fake answer", message.replies)
        self.assertFalse(guard.is_busy(1))


if __name__ == "__main__":
    unittest.main()
