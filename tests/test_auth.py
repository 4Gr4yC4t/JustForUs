import asyncio
import os
import sys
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
    username = "TestBot"

    async def send_chat_action(self, **kwargs):
        pass

    async def send_message(self, **kwargs):
        return None


class FakeMessage:
    def __init__(self, text, *, message_id=1, chat_id=1, user_id=100, is_bot=False):
        self.message_id = message_id
        self.text = text
        self.caption = None
        self.chat_id = chat_id
        self.from_user = SimpleNamespace(
            id=user_id, full_name="Alice", username="alice", is_bot=is_bot
        )
        self.sender_chat = None
        self.date = None
        self.reply_to_message = None
        self.replies = []

    async def reply_text(self, text):
        self.replies.append(text)
        return FakeMessage(
            text,
            message_id=self.message_id + 1000,
            chat_id=self.chat_id,
            user_id=0,
            is_bot=True,
        )


def make_context(ai, allowed_user_ids):
    return SimpleNamespace(
        application=SimpleNamespace(
            bot_data={
                "settings": SimpleNamespace(allowed_user_ids=allowed_user_ids),
                "history": ChatHistory(50),
                "ai": ai,
                "chat_locks": {},
                "spam_guard": SpamGuard(),
            }
        ),
        bot=FakeBot(),
    )


def run_message(context, message):
    update = SimpleNamespace(edited_message=None, effective_message=message)
    asyncio.run(bot.on_message(update, context))


class AuthorizationUnitTests(unittest.TestCase):
    def test_allowed_user_passes(self):
        self.assertTrue(bot._is_authorized(100, frozenset({100})))

    def test_other_user_denied(self):
        self.assertFalse(bot._is_authorized(200, frozenset({100})))

    def test_none_user_denied(self):
        self.assertFalse(bot._is_authorized(None, frozenset({100})))

    def test_empty_allowlist_denies_everyone(self):
        self.assertFalse(bot._is_authorized(100, frozenset()))


class AuthorizationIntegrationTests(unittest.TestCase):
    def test_authorized_user_runs(self):
        ai = FakeAI()
        context = make_context(ai, frozenset({100}))
        message = FakeMessage("/nc hello")
        run_message(context, message)
        self.assertEqual(ai.calls, 1)

    def test_unauthorized_user_ignored(self):
        ai = FakeAI()
        context = make_context(ai, frozenset({100}))
        message = FakeMessage("/nc hello", user_id=200)
        run_message(context, message)
        self.assertEqual(ai.calls, 0)
        self.assertEqual(message.replies, [])

    def test_empty_allowlist_ignores_everyone(self):
        ai = FakeAI()
        context = make_context(ai, frozenset())
        message = FakeMessage("/nc hello", user_id=100)
        run_message(context, message)
        self.assertEqual(ai.calls, 0)
        self.assertEqual(message.replies, [])

    def test_unauthorized_chatter_still_recorded(self):
        ai = FakeAI()
        context = make_context(ai, frozenset({100}))
        message = FakeMessage("just chatting", user_id=200)
        run_message(context, message)
        history = context.application.bot_data["history"]
        self.assertEqual(len(history.before(1, 2)), 1)


if __name__ == "__main__":
    unittest.main()
