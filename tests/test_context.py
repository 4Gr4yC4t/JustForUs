import asyncio
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bot
from history import ChatHistory, ChatMessage


def fake_message(message_id: int, text: str, reply_to=None):
    return SimpleNamespace(
        message_id=message_id,
        text=text,
        caption=None,
        from_user=SimpleNamespace(
            full_name="Alice",
            username="alice",
            id=1,
            is_bot=False,
        ),
        sender_chat=None,
        date=None,
        reply_to_message=reply_to,
    )


def fake_settings(**overrides):
    values = {
        "context_check_with_ai": True,
        "context_max_messages": 60,
        "context_chunk_size": 5,
        "context_max_check_rounds": 10,
        "context_max_chars": 10_000,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class FakeAI:
    def __init__(self, sufficient_when: str):
        self.sufficient_when = sufficient_when
        self.checked: list[str] = []

    async def is_context_sufficient(self, question, author, context, *, user_id=None):
        self.checked.append(context)
        return self.sufficient_when in context


class ContextBuilderTests(unittest.TestCase):
    def test_stops_checking_once_context_is_enough(self):
        history = ChatHistory(100)
        for index in range(1, 31):
            history.add(1, ChatMessage(index, "Alice", f"msg {index}"))

        ai = FakeAI("msg 21")
        trigger = fake_message(31, "@TestBot question")
        context = asyncio.run(
            bot._build_context(
                chat_id=1,
                trigger_message=trigger,
                prompt="question",
                author="Bob",
                user_id=100,
                history=history,
                ai=ai,
                settings=fake_settings(),
            )
        )

        # Newest chunk (26-30) is checked first, then 21-25.
        self.assertEqual(len(ai.checked), 2)
        self.assertIn("msg 21", context)
        self.assertIn("msg 30", context)
        self.assertNotIn("msg 20", context)

    def test_reply_chain_is_used_before_history(self):
        history = ChatHistory(100)
        history.add(1, ChatMessage(1, "Alice", "unrelated old message"))

        replied = fake_message(2, "the message being replied to")
        trigger = fake_message(3, "@TestBot question", reply_to=replied)
        ai = FakeAI("the message being replied to")

        context = asyncio.run(
            bot._build_context(
                chat_id=1,
                trigger_message=trigger,
                prompt="question",
                author="Bob",
                user_id=100,
                history=history,
                ai=ai,
                settings=fake_settings(),
            )
        )

        self.assertEqual(context, "Alice (id 1): the message being replied to")
        self.assertEqual(len(ai.checked), 1)

    def test_without_ai_check_uses_recent_messages(self):
        history = ChatHistory(100)
        for index in range(1, 11):
            history.add(1, ChatMessage(index, "Alice", f"msg {index}"))

        trigger = fake_message(11, "@TestBot question")
        ai = FakeAI("never")

        context = asyncio.run(
            bot._build_context(
                chat_id=1,
                trigger_message=trigger,
                prompt="question",
                author="Bob",
                user_id=100,
                history=history,
                ai=ai,
                settings=fake_settings(context_check_with_ai=False),
            )
        )

        self.assertEqual(ai.checked, [])
        self.assertIn("msg 10", context)
        self.assertIn("msg 1", context)


if __name__ == "__main__":
    unittest.main()
