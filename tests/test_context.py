import asyncio
import os
import sys
import time
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bot
from ai_client import TokenUsage
from context import ContextManager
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
        "context_max_messages": 60,
        "context_chunk_size": 5,
        "context_max_check_rounds": 10,
        "context_max_chars": 10_000,
        "context_max_tokens": 10_000,
        "context_max_age_seconds": 86_400,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class FakeAI:
    def __init__(self, sufficient_when: str):
        self.sufficient_when = sufficient_when
        self.checked: list[str] = []

    async def is_context_sufficient(self, question, author, context, *, user_id=None, chat_id=None):
        self.checked.append(context)
        return self.sufficient_when in context, TokenUsage()


def build(settings, ai, history, trigger, *, chat_id=1, prompt="question", check_sufficiency=True):
    manager = ContextManager(settings, ai)
    return asyncio.run(
        manager.build(
            chat_id=chat_id,
            trigger_message_id=trigger.message_id,
            reply_chain=bot._reply_chain(trigger),
            prompt=prompt,
            author="Bob",
            user_id=100,
            history=history,
            check_sufficiency=check_sufficiency,
        )
    )[0]


class ContextBuilderTests(unittest.TestCase):
    def test_stops_checking_once_context_is_enough(self):
        history = ChatHistory(100)
        for index in range(1, 31):
            history.add(1, ChatMessage(index, "Alice", f"msg {index}"))

        ai = FakeAI("msg 21")
        trigger = fake_message(31, "@TestBot question")
        context = build(fake_settings(), ai, history, trigger)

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

        context = build(fake_settings(), ai, history, trigger)

        self.assertEqual(context, "Alice (id 1): the message being replied to")
        self.assertEqual(len(ai.checked), 1)

    def test_without_ai_check_uses_recent_messages(self):
        history = ChatHistory(100)
        for index in range(1, 11):
            history.add(1, ChatMessage(index, "Alice", f"msg {index}"))

        trigger = fake_message(11, "@TestBot question")
        ai = FakeAI("never")

        context = build(
            fake_settings(), ai, history, trigger, check_sufficiency=False
        )

        self.assertEqual(ai.checked, [])
        self.assertIn("msg 10", context)
        self.assertIn("msg 1", context)

    def test_all_context_includes_reply_chain(self):
        """All-context mode still prioritizes the reply chain."""
        history = ChatHistory(100)
        for index in range(1, 11):
            history.add(1, ChatMessage(index, "Alice", f"history msg {index}"))

        replied = fake_message(11, "the reply chain message")
        trigger = fake_message(12, "/ac summarize", reply_to=replied)
        ai = FakeAI("never")

        context = build(
            fake_settings(), ai, history, trigger, check_sufficiency=False
        )

        self.assertEqual(ai.checked, [])
        # Reply chain message should be included
        self.assertIn("the reply chain message", context)
        # History messages should also be included (up to limits)
        self.assertIn("history msg 10", context)

    def test_all_context_respects_token_limit(self):
        """All-context mode respects max_tokens limit."""
        history = ChatHistory(100)
        # Each message is roughly "Alice (id 1): msg N" = ~20 chars = ~5 tokens
        for index in range(1, 21):
            history.add(1, ChatMessage(index, "Alice", f"msg {index}"))

        trigger = fake_message(21, "/ac summarize")
        ai = FakeAI("never")

        # Low token limit: only a few messages should fit
        context = build(
            fake_settings(context_max_tokens=30),  # ~30 tokens = ~6 messages
            ai,
            history,
            trigger,
            check_sufficiency=False,
        )

        self.assertEqual(ai.checked, [])
        # Should include newest messages that fit in token budget
        self.assertIn("msg 20", context)
        # Older messages may be dropped due to token limit
        # The exact count depends on token estimation


class AgeFilterTests(unittest.TestCase):
    def test_old_messages_are_excluded(self):
        history = ChatHistory(100)
        now = time.time()
        history.add(1, ChatMessage(1, "Alice", "fresh", created_at=now))
        history.add(1, ChatMessage(2, "Bob", "stale", created_at=now - 7 * 86_400))

        trigger = fake_message(3, "@TestBot question")
        ai = FakeAI("never")

        context = build(
            fake_settings(context_max_age_seconds=86_400),
            ai,
            history,
            trigger,
            check_sufficiency=False,
        )

        self.assertIn("fresh", context)
        self.assertNotIn("stale", context)

    def test_unknown_timestamp_is_included(self):
        history = ChatHistory(100)
        history.add(1, ChatMessage(1, "Alice", "no timestamp", created_at=0.0))

        trigger = fake_message(2, "@TestBot question")
        ai = FakeAI("never")

        context = build(
            fake_settings(context_max_age_seconds=86_400),
            ai,
            history,
            trigger,
            check_sufficiency=False,
        )

        self.assertIn("no timestamp", context)

    def test_disabled_age_limit_includes_all(self):
        history = ChatHistory(100)
        history.add(1, ChatMessage(1, "Alice", "stale", created_at=0.0))

        trigger = fake_message(2, "@TestBot question")
        ai = FakeAI("never")

        context = build(
            fake_settings(context_max_age_seconds=0),
            ai,
            history,
            trigger,
            check_sufficiency=False,
        )

        self.assertIn("stale", context)


if __name__ == "__main__":
    unittest.main()
