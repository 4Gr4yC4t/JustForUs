"""Integration tests for the TS-06 rate-limit wiring in bot.on_message."""

import asyncio
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bot
from access import AllowlistStore
from ai_client import TokenUsage
from context import ContextManager
from finance import FinancialBudget, Pricing
from history import ChatHistory
from monitoring import Monitor
from profiles import ProfileManager
from prompt_injection import PromptInjectionDetector
from rate_limit import RateLimiter
from spam_guard import SpamGuard


class FakeAI:
    def __init__(self):
        self.calls = 0

    async def answer(self, prompt, author, *, context, user_id=None, chat_id=None, max_tokens=None):
        self.calls += 1
        # 10 input + 5 output = 15 tokens per answer.
        return "fake answer", TokenUsage(input_tokens=10, output_tokens=5)

    async def is_context_sufficient(self, question, author, context, *, user_id=None, chat_id=None):
        return True, TokenUsage()


class FakeBot:
    def __init__(self):
        self.username = "TestBot"

    async def send_chat_action(self, **kwargs):
        pass

    async def send_message(self, **kwargs):
        return None


class FakeMessage:
    def __init__(
        self, text, *, message_id=1, chat_id=1, user_id=100, chat_type="group"
    ):
        self.message_id = message_id
        self.text = text
        self.caption = None
        self.chat_id = chat_id
        self.chat = SimpleNamespace(type=chat_type)
        self.from_user = SimpleNamespace(
            id=user_id, full_name="Alice", username="alice", is_bot=False
        )
        self.sender_chat = None
        self.date = None
        self.reply_to_message = None
        self.replies = []

    async def reply_text(self, text):
        self.replies.append(text)
        return FakeMessage(
            text, message_id=self.message_id + 1000, chat_id=self.chat_id, user_id=0
        )


def make_context(ai, rate_limiter):
    store = AllowlistStore(os.path.join(tempfile.mkdtemp(), "allowlist.json"))
    store.load(seed_users=frozenset({100}))
    settings = SimpleNamespace(
        allowed_user_ids=frozenset({100}),
        allowed_chat_ids=frozenset(),
        owner_user_id=None,
        require_user_and_chat=False,
        reset_chat_types=frozenset({"private"}),
        ai_max_tokens=100,
        context_check_with_ai=False,
        context_max_messages=60,
        context_chunk_size=5,
        context_max_check_rounds=10,
        context_max_chars=10_000,
        context_max_tokens=10_000,
        context_max_age_seconds=86_400,
        prompt_injection_strip_context=True,
    )
    return SimpleNamespace(
        application=SimpleNamespace(
            bot_data={
                "settings": settings,
                "history": ChatHistory(50),
                "ai": ai,
                "context": ContextManager(settings, ai),
                "chat_locks": {},
                # Cooldown disabled so the tests isolate rate limiting.
                "spam_guard": SpamGuard(user_cooldown_seconds=0.0),
                "rate_limiter": rate_limiter,
                "budget": FinancialBudget(Pricing()),
                "tool_gate": bot._build_tool_gate(256),
                "monitor": Monitor(model="test-model", provider="default"),
                "profiles": ProfileManager(settings),
                "allowlist": store,
                "injection": PromptInjectionDetector(),
            }
        ),
        bot=FakeBot(),
    )


def run_message(context, message):
    update = SimpleNamespace(edited_message=None, effective_message=message)
    asyncio.run(bot.on_message(update, context))


class BotRateLimitIntegrationTests(unittest.TestCase):
    def test_emergency_shutdown_rejects_without_calling_ai(self):
        ai = FakeAI()
        rate_limiter = RateLimiter()
        rate_limiter.set_emergency_shutdown(True)
        context = make_context(ai, rate_limiter)

        message = FakeMessage("/nc hello")
        run_message(context, message)

        self.assertEqual(ai.calls, 0)
        self.assertIn(bot.EMERGENCY_SHUTDOWN_NOTICE, message.replies)

    def test_user_frequency_limit_rejects_without_calling_ai(self):
        ai = FakeAI()
        rate_limiter = RateLimiter(user_requests_per_minute=1, user_max_concurrent=0)
        context = make_context(ai, rate_limiter)

        run_message(context, FakeMessage("/nc one"))
        self.assertEqual(ai.calls, 1)

        second = FakeMessage("/nc two", message_id=2)
        run_message(context, second)
        self.assertEqual(ai.calls, 1)
        self.assertTrue(any("Rate limit" in reply for reply in second.replies))

    def test_daily_token_budget_is_debited_by_bot_flow(self):
        ai = FakeAI()  # 15 tokens per answer
        rate_limiter = RateLimiter(user_daily_tokens=10)
        context = make_context(ai, rate_limiter)

        run_message(context, FakeMessage("/nc one"))
        self.assertEqual(ai.calls, 1)

        second = FakeMessage("/nc two", message_id=2)
        run_message(context, second)
        self.assertEqual(ai.calls, 1)  # rejected before reaching the model
        self.assertTrue(any("Rate limit" in reply for reply in second.replies))


if __name__ == "__main__":
    unittest.main()
