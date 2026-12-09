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
from config import ChatTypeSwitch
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
        file_generation_enabled=ChatTypeSwitch((True, False, False, False)),
        image_generation_enabled=ChatTypeSwitch((True, False, False, False)),
        video_generation_enabled=ChatTypeSwitch((True, False, False, False)),
        web_search_enabled=False,
        web_search_mode="explicit",
        web_search_provider="",
        web_search_base_url="",
        web_search_api_key="",
        web_search_max_results=5,
        web_search_max_fetches=0,
        web_search_max_bytes=100_000,
        web_search_timeout_seconds=5.0,
        web_search_fetch_pages=False,
        web_search_cost_estimate=0.0,
        attachment_cost_estimate=0.0,
        image_generation_size="1024x1024",
        image_generation_cost_estimate=0.0,
        image_generation_model="",
        image_generation_provider="",
        image_generation_base_url="",
        image_generation_api_key="",
        video_generation_model="",
        video_generation_provider="",
        video_generation_base_url="",
        video_generation_api_key="",
        video_generation_size="1280x720",
        video_generation_max_seconds=8,
        video_generation_timeout_seconds=60.0,
        video_generation_poll_seconds=0.01,
        video_generation_cost_estimate=0.0,
        max_generation_prompt_chars=1000,
        max_image_bytes=10_000_000,
        max_audio_bytes=10_000_000,
        max_audio_duration_seconds=600,
        max_document_bytes=10_000_000,
        max_extracted_text_chars=20_000,
        max_document_pages=50,
        max_image_dimension=4096,
        document_text_extensions=frozenset({".txt", ".md"}),
        document_code_extensions=frozenset({".py"}),
        generated_file_extension_allowlist=frozenset({".md", ".txt"}),
        generated_file_max_bytes=1_000_000,
        vision_model="",
        vision_provider="",
        vision_base_url="",
        vision_api_key="",
        document_model="",
        document_provider="",
        document_base_url="",
        document_api_key="",
        audio_transcription_model="",
        audio_transcription_provider="",
        audio_transcription_base_url="",
        audio_transcription_api_key="",
        audio_understanding_model="",
        audio_understanding_provider="",
        audio_understanding_base_url="",
        audio_understanding_api_key="",
        text_model="test-model",
        text_provider="test",
        text_base_url="http://example.test/v1",
        text_api_key="k",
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
                "adapters": {},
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
