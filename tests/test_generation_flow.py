"""Integration tests for /image and /video feature switches and generation flow."""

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
from config import ChatTypeSwitch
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
        return "fake", TokenUsage(input_tokens=1, output_tokens=1)

    async def is_context_sufficient(self, *args, **kwargs):
        return True, TokenUsage()


class FakeImageAdapter:
    def __init__(self):
        self.calls = 0

    async def generate(self, prompt, *, size="1024x1024"):
        self.calls += 1
        return b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82" , None


class FakeBot:
    def __init__(self):
        self.username = "TestBot"
        self.sent_photos = []
        self.sent_documents = []
        self.sent_messages = []

    async def send_chat_action(self, **kwargs):
        pass

    def __getattr__(self, name):
        # message.get_bot() returns this object
        if name == "get_file":
            raise AttributeError(name)
        raise AttributeError(name)


class FakeMessage:
    def __init__(self, text, *, message_id=1, chat_id=1, user_id=100, chat_type="private"):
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
        self.photo = []
        self.document = None
        self.voice = None
        self.audio = None
        self.video_note = None
        self.replies = []
        self._bot = None

    async def reply_text(self, text):
        self.replies.append(text)
        return FakeMessage(text, message_id=self.message_id + 1000, chat_id=self.chat_id, user_id=0)

    async def reply_photo(self, photo=None, caption=None):
        self.replies.append("[photo]")
        return self

    async def reply_document(self, document=None, caption=None):
        self.replies.append("[document]")
        return self

    async def reply_video(self, video=None, caption=None):
        self.replies.append("[video]")
        return self

    def get_bot(self):
        return self._bot


def make_settings(**overrides):
    base = dict(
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
        image_generation_size="1024x1024",
        image_generation_cost_estimate=0.0,
        image_generation_model="gpt-image-1",
        image_generation_provider="openai",
        image_generation_base_url="https://api.example/v1",
        image_generation_api_key="k",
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
        generated_file_extension_allowlist=frozenset({".md", ".txt", ".py", ".docx", ".pdf"}),
        generated_file_max_bytes=1_000_000,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def make_context(settings, ai, adapters):
    store = AllowlistStore(os.path.join(tempfile.mkdtemp(), "allowlist.json"))
    store.load(seed_users=frozenset({100}))
    return SimpleNamespace(
        application=SimpleNamespace(
            bot_data={
                "settings": settings,
                "history": ChatHistory(50),
                "ai": ai,
                "context": ContextManager(settings, ai),
                "chat_locks": {},
                "spam_guard": SpamGuard(user_cooldown_seconds=0.0),
                "rate_limiter": RateLimiter(user_max_concurrent=0),
                "budget": FinancialBudget(Pricing()),
                "tool_gate": bot._build_tool_gate(256),
                "monitor": Monitor(model="test", provider="test"),
                "profiles": ProfileManager(settings),
                "allowlist": store,
                "injection": PromptInjectionDetector(),
                "adapters": adapters,
            }
        ),
        bot=FakeBot(),
    )


def run(context, message):
    message._bot = context.bot
    update = SimpleNamespace(edited_message=None, effective_message=message)
    asyncio.run(bot.on_message(update, context))


class GenerationGateTests(unittest.TestCase):
    def test_image_disabled_in_group(self):
        ai = FakeAI()
        settings = make_settings()
        adapters = {"image_generation": FakeImageAdapter()}
        context = make_context(settings, ai, adapters)
        msg = FakeMessage("/image a red cat", chat_type="group")
        run(context, msg)
        self.assertIn(bot.FEATURE_DISABLED_NOTICE, msg.replies)
        self.assertNotIn("[photo]", msg.replies)
        self.assertEqual(ai.calls, 0)

    def test_image_allowed_in_private(self):
        ai = FakeAI()
        settings = make_settings()
        adapter = FakeImageAdapter()
        adapters = {"image_generation": adapter}
        context = make_context(settings, ai, adapters)
        msg = FakeMessage("/image a red cat", chat_type="private")
        run(context, msg)
        self.assertEqual(adapter.calls, 1)
        self.assertIn("[photo]", msg.replies)

    def test_image_requires_prompt(self):
        ai = FakeAI()
        settings = make_settings()
        adapter = FakeImageAdapter()
        context = make_context(settings, ai, {"image_generation": adapter})
        msg = FakeMessage("/image", chat_type="private")
        run(context, msg)
        self.assertEqual(adapter.calls, 0)
        self.assertTrue(any("Usage" in r for r in msg.replies))

    def test_image_rejects_overlong_prompt(self):
        ai = FakeAI()
        settings = make_settings(max_generation_prompt_chars=10)
        adapter = FakeImageAdapter()
        context = make_context(settings, ai, {"image_generation": adapter})
        msg = FakeMessage("/image " + "x" * 50, chat_type="private")
        run(context, msg)
        self.assertEqual(adapter.calls, 0)

    def test_video_disabled_in_group_uses_feature_notice(self):
        ai = FakeAI()
        settings = make_settings()
        context = make_context(settings, ai, {})
        msg = FakeMessage("/video a river", chat_type="group")
        run(context, msg)
        self.assertIn(bot.FEATURE_DISABLED_NOTICE, msg.replies)

    def test_search_disabled_notice(self):
        ai = FakeAI()
        settings = make_settings()
        context = make_context(settings, ai, {})
        msg = FakeMessage("/search cats", chat_type="private")
        run(context, msg)
        self.assertIn(bot.FEATURE_DISABLED_NOTICE, msg.replies)

    def test_file_disabled_in_group(self):
        ai = FakeAI()
        settings = make_settings()
        context = make_context(settings, ai, {})
        msg = FakeMessage("/file notes.txt hello world", chat_type="group")
        run(context, msg)
        self.assertIn(bot.FEATURE_DISABLED_NOTICE, msg.replies)

    def test_file_without_filename_shows_usage(self):
        ai = FakeAI()
        settings = make_settings()
        context = make_context(settings, ai, {})
        msg = FakeMessage("/file hello world", chat_type="private")
        run(context, msg)
        self.assertTrue(any("Usage" in r for r in msg.replies))

    def test_file_generates_docx(self):
        ai = FakeAI()

        async def generate_text_for_file(prompt, **kwargs):
            return "Report body", TokenUsage(input_tokens=5, output_tokens=5)

        ai.generate_text_for_file = generate_text_for_file
        settings = make_settings()
        context = make_context(settings, ai, {})
        msg = FakeMessage("/file report.docx a short report", chat_type="private")
        run(context, msg)
        self.assertIn("[document]", msg.replies)

    def test_file_rejects_disallowed_extension(self):
        ai = FakeAI()
        settings = make_settings()
        context = make_context(settings, ai, {})
        msg = FakeMessage("/file evil.exe do things", chat_type="private")
        run(context, msg)
        self.assertTrue(any("can't generate" in r for r in msg.replies))


if __name__ == "__main__":
    unittest.main()
