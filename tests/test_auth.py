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
from history import ChatHistory, ChatMessage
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
        return "fake answer", TokenUsage()

    async def is_context_sufficient(self, question, author, context, *, user_id=None, chat_id=None):
        return True, TokenUsage()


class FakeBot:
    username = "TestBot"

    async def send_chat_action(self, **kwargs):
        pass

    async def send_message(self, **kwargs):
        return None


class FakeMessage:
    def __init__(
        self,
        text,
        *,
        message_id=1,
        chat_id=1,
        user_id=100,
        is_bot=False,
        chat_type="group",
    ):
        self.message_id = message_id
        self.text = text
        self.caption = None
        self.chat_id = chat_id
        self.chat = SimpleNamespace(type=chat_type)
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


def make_context(
    ai,
    allowed_user_ids,
    reset_chat_types=frozenset({"private"}),
    *,
    allowed_chat_ids=frozenset(),
    owner_user_id=None,
    require_user_and_chat=False,
):
    store = AllowlistStore(os.path.join(tempfile.mkdtemp(), "allowlist.json"))
    store.load(seed_users=allowed_user_ids, seed_chats=allowed_chat_ids)
    settings = SimpleNamespace(
        allowed_user_ids=allowed_user_ids,
        allowed_chat_ids=allowed_chat_ids,
        owner_user_id=owner_user_id,
        require_user_and_chat=require_user_and_chat,
        reset_chat_types=reset_chat_types,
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
                "spam_guard": SpamGuard(),
                "rate_limiter": RateLimiter(user_max_concurrent=0),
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

    def test_chat_allowlist_allows_user(self):
        ai = FakeAI()
        context = make_context(ai, frozenset(), allowed_chat_ids=frozenset({1}))
        message = FakeMessage("/nc hello", user_id=200, chat_id=1)
        run_message(context, message)
        self.assertEqual(ai.calls, 1)

    def test_require_user_and_chat_denies_chat_only(self):
        ai = FakeAI()
        context = make_context(
            ai,
            frozenset(),
            allowed_chat_ids=frozenset({1}),
            require_user_and_chat=True,
        )
        message = FakeMessage("/nc hello", user_id=200, chat_id=1)
        run_message(context, message)
        self.assertEqual(ai.calls, 0)

    def test_owner_bypasses_empty_allowlist(self):
        ai = FakeAI()
        context = make_context(ai, frozenset(), owner_user_id=100)
        message = FakeMessage("/nc hello", user_id=100)
        run_message(context, message)
        self.assertEqual(ai.calls, 1)

    def test_unauthorized_chatter_still_recorded(self):
        ai = FakeAI()
        context = make_context(ai, frozenset({100}))
        message = FakeMessage("just chatting", user_id=200)
        run_message(context, message)
        history = context.application.bot_data["history"]
        self.assertEqual(len(history.before(1, 2)), 1)

    def test_private_chat_plain_message_triggers_ai(self):
        ai = FakeAI()
        context = make_context(ai, frozenset({100}))
        message = FakeMessage("just type a message", chat_type="private")
        run_message(context, message)
        self.assertEqual(ai.calls, 1)
        self.assertIn("fake answer", message.replies)

    def test_reset_clears_history(self):
        ai = FakeAI()
        context = make_context(ai, frozenset({100}))
        history = context.application.bot_data["history"]
        history.add(1, ChatMessage(1, "Alice", "old message"))

        message = FakeMessage("/reset", message_id=10, chat_type="private")
        run_message(context, message)

        self.assertEqual(ai.calls, 0)
        self.assertEqual(history.before(1, 11), [])
        self.assertTrue(any("History cleared" in reply for reply in message.replies))

    def test_reset_requires_authorization(self):
        ai = FakeAI()
        context = make_context(ai, frozenset({100}))
        history = context.application.bot_data["history"]
        history.add(1, ChatMessage(1, "Alice", "old message"))

        message = FakeMessage("/reset", message_id=10, user_id=200, chat_type="private")
        run_message(context, message)

        self.assertEqual(message.replies, [])
        self.assertEqual(len(history.before(1, 11)), 1)

    def test_reset_denied_in_group(self):
        ai = FakeAI()
        context = make_context(ai, frozenset({100}))
        history = context.application.bot_data["history"]
        history.add(1, ChatMessage(1, "Alice", "old message"))

        message = FakeMessage("/reset", message_id=10, chat_type="group")
        run_message(context, message)

        self.assertEqual(ai.calls, 0)
        self.assertEqual(len(history.before(1, 11)), 1)
        self.assertTrue(any("not available" in reply for reply in message.replies))

    def test_reset_allowed_in_group_when_configured(self):
        ai = FakeAI()
        context = make_context(
            ai, frozenset({100}), reset_chat_types=frozenset({"private", "group"})
        )
        history = context.application.bot_data["history"]
        history.add(1, ChatMessage(1, "Alice", "old message"))

        message = FakeMessage("/reset", message_id=10, chat_type="group")
        run_message(context, message)

        self.assertEqual(ai.calls, 0)
        self.assertEqual(history.before(1, 11), [])
        self.assertTrue(any("History cleared" in reply for reply in message.replies))


class AdminCommandTests(unittest.TestCase):
    def test_owner_can_list(self):
        ai = FakeAI()
        context = make_context(ai, frozenset({100}), owner_user_id=100)
        message = FakeMessage("/list", user_id=100, chat_type="private")
        run_message(context, message)
        self.assertTrue(any("Allowlist" in reply for reply in message.replies))

    def test_non_owner_cannot_list(self):
        ai = FakeAI()
        context = make_context(ai, frozenset({100}), owner_user_id=100)
        message = FakeMessage("/list", user_id=200, chat_type="private")
        run_message(context, message)
        self.assertEqual(message.replies, [])

    def test_owner_deny_revokes(self):
        ai = FakeAI()
        context = make_context(ai, frozenset({100, 200}), owner_user_id=100)
        message = FakeMessage("/deny 200", user_id=100, chat_type="private")
        run_message(context, message)
        self.assertTrue(any("Denied user 200" in reply for reply in message.replies))

        # The revoked user can no longer use the bot.
        revoked = FakeMessage("/nc hello", user_id=200, chat_type="private")
        run_message(context, revoked)
        self.assertEqual(ai.calls, 0)

    def test_owner_can_stats(self):
        ai = FakeAI()
        context = make_context(ai, frozenset({100}), owner_user_id=100)
        message = FakeMessage("/stats", user_id=100, chat_type="private")
        run_message(context, message)
        self.assertTrue(any("Requests" in reply for reply in message.replies))

    def test_non_owner_cannot_stats(self):
        ai = FakeAI()
        context = make_context(ai, frozenset({100}), owner_user_id=100)
        message = FakeMessage("/stats", user_id=200, chat_type="private")
        run_message(context, message)
        self.assertEqual(message.replies, [])

    def test_owner_can_list_profiles(self):
        ai = FakeAI()
        context = make_context(ai, frozenset({100}), owner_user_id=100)
        message = FakeMessage("/profile list", user_id=100, chat_type="private")
        run_message(context, message)
        self.assertTrue(any("STRICT" in reply for reply in message.replies))

    def test_owner_can_set_profile(self):
        ai = FakeAI()
        context = make_context(ai, frozenset({100}), owner_user_id=100)
        message = FakeMessage("/profile set STRICT", user_id=100, chat_type="private")
        run_message(context, message)
        self.assertTrue(any("STRICT" in reply for reply in message.replies))

    def test_non_owner_cannot_set_profile(self):
        ai = FakeAI()
        context = make_context(ai, frozenset({100}), owner_user_id=100)
        message = FakeMessage("/profile set STRICT", user_id=200, chat_type="private")
        run_message(context, message)
        self.assertEqual(message.replies, [])


if __name__ == "__main__":
    unittest.main()
