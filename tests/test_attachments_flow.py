"""Integration tests for attachment analysis wiring in bot.on_message."""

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
from config import ChatTypeSwitch


PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00"
    b"\x1f\x15\xc4\x89\x00\x00\x00\x0cIDATx\x9cc```\x00\x00\x00\x02\x00\x01\xe5'\xde\xfc"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


class FakeAI:
    def __init__(self):
        self.calls = []

    async def answer(self, prompt, author, *, context, user_id=None, chat_id=None, max_tokens=None):
        self.calls.append(("answer", prompt))
        return "answer", TokenUsage(input_tokens=1, output_tokens=1)

    async def analyze_image(self, data, mime, question, **kwargs):
        self.calls.append(("image", question, len(data), kwargs.get("model")))
        return "an image", TokenUsage(input_tokens=1, output_tokens=1)

    async def analyze_document(self, text, question, **kwargs):
        self.calls.append(("document", question, text[:50], kwargs.get("model")))
        return "a document", TokenUsage(input_tokens=1, output_tokens=1)

    async def analyze_audio(self, data, question, **kwargs):
        self.calls.append(("audio", question))
        return "audio understood", TokenUsage(input_tokens=1, output_tokens=1)

    async def is_context_sufficient(self, *args, **kwargs):
        return True, TokenUsage()


class FakeFile:
    def __init__(self, data, size=None):
        self._data = data
        self.file_size = size if size is not None else len(data)

    async def download_as_bytearray(self):
        return bytearray(self._data)


class FakeBot:
    def __init__(self, file_bytes, file_size=None):
        self.username = "TestBot"
        self._file_bytes = file_bytes
        self._file_size = file_size

    async def get_file(self, file_id):
        return FakeFile(self._file_bytes, self._file_size)

    async def send_chat_action(self, **kwargs):
        pass


class FakeMessage:
    def __init__(self, *, text=None, chat_type="private", photo=None, document=None,
                 voice=None, audio=None, reply=None, message_id=1):
        self.message_id = message_id
        self.text = text
        self.caption = None
        self.chat_id = 42
        self.chat = SimpleNamespace(type=chat_type)
        self.from_user = SimpleNamespace(id=100, full_name="Alice", username="alice", is_bot=False)
        self.sender_chat = None
        self.date = None
        self.reply_to_message = reply
        self.photo = photo or []
        self.document = document
        self.voice = voice
        self.audio = audio
        self.video_note = None
        self.replies = []
        self._bot = None

    async def reply_text(self, text):
        self.replies.append(text)
        return FakeMessage(text=text, chat_type=self.chat.type, message_id=self.message_id + 1000)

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
        reset_chat_types_unused=None,
        vision_model="vis-model",
        vision_provider="test",
        vision_base_url="https://example.test/v1",
        vision_api_key="k",
        document_model="doc-model",
        document_provider="test",
        document_base_url="https://example.test/v1",
        document_api_key="k",
        audio_transcription_model="",
        audio_transcription_provider="",
        audio_transcription_base_url="https://example.test/v1",
        audio_transcription_api_key="k",
        audio_understanding_model="audio-model",
        audio_understanding_provider="test",
        audio_understanding_base_url="https://example.test/v1",
        audio_understanding_api_key="k",
        text_model="text-model",
        text_provider="test",
        text_base_url="https://example.test/v1",
        text_api_key="k",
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
        image_generation_model="img-model",
        image_generation_provider="test",
        image_generation_base_url="https://example.test/v1",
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
        generated_file_extension_allowlist=frozenset({".md", ".txt", ".docx", ".pdf"}),
        generated_file_max_bytes=1_000_000,
    )
    base.update(overrides)
    base.pop("reset_chat_types_unused", None)
    return SimpleNamespace(**base)


def make_context(settings, ai, adapters, file_bytes=PNG_BYTES):
    store = AllowlistStore(os.path.join(tempfile.mkdtemp(), "allowlist.json"))
    store.load(seed_users=frozenset({100}))
    bot_instance = FakeBot(file_bytes)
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
        bot=bot_instance,
    )


def run(context, message):
    message._bot = context.bot
    update = SimpleNamespace(edited_message=None, effective_message=message)
    asyncio.run(bot.on_message(update, context))


class ImageAttachmentTests(unittest.TestCase):
    def test_private_photo_with_caption_is_analyzed(self):
        ai = FakeAI()
        settings = make_settings()
        context = make_context(settings, ai, {})
        photo = SimpleNamespace(file_id="p1", file_unique_id="u1", file_size=len(PNG_BYTES),
                                width=1, height=1)
        msg = FakeMessage(text="what is this?", photo=[photo], chat_type="private")
        run(context, msg)
        kinds = [c[0] for c in ai.calls]
        self.assertIn("image", kinds)

    def test_group_photo_without_mention_is_ignored(self):
        ai = FakeAI()
        settings = make_settings()
        context = make_context(settings, ai, {})
        photo = SimpleNamespace(file_id="p1", file_unique_id="u1", file_size=len(PNG_BYTES),
                                width=1, height=1)
        msg = FakeMessage(text="look at this", photo=[photo], chat_type="group")
        run(context, msg)
        self.assertEqual(ai.calls, [])
        self.assertEqual(msg.replies, [])

    def test_group_photo_with_mention_is_analyzed(self):
        ai = FakeAI()
        settings = make_settings()
        context = make_context(settings, ai, {})
        context.bot.username = "TestBot"
        photo = SimpleNamespace(file_id="p1", file_unique_id="u1", file_size=len(PNG_BYTES),
                                width=1, height=1)
        msg = FakeMessage(text="@TestBot what is this?", photo=[photo], chat_type="group")
        run(context, msg)
        self.assertIn("image", [c[0] for c in ai.calls])

    def test_oversized_image_rejected(self):
        ai = FakeAI()
        settings = make_settings(max_image_bytes=4)
        context = make_context(settings, ai, {})
        photo = SimpleNamespace(file_id="p1", file_unique_id="u1", file_size=len(PNG_BYTES),
                                width=1, height=1)
        msg = FakeMessage(text="what is this?", photo=[photo], chat_type="private")
        run(context, msg)
        self.assertEqual(ai.calls, [])
        self.assertIn(bot.FILE_TOO_LARGE_NOTICE, msg.replies)


class VoiceAttachmentTests(unittest.TestCase):
    def test_private_voice_is_transcribed_and_answered(self):
        ai = FakeAI()
        settings = make_settings(audio_understanding_model="")  # force transcription path
        adapters = {}

        class FakeTranscriber:
            async def transcribe(self, data, *, filename="audio.ogg"):
                return "hello world"

        adapters["audio_transcription"] = FakeTranscriber()
        context = make_context(settings, ai, adapters, file_bytes=b"OggS" + b"\x00" * 100)
        voice = SimpleNamespace(file_id="v1", file_size=104, mime_type="audio/ogg", duration=3)
        msg = FakeMessage(text="what did they say?", voice=voice, chat_type="private")
        run(context, msg)
        self.assertTrue(any(c[0] == "document" for c in ai.calls))

    def test_audio_understanding_route_preferred(self):
        ai = FakeAI()
        settings = make_settings()
        context = make_context(settings, ai, {}, file_bytes=b"OggS" + b"\x00" * 100)
        voice = SimpleNamespace(file_id="v1", file_size=104, mime_type="audio/ogg", duration=3)
        msg = FakeMessage(text="summarize", voice=voice, chat_type="private")
        run(context, msg)
        self.assertTrue(any(c[0] == "audio" for c in ai.calls))

    def test_too_long_voice_rejected(self):
        ai = FakeAI()
        settings = make_settings(max_audio_duration_seconds=1)
        context = make_context(settings, ai, {}, file_bytes=b"OggS" + b"\x00" * 10)
        voice = SimpleNamespace(file_id="v1", file_size=14, mime_type="audio/ogg", duration=30)
        msg = FakeMessage(text="hi", voice=voice, chat_type="private")
        run(context, msg)
        self.assertIn(bot.VOICE_TOO_LONG_NOTICE, msg.replies)
        self.assertEqual(ai.calls, [])


class DocumentAttachmentTests(unittest.TestCase):
    def test_text_document_analyzed(self):
        ai = FakeAI()
        settings = make_settings()
        context = make_context(settings, ai, {}, file_bytes=b"hello world")
        doc = SimpleNamespace(file_id="d1", file_name="notes.txt", mime_type="text/plain",
                              file_size=11)
        msg = FakeMessage(text="summarize this", document=doc, chat_type="private")
        run(context, msg)
        kinds = [c[0] for c in ai.calls]
        self.assertIn("document", kinds)

    def test_unsupported_document_rejected(self):
        ai = FakeAI()
        settings = make_settings()
        context = make_context(settings, ai, {}, file_bytes=b"\x00\x01\x02\x03")
        doc = SimpleNamespace(file_id="d1", file_name="blob.bin",
                              mime_type="application/octet-stream", file_size=4)
        msg = FakeMessage(text="open this", document=doc, chat_type="private")
        run(context, msg)
        self.assertEqual(ai.calls, [])
        self.assertIn(bot.UNSUPPORTED_NOTICE, msg.replies)

    def test_document_in_group_without_trigger_is_ignored(self):
        ai = FakeAI()
        settings = make_settings()
        context = make_context(settings, ai, {}, file_bytes=b"hello")
        doc = SimpleNamespace(file_id="d1", file_name="notes.txt", mime_type="text/plain",
                              file_size=5)
        msg = FakeMessage(text="notes", document=doc, chat_type="group")
        run(context, msg)
        self.assertEqual(ai.calls, [])

    def test_reply_to_attachment_in_private_chat(self):
        ai = FakeAI()
        settings = make_settings()
        context = make_context(settings, ai, {}, file_bytes=b"hello world")
        doc = SimpleNamespace(file_id="d1", file_name="notes.txt", mime_type="text/plain",
                              file_size=11)
        original = FakeMessage(text=None, document=doc, chat_type="private", message_id=50)
        reply = FakeMessage(text="summarize", chat_type="private", message_id=51, reply=original)
        run(context, reply)
        self.assertIn("document", [c[0] for c in ai.calls])


class VoicePrivateVsGroupTests(unittest.TestCase):
    def test_group_voice_without_trigger_ignored(self):
        ai = FakeAI()
        settings = make_settings()
        context = make_context(settings, ai, {}, file_bytes=b"OggS" + b"\x00" * 10)
        voice = SimpleNamespace(file_id="v1", file_size=14, mime_type="audio/ogg", duration=3)
        msg = FakeMessage(text=None, voice=voice, chat_type="group")
        run(context, msg)
        self.assertEqual(ai.calls, [])
        self.assertEqual(msg.replies, [])


if __name__ == "__main__":
    unittest.main()
