"""Tests for TS-02 — input trust boundaries.

Covers message provenance capture, unambiguous attribution in the transcript,
and strict schema validation of the context-sufficiency check.
"""

import asyncio
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_client import AIClient, AIError, TokenUsage
from bot import _forward_origin_label, _to_chat_message
from history import ChatMessage
from utils import format_author, format_transcript


def make_settings(**overrides):
    values = {
        "ai_model": "test-model",
        "ai_system_prompt": "system prompt",
        "ai_max_tokens": 100,
        "ai_max_input_tokens": 12_000,
        "ai_max_generation_seconds": 30.0,
        "input_token_reserve": 0,
        "token_counter_backend": "chars",
        "estimate_chars_per_token": 4,
        "ai_temperature": 0.0,
        "ai_api_key": "sk-test-secret",
        "ai_base_url": "http://example.test/v1",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class CaptureClient(AIClient):
    """AIClient whose chat call is captured instead of hitting the network."""

    def __init__(self, settings, responses):
        super().__init__(settings)
        self._responses = list(responses)
        self.calls = []

    async def _chat(self, messages, *, max_tokens, temperature, user_id=None, chat_id=None):
        self.calls.append(
            {"messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        )
        return self._responses.pop(0), TokenUsage()


def fake_message(**overrides):
    values = {
        "message_id": 1,
        "text": "hello",
        "caption": None,
        "chat_id": 10,
        "from_user": SimpleNamespace(
            id=123, full_name="Alice", username="alice", is_bot=False
        ),
        "sender_chat": None,
        "date": SimpleNamespace(timestamp=lambda: 0.0),
        "forward_origin": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class ToChatMessageTests(unittest.TestCase):
    def test_plain_message_provenance(self):
        cm = _to_chat_message(fake_message())
        self.assertEqual(cm.user_id, 123)
        self.assertEqual(cm.chat_id, 10)
        self.assertEqual(cm.content_type, "text")
        self.assertFalse(cm.forwarded)
        self.assertIsNone(cm.forward_origin)

    def test_caption_content_type(self):
        cm = _to_chat_message(fake_message(text=None, caption="a caption"))
        self.assertEqual(cm.text, "a caption")
        self.assertEqual(cm.content_type, "caption")

    def test_forwarded_message_origin(self):
        origin = SimpleNamespace(
            type="user",
            sender_user=SimpleNamespace(id=999, full_name="Bob", username=None),
        )
        cm = _to_chat_message(fake_message(forward_origin=origin))
        self.assertTrue(cm.forwarded)
        self.assertEqual(cm.forward_origin, "user Bob (id 999)")

    def test_text_override(self):
        cm = _to_chat_message(fake_message(text="ignored"), text="prompt")
        self.assertEqual(cm.text, "prompt")


class ForwardOriginLabelTests(unittest.TestCase):
    def test_user(self):
        origin = SimpleNamespace(
            type="user",
            sender_user=SimpleNamespace(id=2, full_name="Bob", username=None),
        )
        self.assertEqual(_forward_origin_label(origin), "user Bob (id 2)")

    def test_hidden_user(self):
        origin = SimpleNamespace(type="hidden_user", sender_user_name="Secret Sender")
        self.assertEqual(_forward_origin_label(origin), "user Secret Sender")

    def test_chat(self):
        origin = SimpleNamespace(
            type="chat",
            sender_chat=SimpleNamespace(title="Some Group", username=None, id=-100),
        )
        self.assertEqual(_forward_origin_label(origin), "chat Some Group")

    def test_channel_with_signature(self):
        origin = SimpleNamespace(
            type="channel",
            chat=SimpleNamespace(title="News", username=None, id=-200),
            author_signature="Alice",
        )
        self.assertEqual(_forward_origin_label(origin), "channel News (by Alice)")

    def test_unknown(self):
        self.assertEqual(_forward_origin_label(SimpleNamespace(type=None)), "unknown source")


class AttributionTests(unittest.TestCase):
    def test_format_author_plain(self):
        self.assertEqual(format_author(ChatMessage(1, "Alice", "hi")), "Alice")

    def test_format_author_with_id(self):
        self.assertEqual(
            format_author(ChatMessage(1, "Alice", "hi", user_id=123)),
            "Alice (id 123)",
        )

    def test_format_author_forwarded(self):
        msg = ChatMessage(
            1, "Alice", "hi", user_id=123, forwarded=True, forward_origin="channel News"
        )
        self.assertEqual(
            format_author(msg), "Alice (id 123) [forwarded from channel News]"
        )

    def test_transcript_includes_ids(self):
        messages = [
            ChatMessage(1, "Alice", "first", user_id=1, created_at=0.0),
            ChatMessage(2, "Bob", "second", user_id=2, created_at=0.0),
        ]
        self.assertEqual(
            format_transcript(messages, 1000),
            "Alice (id 1): first\nBob (id 2): second",
        )


class AIClientRoleTests(unittest.TestCase):
    def test_answer_uses_user_role_and_no_secrets(self):
        client = CaptureClient(make_settings(), ["ok"])
        asyncio.run(client.answer("hello", "Alice", context="ctx", user_id=123))
        messages = client.calls[0]["messages"]
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        joined = " ".join(m["content"] for m in messages)
        self.assertNotIn("sk-test-secret", joined)
        self.assertIn("Alice (id 123)", joined)

    def test_answer_no_context_role(self):
        client = CaptureClient(make_settings(), ["ok"])
        asyncio.run(client.answer("hello", "Alice", context=None, user_id=123))
        self.assertEqual([m["role"] for m in client.calls[0]["messages"]], ["system", "user"])

    def test_sufficiency_uses_user_role(self):
        client = CaptureClient(make_settings(), ["SUFFICIENT"])
        asyncio.run(client.is_context_sufficient("q", "Alice", "ctx", user_id=123))
        messages = client.calls[0]["messages"]
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertIn("Alice (id 123)", messages[1]["content"])


class SufficiencyParsingTests(unittest.TestCase):
    def _parse(self, response):
        client = CaptureClient(make_settings(), [response])
        return asyncio.run(client.is_context_sufficient("q", "Alice", "ctx"))[0]

    def test_sufficient(self):
        self.assertTrue(self._parse("SUFFICIENT"))

    def test_insufficient(self):
        self.assertFalse(self._parse("INSUFFICIENT"))

    def test_case_and_punctuation_tolerated(self):
        self.assertTrue(self._parse("SUFFICIENT."))
        self.assertFalse(self._parse("  insufficient  "))

    def test_yes_no_longer_accepted(self):
        with self.assertRaises(AIError):
            self._parse("YES")

    def test_sentence_rejected(self):
        with self.assertRaises(AIError):
            self._parse("Yes, this is enough")

    def test_not_sufficient_rejected(self):
        with self.assertRaises(AIError):
            self._parse("NOT SUFFICIENT")

    def test_empty_rejected(self):
        with self.assertRaises(AIError):
            self._parse("")


if __name__ == "__main__":
    unittest.main()
