"""Tests for TS-05 — input/output token budget enforcement."""

import asyncio
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_client import AIClient, AIError
from token_budget import (
    PER_MESSAGE_OVERHEAD_TOKENS,
    TokenCounter,
    truncate_context_to_tokens,
)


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
        "ai_api_key": "sk-test",
        "ai_base_url": "http://example.test/v1",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class FakeCompletions:
    def __init__(self, usage=None):
        self.usage = usage
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))],
            usage=self.usage,
        )


class FakeChat:
    def __init__(self, usage=None):
        self.completions = FakeCompletions(usage)


class FakeClient:
    def __init__(self, usage=None):
        self.chat = FakeChat(usage)


def make_client(**overrides):
    settings = make_settings(**overrides)
    client = AIClient(settings)
    fake = FakeClient()
    client._client = fake
    return client, fake


class TokenCounterTests(unittest.TestCase):
    def test_chars_backend_rounds_up(self):
        counter = TokenCounter(backend="chars", chars_per_token=4)
        self.assertEqual(counter.count_tokens("1234"), 1)
        self.assertEqual(counter.count_tokens("12345"), 2)
        self.assertEqual(counter.count_tokens(""), 0)
        self.assertFalse(counter.exact)

    def test_count_messages_includes_overhead(self):
        counter = TokenCounter(backend="chars", chars_per_token=4)
        messages = [{"role": "user", "content": "abcd"}]
        self.assertEqual(
            counter.count_messages(messages), PER_MESSAGE_OVERHEAD_TOKENS + 1
        )

    def test_missing_content_counts_overhead_only(self):
        counter = TokenCounter(backend="chars", chars_per_token=4)
        self.assertEqual(
            counter.count_messages([{"role": "assistant", "content": ""}]),
            PER_MESSAGE_OVERHEAD_TOKENS,
        )

    def test_unknown_backend_falls_back_without_raising(self):
        counter = TokenCounter(backend="bogus", chars_per_token=4)
        self.assertIsInstance(counter.count_tokens("hello"), int)

    def test_tiktoken_backend_requires_package(self):
        try:
            import tiktoken  # noqa: F401

            available = True
        except ImportError:
            available = False

        if available:
            counter = TokenCounter(backend="tiktoken")
            self.assertTrue(counter.exact)
        else:
            with self.assertRaises(ImportError):
                TokenCounter(backend="tiktoken")


class TruncateContextTests(unittest.TestCase):
    def setUp(self):
        self.counter = TokenCounter(backend="chars", chars_per_token=4)

    def test_keeps_newest_lines_within_budget(self):
        context = "\n".join(["aaaa", "bbbb", "cccc", "dddd"])  # 1 token each
        self.assertEqual(
            truncate_context_to_tokens(context, 3, self.counter),
            "cccc\ndddd",
        )

    def test_zero_budget_returns_empty(self):
        self.assertEqual(truncate_context_to_tokens("aaaa", 0, self.counter), "")

    def test_empty_context_returns_empty(self):
        self.assertEqual(truncate_context_to_tokens("", 10, self.counter), "")

    def test_oversized_single_line_is_dropped(self):
        self.assertEqual(truncate_context_to_tokens("aaaa", 0, self.counter), "")


class AIClientBudgetTests(unittest.TestCase):
    def test_oversized_context_is_truncated(self):
        client, fake = make_client(
            ai_max_input_tokens=120,
            input_token_reserve=0,
            token_counter_backend="chars",
            estimate_chars_per_token=4,
        )

        lines = [f"line {i:02d} " + "x" * 20 for i in range(50)]
        context = "\n".join(lines)

        asyncio.run(client.answer("hello", "Alice", context=context, user_id=1))

        messages = fake.chat.completions.calls[0]["messages"]
        self.assertLessEqual(
            client.count_input_tokens(messages), 120
        )
        user_content = messages[1]["content"]
        self.assertIn(lines[-1], user_content)  # newest kept
        self.assertNotIn(lines[0], user_content)  # oldest dropped

    def test_no_context_mode_is_not_truncated(self):
        client, fake = make_client()
        asyncio.run(client.answer("hello", "Alice", context=None, user_id=1))
        messages = fake.chat.completions.calls[0]["messages"]
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertIn("Do not assume any earlier conversation context", messages[1]["content"])

    def test_fails_closed_when_mandatory_exceeds_budget(self):
        client, _ = make_client(
            ai_max_input_tokens=5,
            input_token_reserve=0,
            token_counter_backend="chars",
        )
        with self.assertRaises(AIError):
            asyncio.run(client.answer("hello", "Alice", context="some context", user_id=1))

    def test_output_limit_is_passed_through(self):
        client, fake = make_client(ai_max_tokens=123)
        asyncio.run(client.answer("hello", "Alice", context=None, user_id=1))
        self.assertEqual(fake.chat.completions.calls[0]["max_tokens"], 123)

    def test_usage_is_captured_without_crashing(self):
        usage = SimpleNamespace(
            prompt_tokens=10, completion_tokens=5, total_tokens=15
        )
        client, fake = make_client()
        fake.chat.completions.usage = usage
        text, used = asyncio.run(client.answer("hello", "Alice", context=None, user_id=1))
        self.assertEqual(text, "answer")
        self.assertEqual(used.input_tokens, 10)
        self.assertEqual(used.output_tokens, 5)

    def test_missing_usage_does_not_crash(self):
        client, _ = make_client()
        text, used = asyncio.run(client.answer("hello", "Alice", context=None, user_id=1))
        self.assertEqual(text, "answer")
        # Falls back to the character-based estimate rather than zero.
        self.assertGreater(used.total, 0)


if __name__ == "__main__":
    unittest.main()
