"""Tests for TS-07 — financial budget estimation and enforcement."""

import asyncio
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_client import AIClient
from finance import (
    BudgetExceeded,
    BudgetStatus,
    FinancialBudget,
    Pricing,
    ScopeBudget,
)


class PricingTests(unittest.TestCase):
    def test_input_and_output_cost(self):
        pricing = Pricing(input_per_mtok=1.0, output_per_mtok=2.0)
        self.assertAlmostEqual(
            pricing.cost(input_tokens=1_000_000, output_tokens=1_000_000), 3.0
        )

    def test_cached_tokens_billed_at_cached_rate(self):
        pricing = Pricing(
            input_per_mtok=1.0, output_per_mtok=2.0, cached_input_per_mtok=0.5
        )
        # 600 billable input + 400 cached input, no output.
        self.assertAlmostEqual(
            pricing.cost(input_tokens=1000, cached_input_tokens=400),
            (600 * 1.0 + 400 * 0.5) / 1_000_000,
        )

    def test_cached_price_falls_back_to_input_price(self):
        pricing = Pricing(input_per_mtok=1.0, output_per_mtok=2.0)
        self.assertAlmostEqual(
            pricing.cost(input_tokens=1000, cached_input_tokens=400),
            (1000 * 1.0) / 1_000_000,
        )

    def test_cached_tokens_clamped_to_input(self):
        pricing = Pricing(input_per_mtok=1.0, cached_input_per_mtok=0.5)
        # cached > input is clamped so billed input never goes negative.
        self.assertAlmostEqual(
            pricing.cost(input_tokens=100, cached_input_tokens=200),
            (100 * 0.5) / 1_000_000,
        )

    def test_zero_prices_give_zero_cost(self):
        self.assertEqual(Pricing().cost(input_tokens=1000, output_tokens=1000), 0.0)


class ScopeBudgetTests(unittest.TestCase):
    def test_unlimited_when_limit_non_positive(self):
        budget = ScopeBudget(0)
        self.assertTrue(budget.can_reserve(1, 999_999.0))
        self.assertEqual(budget.status(1).unlimited, True)

    def test_reserve_reconcile_release(self):
        budget = ScopeBudget(10.0)
        self.assertTrue(budget.can_reserve(1, 8.0))
        budget.reserve(1, 8.0)
        self.assertFalse(budget.can_reserve(1, 3.0))  # only 2 left

        budget.reconcile(1, 8.0, 5.0)
        self.assertAlmostEqual(budget.available(1), 5.0)

    def test_release_unused_reservation(self):
        budget = ScopeBudget(10.0)
        budget.reserve(1, 8.0)
        budget.release(1, 8.0)
        self.assertAlmostEqual(budget.available(1), 10.0)
        self.assertEqual(budget.status(1).spent, 0.0)

    def test_reset_clears_state(self):
        budget = ScopeBudget(10.0)
        budget.reserve(1, 8.0)
        budget.reconcile(1, 8.0, 5.0)
        budget.reset()
        self.assertAlmostEqual(budget.available(1), 10.0)


class FinancialBudgetTests(unittest.TestCase):
    def make_budget(self, **overrides):
        values = {"user_limit": 0.0, "chat_limit": 0.0, "global_limit": 0.0}
        values.update(overrides)
        return FinancialBudget(Pricing(), **values)

    def test_reserve_fails_atomically_across_scopes(self):
        budget = self.make_budget(user_limit=10.0, chat_limit=5.0)
        # Fits the user scope but not the chat scope; nothing should change.
        self.assertFalse(budget.reserve(100, 1, 8.0))
        self.assertAlmostEqual(budget.user_status(100).available, 10.0)
        self.assertAlmostEqual(budget.chat_status(1).available, 5.0)

    def test_global_budget_is_shared(self):
        budget = self.make_budget(global_limit=10.0)
        self.assertTrue(budget.reserve(100, 1, 6.0))
        # A different user/chat still draws from the shared global budget.
        self.assertFalse(budget.reserve(200, 2, 5.0))
        self.assertTrue(budget.reserve(200, 2, 4.0))

    def test_reserve_and_reconcile(self):
        budget = self.make_budget(global_limit=10.0)
        self.assertTrue(budget.reserve(100, 1, 8.0))
        budget.reconcile(100, 1, 8.0, 3.0)
        status = budget.global_status()
        self.assertAlmostEqual(status.spent, 3.0)
        self.assertAlmostEqual(status.available, 7.0)
        self.assertEqual(status.reserved, 0.0)

    def test_reset(self):
        budget = self.make_budget(global_limit=10.0)
        budget.reserve(100, 1, 8.0)
        budget.reconcile(100, 1, 8.0, 3.0)
        budget.reset()
        self.assertAlmostEqual(budget.global_status().available, 10.0)

    def test_global_status_unlimited_when_disabled(self):
        budget = self.make_budget()
        self.assertTrue(budget.global_status().unlimited)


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
    def __init__(self, usage=None, error=None):
        self.usage = usage
        self.error = error
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))],
            usage=self.usage,
        )


class FakeChat:
    def __init__(self, usage=None, error=None):
        self.completions = FakeCompletions(usage, error)


class FakeClient:
    def __init__(self, usage=None, error=None):
        self.chat = FakeChat(usage, error)


def make_client(pricing, budget):
    client = AIClient(make_settings(), budget=budget)
    client._client = FakeClient()
    client._budget = budget  # reassert after _client swap
    return client, client._client


class AIClientBudgetTests(unittest.TestCase):
    def make_pricing(self):
        return Pricing(input_per_mtok=1.0, output_per_mtok=2.0)

    def test_reconciles_reported_usage(self):
        pricing = self.make_pricing()
        budget = FinancialBudget(pricing, user_limit=1.0)
        client, fake = make_client(pricing, budget)
        fake.chat.completions.usage = SimpleNamespace(
            prompt_tokens=10, completion_tokens=5, total_tokens=15
        )

        asyncio.run(client.answer("hello", "Alice", context=None, user_id=123))

        status = budget.user_status(123)
        self.assertEqual(status.reserved, 0.0)
        self.assertAlmostEqual(status.spent, (10 * 1.0 + 5 * 2.0) / 1_000_000)

    def test_exhausted_budget_rejects_before_generation(self):
        pricing = self.make_pricing()
        budget = FinancialBudget(pricing, user_limit=1e-9)
        client, fake = make_client(pricing, budget)

        with self.assertRaises(BudgetExceeded):
            asyncio.run(client.answer("hello", "Alice", context=None, user_id=123))
        self.assertEqual(fake.chat.completions.calls, [])

    def test_error_releases_reservation(self):
        pricing = self.make_pricing()
        budget = FinancialBudget(pricing, user_limit=1.0)
        client, fake = make_client(pricing, budget)
        fake.chat.completions.error = RuntimeError("boom")

        with self.assertRaises(Exception):
            asyncio.run(client.answer("hello", "Alice", context=None, user_id=123))

        status = budget.user_status(123)
        self.assertEqual(status.reserved, 0.0)
        self.assertEqual(status.spent, 0.0)

    def test_missing_usage_charges_conservatively(self):
        pricing = self.make_pricing()
        budget = FinancialBudget(pricing, user_limit=1.0)
        client, fake = make_client(pricing, budget)
        fake.chat.completions.usage = None  # provider did not report usage

        asyncio.run(client.answer("hello", "Alice", context=None, user_id=123))

        status = budget.user_status(123)
        self.assertEqual(status.reserved, 0.0)
        self.assertGreater(status.spent, 0.0)


if __name__ == "__main__":
    unittest.main()
