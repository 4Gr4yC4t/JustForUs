"""Tests for TS-06 — rate limiting and daily usage quotas."""

import os
import sys
import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rate_limit import (
    REASON_CHAT_DAILY_BUDGET,
    REASON_CHAT_RATE_LIMITED,
    REASON_EMERGENCY_SHUTDOWN,
    REASON_GLOBAL_DAILY_BUDGET,
    REASON_GLOBAL_RATE_LIMITED,
    REASON_USER_CONCURRENCY,
    REASON_USER_DAILY_BUDGET,
    REASON_USER_RATE_LIMITED,
    ConcurrencyLimiter,
    DailyQuota,
    RateLimiter,
    SlidingWindowLimiter,
)


class SlidingWindowLimiterTests(unittest.TestCase):
    def test_allows_up_to_limit_then_rejects(self):
        limiter = SlidingWindowLimiter(3, 60.0)
        self.assertEqual(limiter.would_allow(1, now=10.0), (True, 0.0))
        limiter.record(1, now=10.0)
        limiter.record(1, now=11.0)
        limiter.record(1, now=12.0)

        allowed, retry = limiter.would_allow(1, now=13.0)
        self.assertFalse(allowed)
        # Oldest event (10.0) leaves the window at 70.0.
        self.assertAlmostEqual(retry, 57.0)

    def test_expired_events_free_capacity(self):
        limiter = SlidingWindowLimiter(1, 60.0)
        limiter.record(1, now=0.0)
        self.assertFalse(limiter.would_allow(1, now=30.0)[0])
        self.assertTrue(limiter.would_allow(1, now=61.0)[0])

    def test_rejected_request_does_not_consume(self):
        limiter = SlidingWindowLimiter(1, 60.0)
        self.assertTrue(limiter.would_allow(1, now=0.0)[0])
        limiter.record(1, now=0.0)
        self.assertFalse(limiter.would_allow(1, now=1.0)[0])
        # A rejected check never calls record, so capacity is unchanged.
        self.assertFalse(limiter.would_allow(1, now=2.0)[0])

    def test_disabled_is_unlimited(self):
        limiter = SlidingWindowLimiter(0, 60.0)
        for i in range(100):
            self.assertTrue(limiter.would_allow(1, now=float(i))[0])


class ConcurrencyLimiterTests(unittest.TestCase):
    def test_enforces_limit_and_releases(self):
        limiter = ConcurrencyLimiter(1)
        self.assertTrue(limiter.would_allow(100))
        limiter.reserve(100)
        self.assertFalse(limiter.would_allow(100))
        limiter.release(100)
        self.assertTrue(limiter.would_allow(100))

    def test_disabled_is_unlimited(self):
        limiter = ConcurrencyLimiter(0)
        self.assertTrue(limiter.would_allow(100))
        limiter.reserve(100)
        self.assertTrue(limiter.would_allow(100))


class DailyQuotaTests(unittest.TestCase):
    def test_tracks_combined_input_and_output(self):
        quota = DailyQuota(100, "UTC")
        day = datetime(2026, 1, 1)
        quota.add(1, 30, 20, now_dt=day)
        self.assertEqual(quota.remaining(1, now_dt=day), 50)

    def test_disabled_is_unlimited(self):
        quota = DailyQuota(0, "UTC")
        self.assertIsNone(quota.remaining(1))

    def test_resets_at_local_midnight(self):
        tz = ZoneInfo("America/New_York")
        quota = DailyQuota(100, "America/New_York")
        before = datetime(2026, 11, 27, 23, 59, tzinfo=tz)
        after = datetime(2026, 11, 28, 0, 0, tzinfo=tz)

        quota.add(1, 80, 10, now_dt=before)
        self.assertEqual(quota.remaining(1, now_dt=before), 10)
        self.assertEqual(quota.remaining(1, now_dt=after), 100)

    def test_non_positive_add_is_noop(self):
        quota = DailyQuota(100, "UTC")
        quota.add(1, 0, 0)
        self.assertEqual(quota.remaining(1), 100)


class RateLimiterTests(unittest.TestCase):
    def make_limiter(self, **overrides):
        values = {
            "user_requests_per_minute": 0,
            "chat_requests_per_minute": 0,
            "global_requests_per_minute": 0,
            "user_max_concurrent": 0,
            "user_daily_tokens": 0,
            "chat_daily_tokens": 0,
            "global_daily_tokens": 0,
            "timezone_name": "UTC",
            "exempt_owner": True,
        }
        values.update(overrides)
        return RateLimiter(**values)

    def test_user_frequency_limit(self):
        rl = self.make_limiter(user_requests_per_minute=2)
        self.assertTrue(rl.reserve(100, 1, now=0.0).allowed)
        self.assertTrue(rl.reserve(100, 1, now=1.0).allowed)
        decision = rl.reserve(100, 1, now=2.0)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, REASON_USER_RATE_LIMITED)

    def test_chat_frequency_limit_aggregates_across_users(self):
        rl = self.make_limiter(chat_requests_per_minute=2)
        self.assertTrue(rl.reserve(100, 1, now=0.0).allowed)
        self.assertTrue(rl.reserve(200, 1, now=1.0).allowed)
        decision = rl.reserve(300, 1, now=2.0)
        self.assertEqual(decision.reason, REASON_CHAT_RATE_LIMITED)

    def test_user_frequency_limit_aggregates_across_chats(self):
        rl = self.make_limiter(user_requests_per_minute=2)
        self.assertTrue(rl.reserve(100, 1, now=0.0).allowed)
        self.assertTrue(rl.reserve(100, 2, now=1.0).allowed)
        decision = rl.reserve(100, 3, now=2.0)
        self.assertEqual(decision.reason, REASON_USER_RATE_LIMITED)

    def test_global_frequency_limit(self):
        rl = self.make_limiter(global_requests_per_minute=2)
        self.assertTrue(rl.reserve(100, 1, now=0.0).allowed)
        self.assertTrue(rl.reserve(200, 2, now=1.0).allowed)
        decision = rl.reserve(300, 3, now=2.0)
        self.assertEqual(decision.reason, REASON_GLOBAL_RATE_LIMITED)

    def test_user_concurrency(self):
        rl = self.make_limiter(user_max_concurrent=1)
        self.assertTrue(rl.reserve(100, 1).allowed)
        decision = rl.reserve(100, 2)
        self.assertEqual(decision.reason, REASON_USER_CONCURRENCY)
        rl.release(100, 1)
        self.assertTrue(rl.reserve(100, 2).allowed)

    def test_user_daily_budget(self):
        rl = self.make_limiter(user_daily_tokens=10)
        rl.account(100, 1, input_tokens=7, output_tokens=4)
        decision = rl.reserve(100, 1)
        self.assertEqual(decision.reason, REASON_USER_DAILY_BUDGET)

    def test_chat_daily_budget_aggregates_across_users(self):
        rl = self.make_limiter(chat_daily_tokens=10)
        rl.account(100, 1, input_tokens=6, output_tokens=5)
        decision = rl.reserve(200, 1)
        self.assertEqual(decision.reason, REASON_CHAT_DAILY_BUDGET)

    def test_global_daily_budget(self):
        rl = self.make_limiter(global_daily_tokens=10)
        rl.account(100, 1, input_tokens=6, output_tokens=5)
        decision = rl.reserve(200, 2)
        self.assertEqual(decision.reason, REASON_GLOBAL_DAILY_BUDGET)

    def test_owner_exempt_from_user_and_chat(self):
        rl = self.make_limiter(user_requests_per_minute=1, chat_requests_per_minute=1)
        self.assertTrue(rl.reserve(100, 1, owner=True, now=0.0).allowed)
        self.assertTrue(rl.reserve(100, 1, owner=True, now=1.0).allowed)

    def test_owner_still_subject_to_global(self):
        rl = self.make_limiter(global_requests_per_minute=1)
        self.assertTrue(rl.reserve(100, 1, owner=True, now=0.0).allowed)
        decision = rl.reserve(100, 1, owner=True, now=1.0)
        self.assertEqual(decision.reason, REASON_GLOBAL_RATE_LIMITED)

    def test_exempt_owner_disabled(self):
        rl = self.make_limiter(user_requests_per_minute=1, exempt_owner=False)
        self.assertTrue(rl.reserve(100, 1, owner=True, now=0.0).allowed)
        decision = rl.reserve(100, 1, owner=True, now=1.0)
        self.assertEqual(decision.reason, REASON_USER_RATE_LIMITED)

    def test_emergency_shutdown_rejects_everyone(self):
        rl = self.make_limiter()
        rl.set_emergency_shutdown(True)
        self.assertEqual(
            rl.reserve(100, 1, owner=True).reason, REASON_EMERGENCY_SHUTDOWN
        )
        self.assertEqual(rl.reserve(100, 1).reason, REASON_EMERGENCY_SHUTDOWN)
        rl.set_emergency_shutdown(False)
        self.assertTrue(rl.reserve(100, 1).allowed)

    def test_rejected_request_does_not_consume_slot(self):
        rl = self.make_limiter(user_requests_per_minute=1)
        self.assertTrue(rl.reserve(100, 1, now=0.0).allowed)
        self.assertEqual(
            rl.reserve(100, 1, now=1.0).reason, REASON_USER_RATE_LIMITED
        )
        self.assertEqual(
            rl.reserve(100, 1, now=2.0).reason, REASON_USER_RATE_LIMITED
        )


if __name__ == "__main__":
    unittest.main()
