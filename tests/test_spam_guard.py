import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spam_guard import SpamGuard


class SpamGuardTests(unittest.TestCase):
    def make_guard(self, **overrides):
        values = {
            "reject_while_busy": True,
            "busy_notice_cooldown": 15.0,
            "user_cooldown_seconds": 5.0,
            "max_concurrent_requests": 4,
        }
        values.update(overrides)
        return SpamGuard(**values)

    def test_rejects_second_request_in_same_chat(self):
        guard = self.make_guard()

        self.assertIsNone(guard.try_begin(1, 100, now=10.0))
        self.assertTrue(guard.is_busy(1))
        self.assertEqual(guard.try_begin(1, 200, now=11.0), "busy")

    def test_other_chats_are_not_blocked(self):
        guard = self.make_guard()

        self.assertIsNone(guard.try_begin(1, 100, now=10.0))
        self.assertIsNone(guard.try_begin(2, 200, now=11.0))

    def test_finish_clears_busy_and_starts_user_cooldown(self):
        guard = self.make_guard()

        self.assertIsNone(guard.try_begin(1, 100, now=10.0))
        guard.finish(1, 100, now=20.0)

        self.assertFalse(guard.is_busy(1))
        self.assertEqual(guard.try_begin(1, 100, now=21.0), "cooldown")
        self.assertIsNone(guard.try_begin(1, 100, now=25.0))

    def test_user_cooldown_applies_across_chats(self):
        guard = self.make_guard()

        self.assertIsNone(guard.try_begin(1, 100, now=10.0))
        guard.finish(1, 100, now=20.0)

        self.assertEqual(guard.try_begin(2, 100, now=21.0), "cooldown")

    def test_notice_is_sent_once_per_cooldown_per_chat(self):
        guard = self.make_guard(busy_notice_cooldown=15.0)

        self.assertTrue(guard.allow_notice(1, now=10.0))
        self.assertFalse(guard.allow_notice(1, now=11.0))
        self.assertFalse(guard.allow_notice(1, now=24.9))
        self.assertTrue(guard.allow_notice(1, now=25.0))

        # A different chat has its own notice window.
        self.assertTrue(guard.allow_notice(2, now=11.0))

    def test_notice_cooldown_zero_always_notifies(self):
        guard = self.make_guard(busy_notice_cooldown=0.0)

        self.assertTrue(guard.allow_notice(1, now=10.0))
        self.assertTrue(guard.allow_notice(1, now=10.0))

    def test_reject_while_busy_disabled_allows_parallel_acceptance(self):
        guard = self.make_guard(reject_while_busy=False)

        self.assertIsNone(guard.try_begin(1, 100, now=10.0))
        self.assertIsNone(guard.try_begin(1, 100, now=10.0))
        self.assertFalse(guard.is_busy(1))

    def test_user_cooldown_can_be_disabled(self):
        guard = self.make_guard(user_cooldown_seconds=0.0)

        self.assertIsNone(guard.try_begin(1, 100, now=10.0))
        guard.finish(1, 100, now=20.0)
        self.assertIsNone(guard.try_begin(1, 100, now=20.0))

    def test_semaphore_uses_configured_limit(self):
        guard = self.make_guard(max_concurrent_requests=2)
        self.assertEqual(guard.semaphore._value, 2)


if __name__ == "__main__":
    unittest.main()
