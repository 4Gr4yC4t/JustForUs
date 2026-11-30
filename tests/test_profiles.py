"""Tests for TS-11 — configurable security profiles."""

import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from profiles import (
    PROFILE_RELAXED,
    PROFILE_STANDARD,
    PROFILE_STRICT,
    Profile,
    ProfileError,
    ProfileManager,
    _min_ceiling,
    validate_profile,
)


def make_settings(**overrides):
    values = {
        "ai_max_tokens": 1024,
        "ai_max_input_tokens": 12000,
        "context_max_messages": 60,
        "context_max_age_seconds": 86400,
        "context_max_check_rounds": 6,
        "context_max_tokens": 2500,
        "context_max_chars": 12000,
        "rate_limit_user_requests_per_minute": 10,
        "rate_limit_chat_requests_per_minute": 30,
        "rate_limit_user_daily_tokens": 100000,
        "rate_limit_chat_daily_tokens": 500000,
        "rate_limit_user_max_concurrent": 1,
        "prompt_injection_block": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class MinCeilingTests(unittest.TestCase):
    def test_inherits_global_when_profile_none(self):
        self.assertEqual(_min_ceiling(1024, None), 1024)

    def test_profile_can_tighten(self):
        self.assertEqual(_min_ceiling(1024, 512), 512)

    def test_profile_cannot_exceed_global(self):
        self.assertEqual(_min_ceiling(1024, 5000), 1024)

    def test_global_unlimited_allows_profile(self):
        # A global 0 means "unlimited"; a profile value then applies directly.
        self.assertEqual(_min_ceiling(0, 3), 3)
        self.assertEqual(_min_ceiling(0, None), 0)


class ValidateProfileTests(unittest.TestCase):
    def setUp(self):
        self.settings = make_settings()

    def test_inherit_profile_is_valid(self):
        self.assertEqual(validate_profile("X", Profile(name="X"), self.settings), [])

    def test_rejects_non_positive(self):
        self.assertNotEqual(
            validate_profile("X", Profile(name="X", max_output_tokens=0), self.settings), []
        )
        self.assertNotEqual(
            validate_profile("X", Profile(name="X", max_output_tokens=-5), self.settings), []
        )

    def test_rejects_exceeding_global(self):
        errors = validate_profile(
            "X", Profile(name="X", max_output_tokens=5000), self.settings
        )
        self.assertTrue(any("exceeds global hard limit" in e for e in errors))

    def test_rejects_bad_injection_block(self):
        errors = validate_profile(
            "X", Profile(name="X", prompt_injection_block="yes"), self.settings
        )
        self.assertNotEqual(errors, [])


class ProfileManagerTests(unittest.TestCase):
    def setUp(self):
        self.settings = make_settings()
        self.manager = ProfileManager(self.settings)

    def test_default_profile_is_standard(self):
        self.assertEqual(self.manager.profile_for(123), PROFILE_STANDARD)

    def test_standard_inherits_global(self):
        effective = self.manager.resolve(123)
        self.assertEqual(effective.profile_name, PROFILE_STANDARD)
        self.assertEqual(effective.max_output_tokens, 1024)
        self.assertEqual(effective.context_max_messages, 60)
        self.assertEqual(effective.user_requests_per_minute, 10)

    def test_strict_tightens(self):
        self.manager.assign_profile(123, PROFILE_STRICT)
        effective = self.manager.resolve(123)
        self.assertEqual(effective.max_output_tokens, 512)
        self.assertEqual(effective.context_max_messages, 20)
        self.assertEqual(effective.user_requests_per_minute, 3)
        # Still bounded by global where the profile is looser.
        self.assertLessEqual(effective.max_output_tokens, 1024)

    def test_relaxed_cannot_exceed_global(self):
        self.manager.assign_profile(123, PROFILE_RELAXED)
        effective = self.manager.resolve(123)
        # RELAXED has no numeric overrides, so it inherits the global ceilings.
        self.assertEqual(effective.max_output_tokens, 1024)

    def test_injection_block_never_relaxed_by_profile_when_global_blocks(self):
        self.manager.assign_profile(123, PROFILE_RELAXED)
        # Global block is True; a profile cannot relax it.
        self.assertTrue(self.manager.resolve(123).prompt_injection_block)

    def test_injection_block_can_tighten_when_global_allows(self):
        relaxed_settings = make_settings(prompt_injection_block=False)
        manager = ProfileManager(relaxed_settings)
        self.assertFalse(manager.resolve(123).prompt_injection_block)
        manager.assign_profile(123, PROFILE_STRICT)
        self.assertTrue(manager.resolve(123).prompt_injection_block)

    def test_assign_unknown_profile_raises(self):
        with self.assertRaises(ProfileError):
            self.manager.assign_profile(123, "BOGUS")

    def test_update_profile_valid(self):
        updated = self.manager.update_profile(
            PROFILE_RELAXED, max_output_tokens=700
        )
        self.assertEqual(updated.max_output_tokens, 700)

    def test_update_profile_invalid_raises_and_does_not_change(self):
        before = self.manager.get_profile(PROFILE_RELAXED).max_output_tokens
        with self.assertRaises(ProfileError):
            self.manager.update_profile(PROFILE_RELAXED, max_output_tokens=99999)
        self.assertEqual(
            self.manager.get_profile(PROFILE_RELAXED).max_output_tokens, before
        )

    def test_update_unknown_profile_raises(self):
        with self.assertRaises(ProfileError):
            self.manager.update_profile("BOGUS", max_output_tokens=100)

    def test_different_chats_can_have_different_profiles(self):
        self.manager.assign_profile(1, PROFILE_STRICT)
        self.manager.assign_profile(2, PROFILE_RELAXED)
        self.assertEqual(self.manager.resolve(1).max_output_tokens, 512)
        self.assertEqual(self.manager.resolve(2).max_output_tokens, 1024)


if __name__ == "__main__":
    unittest.main()
