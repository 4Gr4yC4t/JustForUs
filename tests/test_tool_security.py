"""Tests for TS-09 — tool execution and external-action security."""

import logging
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bot
from tool_security import (
    ArgumentField,
    ToolGate,
    ToolRegistry,
    ToolSpec,
    ToolValidationError,
    authorize_tool,
    validate_arguments,
)


def make_registry():
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            "echo",
            fields=(ArgumentField("text", str, max_length=10),),
        )
    )
    registry.register(
        ToolSpec(
            "set_level",
            sensitive=True,
            requires_approval=True,
            fields=(ArgumentField("level", str, allowed=frozenset({"low", "high"})),),
        )
    )
    registry.register(ToolSpec("ping"))
    return registry


class ValidateArgumentsTests(unittest.TestCase):
    def test_accepts_valid_arguments(self):
        spec = ToolSpec("echo", fields=(ArgumentField("text", str),))
        self.assertEqual(validate_arguments(spec, {"text": "hi"}), {"text": "hi"})

    def test_rejects_unknown_argument(self):
        spec = ToolSpec("echo", fields=(ArgumentField("text", str),))
        with self.assertRaises(ToolValidationError):
            validate_arguments(spec, {"text": "hi", "sneaky": "x"})

    def test_rejects_missing_required(self):
        spec = ToolSpec("echo", fields=(ArgumentField("text", str),))
        with self.assertRaises(ToolValidationError):
            validate_arguments(spec, {})

    def test_rejects_wrong_type(self):
        spec = ToolSpec("echo", fields=(ArgumentField("count", int),))
        with self.assertRaises(ToolValidationError):
            validate_arguments(spec, {"count": "not-an-int"})

    def test_rejects_bool_as_int(self):
        spec = ToolSpec("echo", fields=(ArgumentField("count", int),))
        with self.assertRaises(ToolValidationError):
            validate_arguments(spec, {"count": True})

    def test_rejects_over_length(self):
        spec = ToolSpec("echo", fields=(ArgumentField("text", str, max_length=3),))
        with self.assertRaises(ToolValidationError):
            validate_arguments(spec, {"text": "abcdef"})

    def test_rejects_disallowed_value(self):
        spec = ToolSpec(
            "set_level",
            fields=(ArgumentField("level", str, allowed=frozenset({"low", "high"})),),
        )
        with self.assertRaises(ToolValidationError):
            validate_arguments(spec, {"level": "banana"})

    def test_rejects_non_mapping(self):
        with self.assertRaises(ToolValidationError):
            validate_arguments(ToolSpec("ping"), ["not", "a", "dict"])

    def test_enforces_global_argument_size_limit(self):
        spec = ToolSpec("echo", fields=(ArgumentField("text", str),))
        with self.assertRaises(ToolValidationError):
            validate_arguments(spec, {"text": "x" * 100}, max_argument_chars=10)


class RegistryTests(unittest.TestCase):
    def test_unknown_tool_returns_none(self):
        registry = make_registry()
        self.assertIsNone(registry.lookup("does_not_exist"))
        self.assertIsNotNone(registry.lookup("echo"))

    def test_names_is_the_allowlist(self):
        registry = make_registry()
        self.assertEqual(registry.names, frozenset({"echo", "set_level", "ping"}))


class AuthorizeToolTests(unittest.TestCase):
    def test_non_owner_denied(self):
        decision = authorize_tool(ToolSpec("ping"), is_owner=False)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "not_owner")

    def test_sensitive_requires_approval(self):
        spec = ToolSpec("set_level", sensitive=True, requires_approval=True)
        decision = authorize_tool(spec, is_owner=True, approval_granted=False)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "approval_required")
        self.assertTrue(decision.approval_required)

    def test_owner_with_approval_allowed(self):
        spec = ToolSpec("set_level", sensitive=True, requires_approval=True)
        decision = authorize_tool(spec, is_owner=True, approval_granted=True)
        self.assertTrue(decision.allowed)


class ToolGateTests(unittest.TestCase):
    def test_unknown_tool_rejected(self):
        gate = ToolGate(make_registry())
        outcome = gate.dispatch("nope", {}, is_owner=True)
        self.assertFalse(outcome.allowed)
        self.assertEqual(outcome.reason, "unknown_tool")

    def test_invalid_arguments_rejected(self):
        gate = ToolGate(make_registry())
        outcome = gate.dispatch("echo", {"text": "x" * 100}, is_owner=True)
        self.assertFalse(outcome.allowed)
        self.assertEqual(outcome.reason, "invalid_arguments")

    def test_not_owner_rejected(self):
        gate = ToolGate(make_registry())
        outcome = gate.dispatch("ping", {}, is_owner=False)
        self.assertEqual(outcome.reason, "not_owner")

    def test_sensitive_requires_approval(self):
        gate = ToolGate(make_registry())
        outcome = gate.dispatch(
            "set_level", {"level": "high"}, is_owner=True, approval_granted=False
        )
        self.assertFalse(outcome.allowed)
        self.assertEqual(outcome.reason, "approval_required")

    def test_valid_dispatch_allowed(self):
        gate = ToolGate(make_registry())
        outcome = gate.dispatch("echo", {"text": "hello"}, is_owner=True)
        self.assertTrue(outcome.allowed)
        self.assertEqual(outcome.arguments, {"text": "hello"})

    def test_audit_does_not_log_argument_values(self):
        gate = ToolGate(make_registry())
        secret = "SUPER-SECRET-VALUE"
        with self.assertLogs("tool_security", level=logging.INFO) as captured:
            outcome = gate.dispatch("echo", {"text": secret}, is_owner=True)
        self.assertFalse(outcome.allowed)
        logs = "\n".join(captured.output)
        self.assertIn("invalid_arguments", logs)
        self.assertNotIn(secret, logs)


class AdminToolRegistryTests(unittest.TestCase):
    """The production registry registers every admin action as a gated tool."""

    def setUp(self):
        self.gate = bot._build_tool_gate(256)

    def test_all_admin_actions_are_allowlisted(self):
        expected = {
            "allow_user",
            "allow_chat",
            "deny_user",
            "deny_chat",
            "list",
            "reload",
            "ratelimit_on",
            "ratelimit_off",
            "ratelimit_status",
            "budget_status",
            "budget_reset",
            "stats",
            "features",
        }
        self.assertEqual(self.gate._registry.names, expected)

    def test_sensitive_actions_require_approval(self):
        sensitive = {"deny_user", "deny_chat", "reload", "ratelimit_on",
                     "ratelimit_off", "budget_reset"}
        for name in sensitive:
            spec = self.gate._registry.lookup(name)
            self.assertTrue(spec.sensitive, name)
            self.assertTrue(spec.requires_approval, name)

    def test_admin_dispatch_requires_owner_and_approval(self):
        # Without owner permission, every admin tool is denied.
        self.assertFalse(self.gate.dispatch("list", {}, is_owner=False).allowed)
        # Owner with approval passes for a non-sensitive action.
        self.assertTrue(self.gate.dispatch("list", {}, is_owner=True, approval_granted=True).allowed)
        # Sensitive action without approval is rejected.
        self.assertEqual(
            self.gate.dispatch("deny_user", {"target_id": 5}, is_owner=True, approval_granted=False).reason,
            "approval_required",
        )


if __name__ == "__main__":
    unittest.main()
