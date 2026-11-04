import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from history import ChatMessage
from utils import format_transcript, parse_trigger, split_message


class ParseTriggerTests(unittest.TestCase):
    def test_ai_at_start(self):
        trigger = parse_trigger("/ai what is this?", "MyBot")
        self.assertIsNotNone(trigger)
        assert trigger is not None
        self.assertEqual(trigger.mode, "ai")
        self.assertEqual(trigger.prompt, "what is this?")

    def test_nc_at_start(self):
        trigger = parse_trigger("/nc hello", "MyBot")
        assert trigger is not None
        self.assertEqual(trigger.mode, "nc")
        self.assertEqual(trigger.prompt, "hello")

    def test_trigger_in_middle(self):
        trigger = parse_trigger("hey /ai explain this", "MyBot")
        assert trigger is not None
        self.assertEqual(trigger.prompt, "explain this")

    def test_trigger_mention_is_case_insensitive(self):
        trigger = parse_trigger("/ai@mybot hi", "MyBot")
        assert trigger is not None
        self.assertEqual(trigger.prompt, "hi")

    def test_other_bot_mention_is_skipped(self):
        self.assertIsNone(parse_trigger("/ai@OtherBot hi", "MyBot"))

    def test_second_trigger_for_this_bot_is_used(self):
        trigger = parse_trigger("/ai@OtherBot hi /ai@MyBot bye", "MyBot")
        assert trigger is not None
        self.assertEqual(trigger.prompt, "bye")

    def test_no_trigger(self):
        self.assertIsNone(parse_trigger("hello everyone", "MyBot"))

    def test_slash_in_url_is_not_a_trigger(self):
        self.assertIsNone(parse_trigger("https://example.com/ai/page", "MyBot"))

    def test_prompt_before_trailing_trigger(self):
        trigger = parse_trigger("what is this? /ai", "MyBot")
        assert trigger is not None
        self.assertEqual(trigger.prompt, "what is this?")

    def test_ai_without_prompt(self):
        trigger = parse_trigger("/ai", "MyBot")
        assert trigger is not None
        self.assertEqual(trigger.prompt, "")


class SplitMessageTests(unittest.TestCase):
    def test_short_message_is_unchanged(self):
        self.assertEqual(split_message("hello"), ["hello"])

    def test_long_message_is_split(self):
        parts = split_message("x" * 10, limit=4)
        self.assertEqual(parts, ["xxxx", "xxxx", "xx"])

    def test_line_break_preferred(self):
        parts = split_message("aaa\nbbbb\ncc", limit=8)
        self.assertEqual(len(parts), 2)
        self.assertEqual("".join(parts).replace("\n", ""), "aaabbbbcc")


class FormatTranscriptTests(unittest.TestCase):
    def test_orders_oldest_first(self):
        messages = [
            ChatMessage(2, "Bob", "second"),
            ChatMessage(1, "Alice", "first"),
        ]
        self.assertEqual(
            format_transcript(messages, 1000),
            "Alice: first\nBob: second",
        )

    def test_keeps_newest_when_over_budget(self):
        messages = [
            ChatMessage(1, "Alice", "old message"),
            ChatMessage(2, "Bob", "new message"),
        ]
        text = format_transcript(messages, len("Bob: new message"))
        self.assertEqual(text, "Bob: new message")


if __name__ == "__main__":
    unittest.main()
