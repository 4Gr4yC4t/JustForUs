import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from history import ChatMessage
from utils import estimate_tokens, format_transcript, parse_trigger, split_message


class ParseTriggerTests(unittest.TestCase):
    def test_nc_at_start(self):
        trigger = parse_trigger("/nc hello", "MyBot")
        assert trigger is not None
        self.assertEqual(trigger.mode, "nc")
        self.assertEqual(trigger.prompt, "hello")

    def test_reset(self):
        trigger = parse_trigger("/reset", "MyBot")
        assert trigger is not None
        self.assertEqual(trigger.mode, "reset")
        self.assertEqual(trigger.prompt, "")

    def test_nc_mention_is_case_insensitive(self):
        trigger = parse_trigger("/nc@mybot hi", "MyBot")
        assert trigger is not None
        self.assertEqual(trigger.mode, "nc")
        self.assertEqual(trigger.prompt, "hi")

    def test_other_bot_command_mention_is_skipped(self):
        self.assertIsNone(parse_trigger("/nc@OtherBot hi", "MyBot"))

    def test_second_trigger_for_this_bot_is_used(self):
        trigger = parse_trigger("/nc@OtherBot hi /nc@MyBot bye", "MyBot")
        assert trigger is not None
        self.assertEqual(trigger.prompt, "bye")

    def test_mention_triggers_context_mode(self):
        trigger = parse_trigger("@MyBot what is this?", "MyBot")
        assert trigger is not None
        self.assertEqual(trigger.mode, "ai")
        self.assertEqual(trigger.prompt, "what is this?")

    def test_mention_anywhere_in_text(self):
        trigger = parse_trigger("hey @MyBot explain this", "MyBot")
        assert trigger is not None
        self.assertEqual(trigger.mode, "ai")
        self.assertEqual(trigger.prompt, "hey explain this")

    def test_mention_strips_trailing_punctuation(self):
        trigger = parse_trigger("@MyBot, tell me more", "MyBot")
        assert trigger is not None
        self.assertEqual(trigger.prompt, "tell me more")

    def test_other_bot_mention_is_not_a_trigger(self):
        self.assertIsNone(parse_trigger("@OtherBot hi", "MyBot"))

    def test_private_chat_triggers_on_any_message(self):
        trigger = parse_trigger("hello there", "MyBot", chat_type="private")
        assert trigger is not None
        self.assertEqual(trigger.mode, "ai")
        self.assertEqual(trigger.prompt, "hello there")

    def test_group_chat_without_mention_is_silent(self):
        self.assertIsNone(parse_trigger("hello everyone", "MyBot", chat_type="group"))

    def test_slash_in_url_is_not_a_trigger(self):
        self.assertIsNone(parse_trigger("https://example.com/nc/page", "MyBot"))

    def test_prompt_before_trailing_trigger(self):
        trigger = parse_trigger("what is this? /nc", "MyBot")
        assert trigger is not None
        self.assertEqual(trigger.mode, "nc")
        self.assertEqual(trigger.prompt, "what is this?")

    def test_nc_without_prompt(self):
        trigger = parse_trigger("/nc", "MyBot")
        assert trigger is not None
        self.assertEqual(trigger.mode, "nc")
        self.assertEqual(trigger.prompt, "")

    def test_ac_command_triggers_all_context(self):
        trigger = parse_trigger("/ac summarize everything", "MyBot")
        assert trigger is not None
        self.assertEqual(trigger.mode, "ac")
        self.assertEqual(trigger.prompt, "summarize everything")

    def test_ac_command_with_mention(self):
        trigger = parse_trigger("/ac@MyBot what happened", "MyBot")
        assert trigger is not None
        self.assertEqual(trigger.mode, "ac")
        self.assertEqual(trigger.prompt, "what happened")

    def test_ac_command_without_prompt(self):
        trigger = parse_trigger("/ac", "MyBot")
        assert trigger is not None
        self.assertEqual(trigger.mode, "ac")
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
            ChatMessage(2, "Bob", "second", created_at=0.0),
            ChatMessage(1, "Alice", "first", created_at=0.0),
        ]
        self.assertEqual(
            format_transcript(messages, 1000),
            "Alice: first\nBob: second",
        )

    def test_keeps_newest_when_over_budget(self):
        messages = [
            ChatMessage(1, "Alice", "old message", created_at=0.0),
            ChatMessage(2, "Bob", "new message", created_at=0.0),
        ]
        text = format_transcript(messages, len("Bob: new message"))
        self.assertEqual(text, "Bob: new message")

    def test_includes_timestamp_when_known(self):
        created_at = 1_700_000_000.0
        messages = [ChatMessage(1, "Alice", "hi", created_at=created_at)]
        expected_stamp = time.strftime("[%Y-%m-%d %H:%M:%S]", time.gmtime(created_at))
        self.assertEqual(
            format_transcript(messages, 1000),
            f"{expected_stamp} Alice: hi",
        )

    def test_omits_timestamp_when_unknown(self):
        messages = [ChatMessage(1, "Alice", "hi", created_at=0.0)]
        self.assertEqual(format_transcript(messages, 1000), "Alice: hi")

    def test_token_budget_drops_older_lines(self):
        messages = [
            ChatMessage(1, "Alice", "aaaa aaaa aaaa aaaa", created_at=0.0),
            ChatMessage(2, "Bob", "bbbb bbbb bbbb bbbb", created_at=0.0),
        ]
        line = "Bob: bbbb bbbb bbbb bbbb"
        text = format_transcript(messages, 1000, max_tokens=estimate_tokens(line))
        self.assertEqual(text, line)


if __name__ == "__main__":
    unittest.main()
