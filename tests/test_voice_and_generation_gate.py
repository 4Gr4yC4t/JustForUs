"""Tests for trigger parsing, per-chat-type generation switches, and attachments."""

import argparse
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import ChatTypeSwitch
from utils import parse_trigger


class TriggerTests(unittest.TestCase):
    def test_image_command(self):
        t = parse_trigger("/image a cat", "MyBot")
        self.assertEqual((t.mode, t.prompt), ("image", "a cat"))

    def test_image_command_bot_addressed(self):
        t = parse_trigger("/image@MyBot a cat", "MyBot")
        self.assertEqual((t.mode, t.prompt), ("image", "a cat"))

    def test_image_command_other_bot_ignored(self):
        self.assertIsNone(parse_trigger("/image@OtherBot a cat", "MyBot"))

    def test_video_command(self):
        t = parse_trigger("/video waves", "MyBot")
        self.assertEqual((t.mode, t.prompt), ("video", "waves"))

    def test_file_command(self):
        t = parse_trigger("/file notes.md write notes about rust", "MyBot")
        self.assertEqual(t.mode, "file")
        self.assertEqual(t.prompt, "notes.md write notes about rust")

    def test_search_command(self):
        t = parse_trigger("/search latest python release", "MyBot")
        self.assertEqual(t.mode, "search")
        self.assertEqual(t.prompt, "latest python release")

    def test_private_chat_plain_message_is_trigger(self):
        t = parse_trigger("hello", "MyBot", chat_type="private")
        self.assertEqual(t.mode, "ai")

    def test_group_plain_message_is_not_trigger(self):
        self.assertIsNone(parse_trigger("hello", "MyBot", chat_type="group"))


class SwitchTests(unittest.TestCase):
    def test_default_private_only(self):
        switch = ChatTypeSwitch()
        self.assertTrue(switch.allows("private"))
        for chat_type in ("group", "supergroup", "channel"):
            self.assertFalse(switch.allows(chat_type))

    def test_all_enabled(self):
        switch = ChatTypeSwitch((True, True, True, True))
        for chat_type in ("private", "group", "supergroup", "channel"):
            self.assertTrue(switch.allows(chat_type))

    def test_supergroup_can_be_enabled_separately(self):
        switch = ChatTypeSwitch((False, False, True, False))
        self.assertFalse(switch.allows("group"))
        self.assertTrue(switch.allows("supergroup"))


if __name__ == "__main__":
    unittest.main()
