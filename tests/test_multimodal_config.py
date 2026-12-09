"""Tests for per-chat-type generation switches and route resolution."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import ChatTypeSwitch
from multimodal import (
    RoutingError,
    TASK_IMAGE_GENERATION,
    configured_tasks,
    resolve_route,
)


class ChatTypeSwitchTests(unittest.TestCase):
    def test_default_is_private_only(self):
        switch = ChatTypeSwitch()
        self.assertTrue(switch.allows("private"))
        self.assertFalse(switch.allows("group"))
        self.assertFalse(switch.allows("supergroup"))
        self.assertFalse(switch.allows("channel"))

    def test_parse_comma_separated_booleans(self):
        switch = ChatTypeSwitch.parse("X", "true,true,false,false", ChatTypeSwitch())
        self.assertEqual(switch.values, (True, True, False, False))

    def test_parse_rejects_wrong_arity(self):
        with self.assertRaises(SystemExit):
            ChatTypeSwitch.parse("X", "true,false", ChatTypeSwitch())

    def test_parse_rejects_non_boolean(self):
        with self.assertRaises(SystemExit):
            ChatTypeSwitch.parse("X", "yes,no,maybe,ok", ChatTypeSwitch())

    def test_unknown_chat_type_fails_closed(self):
        self.assertFalse(ChatTypeSwitch((True, True, True, True)).allows("weird"))

    def test_roundtrip(self):
        switch = ChatTypeSwitch.parse("X", "0,1,1,0", ChatTypeSwitch())
        self.assertEqual(switch.values, (False, True, True, False))


class _Settings:
    def __init__(self, **overrides):
        base = dict(
            text_model="gpt-4o-mini",
            text_provider="openai",
            text_base_url="https://example.test/v1",
            text_api_key="k",
            vision_model="",
            vision_provider="",
            vision_base_url="https://example.test/v1",
            vision_api_key="k",
            document_model="",
            document_provider="",
            document_base_url="https://example.test/v1",
            document_api_key="k",
            audio_transcription_model="",
            audio_transcription_provider="",
            audio_transcription_base_url="https://example.test/v1",
            audio_transcription_api_key="k",
            audio_understanding_model="",
            audio_understanding_provider="",
            audio_understanding_base_url="https://example.test/v1",
            audio_understanding_api_key="k",
            image_generation_model="",
            image_generation_provider="",
            image_generation_base_url="https://example.test/v1",
            image_generation_api_key="k",
            video_generation_model="",
            video_generation_provider="",
            video_generation_base_url="https://example.test/v1",
            video_generation_api_key="k",
            audio_generation_model="",
            audio_generation_provider="",
            audio_generation_base_url="https://example.test/v1",
            audio_generation_api_key="k",
        )
        base.update(overrides)
        self.__dict__.update(base)


class RoutingTests(unittest.TestCase):
    def test_unconfigured_route_raises(self):
        settings = _Settings()
        with self.assertRaises(RoutingError):
            resolve_route(settings, TASK_IMAGE_GENERATION)

    def test_configured_route_resolves(self):
        settings = _Settings(image_generation_model="gpt-image-1",
                             image_generation_provider="openai")
        route = resolve_route(settings, TASK_IMAGE_GENERATION)
        self.assertEqual(route.model, "gpt-image-1")
        self.assertTrue(route.configured)

    def test_configured_tasks_reports(self):
        settings = _Settings()
        tasks = configured_tasks(settings)
        self.assertTrue(tasks["text"])
        self.assertFalse(tasks["vision"])
        self.assertFalse(tasks["image_generation"])


if __name__ == "__main__":
    unittest.main()
