"""Tests for the Gemini Flash-Lite narration planner."""

from __future__ import annotations

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tts_playground.catalog import GOOGLE_MODELS, OPENROUTER_FALLBACK_MODELS
from tts_playground.planner import DEFAULT_PLANNER_MODEL, plan_narration
from tts_playground.providers.base import ProviderError


def _fake_genai_response(payload: dict[str, object]) -> object:
    return SimpleNamespace(text=json.dumps(payload))


class TestNarrationPlanner(unittest.TestCase):
    def test_missing_api_key_raises_provider_error(self) -> None:
        with self.assertRaises(ProviderError) as ctx:
            asyncio.run(
                plan_narration(
                    source_text="# Hello\nWorld.",
                    narration_prompt="Warm podcast",
                    provider="google",
                    models=list(GOOGLE_MODELS),
                    api_key="",
                )
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("GEMINI_API_KEY", ctx.exception.message)

    def test_google_plan_validates_and_returns_structured_fields(self) -> None:
        fake_payload = {
            "model": "gemini-3.8-flash-tts",
            "voice": "Leda",
            "style_instructions": "Audio Profile: Warm podcast host.\nDelivery: Conversational and relaxed.",
            "speed": 1.4,  # ignored for Google -> forced to 1.0
            "response_format": "mp3",  # ignored for Google -> forced to wav
            "multi_speaker": False,
            "speaker1_name": "Maya",
            "speaker1_voice": "Zephyr",
            "speaker2_name": "Alex",
            "speaker2_voice": "Charon",
            "pronunciation_rules": [{"term": "Kubernetes", "phonetic": "Koo-ber-NET-eez"}],
            "adapted_script": "Welcome. Today we look at Kubernetes in production.",
            "adaptation_steps": [
                "Converted Markdown heading into a spoken intro",
                "Added phonetic rule for Kubernetes",
            ],
            "rationale": "Leda fits a warm, conversational podcast style.",
        }

        captured: dict[str, object] = {}

        def fake_call(api_key: str, planner_model: str, prompt: str) -> str:
            captured["planner_model"] = planner_model
            captured["prompt"] = prompt
            return json.dumps(fake_payload)

        with patch("tts_playground.planner._call_gemini_planner_sync", side_effect=fake_call):
            plan = asyncio.run(
                plan_narration(
                    source_text="# Kubernetes\nToday we look at Kubernetes in production.",
                    narration_prompt="Warm conversational podcast",
                    provider="google",
                    models=list(GOOGLE_MODELS),
                    api_key="TEST_KEY",
                )
            )

        self.assertEqual(captured["planner_model"], DEFAULT_PLANNER_MODEL)
        self.assertEqual(plan.provider, "google")
        self.assertEqual(plan.model, "gemini-3.8-flash-tts")
        self.assertEqual(plan.voice, "Leda")
        self.assertEqual(plan.speed, 1.0)
        self.assertEqual(plan.response_format, "wav")
        self.assertEqual(plan.pronunciation_rules_raw, "Kubernetes => Koo-ber-NET-eez")
        self.assertEqual(len(plan.adaptation_steps), 2)
        self.assertEqual(plan.chunk_count, 1)

    def test_invalid_model_and_voice_fall_back_safely_on_openrouter(self) -> None:
        fake_payload = {
            "model": "nonexistent/model",
            "voice": "nonexistent_voice",
            "style_instructions": "Calm and crisp.",
            "speed": 3.5,  # clamped to 2.0
            "response_format": "mp3",
            "multi_speaker": True,  # disallowed on OpenRouter -> forced False
            "speaker1_name": "A",
            "speaker1_voice": "Zephyr",
            "speaker2_name": "B",
            "speaker2_voice": "Charon",
            "pronunciation_rules": [],
            "adapted_script": "Here is the summary of the document.",
            "adaptation_steps": ["Removed Markdown bullet symbols"],
            "rationale": "Clear narration suited for OpenRouter.",
        }

        with patch(
            "tts_playground.planner._call_openrouter_planner",
            return_value=json.dumps(fake_payload),
        ):
            plan = asyncio.run(
                plan_narration(
                    source_text="- item one\n- item two",
                    narration_prompt="Crisp executive briefing, fast pace",
                    provider="openrouter",
                    models=list(OPENROUTER_FALLBACK_MODELS),
                    openrouter_api_key="TEST_KEY",
                )
            )

        self.assertEqual(plan.provider, "openrouter")
        self.assertEqual(plan.model, OPENROUTER_FALLBACK_MODELS[0].id)
        self.assertEqual(plan.voice, OPENROUTER_FALLBACK_MODELS[0].voices[0].id)
        self.assertEqual(plan.speed, 2.0)
        self.assertFalse(plan.multi_speaker)
        self.assertEqual(plan.response_format, "mp3")

    def test_openrouter_plan_uses_openrouter_without_gemini_key(self) -> None:
        fake_payload = {
            "model": "openai/gpt-4o-mini-tts",
            "voice": "coral",
            "style_instructions": "Warm and clear.",
            "speed": 1.0,
            "response_format": "mp3",
            "multi_speaker": False,
            "speaker1_name": "Maya",
            "speaker1_voice": "Zephyr",
            "speaker2_name": "Alex",
            "speaker2_voice": "Charon",
            "pronunciation_rules": [],
            "adapted_script": "Hello world.",
            "adaptation_steps": ["Kept source text as-is"],
            "rationale": "Coral fits a warm narration style.",
        }

        async def fake_openrouter_call(api_key: str, planner_model: str, prompt: str) -> str:
            self.assertEqual(api_key, "OR_KEY")
            return json.dumps(fake_payload)

        with (
            patch(
                "tts_playground.planner._call_gemini_planner_sync",
                side_effect=AssertionError("Gemini planner must not be called for OpenRouter"),
            ),
            patch(
                "tts_playground.planner._call_openrouter_planner",
                side_effect=fake_openrouter_call,
            ),
        ):
            plan = asyncio.run(
                plan_narration(
                    source_text="Hello world.",
                    narration_prompt="Warm narration",
                    provider="openrouter",
                    models=list(OPENROUTER_FALLBACK_MODELS),
                    api_key="",
                    openrouter_api_key="OR_KEY",
                )
            )

        self.assertEqual(plan.provider, "openrouter")
        self.assertEqual(plan.model, "openai/gpt-4o-mini-tts")
        self.assertEqual(plan.voice, "coral")


if __name__ == "__main__":
    unittest.main()
