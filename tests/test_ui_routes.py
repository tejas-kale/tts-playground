"""Integration tests for the redesigned two-step UI routes and /api/plan."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from starlette.testclient import TestClient

from tts_playground.app import create_app
from tts_playground.planner import NarrationPlan
from tts_playground.providers.base import SynthesisRequest, SynthesisResult
from tts_playground.store import AppState
from tts_playground.text_processing import pcm_to_wav


def _sample_plan(provider: str = "google") -> NarrationPlan:
    return NarrationPlan(
        provider=provider,
        model="gemini-3.8-flash-tts" if provider == "google" else "openai/gpt-4o-mini-tts",
        voice="Leda" if provider == "google" else "coral",
        style_instructions="Audio Profile: Warm podcast host.",
        speed=1.0,
        response_format="wav" if provider == "google" else "mp3",
        multi_speaker=False,
        speaker1_name="Maya",
        speaker1_voice="Zephyr",
        speaker2_name="Alex",
        speaker2_voice="Charon",
        pronunciation_rules_raw="Kubernetes => Koo-ber-NET-eez",
        adapted_script="Welcome. Today we explore Kubernetes.",
        adaptation_steps=[
            "Converted Markdown heading into a spoken intro",
            "Added phonetic rule for Kubernetes",
        ],
        rationale="Leda matches a warm, approachable podcast tone.",
        planner_model="gemini-flash-lite-latest",
        chunk_count=1,
    )


class TestRedesignedUI(unittest.TestCase):
    def setUp(self) -> None:
        self.state = AppState()
        self.state.gemini_api_key = "TEST_KEY"
        self.app = create_app(self.state)
        self.client = TestClient(self.app)

    def test_index_renders_simplified_studio_without_guide_or_presets(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.text
        self.assertIn("Plan Narration", html)
        self.assertIn('type="file"', html)
        self.assertIn("Takes", html)
        self.assertNotIn("Voice Craft Guide", html)
        self.assertNotIn("/ui/preset/", html)

    def test_ui_plan_renders_summary_adaptation_steps_and_override_drawer(self) -> None:
        with patch("tts_playground.app.plan_narration", return_value=_sample_plan("google")):
            resp = self.client.post(
                "/ui/plan",
                data={
                    "provider": "google",
                    "source_text": "# Kubernetes\nToday we explore Kubernetes.",
                    "narration_prompt": "Warm podcast host",
                },
            )
        self.assertEqual(resp.status_code, 200)
        html = resp.text
        self.assertIn("Planned Narration", html)
        self.assertIn("Leda matches a warm, approachable podcast tone.", html)
        self.assertIn("Converted Markdown heading into a spoken intro", html)
        self.assertIn("Edit settings", html)
        self.assertIn("Generate Speech", html)

    def test_ui_synthesize_generates_take_with_prompt_and_rationale(self) -> None:
        wav_bytes = pcm_to_wav(b"\x01\x00" * 12000, sample_rate=24000)

        async def fake_google(req: SynthesisRequest, api_key: str) -> SynthesisResult:
            return SynthesisResult(
                audio_bytes=wav_bytes,
                media_type="audio/wav",
                file_ext="wav",
                latency_ms=55,
                effective_text=req.text,
                duration_seconds=0.5,
            )

        with patch("tts_playground.api.synthesize_google", side_effect=fake_google):
            resp = self.client.post(
                "/ui/synthesize",
                data={
                    "provider": "google",
                    "model": "gemini-3.8-flash-tts",
                    "text": "Welcome. Today we explore Kubernetes.",
                    "voice": "Leda",
                    "style_instructions": "Warm podcast host.",
                    "narration_prompt": "Warm podcast",
                    "rationale": "Leda fits well.",
                    "adaptation_steps_json": json.dumps(["Converted heading"]),
                },
            )
        self.assertEqual(resp.status_code, 200)
        html = resp.text
        self.assertIn("Latest Take", html)
        self.assertIn("Warm podcast", html)
        self.assertIn("Leda fits well.", html)
        self.assertEqual(len(self.state.list_takes()), 1)

    def test_api_plan_endpoint(self) -> None:
        with patch("tts_playground.api.plan_narration", return_value=_sample_plan("google")):
            resp = self.client.post(
                "/api/plan",
                json={
                    "source_text": "# Hello\nWorld.",
                    "narration_prompt": "Warm podcast",
                    "provider": "google",
                },
            )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["plan"]["voice"], "Leda")
        self.assertEqual(len(body["plan"]["adaptation_steps"]), 2)

    def test_ui_plan_openrouter_uses_openrouter_key_without_gemini_key(self) -> None:
        self.state.gemini_api_key = ""
        self.state.openrouter_api_key = "OR_TEST_KEY"

        captured: dict[str, object] = {}

        async def fake_openrouter_call(api_key: str, planner_model: str, prompt: str) -> str:
            captured["api_key"] = api_key
            captured["planner_model"] = planner_model
            return json.dumps(
                {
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
                    "adapted_script": "Hello from OpenRouter.",
                    "adaptation_steps": ["Kept source text as-is"],
                    "rationale": "Coral fits well.",
                }
            )

        with patch("tts_playground.planner._call_openrouter_planner", side_effect=fake_openrouter_call):
            resp = self.client.post(
                "/ui/plan",
                data={
                    "provider": "openrouter",
                    "source_text": "Hello from OpenRouter.",
                    "narration_prompt": "Warm narration",
                },
            )

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(captured["api_key"], "OR_TEST_KEY")
        self.assertIn("Planned Narration", resp.text)
        self.assertIn("Hello from OpenRouter.", resp.text)


if __name__ == "__main__":
    unittest.main()
