"""Tests for the local MLX provider (Fish Audio Drama 3 4-bit) and its UI/API routes."""

from __future__ import annotations

import asyncio
import io
import json
import sys
import types
import unittest
import wave
from types import SimpleNamespace
from unittest.mock import patch

from starlette.testclient import TestClient

from tts_playground.app import create_app
from tts_playground.catalog import MLX_MODELS
from tts_playground.planner import plan_narration
from tts_playground.providers import ProviderError, SynthesisRequest, synthesize_mlx
from tts_playground.providers import mlx_local
from tts_playground.store import AppState


class _FakeArray:
    """Minimal stand-in for mlx.core.array."""

    def __init__(self, data: list[float]) -> None:
        self._data = data

    def tolist(self) -> list[float]:
        return list(self._data)


class TestMlxProvider(unittest.TestCase):
    def setUp(self) -> None:
        mlx_local._MODEL_CACHE.clear()

    def tearDown(self) -> None:
        mlx_local._MODEL_CACHE.clear()

    def test_catalog_contains_fish_audio_drama_3_4bit(self) -> None:
        ids = [m.id for m in MLX_MODELS]
        self.assertIn("mlx-community/fish-audio-drama-3-4bit", ids)

    def test_missing_mlx_audio_raises_clear_provider_error(self) -> None:
        req = SynthesisRequest(
            provider="mlx",
            model="mlx-community/fish-audio-drama-3-4bit",
            text="Hello from MLX.",
            voice="default",
        )
        with patch.dict(sys.modules, {"mlx_audio": None, "mlx_audio.tts": None, "mlx_audio.tts.utils": None}):
            with self.assertRaises(ProviderError) as ctx:
                asyncio.run(synthesize_mlx(req))
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("mlx-audio", ctx.exception.message)

    def test_synthesize_mlx_converts_streamed_floats_to_44100_wav_and_caches_model(self) -> None:
        load_calls: list[str] = []
        gen_calls: list[dict[str, object]] = []

        class FakeModel:
            sample_rate = 44100

            def generate(self, text: str, temperature=None, top_p=None, top_k=None):
                gen_calls.append({"text": text, "temperature": temperature, "top_p": top_p, "top_k": top_k})
                # Yield two 0.25-second chunks (0.5s total at 44.1 kHz)
                yield SimpleNamespace(audio=_FakeArray([0.25] * 11025), sample_rate=44100)
                yield SimpleNamespace(audio=_FakeArray([-0.25] * 11025), sample_rate=44100)

        fake_utils = types.ModuleType("mlx_audio.tts.utils")

        def fake_load_model(model_id: str) -> FakeModel:
            load_calls.append(model_id)
            return FakeModel()

        fake_utils.load_model = fake_load_model  # type: ignore[attr-defined]
        fake_tts = types.ModuleType("mlx_audio.tts")
        fake_tts.utils = fake_utils  # type: ignore[attr-defined]
        fake_root = types.ModuleType("mlx_audio")
        fake_root.tts = fake_tts  # type: ignore[attr-defined]

        req = SynthesisRequest(
            provider="mlx",
            model="mlx-community/fish-audio-drama-3-4bit",
            text="[sighs] Kubernetes is ready.",
            voice="default",
            pronunciation_rules_raw="Kubernetes => Koo-ber-NET-eez",
        )

        with patch.dict(
            sys.modules,
            {"mlx_audio": fake_root, "mlx_audio.tts": fake_tts, "mlx_audio.tts.utils": fake_utils},
        ):
            res1 = asyncio.run(synthesize_mlx(req))
            res2 = asyncio.run(synthesize_mlx(req))

        # Model loaded only once and reused from cache, leaving Drama 3's sampling defaults untouched
        self.assertEqual(load_calls, ["mlx-community/fish-audio-drama-3-4bit"])
        self.assertEqual(len(gen_calls), 2)
        self.assertEqual(gen_calls[0]["text"], "[sighs] Koo-ber-NET-eez is ready.")
        self.assertIsNone(gen_calls[0]["temperature"])
        self.assertIsNone(gen_calls[0]["top_k"])
        self.assertIsNone(gen_calls[0]["top_p"])

        self.assertEqual(res1.file_ext, "wav")
        self.assertEqual(res1.media_type, "audio/wav")
        self.assertEqual(res1.audio_bytes[:4], b"RIFF")
        self.assertAlmostEqual(res1.duration_seconds or 0.0, 0.5, places=2)
        self.assertEqual(res2.audio_bytes, res1.audio_bytes)

        with wave.open(io.BytesIO(res1.audio_bytes), "rb") as wf:
            self.assertEqual(wf.getframerate(), 44100)
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)

    def test_format_mlx_dialogue_converts_named_speakers_to_drama3_tags(self) -> None:
        script = "Maya: Welcome back to the show!\nAlex: [chuckles] Great to be here."
        formatted = mlx_local.format_mlx_dialogue(script, "Maya", "Alex")
        self.assertEqual(
            formatted,
            "<|speaker:0|> Welcome back to the show!\n<|speaker:1|> [chuckles] Great to be here.",
        )
        # Already-tagged scripts stay untouched
        self.assertEqual(mlx_local.format_mlx_dialogue(formatted, "Maya", "Alex"), formatted)

    def test_mlx_chunking_keeps_full_script_for_internal_drama3_history(self) -> None:
        from tts_playground.chunking import chunk_script_for_provider

        long_text = "\n\n".join([" ".join(["word"] * 200) + "." for _ in range(4)])
        chunks = chunk_script_for_provider(long_text, "mlx")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0], long_text)


class TestMlxRoutesAndPlanner(unittest.TestCase):
    def setUp(self) -> None:
        self.state = AppState()
        self.state.gemini_api_key = ""
        self.state.openrouter_api_key = ""
        self.app = create_app(self.state)
        self.client = TestClient(self.app)

    def test_ui_and_api_expose_local_mlx_without_api_keys(self) -> None:
        index_resp = self.client.get("/")
        self.assertEqual(index_resp.status_code, 200)
        self.assertIn("Local MLX", index_resp.text)

        models_resp = self.client.get("/api/models?provider=mlx")
        self.assertEqual(models_resp.status_code, 200)
        mlx_models = models_resp.json()["mlx"]
        self.assertEqual(mlx_models[0]["id"], "mlx-community/fish-audio-drama-3-4bit")

        manual_resp = self.client.post(
            "/ui/manual-plan",
            data={
                "provider": "mlx",
                "source_text": "[sighs] Fine. If we miss it, it is on you.",
                "narration_prompt": "Dramatic",
            },
        )
        self.assertEqual(manual_resp.status_code, 200)
        self.assertIn("Local MLX", manual_resp.text)
        self.assertIn("Fish Audio Drama 3 (4-bit MLX)", manual_resp.text)

    def test_api_synthesize_mlx_succeeds_without_api_keys(self) -> None:
        from tts_playground.providers.base import SynthesisResult
        from tts_playground.text_processing import estimate_wav_duration_seconds, pcm_to_wav

        wav_bytes = pcm_to_wav(b"\x01\x00" * 22050, sample_rate=44100)

        async def fake_mlx(req: SynthesisRequest) -> SynthesisResult:
            return SynthesisResult(
                audio_bytes=wav_bytes,
                media_type="audio/wav",
                file_ext="wav",
                latency_ms=120,
                effective_text=req.text,
                duration_seconds=estimate_wav_duration_seconds(wav_bytes),
                notes="mlx_local sr=44100",
            )

        with patch("tts_playground.api.synthesize_mlx", side_effect=fake_mlx):
            resp = self.client.post(
                "/api/synthesize",
                json={
                    "provider": "mlx",
                    "model": "mlx-community/fish-audio-drama-3-4bit",
                    "text": "[sighs] Testing local MLX.",
                    "voice": "default",
                },
            )
        self.assertEqual(resp.status_code, 200)
        take = resp.json()["take"]
        self.assertEqual(take["provider"], "mlx")
        self.assertEqual(take["file_ext"], "wav")

        audio_resp = self.client.get(take["audio_url"])
        self.assertEqual(audio_resp.status_code, 200)
        self.assertEqual(audio_resp.content[:4], b"RIFF")

    def test_planner_for_mlx_requires_planner_key_or_manual_mode(self) -> None:
        with self.assertRaises(ProviderError) as ctx:
            asyncio.run(
                plan_narration(
                    source_text="Hello world.",
                    narration_prompt="Expressive",
                    provider="mlx",
                    models=list(MLX_MODELS),
                    api_key="",
                    openrouter_api_key="",
                )
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("manual settings", ctx.exception.message)

    def test_planner_for_mlx_uses_openrouter_when_available(self) -> None:
        fake_payload = {
            "model": "mlx-community/fish-audio-drama-3-4bit",
            "voice": "default",
            "style_instructions": "Expressive drama narration.",
            "speed": 1.3,  # forced to 1.0 for MLX
            "response_format": "mp3",  # forced to wav for MLX
            "multi_speaker": True,  # forced False for MLX
            "speaker1_name": "Maya",
            "speaker1_voice": "Zephyr",
            "speaker2_name": "Alex",
            "speaker2_voice": "Charon",
            "pronunciation_rules": [],
            "adapted_script": "[sighs] Hello world.",
            "adaptation_steps": ["Added inline acting cue"],
            "rationale": "Fish Audio Drama 3 handles expressive cues locally.",
        }

        with patch(
            "tts_playground.planner._call_openrouter_planner",
            return_value=json.dumps(fake_payload),
        ):
            plan = asyncio.run(
                plan_narration(
                    source_text="Hello world.",
                    narration_prompt="Expressive drama",
                    provider="mlx",
                    models=list(MLX_MODELS),
                    openrouter_api_key="OR_KEY",
                )
            )
        self.assertEqual(plan.provider, "mlx")
        self.assertEqual(plan.model, "mlx-community/fish-audio-drama-3-4bit")
        self.assertEqual(plan.speed, 1.0)
        self.assertEqual(plan.response_format, "wav")
        self.assertTrue(plan.multi_speaker)

    def test_manual_plan_mlx_applies_starter_prompt_cues_and_two_host_mode(self) -> None:
        warm_resp = self.client.post(
            "/ui/manual-plan",
            data={
                "provider": "mlx",
                "source_text": "Hello listeners.",
                "narration_prompt": "Warm, conversational podcast host with relaxed pacing.",
            },
        )
        self.assertEqual(warm_resp.status_code, 200)
        self.assertIn("[warm] Hello listeners.", warm_resp.text)

        two_host_resp = self.client.post(
            "/ui/manual-plan",
            data={
                "provider": "mlx",
                "source_text": "Maya: Welcome!\nAlex: Thanks!",
                "narration_prompt": "Turn this into a lively two-speaker podcast conversation between Maya and Alex.",
            },
        )
        self.assertEqual(two_host_resp.status_code, 200)
        self.assertIn("Maya (&lt;|speaker:0|&gt;) &amp; Alex (&lt;|speaker:1|&gt;)", two_host_resp.text)
        self.assertIn('name="multi_speaker"', two_host_resp.text)


if __name__ == "__main__":
    unittest.main()
