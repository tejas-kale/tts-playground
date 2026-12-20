"""Tests for chunked synthesis orchestration, chunk caching, retries, and /api/plan."""

from __future__ import annotations

import asyncio
import unittest
from unittest.mock import patch

from tts_playground.api import perform_synthesis
from tts_playground.providers.base import ProviderError, SynthesisRequest, SynthesisResult
from tts_playground.store import AppState
from tts_playground.text_processing import estimate_wav_duration_seconds, pcm_to_wav


def _make_wav_result(chunk_text: str, duration_sec: float = 0.5) -> SynthesisResult:
    samples = int(24000 * duration_sec)
    wav_bytes = pcm_to_wav(b"\x01\x00" * samples, sample_rate=24000)
    return SynthesisResult(
        audio_bytes=wav_bytes,
        media_type="audio/wav",
        file_ext="wav",
        latency_ms=42,
        effective_text=chunk_text,
        applied_pronunciations=[],
        duration_seconds=estimate_wav_duration_seconds(wav_bytes),
    )


class TestChunkedSynthesis(unittest.TestCase):
    def test_chunks_long_script_stitches_audio_and_caches_chunks(self) -> None:
        st = AppState()
        st.gemini_api_key = "TEST_KEY"

        p1 = " ".join(["alpha"] * 460) + "."
        p2 = " ".join(["beta"] * 460) + "."
        p3 = " ".join(["gamma"] * 460) + "."
        calls: list[str] = []

        async def fake_google(req: SynthesisRequest, api_key: str) -> SynthesisResult:
            calls.append(req.text)
            return _make_wav_result(req.text, duration_sec=0.5)

        req1 = SynthesisRequest(
            provider="google",
            model="gemini-3.8-flash-tts",
            text=f"{p1}\n\n{p2}",
            voice="Leda",
            style_instructions="Warm narration",
            narration_prompt="Warm podcast",
            rationale="Leda fits warm narration.",
            adaptation_steps=["Converted headings"],
        )

        with patch("tts_playground.api.synthesize_google", side_effect=fake_google):
            take1 = asyncio.run(perform_synthesis(req1, st))

        self.assertEqual(len(calls), 2)
        self.assertEqual(take1.chunk_count, 2)
        self.assertEqual(take1.narration_prompt, "Warm podcast")
        self.assertEqual(take1.rationale, "Leda fits warm narration.")
        self.assertEqual(take1.adaptation_steps, ["Converted headings"])
        # 0.5 + 0.18 + 0.5 = 1.18s
        self.assertAlmostEqual(take1.duration_seconds or 0.0, 1.18, places=2)

        # Second call reuses p1 from cache and only synthesizes p3!
        calls.clear()
        req2 = SynthesisRequest(
            provider="google",
            model="gemini-3.8-flash-tts",
            text=f"{p1}\n\n{p3}",
            voice="Leda",
            style_instructions="Warm narration",
        )
        with patch("tts_playground.api.synthesize_google", side_effect=fake_google):
            take2 = asyncio.run(perform_synthesis(req2, st))

        self.assertEqual(len(calls), 1)
        self.assertIn("gamma", calls[0])
        self.assertEqual(take2.chunk_count, 2)

    def test_retries_transient_502_and_succeeds(self) -> None:
        st = AppState()
        st.gemini_api_key = "TEST_KEY"
        attempts = 0

        async def flaky_google(req: SynthesisRequest, api_key: str) -> SynthesisResult:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise ProviderError("Temporary 502", status_code=502)
            return _make_wav_result(req.text, duration_sec=0.5)

        req = SynthesisRequest(
            provider="google",
            model="gemini-3.8-flash-tts",
            text="Hello retry test.",
            voice="Kore",
        )
        with (
            patch("tts_playground.api.synthesize_google", side_effect=flaky_google),
            patch("tts_playground.api.RETRY_DELAYS_SECONDS", (0.0, 0.0)),
        ):
            take = asyncio.run(perform_synthesis(req, st))

        self.assertEqual(attempts, 2)
        self.assertEqual(take.chunk_count, 1)

    def test_does_not_retry_400_error(self) -> None:
        st = AppState()
        st.gemini_api_key = "TEST_KEY"
        attempts = 0

        async def bad_request(req: SynthesisRequest, api_key: str) -> SynthesisResult:
            nonlocal attempts
            attempts += 1
            raise ProviderError("Bad request", status_code=400)

        req = SynthesisRequest(
            provider="google",
            model="gemini-3.8-flash-tts",
            text="Hello 400 test.",
            voice="Kore",
        )
        with (
            patch("tts_playground.api.synthesize_google", side_effect=bad_request),
            patch("tts_playground.api.RETRY_DELAYS_SECONDS", (0.0, 0.0)),
        ):
            with self.assertRaises(ProviderError) as ctx:
                asyncio.run(perform_synthesis(req, st))

        self.assertEqual(attempts, 1)
        self.assertEqual(ctx.exception.status_code, 400)

    def test_wpm_guard_retries_outlier_chunk_and_keeps_closest(self) -> None:
        st = AppState()
        st.gemini_api_key = "TEST_KEY"

        # Three 460-word chunks -> 3 Google chunks.
        # Chunks 1 & 2 take 2.0s each (same baseline WPM).
        # Chunk 3 first comes back way too fast (1.0s = 2x WPM), then retry returns 2.05s (within 15%).
        p1 = " ".join(["one"] * 460) + "."
        p2 = " ".join(["two"] * 460) + "."
        p3 = " ".join(["three"] * 460) + "."

        durations = [2.0, 2.0, 1.0, 2.05]
        call_count = 0

        async def variable_pace_google(req: SynthesisRequest, api_key: str) -> SynthesisResult:
            nonlocal call_count
            dur = durations[call_count]
            call_count += 1
            return _make_wav_result(req.text, duration_sec=dur)

        req = SynthesisRequest(
            provider="google",
            model="gemini-3.8-flash-tts",
            text=f"{p1}\n\n{p2}\n\n{p3}",
            voice="Leda",
        )
        with patch("tts_playground.api.synthesize_google", side_effect=variable_pace_google):
            take = asyncio.run(perform_synthesis(req, st))

        self.assertEqual(call_count, 4)
        self.assertEqual(take.chunk_count, 3)
        self.assertIn("wpm_retries=1", take.notes)
        # 2.0 + 0.18 + 2.0 + 0.18 + 2.05 = 6.41s
        self.assertAlmostEqual(take.duration_seconds or 0.0, 6.41, places=2)


if __name__ == "__main__":
    unittest.main()
