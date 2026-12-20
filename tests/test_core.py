"""Core unit tests for text processing, PCM-to-WAV conversion, and catalog integrity."""

from __future__ import annotations

import unittest

from tts_playground.catalog import GEMINI_VOICES, GOOGLE_MODELS, OPENROUTER_FALLBACK_MODELS, SCENARIO_PRESETS
from tts_playground.text_processing import (
    apply_pronunciation_lexicon,
    build_gemini_prompt,
    estimate_wav_duration_seconds,
    format_pronunciation_rules,
    parse_pronunciation_rules,
    pcm_to_wav,
    strip_gemini_tags_for_openrouter,
)


class TestTextProcessing(unittest.TestCase):
    def test_pronunciation_lexicon_parsing_and_substitution(self) -> None:
        raw = """
        # Comment line
        Kubernetes => Koo-ber-NET-eez
        SQL = S. Q. L.
        Poughkeepsie -> Puh-kip-see
        """
        rules = parse_pronunciation_rules(raw)
        self.assertEqual(len(rules), 3)

        text = "We deployed kubernetes on SQL in Poughkeepsie."
        out, applied = apply_pronunciation_lexicon(text, rules)
        self.assertEqual(out, "We deployed Koo-ber-NET-eez on S. Q. L. in Puh-kip-see.")
        self.assertEqual(len(applied), 3)

        formatted = format_pronunciation_rules(rules)
        self.assertIn("Kubernetes => Koo-ber-NET-eez", formatted)

    def test_whole_word_boundary_preserved(self) -> None:
        rules = parse_pronunciation_rules("read => red")
        out, applied = apply_pronunciation_lexicon("Already read it.", rules)
        self.assertEqual(out, "Already red it.")
        self.assertEqual(len(applied), 1)

    def test_gemini_prompt_builder(self) -> None:
        self.assertEqual(build_gemini_prompt("Hello.", ""), "Hello.")
        combined = build_gemini_prompt("Hello.", "Warm tone")
        self.assertIn("# DIRECTOR'S NOTES", combined)
        self.assertIn("Warm tone", combined)
        self.assertIn("#### TRANSCRIPT", combined)
        self.assertIn("Hello.", combined)

    def test_strip_gemini_tags_for_openrouter(self) -> None:
        text = "Wait <short pause> did you hear that? <soft laugh> Wild."
        cleaned = strip_gemini_tags_for_openrouter(text)
        self.assertEqual(cleaned, "Wait ... did you hear that? Wild.")

    def test_pcm_to_wav_and_duration(self) -> None:
        # 1 second of 24kHz 16-bit mono silence = 48,000 bytes
        pcm = b"\x00\x00" * 24000
        wav_bytes = pcm_to_wav(pcm, sample_rate=24000)
        self.assertEqual(wav_bytes[:4], b"RIFF")
        self.assertEqual(wav_bytes[8:12], b"WAVE")
        self.assertEqual(estimate_wav_duration_seconds(wav_bytes), 1.0)
        # Idempotent when already WAV
        self.assertEqual(pcm_to_wav(wav_bytes), wav_bytes)


class TestCatalogIntegrity(unittest.TestCase):
    def test_gemini_voices_count(self) -> None:
        self.assertEqual(len(GEMINI_VOICES), 30)
        ids = {v.id for v in GEMINI_VOICES}
        self.assertEqual(len(ids), 30)

    def test_presets_reference_valid_gemini_voices(self) -> None:
        valid_ids = {v.id for v in GEMINI_VOICES}
        for preset in SCENARIO_PRESETS:
            self.assertIn(preset.recommended_google_voice, valid_ids)
            if preset.multi_speaker:
                self.assertIn(preset.speaker1_voice, valid_ids)
                self.assertIn(preset.speaker2_voice, valid_ids)

    def test_models_non_empty(self) -> None:
        self.assertGreaterEqual(len(GOOGLE_MODELS), 4)
        self.assertGreaterEqual(len(OPENROUTER_FALLBACK_MODELS), 4)


class TestGoogleAIProvider(unittest.TestCase):
    def test_google_tts_uses_v1beta_api_version(self) -> None:
        """Gemini TTS speechConfig is only supported on v1beta, not v1 (google-genai 3.x default)."""
        from unittest.mock import patch

        from google.genai import _api_client

        from tts_playground.providers.base import ProviderError, SynthesisRequest
        from tts_playground.providers.google_ai import _synthesize_google_sync

        captured: dict[str, object] = {}

        def fake_request(self, http_method, path, request_dict, http_options=None):
            captured["api_version"] = self._http_options.api_version
            captured["path"] = path
            captured["body"] = request_dict
            raise RuntimeError("STOP_AFTER_CAPTURE")

        with patch.object(_api_client.BaseApiClient, "request", fake_request):
            with self.assertRaises(ProviderError):
                _synthesize_google_sync(
                    SynthesisRequest(
                        provider="google",
                        model="gemini-3.8-flash-tts",
                        text="Hello world",
                        voice="Kore",
                    ),
                    api_key="TEST_KEY",
                )

        self.assertEqual(captured.get("api_version"), "v1beta")
        gen_cfg = captured["body"]["generationConfig"]  # type: ignore[index]
        self.assertEqual(gen_cfg["responseModalities"], ["AUDIO"])
        self.assertIn("speechConfig", gen_cfg)

    def test_gemini_3_8_sends_style_in_speech_metadata_not_text(self) -> None:
        """Gemini 3.8 TTS reads text verbatim, so style must go in speechMetadata.style."""
        from unittest.mock import patch

        from google.genai import _api_client

        from tts_playground.providers.base import ProviderError, SynthesisRequest
        from tts_playground.providers.google_ai import _synthesize_google_sync

        captured: dict[str, object] = {}

        def fake_request(self, http_method, path, request_dict, http_options=None):
            captured["body"] = request_dict
            raise RuntimeError("STOP_AFTER_CAPTURE")

        with patch.object(_api_client.BaseApiClient, "request", fake_request):
            with self.assertRaises(ProviderError):
                _synthesize_google_sync(
                    SynthesisRequest(
                        provider="google",
                        model="gemini-3.8-flash-tts",
                        text="Hello world.",
                        voice="Kore",
                        style_instructions="Unhurried, warm audiobook narrator.",
                    ),
                    api_key="TEST_KEY",
                )

        parts = captured["body"]["contents"][0]["parts"]  # type: ignore[index]
        self.assertEqual(len(parts), 1)
        self.assertEqual(parts[0]["text"], "Hello world.")
        self.assertNotIn("DIRECTOR'S NOTES", parts[0]["text"])
        self.assertEqual(
            parts[0]["speechMetadata"]["style"],
            "Unhurried, warm audiobook narrator.",
        )

    def test_gemini_3_8_multi_speaker_uses_speech_metadata_speaker(self) -> None:
        from unittest.mock import patch

        from google.genai import _api_client

        from tts_playground.providers.base import ProviderError, SynthesisRequest
        from tts_playground.providers.google_ai import _synthesize_google_sync

        captured: dict[str, object] = {}

        def fake_request(self, http_method, path, request_dict, http_options=None):
            captured["body"] = request_dict
            raise RuntimeError("STOP_AFTER_CAPTURE")

        with patch.object(_api_client.BaseApiClient, "request", fake_request):
            with self.assertRaises(ProviderError):
                _synthesize_google_sync(
                    SynthesisRequest(
                        provider="google",
                        model="gemini-3.8-flash-tts",
                        text="Maya: Welcome back.\nAlex: Great to be here.",
                        voice="Zephyr",
                        multi_speaker=True,
                        speaker1_name="Maya",
                        speaker1_voice="Zephyr",
                        speaker2_name="Alex",
                        speaker2_voice="Charon",
                        style_instructions="Lively podcast banter.",
                    ),
                    api_key="TEST_KEY",
                )

        parts = captured["body"]["contents"][0]["parts"]  # type: ignore[index]
        self.assertEqual(len(parts), 2)
        self.assertEqual(parts[0]["text"], "Welcome back.")
        self.assertEqual(parts[0]["speechMetadata"]["speaker"], "Maya")
        self.assertEqual(parts[0]["speechMetadata"]["style"], "Lively podcast banter.")
        self.assertEqual(parts[1]["text"], "Great to be here.")
        self.assertEqual(parts[1]["speechMetadata"]["speaker"], "Alex")


if __name__ == "__main__":
    unittest.main()
