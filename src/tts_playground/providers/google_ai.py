"""Google AI Studio (Gemini API) Text-to-Speech provider."""

from __future__ import annotations

import asyncio
import base64
import time

from tts_playground.providers.base import ProviderError, SynthesisRequest, SynthesisResult
from tts_playground.text_processing import (
    apply_pronunciation_lexicon,
    build_gemini_prompt,
    estimate_wav_duration_seconds,
    parse_pronunciation_rules,
    pcm_to_wav,
)


def _extract_audio_bytes(response: object) -> tuple[bytes | None, str]:
    """Extract inline audio bytes and mime_type from a google-genai response."""
    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            inline_data = getattr(part, "inline_data", None)
            if inline_data and getattr(inline_data, "data", None):
                data = inline_data.data
                if isinstance(data, str):
                    data = base64.b64decode(data)
                mime_type = getattr(inline_data, "mime_type", "") or ""
                return bytes(data), mime_type
    return None, ""


def _synthesize_google_sync(req: SynthesisRequest, api_key: str) -> SynthesisResult:
    if not api_key:
        raise ProviderError(
            "Missing Google AI Studio API key. Add GEMINI_API_KEY in Settings or your .env file.",
            status_code=400,
        )

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise ProviderError(
            "google-genai package is not installed. Run `uv sync` to install dependencies.",
            status_code=500,
        ) from exc

    rules = parse_pronunciation_rules(req.pronunciation_rules_raw)
    effective_text, applied = apply_pronunciation_lexicon(req.text, rules)
    prompt = build_gemini_prompt(effective_text, req.style_instructions)

    if req.multi_speaker:
        speech_config = types.SpeechConfig(
            multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
                speaker_voice_configs=[
                    types.SpeakerVoiceConfig(
                        speaker=req.speaker1_name.strip() or "Speaker 1",
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name=req.speaker1_voice or "Zephyr"
                            )
                        ),
                    ),
                    types.SpeakerVoiceConfig(
                        speaker=req.speaker2_name.strip() or "Speaker 2",
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name=req.speaker2_voice or "Charon"
                            )
                        ),
                    ),
                ]
            )
        )
    else:
        speech_config = types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                    voice_name=req.voice or "Kore"
                )
            )
        )

    # Gemini TTS speechConfig lives on v1beta; google-genai 3.x defaults to v1.
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    started = time.perf_counter()
    try:
        response = client.models.generate_content(
            model=req.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=speech_config,
            ),
        )
    except Exception as exc:
        raw_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        status_code = raw_code if isinstance(raw_code, int) and 400 <= raw_code < 600 else 502
        raise ProviderError(f"Google AI Studio error: {exc}", status_code=status_code) from exc

    latency_ms = int((time.perf_counter() - started) * 1000)
    raw_audio, mime_type = _extract_audio_bytes(response)
    if not raw_audio:
        raise ProviderError(
            "Google AI Studio returned no audio data. Check that the selected model supports audio output.",
            status_code=502,
        )

    # Gemini TTS outputs raw 24 kHz 16-bit mono PCM unless already WAV/MP3
    if "mpeg" in mime_type or "mp3" in mime_type:
        audio_bytes = raw_audio
        media_type = "audio/mpeg"
        file_ext = "mp3"
        duration = None
    else:
        sample_rate = 24000
        if "rate=" in mime_type:
            try:
                sample_rate = int(mime_type.split("rate=")[1].split(";")[0].strip())
            except ValueError:
                sample_rate = 24000
        audio_bytes = pcm_to_wav(raw_audio, sample_rate=sample_rate)
        media_type = "audio/wav"
        file_ext = "wav"
        duration = estimate_wav_duration_seconds(audio_bytes)

    return SynthesisResult(
        audio_bytes=audio_bytes,
        media_type=media_type,
        file_ext=file_ext,
        latency_ms=latency_ms,
        effective_text=effective_text,
        applied_pronunciations=applied,
        duration_seconds=duration,
        notes=f"mime={mime_type or 'audio/L16;rate=24000'}",
    )


async def synthesize_google(req: SynthesisRequest, api_key: str) -> SynthesisResult:
    """Run Google AI Studio synthesis off the event loop."""
    return await asyncio.to_thread(_synthesize_google_sync, req, api_key)
