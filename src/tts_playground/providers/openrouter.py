"""OpenRouter Text-to-Speech provider (/api/v1/audio/speech + live model discovery)."""

from __future__ import annotations

import base64
import time

import httpx

from tts_playground.catalog import (
    ModelInfo,
    OPENAI_TTS_VOICES,
    OPENROUTER_FALLBACK_MODELS,
    VoiceInfo,
)
from tts_playground.providers.base import ProviderError, SynthesisRequest, SynthesisResult
from tts_playground.text_processing import (
    apply_pronunciation_lexicon,
    estimate_wav_duration_seconds,
    parse_pronunciation_rules,
    pcm_to_wav,
    strip_gemini_tags_for_openrouter,
)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def _parse_openrouter_model(item: dict) -> ModelInfo | None:
    model_id = str(item.get("id") or "").strip()
    if not model_id:
        return None
    name = str(item.get("name") or model_id)
    description = str(item.get("description") or "").strip()
    if len(description) > 180:
        description = description[:177].rstrip() + "…"

    raw_voices = item.get("supported_voices") or item.get("voices") or []
    voices: list[VoiceInfo] = []
    if isinstance(raw_voices, list):
        for v in raw_voices:
            if isinstance(v, str) and v.strip():
                vid = v.strip()
                voices.append(VoiceInfo(vid, vid.replace("_", " ").title(), "Voice"))
            elif isinstance(v, dict):
                vid = str(v.get("id") or v.get("name") or "").strip()
                if vid:
                    vname = str(v.get("name") or vid)
                    trait = str(v.get("style") or v.get("description") or "Voice")[:28]
                    voices.append(VoiceInfo(vid, vname, trait))
    if not voices:
        voices = list(OPENAI_TTS_VOICES if model_id.startswith("openai/") else (VoiceInfo("default", "Default", "Voice"),))

    supported_params = set(item.get("supported_parameters") or [])
    supports_instructions = (
        "instructions" in supported_params
        or "gpt-4o-mini-tts" in model_id
        or "eleven" in model_id
        or "gemini" in model_id
    )
    supports_speed = "speed" in supported_params or not supported_params

    return ModelInfo(
        id=model_id,
        name=name,
        provider="openrouter",
        description=description or "OpenRouter Text-to-Speech model.",
        supports_instructions=supports_instructions,
        supports_multi_speaker=False,
        supports_speed=supports_speed,
        default_format="mp3",
        formats=("mp3", "wav", "pcm"),
        voices=tuple(voices),
        pricing_note="OpenRouter · Live catalog",
    )


async def fetch_openrouter_tts_models(api_key: str = "") -> tuple[list[ModelInfo], bool]:
    """Fetch live speech-output models from OpenRouter; falls back to curated list on error.

    Returns (models, is_live).
    """
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    urls = (
        f"{OPENROUTER_BASE_URL}/audio/speech/models",
        f"{OPENROUTER_BASE_URL}/models?output_modalities=speech",
    )
    async with httpx.AsyncClient(timeout=12.0) as client:
        for url in urls:
            try:
                resp = await client.get(url, headers=headers)
                if resp.status_code != 200:
                    continue
                payload = resp.json()
                data = payload.get("data") if isinstance(payload, dict) else payload
                if not isinstance(data, list) or not data:
                    continue
                parsed = [m for item in data if isinstance(item, dict) and (m := _parse_openrouter_model(item))]
                if parsed:
                    parsed.sort(key=lambda m: m.name.lower())
                    return parsed, True
            except Exception:
                continue

    return list(OPENROUTER_FALLBACK_MODELS), False


async def synthesize_openrouter(req: SynthesisRequest, api_key: str) -> SynthesisResult:
    """Synthesize speech using OpenRouter's /api/v1/audio/speech endpoint."""
    if not api_key:
        raise ProviderError(
            "Missing OpenRouter API key. Add OPENROUTER_API_KEY in Settings or your .env file.",
            status_code=400,
        )

    rules = parse_pronunciation_rules(req.pronunciation_rules_raw)
    effective_text, applied = apply_pronunciation_lexicon(req.text, rules)
    if req.strip_gemini_tags:
        effective_text = strip_gemini_tags_for_openrouter(effective_text)

    requested_format = (req.response_format or "mp3").lower()
    if requested_format not in ("mp3", "wav", "pcm"):
        requested_format = "mp3"

    payload: dict[str, object] = {
        "model": req.model,
        "input": effective_text,
        "voice": req.voice or "coral",
        "response_format": requested_format,
    }
    if req.speed and abs(req.speed - 1.0) > 0.01:
        payload["speed"] = max(0.25, min(4.0, round(float(req.speed), 2)))
    if req.style_instructions and req.style_instructions.strip():
        payload["instructions"] = req.style_instructions.strip()

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8000",
        "X-Title": "TTS Playground",
    }

    started = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(
                f"{OPENROUTER_BASE_URL}/audio/speech",
                headers=headers,
                json=payload,
            )
    except httpx.HTTPError as exc:
        raise ProviderError(f"OpenRouter network error: {exc}", status_code=502) from exc

    latency_ms = int((time.perf_counter() - started) * 1000)

    if resp.status_code >= 400:
        detail = resp.text.strip()
        try:
            err_json = resp.json()
            if isinstance(err_json, dict):
                err_obj = err_json.get("error")
                if isinstance(err_obj, dict) and err_obj.get("message"):
                    detail = str(err_obj["message"])
                elif err_obj:
                    detail = str(err_obj)
        except Exception:
            pass
        raise ProviderError(
            f"OpenRouter returned HTTP {resp.status_code}: {detail[:300]}",
            status_code=resp.status_code if 400 <= resp.status_code < 500 else 502,
        )

    content_type = resp.headers.get("content-type", "").lower()
    raw_bytes = resp.content

    # Handle JSON envelope (e.g., if a model returns base64 audio)
    if "application/json" in content_type:
        try:
            body = resp.json()
            b64_audio = body.get("audio") or body.get("data")
            if isinstance(b64_audio, str):
                raw_bytes = base64.b64decode(b64_audio)
        except Exception as exc:
            raise ProviderError(f"Unexpected JSON audio response from OpenRouter: {exc}", status_code=502) from exc

    if not raw_bytes:
        raise ProviderError("OpenRouter returned an empty audio response.", status_code=502)

    if requested_format == "pcm" or "audio/pcm" in content_type or "audio/l16" in content_type:
        audio_bytes = pcm_to_wav(raw_bytes, sample_rate=24000)
        media_type = "audio/wav"
        file_ext = "wav"
        duration = estimate_wav_duration_seconds(audio_bytes)
    elif requested_format == "wav" or "wav" in content_type:
        audio_bytes = pcm_to_wav(raw_bytes, sample_rate=24000)
        media_type = "audio/wav"
        file_ext = "wav"
        duration = estimate_wav_duration_seconds(audio_bytes)
    else:
        audio_bytes = raw_bytes
        media_type = "audio/mpeg"
        file_ext = "mp3"
        duration = None

    return SynthesisResult(
        audio_bytes=audio_bytes,
        media_type=media_type,
        file_ext=file_ext,
        latency_ms=latency_ms,
        effective_text=effective_text,
        applied_pronunciations=applied,
        duration_seconds=duration,
        notes=f"format={requested_format}",
    )
