"""Local Apple Silicon MLX Text-to-Speech provider (powered by mlx-audio)."""

from __future__ import annotations

import array
import asyncio
import importlib.util
import inspect
import re
import threading
import time
from typing import Any

from tts_playground.providers.base import ProviderError, SynthesisRequest, SynthesisResult
from tts_playground.text_processing import (
    apply_pronunciation_lexicon,
    estimate_wav_duration_seconds,
    parse_pronunciation_rules,
    pcm_to_wav,
)

DEFAULT_MLX_SAMPLE_RATE = 44100

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, Any] = {}


def is_mlx_available() -> bool:
    """Return True if the mlx_audio package is importable in the current environment."""
    return importlib.util.find_spec("mlx_audio") is not None


def _load_mlx_model(model_id: str) -> Any:
    cached = _MODEL_CACHE.get(model_id)
    if cached is not None:
        return cached

    try:
        from mlx_audio.tts import utils as tts_utils
    except ImportError as exc:
        raise ProviderError(
            "mlx-audio is not installed in this environment. Install it with: "
            "`uv pip install 'mlx-audio>=0.6.2'` and restart tts-playground.",
            status_code=400,
        ) from exc

    loader = getattr(tts_utils, "load_model", None) or getattr(tts_utils, "load", None)
    if loader is None:
        raise ProviderError(
            "Installed mlx-audio package does not expose load_model or load in mlx_audio.tts.utils.",
            status_code=500,
        )

    try:
        model = loader(model_id)
    except Exception as exc:
        raise ProviderError(
            f"Failed to load MLX model '{model_id}': {exc}",
            status_code=502,
        ) from exc

    _MODEL_CACHE[model_id] = model
    return model


def _to_flat_floats(audio_chunk: Any) -> list[float]:
    """Convert an mx.array, numpy ndarray, or Python sequence into a flat list of floats."""
    if hasattr(audio_chunk, "tolist"):
        raw = audio_chunk.tolist()
    else:
        raw = list(audio_chunk)

    flat: list[float] = []

    def _extend(item: Any) -> None:
        if isinstance(item, (list, tuple)):
            for sub in item:
                _extend(sub)
        else:
            flat.append(float(item))

    _extend(raw)
    return flat


def _floats_to_pcm16(samples: list[float]) -> bytes:
    """Convert mono float samples in [-1.0, 1.0] to little-endian 16-bit signed PCM."""
    pcm = array.array("h")
    for s in samples:
        if s > 1.0:
            s = 1.0
        elif s < -1.0:
            s = -1.0
        pcm.append(int(round(s * 32767.0)))
    if array.array("h").itemsize != 2:
        raise ProviderError("Unsupported platform int16 size.", status_code=500)
    # Ensure little-endian byte order for WAV
    import sys

    if sys.byteorder != "little":
        pcm.byteswap()
    return pcm.tobytes()


_SPEAKER_TAG_RE = re.compile(r"<\|speaker:[0-9]+\|>")


def format_mlx_dialogue(text: str, speaker1_name: str, speaker2_name: str) -> str:
    """Convert 'Speaker1: ...' / 'Speaker2: ...' lines into Fish Drama 3 <|speaker:N|> tags.

    If <|speaker:N|> tags are already present in the text, returns it unchanged.
    """
    cleaned = (text or "").strip()
    if not cleaned or _SPEAKER_TAG_RE.search(cleaned):
        return cleaned

    s1 = (speaker1_name or "Maya").strip() or "Maya"
    s2 = (speaker2_name or "Alex").strip() or "Alex"
    line_re = re.compile(
        rf"^\s*({re.escape(s1)}|{re.escape(s2)})\s*:\s*(.*)$",
        re.IGNORECASE,
    )

    turns: list[tuple[int, str]] = []
    current_id = 0
    current_lines: list[str] = []

    def _flush() -> None:
        utterance = " ".join(current_lines).strip()
        if utterance:
            turns.append((current_id, utterance))

    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = line_re.match(line)
        if match:
            _flush()
            matched_name = match.group(1)
            current_id = 0 if matched_name.lower() == s1.lower() else 1
            rest = match.group(2).strip()
            current_lines = [rest] if rest else []
        else:
            current_lines.append(line)
    _flush()

    if not turns:
        return cleaned
    return "\n".join(f"<|speaker:{sid}|> {utterance}" for sid, utterance in turns)


def _generate_kwargs(model: Any, text: str) -> dict[str, Any]:
    """Build kwargs accepted by model.generate.

    Leaves Drama 3's own sampling defaults (temperature=1.0, top_p=0.9, top_k=None)
    untouched because capping top_k on the main token can cause mid-take silence.
    """
    candidates: dict[str, Any] = {"text": text}
    try:
        sig = inspect.signature(model.generate)
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return candidates
        return {k: v for k, v in candidates.items() if k in params}
    except (TypeError, ValueError):
        return candidates


def _synthesize_mlx_sync(req: SynthesisRequest) -> SynthesisResult:
    rules = parse_pronunciation_rules(req.pronunciation_rules_raw)
    effective_text, applied = apply_pronunciation_lexicon(req.text, rules)
    effective_text = effective_text.strip()
    if not effective_text:
        raise ProviderError("Please enter some text to synthesize.", status_code=400)

    if req.multi_speaker:
        effective_text = format_mlx_dialogue(
            effective_text,
            req.speaker1_name,
            req.speaker2_name,
        )

    started = time.perf_counter()
    with _MODEL_LOCK:
        model = _load_mlx_model(req.model)
        kwargs = _generate_kwargs(model, effective_text)
        try:
            output = model.generate(**kwargs)
            results = list(output) if hasattr(output, "__iter__") and not hasattr(output, "audio") else [output]
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"MLX synthesis error ({req.model}): {exc}", status_code=502) from exc

    all_samples: list[float] = []
    sample_rate = int(getattr(model, "sample_rate", DEFAULT_MLX_SAMPLE_RATE) or DEFAULT_MLX_SAMPLE_RATE)
    for item in results:
        chunk_audio = getattr(item, "audio", None)
        if chunk_audio is None:
            continue
        item_sr = getattr(item, "sample_rate", None)
        if isinstance(item_sr, int) and item_sr > 0:
            sample_rate = item_sr
        all_samples.extend(_to_flat_floats(chunk_audio))

    if not all_samples:
        raise ProviderError(
            f"MLX model '{req.model}' returned no audio samples.",
            status_code=502,
        )

    pcm_bytes = _floats_to_pcm16(all_samples)
    wav_bytes = pcm_to_wav(pcm_bytes, sample_rate=sample_rate)
    duration = estimate_wav_duration_seconds(wav_bytes)
    latency_ms = int((time.perf_counter() - started) * 1000)

    return SynthesisResult(
        audio_bytes=wav_bytes,
        media_type="audio/wav",
        file_ext="wav",
        latency_ms=latency_ms,
        effective_text=effective_text,
        applied_pronunciations=applied,
        duration_seconds=duration,
        notes=f"mlx_local sr={sample_rate}",
    )


async def synthesize_mlx(req: SynthesisRequest) -> SynthesisResult:
    """Run local MLX synthesis off the event loop."""
    return await asyncio.to_thread(_synthesize_mlx_sync, req)
