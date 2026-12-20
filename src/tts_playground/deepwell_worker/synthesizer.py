"""Lazy MLX Fish Audio Drama 3 synthesis runner with GPU cache cleanup."""

from __future__ import annotations

import importlib.util
import inspect
import sys
import time
from collections.abc import Callable
from typing import Any

from tts_playground.deepwell_worker.audio import floats_to_wav_bytes, inject_sentence_cue
from tts_playground.deepwell_worker.config import WorkerConfig

DEFAULT_MLX_SAMPLE_RATE = 44100


def is_mlx_available() -> bool:
    """Return True if mlx_audio is importable in the current environment."""
    return importlib.util.find_spec("mlx_audio") is not None


def default_model_loader(model_id: str) -> Any:
    """Lazily import mlx_audio and load the requested MLX model."""
    try:
        from mlx_audio.tts import utils as tts_utils
    except ImportError as exc:
        raise RuntimeError(
            "mlx-audio is not installed in this environment. Install it on Apple Silicon "
            "before running local Fish Audio Drama 3 synthesis."
        ) from exc

    loader = getattr(tts_utils, "load_model", None) or getattr(tts_utils, "load", None)
    if loader is None:
        raise RuntimeError(
            "Installed mlx-audio package does not expose load_model or load in mlx_audio.tts.utils."
        )
    return loader(model_id)


def clear_mlx_cache() -> None:
    """Clear MLX GPU cache between paragraphs and jobs if mlx.core is loaded."""
    mx = sys.modules.get("mlx.core")
    if mx is None:
        return

    clear_fn = getattr(mx, "clear_cache", None)
    if callable(clear_fn):
        clear_fn()
        return

    metal = getattr(mx, "metal", None)
    metal_clear = getattr(metal, "clear_cache", None) if metal is not None else None
    if callable(metal_clear):
        metal_clear()


def _seed_mlx(seed: int | None) -> None:
    if seed is None:
        return
    mx = sys.modules.get("mlx.core")
    if mx is None:
        return
    random_mod = getattr(mx, "random", None)
    seed_fn = getattr(random_mod, "seed", None) if random_mod is not None else None
    if callable(seed_fn):
        seed_fn(seed)


def _to_flat_floats(audio_chunk: Any) -> list[float]:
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


def _build_generate_kwargs(model: Any, text: str, config: WorkerConfig) -> dict[str, Any]:
    """Build kwargs for model.generate, preserving Drama 3 native defaults when None."""
    candidates: dict[str, Any] = {"text": text}

    ref_path = config.resolved_ref_audio_path()
    if ref_path is not None:
        candidates["ref_audio"] = str(ref_path)
    if config.ref_text and config.ref_text.strip():
        candidates["ref_text"] = config.ref_text.strip()
    if config.temperature is not None:
        candidates["temperature"] = config.temperature
    if config.top_p is not None:
        candidates["top_p"] = config.top_p
    if config.top_k is not None:
        candidates["top_k"] = config.top_k

    try:
        sig = inspect.signature(model.generate)
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return candidates
        return {k: v for k, v in candidates.items() if k in params}
    except (TypeError, ValueError):
        return candidates


class FishDramaSynthesizer:
    """Single-narrator Fish Audio Drama 3 runner with model caching and cache cleanup."""

    def __init__(
        self,
        *,
        model_loader: Callable[[str], Any] | None = None,
        cache_clear_fn: Callable[[], None] | None = None,
    ) -> None:
        self._model_loader = model_loader or default_model_loader
        self._cache_clear_fn = cache_clear_fn or clear_mlx_cache
        self._model_cache: dict[str, Any] = {}

    def _get_model(self, model_id: str) -> Any:
        cached = self._model_cache.get(model_id)
        if cached is not None:
            return cached
        print(f"[deepwell-worker] Loading model {model_id}...", flush=True)
        started = time.monotonic()
        model = self._model_loader(model_id)
        elapsed = time.monotonic() - started
        print(f"[deepwell-worker] Loaded model {model_id} in {elapsed:.2f}s", flush=True)
        self._model_cache[model_id] = model
        return model

    def clear_cache(self) -> None:
        self._cache_clear_fn()

    def synthesize_paragraph(self, paragraph: str, config: WorkerConfig) -> list[bytes]:
        """Render one paragraph into a list of WAV chunks (one per model chunk)."""
        prompt = (
            inject_sentence_cue(paragraph, config.sentence_cue)
            if config.sentence_cue_enabled
            else paragraph
        )
        model = self._get_model(config.fish_model_id)
        _seed_mlx(config.seed)
        kwargs = _build_generate_kwargs(model, prompt, config)
        sample_rate = int(
            getattr(model, "sample_rate", DEFAULT_MLX_SAMPLE_RATE) or DEFAULT_MLX_SAMPLE_RATE
        )

        chunk_wavs: list[bytes] = []
        try:
            output = model.generate(**kwargs)
            results = (
                list(output)
                if hasattr(output, "__iter__") and not hasattr(output, "audio")
                else [output]
            )
            for item in results:
                chunk_audio = getattr(item, "audio", None)
                if chunk_audio is None:
                    continue
                samples = _to_flat_floats(chunk_audio)
                if not samples:
                    continue
                item_sr = getattr(item, "sample_rate", None)
                sr = item_sr if isinstance(item_sr, int) and item_sr > 0 else sample_rate
                chunk_wavs.append(floats_to_wav_bytes(samples, sample_rate=sr))
        finally:
            self._cache_clear_fn()

        if not chunk_wavs:
            raise RuntimeError(
                f"MLX model '{config.fish_model_id}' returned no audio samples for paragraph."
            )
        return chunk_wavs
