"""Application state: API key management, cached model catalogs, and audio take history."""

from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from tts_playground.catalog import (
    GOOGLE_MODELS,
    MLX_MODELS,
    ModelInfo,
    OPENROUTER_FALLBACK_MODELS,
)
from tts_playground.providers.base import SynthesisResult
from tts_playground.providers.mlx_local import is_mlx_available
from tts_playground.providers.openrouter import fetch_openrouter_tts_models


def mask_key(key: str) -> str:
    """Return a safe masked preview of an API key."""
    cleaned = (key or "").strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 6:
        return "•" * len(cleaned)
    return f"{cleaned[:3]}•••{cleaned[-4:]}"


@dataclass
class Take:
    id: str
    created_at: float
    provider: str
    model: str
    voice: str
    text: str
    effective_text: str
    style_instructions: str
    speed: float
    multi_speaker: bool
    speaker_summary: str
    audio_bytes: bytes
    media_type: str
    file_ext: str
    latency_ms: int
    duration_seconds: float | None = None
    applied_pronunciations: list[str] = field(default_factory=list)
    notes: str = ""
    narration_prompt: str = ""
    rationale: str = ""
    adaptation_steps: list[str] = field(default_factory=list)
    chunk_count: int = 1

    @property
    def size_kb(self) -> float:
        return round(len(self.audio_bytes) / 1024, 1)

    def to_summary(self) -> dict[str, object]:
        return {
            "id": self.id,
            "created_at": self.created_at,
            "provider": self.provider,
            "model": self.model,
            "voice": self.voice,
            "text": self.text,
            "effective_text": self.effective_text,
            "style_instructions": self.style_instructions,
            "speed": self.speed,
            "multi_speaker": self.multi_speaker,
            "speaker_summary": self.speaker_summary,
            "media_type": self.media_type,
            "file_ext": self.file_ext,
            "latency_ms": self.latency_ms,
            "duration_seconds": self.duration_seconds,
            "size_kb": self.size_kb,
            "applied_pronunciations": self.applied_pronunciations,
            "narration_prompt": self.narration_prompt,
            "rationale": self.rationale,
            "adaptation_steps": self.adaptation_steps,
            "chunk_count": self.chunk_count,
            "audio_url": f"/api/takes/{self.id}/audio",
            "download_url": f"/api/takes/{self.id}/audio?download=1",
        }


class AppState:
    """In-process state for API keys, discovered models, and generated audio takes."""

    def __init__(self, env_path: Path | None = None, max_takes: int = 40) -> None:
        self.env_path = env_path or (Path.cwd() / ".env")
        load_dotenv(self.env_path, override=False)

        self.gemini_api_key: str = (
            os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        ).strip()
        self.openrouter_api_key: str = (os.getenv("OPENROUTER_API_KEY") or "").strip()

        self.openrouter_models: list[ModelInfo] = list(OPENROUTER_FALLBACK_MODELS)
        self.openrouter_live: bool = False

        self.max_takes = max_takes
        self._takes: list[Take] = []
        self._takes_by_id: dict[str, Take] = {}
        self._max_cached_chunks = 200
        self._chunk_cache: dict[str, SynthesisResult] = {}

    def key_status(self) -> dict[str, object]:
        return {
            "google_configured": bool(self.gemini_api_key),
            "google_hint": mask_key(self.gemini_api_key),
            "openrouter_configured": bool(self.openrouter_api_key),
            "openrouter_hint": mask_key(self.openrouter_api_key),
            "mlx_available": is_mlx_available(),
        }

    def update_keys(
        self,
        *,
        gemini_api_key: str | None = None,
        openrouter_api_key: str | None = None,
        clear_gemini: bool = False,
        clear_openrouter: bool = False,
        persist_env: bool = False,
    ) -> None:
        if clear_gemini:
            self.gemini_api_key = ""
        elif gemini_api_key is not None and gemini_api_key.strip():
            self.gemini_api_key = gemini_api_key.strip()

        if clear_openrouter:
            self.openrouter_api_key = ""
        elif openrouter_api_key is not None and openrouter_api_key.strip():
            self.openrouter_api_key = openrouter_api_key.strip()

        if persist_env:
            self._write_env_file()

    def _write_env_file(self) -> None:
        existing_lines: list[str] = []
        if self.env_path.exists():
            existing_lines = self.env_path.read_text(encoding="utf-8").splitlines()

        updates = {
            "GEMINI_API_KEY": self.gemini_api_key.replace("\r", "").replace("\n", ""),
            "OPENROUTER_API_KEY": self.openrouter_api_key.replace("\r", "").replace("\n", ""),
        }
        seen: set[str] = set()
        new_lines: list[str] = []
        for line in existing_lines:
            stripped = line.strip()
            if "=" in stripped and not stripped.startswith("#"):
                k = stripped.split("=", 1)[0].strip()
                if k in updates:
                    new_lines.append(f"{k}={updates[k]}")
                    seen.add(k)
                    continue
            new_lines.append(line)

        for k, v in updates.items():
            if k not in seen:
                new_lines.append(f"{k}={v}")

        self.env_path.write_text("\n".join(new_lines).rstrip() + "\n", encoding="utf-8")
        try:
            os.chmod(self.env_path, 0o600)
        except OSError:
            pass

    def get_models(self, provider: str) -> list[ModelInfo]:
        if provider == "google":
            return list(GOOGLE_MODELS)
        if provider == "mlx":
            return list(MLX_MODELS)
        return list(self.openrouter_models)

    def get_model(self, provider: str, model_id: str) -> ModelInfo | None:
        for m in self.get_models(provider):
            if m.id == model_id:
                return m
        return None

    async def refresh_openrouter_models(self) -> tuple[list[ModelInfo], bool]:
        models, is_live = await fetch_openrouter_tts_models(self.openrouter_api_key)
        self.openrouter_models = models
        self.openrouter_live = is_live
        return models, is_live

    def add_take(
        self,
        *,
        provider: str,
        model: str,
        voice: str,
        text: str,
        effective_text: str,
        style_instructions: str,
        speed: float,
        multi_speaker: bool,
        speaker_summary: str,
        audio_bytes: bytes,
        media_type: str,
        file_ext: str,
        latency_ms: int,
        duration_seconds: float | None,
        applied_pronunciations: list[str],
        notes: str = "",
        narration_prompt: str = "",
        rationale: str = "",
        adaptation_steps: list[str] | None = None,
        chunk_count: int = 1,
    ) -> Take:
        take = Take(
            id=uuid.uuid4().hex[:10],
            created_at=time.time(),
            provider=provider,
            model=model,
            voice=voice,
            text=text,
            effective_text=effective_text,
            style_instructions=style_instructions,
            speed=speed,
            multi_speaker=multi_speaker,
            speaker_summary=speaker_summary,
            audio_bytes=audio_bytes,
            media_type=media_type,
            file_ext=file_ext,
            latency_ms=latency_ms,
            duration_seconds=duration_seconds,
            applied_pronunciations=applied_pronunciations,
            notes=notes,
            narration_prompt=narration_prompt,
            rationale=rationale,
            adaptation_steps=list(adaptation_steps or []),
            chunk_count=chunk_count,
        )
        self._takes.insert(0, take)
        self._takes_by_id[take.id] = take
        while len(self._takes) > self.max_takes:
            removed = self._takes.pop()
            self._takes_by_id.pop(removed.id, None)
        return take

    def list_takes(self) -> list[Take]:
        return list(self._takes)

    def get_take(self, take_id: str) -> Take | None:
        return self._takes_by_id.get(take_id)

    def delete_take(self, take_id: str) -> bool:
        take = self._takes_by_id.pop(take_id, None)
        if not take:
            return False
        self._takes = [t for t in self._takes if t.id != take_id]
        return True

    def clear_takes(self) -> None:
        self._takes.clear()
        self._takes_by_id.clear()

    def get_cached_chunk(self, key: str) -> SynthesisResult | None:
        return self._chunk_cache.get(key)

    def put_cached_chunk(self, key: str, result: SynthesisResult) -> None:
        if key in self._chunk_cache:
            del self._chunk_cache[key]
        self._chunk_cache[key] = result
        while len(self._chunk_cache) > self._max_cached_chunks:
            oldest_key = next(iter(self._chunk_cache))
            del self._chunk_cache[oldest_key]


state = AppState()
