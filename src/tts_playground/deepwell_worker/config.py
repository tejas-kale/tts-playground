"""Configuration loader and validated defaults for the Deepwell local worker."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

DEFAULT_FISH_MODEL_ID = "mlx-community/fish-audio-drama-3-4bit"
DEFAULT_ANNOTATOR_MODEL_ID = "gemini-2.5-flash"
DEFAULT_PROMPT_VERSION = "drama3-v1"
DEFAULT_CONFIG_PATH = Path("~/.config/deepwell-tts-worker/config.json").expanduser()

LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass(frozen=True)
class WorkerConfig:
    """Configuration for the isolated Deepwell Fish Audio Drama 3 worker.

    Defaults match the validated Fish Audio Drama 3 audiobook notebook settings.
    """

    host: str = "127.0.0.1"
    port: int = 8765
    fish_model_id: str = DEFAULT_FISH_MODEL_ID
    ref_audio_path: str | None = None
    ref_text: str | None = None
    tempo: float = 1.25
    chunk_pause_ms: int = 200
    paragraph_pause_ms: int = 400
    sentence_cue_enabled: bool = True
    sentence_cue: str = "[pause]"
    temperature: float | None = 0.7
    top_p: float | None = 0.7
    top_k: int | None = None
    seed: int | None = None
    output_codec: Literal["mp3", "m4a"] = "mp3"
    audio_bitrate_kbps: int = 128
    annotator_model_id: str = DEFAULT_ANNOTATOR_MODEL_ID
    annotator_prompt_version: str = DEFAULT_PROMPT_VERSION
    gemini_api_key: str | None = None
    annotation_enabled: bool = True
    max_retained_jobs: int = 8

    def __post_init__(self) -> None:
        if self.host not in LOOPBACK_HOSTS:
            raise ValueError(
                f"Worker must bind to loopback only ({sorted(LOOPBACK_HOSTS)}), got {self.host!r}."
            )
        if not (1 <= self.port <= 65535):
            raise ValueError(f"port must be in 1..65535, got {self.port}.")
        if self.tempo <= 0:
            raise ValueError(f"tempo must be positive, got {self.tempo}.")
        if self.chunk_pause_ms < 0:
            raise ValueError(f"chunk_pause_ms must be >= 0, got {self.chunk_pause_ms}.")
        if self.paragraph_pause_ms < 0:
            raise ValueError(f"paragraph_pause_ms must be >= 0, got {self.paragraph_pause_ms}.")
        if self.output_codec not in ("mp3", "m4a"):
            raise ValueError(f"output_codec must be 'mp3' or 'm4a', got {self.output_codec!r}.")
        if self.audio_bitrate_kbps <= 0:
            raise ValueError(f"audio_bitrate_kbps must be positive, got {self.audio_bitrate_kbps}.")
        if self.max_retained_jobs < 1:
            raise ValueError(f"max_retained_jobs must be >= 1, got {self.max_retained_jobs}.")

    def resolved_ref_audio_path(self) -> Path | None:
        if not self.ref_audio_path or not self.ref_audio_path.strip():
            return None
        return Path(self.ref_audio_path).expanduser()

    def reference_clip_status(self) -> dict[str, Any]:
        ref_path = self.resolved_ref_audio_path()
        audio_configured = ref_path is not None
        audio_available = bool(ref_path is not None and ref_path.is_file())
        transcript_configured = bool(self.ref_text and self.ref_text.strip())
        return {
            "configured": audio_configured,
            "available": audio_available,
            "transcript_configured": transcript_configured,
            "ready": audio_available and transcript_configured,
            "path": str(ref_path) if ref_path is not None else None,
        }

    def resolved_gemini_api_key(self) -> str:
        if self.gemini_api_key and self.gemini_api_key.strip():
            return self.gemini_api_key.strip()
        return (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()

    def fish_settings_snapshot(self) -> dict[str, Any]:
        """Non-secret snapshot of synthesis and post-processing settings for golden-set metadata."""
        return {
            "fish_model_id": self.fish_model_id,
            "ref_audio_path": str(self.resolved_ref_audio_path()) if self.resolved_ref_audio_path() else None,
            "ref_text_configured": bool(self.ref_text and self.ref_text.strip()),
            "tempo": self.tempo,
            "chunk_pause_ms": self.chunk_pause_ms,
            "paragraph_pause_ms": self.paragraph_pause_ms,
            "sentence_cue_enabled": self.sentence_cue_enabled,
            "sentence_cue": self.sentence_cue if self.sentence_cue_enabled else "",
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "seed": self.seed,
            "output_codec": self.output_codec,
            "audio_bitrate_kbps": self.audio_bitrate_kbps,
        }


def load_worker_config(path: Path | str | None = None) -> WorkerConfig:
    """Load worker configuration from a JSON file, overlaying onto validated defaults.

    If no path is passed, checks DEEPWELL_WORKER_CONFIG and then DEFAULT_CONFIG_PATH.
    If the file does not exist, returns default WorkerConfig.
    """
    if path is not None:
        config_path = Path(path).expanduser()
        if not config_path.exists():
            raise FileNotFoundError(f"Worker config file not found: {config_path}")
    else:
        env_path = (os.getenv("DEEPWELL_WORKER_CONFIG") or "").strip()
        config_path = Path(env_path).expanduser() if env_path else DEFAULT_CONFIG_PATH
        if not config_path.exists():
            return WorkerConfig()

    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Worker config JSON must be an object, got {type(raw).__name__}.")

    valid_fields = set(WorkerConfig.__dataclass_fields__.keys())
    unknown = sorted(set(raw.keys()) - valid_fields)
    if unknown:
        raise ValueError(f"Unknown worker config keys: {', '.join(unknown)}")

    return WorkerConfig(**raw)
