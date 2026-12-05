"""Shared types for TTS providers."""

from __future__ import annotations

from dataclasses import dataclass, field


class ProviderError(Exception):
    """Raised when a TTS provider request fails or is misconfigured."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class SynthesisRequest:
    provider: str  # "google" | "openrouter"
    model: str
    text: str
    voice: str
    style_instructions: str = ""
    speed: float = 1.0
    response_format: str = "wav"
    multi_speaker: bool = False
    speaker1_name: str = "Maya"
    speaker1_voice: str = "Zephyr"
    speaker2_name: str = "Alex"
    speaker2_voice: str = "Charon"
    strip_gemini_tags: bool = True
    pronunciation_rules_raw: str = ""
    narration_prompt: str = ""
    rationale: str = ""
    adaptation_steps: list[str] = field(default_factory=list)


@dataclass
class SynthesisResult:
    audio_bytes: bytes
    media_type: str
    file_ext: str
    latency_ms: int
    effective_text: str
    applied_pronunciations: list[str] = field(default_factory=list)
    duration_seconds: float | None = None
    notes: str = ""
