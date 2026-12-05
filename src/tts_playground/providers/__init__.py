"""TTS provider clients."""

from tts_playground.providers.base import ProviderError, SynthesisRequest, SynthesisResult
from tts_playground.providers.google_ai import synthesize_google
from tts_playground.providers.openrouter import (
    fetch_openrouter_tts_models,
    synthesize_openrouter,
)

__all__ = [
    "ProviderError",
    "SynthesisRequest",
    "SynthesisResult",
    "fetch_openrouter_tts_models",
    "synthesize_google",
    "synthesize_openrouter",
]
