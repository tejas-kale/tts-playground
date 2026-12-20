"""TTS provider clients."""

from tts_playground.providers.base import ProviderError, SynthesisRequest, SynthesisResult
from tts_playground.providers.google_ai import synthesize_google
from tts_playground.providers.mlx_local import is_mlx_available, synthesize_mlx
from tts_playground.providers.openrouter import (
    fetch_openrouter_tts_models,
    synthesize_openrouter,
)

__all__ = [
    "ProviderError",
    "SynthesisRequest",
    "SynthesisResult",
    "fetch_openrouter_tts_models",
    "is_mlx_available",
    "synthesize_google",
    "synthesize_mlx",
    "synthesize_openrouter",
]
