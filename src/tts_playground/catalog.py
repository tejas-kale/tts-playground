"""Curated catalogs of TTS models, voices, scenario presets, vocal cues, and Voice Craft guide data."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class VoiceInfo:
    id: str
    name: str
    trait: str
    gender: str = ""
    description: str = ""


@dataclass(frozen=True)
class ModelInfo:
    id: str
    name: str
    provider: str  # "google" | "openrouter"
    description: str
    supports_instructions: bool = True
    supports_multi_speaker: bool = False
    supports_speed: bool = False
    default_format: str = "wav"
    formats: tuple[str, ...] = ("wav",)
    voices: tuple[VoiceInfo, ...] = ()
    pricing_note: str = ""


@dataclass(frozen=True)
class ScenarioPreset:
    id: str
    title: str
    category: str
    description: str
    script: str
    style_instructions: str
    recommended_google_voice: str
    recommended_openrouter_voice: str
    multi_speaker: bool = False
    speaker1_name: str = "Maya"
    speaker1_voice: str = "Zephyr"
    speaker2_name: str = "Alex"
    speaker2_voice: str = "Charon"
    pronunciation_rules: tuple[tuple[str, str], ...] = ()
    tip: str = ""


@dataclass(frozen=True)
class VocalCue:
    tag: str
    label: str
    description: str
    provider_hint: str  # "gemini" | "universal"


# All 30 official Gemini TTS prebuilt voices with descriptors
GEMINI_VOICES: tuple[VoiceInfo, ...] = (
    VoiceInfo("Zephyr", "Zephyr", "Bright", "Female", "Bright, crisp, and engaging"),
    VoiceInfo("Puck", "Puck", "Upbeat", "Male", "Upbeat, lively, and energetic"),
    VoiceInfo("Charon", "Charon", "Informative", "Male", "Calm, measured, and informative"),
    VoiceInfo("Kore", "Kore", "Firm", "Female", "Strong, confident, and authoritative"),
    VoiceInfo("Fenrir", "Fenrir", "Excitable", "Male", "Passionate, dynamic, and expressive"),
    VoiceInfo("Leda", "Leda", "Youthful", "Female", "Youthful, warm, and conversational"),
    VoiceInfo("Orus", "Orus", "Firm", "Male", "Grounded, steady, and decisive"),
    VoiceInfo("Aoede", "Aoede", "Breezy", "Female", "Breezy, natural, and light"),
    VoiceInfo("Callirrhoe", "Callirrhoe", "Easy-going", "Female", "Relaxed, friendly, and unhurried"),
    VoiceInfo("Autonoe", "Autonoe", "Bright", "Female", "Clear, articulate, and bright"),
    VoiceInfo("Enceladus", "Enceladus", "Breathy", "Male", "Soft, breathy, and intimate"),
    VoiceInfo("Iapetus", "Iapetus", "Clear", "Male", "Clean, neutral, and broadcast-ready"),
    VoiceInfo("Umbriel", "Umbriel", "Easy-going", "Male", "Warm, easy-going storyteller"),
    VoiceInfo("Algieba", "Algieba", "Smooth", "Male", "Smooth, polished narration"),
    VoiceInfo("Despina", "Despina", "Smooth", "Female", "Smooth, poised, and reassuring"),
    VoiceInfo("Erinome", "Erinome", "Clear", "Female", "Crisp diction and steady clarity"),
    VoiceInfo("Algenib", "Algenib", "Gravelly", "Male", "Textured, gravelly character voice"),
    VoiceInfo("Rasalgethi", "Rasalgethi", "Informative", "Male", "Documentary and explainer tone"),
    VoiceInfo("Laomedeia", "Laomedeia", "Upbeat", "Female", "Cheerful, upbeat, and welcoming"),
    VoiceInfo("Achernar", "Achernar", "Soft", "Female", "Gentle, soft, and calming"),
    VoiceInfo("Alnilam", "Alnilam", "Firm", "Male", "Direct, executive, and clear"),
    VoiceInfo("Schedar", "Schedar", "Even", "Male", "Balanced, even-keeled delivery"),
    VoiceInfo("Gacrux", "Gacrux", "Mature", "Female", "Mature, thoughtful, and composed"),
    VoiceInfo("Pulcherrima", "Pulcherrima", "Forward", "Female", "Present, confident, and forward"),
    VoiceInfo("Achird", "Achird", "Friendly", "Male", "Approachable, conversational, and warm"),
    VoiceInfo("Zubenelgenubi", "Zubenelgenubi", "Casual", "Male", "Casual, natural everyday speech"),
    VoiceInfo("Vindemiatrix", "Vindemiatrix", "Gentle", "Female", "Gentle, empathetic, and soothing"),
    VoiceInfo("Sadachbia", "Sadachbia", "Lively", "Male", "Lively, animated, and spirited"),
    VoiceInfo("Sadaltager", "Sadaltager", "Knowledgeable", "Male", "Scholarly, articulate, and clear"),
    VoiceInfo("Sulafat", "Sulafat", "Warm", "Female", "Warm, inviting, and resonant"),
)

GOOGLE_MODELS: tuple[ModelInfo, ...] = (
    ModelInfo(
        id="gemini-3.8-flash-tts",
        name="Gemini 3.8 Flash TTS",
        provider="google",
        description="Flagship expressive Gemini speech model with director-level style control, inline vocal cues, and multi-speaker dialogue.",
        supports_instructions=True,
        supports_multi_speaker=True,
        supports_speed=False,
        default_format="wav",
        formats=("wav",),
        voices=GEMINI_VOICES,
        pricing_note="Google AI Studio · 24 kHz PCM → WAV",
    ),
    ModelInfo(
        id="gemini-3.8-flash-lite-tts",
        name="Gemini 3.8 Flash-Lite TTS",
        provider="google",
        description="Ultra-low-latency, cost-efficient Gemini speech model ideal for rapid iteration and real-time voice agents.",
        supports_instructions=True,
        supports_multi_speaker=True,
        supports_speed=False,
        default_format="wav",
        formats=("wav",),
        voices=GEMINI_VOICES,
        pricing_note="Google AI Studio · Low Latency",
    ),
    ModelInfo(
        id="gemini-2.5-flash-preview-tts",
        name="Gemini 2.5 Flash Preview TTS",
        provider="google",
        description="Fast Gemini 2.5 speech preview supporting single and multi-speaker generation with natural-language style prompts.",
        supports_instructions=True,
        supports_multi_speaker=True,
        supports_speed=False,
        default_format="wav",
        formats=("wav",),
        voices=GEMINI_VOICES,
        pricing_note="Google AI Studio · Preview",
    ),
    ModelInfo(
        id="gemini-2.5-pro-preview-tts",
        name="Gemini 2.5 Pro Preview TTS",
        provider="google",
        description="Higher-expressivity Gemini 2.5 Pro speech preview suited for rich narration, audiobooks, and nuanced acting.",
        supports_instructions=True,
        supports_multi_speaker=True,
        supports_speed=False,
        default_format="wav",
        formats=("wav",),
        voices=GEMINI_VOICES,
        pricing_note="Google AI Studio · Pro Preview",
    ),
)

OPENAI_TTS_VOICES: tuple[VoiceInfo, ...] = (
    VoiceInfo("coral", "Coral", "Warm", "Female", "Natural, expressive, and conversational"),
    VoiceInfo("alloy", "Alloy", "Balanced", "Neutral", "Versatile, clean, and neutral"),
    VoiceInfo("ash", "Ash", "Grounded", "Male", "Clear, steady, and articulate"),
    VoiceInfo("ballad", "Ballad", "Storyteller", "Male", "Lyrical, warm, and dramatic"),
    VoiceInfo("echo", "Echo", "Smooth", "Male", "Smooth and resonant"),
    VoiceInfo("fable", "Fable", "Expressive", "Neutral", "Expressive, great for storytelling"),
    VoiceInfo("nova", "Nova", "Bright", "Female", "Bright, upbeat, and modern"),
    VoiceInfo("onyx", "Onyx", "Deep", "Male", "Deep, authoritative, and calm"),
    VoiceInfo("sage", "Sage", "Composed", "Female", "Calm, thoughtful, and measured"),
    VoiceInfo("shimmer", "Shimmer", "Clear", "Female", "Clear, soft, and friendly"),
    VoiceInfo("verse", "Verse", "Dynamic", "Male", "Dynamic, conversational energy"),
)

ELEVENLABS_DEFAULT_VOICES: tuple[VoiceInfo, ...] = (
    VoiceInfo("george", "George", "Warm British", "Male", "Warm, raspy storyteller"),
    VoiceInfo("rachel", "Rachel", "Calm", "Female", "Calm, clear American narration"),
    VoiceInfo("aria", "Aria", "Expressive", "Female", "Expressive, conversational"),
    VoiceInfo("roger", "Roger", "Confident", "Male", "Confident, resonant voice"),
    VoiceInfo("sarah", "Sarah", "Soft", "Female", "Soft, warm, and natural"),
    VoiceInfo("charlie", "Charlie", "Casual", "Male", "Natural Australian casual tone"),
)

OPENROUTER_FALLBACK_MODELS: tuple[ModelInfo, ...] = (
    ModelInfo(
        id="openai/gpt-4o-mini-tts",
        name="OpenAI GPT-4o Mini TTS",
        provider="openrouter",
        description="Steerable LLM-backed TTS supporting free-text delivery instructions for tone, accent, persona, and pacing.",
        supports_instructions=True,
        supports_multi_speaker=False,
        supports_speed=True,
        default_format="mp3",
        formats=("mp3", "wav", "pcm"),
        voices=OPENAI_TTS_VOICES,
        pricing_note="OpenRouter · Steerable instructions",
    ),
    ModelInfo(
        id="openai/tts-1-hd",
        name="OpenAI TTS-1 HD",
        provider="openrouter",
        description="High-definition classic OpenAI neural TTS optimized for crisp audio quality and reliable pronunciation.",
        supports_instructions=False,
        supports_multi_speaker=False,
        supports_speed=True,
        default_format="mp3",
        formats=("mp3", "wav", "pcm"),
        voices=OPENAI_TTS_VOICES[:6],
        pricing_note="OpenRouter · High definition",
    ),
    ModelInfo(
        id="openai/tts-1",
        name="OpenAI TTS-1",
        provider="openrouter",
        description="Low-latency classic OpenAI TTS for fast synthesis.",
        supports_instructions=False,
        supports_multi_speaker=False,
        supports_speed=True,
        default_format="mp3",
        formats=("mp3", "wav", "pcm"),
        voices=OPENAI_TTS_VOICES[:6],
        pricing_note="OpenRouter · Low latency",
    ),
    ModelInfo(
        id="elevenlabs/eleven-v3",
        name="ElevenLabs Eleven v3",
        provider="openrouter",
        description="Flagship expressive voice synthesis with rich emotional nuance and natural conversational cadence.",
        supports_instructions=True,
        supports_multi_speaker=False,
        supports_speed=True,
        default_format="mp3",
        formats=("mp3", "pcm"),
        voices=ELEVENLABS_DEFAULT_VOICES,
        pricing_note="OpenRouter · ElevenLabs",
    ),
    ModelInfo(
        id="fish-audio/s3-pro",
        name="Fish Audio S3 Pro",
        provider="openrouter",
        description="Multilingual low-latency TTS model tuned for expressive dialogue and natural prosody.",
        supports_instructions=True,
        supports_multi_speaker=False,
        supports_speed=True,
        default_format="mp3",
        formats=("mp3", "wav", "pcm"),
        voices=(VoiceInfo("default", "Default", "Balanced", "", "Model default voice"),),
        pricing_note="OpenRouter · Fish Audio",
    ),
    ModelInfo(
        id="mistralai/voxtral-mini-tts-2603",
        name="Mistral Voxtral Mini TTS",
        provider="openrouter",
        description="Compact, multilingual Mistral speech synthesis model.",
        supports_instructions=False,
        supports_multi_speaker=False,
        supports_speed=True,
        default_format="mp3",
        formats=("mp3", "wav", "pcm"),
        voices=(VoiceInfo("en_paul_neutral", "Paul (Neutral)", "Neutral", "Male", "Clear neutral English"),),
        pricing_note="OpenRouter · Mistral",
    ),
)

VOCAL_CUES: tuple[VocalCue, ...] = (
    VocalCue("<short pause>", "Short Pause", "Brief natural beat between thoughts", "gemini"),
    VocalCue("<long pause>", "Long Pause", "Dramatic silence before a reveal", "gemini"),
    VocalCue("<breath>", "Breath", "Subtle inhale for intimate, human pacing", "gemini"),
    VocalCue("<sigh>", "Sigh", "Expresses relief, weariness, or reflection", "gemini"),
    VocalCue("<soft laugh>", "Soft Laugh", "Light, conversational chuckle", "gemini"),
    VocalCue("<gasp>", "Gasp", "Sudden surprise or realization", "gemini"),
    VocalCue("...", "Ellipsis", "Universal trailing pause across all models", "universal"),
    VocalCue(" — ", "Em Dash", "Universal crisp interruption or pivot", "universal"),
)

SCENARIO_PRESETS: tuple[ScenarioPreset, ...] = (
    ScenarioPreset(
        id="keynote",
        title="Product Keynote",
        category="Presentation",
        description="Apple-style measured confidence, crisp pauses, and deliberate emphasis.",
        script=(
            "Good morning. <short pause> Today, we are introducing something we have been "
            "working on for years — a completely new way to listen, create, and collaborate. "
            "It is FASTER, quieter, and remarkably simple."
        ),
        style_instructions=(
            "Audio Profile: Confident keynote presenter in a large auditorium with crisp studio mic.\n"
            "Delivery: Measured, warm, and assured. Pause slightly before key product reveals. "
            "Emphasize capitalized words naturally without shouting."
        ),
        recommended_google_voice="Charon",
        recommended_openrouter_voice="onyx",
        tip="Capitalizing a single key word ('FASTER') nudges emphasis without needing SSML.",
    ),
    ScenarioPreset(
        id="podcast",
        title="Warm Podcast Host",
        category="Conversational",
        description="Close-mic studio warmth, conversational rhythm, and natural vocal reactions.",
        script=(
            "Welcome back to Signal & Craft. <breath> You know, I used to think great audio "
            "was all about expensive microphones... <soft laugh> turns out, pacing and silence "
            "do ninety percent of the work."
        ),
        style_instructions=(
            "Audio Profile: Friendly podcast host in an acoustically treated booth.\n"
            "Delivery: Warm, conversational, slightly smiling tone, relaxed medium pace with crisp consonants."
        ),
        recommended_google_voice="Leda",
        recommended_openrouter_voice="coral",
        tip="Use <breath> and ellipses (...) to break up long sentences so the voice sounds unscripted.",
    ),
    ScenarioPreset(
        id="audiobook",
        title="Suspenseful Audiobook",
        category="Storytelling",
        description="Hushed tension, slow deliberate cadence, and atmospheric pauses.",
        script=(
            "The hallway was dead silent. <long pause> Then, from behind the oak door, "
            "the brass latch clicked... <short pause> just once. She held her breath and stepped back."
        ),
        style_instructions=(
            "Audio Profile: Intimate audiobook narrator reading a late-night mystery.\n"
            "Delivery: Hushed, tense, slow and deliberate pacing. Let the pauses linger."
        ),
        recommended_google_voice="Enceladus",
        recommended_openrouter_voice="ballad",
        tip="Pair a softer voice like Enceladus or Ballad with slower pacing instructions for suspense.",
    ),
    ScenarioPreset(
        id="support",
        title="Empathetic Support",
        category="Voice Agent",
        description="Calm, reassuring customer assistant with crystal-clear articulation.",
        script=(
            "I completely understand how frustrating that delay must be. <short pause> "
            "I have already prioritized your shipment, and you will see the updated delivery window "
            "in your inbox within five minutes."
        ),
        style_instructions=(
            "Audio Profile: Helpful, empathetic support specialist.\n"
            "Delivery: Warm, reassuring, clear diction, calm and unhurried pace."
        ),
        recommended_google_voice="Despina",
        recommended_openrouter_voice="sage",
        tip="Avoid upbeat/excitable voices for apology scripts; steady, warm voices build trust.",
    ),
    ScenarioPreset(
        id="pronunciation",
        title="Pronunciation Lab",
        category="Phonetics",
        description="Tests heteronyms (read/lead), tricky place names, and tech acronyms using the Lexicon.",
        script=(
            "Yesterday I read the report on lead batteries while traveling through Poughkeepsie "
            "and Worcestershire. Later, we deployed Kubernetes over SQL and debated how to pronounce GIF."
        ),
        style_instructions=(
            "Audio Profile: Articulate broadcast journalist.\n"
            "Delivery: Crisp, clear enunciation at a steady pace. Pay careful attention to proper nouns and acronyms."
        ),
        recommended_google_voice="Iapetus",
        recommended_openrouter_voice="ash",
        pronunciation_rules=(
            ("Poughkeepsie", "Puh-kip-see"),
            ("Worcestershire", "WUSS-ter-sher"),
            ("Kubernetes", "Koo-ber-NET-eez"),
            ("SQL", "S. Q. L."),
            ("GIF", "giff"),
        ),
        tip="Toggle the Pronunciation Lexicon rules below on and off to hear how phonetic respelling fixes tricky words.",
    ),
    ScenarioPreset(
        id="multispeaker",
        title="Two-Speaker Dialogue",
        category="Multi-Speaker (Gemini)",
        description="Back-and-forth tech conversation using two distinct Gemini voices in one pass.",
        script=(
            "Maya: Did you hear the new speech model test? It actually paused right before the punchline.\n"
            "Alex: Wait, without any SSML tags at all? <short pause> Just plain text and director notes?\n"
            "Maya: <soft laugh> Yep. You basically direct it like a voice actor now."
        ),
        style_instructions=(
            "Scene: Two product designers chatting enthusiastically in a sunlit studio.\n"
            "Delivery: Natural, brisk back-and-forth conversational rhythm."
        ),
        recommended_google_voice="Zephyr",
        recommended_openrouter_voice="coral",
        multi_speaker=True,
        speaker1_name="Maya",
        speaker1_voice="Zephyr",
        speaker2_name="Alex",
        speaker2_voice="Puck",
        tip="Multi-speaker mode is supported natively by Google AI Studio (Gemini TTS) models.",
    ),
)


MLX_VOICES: tuple[VoiceInfo, ...] = (
    VoiceInfo(
        "default",
        "Default",
        "Expressive",
        "Neutral",
        "Default Fish Audio Drama 3 voice (supports inline cues like [sighs], [whispers], [laughs])",
    ),
)

MLX_MODELS: tuple[ModelInfo, ...] = (
    ModelInfo(
        id="mlx-community/fish-audio-drama-3-4bit",
        name="Fish Audio Drama 3 (4-bit MLX)",
        provider="mlx",
        description=(
            "Local 35B MoE expressive speech model running on Apple Silicon via MLX (~22 GB disk, ~26 GB RAM). "
            "Supports multi-speaker dialogue (<|speaker:0|>/<|speaker:1|>) and inline cues like [sighs], [whispers], [laughs]."
        ),
        supports_instructions=False,
        supports_multi_speaker=True,
        supports_speed=False,
        default_format="wav",
        formats=("wav",),
        voices=MLX_VOICES,
        pricing_note="Local MLX · 44.1 kHz WAV",
    ),
)


def normalize_provider(raw: str | None) -> str:
    cleaned = (raw or "google").strip().lower()
    if cleaned in ("google", "openrouter", "mlx"):
        return cleaned
    return "google"


def get_google_model(model_id: str) -> ModelInfo:
    for m in GOOGLE_MODELS:
        if m.id == model_id:
            return m
    return ModelInfo(
        id=model_id,
        name=model_id,
        provider="google",
        description="Custom Google AI Studio TTS model",
        supports_instructions=True,
        supports_multi_speaker=True,
        supports_speed=False,
        default_format="wav",
        formats=("wav",),
        voices=GEMINI_VOICES,
    )


def get_openrouter_fallback_model(model_id: str) -> ModelInfo:
    for m in OPENROUTER_FALLBACK_MODELS:
        if m.id == model_id:
            return m
    return ModelInfo(
        id=model_id,
        name=model_id,
        provider="openrouter",
        description="OpenRouter speech model",
        supports_instructions=True,
        supports_multi_speaker=False,
        supports_speed=True,
        default_format="mp3",
        formats=("mp3", "wav", "pcm"),
        voices=OPENAI_TTS_VOICES,
    )
