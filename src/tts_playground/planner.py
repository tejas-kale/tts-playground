"""LLM narration planner powered by Gemini Flash-Lite (structured JSON output)."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import asdict, dataclass, field

from pydantic import BaseModel, Field

from tts_playground.catalog import GEMINI_VOICES, ModelInfo
from tts_playground.chunking import chunk_script
from tts_playground.providers.base import ProviderError
from tts_playground.text_processing import format_pronunciation_rules

DEFAULT_PLANNER_MODEL = "gemini-flash-lite-latest"


class _PronunciationPairSchema(BaseModel):
    term: str = Field(description="Written term, proper noun, or acronym as it appears in the script.")
    phonetic: str = Field(description="Phonetic respelling or spaced initialism (e.g. 'Koo-ber-NET-eez', 'S. Q. L.').")


class _RawPlanSchema(BaseModel):
    model: str = Field(description="Exact model ID chosen from the provided catalog.")
    voice: str = Field(description="Exact voice ID for single-speaker narration from the chosen model's voices.")
    style_instructions: str = Field(
        description="Director's Notes / delivery instructions steering tone, pacing, room acoustics, and accent."
    )
    speed: float = Field(
        default=1.0,
        description="Speaking speed multiplier (0.5 to 2.0) for OpenRouter models; always 1.0 for Google.",
    )
    response_format: str = Field(
        default="wav",
        description="Audio format ('wav' for Google; 'mp3', 'wav', or 'pcm' for OpenRouter).",
    )
    multi_speaker: bool = Field(
        default=False,
        description="True only on Google AI Studio when the user asks for a 2-speaker dialogue or conversation.",
    )
    speaker1_name: str = Field(default="Maya", description="First speaker label used in the script if multi_speaker is True.")
    speaker1_voice: str = Field(default="Zephyr", description="Valid Gemini voice ID for Speaker 1.")
    speaker2_name: str = Field(default="Alex", description="Second speaker label used in the script if multi_speaker is True.")
    speaker2_voice: str = Field(default="Charon", description="Valid Gemini voice ID for Speaker 2.")
    pronunciation_rules: list[_PronunciationPairSchema] = Field(
        default_factory=list,
        description="Phonetic rules for tricky proper nouns, technical terms, or acronyms present in the adapted script.",
    )
    adapted_script: str = Field(
        description="Clean spoken script adapted from the source text/Markdown, faithful to the original content."
    )
    adaptation_steps: list[str] = Field(
        default_factory=list,
        description="Short bullet list of concrete text/Markdown adaptation steps applied to produce adapted_script.",
    )
    rationale: str = Field(
        description="2-3 sentence explanation of why this model, voice(s), and style fit the user's narration prompt."
    )


@dataclass
class NarrationPlan:
    provider: str
    model: str
    voice: str
    style_instructions: str
    speed: float
    response_format: str
    multi_speaker: bool
    speaker1_name: str
    speaker1_voice: str
    speaker2_name: str
    speaker2_voice: str
    pronunciation_rules_raw: str
    adapted_script: str
    adaptation_steps: list[str] = field(default_factory=list)
    rationale: str = ""
    planner_model: str = DEFAULT_PLANNER_MODEL
    chunk_count: int = 1

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def resolve_planner_model(explicit: str | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    env_model = (os.getenv("GEMINI_PLANNER_MODEL") or "").strip()
    return env_model or DEFAULT_PLANNER_MODEL


def _format_catalog_for_prompt(provider: str, models: list[ModelInfo]) -> str:
    lines: list[str] = [f"Provider: {'Google AI Studio (Gemini TTS)' if provider == 'google' else 'OpenRouter'}"]
    lines.append("Available models and voices:")
    for m in models:
        caps = []
        if m.supports_instructions:
            caps.append("style_instructions")
        if m.supports_multi_speaker:
            caps.append("multi_speaker")
        if m.supports_speed:
            caps.append("speed(0.5-2.0)")
        cap_str = ", ".join(caps) if caps else "basic"
        lines.append(f"- model_id: {m.id} | {m.name} | capabilities: [{cap_str}] | formats: {list(m.formats)}")
        lines.append(f"  description: {m.description}")
        if provider == "google":
            lines.append("  voices: (any of the 30 Gemini voices listed below)")
        else:
            voice_summaries = ", ".join(
                f"{v.id} ({v.trait}{', ' + v.gender if v.gender else ''})"
                for v in m.voices[:25]
            )
            lines.append(f"  voices: {voice_summaries}")
    if provider == "google":
        lines.append("\nGemini prebuilt voices (exact IDs):")
        for v in GEMINI_VOICES:
            lines.append(f"  - {v.id}: {v.trait} ({v.gender}) — {v.description}")
    return "\n".join(lines)


def _build_planner_prompt(
    *,
    source_text: str,
    narration_prompt: str,
    provider: str,
    models: list[ModelInfo],
) -> str:
    catalog_text = _format_catalog_for_prompt(provider, models)
    direction = narration_prompt.strip() or (
        "Clear, engaging, natural narration well-suited to the tone and structure of the source text."
    )
    provider_rules = (
        "- You MAY enable `multi_speaker=true` ONLY if the narration prompt explicitly asks for a "
        "2-speaker conversation, interview, or two-host podcast; in that case, format `adapted_script` "
        "lines as `Speaker1: ...` / `Speaker2: ...` matching `speaker1_name` and `speaker2_name`, and "
        "pick two distinct Gemini voices.\n"
        "- You may sparingly use inline Gemini vocal cues (`<short pause>`, `<long pause>`, `<breath>`, "
        "`<sigh>`, `<soft laugh>`) when they genuinely elevate the delivery.\n"
        "- Always set `speed` to 1.0 and `response_format` to `wav`."
        if provider == "google"
        else "- Always set `multi_speaker` to false.\n"
        "- Do NOT insert Gemini `<short pause>` angle-bracket tags; use natural punctuation (`...`, `—`) instead.\n"
        "- Choose `speed` between 0.5 and 2.0 (default 1.0 unless the prompt asks for faster/slower pacing).\n"
        "- Choose `response_format` from the chosen model's supported formats (prefer `mp3` unless lossless `wav` is requested)."
    )

    return (
        "You are an expert audio producer and Text-to-Speech director.\n"
        "Convert the user's source text (which may be Markdown or plain text) and narration prompt into:\n"
        "1. The best TTS configuration from the catalog below.\n"
        "2. A clean spoken script (`adapted_script`) faithful to the source content.\n"
        "3. A concise list of concrete adaptation steps applied (`adaptation_steps`).\n"
        "4. A short `rationale` explaining why the chosen model, voice(s), and style fit.\n\n"
        "Adaptation rules:\n"
        "- Preserve the author's meaning and wording faithfully; do NOT invent facts or drop key points.\n"
        "- Convert Markdown into natural spoken prose: turn headings into clean spoken section lead-ins "
        "(separated by blank lines), flatten bullet/numbered lists into smooth spoken clauses, strip raw "
        "Markdown syntax (`**`, `_`, `#`, backticks), drop bare URLs (keep link text), and briefly describe "
        "or omit raw code blocks/tables so they sound natural when read aloud.\n"
        "- Preserve paragraph breaks (blank lines) so long documents chunk cleanly.\n"
        "- Add `pronunciation_rules` only for genuinely tricky proper nouns, technical names, or acronyms "
        "actually present in `adapted_script`.\n"
        "- List every adaptation you performed in `adaptation_steps` (e.g., 'Converted 4 Markdown headings "
        "into spoken transitions', 'Omitted raw JSON code block', 'Added phonetic rule for Kubernetes'). "
        "If the text was already clean plain prose with minimal edits, say so honestly.\n\n"
        f"Provider-specific rules:\n{provider_rules}\n\n"
        f"{catalog_text}\n\n"
        f"=== NARRATION PROMPT ===\n{direction}\n\n"
        f"=== SOURCE TEXT ===\n{source_text.strip()}\n"
    )


def _call_gemini_planner_sync(api_key: str, planner_model: str, prompt: str) -> str:
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise ProviderError(
            "google-genai package is not installed. Run `uv sync` to install dependencies.",
            status_code=500,
        ) from exc

    client = genai.Client(api_key=api_key)
    try:
        response = client.models.generate_content(
            model=planner_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_RawPlanSchema,
                temperature=0.3,
            ),
        )
    except Exception as exc:
        raise ProviderError(f"Gemini planner ({planner_model}) error: {exc}", status_code=502) from exc

    text = getattr(response, "text", None) or ""
    if not text.strip():
        raise ProviderError("Gemini planner returned an empty response.", status_code=502)
    return text


def _sanitize_plan(
    raw_json: str,
    *,
    provider: str,
    models: list[ModelInfo],
    source_text: str,
    planner_model: str,
) -> NarrationPlan:
    try:
        parsed = _RawPlanSchema.model_validate(json.loads(raw_json))
    except Exception as exc:
        raise ProviderError(f"Could not parse planner JSON output: {exc}", status_code=502) from exc

    if not models:
        raise ProviderError(f"No models available for provider '{provider}'.", status_code=500)

    model_info = next((m for m in models if m.id == parsed.model), models[0])
    valid_voice_ids = {v.id for v in model_info.voices}
    default_voice = model_info.voices[0].id if model_info.voices else "default"
    voice = parsed.voice if parsed.voice in valid_voice_ids else default_voice

    gemini_voice_ids = {v.id for v in GEMINI_VOICES}
    multi_speaker = bool(parsed.multi_speaker and provider == "google" and model_info.supports_multi_speaker)
    speaker1_name = parsed.speaker1_name.strip() or "Maya"
    speaker2_name = parsed.speaker2_name.strip() or "Alex"
    speaker1_voice = parsed.speaker1_voice if parsed.speaker1_voice in gemini_voice_ids else "Zephyr"
    speaker2_voice = parsed.speaker2_voice if parsed.speaker2_voice in gemini_voice_ids else "Charon"

    if provider == "google":
        speed = 1.0
        response_format = "wav"
    else:
        speed = round(max(0.5, min(2.0, float(parsed.speed or 1.0))), 2)
        fmt = (parsed.response_format or model_info.default_format).lower()
        response_format = fmt if fmt in model_info.formats else model_info.default_format

    pron_pairs = tuple(
        (p.term.strip(), p.phonetic.strip())
        for p in parsed.pronunciation_rules
        if p.term.strip() and p.phonetic.strip()
    )
    pron_raw = format_pronunciation_rules(pron_pairs)

    adapted_script = parsed.adapted_script.strip() or source_text.strip()
    steps = [s.strip() for s in parsed.adaptation_steps if s and s.strip()]
    if not steps:
        steps = ["Kept source text as-is with minor whitespace cleanup"]

    chunks = chunk_script(adapted_script)

    return NarrationPlan(
        provider=provider,
        model=model_info.id,
        voice=voice,
        style_instructions=parsed.style_instructions.strip(),
        speed=speed,
        response_format=response_format,
        multi_speaker=multi_speaker,
        speaker1_name=speaker1_name,
        speaker1_voice=speaker1_voice,
        speaker2_name=speaker2_name,
        speaker2_voice=speaker2_voice,
        pronunciation_rules_raw=pron_raw,
        adapted_script=adapted_script,
        adaptation_steps=steps,
        rationale=parsed.rationale.strip(),
        planner_model=planner_model,
        chunk_count=max(1, len(chunks)),
    )


async def plan_narration(
    *,
    source_text: str,
    narration_prompt: str,
    provider: str,
    models: list[ModelInfo],
    api_key: str,
    planner_model: str | None = None,
) -> NarrationPlan:
    """Use Gemini Flash-Lite to convert source text + narration prompt into TTS settings & spoken script."""
    if not (source_text or "").strip():
        raise ProviderError("Please paste text or upload a Markdown document first.", status_code=400)
    if not (api_key or "").strip():
        raise ProviderError(
            "Missing GEMINI_API_KEY for the LLM planner. Add your Google AI Studio key in API Keys, "
            "or expand manual settings to synthesize directly.",
            status_code=400,
        )

    clean_provider = "openrouter" if provider == "openrouter" else "google"
    resolved_model = resolve_planner_model(planner_model)
    prompt = _build_planner_prompt(
        source_text=source_text,
        narration_prompt=narration_prompt,
        provider=clean_provider,
        models=models,
    )
    raw_json = await asyncio.to_thread(_call_gemini_planner_sync, api_key.strip(), resolved_model, prompt)
    return _sanitize_plan(
        raw_json,
        provider=clean_provider,
        models=models,
        source_text=source_text,
        planner_model=resolved_model,
    )
