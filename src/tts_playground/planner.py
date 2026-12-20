"""LLM narration planner (Google AI Studio or OpenRouter, structured JSON output)."""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import asdict, dataclass, field

import httpx
from pydantic import BaseModel, Field

from tts_playground.catalog import GEMINI_VOICES, ModelInfo, normalize_provider
from tts_playground.chunking import chunk_script_for_provider
from tts_playground.providers.base import ProviderError
from tts_playground.providers.openrouter import OPENROUTER_BASE_URL
from tts_playground.text_processing import format_pronunciation_rules

DEFAULT_PLANNER_MODEL = "gemini-flash-lite-latest"
DEFAULT_OPENROUTER_PLANNER_MODEL = "google/gemini-2.5-flash-lite"


class _PronunciationPairSchema(BaseModel):
    term: str = Field(description="Written term, proper noun, or acronym as it appears in the script.")
    phonetic: str = Field(description="Phonetic respelling or spaced initialism (e.g. 'Koo-ber-NET-eez', 'S. Q. L.').")


class _RawPlanSchema(BaseModel):
    model: str = Field(description="Exact model ID chosen from the provided catalog.")
    voice: str = Field(description="Exact voice ID for single-speaker narration from the chosen model's voices.")
    style_instructions: str = Field(
        description="Concise 1-sentence delivery style cue steering tone and steady pacing (no Markdown headings or bullet lists)."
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


def resolve_planner_model(explicit: str | None = None, provider: str = "google") -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    if provider == "openrouter":
        env_model = (os.getenv("OPENROUTER_PLANNER_MODEL") or "").strip()
        return env_model or DEFAULT_OPENROUTER_PLANNER_MODEL
    env_model = (os.getenv("GEMINI_PLANNER_MODEL") or "").strip()
    return env_model or DEFAULT_PLANNER_MODEL


def _format_catalog_for_prompt(provider: str, models: list[ModelInfo]) -> str:
    provider_names = {
        "google": "Google AI Studio (Gemini TTS)",
        "openrouter": "OpenRouter",
        "mlx": "Local MLX (Apple Silicon)",
    }
    lines: list[str] = [f"Provider: {provider_names.get(provider, provider)}"]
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
    if provider == "google":
        provider_rules = (
            "- Write `style_instructions` as ONE concise sentence describing tone, energy, and steady pacing "
            "(e.g. 'Warm, unhurried audiobook narrator with calm, even pacing.'). Do NOT write multi-line "
            "Director's Notes, Markdown headings, or 'Audio Profile:' blocks — long prompts cause tempo drift across chunks.\n"
            "- You MAY enable `multi_speaker=true` ONLY if the narration prompt explicitly asks for a "
            "2-speaker conversation, interview, or two-host podcast; in that case, format `adapted_script` "
            "lines as `Speaker1: ...` / `Speaker2: ...` matching `speaker1_name` and `speaker2_name`, and "
            "pick two distinct Gemini voices.\n"
            "- You may sparingly use inline Gemini vocal cues (`<short pause>`, `<long pause>`, `<breath>`, "
            "`<sigh>`, `<soft laugh>`) when they genuinely elevate the delivery.\n"
            "- Always set `speed` to 1.0 and `response_format` to `wav`."
        )
    elif provider == "mlx":
        provider_rules = (
            "- Always set `speed` to 1.0 and `response_format` to `wav`.\n"
            "- You MAY enable `multi_speaker=true` when the narration prompt asks for a 2-speaker conversation, "
            "interview, or two-host discussion; in that case, format `adapted_script` lines as "
            "`Speaker1: ...` / `Speaker2: ...` matching `speaker1_name` and `speaker2_name` (the backend converts "
            "these into Fish Drama 3 `<|speaker:0|>` and `<|speaker:1|>` tags automatically).\n"
            "- Fish Audio Drama 3 is steered strictly by short inline square-bracket delivery cues inside "
            "`adapted_script` (for example `[warm]`, `[calm]`, `[confident]`, `[sighs]`, `[chuckles]`, `[whispers]`). "
            "Start with a concise mood/delivery cue matching the prompt (such as Warm Podcast, Crisp Keynote, or Calm Audiobook) "
            "and sprinkle sparing inline cues where natural. Do NOT insert Gemini angle-bracket tags like `<short pause>`.\n"
            "- Keep `style_instructions` as a brief 1-sentence summary of the chosen delivery."
        )
    else:
        provider_rules = (
            "- Always set `multi_speaker` to false.\n"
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


def _strip_json_fences(raw: str) -> str:
    stripped = raw.strip()
    match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", stripped, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else stripped


async def _call_openrouter_planner(api_key: str, planner_model: str, prompt: str) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8000",
        "X-Title": "TTS Playground",
    }
    payload = {
        "model": planner_model,
        "messages": [
            {
                "role": "system",
                "content": "Return only a single valid JSON object matching the requested schema.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.3,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "narration_plan",
                "schema": _RawPlanSchema.model_json_schema(),
            },
        },
    }
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers=headers,
                json=payload,
            )
    except httpx.HTTPError as exc:
        raise ProviderError(f"OpenRouter planner ({planner_model}) network error: {exc}", status_code=502) from exc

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
            f"OpenRouter planner ({planner_model}) returned HTTP {resp.status_code}: {detail[:300]}",
            status_code=resp.status_code if 400 <= resp.status_code < 500 else 502,
        )

    try:
        body = resp.json()
        choices = body.get("choices") or []
        message = choices[0].get("message") if choices else {}
        content = message.get("content") if isinstance(message, dict) else ""
        if isinstance(content, list):
            content = "".join(
                str(part.get("text") or "")
                for part in content
                if isinstance(part, dict)
            )
        text = _strip_json_fences(str(content or ""))
    except Exception as exc:
        raise ProviderError(f"Unexpected response from OpenRouter planner: {exc}", status_code=502) from exc

    if not text:
        raise ProviderError("OpenRouter planner returned an empty response.", status_code=502)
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
    multi_speaker = bool(
        parsed.multi_speaker and provider in ("google", "mlx") and model_info.supports_multi_speaker
    )
    speaker1_name = parsed.speaker1_name.strip() or "Maya"
    speaker2_name = parsed.speaker2_name.strip() or "Alex"
    speaker1_voice = parsed.speaker1_voice if parsed.speaker1_voice in gemini_voice_ids else "Zephyr"
    speaker2_voice = parsed.speaker2_voice if parsed.speaker2_voice in gemini_voice_ids else "Charon"

    if provider in ("google", "mlx"):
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

    chunks = chunk_script_for_provider(adapted_script, provider)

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
    api_key: str = "",
    openrouter_api_key: str = "",
    planner_model: str | None = None,
) -> NarrationPlan:
    """Convert source text + narration prompt into TTS settings & spoken script.

    Uses Google AI Studio when provider='google' and OpenRouter when provider='openrouter'.
    """
    if not (source_text or "").strip():
        raise ProviderError("Please paste text or upload a Markdown document first.", status_code=400)

    clean_provider = normalize_provider(provider)
    prompt = _build_planner_prompt(
        source_text=source_text,
        narration_prompt=narration_prompt,
        provider=clean_provider,
        models=models,
    )

    if clean_provider == "openrouter":
        resolved_model = resolve_planner_model(planner_model, provider="openrouter")
        if not (openrouter_api_key or "").strip():
            raise ProviderError(
                "Missing OPENROUTER_API_KEY for the OpenRouter planner. Add your OpenRouter key in API Keys, "
                "or expand manual settings to synthesize directly.",
                status_code=400,
            )
        raw_json = await _call_openrouter_planner(openrouter_api_key.strip(), resolved_model, prompt)
    elif clean_provider == "mlx":
        if (openrouter_api_key or "").strip():
            resolved_model = resolve_planner_model(planner_model, provider="openrouter")
            raw_json = await _call_openrouter_planner(openrouter_api_key.strip(), resolved_model, prompt)
        elif (api_key or "").strip():
            resolved_model = resolve_planner_model(planner_model, provider="google")
            raw_json = await asyncio.to_thread(_call_gemini_planner_sync, api_key.strip(), resolved_model, prompt)
        else:
            raise ProviderError(
                "No planner API key configured. Click 'Continue with manual settings' to synthesize locally with MLX without any API key, "
                "or add an OpenRouter/Gemini key for LLM planning.",
                status_code=400,
            )
    else:
        resolved_model = resolve_planner_model(planner_model, provider="google")
        if not (api_key or "").strip():
            raise ProviderError(
                "Missing GEMINI_API_KEY for the LLM planner. Add your Google AI Studio key in API Keys, "
                "or expand manual settings to synthesize directly.",
                status_code=400,
            )
        raw_json = await asyncio.to_thread(_call_gemini_planner_sync, api_key.strip(), resolved_model, prompt)

    return _sanitize_plan(
        raw_json,
        provider=clean_provider,
        models=models,
        source_text=source_text,
        planner_model=resolved_model,
    )
