"""FastAPI JSON & audio streaming backend (mounted at /api)."""

from __future__ import annotations

import asyncio
import dataclasses
import re
import time
from dataclasses import asdict

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from tts_playground.catalog import SCENARIO_PRESETS
from tts_playground.chunking import chunk_cache_key, chunk_script, stitch_mp3, stitch_wav
from tts_playground.planner import plan_narration
from tts_playground.providers import (
    ProviderError,
    SynthesisRequest,
    SynthesisResult,
    synthesize_google,
    synthesize_openrouter,
)
from tts_playground.store import AppState, Take, state as default_state
from tts_playground.text_processing import estimate_wav_duration_seconds

RETRY_DELAYS_SECONDS: tuple[float, ...] = (1.0, 2.5)


class KeysPayload(BaseModel):
    gemini_api_key: str | None = None
    openrouter_api_key: str | None = None
    clear_gemini: bool = False
    clear_openrouter: bool = False
    persist_env: bool = False


class PlanPayload(BaseModel):
    source_text: str = Field(min_length=1, max_length=200000)
    narration_prompt: str = Field(default="")
    provider: str = Field(default="google", pattern="^(google|openrouter)$")
    planner_model: str | None = None


class SynthesizePayload(BaseModel):
    provider: str = Field(default="google", pattern="^(google|openrouter)$")
    model: str = Field(min_length=1)
    text: str = Field(min_length=1, max_length=200000)
    voice: str = Field(default="Kore")
    style_instructions: str = Field(default="")
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    response_format: str = Field(default="wav")
    multi_speaker: bool = Field(default=False)
    speaker1_name: str = Field(default="Maya")
    speaker1_voice: str = Field(default="Zephyr")
    speaker2_name: str = Field(default="Alex")
    speaker2_voice: str = Field(default="Charon")
    strip_gemini_tags: bool = Field(default=True)
    pronunciation_rules_raw: str = Field(default="")
    narration_prompt: str = Field(default="")
    rationale: str = Field(default="")
    adaptation_steps: list[str] = Field(default_factory=list)


def _is_retryable(exc: ProviderError) -> bool:
    return exc.status_code == 429 or exc.status_code >= 500


async def _synthesize_chunk_with_retry(
    chunk_req: SynthesisRequest,
    app_state: AppState,
) -> SynthesisResult:
    attempt = 0
    while True:
        try:
            if chunk_req.provider == "google":
                return await synthesize_google(chunk_req, app_state.gemini_api_key)
            if chunk_req.provider == "openrouter":
                return await synthesize_openrouter(chunk_req, app_state.openrouter_api_key)
            raise ProviderError(f"Unsupported provider: {chunk_req.provider}", status_code=400)
        except ProviderError as exc:
            if not _is_retryable(exc) or attempt >= len(RETRY_DELAYS_SECONDS):
                raise
            delay = RETRY_DELAYS_SECONDS[attempt]
            attempt += 1
            if delay > 0:
                await asyncio.sleep(delay)


async def perform_synthesis(req: SynthesisRequest, app_state: AppState) -> Take:
    """Shared synthesis runner used by both FastAPI JSON routes and FastHTML HTMX routes.

    Splits long scripts using Deepwell's chunker, reuses content-addressed cached chunks,
    retries transient provider errors with backoff, and stitches chunks into one take.
    """
    if not req.text.strip():
        raise ProviderError("Please enter some text to synthesize.", status_code=400)
    if req.provider not in ("google", "openrouter"):
        raise ProviderError(f"Unsupported provider: {req.provider}", status_code=400)

    is_multi = req.multi_speaker and req.provider == "google"
    speaker_summary = (
        f"{req.speaker1_name} ({req.speaker1_voice}) & {req.speaker2_name} ({req.speaker2_voice})"
        if is_multi
        else req.voice
    )

    chunks = chunk_script(req.text)
    if not chunks:
        raise ProviderError("Please enter some text to synthesize.", status_code=400)

    started = time.perf_counter()
    chunk_results: list[SynthesisResult] = []
    cache_hits = 0

    for chunk_text in chunks:
        cache_key = chunk_cache_key(
            provider=req.provider,
            model=req.model,
            voice_spec=speaker_summary,
            style_instructions=req.style_instructions,
            speed=req.speed if req.provider == "openrouter" else 1.0,
            response_format="wav" if req.provider == "google" else (req.response_format or "mp3"),
            chunk_text=chunk_text,
            pronunciation_rules_raw=req.pronunciation_rules_raw,
            strip_gemini_tags=req.strip_gemini_tags if req.provider == "openrouter" else False,
        )
        cached = app_state.get_cached_chunk(cache_key)
        if cached is not None:
            chunk_results.append(cached)
            cache_hits += 1
            continue

        chunk_req = dataclasses.replace(req, text=chunk_text)
        res = await _synthesize_chunk_with_retry(chunk_req, app_state)
        app_state.put_cached_chunk(cache_key, res)
        chunk_results.append(res)

    total_latency_ms = int((time.perf_counter() - started) * 1000)
    first = chunk_results[0]
    audio_parts = [r.audio_bytes for r in chunk_results]

    if first.file_ext == "wav":
        stitched_audio = stitch_wav(audio_parts)
        duration_seconds = estimate_wav_duration_seconds(stitched_audio)
    elif first.file_ext == "mp3":
        stitched_audio = stitch_mp3(audio_parts)
        duration_seconds = None
    else:
        stitched_audio = b"".join(audio_parts)
        duration_seconds = first.duration_seconds

    effective_text = "\n\n".join(r.effective_text for r in chunk_results)
    applied_pronunciations: list[str] = []
    seen_pron: set[str] = set()
    for r in chunk_results:
        for item in r.applied_pronunciations:
            if item not in seen_pron:
                seen_pron.add(item)
                applied_pronunciations.append(item)

    notes = first.notes
    if len(chunks) > 1 or cache_hits > 0:
        notes = f"{notes} | chunks={len(chunks)}, cached={cache_hits}".strip(" |")

    return app_state.add_take(
        provider=req.provider,
        model=req.model,
        voice=req.voice,
        text=req.text,
        effective_text=effective_text,
        style_instructions=req.style_instructions,
        speed=req.speed,
        multi_speaker=is_multi,
        speaker_summary=speaker_summary,
        audio_bytes=stitched_audio,
        media_type=first.media_type,
        file_ext=first.file_ext,
        latency_ms=total_latency_ms,
        duration_seconds=duration_seconds,
        applied_pronunciations=applied_pronunciations,
        notes=notes,
        narration_prompt=req.narration_prompt,
        rationale=req.rationale,
        adaptation_steps=req.adaptation_steps,
        chunk_count=len(chunks),
    )


def create_api_app(app_state: AppState | None = None) -> FastAPI:
    st = app_state or default_state
    api = FastAPI(
        title="TTS Playground API",
        description="REST API for planning and synthesizing speech across Google AI Studio and OpenRouter TTS models.",
        version="0.2.0",
    )

    @api.get("/health")
    async def health() -> dict[str, object]:
        return {"status": "ok", **st.key_status(), "takes_count": len(st.list_takes())}

    @api.get("/keys/status")
    async def keys_status() -> dict[str, object]:
        return st.key_status()

    @api.post("/keys")
    async def update_keys(payload: KeysPayload) -> dict[str, object]:
        st.update_keys(
            gemini_api_key=payload.gemini_api_key,
            openrouter_api_key=payload.openrouter_api_key,
            clear_gemini=payload.clear_gemini,
            clear_openrouter=payload.clear_openrouter,
            persist_env=payload.persist_env,
        )
        return st.key_status()

    @api.get("/models")
    async def list_models(
        provider: str | None = Query(default=None, pattern="^(google|openrouter)$"),
        refresh: bool = Query(default=False),
    ) -> dict[str, object]:
        if refresh and (provider is None or provider == "openrouter"):
            await st.refresh_openrouter_models()

        if provider == "google":
            return {"google": [asdict(m) for m in st.get_models("google")]}
        if provider == "openrouter":
            return {
                "openrouter": [asdict(m) for m in st.get_models("openrouter")],
                "openrouter_live": st.openrouter_live,
            }
        return {
            "google": [asdict(m) for m in st.get_models("google")],
            "openrouter": [asdict(m) for m in st.get_models("openrouter")],
            "openrouter_live": st.openrouter_live,
        }

    @api.get("/presets")
    async def list_presets() -> dict[str, object]:
        return {"presets": [asdict(p) for p in SCENARIO_PRESETS]}

    @api.post("/plan")
    async def plan(payload: PlanPayload) -> dict[str, object]:
        try:
            narration_plan = await plan_narration(
                source_text=payload.source_text,
                narration_prompt=payload.narration_prompt,
                provider=payload.provider,
                models=st.get_models(payload.provider),
                api_key=st.gemini_api_key,
                planner_model=payload.planner_model,
            )
        except ProviderError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        return {"plan": narration_plan.to_dict()}

    @api.post("/synthesize")
    async def synthesize(payload: SynthesizePayload) -> dict[str, object]:
        req = SynthesisRequest(**payload.model_dump())
        try:
            take = await perform_synthesis(req, st)
        except ProviderError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        return {"take": take.to_summary()}

    @api.get("/takes")
    async def list_takes() -> dict[str, object]:
        return {"takes": [t.to_summary() for t in st.list_takes()]}

    @api.get("/takes/{take_id}/audio")
    async def get_take_audio(take_id: str, download: bool = Query(default=False)) -> Response:
        take = st.get_take(take_id)
        if not take:
            raise HTTPException(status_code=404, detail="Audio take not found.")
        disposition = "attachment" if download else "inline"
        safe_model = re.sub(r"[^A-Za-z0-9._-]+", "-", take.model).strip("-") or "tts"
        filename = f"tts-{safe_model}-{take.id}.{take.file_ext}"
        return Response(
            content=take.audio_bytes,
            media_type=take.media_type,
            headers={"Content-Disposition": f'{disposition}; filename="{filename}"'},
        )

    @api.delete("/takes/{take_id}")
    async def delete_take(take_id: str) -> dict[str, object]:
        if not st.delete_take(take_id):
            raise HTTPException(status_code=404, detail="Audio take not found.")
        return {"deleted": take_id}

    return api
