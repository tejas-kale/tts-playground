"""Isolated FastAPI application for the Deepwell local Fish Audio Drama 3 worker."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import json

from tts_playground.quote_speakers import Passage


import base64
import binascii
import re
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any, Literal
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from tts_playground.deepwell_worker.audio import is_ffmpeg_available, split_paragraphs
from tts_playground.deepwell_worker.config import WorkerConfig, load_worker_config
from tts_playground.deepwell_worker.image_describer import (
    GemmaImageDescriber,
    ImageDescriptionError,
    ImageModelUnavailableError,
)
from tts_playground.deepwell_worker.jobs import JobManager, JobRecord
from tts_playground.deepwell_worker.synthesizer import FishDramaSynthesizer, is_mlx_available

_ASCII_FILENAME_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _content_disposition(stem: str, ext: str) -> str:
    """Build an ASCII-safe RFC 5987 Content-Disposition header for any Unicode item_id."""
    ascii_stem = _ASCII_FILENAME_SAFE_RE.sub("_", stem).strip("._") or "audio"
    utf8_filename = quote(f"{stem}.{ext}", safe="")
    return f'attachment; filename="{ascii_stem}.{ext}"; filename*=UTF-8\'\'{utf8_filename}'


class QuoteRequest(BaseModel):
    passages: list[Passage]


VOICE_FOLDER = Path(__file__).resolve().parents[3] / "apps" / "voices"


def voice_config(config: WorkerConfig, voice: str | None) -> WorkerConfig:
    if voice is None:
        return config
    for entry in json.loads((VOICE_FOLDER / "manifest.json").read_text()):
        if entry["slug"] == voice:
            return replace(config, ref_audio_path=str(VOICE_FOLDER / entry["wav"]), ref_text=entry["ref_text"])
    raise HTTPException(422, detail=f"Unknown voice: {voice}")


class SubmitJobRequest(BaseModel):
    voice: str | None = None
    item_id: str = Field(min_length=1, description="Stable Deepwell item identifier.")
    title: str | None = Field(
        default=None,
        description="Optional human-readable title for progress logging.",
    )
    paragraphs: list[str] | None = Field(
        default=None,
        description="Ordered paragraphs (plain or pre-annotated with Fish Drama 3 cues) to narrate.",
    )
    text: str | None = Field(
        default=None,
        description="Full article or chapter text (split on blank lines if paragraphs omitted).",
    )
    output_codec: Literal["mp3", "m4a"] | None = Field(
        default=None,
        description="Optional per-job override for compressed output codec ('mp3' or 'm4a').",
    )


class DescribeImageRequest(BaseModel):
    image_base64: str = Field(min_length=1, description="Base64-encoded PNG or JPEG image.")
    preceding_paragraph: str = Field(
        default="",
        description="Article paragraph before the image. Passed to the model as quoted data.",
    )
    caption: str = Field(
        default="",
        description="Image caption. Passed to the model as quoted data.",
    )


def create_worker_app(
    config: WorkerConfig | None = None,
    *,
    model_loader: Callable[[str], Any] | None = None,
    cache_clear_fn: Callable[[], None] | None = None,
    sleep_inhibitor: Any | None = None,
    mlx_available_fn: Callable[[], bool] | None = None,
    ffmpeg_available_fn: Callable[[], bool] | None = None,
    image_describer: GemmaImageDescriber | None = None,
) -> FastAPI:
    """Create the isolated FastAPI application for the Deepwell local narration worker."""
    cfg = config or load_worker_config()
    check_mlx = mlx_available_fn or is_mlx_available
    check_ffmpeg = ffmpeg_available_fn or is_ffmpeg_available

    synthesizer = FishDramaSynthesizer(
        model_loader=model_loader,
        cache_clear_fn=cache_clear_fn,
    )
    manager = JobManager(
        config=cfg,
        synthesizer=synthesizer,
        sleep_inhibitor=sleep_inhibitor,
    )
    describer = image_describer or GemmaImageDescriber(
        idle_unload_seconds=cfg.model_idle_unload_seconds
    )

    def _require_job(job_id: str) -> JobRecord:
        record = manager.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return record

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            manager.shutdown()
            describer.unload()

    app = FastAPI(
        title="Deepwell Local TTS Worker",
        version="0.1.0",
        description="Isolated localhost Fish Audio Drama 3 (4-bit MLX) worker for Mac Deepwell.",
        lifespan=lifespan,
    )
    app.state.worker_config = cfg
    app.state.job_manager = manager

    @app.get("/health")
    def health() -> dict[str, Any]:
        mlx_ok = bool(check_mlx())
        ffmpeg_ok = bool(check_ffmpeg())
        ref_status = cfg.reference_clip_status()
        ready = mlx_ok and ffmpeg_ok and bool(ref_status["ready"])
        job_running, active_job_id, queued_jobs = manager.status_snapshot()

        return {
            "status": "ok" if ready else "degraded",
            "ready": ready,
            "model_id": cfg.fish_model_id,
            "fish_model_id": cfg.fish_model_id,
            "mlx_audio_available": mlx_ok,
            "ffmpeg_available": ffmpeg_ok,
            "reference_clip_ready": bool(ref_status["ready"]),
            "reference_clip": ref_status,
            "busy": job_running,
            "job_running": job_running,
            "active_job_id": active_job_id,
            "queued_jobs": queued_jobs,
            "max_retained_jobs": cfg.max_retained_jobs,
        }

    @app.post("/jobs", status_code=202)
    def submit_job(req: SubmitJobRequest) -> dict[str, Any]:
        item_id = req.item_id.strip()
        if not item_id:
            raise HTTPException(status_code=422, detail="item_id must not be blank.")

        job_config = voice_config(cfg, req.voice)
        ref_status = job_config.reference_clip_status()
        if not ref_status["ready"]:
            missing: list[str] = []
            if not ref_status["available"]:
                missing.append("readable ref_audio_path")
            if not ref_status["transcript_configured"]:
                missing.append("non-empty ref_text")
            raise HTTPException(
                status_code=503,
                detail=f"Worker narrator reference is not ready: missing {' and '.join(missing)}.",
            )

        if req.paragraphs is not None:
            paragraphs = [p for p in req.paragraphs if p and p.strip()]
        elif req.text is not None:
            paragraphs = split_paragraphs(req.text)
        else:
            raise HTTPException(
                status_code=422,
                detail="Provide either 'paragraphs' or 'text'.",
            )

        if not paragraphs:
            raise HTTPException(
                status_code=422,
                detail="Input contains no non-empty paragraphs.",
            )

        # Deepwell describes an article's images before it sends speech, so Gemma's memory can go to Fish.
        describer.unload()
        record = manager.submit(
            item_id=item_id,
            title=req.title,
            paragraphs=paragraphs,
            output_codec=req.output_codec,
            config=job_config,
        )
        return {
            "job_id": record.job_id,
            "item_id": record.item_id,
            "status": record.state,
            "state": record.state,
            "total_paragraphs": record.total_paragraphs,
            "status_url": f"/jobs/{record.job_id}",
        }

    @app.post("/quotes/speakers")
    def speakers(req: QuoteRequest) -> dict:
        try:
            return describer.speakers(req.passages)
        except ImageModelUnavailableError as exc:
            raise HTTPException(503, detail=str(exc)) from exc
        except ImageDescriptionError as exc:
            raise HTTPException(502, detail=str(exc)) from exc

    @app.post("/images/describe")
    def describe_image(req: DescribeImageRequest) -> dict[str, Any]:
        try:
            image = base64.b64decode(req.image_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=422, detail="image_base64 is not valid base64.") from exc
        try:
            return describer.describe(
                image,
                preceding_paragraph=req.preceding_paragraph,
                caption=req.caption,
            )
        except ImageModelUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ImageDescriptionError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        status = manager.get_status(job_id)
        if status is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return status

    @app.delete("/jobs/{job_id}")
    def cancel_job(job_id: str) -> dict[str, Any]:
        status = manager.cancel(job_id)
        if status is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return status

    @app.get("/jobs/{job_id}/audio")
    def download_stitched_audio(job_id: str) -> Response:
        record = _require_job(job_id)
        if record.state != "completed" or record.stitched_audio is None:
            raise HTTPException(
                status_code=409,
                detail=f"Job '{job_id}' is in state '{record.state}'; audio is not ready.",
            )
        ext = record.audio_ext or record.output_codec
        return Response(
            content=record.stitched_audio,
            media_type=record.audio_media_type or "application/octet-stream",
            headers={"Content-Disposition": _content_disposition(record.item_id, ext)},
        )

    @app.get("/jobs/{job_id}/audio/{paragraph_index}")
    def download_paragraph_audio(job_id: str, paragraph_index: int) -> Response:
        record = _require_job(job_id)
        if record.state != "completed":
            raise HTTPException(
                status_code=409,
                detail=f"Job '{job_id}' is in state '{record.state}'; audio is not ready.",
            )
        if paragraph_index < 0 or paragraph_index >= len(record.paragraph_audios):
            raise HTTPException(
                status_code=404,
                detail=f"Paragraph index {paragraph_index} out of range.",
            )
        ext = record.audio_ext or record.output_codec
        return Response(
            content=record.paragraph_audios[paragraph_index],
            media_type=record.audio_media_type or "application/octet-stream",
            headers={
                "Content-Disposition": _content_disposition(
                    f"{record.item_id}-p{paragraph_index}", ext
                )
            },
        )

    return app
