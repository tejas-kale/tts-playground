"""Isolated FastAPI application for the Deepwell local Fish Audio Drama 3 worker."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from tts_playground.deepwell_worker.annotator import AnnotatorBackend, build_default_annotator
from tts_playground.deepwell_worker.audio import is_ffmpeg_available, split_paragraphs
from tts_playground.deepwell_worker.config import WorkerConfig, load_worker_config
from tts_playground.deepwell_worker.jobs import JobManager
from tts_playground.deepwell_worker.synthesizer import FishDramaSynthesizer, is_mlx_available


class SubmitJobRequest(BaseModel):
    item_id: str = Field(min_length=1, description="Stable Deepwell item identifier.")
    paragraphs: list[str] | None = Field(
        default=None,
        description="Ordered plain-text paragraphs to narrate.",
    )
    text: str | None = Field(
        default=None,
        description="Full article or chapter text (split on blank lines if paragraphs omitted).",
    )
    output_codec: Literal["mp3", "m4a"] | None = Field(
        default=None,
        description="Optional per-job override for compressed output codec ('mp3' or 'm4a').",
    )


def create_worker_app(
    config: WorkerConfig | None = None,
    *,
    annotator_backend: AnnotatorBackend | None = None,
    model_loader: Callable[[str], Any] | None = None,
    cache_clear_fn: Callable[[], None] | None = None,
    mlx_available_fn: Callable[[], bool] | None = None,
    ffmpeg_available_fn: Callable[[], bool] | None = None,
) -> FastAPI:
    """Create the isolated FastAPI application for the Deepwell local narration worker."""
    cfg = config or load_worker_config()
    check_mlx = mlx_available_fn or is_mlx_available
    check_ffmpeg = ffmpeg_available_fn or is_ffmpeg_available

    annotator = annotator_backend or build_default_annotator(cfg)
    synthesizer = FishDramaSynthesizer(
        model_loader=model_loader,
        cache_clear_fn=cache_clear_fn,
    )
    manager = JobManager(
        config=cfg,
        annotator_backend=annotator,
        synthesizer=synthesizer,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            manager.shutdown()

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
        ref_path = cfg.resolved_ref_audio_path()
        ref_configured = ref_path is not None
        ref_available = bool(ref_path is not None and ref_path.is_file())
        ready = mlx_ok and ffmpeg_ok and (not ref_configured or ref_available)
        job_running, active_job_id, queued_jobs = manager.status_snapshot()

        return {
            "status": "ok" if ready else "degraded",
            "ready": ready,
            "fish_model_id": cfg.fish_model_id,
            "annotator_model_id": cfg.annotator_model_id,
            "prompt_version": cfg.annotator_prompt_version,
            "mlx_audio_available": mlx_ok,
            "ffmpeg_available": ffmpeg_ok,
            "reference_clip": {
                "configured": ref_configured,
                "available": ref_available,
                "path": str(ref_path) if ref_path is not None else None,
            },
            "job_running": job_running,
            "active_job_id": active_job_id,
            "queued_jobs": queued_jobs,
        }

    @app.post("/jobs", status_code=202)
    def submit_job(req: SubmitJobRequest) -> dict[str, Any]:
        item_id = req.item_id.strip()
        if not item_id:
            raise HTTPException(status_code=422, detail="item_id must not be blank.")

        if req.paragraphs is not None:
            paragraphs = [p.strip() for p in req.paragraphs if p and p.strip()]
            source_text = "\n\n".join(paragraphs)
        elif req.text is not None:
            paragraphs = split_paragraphs(req.text)
            source_text = "\n\n".join(paragraphs)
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

        record = manager.submit(
            item_id=item_id,
            paragraphs=paragraphs,
            source_text=source_text,
            output_codec=req.output_codec,
        )
        return {
            "job_id": record.job_id,
            "item_id": record.item_id,
            "state": record.state,
            "total_paragraphs": record.total_paragraphs,
            "status_url": f"/jobs/{record.job_id}",
        }

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        record = manager.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return record.to_status_dict()

    @app.get("/jobs/{job_id}/audio")
    def download_stitched_audio(job_id: str) -> Response:
        record = manager.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        if record.state != "completed" or record.stitched_audio is None:
            raise HTTPException(
                status_code=409,
                detail=f"Job '{job_id}' is in state '{record.state}'; audio is not ready.",
            )
        return Response(
            content=record.stitched_audio,
            media_type=record.audio_media_type or "application/octet-stream",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="{record.item_id}.{record.audio_ext or record.output_codec}"'
                )
            },
        )

    @app.get("/jobs/{job_id}/audio/{paragraph_index}")
    def download_paragraph_audio(job_id: str, paragraph_index: int) -> Response:
        record = manager.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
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
        return Response(
            content=record.paragraph_audios[paragraph_index],
            media_type=record.audio_media_type or "application/octet-stream",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="{record.item_id}-p{paragraph_index}.{record.audio_ext or record.output_codec}"'
                )
            },
        )

    @app.get("/jobs/{job_id}/bundle")
    def get_annotation_bundle(job_id: str) -> dict[str, Any]:
        record = manager.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        if record.state != "completed":
            raise HTTPException(
                status_code=409,
                detail=f"Job '{job_id}' is in state '{record.state}'; bundle is not ready.",
            )
        return record.annotation_bundle()

    return app
