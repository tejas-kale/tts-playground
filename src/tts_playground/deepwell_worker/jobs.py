"""Sequential background job queue and execution pipeline for the Deepwell worker."""

from __future__ import annotations

import queue
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from tts_playground.deepwell_worker.annotator import (
    AnnotatorBackend,
    ParagraphAnnotation,
    annotate_paragraph,
)
from tts_playground.deepwell_worker.audio import (
    encode_audio,
    probe_audio_duration_seconds,
    stitch_paragraph_chunks_wav,
)
from tts_playground.deepwell_worker.config import WorkerConfig
from tts_playground.deepwell_worker.synthesizer import FishDramaSynthesizer


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class JobRecord:
    job_id: str
    item_id: str
    source_paragraphs: list[str]
    source_text: str
    output_codec: str
    annotator_model: str
    prompt_version: str
    fish_settings: dict[str, Any]
    state: str = "queued"
    completed_paragraphs: int = 0
    total_paragraphs: int = 0
    progress_detail: str = "queued"
    error: str | None = None
    created_at: str = field(default_factory=_utc_now_iso)
    started_at: str | None = None
    completed_at: str | None = None
    annotations: list[ParagraphAnnotation] = field(default_factory=list)
    annotated_text: str | None = None
    stitched_audio: bytes | None = None
    paragraph_audios: list[bytes] = field(default_factory=list)
    audio_media_type: str | None = None
    audio_ext: str | None = None
    duration_seconds: float | None = None

    def annotation_bundle(self) -> dict[str, Any]:
        return {
            "source_text": self.source_text,
            "annotated_text": self.annotated_text or "",
            "paragraphs": [ann.to_dict() for ann in self.annotations],
            "annotator_model": self.annotator_model,
            "prompt_version": self.prompt_version,
            "fish_settings": dict(self.fish_settings),
        }

    def to_status_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "job_id": self.job_id,
            "item_id": self.item_id,
            "state": self.state,
            "completed_paragraphs": self.completed_paragraphs,
            "total_paragraphs": self.total_paragraphs,
            "progress_detail": self.progress_detail,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
        }
        if self.state == "completed":
            payload["audio"] = {
                "codec": self.audio_ext or self.output_codec,
                "media_type": self.audio_media_type,
                "duration_seconds": self.duration_seconds,
                "download_url": f"/jobs/{self.job_id}/audio",
                "paragraph_urls": [
                    f"/jobs/{self.job_id}/audio/{idx}" for idx in range(len(self.paragraph_audios))
                ],
            }
            payload["annotation_bundle"] = self.annotation_bundle()
        return payload


class JobManager:
    """Strictly sequential one-at-a-time narration job queue."""

    def __init__(
        self,
        *,
        config: WorkerConfig,
        annotator_backend: AnnotatorBackend,
        synthesizer: FishDramaSynthesizer,
    ) -> None:
        self._config = config
        self._annotator_backend = annotator_backend
        self._synthesizer = synthesizer
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._finished_order: list[str] = []
        self._active_job_id: str | None = None
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="deepwell-tts-worker",
            daemon=True,
        )
        self._worker_thread.start()

    def submit(
        self,
        *,
        item_id: str,
        paragraphs: list[str],
        source_text: str,
        output_codec: str | None = None,
    ) -> JobRecord:
        codec = output_codec or self._config.output_codec
        fish_settings = self._config.fish_settings_snapshot()
        fish_settings["output_codec"] = codec

        record = JobRecord(
            job_id=uuid.uuid4().hex,
            item_id=item_id,
            source_paragraphs=list(paragraphs),
            source_text=source_text,
            output_codec=codec,
            annotator_model=self._config.annotator_model_id,
            prompt_version=self._config.annotator_prompt_version,
            fish_settings=fish_settings,
            total_paragraphs=len(paragraphs),
        )
        with self._lock:
            self._jobs[record.job_id] = record
        self._queue.put(record.job_id)
        return record

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def status_snapshot(self) -> tuple[bool, str | None, int]:
        with self._lock:
            queued = sum(1 for j in self._jobs.values() if j.state == "queued")
            return self._active_job_id is not None, self._active_job_id, queued

    def shutdown(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        self._queue.put(None)
        if self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            job_id = self._queue.get()
            if job_id is None:
                self._queue.task_done()
                break
            try:
                self._run_job(job_id)
            finally:
                self._queue.task_done()

    def _run_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            self._active_job_id = job_id
            job.started_at = _utc_now_iso()
            job.state = "annotating"
            job.progress_detail = f"annotating paragraph 1 of {job.total_paragraphs}"

        try:
            annotations: list[ParagraphAnnotation] = []
            for idx, para in enumerate(job.source_paragraphs):
                with self._lock:
                    job.progress_detail = f"annotating paragraph {idx + 1} of {job.total_paragraphs}"
                ann = annotate_paragraph(
                    idx,
                    para,
                    backend=self._annotator_backend,
                    model_id=self._config.annotator_model_id,
                    annotation_enabled=self._config.annotation_enabled,
                )
                annotations.append(ann)

            annotated_text = "\n\n".join(ann.annotated_text for ann in annotations)
            with self._lock:
                job.annotations = annotations
                job.annotated_text = annotated_text
                job.state = "rendering"
                job.completed_paragraphs = 0
                job.progress_detail = f"rendering paragraph 1 of {job.total_paragraphs}"

            paragraph_chunk_wavs: list[list[bytes]] = []
            for idx, ann in enumerate(annotations):
                with self._lock:
                    job.progress_detail = f"rendering paragraph {idx + 1} of {job.total_paragraphs}"
                chunks = self._synthesizer.synthesize_paragraph(ann.synthesis_text, self._config)
                paragraph_chunk_wavs.append(chunks)
                with self._lock:
                    job.completed_paragraphs = idx + 1

            with self._lock:
                job.state = "encoding"
                job.progress_detail = "encoding"

            full_wav, per_paragraph_wavs = stitch_paragraph_chunks_wav(
                paragraph_chunk_wavs,
                tempo=self._config.tempo,
                chunk_pause_ms=self._config.chunk_pause_ms,
                paragraph_pause_ms=self._config.paragraph_pause_ms,
            )

            stitched_bytes, media_type, ext = encode_audio(
                full_wav,
                codec=job.output_codec,
                bitrate_kbps=self._config.audio_bitrate_kbps,
            )
            encoded_paragraphs: list[bytes] = []
            for para_wav in per_paragraph_wavs:
                para_bytes, _, _ = encode_audio(
                    para_wav,
                    codec=job.output_codec,
                    bitrate_kbps=self._config.audio_bitrate_kbps,
                )
                encoded_paragraphs.append(para_bytes)

            duration = probe_audio_duration_seconds(stitched_bytes, ext)

            with self._lock:
                job.stitched_audio = stitched_bytes
                job.paragraph_audios = encoded_paragraphs
                job.audio_media_type = media_type
                job.audio_ext = ext
                job.duration_seconds = duration
                job.state = "completed"
                job.progress_detail = "done"
                job.completed_at = _utc_now_iso()
        except Exception as exc:
            with self._lock:
                job.state = "failed"
                job.error = str(exc)
                job.progress_detail = "failed"
                job.completed_at = _utc_now_iso()
        finally:
            self._synthesizer.clear_cache()
            with self._lock:
                self._active_job_id = None
                self._finished_order.append(job_id)
                self._prune_finished_jobs_locked()

    def _prune_finished_jobs_locked(self) -> None:
        max_keep = self._config.max_retained_jobs
        while len(self._finished_order) > max_keep:
            oldest_id = self._finished_order.pop(0)
            if oldest_id != self._active_job_id:
                self._jobs.pop(oldest_id, None)
