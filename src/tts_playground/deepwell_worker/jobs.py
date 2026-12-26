"""Sequential background job queue and synthesis pipeline for the Deepwell worker."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from tts_playground.deepwell_worker.audio import (
    encode_audio,
    probe_audio_duration_seconds,
    stitch_paragraph_chunks_wav,
    strip_markdown_emphasis,
)
from tts_playground.deepwell_worker.config import WorkerConfig
from tts_playground.deepwell_worker.synthesizer import FishDramaSynthesizer


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log_progress(message: str) -> None:
    print(f"[deepwell-worker] {message}", flush=True)


def _job_label(job: JobRecord) -> str:
    title_part = f", title={job.title!r}" if job.title else ""
    return f"item_id={job.item_id}{title_part}, paragraphs={job.total_paragraphs}"


class SleepInhibitor:
    """Hold a macOS ``caffeinate -i`` idle-sleep assertion while jobs are running.

    Fails open cleanly on non-macOS platforms or when ``caffeinate`` is unavailable.
    """

    def __init__(
        self,
        *,
        platform: str | None = None,
        popen_fn: Callable[..., Any] | None = None,
    ) -> None:
        self._platform = platform if platform is not None else sys.platform
        self._popen_fn = popen_fn or subprocess.Popen
        self._lock = threading.Lock()
        self._process: Any | None = None

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def acquire(self) -> bool:
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return True
            if self._platform != "darwin":
                return False
            try:
                self._process = self._popen_fn(
                    ["caffeinate", "-i", "-w", str(os.getpid())],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return True
            except (FileNotFoundError, OSError):
                self._process = None
                return False

    def release(self) -> None:
        with self._lock:
            proc = self._process
            self._process = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        except OSError:
            pass


@dataclass
class JobRecord:
    job_id: str
    item_id: str
    paragraphs: list[str]
    output_codec: str
    fish_settings: dict[str, Any]
    config: WorkerConfig | None = None
    title: str | None = None
    state: str = "queued"
    completed_paragraphs: int = 0
    total_paragraphs: int = 0
    progress_detail: str = "queued"
    error: str | None = None
    created_at: str = field(default_factory=_utc_now_iso)
    started_at: str | None = None
    completed_at: str | None = None
    stitched_audio: bytes | None = None
    paragraph_audios: list[bytes] = field(default_factory=list)
    audio_media_type: str | None = None
    audio_ext: str | None = None
    duration_seconds: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_status_dict(self) -> dict[str, Any]:
        state = self.state
        payload: dict[str, Any] = {
            "job_id": self.job_id,
            "item_id": self.item_id,
            "status": state,
            "state": state,
            "completed_paragraphs": self.completed_paragraphs,
            "total_paragraphs": self.total_paragraphs,
            "progress_detail": self.progress_detail,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
        }
        if state == "completed":
            audio_format = self.audio_ext or self.output_codec
            audio_url = f"/jobs/{self.job_id}/audio"
            payload["audio_url"] = audio_url
            payload["audio_format"] = audio_format
            payload["audio"] = {
                "codec": audio_format,
                "media_type": self.audio_media_type,
                "duration_seconds": self.duration_seconds,
                "download_url": audio_url,
                "paragraph_urls": [
                    f"/jobs/{self.job_id}/audio/{idx}" for idx in range(len(self.paragraph_audios))
                ],
            }
            payload["fish_settings"] = dict(self.fish_settings)
        return payload


class JobManager:
    """Strictly sequential one-at-a-time narration job queue."""

    def __init__(
        self,
        *,
        config: WorkerConfig,
        synthesizer: FishDramaSynthesizer,
        sleep_inhibitor: Any | None = None,
    ) -> None:
        self._config = config
        self._synthesizer = synthesizer
        self._sleep_inhibitor = sleep_inhibitor if sleep_inhibitor is not None else SleepInhibitor()
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._finished_order: list[str] = []
        self._active_job_id: str | None = None
        self._idle_timer: threading.Timer | None = None
        self._idle_generation: int = 0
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
        output_codec: str | None = None,
        title: str | None = None,
        config: WorkerConfig | None = None,
    ) -> JobRecord:
        config = config or self._config
        codec = output_codec or self._config.output_codec
        fish_settings = config.fish_settings_snapshot()
        fish_settings["output_codec"] = codec
        clean_title = title.strip() if title and title.strip() else None

        record = JobRecord(
            job_id=uuid.uuid4().hex,
            item_id=item_id,
            title=clean_title,
            paragraphs=list(paragraphs),
            output_codec=codec,
            fish_settings=fish_settings,
            config=config,
            total_paragraphs=len(paragraphs),
        )
        with self._lock:
            self._idle_generation += 1
            self._cancel_idle_timer_locked()
            self._jobs[record.job_id] = record
        _log_progress(f"Job {record.job_id} queued ({_job_label(record)})")
        self._queue.put(record.job_id)
        return record

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def get_status(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_status_dict() if job is not None else None

    def _mark_cancelled_locked(self, job: JobRecord) -> tuple[int, int]:
        job.state = "cancelled"
        job.progress_detail = "cancelled"
        job.completed_at = job.completed_at or _utc_now_iso()
        return job.completed_paragraphs, job.total_paragraphs

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        log_msg: str | None = None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.state == "queued":
                job.cancel_event.set()
                self._mark_cancelled_locked(job)
                log_msg = f"Job {job.job_id} cancelled while queued"
            elif job.state in ("rendering", "encoding"):
                job.cancel_event.set()
                log_msg = f"Job {job.job_id} cancellation requested"
            status = job.to_status_dict()
        if log_msg is not None:
            _log_progress(log_msg)
        return status

    def status_snapshot(self) -> tuple[bool, str | None, int]:
        with self._lock:
            queued = sum(1 for j in self._jobs.values() if j.state == "queued")
            return self._active_job_id is not None, self._active_job_id, queued

    def shutdown(self, timeout: float = 5.0) -> None:
        with self._lock:
            self._stop_event.set()
            self._idle_generation += 1
            self._cancel_idle_timer_locked()
        self._sleep_inhibitor.release()
        self._queue.put(None)
        if self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)

    def _cancel_idle_timer_locked(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _schedule_idle_unload_locked(self) -> None:
        timeout = self._config.model_idle_unload_seconds
        if timeout <= 0 or self._stop_event.is_set():
            return
        self._cancel_idle_timer_locked()
        generation = self._idle_generation
        timer = threading.Timer(timeout, self._on_idle_timeout, args=(generation,))
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def _on_idle_timeout(self, expected_generation: int) -> None:
        with self._lock:
            if (
                self._stop_event.is_set()
                or self._idle_generation != expected_generation
                or self._active_job_id is not None
                or any(j.state == "queued" for j in self._jobs.values())
            ):
                return
            self._idle_timer = None
            self._synthesizer.unload_models()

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

    def _finish_idle_check_locked(self) -> bool:
        is_idle = not any(j.state == "queued" for j in self._jobs.values())
        if is_idle:
            self._schedule_idle_unload_locked()
        return is_idle

    def _run_job(self, job_id: str) -> None:
        started = False
        should_release_sleep = False
        with self._lock:
            if self._stop_event.is_set():
                return
            job = self._jobs.get(job_id)
            if job is None:
                return
            if job.state == "cancelled" or job.cancel_event.is_set():
                self._mark_cancelled_locked(job)
                self._finished_order.append(job_id)
                self._prune_finished_jobs_locked()
                is_idle = self._finish_idle_check_locked()
                should_release_sleep = is_idle or self._stop_event.is_set()
            else:
                self._idle_generation += 1
                self._cancel_idle_timer_locked()
                self._active_job_id = job_id
                job.started_at = _utc_now_iso()
                job.state = "rendering"
                job.completed_paragraphs = 0
                job.progress_detail = f"rendering paragraph 1 of {job.total_paragraphs}"
                self._sleep_inhibitor.acquire()
                started = True

        if not started:
            if should_release_sleep:
                self._sleep_inhibitor.release()
            return

        _log_progress(f"Job {job.job_id} started ({_job_label(job)})")

        try:
            paragraph_chunk_wavs: list[list[bytes]] = []
            for idx, para in enumerate(job.paragraphs):
                with self._lock:
                    if job.cancel_event.is_set():
                        completed, total = self._mark_cancelled_locked(job)
                        cancelled_before_para = True
                    else:
                        cancelled_before_para = False
                        job.progress_detail = f"rendering paragraph {idx + 1} of {job.total_paragraphs}"
                if cancelled_before_para:
                    _log_progress(f"Job {job.job_id} cancelled (completed {completed}/{total} paragraphs)")
                    return
                para_started = time.monotonic()
                cleaned_para = strip_markdown_emphasis(para)
                chunks = self._synthesizer.synthesize_paragraph(cleaned_para, job.config or self._config)
                para_elapsed = time.monotonic() - para_started
                paragraph_chunk_wavs.append(chunks)
                with self._lock:
                    job.completed_paragraphs = idx + 1
                _log_progress(
                    f"Job {job.job_id} rendered paragraph {idx + 1}/{job.total_paragraphs} in {para_elapsed:.2f}s"
                )

            with self._lock:
                if job.cancel_event.is_set():
                    completed, total = self._mark_cancelled_locked(job)
                    cancelled_before_encode = True
                else:
                    cancelled_before_encode = False
                    job.state = "encoding"
                    job.progress_detail = "encoding"
            if cancelled_before_encode:
                _log_progress(f"Job {job.job_id} cancelled (completed {completed}/{total} paragraphs)")
                return

            encode_started = time.monotonic()
            _log_progress(f"Job {job.job_id} encoding started (codec={job.output_codec})")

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
            encode_elapsed = time.monotonic() - encode_started

            with self._lock:
                if job.cancel_event.is_set():
                    completed, total = self._mark_cancelled_locked(job)
                    cancelled_during_encode = True
                else:
                    cancelled_during_encode = False
                    job.stitched_audio = stitched_bytes
                    job.paragraph_audios = encoded_paragraphs
                    job.audio_media_type = media_type
                    job.audio_ext = ext
                    job.duration_seconds = duration
                    job.state = "completed"
                    job.progress_detail = "done"
                    job.completed_at = _utc_now_iso()

            if cancelled_during_encode:
                _log_progress(f"Job {job.job_id} cancelled (completed {completed}/{total} paragraphs)")
            else:
                duration_str = f"{duration:.2f}s" if duration is not None else "unknown"
                _log_progress(
                    f"Job {job.job_id} encoding finished "
                    f"(codec={ext}, duration={duration_str}, size={len(stitched_bytes)} bytes, "
                    f"elapsed={encode_elapsed:.2f}s)"
                )
        except Exception as exc:
            with self._lock:
                job.state = "failed"
                job.error = str(exc)
                job.progress_detail = "failed"
                job.completed_at = _utc_now_iso()
            _log_progress(f"Job {job.job_id} failed: {exc}")
        finally:
            try:
                self._synthesizer.clear_cache()
            except Exception as exc:
                _log_progress(f"Job {job_id} cache clear failed: {exc}")
            finally:
                with self._lock:
                    self._active_job_id = None
                    self._finished_order.append(job_id)
                    self._prune_finished_jobs_locked()
                    is_idle = self._finish_idle_check_locked()
                    should_release_sleep = is_idle or self._stop_event.is_set()
                if should_release_sleep:
                    self._sleep_inhibitor.release()

    def _prune_finished_jobs_locked(self) -> None:
        max_keep = self._config.max_retained_jobs
        while len(self._finished_order) > max_keep:
            oldest_id = self._finished_order.pop(0)
            if oldest_id != self._active_job_id:
                self._jobs.pop(oldest_id, None)
