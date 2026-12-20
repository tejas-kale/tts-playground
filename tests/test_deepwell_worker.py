"""End-to-end HTTP seam tests for the isolated Deepwell local Fish Audio Drama 3 worker."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from starlette.testclient import TestClient

from tts_playground.deepwell_worker.app import create_worker_app
from tts_playground.deepwell_worker.config import WorkerConfig, load_worker_config


def _sine_samples(duration_seconds: float, sample_rate: int = 44100, freq_hz: float = 440.0) -> list[float]:
    count = int(round(duration_seconds * sample_rate))
    return [0.25 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate) for i in range(count)]


class _FakeArray:
    def __init__(self, data: list[float]) -> None:
        self._data = data

    def tolist(self) -> list[float]:
        return list(self._data)


def _ffprobe_info(audio_bytes: bytes, suffix: str) -> dict[str, object]:
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as fh:
        fh.write(audio_bytes)
        fh.flush()
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=format_name,duration:stream=codec_name",
                "-of",
                "json",
                fh.name,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    import json

    return json.loads(proc.stdout)


def _wait_for_job(client: TestClient, job_id: str, timeout: float = 10.0) -> dict[str, object]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/jobs/{job_id}")
        assert resp.status_code == 200
        payload = resp.json()
        if payload["state"] in ("completed", "failed"):
            return payload
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


class TestDeepwellWorkerHealth(unittest.TestCase):
    def test_health_reports_availability_models_and_reference_clip_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ref_clip = Path(tmp) / "narrator_ref.wav"
            ref_clip.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")

            cfg = WorkerConfig(
                ref_audio_path=str(ref_clip),
                ref_text="Every great system starts small.",
            )
            app = create_worker_app(
                cfg,
                mlx_available_fn=lambda: True,
                ffmpeg_available_fn=lambda: True,
            )
            with TestClient(app) as client:
                resp = client.get("/health")

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["ready"])
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["fish_model_id"], "mlx-community/fish-audio-drama-3-4bit")
        self.assertTrue(body["mlx_audio_available"])
        self.assertTrue(body["ffmpeg_available"])
        self.assertTrue(body["reference_clip"]["configured"])
        self.assertTrue(body["reference_clip"]["available"])
        self.assertFalse(body["job_running"])

    def test_health_reports_not_ready_when_mlx_or_reference_clip_missing(self) -> None:
        cfg = WorkerConfig(
            ref_audio_path="/nonexistent/path/narrator_ref.wav",
            ref_text="Sample.",
        )
        app = create_worker_app(
            cfg,
            mlx_available_fn=lambda: False,
            ffmpeg_available_fn=lambda: True,
        )
        with TestClient(app) as client:
            resp = client.get("/health")

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertFalse(body["ready"])
        self.assertEqual(body["status"], "degraded")
        self.assertFalse(body["mlx_audio_available"])
        self.assertTrue(body["reference_clip"]["configured"])
        self.assertFalse(body["reference_clip"]["available"])


class TestDeepwellWorkerJobLifecycle(unittest.TestCase):
    def test_full_job_lifecycle_mp3_and_m4a_with_annotation_bundle(self) -> None:
        generate_calls: list[dict[str, object]] = []

        class FakeModel:
            sample_rate = 44100

            def generate(
                self,
                text: str,
                ref_audio=None,
                ref_text=None,
                temperature=None,
                top_p=None,
                top_k=None,
            ):
                generate_calls.append(
                    {
                        "text": text,
                        "ref_audio": ref_audio,
                        "ref_text": ref_text,
                        "temperature": temperature,
                        "top_p": top_p,
                        "top_k": top_k,
                    }
                )
                yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.5)), sample_rate=44100)

        def fake_annotator(paragraph: str, *, model_id: str, strict_retry: bool) -> str:
            if "?" in paragraph:
                return "[curious, questioning] Can an AI write this book?"
            return "[softly] It was <emphasis>very</emphasis> good."

        for codec, expected_media_type, expected_codec_name in [
            ("mp3", "audio/mpeg", "mp3"),
            ("m4a", "audio/mp4", "aac"),
        ]:
            generate_calls.clear()
            cfg = WorkerConfig(
                output_codec=codec,  # type: ignore[arg-type]
                tempo=1.25,
                chunk_pause_ms=200,
                paragraph_pause_ms=400,
                temperature=0.7,
                top_p=0.7,
                top_k=None,
                ref_audio_path=None,
                ref_text=None,
            )
            app = create_worker_app(
                cfg,
                annotator_backend=fake_annotator,
                model_loader=lambda model_id: FakeModel(),
                mlx_available_fn=lambda: True,
                ffmpeg_available_fn=lambda: True,
            )
            with TestClient(app) as client:
                submit = client.post(
                    "/jobs",
                    json={
                        "item_id": f"article-{codec}",
                        "text": "Can an AI write this book?\n\nIt was *very* good.",
                    },
                )
                self.assertEqual(submit.status_code, 202)
                submitted = submit.json()
                self.assertEqual(submitted["item_id"], f"article-{codec}")
                self.assertEqual(submitted["total_paragraphs"], 2)

                job = _wait_for_job(client, submitted["job_id"])
                self.assertEqual(job["state"], "completed", msg=str(job))
                self.assertEqual(job["completed_paragraphs"], 2)
                self.assertEqual(job["total_paragraphs"], 2)

                # Verify annotation bundle for golden dataset
                bundle = job["annotation_bundle"]
                self.assertEqual(
                    bundle["source_text"],
                    "Can an AI write this book?\n\nIt was *very* good.",
                )
                self.assertEqual(
                    bundle["annotated_text"],
                    "[curious, questioning] Can an AI write this book?\n\n[softly] It was <emphasis>very</emphasis> good.",
                )
                self.assertEqual(bundle["annotator_model"], cfg.annotator_model_id)
                self.assertEqual(bundle["prompt_version"], cfg.annotator_prompt_version)
                self.assertEqual(bundle["fish_settings"]["tempo"], 1.25)
                self.assertEqual(bundle["fish_settings"]["temperature"], 0.7)
                self.assertEqual(bundle["fish_settings"]["top_p"], 0.7)
                self.assertIsNone(bundle["fish_settings"]["top_k"])
                self.assertFalse(bundle["paragraphs"][0]["used_fallback"])
                self.assertFalse(bundle["paragraphs"][1]["used_fallback"])

                # Verify Drama 3 received uncapped top_k (None) and no raw asterisks
                self.assertEqual(len(generate_calls), 2)
                for call in generate_calls:
                    self.assertNotIn("*", str(call["text"]))
                    self.assertIsNone(call["top_k"])
                    self.assertEqual(call["temperature"], 0.7)
                    self.assertEqual(call["top_p"], 0.7)

                # Verify stitched audio download and container validity via ffprobe
                audio_resp = client.get(job["audio"]["download_url"])
                self.assertEqual(audio_resp.status_code, 200)
                self.assertEqual(audio_resp.headers["content-type"], expected_media_type)
                info = _ffprobe_info(audio_resp.content, f".{codec}")
                self.assertEqual(info["streams"][0]["codec_name"], expected_codec_name)

                # Verify per-paragraph audio downloads
                self.assertEqual(len(job["audio"]["paragraph_urls"]), 2)
                p0_resp = client.get(job["audio"]["paragraph_urls"][0])
                self.assertEqual(p0_resp.status_code, 200)
                self.assertEqual(p0_resp.headers["content-type"], expected_media_type)
                p0_info = _ffprobe_info(p0_resp.content, f".{codec}")
                self.assertEqual(p0_info["streams"][0]["codec_name"], expected_codec_name)

    def test_verbatim_guard_retries_once_then_falls_back_cleanly(self) -> None:
        annotator_calls: list[tuple[str, bool]] = []
        spoken_prompts: list[str] = []

        class FakeModel:
            sample_rate = 44100

            def generate(self, text: str, **kwargs):
                spoken_prompts.append(text)
                yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.25)), sample_rate=44100)

        def flaky_annotator(paragraph: str, *, model_id: str, strict_retry: bool) -> str:
            annotator_calls.append((paragraph, strict_retry))
            if "recovers" in paragraph:
                if not strict_retry:
                    # Mutated word on first try -> triggers retry
                    return "[warm] First paragraph *fails* once."
                # Exact verbatim words on strict retry -> accepted
                return "[warm] First paragraph <emphasis>recovers</emphasis> once."
            # Always hallucinates a word on paragraph 2 -> falls back to clean unannotated text
            return "[calm] Second paragraph adds an extra hallucinated word."

        cfg = WorkerConfig(sentence_cue_enabled=False)
        app = create_worker_app(
            cfg,
            annotator_backend=flaky_annotator,
            model_loader=lambda model_id: FakeModel(),
            mlx_available_fn=lambda: True,
            ffmpeg_available_fn=lambda: True,
        )
        with TestClient(app) as client:
            submit = client.post(
                "/jobs",
                json={
                    "item_id": "verbatim-test",
                    "paragraphs": [
                        "First paragraph *recovers* once.",
                        "Second paragraph **stays** verbatim.",
                    ],
                },
            )
            self.assertEqual(submit.status_code, 202)
            job = _wait_for_job(client, submit.json()["job_id"])

        self.assertEqual(job["state"], "completed")
        bundle = job["annotation_bundle"]
        p0, p1 = bundle["paragraphs"]

        self.assertFalse(p0["used_fallback"])
        self.assertEqual(p0["attempts"], 2)
        self.assertEqual(p0["annotated_text"], "[warm] First paragraph <emphasis>recovers</emphasis> once.")

        self.assertTrue(p1["used_fallback"])
        self.assertEqual(p1["fallback_reason"], "verbatim_mismatch")
        self.assertEqual(p1["attempts"], 2)
        self.assertEqual(p1["annotated_text"], "Second paragraph stays verbatim.")
        self.assertEqual(spoken_prompts[1], "Second paragraph stays verbatim.")

    def test_tempo_uncompressed_pauses_and_abbreviation_safe_sentence_cues(self) -> None:
        prompts_seen: list[str] = []

        class MultiChunkModel:
            sample_rate = 44100

            def generate(self, text: str, **kwargs):
                prompts_seen.append(text)
                if len(prompts_seen) % 2 == 1:
                    # Paragraph 1 yields two 0.5s chunks (so 1 chunk pause between them)
                    yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.5)), sample_rate=44100)
                    yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.5)), sample_rate=44100)
                else:
                    # Paragraph 2 yields one 0.5s chunk
                    yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.5)), sample_rate=44100)

        def passthrough_annotator(paragraph: str, *, model_id: str, strict_retry: bool) -> str:
            return paragraph

        # 1.25x tempo: 3 x (0.5 / 1.25 = 0.4s) speech + 0.2s chunk pause + 0.4s paragraph pause = 1.8s
        cfg_fast = WorkerConfig(
            tempo=1.25,
            chunk_pause_ms=200,
            paragraph_pause_ms=400,
            sentence_cue_enabled=True,
            sentence_cue="[pause]",
            output_codec="mp3",
        )
        app_fast = create_worker_app(
            cfg_fast,
            annotator_backend=passthrough_annotator,
            model_loader=lambda model_id: MultiChunkModel(),
            mlx_available_fn=lambda: True,
            ffmpeg_available_fn=lambda: True,
        )
        with TestClient(app_fast) as client:
            resp = client.post(
                "/jobs",
                json={
                    "item_id": "pacing-fast",
                    "paragraphs": [
                        "Dr. Smith tested e.g. Python. It worked well.",
                        "Next paragraph here.",
                    ],
                },
            )
            job_fast = _wait_for_job(client, resp.json()["job_id"])
            audio_fast = client.get(job_fast["audio"]["download_url"]).content

        self.assertEqual(job_fast["state"], "completed")
        self.assertEqual(
            prompts_seen[0],
            "Dr. Smith tested e.g. Python. [pause] It worked well.",
        )
        fast_dur = float(_ffprobe_info(audio_fast, ".mp3")["format"]["duration"])
        self.assertAlmostEqual(fast_dur, 1.8, delta=0.12)

        # 1.0x tempo: 3 x 0.5s speech + 0.2s chunk pause + 0.4s paragraph pause = 2.1s
        cfg_normal = WorkerConfig(
            tempo=1.0,
            chunk_pause_ms=200,
            paragraph_pause_ms=400,
            sentence_cue_enabled=False,
            output_codec="mp3",
        )
        app_normal = create_worker_app(
            cfg_normal,
            annotator_backend=passthrough_annotator,
            model_loader=lambda model_id: MultiChunkModel(),
            mlx_available_fn=lambda: True,
            ffmpeg_available_fn=lambda: True,
        )
        with TestClient(app_normal) as client:
            resp = client.post(
                "/jobs",
                json={
                    "item_id": "pacing-normal",
                    "paragraphs": ["First paragraph.", "Second paragraph."],
                },
            )
            job_normal = _wait_for_job(client, resp.json()["job_id"])
            audio_normal = client.get(job_normal["audio"]["download_url"]).content

        normal_dur = float(_ffprobe_info(audio_normal, ".mp3")["format"]["duration"])
        self.assertAlmostEqual(normal_dur, 2.1, delta=0.12)
        self.assertGreater(normal_dur - fast_dur, 0.2)

    def test_concurrent_submissions_execute_strictly_sequentially_and_clear_cache(self) -> None:
        in_generate = threading.Event()
        release_first = threading.Event()
        active_count = 0
        max_concurrent = 0
        active_lock = threading.Lock()
        cache_clears = 0

        def count_cache_clear() -> None:
            nonlocal cache_clears
            cache_clears += 1

        class BlockingModel:
            sample_rate = 44100

            def generate(self, text: str, **kwargs):
                nonlocal active_count, max_concurrent
                with active_lock:
                    active_count += 1
                    max_concurrent = max(max_concurrent, active_count)
                try:
                    if "Job one" in text:
                        in_generate.set()
                        release_first.wait(timeout=5.0)
                    yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.2)), sample_rate=44100)
                finally:
                    with active_lock:
                        active_count -= 1

        cfg = WorkerConfig(annotation_enabled=False, sentence_cue_enabled=False)
        app = create_worker_app(
            cfg,
            annotator_backend=lambda p, **kw: p,
            model_loader=lambda model_id: BlockingModel(),
            cache_clear_fn=count_cache_clear,
            mlx_available_fn=lambda: True,
            ffmpeg_available_fn=lambda: True,
        )
        with TestClient(app) as client:
            r1 = client.post("/jobs", json={"item_id": "job-1", "paragraphs": ["Job one text."]})
            self.assertEqual(r1.status_code, 202)
            self.assertTrue(in_generate.wait(timeout=5.0))

            r2 = client.post("/jobs", json={"item_id": "job-2", "paragraphs": ["Job two text."]})
            self.assertEqual(r2.status_code, 202)

            # While job 1 is blocked inside MLX generate, health reports busy and job 2 stays queued
            health = client.get("/health").json()
            self.assertTrue(health["job_running"])
            self.assertEqual(health["active_job_id"], r1.json()["job_id"])
            self.assertEqual(health["queued_jobs"], 1)
            self.assertEqual(client.get(f"/jobs/{r2.json()['job_id']}").json()["state"], "queued")

            release_first.set()
            j1 = _wait_for_job(client, r1.json()["job_id"])
            j2 = _wait_for_job(client, r2.json()["job_id"])

        self.assertEqual(j1["state"], "completed")
        self.assertEqual(j2["state"], "completed")
        self.assertEqual(max_concurrent, 1)
        # Cleared after each paragraph (2) and after each job (2)
        self.assertGreaterEqual(cache_clears, 4)

    def test_failed_job_reports_error_and_worker_recovers_for_next_job(self) -> None:
        class FlakyModel:
            sample_rate = 44100

            def generate(self, text: str, **kwargs):
                if "boom" in text:
                    raise RuntimeError("simulated MLX failure")
                yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.2)), sample_rate=44100)

        cfg = WorkerConfig(annotation_enabled=False, sentence_cue_enabled=False)
        app = create_worker_app(
            cfg,
            annotator_backend=lambda p, **kw: p,
            model_loader=lambda model_id: FlakyModel(),
            mlx_available_fn=lambda: True,
            ffmpeg_available_fn=lambda: True,
        )
        with TestClient(app) as client:
            bad = client.post("/jobs", json={"item_id": "empty", "text": "   "})
            self.assertEqual(bad.status_code, 422)
            self.assertEqual(client.get("/jobs/missing-id").status_code, 404)

            r1 = client.post("/jobs", json={"item_id": "fail-1", "paragraphs": ["trigger boom"]})
            j1 = _wait_for_job(client, r1.json()["job_id"])
            self.assertEqual(j1["state"], "failed")
            self.assertIn("simulated MLX failure", j1["error"])
            self.assertEqual(client.get(f"/jobs/{j1['job_id']}/audio").status_code, 409)

            r2 = client.post("/jobs", json={"item_id": "ok-2", "paragraphs": ["Clean recovery."]})
            j2 = _wait_for_job(client, r2.json()["job_id"])
            self.assertEqual(j2["state"], "completed")


class TestDeepwellWorkerConfig(unittest.TestCase):
    def test_load_worker_config_from_json_and_reject_non_loopback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "worker.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "port": 8799,
                        "tempo": 1.15,
                        "output_codec": "m4a",
                        "audio_bitrate_kbps": 160,
                        "annotator_model_id": "gemini-2.5-flash-lite",
                    }
                ),
                encoding="utf-8",
            )
            loaded = load_worker_config(cfg_path)
            self.assertEqual(loaded.host, "127.0.0.1")
            self.assertEqual(loaded.port, 8799)
            self.assertEqual(loaded.tempo, 1.15)
            self.assertEqual(loaded.output_codec, "m4a")
            self.assertEqual(loaded.audio_bitrate_kbps, 160)
            self.assertEqual(loaded.annotator_model_id, "gemini-2.5-flash-lite")

        with self.assertRaises(ValueError):
            WorkerConfig(host="0.0.0.0")


if __name__ == "__main__":
    unittest.main()
