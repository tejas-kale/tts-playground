"""End-to-end HTTP seam tests for the isolated Deepwell local Fish Audio Drama 3 worker."""

from __future__ import annotations

import contextlib
import gc
import io
import json
import math
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import weakref
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

from starlette.testclient import TestClient

from tts_playground.deepwell_worker.app import create_worker_app
from tts_playground.deepwell_worker.config import WorkerConfig, load_worker_config
from tts_playground.deepwell_worker.jobs import SleepInhibitor
from tts_playground.deepwell_worker.synthesizer import FishDramaSynthesizer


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
    return json.loads(proc.stdout)


def _wait_for_job(client: TestClient, job_id: str, timeout: float = 10.0) -> dict[str, object]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/jobs/{job_id}")
        assert resp.status_code == 200
        payload = resp.json()
        if payload["state"] in ("completed", "failed", "cancelled"):
            return payload
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


class _WorkerTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.ref_clip = Path(self._tmp.name) / "narrator_ref.wav"
        self.ref_clip.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
        self.ref_text = "Every great system starts small."

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _config(self, **overrides: object) -> WorkerConfig:
        base: dict[str, object] = {
            "ref_audio_path": str(self.ref_clip),
            "ref_text": self.ref_text,
        }
        base.update(overrides)
        return WorkerConfig(**base)  # type: ignore[arg-type]


class TestDeepwellWorkerHealth(_WorkerTestBase):
    def test_health_reports_ready_when_mlx_ffmpeg_and_reference_pair_are_usable(self) -> None:
        cfg = self._config()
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
        self.assertEqual(body["model_id"], "mlx-community/fish-audio-drama-3-4bit")
        self.assertNotIn("annotator_model_id", body)
        self.assertTrue(body["mlx_audio_available"])
        self.assertTrue(body["ffmpeg_available"])
        self.assertTrue(body["reference_clip"]["configured"])
        self.assertTrue(body["reference_clip"]["available"])
        self.assertTrue(body["reference_clip"]["transcript_configured"])
        self.assertTrue(body["reference_clip"]["ready"])
        self.assertTrue(body["reference_clip_ready"])
        self.assertFalse(body["job_running"])
        self.assertFalse(body["busy"])

    def test_health_and_job_submission_require_both_reference_clip_and_transcript(self) -> None:
        cases = [
            ("neither configured", WorkerConfig(ref_audio_path=None, ref_text=None)),
            ("missing clip file", WorkerConfig(ref_audio_path="/nonexistent/ref.wav", ref_text="Sample.")),
            ("missing transcript", WorkerConfig(ref_audio_path=str(self.ref_clip), ref_text="   ")),
        ]
        for label, cfg in cases:
            with self.subTest(label=label):
                app = create_worker_app(
                    cfg,
                    mlx_available_fn=lambda: True,
                    ffmpeg_available_fn=lambda: True,
                )
                with TestClient(app) as client:
                    health = client.get("/health").json()
                    self.assertFalse(health["ready"])
                    self.assertEqual(health["status"], "degraded")
                    self.assertFalse(health["reference_clip"]["ready"])
                    self.assertFalse(health["reference_clip_ready"])
                    self.assertFalse(health["busy"])

                    submit = client.post(
                        "/jobs",
                        json={"item_id": "blocked-job", "text": "Hello world."},
                    )
                    self.assertEqual(submit.status_code, 503)


class TestDeepwellWorkerJobLifecycle(_WorkerTestBase):
    def test_job_voice_is_scoped_to_one_submission(self):
        from unittest.mock import patch
        from tts_playground.deepwell_worker import app as worker_app

        references = []

        class RecordingModel:
            sample_rate = 44100

            def generate(self, text, ref_audio=None, **kwargs):
                references.append(ref_audio)
                yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.5)), sample_rate=44100)

        folder = self.ref_clip.parent
        for slug in ("helen_taylor", "phil_benson"):
            (folder / f"{slug}.wav").write_bytes(self.ref_clip.read_bytes())
        (folder / "manifest.json").write_bytes((worker_app.VOICE_FOLDER / "manifest.json").read_bytes())
        app = create_worker_app(self._config(), model_loader=lambda _: RecordingModel(),
                                mlx_available_fn=lambda: True, ffmpeg_available_fn=lambda: True)
        with patch.object(worker_app, "VOICE_FOLDER", folder), TestClient(app) as client:
            for voice in ("helen_taylor", "phil_benson", None):
                payload = {"item_id": "article", "text": "Hello."}
                if voice:
                    payload["voice"] = voice
                reply = client.post("/jobs", json=payload)
                assert reply.status_code == 202
                _wait_for_job(client, reply.json()["job_id"])
        assert references == [str(folder / "helen_taylor.wav"), str(folder / "phil_benson.wav"), str(self.ref_clip)]

    def test_full_job_lifecycle_mp3_and_m4a_preserves_drama3_tags_and_unicode_item_id(self) -> None:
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

        pre_annotated_text = (
            "[curious, questioning] Can an AI write this book?\n\n"
            "[softly] It was *<emphasis>very</emphasis>* good."
        )

        for codec, expected_media_type, expected_codec_name, item_id in [
            ("mp3", "audio/mpeg", "mp3", "article-mp3"),
            ("m4a", "audio/mp4", "aac", "東京"),
        ]:
            generate_calls.clear()
            cfg = self._config(
                output_codec=codec,
                tempo=1.25,
                chunk_pause_ms=200,
                paragraph_pause_ms=400,
                temperature=0.7,
                top_p=0.7,
                top_k=None,
            )
            app = create_worker_app(
                cfg,
                model_loader=lambda model_id: FakeModel(),
                mlx_available_fn=lambda: True,
                ffmpeg_available_fn=lambda: True,
            )
            with TestClient(app) as client:
                submit = client.post(
                    "/jobs",
                    json={
                        "item_id": item_id,
                        "title": f"Article {item_id}",
                        "text": pre_annotated_text,
                    },
                )
                self.assertEqual(submit.status_code, 202)
                submitted = submit.json()
                self.assertEqual(submitted["item_id"], item_id)
                self.assertEqual(submitted["status"], submitted["state"])
                self.assertEqual(submitted["total_paragraphs"], 2)

                job = _wait_for_job(client, submitted["job_id"])
                self.assertEqual(job["state"], "completed", msg=str(job))
                self.assertEqual(job["status"], "completed", msg=str(job))
                self.assertEqual(job["completed_paragraphs"], 2)
                self.assertEqual(job["total_paragraphs"], 2)
                self.assertIsNone(job["error"])
                self.assertEqual(job["audio_url"], f"/jobs/{submitted['job_id']}/audio")
                self.assertEqual(job["audio_format"], codec)
                self.assertEqual(job["fish_settings"]["tempo"], 1.25)
                self.assertEqual(job["fish_settings"]["temperature"], 0.7)
                self.assertEqual(job["fish_settings"]["top_p"], 0.7)
                self.assertIsNone(job["fish_settings"]["top_k"])

                # Verify Drama 3 received pre-annotated cues, narrator ref, uncapped top_k, and no asterisks
                self.assertEqual(len(generate_calls), 2)
                self.assertEqual(
                    generate_calls[0]["text"],
                    "[curious, questioning] Can an AI write this book?",
                )
                self.assertEqual(
                    generate_calls[1]["text"],
                    "[softly] It was <emphasis>very</emphasis> good.",
                )
                for call in generate_calls:
                    self.assertNotIn("*", str(call["text"]))
                    self.assertEqual(call["ref_audio"], str(self.ref_clip))
                    self.assertEqual(call["ref_text"], self.ref_text)
                    self.assertIsNone(call["top_k"])
                    self.assertEqual(call["temperature"], 0.7)
                    self.assertEqual(call["top_p"], 0.7)

                # Verify stitched audio download (including Unicode item_id) and container validity
                audio_resp = client.get(job["audio"]["download_url"])
                self.assertEqual(audio_resp.status_code, 200)
                self.assertEqual(audio_resp.headers["content-type"], expected_media_type)
                self.assertIn("filename*=UTF-8''", audio_resp.headers["content-disposition"])
                info = _ffprobe_info(audio_resp.content, f".{codec}")
                self.assertEqual(info["streams"][0]["codec_name"], expected_codec_name)

                # Verify per-paragraph audio downloads
                self.assertEqual(len(job["audio"]["paragraph_urls"]), 2)
                p0_resp = client.get(job["audio"]["paragraph_urls"][0])
                self.assertEqual(p0_resp.status_code, 200)
                self.assertEqual(p0_resp.headers["content-type"], expected_media_type)
                p0_info = _ffprobe_info(p0_resp.content, f".{codec}")
                self.assertEqual(p0_info["streams"][0]["codec_name"], expected_codec_name)

    def test_tempo_uncompressed_pauses_and_sentence_cues_with_abbreviations_and_tags(self) -> None:
        prompts_seen: list[str] = []

        class MultiChunkModel:
            sample_rate = 44100

            def generate(self, text: str, **kwargs):
                prompts_seen.append(text)
                if len(prompts_seen) % 2 == 1:
                    yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.5)), sample_rate=44100)
                    yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.5)), sample_rate=44100)
                else:
                    yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.5)), sample_rate=44100)

        # 1.25x tempo: 3 x (0.5 / 1.25 = 0.4s) speech + 0.2s chunk pause + 0.4s paragraph pause = 1.8s
        cfg_fast = self._config(
            tempo=1.25,
            chunk_pause_ms=200,
            paragraph_pause_ms=400,
            sentence_cue_enabled=True,
            sentence_cue="[pause]",
            output_codec="mp3",
        )
        app_fast = create_worker_app(
            cfg_fast,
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
                        "Dr. Smith tested e.g. Python. That was <emphasis>excellent.</emphasis> Then we left.",
                        "Next paragraph here.",
                    ],
                },
            )
            job_fast = _wait_for_job(client, resp.json()["job_id"])
            audio_fast = client.get(job_fast["audio"]["download_url"]).content

        self.assertEqual(job_fast["state"], "completed")
        self.assertEqual(
            prompts_seen[0],
            "Dr. Smith tested e.g. Python. [pause] That was <emphasis>excellent.</emphasis> [pause] Then we left.",
        )
        fast_dur = float(_ffprobe_info(audio_fast, ".mp3")["format"]["duration"])
        self.assertAlmostEqual(fast_dur, 1.8, delta=0.12)

        # 1.0x tempo: 3 x 0.5s speech + 0.2s chunk pause + 0.4s paragraph pause = 2.1s
        cfg_normal = self._config(
            tempo=1.0,
            chunk_pause_ms=200,
            paragraph_pause_ms=400,
            sentence_cue_enabled=False,
            output_codec="mp3",
        )
        app_normal = create_worker_app(
            cfg_normal,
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

        cfg = self._config(sentence_cue_enabled=False)
        app = create_worker_app(
            cfg,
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

            health = client.get("/health").json()
            self.assertTrue(health["job_running"])
            self.assertTrue(health["busy"])
            self.assertEqual(health["active_job_id"], r1.json()["job_id"])
            self.assertEqual(health["queued_jobs"], 1)
            queued_job = client.get(f"/jobs/{r2.json()['job_id']}").json()
            self.assertEqual(queued_job["state"], "queued")
            self.assertEqual(queued_job["status"], "queued")

            release_first.set()
            j1 = _wait_for_job(client, r1.json()["job_id"])
            j2 = _wait_for_job(client, r2.json()["job_id"])

        self.assertEqual(j1["state"], "completed")
        self.assertEqual(j2["state"], "completed")
        self.assertEqual(max_concurrent, 1)
        self.assertGreaterEqual(cache_clears, 4)

    def test_completed_job_retention_is_bounded_and_evicts_oldest(self) -> None:
        class FastModel:
            sample_rate = 44100

            def generate(self, text: str, **kwargs):
                yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.15)), sample_rate=44100)

        cfg = self._config(
            sentence_cue_enabled=False,
            max_retained_jobs=2,
        )
        app = create_worker_app(
            cfg,
            model_loader=lambda model_id: FastModel(),
            mlx_available_fn=lambda: True,
            ffmpeg_available_fn=lambda: True,
        )
        with TestClient(app) as client:
            job_ids: list[str] = []
            for idx in range(3):
                resp = client.post(
                    "/jobs",
                    json={"item_id": f"batch-{idx}", "paragraphs": [f"Paragraph {idx}."]},
                )
                self.assertEqual(resp.status_code, 202)
                jid = resp.json()["job_id"]
                job_ids.append(jid)
                self.assertEqual(_wait_for_job(client, jid)["state"], "completed")

            # Oldest job evicted, newest 2 remain downloadable
            self.assertEqual(client.get(f"/jobs/{job_ids[0]}").status_code, 404)
            self.assertEqual(client.get(f"/jobs/{job_ids[1]}/audio").status_code, 200)
            self.assertEqual(client.get(f"/jobs/{job_ids[2]}/audio").status_code, 200)

    def test_failed_job_reports_error_and_worker_recovers_for_next_job(self) -> None:
        class FlakyModel:
            sample_rate = 44100

            def generate(self, text: str, **kwargs):
                if "boom" in text:
                    raise RuntimeError("simulated MLX failure")
                yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.2)), sample_rate=44100)

        cfg = self._config(sentence_cue_enabled=False)
        app = create_worker_app(
            cfg,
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
            self.assertEqual(j1["status"], "failed")
            self.assertIn("simulated MLX failure", j1["error"])
            self.assertEqual(client.get(f"/jobs/{j1['job_id']}/audio").status_code, 409)

            r2 = client.post("/jobs", json={"item_id": "ok-2", "paragraphs": ["Clean recovery."]})
            j2 = _wait_for_job(client, r2.json()["job_id"])
            self.assertEqual(j2["state"], "completed")

    def test_delete_cancels_queued_job_before_it_starts_and_returns_404_for_unknown(self) -> None:
        in_first = threading.Event()
        release_first = threading.Event()
        rendered_texts: list[str] = []

        class BlockingModel:
            sample_rate = 44100

            def generate(self, text: str, **kwargs):
                rendered_texts.append(text)
                if "First job" in text:
                    in_first.set()
                    release_first.wait(timeout=5.0)
                yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.15)), sample_rate=44100)

        cfg = self._config(sentence_cue_enabled=False)
        app = create_worker_app(
            cfg,
            model_loader=lambda model_id: BlockingModel(),
            mlx_available_fn=lambda: True,
            ffmpeg_available_fn=lambda: True,
        )
        with TestClient(app) as client:
            self.assertEqual(client.delete("/jobs/does-not-exist").status_code, 404)

            r1 = client.post("/jobs", json={"item_id": "first", "paragraphs": ["First job text."]})
            self.assertEqual(r1.status_code, 202)
            self.assertTrue(in_first.wait(timeout=5.0))

            r2 = client.post("/jobs", json={"item_id": "queued-cancel", "paragraphs": ["Should never render."]})
            self.assertEqual(r2.status_code, 202)
            j2_id = r2.json()["job_id"]

            r3 = client.post("/jobs", json={"item_id": "third", "paragraphs": ["Third job text."]})
            self.assertEqual(r3.status_code, 202)

            cancel_resp = client.delete(f"/jobs/{j2_id}")
            self.assertEqual(cancel_resp.status_code, 200)
            self.assertEqual(cancel_resp.json()["status"], "cancelled")
            self.assertEqual(cancel_resp.json()["state"], "cancelled")

            j2_immediate = client.get(f"/jobs/{j2_id}").json()
            self.assertEqual(j2_immediate["status"], "cancelled")
            self.assertEqual(j2_immediate["state"], "cancelled")

            release_first.set()
            j1 = _wait_for_job(client, r1.json()["job_id"])
            j3 = _wait_for_job(client, r3.json()["job_id"])

        self.assertEqual(j1["status"], "completed")
        self.assertEqual(j3["status"], "completed")
        self.assertEqual(rendered_texts, ["First job text.", "Third job text."])

    def test_delete_cancels_active_multi_paragraph_job_between_paragraphs_and_clears_cache(self) -> None:
        in_first_para = threading.Event()
        release_first_para = threading.Event()
        rendered_texts: list[str] = []
        cache_clears = 0

        def count_cache_clear() -> None:
            nonlocal cache_clears
            cache_clears += 1

        class MultiParaBlockingModel:
            sample_rate = 44100

            def generate(self, text: str, **kwargs):
                rendered_texts.append(text)
                if "Paragraph one" in text:
                    in_first_para.set()
                    release_first_para.wait(timeout=5.0)
                yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.15)), sample_rate=44100)

        cfg = self._config(sentence_cue_enabled=False)
        app = create_worker_app(
            cfg,
            model_loader=lambda model_id: MultiParaBlockingModel(),
            cache_clear_fn=count_cache_clear,
            mlx_available_fn=lambda: True,
            ffmpeg_available_fn=lambda: True,
        )
        with TestClient(app) as client:
            r1 = client.post(
                "/jobs",
                json={
                    "item_id": "cancel-mid-run",
                    "paragraphs": ["Paragraph one.", "Paragraph two.", "Paragraph three."],
                },
            )
            self.assertEqual(r1.status_code, 202)
            j1_id = r1.json()["job_id"]
            self.assertTrue(in_first_para.wait(timeout=5.0))

            cancel_resp = client.delete(f"/jobs/{j1_id}")
            self.assertEqual(cancel_resp.status_code, 200)

            release_first_para.set()
            j1 = _wait_for_job(client, j1_id)
            self.assertEqual(j1["status"], "cancelled")
            self.assertEqual(j1["state"], "cancelled")
            self.assertEqual(j1["completed_paragraphs"], 1)
            self.assertEqual(client.get(f"/jobs/{j1_id}/audio").status_code, 409)

            # Worker should still process subsequent jobs cleanly
            r2 = client.post("/jobs", json={"item_id": "after-cancel", "paragraphs": ["After cancel."]})
            j2 = _wait_for_job(client, r2.json()["job_id"])
            self.assertEqual(j2["status"], "completed")

        self.assertEqual(rendered_texts, ["Paragraph one.", "After cancel."])
        # At least 2 cache clears for cancelled job (paragraph + job finally) plus 2 for next job
        self.assertGreaterEqual(cache_clears, 4)

    def test_stdout_progress_logging_covers_lifecycle_cancellation_and_failure(self) -> None:
        class MixedModel:
            sample_rate = 44100

            def generate(self, text: str, **kwargs):
                if "boom" in text:
                    raise RuntimeError("synthesis exploded")
                yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.2)), sample_rate=44100)

        in_cancel_para = threading.Event()
        release_cancel_para = threading.Event()

        class BlockingCancelModel:
            sample_rate = 44100

            def generate(self, text: str, **kwargs):
                if "Hold para 1" in text:
                    in_cancel_para.set()
                    release_cancel_para.wait(timeout=5.0)
                yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.15)), sample_rate=44100)

        buf = io.StringIO()
        cfg = self._config(sentence_cue_enabled=False, output_codec="mp3")
        app = create_worker_app(
            cfg,
            model_loader=lambda model_id: MixedModel(),
            mlx_available_fn=lambda: True,
            ffmpeg_available_fn=lambda: True,
        )
        with contextlib.redirect_stdout(buf):
            with TestClient(app) as client:
                r_ok = client.post(
                    "/jobs",
                    json={
                        "item_id": "log-item-1",
                        "title": "My Essay",
                        "paragraphs": ["First paragraph.", "Second paragraph."],
                    },
                )
                ok_id = r_ok.json()["job_id"]
                self.assertEqual(_wait_for_job(client, ok_id)["status"], "completed")

                r_fail = client.post(
                    "/jobs",
                    json={
                        "item_id": "log-fail-1",
                        "title": "Broken Essay",
                        "paragraphs": ["trigger boom"],
                    },
                )
                fail_id = r_fail.json()["job_id"]
                self.assertEqual(_wait_for_job(client, fail_id)["status"], "failed")

        cancel_buf = io.StringIO()
        cancel_app = create_worker_app(
            cfg,
            model_loader=lambda model_id: BlockingCancelModel(),
            mlx_available_fn=lambda: True,
            ffmpeg_available_fn=lambda: True,
        )
        with contextlib.redirect_stdout(cancel_buf):
            with TestClient(cancel_app) as client:
                r_cancel = client.post(
                    "/jobs",
                    json={
                        "item_id": "log-cancel-1",
                        "title": "Cancelled Essay",
                        "paragraphs": ["Hold para 1.", "Skipped para 2."],
                    },
                )
                cancel_id = r_cancel.json()["job_id"]
                self.assertTrue(in_cancel_para.wait(timeout=5.0))
                self.assertEqual(client.delete(f"/jobs/{cancel_id}").status_code, 200)
                release_cancel_para.set()
                self.assertEqual(_wait_for_job(client, cancel_id)["status"], "cancelled")

        lines = buf.getvalue().splitlines()
        self.assertTrue(
            any(f"Loading model {cfg.fish_model_id}" in line for line in lines),
            msg=lines,
        )
        self.assertTrue(
            any(
                f"Loaded model {cfg.fish_model_id}" in line and re.search(r"in \d+\.\d+s", line)
                for line in lines
            ),
            msg=lines,
        )

        ok_lines = [line for line in lines if ok_id in line]
        self.assertTrue(
            any(
                "queued" in line
                and "item_id=log-item-1" in line
                and "My Essay" in line
                and "paragraphs=2" in line
                for line in ok_lines
            ),
            msg=ok_lines,
        )
        self.assertTrue(
            any(
                "started" in line
                and "item_id=log-item-1" in line
                and "My Essay" in line
                and "paragraphs=2" in line
                for line in ok_lines
            ),
            msg=ok_lines,
        )
        self.assertTrue(
            any("paragraph 1/2" in line and re.search(r"in \d+\.\d+s", line) for line in ok_lines),
            msg=ok_lines,
        )
        self.assertTrue(
            any("paragraph 2/2" in line and re.search(r"in \d+\.\d+s", line) for line in ok_lines),
            msg=ok_lines,
        )
        self.assertTrue(
            any("encoding started" in line and "codec=mp3" in line for line in ok_lines),
            msg=ok_lines,
        )
        self.assertTrue(
            any(
                "encoding finished" in line
                and "codec=mp3" in line
                and re.search(r"duration=\d+\.\d+s", line)
                and re.search(r"size=\d+ bytes", line)
                for line in ok_lines
            ),
            msg=ok_lines,
        )

        fail_lines = [line for line in lines if fail_id in line]
        self.assertTrue(
            any("failed" in line and "synthesis exploded" in line for line in fail_lines),
            msg=fail_lines,
        )

        cancel_lines = [line for line in cancel_buf.getvalue().splitlines() if cancel_id in line]
        self.assertTrue(
            any("cancelled" in line for line in cancel_lines),
            msg=cancel_lines,
        )

    def test_job_completes_and_serves_audio_when_duration_probe_returns_none(self) -> None:
        class FastModel:
            sample_rate = 44100

            def generate(self, text: str, **kwargs):
                yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.2)), sample_rate=44100)

        buf = io.StringIO()
        cfg = self._config(sentence_cue_enabled=False, output_codec="mp3")
        app = create_worker_app(
            cfg,
            model_loader=lambda model_id: FastModel(),
            mlx_available_fn=lambda: True,
            ffmpeg_available_fn=lambda: True,
        )
        with (
            mock.patch(
                "tts_playground.deepwell_worker.jobs.probe_audio_duration_seconds",
                return_value=None,
            ),
            contextlib.redirect_stdout(buf),
            TestClient(app) as client,
        ):
            resp = client.post(
                "/jobs",
                json={"item_id": "no-ffprobe", "paragraphs": ["Hello world."]},
            )
            self.assertEqual(resp.status_code, 202)
            job_id = resp.json()["job_id"]
            job = _wait_for_job(client, job_id)
            self.assertEqual(job["status"], "completed")
            self.assertEqual(job["state"], "completed")
            self.assertIsNone(job["audio"]["duration_seconds"])
            audio_resp = client.get(job["audio_url"])
            self.assertEqual(audio_resp.status_code, 200)
            self.assertGreater(len(audio_resp.content), 0)

        lines = [line for line in buf.getvalue().splitlines() if job_id in line]
        self.assertTrue(
            any("encoding finished" in line and "duration=unknown" in line for line in lines),
            msg=lines,
        )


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
                        "max_retained_jobs": 4,
                        "model_idle_unload_seconds": 90.0,
                        "mlx_cache_limit_mb": 256,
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
            self.assertEqual(loaded.max_retained_jobs, 4)
            self.assertEqual(loaded.model_idle_unload_seconds, 90.0)
            self.assertEqual(loaded.mlx_cache_limit_mb, 256)

        defaults = WorkerConfig()
        self.assertEqual(defaults.model_idle_unload_seconds, 180.0)
        self.assertEqual(defaults.mlx_cache_limit_mb, 512)

        disabled = WorkerConfig(model_idle_unload_seconds=0, mlx_cache_limit_mb=0)
        self.assertEqual(disabled.model_idle_unload_seconds, 0)
        self.assertEqual(disabled.mlx_cache_limit_mb, 0)

        with self.assertRaises(ValueError):
            WorkerConfig(host="0.0.0.0")
        with self.assertRaises(ValueError):
            WorkerConfig(model_idle_unload_seconds=-1.0)
        with self.assertRaises(ValueError):
            WorkerConfig(mlx_cache_limit_mb=-1)


class TestFishDramaSynthesizerMemorySafeguards(_WorkerTestBase):
    def test_synthesize_paragraph_sets_cache_limit_orders_cleanup_and_logs_mlx_memory(self) -> None:
        events: list[str] = []
        result_refs: list[weakref.ref[object]] = []
        audio_refs: list[weakref.ref[object]] = []

        class _ChunkResult:
            def __init__(self, audio: _FakeArray, sample_rate: int) -> None:
                self.audio = audio
                self.sample_rate = sample_rate

        class _FakeCodec:
            def reset_streaming_state(self) -> None:
                events.append("codec_reset")

        class _StreamingModel:
            sample_rate = 44100

            def __init__(self) -> None:
                self.codec = _FakeCodec()

            def generate(self, text: str, **kwargs):
                audio = _FakeArray(_sine_samples(0.1))
                item = _ChunkResult(audio=audio, sample_rate=44100)
                audio_refs.append(weakref.ref(audio))
                result_refs.append(weakref.ref(item))
                yield item

        fake_mx = ModuleType("mlx.core")
        fake_mx.set_cache_limit = lambda limit: events.append(f"set_cache_limit:{limit}")  # type: ignore[attr-defined]
        fake_mx.clear_cache = lambda: events.append("clear_cache")  # type: ignore[attr-defined]
        fake_mx.get_active_memory = lambda: 512 * 1024 * 1024  # type: ignore[attr-defined]
        fake_mx.get_peak_memory = lambda: 1024 * 1024 * 1024  # type: ignore[attr-defined]

        real_gc_collect = gc.collect

        def tracked_gc_collect(*args, **kwargs):
            events.append("gc_collect")
            return real_gc_collect(*args, **kwargs)

        cfg = self._config(sentence_cue_enabled=False, mlx_cache_limit_mb=256)
        synth = FishDramaSynthesizer(model_loader=lambda _model_id: _StreamingModel())

        buf = io.StringIO()
        with (
            mock.patch.dict(sys.modules, {"mlx.core": fake_mx}),
            mock.patch("tts_playground.deepwell_worker.synthesizer.gc.collect", side_effect=tracked_gc_collect),
            contextlib.redirect_stdout(buf),
        ):
            wavs = synth.synthesize_paragraph("Hello world.", cfg)

        self.assertEqual(len(wavs), 1)
        self.assertEqual(
            events,
            [
                f"set_cache_limit:{256 * 1024 * 1024}",
                "codec_reset",
                "clear_cache",
                "gc_collect",
            ],
        )
        self.assertIsNone(result_refs[0]())
        self.assertIsNone(audio_refs[0]())
        output = buf.getvalue()
        self.assertIn("active=512.0 MB", output)
        self.assertIn("peak=1024.0 MB", output)

    def test_synthesize_paragraph_cleans_up_on_error_and_handles_missing_codec(self) -> None:
        events: list[str] = []

        class _FailingModel:
            sample_rate = 44100

            def __init__(self) -> None:
                self.codec = SimpleNamespace(reset_streaming_state=lambda: events.append("codec_reset"))

            def generate(self, text: str, **kwargs):
                raise RuntimeError("boom")

        class _NoCodecModel:
            sample_rate = 44100

            def generate(self, text: str, **kwargs):
                yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.1)), sample_rate=44100)

        cfg = self._config(sentence_cue_enabled=False)
        failing_synth = FishDramaSynthesizer(
            model_loader=lambda _model_id: _FailingModel(),
            cache_clear_fn=lambda: events.append("clear_cache"),
        )
        with mock.patch(
            "tts_playground.deepwell_worker.synthesizer.gc.collect",
            side_effect=lambda: events.append("gc_collect"),
        ):
            with self.assertRaises(RuntimeError):
                failing_synth.synthesize_paragraph("Hello.", cfg)

        self.assertEqual(events, ["codec_reset", "clear_cache", "gc_collect"])

        events.clear()
        no_codec_synth = FishDramaSynthesizer(
            model_loader=lambda _model_id: _NoCodecModel(),
            cache_clear_fn=lambda: events.append("clear_cache"),
        )
        with mock.patch(
            "tts_playground.deepwell_worker.synthesizer.gc.collect",
            side_effect=lambda: events.append("gc_collect"),
        ):
            wavs = no_codec_synth.synthesize_paragraph("Hello.", cfg)

        self.assertEqual(len(wavs), 1)
        self.assertEqual(events, ["clear_cache", "gc_collect"])


class _ControllableTimer:
    """Deterministic replacement for threading.Timer in idle-unload tests."""

    def __init__(self, interval: float, function, args=(), kwargs=None) -> None:
        self.interval = interval
        self.function = function
        self.args = args
        self.kwargs = kwargs or {}
        self.daemon = False
        self.started = False
        self.cancelled = False

    def start(self) -> None:
        self.started = True

    def cancel(self) -> None:
        self.cancelled = True

    def fire(self) -> None:
        self.function(*self.args, **self.kwargs)


class TestDeepwellWorkerIdleUnload(_WorkerTestBase):
    def _make_trackable_loader(self) -> tuple[list[str], list[weakref.ref[object]], object]:
        load_calls: list[str] = []
        model_refs: list[weakref.ref[object]] = []

        class _TrackableModel:
            sample_rate = 44100

            def generate(self, text: str, **kwargs):
                yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.1)), sample_rate=44100)

        def loader(model_id: str) -> _TrackableModel:
            load_calls.append(model_id)
            m = _TrackableModel()
            model_refs.append(weakref.ref(m))
            return m

        return load_calls, model_refs, loader

    def test_idle_model_unload_fires_after_inactivity_and_reloads_on_next_job(self) -> None:
        load_calls, model_refs, loader = self._make_trackable_loader()
        cache_clears = 0
        clear_lock = threading.Lock()

        def count_clear() -> None:
            nonlocal cache_clears
            with clear_lock:
                cache_clears += 1

        cfg = self._config(sentence_cue_enabled=False, model_idle_unload_seconds=0.08)
        app = create_worker_app(
            cfg,
            model_loader=loader,
            cache_clear_fn=count_clear,
            mlx_available_fn=lambda: True,
            ffmpeg_available_fn=lambda: True,
        )
        with TestClient(app) as client:
            r1 = client.post("/jobs", json={"item_id": "idle-1", "paragraphs": ["First job."]})
            self.assertEqual(_wait_for_job(client, r1.json()["job_id"])["state"], "completed")
            self.assertEqual(len(load_calls), 1)

            # Wait for idle timeout to unload the model and clear the cache
            # (1 clear from paragraph, 1 from job finally, and at least 1 from idle unload)
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                with clear_lock:
                    cleared = cache_clears >= 3
                if model_refs[0]() is None and cleared:
                    break
                time.sleep(0.02)
            self.assertIsNone(model_refs[0](), "Expected idle model to be unloaded after timeout")
            with clear_lock:
                self.assertGreaterEqual(cache_clears, 3)

            # Next job transparently reloads the model
            r2 = client.post("/jobs", json={"item_id": "idle-2", "paragraphs": ["Second job."]})
            self.assertEqual(_wait_for_job(client, r2.json()["job_id"])["state"], "completed")
            self.assertEqual(len(load_calls), 2)

    def test_new_job_before_idle_timeout_cancels_unload_and_reuses_model(self) -> None:
        load_calls, model_refs, loader = self._make_trackable_loader()
        timers: list[_ControllableTimer] = []
        timer_lock = threading.Lock()

        def fake_timer(interval: float, fn, args=(), kwargs=None) -> _ControllableTimer:
            t = _ControllableTimer(interval, fn, args=args, kwargs=kwargs)
            with timer_lock:
                timers.append(t)
            return t

        cfg = self._config(sentence_cue_enabled=False, model_idle_unload_seconds=180.0)
        with mock.patch("tts_playground.deepwell_worker.jobs.threading.Timer", side_effect=fake_timer):
            app = create_worker_app(
                cfg,
                model_loader=loader,
                mlx_available_fn=lambda: True,
                ffmpeg_available_fn=lambda: True,
            )
            with TestClient(app) as client:
                r1 = client.post("/jobs", json={"item_id": "cancel-idle-1", "paragraphs": ["First."]})
                self.assertEqual(_wait_for_job(client, r1.json()["job_id"])["state"], "completed")
                self.assertEqual(len(load_calls), 1)

                # Wait for job 1's idle timer to be scheduled
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    with timer_lock:
                        if len(timers) >= 1:
                            break
                    time.sleep(0.01)
                with timer_lock:
                    self.assertEqual(len(timers), 1)
                    first_timer = timers[0]
                self.assertTrue(first_timer.started)
                self.assertFalse(first_timer.cancelled)

                # Submitting job 2 cancels job 1's idle timer and reuses the loaded model
                r2 = client.post("/jobs", json={"item_id": "cancel-idle-2", "paragraphs": ["Second."]})
                self.assertEqual(_wait_for_job(client, r2.json()["job_id"])["state"], "completed")
                self.assertEqual(len(load_calls), 1)
                self.assertTrue(first_timer.cancelled)
                self.assertIsNotNone(model_refs[0]())

                # Wait for job 2's idle timer to be scheduled
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    with timer_lock:
                        if len(timers) >= 2:
                            break
                    time.sleep(0.01)
                with timer_lock:
                    self.assertEqual(len(timers), 2)
                    second_timer = timers[1]

                # Firing the stale callback from job 1 must NOT unload the model
                first_timer.fire()
                self.assertIsNotNone(model_refs[0]())

                # Firing the current callback from job 2 unloads the model
                second_timer.fire()
                self.assertIsNone(model_refs[0]())

    def test_idle_model_unload_disabled_when_timeout_is_zero(self) -> None:
        load_calls, model_refs, loader = self._make_trackable_loader()

        cfg = self._config(sentence_cue_enabled=False, model_idle_unload_seconds=0)
        app = create_worker_app(
            cfg,
            model_loader=loader,
            mlx_available_fn=lambda: True,
            ffmpeg_available_fn=lambda: True,
        )
        with TestClient(app) as client:
            r1 = client.post("/jobs", json={"item_id": "no-unload-1", "paragraphs": ["First."]})
            self.assertEqual(_wait_for_job(client, r1.json()["job_id"])["state"], "completed")
            time.sleep(0.1)
            self.assertIsNotNone(model_refs[0]())

            r2 = client.post("/jobs", json={"item_id": "no-unload-2", "paragraphs": ["Second."]})
            self.assertEqual(_wait_for_job(client, r2.json()["job_id"])["state"], "completed")
            self.assertEqual(len(load_calls), 1)


class _FakeProcess:
    def __init__(self) -> None:
        self.terminated = False
        self.killed = False
        self.wait_calls = 0

    def poll(self) -> int | None:
        return 0 if (self.terminated or self.killed) else None

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls += 1
        return 0


class _RecordingSleepInhibitor:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.events: list[str] = []
        self.active = False

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self.active

    def acquire(self) -> bool:
        with self._lock:
            if not self.active:
                self.active = True
                self.events.append("acquire")
            return True

    def release(self) -> None:
        with self._lock:
            if self.active:
                self.active = False
                self.events.append("release")


class TestDeepwellWorkerSleepPrevention(_WorkerTestBase):
    def test_sleep_inhibitor_spawns_caffeinate_on_macos_and_fails_open_otherwise(self) -> None:
        spawned: list[tuple[list[str], _FakeProcess]] = []

        def fake_popen(args: list[str], **kwargs) -> _FakeProcess:
            proc = _FakeProcess()
            spawned.append((list(args), proc))
            return proc

        inhibitor = SleepInhibitor(platform="darwin", popen_fn=fake_popen)
        self.assertFalse(inhibitor.is_active)
        self.assertTrue(inhibitor.acquire())
        self.assertTrue(inhibitor.is_active)
        self.assertEqual(len(spawned), 1)
        self.assertEqual(spawned[0][0][:2], ["caffeinate", "-i"])

        # Re-acquiring while already active does not spawn a duplicate process
        self.assertTrue(inhibitor.acquire())
        self.assertEqual(len(spawned), 1)

        inhibitor.release()
        self.assertFalse(inhibitor.is_active)
        self.assertTrue(spawned[0][1].terminated)
        self.assertEqual(spawned[0][1].wait_calls, 1)

        # Non-macOS fails open without spawning
        linux_calls: list[list[str]] = []
        linux_inhibitor = SleepInhibitor(
            platform="linux",
            popen_fn=lambda args, **kwargs: linux_calls.append(list(args)),
        )
        self.assertFalse(linux_inhibitor.acquire())
        self.assertFalse(linux_inhibitor.is_active)
        self.assertEqual(linux_calls, [])
        linux_inhibitor.release()

        # Missing caffeinate binary fails open cleanly
        def missing_popen(args: list[str], **kwargs):
            raise FileNotFoundError("caffeinate not found")

        missing_inhibitor = SleepInhibitor(platform="darwin", popen_fn=missing_popen)
        self.assertFalse(missing_inhibitor.acquire())
        self.assertFalse(missing_inhibitor.is_active)
        missing_inhibitor.release()

    def test_sleep_assertion_acquired_on_job_start_held_across_queue_and_released_when_idle(
        self,
    ) -> None:
        in_job1 = threading.Event()
        release_job1 = threading.Event()
        in_job2 = threading.Event()
        release_job2 = threading.Event()

        class _TwoJobModel:
            sample_rate = 44100

            def generate(self, text: str, **kwargs):
                if "Job one" in text:
                    in_job1.set()
                    release_job1.wait(timeout=5.0)
                elif "Job two" in text:
                    in_job2.set()
                    release_job2.wait(timeout=5.0)
                yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.1)), sample_rate=44100)

        inhibitor = _RecordingSleepInhibitor()
        cfg = self._config(sentence_cue_enabled=False)
        app = create_worker_app(
            cfg,
            model_loader=lambda _model_id: _TwoJobModel(),
            sleep_inhibitor=inhibitor,
            mlx_available_fn=lambda: True,
            ffmpeg_available_fn=lambda: True,
        )
        with TestClient(app) as client:
            self.assertFalse(inhibitor.is_active)

            r1 = client.post("/jobs", json={"item_id": "sleep-1", "paragraphs": ["Job one."]})
            self.assertTrue(in_job1.wait(timeout=5.0))
            self.assertTrue(inhibitor.is_active)

            # Queue second job while first is running
            r2 = client.post("/jobs", json={"item_id": "sleep-2", "paragraphs": ["Job two."]})
            release_job1.set()
            self.assertEqual(_wait_for_job(client, r1.json()["job_id"])["state"], "completed")

            # Sleep assertion stays held continuously into the second job
            self.assertTrue(in_job2.wait(timeout=5.0))
            self.assertTrue(inhibitor.is_active)
            self.assertEqual(inhibitor.events, ["acquire"])

            release_job2.set()
            self.assertEqual(_wait_for_job(client, r2.json()["job_id"])["state"], "completed")

            # Once the queue is idle, the sleep assertion is released
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and inhibitor.is_active:
                time.sleep(0.02)
            self.assertFalse(inhibitor.is_active)
            self.assertEqual(inhibitor.events, ["acquire", "release"])

    def test_sleep_assertion_released_on_shutdown(self) -> None:
        in_job = threading.Event()
        release_job = threading.Event()

        class _BlockingModel:
            sample_rate = 44100

            def generate(self, text: str, **kwargs):
                in_job.set()
                release_job.wait(timeout=5.0)
                yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.1)), sample_rate=44100)

        inhibitor = _RecordingSleepInhibitor()
        cfg = self._config(sentence_cue_enabled=False)
        app = create_worker_app(
            cfg,
            model_loader=lambda _model_id: _BlockingModel(),
            sleep_inhibitor=inhibitor,
            mlx_available_fn=lambda: True,
            ffmpeg_available_fn=lambda: True,
        )
        try:
            with TestClient(app) as client:
                client.post("/jobs", json={"item_id": "shutdown-sleep", "paragraphs": ["Hold."]})
                self.assertTrue(in_job.wait(timeout=5.0))
                self.assertTrue(inhibitor.is_active)
                # Shut down with a long join timeout while the job is still blocked;
                # sleep assertion must be released immediately before join() finishes.
                shutdown_thread = threading.Thread(
                    target=app.state.job_manager.shutdown,
                    kwargs={"timeout": 5.0},
                )
                shutdown_thread.start()
                deadline = time.monotonic() + 1.0
                while time.monotonic() < deadline and inhibitor.is_active:
                    time.sleep(0.01)
                self.assertFalse(inhibitor.is_active)
                self.assertTrue(shutdown_thread.is_alive())
                self.assertEqual(inhibitor.events, ["acquire", "release"])
                release_job.set()
                shutdown_thread.join(timeout=5.0)
        finally:
            release_job.set()

    def test_cache_clear_failure_still_clears_active_job_unloads_idle_model_and_releases_sleep(
        self,
    ) -> None:
        model_refs: list[weakref.ref[object]] = []
        clear_attempts = 0

        class _FastModel:
            sample_rate = 44100

            def generate(self, text: str, **kwargs):
                yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.1)), sample_rate=44100)

        def loader(_model_id: str) -> _FastModel:
            m = _FastModel()
            model_refs.append(weakref.ref(m))
            return m

        def flaky_cache_clear() -> None:
            nonlocal clear_attempts
            clear_attempts += 1
            if clear_attempts <= 2:
                raise RuntimeError("simulated cache clear error")

        inhibitor = _RecordingSleepInhibitor()
        cfg = self._config(sentence_cue_enabled=False, model_idle_unload_seconds=0.05)
        app = create_worker_app(
            cfg,
            model_loader=loader,
            cache_clear_fn=flaky_cache_clear,
            sleep_inhibitor=inhibitor,
            mlx_available_fn=lambda: True,
            ffmpeg_available_fn=lambda: True,
        )
        with TestClient(app) as client:
            r1 = client.post("/jobs", json={"item_id": "clear-fail", "paragraphs": ["Trigger."]})
            j1 = _wait_for_job(client, r1.json()["job_id"])
            self.assertEqual(j1["state"], "failed")

            # Active job cleared, sleep assertion released, and idle unload still fires
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and (
                inhibitor.is_active or model_refs[0]() is not None
            ):
                time.sleep(0.02)
            health = client.get("/health").json()
            self.assertFalse(health["busy"])
            self.assertIsNone(health["active_job_id"])
            self.assertFalse(inhibitor.is_active)
            self.assertIsNone(model_refs[0]())

            # Worker thread is still alive and can process subsequent jobs
            r2 = client.post("/jobs", json={"item_id": "after-clear-fail", "paragraphs": ["Recover."]})
            j2 = _wait_for_job(client, r2.json()["job_id"])
            self.assertEqual(j2["state"], "completed")


if __name__ == "__main__":
    unittest.main()
