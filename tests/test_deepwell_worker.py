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
        self.assertTrue(body["mlx_audio_available"])
        self.assertTrue(body["ffmpeg_available"])
        self.assertTrue(body["reference_clip"]["configured"])
        self.assertTrue(body["reference_clip"]["available"])
        self.assertTrue(body["reference_clip"]["transcript_configured"])
        self.assertTrue(body["reference_clip"]["ready"])
        self.assertFalse(body["job_running"])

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

                    submit = client.post(
                        "/jobs",
                        json={"item_id": "blocked-job", "text": "Hello world."},
                    )
                    self.assertEqual(submit.status_code, 503)


class TestDeepwellWorkerJobLifecycle(_WorkerTestBase):
    def test_full_job_lifecycle_mp3_and_m4a_with_exact_bundle_and_unicode_item_id(self) -> None:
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
                # Deliberate leading/trailing space to verify exact Gemini response is preserved
                return " [curious, questioning] Can an AI write this book? "
            # Include a leftover asterisk to verify synthesis_text strips it while annotated_text stays immutable
            return "[softly] It was *<emphasis>very</emphasis>* good."

        raw_source_text = "  Can an AI write this book?\n\n\nIt was *very* good.  "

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
                annotator_backend=fake_annotator,
                model_loader=lambda model_id: FakeModel(),
                mlx_available_fn=lambda: True,
                ffmpeg_available_fn=lambda: True,
            )
            with TestClient(app) as client:
                submit = client.post(
                    "/jobs",
                    json={
                        "item_id": item_id,
                        "text": raw_source_text,
                    },
                )
                self.assertEqual(submit.status_code, 202)
                submitted = submit.json()
                self.assertEqual(submitted["item_id"], item_id)
                self.assertEqual(submitted["total_paragraphs"], 2)

                job = _wait_for_job(client, submitted["job_id"])
                self.assertEqual(job["state"], "completed", msg=str(job))
                self.assertEqual(job["completed_paragraphs"], 2)
                self.assertEqual(job["total_paragraphs"], 2)

                # Verify exact source text and exact immutable Gemini responses are preserved
                bundle = job["annotation_bundle"]
                self.assertEqual(bundle["source_text"], raw_source_text)
                self.assertEqual(
                    bundle["paragraphs"][0]["annotated_text"],
                    " [curious, questioning] Can an AI write this book? ",
                )
                self.assertEqual(
                    bundle["paragraphs"][1]["annotated_text"],
                    "[softly] It was *<emphasis>very</emphasis>* good.",
                )
                self.assertEqual(
                    bundle["paragraphs"][1]["synthesis_text"],
                    "[softly] It was <emphasis>very</emphasis> good.",
                )
                self.assertEqual(bundle["annotator_model"], cfg.annotator_model_id)
                self.assertEqual(bundle["prompt_version"], cfg.annotator_prompt_version)
                self.assertEqual(bundle["fish_settings"]["tempo"], 1.25)
                self.assertEqual(bundle["fish_settings"]["temperature"], 0.7)
                self.assertEqual(bundle["fish_settings"]["top_p"], 0.7)
                self.assertIsNone(bundle["fish_settings"]["top_k"])
                self.assertFalse(bundle["paragraphs"][0]["used_fallback"])
                self.assertFalse(bundle["paragraphs"][1]["used_fallback"])

                # Verify Drama 3 received narrator reference, uncapped top_k, and no raw asterisks
                self.assertEqual(len(generate_calls), 2)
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

    def test_verbatim_guard_retries_once_then_falls_back_including_non_ascii_text(self) -> None:
        spoken_prompts: list[str] = []

        class FakeModel:
            sample_rate = 44100

            def generate(self, text: str, **kwargs):
                spoken_prompts.append(text)
                yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.25)), sample_rate=44100)

        def flaky_annotator(paragraph: str, *, model_id: str, strict_retry: bool) -> str:
            if "recovers" in paragraph:
                if not strict_retry:
                    return "[warm] First paragraph *fails* once."
                return "[warm] First paragraph <emphasis>recovers</emphasis> once."
            if "良い天気" in paragraph:
                # Replacing a Japanese sentence with a different one must fail verbatim check
                return "[calm] 明日は雨です。"
            return "[calm] Second paragraph adds an extra hallucinated word."

        cfg = self._config(sentence_cue_enabled=False)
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
                        "今日は良い天気です。",
                    ],
                },
            )
            self.assertEqual(submit.status_code, 202)
            job = _wait_for_job(client, submit.json()["job_id"])

        self.assertEqual(job["state"], "completed")
        p0, p1, p2 = job["annotation_bundle"]["paragraphs"]

        self.assertFalse(p0["used_fallback"])
        self.assertEqual(p0["attempts"], 2)
        self.assertEqual(p0["annotated_text"], "[warm] First paragraph <emphasis>recovers</emphasis> once.")

        self.assertTrue(p1["used_fallback"])
        self.assertEqual(p1["fallback_reason"], "verbatim_mismatch")
        self.assertEqual(p1["attempts"], 2)
        self.assertEqual(p1["annotated_text"], "Second paragraph stays verbatim.")
        self.assertEqual(spoken_prompts[1], "Second paragraph stays verbatim.")

        self.assertTrue(p2["used_fallback"])
        self.assertEqual(p2["fallback_reason"], "verbatim_mismatch")
        self.assertEqual(p2["attempts"], 2)
        self.assertEqual(p2["annotated_text"], "今日は良い天気です。")
        self.assertEqual(spoken_prompts[2], "今日は良い天気です。")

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

        def passthrough_annotator(paragraph: str, *, model_id: str, strict_retry: bool) -> str:
            return paragraph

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

        cfg = self._config(annotation_enabled=False, sentence_cue_enabled=False)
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
        self.assertGreaterEqual(cache_clears, 4)

    def test_completed_job_retention_is_bounded_and_evicts_oldest(self) -> None:
        class FastModel:
            sample_rate = 44100

            def generate(self, text: str, **kwargs):
                yield SimpleNamespace(audio=_FakeArray(_sine_samples(0.15)), sample_rate=44100)

        cfg = self._config(
            annotation_enabled=False,
            sentence_cue_enabled=False,
            max_retained_jobs=2,
        )
        app = create_worker_app(
            cfg,
            annotator_backend=lambda p, **kw: p,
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

        cfg = self._config(annotation_enabled=False, sentence_cue_enabled=False)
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
                        "max_retained_jobs": 4,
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
            self.assertEqual(loaded.max_retained_jobs, 4)

        with self.assertRaises(ValueError):
            WorkerConfig(host="0.0.0.0")


if __name__ == "__main__":
    unittest.main()
