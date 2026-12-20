"""Isolated local HTTP worker for Deepwell Fish Audio Drama 3 narration."""

from __future__ import annotations

from tts_playground.deepwell_worker.config import WorkerConfig, load_worker_config

__all__ = ["WorkerConfig", "load_worker_config"]
