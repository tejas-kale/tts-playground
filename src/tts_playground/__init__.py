"""TTS Playground package entry point."""

from __future__ import annotations

import os


def main() -> None:
    import uvicorn

    host = os.getenv("TTS_PLAYGROUND_HOST", "127.0.0.1")
    port = int(os.getenv("TTS_PLAYGROUND_PORT", "8000"))
    print(f"Starting TTS Playground at http://{host}:{port} (API docs at http://{host}:{port}/api/docs)")
    uvicorn.run("tts_playground.app:app", host=host, port=port, reload=False)
