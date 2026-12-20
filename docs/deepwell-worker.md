# Deepwell local Fish Audio Drama 3 worker

This worker runs locally on Apple Silicon as a standalone FastAPI service on loopback (`127.0.0.1`). It is isolated from the interactive TTS Playground routes so model experiments in the playground do not affect Deepwell narration.

## Prerequisites

1. Python 3.12+ with `tts-playground` dependencies installed (`uv sync`).
2. `mlx-audio` installed in the same virtual environment on Apple Silicon (`uv pip install 'mlx-audio>=0.6.2'`).
3. `ffmpeg` and `ffprobe` on `PATH` (for example `brew install ffmpeg`).
4. A Gemini API key in `GEMINI_API_KEY` or in the worker config file.

## Configuration

Create `~/.config/deepwell-tts-worker/config.json` (or set `DEEPWELL_WORKER_CONFIG` to a custom path). All fields are optional and fall back to the validated defaults shown below:

```json
{
  "host": "127.0.0.1",
  "port": 8765,
  "fish_model_id": "mlx-community/fish-audio-drama-3-4bit",
  "ref_audio_path": "~/Audio/narrator_ref.wav",
  "ref_text": "Exact transcript of the unsped 1.0x reference audio clip.",
  "tempo": 1.25,
  "chunk_pause_ms": 200,
  "paragraph_pause_ms": 400,
  "sentence_cue_enabled": true,
  "sentence_cue": "[pause]",
  "temperature": 0.7,
  "top_p": 0.7,
  "top_k": null,
  "seed": null,
  "output_codec": "mp3",
  "audio_bitrate_kbps": 128,
  "annotator_model_id": "gemini-2.5-flash",
  "annotator_prompt_version": "drama3-v1",
  "gemini_api_key": null,
  "annotation_enabled": true,
  "max_retained_jobs": 8
}
```

Record or capture `ref_audio_path` at 1.0x tempo (unsped) so Fish Audio Drama 3 imitates natural breathing before `ffmpeg` applies `tempo` post-processing. Both `ref_audio_path` (readable file) and `ref_text` (non-empty transcript) must be configured before `/health` reports `ready: true` and before `/jobs` accepts work.

Completed and failed jobs are retained in memory up to `max_retained_jobs` (default 8) so overnight batches stay bounded while giving Deepwell a window to download finished audio and annotation bundles.

The worker only accepts loopback bind addresses (`127.0.0.1`, `localhost`, or `::1`).

## Running manually

```bash
uv run deepwell-tts-worker
```

Check health:

```bash
curl http://127.0.0.1:8765/health
```

## Installing the macOS LaunchAgent

1. Copy `docs/com.tejaskale.deepwell-tts-worker.plist` to `~/Library/LaunchAgents/com.tejaskale.deepwell-tts-worker.plist`.
2. Replace `YOUR_USERNAME` with your macOS short username and verify the `.venv` path.
3. Load the agent:

```bash
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.tejaskale.deepwell-tts-worker.plist
```

4. Check status and logs:

```bash
launchctl print gui/$(id -u)/com.tejaskale.deepwell-tts-worker
tail -f ~/Library/Logs/deepwell-tts-worker.out.log ~/Library/Logs/deepwell-tts-worker.err.log
```

5. Stop and remove the agent:

```bash
launchctl bootout gui/$(id -u)/com.tejaskale.deepwell-tts-worker
```

## HTTP endpoints

- `GET /health`: readiness, model IDs, `mlx-audio` and `ffmpeg` availability, reference clip status, and active job state.
- `POST /jobs`: submit `{"item_id": "...", "text": "..."}` or `{"item_id": "...", "paragraphs": [...]}` (optional `"output_codec": "mp3" | "m4a"`). Returns `202` with `job_id`.
- `GET /jobs/{job_id}`: job state (`queued`, `annotating`, `rendering`, `encoding`, `completed`, `failed`), paragraph progress, and when completed, audio URLs and the annotation bundle (`source_text`, `annotated_text`, `annotator_model`, `prompt_version`, `fish_settings`).
- `GET /jobs/{job_id}/audio`: download the stitched compressed MP3 or M4A file.
- `GET /jobs/{job_id}/audio/{paragraph_index}`: download one paragraph's compressed audio file.
- `GET /jobs/{job_id}/bundle`: download the annotation bundle JSON.
