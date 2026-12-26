# Deepwell local Fish Audio Drama 3 worker

This worker runs locally on Apple Silicon as a standalone FastAPI service on loopback (`127.0.0.1`). It is isolated from the interactive TTS Playground routes so model experiments in the playground do not affect Deepwell narration.

Deepwell owns any text annotation (such as inserting Fish Audio Drama 3 inline cues with Gemini or another model) and submits ready-to-speak paragraphs or text to this worker. It also classifies and describes article images with a local Gemma 4 E2B model, because the sandboxed Deepwell app cannot run Python itself. The worker requires no API keys and sends nothing to a cloud service.

## Prerequisites

1. Python 3.12+ with `tts-playground` dependencies installed (`uv sync`).
2. `mlx-audio` installed in the same virtual environment on Apple Silicon (`uv pip install 'mlx-audio>=0.6.2'`).
3. `ffmpeg` and `ffprobe` on `PATH` (for example `brew install ffmpeg`).
4. For image descriptions, `litert-lm` in the same virtual environment (`uv pip install litert-lm huggingface_hub`) and the model in the Hugging Face cache (`uv run hf download litert-community/gemma-4-E2B-it-litert-lm gemma-4-E2B-it.litertlm`). Without them speech still works and `POST /images/describe` returns `503`.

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
  "max_retained_jobs": 8,
  "model_idle_unload_seconds": 180.0,
  "mlx_cache_limit_mb": 512
}
```

Record or capture `ref_audio_path` at 1.0x tempo (unsped) so Fish Audio Drama 3 imitates natural breathing before `ffmpeg` applies `tempo` post-processing. Both `ref_audio_path` (readable file) and `ref_text` (non-empty transcript) must be configured before `/health` reports `ready: true` and before `/jobs` accepts work.

Completed and failed jobs are retained in memory up to `max_retained_jobs` (default 8) so overnight batches stay bounded while giving Deepwell a window to download finished audio. After `model_idle_unload_seconds` (default 180, set `0` to disable) with no active or queued jobs, the worker unloads the cached MLX model and clears the GPU cache, reloading it automatically on the next job. Gemma unloads after the same idle time, and also as soon as a speech job is submitted. `mlx_cache_limit_mb` (default 512) caps MLX's Metal buffer cache, and on macOS the worker holds a `caffeinate -i` assertion while jobs are running.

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

- `GET /health`: readiness, `model_id` (and `fish_model_id`), `mlx_audio_available`, `ffmpeg_available`, `reference_clip_ready` (and nested `reference_clip`), `busy` (and `job_running`), `active_job_id`, `queued_jobs`, and `max_retained_jobs`.
- `POST /jobs`: submit `{"item_id": "...", "text": "..."}` or `{"item_id": "...", "paragraphs": [...]}` (optional `"title": "..."` for progress logging and `"output_codec": "mp3" | "m4a"`). Returns `202` with `job_id`, `status`, and `state`.
- `GET /jobs/{job_id}`: top-level `status` (and `state`: `queued`, `rendering`, `encoding`, `completed`, `failed`, `cancelled`), `completed_paragraphs`, `total_paragraphs`, `error`, and when completed, top-level `audio_url`, `audio_format`, `fish_settings`, and the nested `audio` object.
- `DELETE /jobs/{job_id}`: cancel a `queued` job immediately or signal an active job to stop cleanly between paragraphs and clear the MLX GPU cache. Returns `200` (or `404` if unknown).
- `GET /jobs/{job_id}/audio`: download the stitched compressed MP3 or M4A file.
- `GET /jobs/{job_id}/audio/{paragraph_index}`: download one paragraph's compressed audio file.
- `POST /images/describe`: submit `{"image_base64": "...", "preceding_paragraph": "...", "caption": "..."}` with a PNG or JPEG (the last two are optional). Gemma 4 E2B classifies the image, then describes it if it is a chart, diagram or screenshot without a prominent person or animal. Returns `category`, `has_prominent_human_or_animal`, `should_narrate`, `reason` and `narration` (`null` for skipped images). Returns `503` if the model cannot be loaded and `502` if it cannot read the image or gives an unusable reply. The article text goes to the model as quoted JSON data.

## Quote voices

Copy the authorised Helen Taylor and Phil Benson reference clips from the studio into
`apps/voices/helen_taylor.wav` and `apps/voices/phil_benson.wav` in the worker checkout.
Use the recordings that match the transcripts in `apps/voices/manifest.json`.
Git ignores WAV files. Restart the worker after updating the installation.

Send `{"passages":[{"text":"Helen said:"},{"text":"Hello","quote_id":1}]}` to
`POST /quotes/speakers`. The response maps quote IDs to names and genders.
Send `voice` with a manifest slug in `POST /jobs` to select a clip for one job.
Omit it to use the configured narrator.
