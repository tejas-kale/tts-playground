# TTS Playground

A prompt-driven Text-to-Speech studio built with **FastAPI** and **FastHTML**, styled after Apple Human Interface Guidelines. Paste text or drop a Markdown document, describe how you want it narrated, and let **Gemini Flash-Lite** convert your direction into the right TTS settings and spoken script before generating audio across **Google AI Studio** (Gemini TTS) or **OpenRouter**.

## Features

- **Two-Step Workflow (`Plan → Review → Generate`)**:
  - Paste text or upload/drag-and-drop a `.md` / `.txt` file, describe the narration style you want, and pick **Google AI Studio** or **OpenRouter**.
  - **Gemini Flash-Lite Planner** (`gemini-flash-lite-latest`, configurable via `GEMINI_PLANNER_MODEL`) selects the model, voice(s), Director's Notes, speed/format (OpenRouter), pronunciation lexicon, and 2-speaker dialogue (Google) when requested.
  - Adapts Markdown into a clean spoken script and lists every **adaptation step applied** plus a concise **rationale**.
  - Expand **Edit settings & script** anytime to override any parameter or tweak wording before generating.
- **Long-Document Chunking & Stitching (Deepwell Logic)**:
  - Splits long scripts into block-aware chunks targeting ~120 words (hard cap 350 words / 1,900 characters) with abbreviation-safe sentence splitting.
  - Reuses unchanged chunks via an in-memory content-addressed SHA-256 cache, retries transient `429`/`5xx` errors with backoff, and stitches chunks into one downloadable WAV or MP3 file.
- **Takes**: Every synthesis run is saved in memory with its narration prompt, LLM rationale, adaptation steps, chunk count, latency/duration, HTML5 playback, and one-click download.
- **FastAPI REST Backend**: Mounted at `/api` (including `POST /api/plan` and `POST /api/synthesize`) with OpenAPI docs at `/api/docs`.

## Quickstart

```bash
cd ~/Code/tts-playground
uv sync
uv run tts-playground
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

### Providing API Keys

1. **In the app**: Click the **Google AI** or **OpenRouter** status pill in the top bar to open the API Keys sheet (optionally saves to a gitignored local `.env`).
2. **Environment / `.env`**:
   ```env
   GEMINI_API_KEY=your-google-ai-studio-key
   OPENROUTER_API_KEY=your-openrouter-key
   # Optional: override the Gemini Lite planner model (default: gemini-flash-lite-latest)
   GEMINI_PLANNER_MODEL=gemini-flash-lite-latest
   ```

## Running Tests

```bash
uv run pytest
```
