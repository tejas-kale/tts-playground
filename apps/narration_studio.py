"""Deepwell Narration Studio — minimal Python FastHTML app for testing narration rules.

Run:
    cd /Users/tejaskale/Code/tts-playground
    uv run python apps/narration_studio.py
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import mimetypes
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from dotenv import load_dotenv
from fasthtml.common import (
    A,
    Audio,
    Body,
    Button,
    Code,
    Div,
    Form,
    H1,
    H2,
    Head,
    Html,
    Img,
    Input,
    Label,
    Main,
    Meta,
    Option,
    P,
    Pre,
    Request,
    Response,
    Script,
    Section,
    Select,
    Small,
    Span,
    Style,
    Table,
    Tbody,
    Td,
    Textarea,
    Th,
    Thead,
    Title,
    Tr,
    fast_app,
)

from tts_playground.quote_speakers import Passage, Speaker, identify_speakers

# ---------------------------------------------------------------------------
# Paths & configuration
# ---------------------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
load_dotenv(REPO_ROOT / ".env")

SAMPLE_ARTICLE_PATH = REPO_ROOT / "notebooks" / "2026-12-10-how-building-software-is-changing-at-anthropic-06c95785.md"
DEFAULT_REF_AUDIO = REPO_ROOT / "notebooks" / "outputs" / "narrator_ref.wav"
DEFAULT_REF_TEXT = (
    "[pause] Every great system starts as a small experiment that refuses to stay small. "
    "When you listen closely, pacing matters just as much as the words themselves."
)
CARAMEL_REPO_DIR = Path("/Users/tejaskale/Code/experiments/model-trials/caramel-2/repo")
WORKER_CONFIG_PATH = Path("~/.config/deepwell-tts-worker/config.json").expanduser()
VOICES_DIR = APP_DIR / "voices"


def load_hifi_voices() -> list[dict[str, Any]]:
    manifest = VOICES_DIR / "manifest.json"
    if not manifest.is_file():
        return []
    try:
        return json.loads(manifest.read_text(encoding="utf-8"))
    except Exception:
        return []

UPLOAD_DIR = Path(tempfile.gettempdir()) / "deepwell_narration_studio_uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_CACHE: dict[str, bytes] = {}
IMAGE_GATE_CACHE: dict[str, dict[str, Any]] = {}
IMAGE_NARRATION_CACHE: dict[str, str] = {}
SPEAKER_REPLY_CACHE: dict[str, dict[str, Any]] = {}

# Voice that reads a quote, by the speaker's gender. Any other quote uses the narrator's voice.
QUOTE_VOICES = {"female": "fish-hifi:helen_taylor", "male": "fish-hifi:phil_benson"}
DEFAULT_NARRATOR_VOICE = "fish-hifi:phil_benson"

SAMPLE_EXCERPT = """Thanks to Anthropic for showing me inside their lab in San Francisco. I talked with four people:

- **[Katelyn Lesse](https://www.linkedin.com/in/katelynlesse/)**, Head of Engineering for Claude Platform
- **[Jarred Sumner](https://x.com/jarredsumner?lang=en)**, creator of Bun, now at Anthropic
- **[Thariq Shihipar](https://x.com/trq212)**, who works across Claude Code engineering and education

![](https://substackcdn.com/image/fetch/$s_!8a-1!,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F3c8978dd-0a93-4ca0-be99-6accd8673ce8_2048x1536.jpeg)

*With Katelyn Lesse, at Anthropic*

Katelyn on what the Platform team does:

> “We’re on the ‘token hot path.’ The prompt comes in, then we tokenize it. Then, things like safeguards and billing all happen within our layer.”

The team also built an abstraction around vaults and credentials.

![](https://substackcdn.com/image/fetch/$s_!65a0!,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F7f0fd550-8768-48e5-a278-6c5208be6410_962x1056.png)

*Where Claude Platform sits inside of Anthropic*

### The largest part: planning

In this project, Katelyn said the single biggest matter was planning:

> Of course, we did some upfront prototyping for Managed Agents: hacking and spiking things. But prototyping itself was more about understanding the requirements.

Post-planning, when the project officially kicked off, a PRD (product requirements document) was created:

> **Just like before, we had a PRD, it was a Google Doc.** We used a Google Doc because we needed to coordinate all interested people. This has not gone away.
>
> Similarly, my product counterpart and I run product reviews.”

### Most tokens no longer spent on implementation

**Thariq:**

> “We see that few tokens are spent on actual implementation. Most are spent on discovery of unknowns, prototyping, mocking, and then in verification and testing.”

### Being “in the zone” has changed

Jarred was a standout programmer pre-AI, and has spent a lot of his time “locked in” on writing code. Now that AI writes most of his code, I asked if he still gets “in the zone.” He told me:

> Another thing I like is that I can be away from my computer, and things are still happening. For example, I can be on a run and just check how the agent running in the background is doing.

## Will AI replace software engineering?

In February 2025, Anthropic CEO Dario Amodei [made an eye-catching prediction](https://www.youtube.com/watch?v=68ylaeBbdsg), saying: “coding is going away first, then all of software engineering”. His comment:

> “I think coding is going away first, done by the AI models first. And the broader task of software engineering will take longer. Doing that end-to-end \\[AI replacing software engineering\\] is going to happen as well.

## Takeaways

Today, Anthropic generates five times more revenue per employee than Big Tech.

![](https://substackcdn.com/image/fetch/$s_!4HuP!,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2Fe76b2293-224a-4c09-a8c9-985e48c4962f_1460x1082.png)

*Publicly traded companies ranked by revenue-per-employee generated. Source: [TrueUp](https://www.trueup.io/revenue-per-employee)*
"""

# ---------------------------------------------------------------------------
# Markdown parsing, caption skipping, list numbering
# ---------------------------------------------------------------------------

_CARDINALS = [
    "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten",
    "Eleven", "Twelve", "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen", "Eighteen", "Nineteen", "Twenty",
]
_ORDINALS = [
    "First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh", "Eighth", "Ninth", "Tenth",
    "Eleventh", "Twelfth", "Thirteenth", "Fourteenth", "Fifteenth", "Sixteenth", "Seventeenth", "Eighteenth", "Nineteenth", "Twentieth",
]
_CAPTION_CUE_RE = re.compile(
    r"\b(left|right|top|bottom|above|below|source|credit|photo|figure|fig\.|chart|diagram|screenshot|pictured)\b",
    re.IGNORECASE,
)


@dataclass
class Block:
    kind: str  # heading, paragraph, bullet, numbered, quote, code, rule, image, caption
    text: str
    url: str = ""
    alt: str = ""
    quote_id: int | None = None  # shared by the paragraphs of one block quote


@dataclass
class SpokenUnit:
    kind: str  # prose, list_item, quote, image_narration
    text: str
    preceding_ends_with_colon: bool = False
    speaker: Speaker | None = None
    voice: str = ""  # empty means the narrator's voice


def strip_frontmatter(raw: str) -> str:
    lines = raw.splitlines()
    if lines and lines[0].strip() == "---":
        try:
            end = lines.index("---", 1)
            return "\n".join(lines[end + 1 :])
        except ValueError:
            pass
    return raw


def strip_inline_md(text: str) -> str:
    s = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"\*\*\*([^*]+)\*\*\*", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", s)
    s = re.sub(r"(?<!\w)__([^_\n]+)__(?!\w)", r"\1", s)
    s = re.sub(r"(?<!\w)_([^_\n]+)_(?!\w)", r"\1", s)
    s = s.replace("`", "")
    s = re.sub(r"\\([.#*_\-\[\]()])", r"\1", s)
    for old, new in [("‘", "'"), ("’", "'"), ("“", '"'), ("”", '"'), ("—", ", "), ("–", ", "), ("…", ".")]:
        s = s.replace(old, new)
    return re.sub(r"\s+", " ", s).strip()


def parse_blocks(md: str) -> list[Block]:
    md = strip_frontmatter(md)
    blocks: list[Block] = []
    para: list[str] = []
    in_code = False
    in_quote = False
    quote_count = 0

    def flush() -> None:
        if para:
            blocks.append(Block(kind="paragraph", text=" ".join(para)))
            para.clear()

    for raw in md.replace("\r\n", "\n").split("\n"):
        line = raw.strip()
        was_in_quote, in_quote = in_quote, not in_code and line.startswith(">")
        if in_quote and not was_in_quote:
            quote_count += 1
        if in_code:
            if line.startswith("```"):
                in_code = False
            continue
        if line.startswith("```"):
            flush()
            in_code = True
            continue
        if not line:
            flush()
            continue
        hm = re.match(r"^(#{1,6})\s+(.*)$", line)
        if hm:
            flush()
            blocks.append(Block(kind="heading", text=hm.group(2).strip()))
            continue
        im = re.match(r"^!\[([^\]]*)\]\(([^)\s]+)[^)]*\)$", line)
        if im:
            flush()
            blocks.append(Block(kind="image", text=im.group(1), alt=im.group(1), url=im.group(2)))
            continue
        if len(line) >= 3 and set(line) <= {"-", "*", "_"}:
            flush()
            blocks.append(Block(kind="rule", text=""))
            continue
        if line.startswith(">"):
            flush()
            q = line[1:].strip()
            if q:
                blocks.append(Block(kind="quote", text=q, quote_id=quote_count))
            continue
        bm = re.match(r"^[-*+]\s+(.*)$", line)
        if bm:
            flush()
            blocks.append(Block(kind="bullet", text=bm.group(1).strip()))
            continue
        nm = re.match(r"^(\d+)[.)]\s+(.*)$", line)
        if nm:
            flush()
            blocks.append(Block(kind="numbered", text=nm.group(2).strip()))
            continue
        para.append(line)
    flush()
    return blocks


def is_image_caption(raw_text: str) -> bool:
    raw = raw_text.strip()
    plain = strip_inline_md(raw)
    if not plain or len(plain) >= 400:
        return False
    # Italicised single paragraph immediately after an image
    if (raw.startswith("*") and raw.endswith("*") and not raw.startswith("**")) or (
        raw.startswith("_") and raw.endswith("_") and not raw.startswith("__")
    ):
        return True
    # Explicit credits
    if "Credit..." in raw or plain.lower().startswith("photo by "):
        return True
    # Short plain-text caption: no terminal punctuation or spatial/source cues
    if len(plain) <= 200:
        if plain[-1] not in ".!?":
            return True
        if _CAPTION_CUE_RE.search(plain):
            return True
    return False


def format_list_item(num: int, text: str, style: str) -> str:
    plain = re.sub(r"^\d+[.)]\s+", "", strip_inline_md(text))
    if plain and plain[-1] not in ".!?":
        plain += "."
    if style == "cardinals":
        word = _CARDINALS[num - 1] if num <= len(_CARDINALS) else str(num)
        return f"{word}. {plain}"
    if style == "ordinals":
        word = _ORDINALS[num - 1] if num <= len(_ORDINALS) else f"Number {num}"
        return f"{word}, {plain}"
    return f"{num}. {plain}"


# ---------------------------------------------------------------------------
# Vision gate (local Gemma 4 E2B LiteRT-LM) + diagram/chart narration
# ---------------------------------------------------------------------------

_GATE_SCHEMA = {
    "type": "object",
    "properties": {
        "has_prominent_human_or_animal": {"type": "boolean"},
        "category": {
            "type": "string",
            "enum": ["photo_human_or_animal", "photo_other", "chart", "diagram", "screenshot", "decorative"],
        },
        "reason": {"type": "string"},
    },
    "required": ["has_prominent_human_or_animal", "category", "reason"],
}

_GATE_PROMPT = (
    "Look at this image from a technical article.\n"
    "1. Does it prominently feature humans or animals (e.g. portraits, people posing, or photos of people/animals)?\n"
    "2. Classify it as one of: photo_human_or_animal, photo_other, chart, diagram, screenshot, decorative.\n"
    "Keep reason under 15 words. Return compact single-line JSON only."
)

_NARRATION_PROMPT = (
    "You are preparing an audio narration of a technical article for a listener who cannot see the screen.\n"
    "Convert this {category} into a coherent spoken explanation in British English.\n\n"
    "Rules:\n"
    "- Write 2 to 4 plain, natural spoken sentences (about 40 to 80 words).\n"
    "- For a data chart: lead with the main takeaway or pattern, then include 2 to 4 concrete anchor figures rounded naturally for listening.\n"
    "- For an architecture or flow diagram: explain the layers, components, or flow in a logical order so a listener can picture how the pieces connect.\n"
    "- Do not repeat facts already stated verbatim in the surrounding paragraph.\n"
    "- Do not mention visual styling (colours, box shapes, fonts) unless essential to the meaning.\n"
    "- Start naturally so it fits mid-article, e.g. 'A diagram here shows...' or 'A chart here shows...'.\n\n"
    "Surrounding paragraph before the image:\n{prev_context}\n\n"
    "Caption (not read aloud, for reference only):\n{caption}\n\n"
    "Return only the spoken narration text, with no markdown or preamble."
)

_litert_lock = threading.Lock()
_litert_engine: Any = None


def get_litert_engine() -> Any:
    global _litert_engine
    with _litert_lock:
        if _litert_engine is None:
            import litert_lm
            from huggingface_hub import hf_hub_download

            litert_lm.set_min_log_severity(litert_lm.LogSeverity.ERROR)
            model_path = hf_hub_download(
                repo_id="litert-community/gemma-4-E2B-it-litert-lm",
                filename="gemma-4-E2B-it.litertlm",
                local_files_only=True,
            )
            _litert_engine = litert_lm.Engine(
                model_path,
                backend=litert_lm.Backend.GPU(),
                vision_backend=litert_lm.Backend.GPU(),
                max_num_images=1,
            )
        return _litert_engine


def load_image_bytes(url: str) -> tuple[bytes, str]:
    if url.startswith("/img/"):
        image_id = Path(url).name
        matches = list(UPLOAD_DIR.glob(f"{image_id}.*"))
        if not matches:
            raise FileNotFoundError(f"Uploaded image not found: {url}")
        p = matches[0]
        mime = mimetypes.guess_type(p.name)[0] or "image/png"
        return p.read_bytes(), mime
    if url.startswith(("http://", "https://")):
        resp = httpx.get(url, follow_redirects=True, timeout=20.0)
        resp.raise_for_status()
        mime = resp.headers.get("content-type", "image/png").split(";")[0].strip()
        return resp.content, mime
    p = Path(url).expanduser()
    if p.is_file():
        mime = mimetypes.guess_type(p.name)[0] or "image/png"
        return p.read_bytes(), mime
    raise FileNotFoundError(f"Cannot load image: {url}")


def run_litert_gate(img_bytes: bytes) -> dict[str, Any]:
    key = hashlib.sha256(img_bytes).hexdigest()[:20]
    if key in IMAGE_GATE_CACHE:
        return IMAGE_GATE_CACHE[key]

    import litert_lm

    engine = get_litert_engine()
    with _litert_lock:
        with engine.create_conversation(
            sampler_config=litert_lm.SamplerConfig(temperature=0.0, top_k=1),
            constrained_decoding_config=litert_lm.ConstrainedDecodingConfig(
                provider=litert_lm.LiteRtLmConstraintProviderType.LL_GUIDANCE
            ),
        ) as conv:
            reply = conv.send_message(
                litert_lm.Message.user(
                    [
                        litert_lm.Content.ImageBytes(img_bytes),
                        litert_lm.Content.Text(_GATE_PROMPT),
                    ]
                ),
                response_format=litert_lm.ResponseFormat.json(_GATE_SCHEMA),
                max_output_tokens=256,
            )
    text = "".join(c["text"] for c in reply["content"] if c.get("type") == "text")
    result = json.loads(text)
    IMAGE_GATE_CACHE[key] = result
    return result


def narrate_diagram_or_chart(
    img_bytes: bytes,
    mime: str,
    category: str,
    prev_context: str,
    caption: str,
    backend: str,
) -> str:
    cache_key = hashlib.sha256(
        f"{backend}|{category}|{prev_context}|{caption}|".encode() + img_bytes
    ).hexdigest()[:24]
    if cache_key in IMAGE_NARRATION_CACHE:
        return IMAGE_NARRATION_CACHE[cache_key]

    prompt = _NARRATION_PROMPT.format(
        category=category,
        prev_context=prev_context or "(none)",
        caption=caption or "(none)",
    )

    if backend == "litert":
        import litert_lm

        engine = get_litert_engine()
        with _litert_lock:
            with engine.create_conversation(
                sampler_config=litert_lm.SamplerConfig(temperature=0.3, top_p=0.9),
            ) as conv:
                reply = conv.send_message(
                    litert_lm.Message.user(
                        [
                            litert_lm.Content.ImageBytes(img_bytes),
                            litert_lm.Content.Text(prompt),
                        ]
                    ),
                    max_output_tokens=256,
                )
        text = "".join(c["text"] for c in reply["content"] if c.get("type") == "text").strip()
    else:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set in tts-playground/.env.")
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[types.Part.from_bytes(data=img_bytes, mime_type=mime), prompt],
            config=types.GenerateContentConfig(temperature=0.2),
        )
        text = (resp.text or "").strip()

    IMAGE_NARRATION_CACHE[cache_key] = text
    return text


def ask_gemma(prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
    """Send a text prompt to the local Gemma model and return its JSON reply."""
    if prompt in SPEAKER_REPLY_CACHE:
        return SPEAKER_REPLY_CACHE[prompt]

    import litert_lm

    engine = get_litert_engine()
    with _litert_lock:
        with engine.create_conversation(
            sampler_config=litert_lm.SamplerConfig(temperature=0.0, top_k=1),
            constrained_decoding_config=litert_lm.ConstrainedDecodingConfig(
                provider=litert_lm.LiteRtLmConstraintProviderType.LL_GUIDANCE
            ),
        ) as conv:
            reply = conv.send_message(
                litert_lm.Message.user([litert_lm.Content.Text(prompt)]),
                response_format=litert_lm.ResponseFormat.json(schema),
                max_output_tokens=64,
            )
    result = json.loads("".join(c["text"] for c in reply["content"] if c.get("type") == "text"))
    SPEAKER_REPLY_CACHE[prompt] = result
    return result


def find_quote_speakers(markdown_text: str) -> dict[int, Speaker]:
    passages: list[Passage] = []
    section = 0
    for b in parse_blocks(markdown_text):
        if b.kind == "heading":
            section += 1
        elif b.kind not in ("image", "rule"):
            passages.append(Passage(text=strip_inline_md(b.text), quote_id=b.quote_id, section=section))
    return identify_speakers(passages, ask_gemma)


def build_narration_plan(
    markdown_text: str,
    *,
    list_style: str,
    image_mode: str,
    speakers: dict[int, Speaker] | None = None,
) -> tuple[list[SpokenUnit], list[dict[str, Any]], int]:
    """Convert Markdown into spoken units, image gate report, and count of skipped captions."""
    blocks = parse_blocks(markdown_text)
    units: list[SpokenUnit] = []
    image_report: list[dict[str, Any]] = []
    skipped_captions = 0

    i = 0
    list_counter = 0
    last_prose_text = ""

    while i < len(blocks):
        b = blocks[i]
        if b.kind in ("bullet", "numbered"):
            list_counter += 1
            spoken = format_list_item(list_counter, b.text, list_style)
            units.append(SpokenUnit(kind="list_item", text=spoken))
            last_prose_text = spoken
            i += 1
            continue

        list_counter = 0

        if b.kind in ("heading", "paragraph"):
            plain = strip_inline_md(b.text)
            if plain:
                if b.kind == "heading" and plain[-1] not in ".!?":
                    plain += "."
                units.append(SpokenUnit(kind="prose", text=plain))
                last_prose_text = plain
            i += 1
            continue

        if b.kind == "quote":
            plain = strip_inline_md(b.text)
            if plain:
                speaker = (speakers or {}).get(b.quote_id)
                units.append(
                    SpokenUnit(
                        kind="quote",
                        text=plain,
                        preceding_ends_with_colon=last_prose_text.rstrip().endswith(":"),
                        speaker=speaker,
                        voice=QUOTE_VOICES.get(speaker.gender, "") if speaker else "",
                    )
                )
            i += 1
            continue

        if b.kind == "image":
            caption_text = ""
            if i + 1 < len(blocks) and blocks[i + 1].kind == "paragraph" and is_image_caption(blocks[i + 1].text):
                caption_text = strip_inline_md(blocks[i + 1].text)
                skipped_captions += 1
                i += 2
            else:
                i += 1

            if image_mode == "skip":
                image_report.append(
                    {
                        "url": b.url,
                        "caption": caption_text,
                        "verdict": "skip",
                        "category": "ignored",
                        "reason": "Image narration disabled",
                        "narration": "",
                    }
                )
                continue

            try:
                img_bytes, mime = load_image_bytes(b.url)
                gate = run_litert_gate(img_bytes)
                cat = gate.get("category", "unknown")
                skip = bool(gate.get("has_prominent_human_or_animal")) or cat in (
                    "photo_human_or_animal",
                    "photo_other",
                    "decorative",
                )
                narration = ""
                if not skip:
                    narration = narrate_diagram_or_chart(
                        img_bytes, mime, cat, last_prose_text, caption_text, image_mode
                    )
                    if narration:
                        units.append(SpokenUnit(kind="image_narration", text=narration))
                image_report.append(
                    {
                        "url": b.url,
                        "caption": caption_text,
                        "verdict": "skip" if skip else "narrate",
                        "category": cat,
                        "reason": gate.get("reason", ""),
                        "narration": narration,
                    }
                )
            except Exception as exc:
                image_report.append(
                    {
                        "url": b.url,
                        "caption": caption_text,
                        "verdict": "error",
                        "category": "error",
                        "reason": str(exc),
                        "narration": "",
                    }
                )
            continue

        i += 1

    return units, image_report, skipped_captions


# ---------------------------------------------------------------------------
# Audio synthesis (Caramel-2 MLX + Fish Audio Drama 3) & post-processing
# ---------------------------------------------------------------------------

TARGET_SR = 44100
_tts_lock = threading.Lock()
_caramel_engine: Any = None
_fish_synth: Any = None


def _load_worker_cfg() -> dict[str, Any]:
    if WORKER_CONFIG_PATH.is_file():
        try:
            return json.loads(WORKER_CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _wrap_pcm(pcm: bytes, sr: int = TARGET_SR) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)
    return buf.getvalue()


def _silence_wav(ms: int, sr: int = TARGET_SR) -> bytes:
    frames = int(sr * max(0, ms) / 1000)
    return _wrap_pcm(b"\x00" * (frames * 2), sr)


def _soft_chime_wav(freq_hz: float, duration_ms: int = 80, db: float = -24.0, sr: int = TARGET_SR) -> bytes:
    n = int(sr * duration_ms / 1000)
    amp = 32767.0 * (10.0 ** (db / 20.0))
    samples = [
        int(max(-32767, min(32767, round(amp * 0.5 * (1.0 - math.cos(2.0 * math.pi * i / max(1, n - 1))) * math.sin(2.0 * math.pi * freq_hz * i / sr)))))
        for i in range(n)
    ]
    return _wrap_pcm(struct.pack(f"<{len(samples)}h", *samples), sr)


def _ffmpeg_wav(audio_bytes: bytes, af: str = "anull", in_format: str | None = "wav") -> bytes:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if in_format:
        cmd += ["-f", in_format]
    cmd += ["-i", "pipe:0", "-ar", str(TARGET_SR), "-ac", "1", "-af", af, "-f", "wav", "pipe:1"]
    proc = subprocess.run(cmd, input=audio_bytes, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="replace").strip())
    return proc.stdout


def _concat_wavs(wavs: list[bytes]) -> bytes:
    pcms: list[bytes] = []
    for w in wavs:
        if not w:
            continue
        norm = _ffmpeg_wav(w, "anull", in_format="wav")
        with wave.open(io.BytesIO(norm), "rb") as wf:
            pcms.append(wf.readframes(wf.getnframes()))
    return _wrap_pcm(b"".join(pcms), TARGET_SR)


def _wav_duration(wav_bytes: bytes) -> float:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate()) if wf.getframerate() else 0.0


def _get_caramel_engine() -> Any:
    global _caramel_engine
    if _caramel_engine is None:
        if str(CARAMEL_REPO_DIR) not in sys.path:
            sys.path.insert(0, str(CARAMEL_REPO_DIR))
        from caramel import CaramelEngine

        _caramel_engine = CaramelEngine(weights_dir=CARAMEL_REPO_DIR / "weights")
    return _caramel_engine


def _synth_caramel(text: str, *, voice: str, is_quote_cue: bool, seed_base: int) -> bytes:
    import numpy as np
    import soundfile as sf

    engine = _get_caramel_engine()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if not sentences:
        return _silence_wav(100)

    parts = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_wav = Path(tmp) / "chunk.wav"
        for idx, sent in enumerate(sentences):
            if is_quote_cue:
                prompt = f"(thoughtful and warm, speaking clearly with little pauses){sent}"
            else:
                prompt = f"(calm, clear audiobook narrator, steady pace){sent}"
            out_path, _, _ = engine.generate(
                prompt,
                voice=voice,
                seed=seed_base + idx,
                steps=20,
                style="normal",
                schedule="cosine130_185",
                output=tmp_wav,
                best_of=4,
            )
            wav_arr, sr = sf.read(str(out_path), dtype="float32")
            parts.append(wav_arr)
            if idx < len(sentences) - 1:
                parts.append(np.zeros(int(0.30 * sr), dtype=np.float32))
        full = np.concatenate(parts)
        buf = io.BytesIO()
        sf.write(buf, full, sr, format="WAV", subtype="PCM_16")
        return _ffmpeg_wav(buf.getvalue(), "anull", in_format="wav")


def _synth_fish_worker(text: str) -> bytes:
    cfg = _load_worker_cfg()
    url = f"http://{cfg.get('host', '127.0.0.1')}:{cfg.get('port', 8765)}"
    resp = httpx.post(
        f"{url}/jobs",
        json={"item_id": "narration-studio", "title": "Narration Studio", "paragraphs": [text], "output_codec": "mp3"},
        timeout=10.0,
    )
    resp.raise_for_status()
    job_id = resp.json()["job_id"]
    for _ in range(300):
        st = httpx.get(f"{url}/jobs/{job_id}", timeout=10.0).json()
        if st["status"] == "completed":
            mp3_bytes = httpx.get(f"{url}/jobs/{job_id}/audio", timeout=30.0).content
            return _ffmpeg_wav(mp3_bytes, "anull", in_format=None)
        if st["status"] in ("failed", "cancelled"):
            raise RuntimeError(f"Fish worker {st['status']}: {st.get('error')}")
        time.sleep(0.4)
    raise TimeoutError("Timed out waiting for Fish Audio Drama 3 worker.")


def _synth_fish_mlx(
    text: str,
    *,
    ref_audio_override: Path | None = None,
    ref_text_override: str | None = None,
) -> bytes:
    global _fish_synth
    from tts_playground.deepwell_worker.audio import apply_tempo_wav
    from tts_playground.deepwell_worker.config import WorkerConfig
    from tts_playground.deepwell_worker.synthesizer import FishDramaSynthesizer

    if _fish_synth is None:
        _fish_synth = FishDramaSynthesizer()
    cfg_raw = _load_worker_cfg()
    ref_path = ref_audio_override or Path(cfg_raw.get("ref_audio_path") or str(DEFAULT_REF_AUDIO)).expanduser()
    ref_text = ref_text_override if ref_text_override is not None else str(cfg_raw.get("ref_text") or DEFAULT_REF_TEXT)
    tempo = float(cfg_raw.get("tempo", 1.25))
    wcfg = WorkerConfig(
        ref_audio_path=str(ref_path) if ref_path.is_file() else None,
        ref_text=ref_text if ref_path.is_file() else None,
        tempo=tempo,
    )
    chunks = _fish_synth.synthesize_paragraph(text, wcfg)
    return _concat_wavs([apply_tempo_wav(c, tempo) for c in chunks])


def _is_fish_worker_ready() -> bool:
    cfg = _load_worker_cfg()
    url = f"http://{cfg.get('host', '127.0.0.1')}:{cfg.get('port', 8765)}"
    try:
        resp = httpx.get(f"{url}/health", timeout=0.6)
        return resp.status_code == 200 and bool(resp.json().get("ready"))
    except Exception:
        return False


def _synth_fish_auto(text: str) -> bytes:
    if _is_fish_worker_ready():
        return _synth_fish_worker(text)
    return _synth_fish_mlx(text)


def synthesize_units(units: list[SpokenUnit], *, tts_model: str, quote_style: str) -> bytes:
    if not units:
        raise ValueError("Nothing to narrate.")

    segments: list[bytes] = []
    seed_cursor = 697

    with _tts_lock:
        for idx, unit in enumerate(units):
            voice = unit.voice or tts_model
            prev_kind = units[idx - 1].kind if idx > 0 else None
            next_kind = units[idx + 1].kind if idx + 1 < len(units) else None
            entering_quote = unit.kind == "quote" and prev_kind != "quote"
            leaving_quote = unit.kind == "quote" and next_kind != "quote"

            if idx > 0:
                if entering_quote and quote_style != "none":
                    segments.append(_silence_wav(350))
                elif unit.kind == "list_item" and prev_kind == "list_item":
                    segments.append(_silence_wav(250))
                elif unit.kind == "quote" and prev_kind == "quote":
                    segments.append(_silence_wav(250))
                else:
                    segments.append(_silence_wav(400))

            if entering_quote and quote_style == "chime":
                segments.append(_soft_chime_wav(520.0))
                segments.append(_silence_wav(120))

            spoken = unit.text
            is_quote_cue = unit.kind == "quote" and quote_style == "model_cue"
            if entering_quote and quote_style == "smart_verbal" and not unit.preceding_ends_with_colon:
                spoken = f"Quoting: {spoken}"
            if is_quote_cue and voice.startswith("fish"):
                spoken = f"[softly, reflective] {spoken}"

            if voice == "caramel-female":
                wav = _synth_caramel(spoken, voice="caramel-2-female", is_quote_cue=is_quote_cue, seed_base=seed_cursor)
            elif voice == "caramel-male":
                wav = _synth_caramel(spoken, voice="caramel-2-male", is_quote_cue=is_quote_cue, seed_base=seed_cursor)
            elif voice in ("fish-auto", "fish-worker"):
                wav = _synth_fish_auto(spoken)
            elif voice == "fish-mlx":
                wav = _synth_fish_mlx(spoken)
            elif voice.startswith("fish-hifi:"):
                slug = voice.split(":", 1)[1]
                voice_entry = next((v for v in load_hifi_voices() if v.get("slug") == slug), None)
                if voice_entry is None:
                    raise ValueError(f"Hi-Fi voice not found: {slug}")
                wav = _synth_fish_mlx(
                    spoken,
                    ref_audio_override=VOICES_DIR / voice_entry["wav"],
                    ref_text_override=voice_entry["ref_text"],
                )
            else:
                raise ValueError(f"Unknown TTS model: {voice}")
            seed_cursor += 17

            if unit.kind == "quote" and quote_style == "eq_tempo":
                wav = _ffmpeg_wav(wav, "atempo=0.94,highpass=f=120,lowpass=f=4800,volume=-1.5dB", in_format="wav")

            segments.append(wav)

            if leaving_quote and quote_style == "chime":
                segments.append(_silence_wav(120))
                segments.append(_soft_chime_wav(415.0))
            if leaving_quote and quote_style != "none" and next_kind is not None:
                segments.append(_silence_wav(350))

    return _concat_wavs(segments)


# ---------------------------------------------------------------------------
# FastHTML UI
# ---------------------------------------------------------------------------

CSS = """
:root {
  --bg: #f6f6f7;
  --surface: #ffffff;
  --border: #e3e4e8;
  --text: #1c1d21;
  --muted: #666a73;
  --accent: #0a66c2;
  --accent-hover: #08529c;
  --quote-bg: #f2f5fa;
  --quote-bar: #6b88b4;
  --ok-bg: #eef7f0;
  --ok-text: #1c6b36;
  --skip-bg: #f3f3f5;
  --skip-text: #5d616b;
  --err-bg: #fdf1f1;
  --err-text: #a4262c;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", system-ui, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.5;
}
main { max-width: 960px; margin: 0 auto; padding: 28px 20px 64px; }
header { display: flex; justify-content: space-between; align-items: baseline; gap: 16px; margin-bottom: 18px; }
h1 { font-size: 1.35rem; margin: 0; font-weight: 600; letter-spacing: -0.01em; }
h2 { font-size: 1rem; margin: 0 0 10px; font-weight: 600; }
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 18px;
  margin-bottom: 16px;
}
.toolbar { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; flex-wrap: wrap; }
.btn-row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
textarea {
  width: 100%;
  min-height: 260px;
  padding: 12px 14px;
  border: 1px solid var(--border);
  border-radius: 8px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.88rem;
  line-height: 1.55;
  resize: vertical;
  color: var(--text);
  background: #fcfcfd;
}
textarea:focus, select:focus { outline: 2px solid rgba(10, 102, 194, 0.25); border-color: var(--accent); }
.controls {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 12px;
  margin: 14px 0 16px;
}
.field label { display: block; font-size: 0.78rem; color: var(--muted); margin-bottom: 4px; font-weight: 500; }
.field select {
  width: 100%;
  padding: 8px 10px;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface);
  color: var(--text);
  font-size: 0.88rem;
}
button {
  appearance: none;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  padding: 8px 14px;
  border-radius: 8px;
  font-size: 0.88rem;
  font-weight: 500;
  cursor: pointer;
}
button:hover { background: #f1f2f5; }
button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
button.primary:hover { background: var(--accent-hover); }
button.subtle { padding: 5px 10px; font-size: 0.82rem; color: var(--muted); }
.thumbs { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 10px; }
.thumbs img { height: 64px; border-radius: 6px; border: 1px solid var(--border); object-fit: cover; }
.hint { font-size: 0.8rem; color: var(--muted); }
.status { font-size: 0.85rem; color: var(--muted); display: none; }
.htmx-request .status { display: inline; }
.error-box { background: var(--err-bg); color: var(--err-text); padding: 12px 14px; border-radius: 8px; font-size: 0.9rem; }
.audio-wrap { margin-bottom: 16px; }
.audio-wrap audio { width: 100%; }
.meta-line { font-size: 0.82rem; color: var(--muted); margin-top: 6px; }
.unit { margin: 0 0 10px; font-size: 0.92rem; }
.unit.quote { background: var(--quote-bg); border-left: 3px solid var(--quote-bar); padding: 8px 12px; border-radius: 4px; }
.unit.image_narration { background: var(--ok-bg); padding: 8px 12px; border-radius: 6px; }
.unit-tag { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); margin-right: 6px; }
table { width: 100%; border-collapse: collapse; font-size: 0.84rem; margin-top: 8px; }
th, td { text-align: left; padding: 8px; border-bottom: 1px solid var(--border); vertical-align: top; }
th { color: var(--muted); font-weight: 500; }
.pill { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 0.74rem; font-weight: 600; }
.pill.narrate { background: var(--ok-bg); color: var(--ok-text); }
.pill.skip { background: var(--skip-bg); color: var(--skip-text); }
.pill.error { background: var(--err-bg); color: var(--err-text); }
"""

CLIENT_JS = """
const editor = () => document.getElementById('source-text');

function insertAtCursor(el, snippet) {
  const start = el.selectionStart ?? el.value.length;
  const end = el.selectionEnd ?? el.value.length;
  const before = el.value.slice(0, start);
  const after = el.value.slice(end);
  const prefix = before && !before.endsWith('\\n\\n') ? (before.endsWith('\\n') ? '\\n' : '\\n\\n') : '';
  const suffix = after && !after.startsWith('\\n') ? '\\n\\n' : '\\n';
  el.value = before + prefix + snippet + suffix + after;
  el.focus();
  refreshThumbs();
}

async function uploadImageFile(file) {
  const fd = new FormData();
  fd.append('file', file);
  const res = await fetch('/upload-image', { method: 'POST', body: fd });
  if (!res.ok) { alert('Image upload failed'); return; }
  const data = await res.json();
  insertAtCursor(editor(), `![](${data.url})`);
}

function refreshThumbs() {
  const text = editor()?.value || '';
  const box = document.getElementById('image-thumbs');
  if (!box) return;
  const matches = [...text.matchAll(/!\\[[^\\]]*\\]\\(([^)\\s]+)[^)]*\\)/g)];
  box.innerHTML = '';
  for (const m of matches) {
    const img = document.createElement('img');
    img.src = m[1];
    img.alt = 'Embedded image';
    img.title = m[1];
    box.appendChild(img);
  }
}

document.addEventListener('DOMContentLoaded', () => {
  const el = editor();
  const picker = document.getElementById('image-file-input');
  if (picker) {
    picker.addEventListener('change', async (e) => {
      for (const f of e.target.files) await uploadImageFile(f);
      picker.value = '';
    });
  }
  if (el) {
    el.addEventListener('input', refreshThumbs);
    el.addEventListener('paste', async (e) => {
      const items = e.clipboardData?.items || [];
      for (const item of items) {
        if (item.type.startsWith('image/')) {
          e.preventDefault();
          const file = item.getAsFile();
          if (file) await uploadImageFile(file);
        }
      }
    });
    el.addEventListener('dragover', (e) => e.preventDefault());
    el.addEventListener('drop', async (e) => {
      const files = [...(e.dataTransfer?.files || [])].filter(f => f.type.startsWith('image/'));
      if (files.length) {
        e.preventDefault();
        for (const f of files) await uploadImageFile(f);
      }
    });
    refreshThumbs();
  }
});

async function loadSample(kind) {
  const res = await fetch(`/sample/${kind}`);
  if (res.ok) {
    editor().value = await res.text();
    refreshThumbs();
  }
}
"""


def voice_label(voice: str) -> str:
    slug = voice.removeprefix("fish-hifi:")
    return next((v["label"] for v in load_hifi_voices() if v.get("slug") == slug), "narrator's voice")


def render_result(
    units: list[SpokenUnit],
    image_report: list[dict[str, Any]],
    skipped_captions: int,
    *,
    audio_id: str | None = None,
    audio_duration: float | None = None,
    elapsed_sec: float | None = None,
    tts_model: str = "",
    speaker_error: str = "",
) -> Div:
    blocks = []
    if speaker_error:
        blocks.append(
            Div(
                f"Could not identify who is quoted, so the narrator's voice reads the quotes: {speaker_error}",
                cls="card error-box",
            )
        )

    if audio_id:
        blocks.append(
            Div(
                Audio(controls=True, autoplay=True, src=f"/audio/{audio_id}"),
                Div(
                    f"Model: {tts_model} · Audio: {audio_duration:.1f} s · Generated in {elapsed_sec:.1f} s · "
                    f"Spoken blocks: {len(units)} · Captions skipped: {skipped_captions}",
                    cls="meta-line",
                ),
                cls="card audio-wrap",
            )
        )
    else:
        blocks.append(
            Div(
                Div(
                    f"Script preview ready · Spoken blocks: {len(units)} · Captions skipped: {skipped_captions} · "
                    f"Images checked: {len(image_report)}",
                    cls="meta-line",
                    style="margin-top:0;",
                ),
                cls="card",
            )
        )

    if image_report:
        rows = [
            Tr(
                Td(Img(src=item["url"], style="height:44px;border-radius:4px;border:1px solid #e3e4e8;")),
                Td(Span(item["verdict"].upper(), cls=f"pill {item['verdict']}")),
                Td(Code(item["category"])),
                Td(item["reason"] or item["caption"]),
                Td(item["narration"] or "—"),
            )
            for item in image_report
        ]
        blocks.append(
            Div(
                H2("Images (Gemma 4 E2B local gate)"),
                Table(
                    Thead(Tr(Th("Image"), Th("Action"), Th("Type"), Th("Reason"), Th("Spoken text"))),
                    Tbody(*rows),
                ),
                cls="card",
            )
        )

    unit_els = []
    for u in units:
        tag = {"prose": "", "list_item": "list", "quote": "quote", "image_narration": "diagram/chart"}[u.kind]
        if u.speaker:
            tag = f"quote: {u.speaker.name}, {u.speaker.gender}, {voice_label(u.voice)}"
        unit_els.append(
            Div(
                Span(tag, cls="unit-tag") if tag else "",
                u.text,
                cls=f"unit {u.kind}",
            )
        )
    blocks.append(Div(H2("Spoken script"), *unit_els, cls="card"))
    return Div(*blocks, id="result")


app, rt = fast_app(
    pico=False,
    default_hdrs=False,
    hdrs=(
        Meta(charset="utf-8"),
        Meta(name="viewport", content="width=device-width, initial-scale=1"),
        Title("Deepwell Narration Studio"),
        Script(src="https://unpkg.com/htmx.org@2.0.4"),
        Style(CSS),
    ),
)


@rt("/")
def index():
    hifi_options = [
        Option(v["label"], value=value, selected=value == DEFAULT_NARRATOR_VOICE)
        for v in load_hifi_voices()
        for value in [f"fish-hifi:{v['slug']}"]
    ]
    return Html(
        Head(
            Meta(charset="utf-8"),
            Meta(name="viewport", content="width=device-width, initial-scale=1"),
            Title("Deepwell Narration Studio"),
            Script(src="https://unpkg.com/htmx.org@2.0.4"),
            Style(CSS),
        ),
        Body(
            Main(
                Div(
                    H1("Deepwell Narration Studio"),
                    Small("Lists numbered · Captions skipped · Gemma 4 LiteRT image gate", cls="hint"),
                    style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:16px;gap:12px;flex-wrap:wrap;",
                ),
                Form(
                    Div(
                        Div(
                            Label("Article text (Markdown)", fr="source-text", style="font-weight:600;font-size:0.9rem;"),
                            Div(
                                Button("Add image", type="button", cls="subtle", onclick="document.getElementById('image-file-input').click()"),
                                Button("Sample excerpt", type="button", cls="subtle", onclick="loadSample('excerpt')"),
                                Button("Full sample article", type="button", cls="subtle", onclick="loadSample('full')"),
                                Input(id="image-file-input", type="file", accept="image/*", multiple=True, style="display:none;"),
                                cls="btn-row",
                            ),
                            cls="toolbar",
                        ),
                        Textarea(SAMPLE_EXCERPT, id="source-text", name="source_text"),
                        Div(id="image-thumbs", cls="thumbs"),
                        P("Tip: paste or drag an image straight into the text box to embed it.", cls="hint", style="margin:6px 0 0;"),
                        Div(
                            Div(
                                Label("Narrator voice", fr="tts-model"),
                                Select(
                                    Option("Caramel-2 Female (local MLX)", value="caramel-female"),
                                    Option("Caramel-2 Male (local MLX)", value="caramel-male"),
                                    Option("Fish Audio Drama 3 (default ref)", value="fish-auto"),
                                    *hifi_options,
                                    id="tts-model",
                                    name="tts_model",
                                ),
                                cls="field",
                            ),
                            Div(
                                Label("Quote voices", fr="quote-voices"),
                                Select(
                                    Option("By speaker (Helen Taylor / Phil Benson)", value="by_speaker", selected=True),
                                    Option("Same as narrator", value="narrator"),
                                    id="quote-voices",
                                    name="quote_voices",
                                ),
                                cls="field",
                            ),
                            Div(
                                Label("List numbering", fr="list-style"),
                                Select(
                                    Option("1. / 2. / 3.", value="digits", selected=True),
                                    Option("One. / Two. / Three.", value="cardinals"),
                                    Option("First, / Second, / Third,", value="ordinals"),
                                    id="list-style",
                                    name="list_style",
                                ),
                                cls="field",
                            ),
                            Div(
                                Label("Quoted text", fr="quote-style"),
                                Select(
                                    Option("Pause + warm EQ + slight pace dip", value="eq_tempo", selected=True),
                                    Option("Soft entry/exit chime + pause", value="chime"),
                                    Option("Model cue (thoughtful/softly) + pause", value="model_cue"),
                                    Option("Smart verbal ('Quoting:' if unattributed)", value="smart_verbal"),
                                    Option("Off (baseline)", value="none"),
                                    id="quote-style",
                                    name="quote_style",
                                ),
                                cls="field",
                            ),
                            Div(
                                Label("Charts & diagrams", fr="image-mode"),
                                Select(
                                    Option("Local Gemma 4 E2B (LiteRT)", value="litert", selected=True),
                                    Option("Gemini 2.5 Flash (cloud)", value="gemini"),
                                    Option("Skip all images", value="skip"),
                                    id="image-mode",
                                    name="image_mode",
                                ),
                                cls="field",
                            ),
                            cls="controls",
                        ),
                        Div(
                            Button(
                                "Narrate",
                                type="submit",
                                cls="primary",
                                hx_post="/narrate",
                                hx_target="#result",
                                hx_swap="outerHTML",
                                hx_indicator="#studio-form",
                            ),
                            Button(
                                "Preview script only",
                                type="button",
                                hx_post="/preview",
                                hx_include="#studio-form",
                                hx_target="#result",
                                hx_swap="outerHTML",
                                hx_indicator="#studio-form",
                            ),
                            Span("Working…", cls="status"),
                            cls="btn-row",
                        ),
                        cls="card",
                    ),
                    id="studio-form",
                ),
                Div(id="result"),
            ),
            Script(CLIENT_JS),
        ),
    )


@rt("/sample/{kind}")
def get_sample(kind: str):
    if kind == "full" and SAMPLE_ARTICLE_PATH.is_file():
        return Response(strip_frontmatter(SAMPLE_ARTICLE_PATH.read_text(encoding="utf-8")).strip(), media_type="text/plain")
    return Response(SAMPLE_EXCERPT, media_type="text/plain")


@rt("/upload-image", methods=["POST"])
async def upload_image(request: Request):
    form = await request.form()
    upload = form.get("file")
    if upload is None:
        return Response(json.dumps({"error": "No file provided"}), status_code=400, media_type="application/json")
    data = await upload.read()
    ext = Path(getattr(upload, "filename", "image.png") or "image.png").suffix.lower() or ".png"
    if ext not in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
        ext = ".png"
    image_id = uuid.uuid4().hex[:12]
    (UPLOAD_DIR / f"{image_id}{ext}").write_bytes(data)
    return Response(json.dumps({"url": f"/img/{image_id}"}), media_type="application/json")


@rt("/img/{image_id}")
def serve_upload(image_id: str):
    safe_id = Path(image_id).name
    matches = list(UPLOAD_DIR.glob(f"{safe_id}.*"))
    if not matches:
        return Response("Not found", status_code=404)
    p = matches[0]
    mime = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
    return Response(p.read_bytes(), media_type=mime)


@rt("/audio/{audio_id}")
def serve_audio(audio_id: str):
    data = AUDIO_CACHE.get(audio_id)
    if data is None:
        return Response("Audio not found", status_code=404)
    return Response(data, media_type="audio/wav")


def speakers_for_form(form: Any, source_text: str) -> tuple[dict[int, Speaker], str]:
    """Return the quote speakers if the form asks for them, and an error message if they could not be found."""
    if str(form.get("quote_voices") or "by_speaker") != "by_speaker":
        return {}, ""
    try:
        return find_quote_speakers(source_text), ""
    except Exception as exc:
        return {}, str(exc)


@rt("/preview", methods=["POST"])
async def preview_script(request: Request):
    form = await request.form()
    source_text = str(form.get("source_text") or "")
    list_style = str(form.get("list_style") or "digits")
    image_mode = str(form.get("image_mode") or "litert")
    try:
        speakers, speaker_error = speakers_for_form(form, source_text)
        units, image_report, skipped_captions = build_narration_plan(
            source_text, list_style=list_style, image_mode=image_mode, speakers=speakers
        )
        return render_result(units, image_report, skipped_captions, speaker_error=speaker_error)
    except Exception as exc:
        return Div(Div(f"Preview failed: {exc}", cls="error-box"), id="result")


@rt("/narrate", methods=["POST"])
async def narrate(request: Request):
    form = await request.form()
    source_text = str(form.get("source_text") or "")
    tts_model = str(form.get("tts_model") or DEFAULT_NARRATOR_VOICE)
    list_style = str(form.get("list_style") or "digits")
    quote_style = str(form.get("quote_style") or "eq_tempo")
    image_mode = str(form.get("image_mode") or "litert")
    try:
        t0 = time.perf_counter()
        speakers, speaker_error = speakers_for_form(form, source_text)
        units, image_report, skipped_captions = build_narration_plan(
            source_text, list_style=list_style, image_mode=image_mode, speakers=speakers
        )
        wav_bytes = synthesize_units(units, tts_model=tts_model, quote_style=quote_style)
        elapsed = time.perf_counter() - t0
        audio_id = uuid.uuid4().hex[:12]
        AUDIO_CACHE[audio_id] = wav_bytes
        # Keep memory bounded to last 12 takes
        while len(AUDIO_CACHE) > 12:
            AUDIO_CACHE.pop(next(iter(AUDIO_CACHE)))
        return render_result(
            units,
            image_report,
            skipped_captions,
            audio_id=audio_id,
            audio_duration=_wav_duration(wav_bytes),
            elapsed_sec=elapsed,
            tts_model=tts_model,
            speaker_error=speaker_error,
        )
    except Exception as exc:
        return Div(Div(f"Narration failed: {exc}", cls="error-box"), id="result")


def main() -> None:
    port = int(os.getenv("NARRATION_STUDIO_PORT", "8001"))
    print(f"Deepwell Narration Studio running at http://127.0.0.1:{port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
