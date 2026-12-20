"""Audio post-processing, sentence cue injection, and ffmpeg encoding for the Deepwell worker."""

from __future__ import annotations

import array
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from collections.abc import Sequence
from pathlib import Path

_ABBREVIATIONS: frozenset[str] = frozenset(
    {"mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "e.g.", "i.e.", "vs.", "etc."}
)
_TRAILING_QUOTE_CHARS = "\"'”’)]»*_"
_LEADING_QUOTE_CHARS = "\"'“‘(["
_XML_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9_-]*(?:\s+[^>]*)?>")
_BOLD_ITALIC_STAR_RE = re.compile(r"\*\*\*([^*]+?)\*\*\*")
_BOLD_STAR_RE = re.compile(r"\*\*([^*]+?)\*\*")
_ITALIC_STAR_RE = re.compile(r"(?<!\*)\*([^*\n]+?)\*(?!\*)")
_BOLD_UNDER_RE = re.compile(r"(?<!\w)__([^_\n]+?)__(?!\w)")
_ITALIC_UNDER_RE = re.compile(r"(?<!\w)_([^_\n]+?)_(?!\w)")


def strip_markdown_emphasis(text: str) -> str:
    """Remove raw Markdown emphasis markers (*, **, ***, _, __) while preserving Drama 3 tags."""
    out = text
    out = _BOLD_ITALIC_STAR_RE.sub(r"\1", out)
    out = _BOLD_STAR_RE.sub(r"\1", out)
    out = _ITALIC_STAR_RE.sub(r"\1", out)
    out = _BOLD_UNDER_RE.sub(r"\1", out)
    out = _ITALIC_UNDER_RE.sub(r"\1", out)
    out = out.replace("*", "")
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def is_ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def split_paragraphs(text: str) -> list[str]:
    """Split text on blank lines into non-empty stripped paragraphs."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    return [p.strip() for p in re.split(r"\n\s*\n+", cleaned) if p.strip()]


def _strip_xml_tags(token: str) -> str:
    return _XML_TAG_RE.sub("", token)


def _ends_sentence(token: str) -> bool:
    stripped = _strip_xml_tags(token).rstrip(_TRAILING_QUOTE_CHARS)
    return bool(stripped) and stripped[-1] in ".!?"


def _is_abbreviation(token: str) -> bool:
    cleaned = _strip_xml_tags(token).lstrip(_LEADING_QUOTE_CHARS).rstrip(_TRAILING_QUOTE_CHARS)
    if cleaned.lower() in _ABBREVIATIONS:
        return True
    return len(cleaned) == 2 and cleaned[0].isupper() and cleaned[1] == "."


def split_sentences(paragraph: str) -> list[str]:
    """Split a paragraph into sentences while keeping abbreviations and initials intact."""
    tokens = paragraph.split()
    if not tokens:
        return []
    sentences: list[str] = []
    current: list[str] = []
    for idx, tok in enumerate(tokens):
        current.append(tok)
        if _ends_sentence(tok) and not _is_abbreviation(tok) and idx < len(tokens) - 1:
            sentences.append(" ".join(current))
            current = []
    if current:
        sentences.append(" ".join(current))
    return sentences


def inject_sentence_cue(paragraph: str, sentence_cue: str) -> str:
    """Insert an inline pause cue between sentences while preserving abbreviations."""
    cue_clean = (sentence_cue or "").strip()
    if not cue_clean:
        return paragraph
    sentences = split_sentences(paragraph)
    if len(sentences) <= 1:
        return paragraph
    return f" {cue_clean} ".join(sentences)


def floats_to_wav_bytes(samples: Sequence[float], sample_rate: int) -> bytes:
    """Convert mono float samples in [-1.0, 1.0] to a 16-bit little-endian RIFF WAV."""
    pcm = array.array("h")
    for s in samples:
        if s > 1.0:
            s = 1.0
        elif s < -1.0:
            s = -1.0
        pcm.append(int(round(s * 32767.0)))
    if sys.byteorder != "little":
        pcm.byteswap()

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def apply_tempo_wav(wav_bytes: bytes, tempo: float) -> bytes:
    """Pitch-preserving time stretch via ffmpeg atempo (supports any tempo > 0)."""
    if tempo <= 0:
        raise ValueError(f"tempo must be positive, got {tempo}.")
    if abs(tempo - 1.0) <= 1e-3:
        return wav_bytes

    factors: list[float] = []
    rem = float(tempo)
    while rem > 2.0:
        factors.append(2.0)
        rem /= 2.0
    while rem < 0.5:
        factors.append(0.5)
        rem /= 0.5
    factors.append(rem)
    filter_str = ",".join(f"atempo={f:.6f}" for f in factors)

    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "wav",
            "-i",
            "pipe:0",
            "-filter:a",
            filter_str,
            "-f",
            "wav",
            "pipe:1",
        ],
        input=wav_bytes,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg atempo failed: {stderr}")
    return proc.stdout


def _extract_wav_pcm(wav_bytes: bytes) -> tuple[bytes, int, int, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        return (
            wf.readframes(wf.getnframes()),
            wf.getnchannels(),
            wf.getsampwidth(),
            wf.getframerate(),
        )


def _wrap_pcm_wav(pcm: bytes, nchannels: int, sampwidth: int, framerate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(nchannels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(framerate)
        wf.writeframes(pcm)
    return buf.getvalue()


def stitch_paragraph_chunks_wav(
    paragraph_chunk_wavs: list[list[bytes]],
    *,
    tempo: float,
    chunk_pause_ms: int,
    paragraph_pause_ms: int,
) -> tuple[bytes, list[bytes]]:
    """Apply tempo to each speech chunk, then insert uncompressed chunk and paragraph pauses.

    Returns (full_stitched_wav, per_paragraph_wavs).
    """
    if not paragraph_chunk_wavs:
        raise ValueError("No audio chunks to stitch.")

    params: tuple[int, int, int] | None = None
    per_paragraph_pcms: list[bytes] = []

    for chunks in paragraph_chunk_wavs:
        if not chunks:
            raise ValueError("Encountered empty chunk list for a paragraph.")
        para_parts: list[bytes] = []
        for c_idx, chunk_wav in enumerate(chunks):
            stretched = apply_tempo_wav(chunk_wav, tempo)
            pcm, nchannels, sampwidth, framerate = _extract_wav_pcm(stretched)
            if params is None:
                params = (nchannels, sampwidth, framerate)
            elif (nchannels, sampwidth, framerate) != params:
                raise ValueError(
                    f"Incompatible WAV parameters across chunks: expected {params}, "
                    f"got {(nchannels, sampwidth, framerate)}"
                )
            if c_idx > 0 and chunk_pause_ms > 0:
                gap_frames = int(framerate * chunk_pause_ms / 1000)
                para_parts.append(b"\x00" * (gap_frames * nchannels * sampwidth))
            para_parts.append(pcm)
        per_paragraph_pcms.append(b"".join(para_parts))

    assert params is not None
    nchannels, sampwidth, framerate = params
    per_paragraph_wavs = [
        _wrap_pcm_wav(pcm, nchannels, sampwidth, framerate) for pcm in per_paragraph_pcms
    ]

    para_gap_frames = int(framerate * max(0, paragraph_pause_ms) / 1000)
    para_silence = b"\x00" * (para_gap_frames * nchannels * sampwidth)

    full_parts: list[bytes] = []
    for p_idx, para_pcm in enumerate(per_paragraph_pcms):
        if p_idx > 0 and para_silence:
            full_parts.append(para_silence)
        full_parts.append(para_pcm)

    full_wav = _wrap_pcm_wav(b"".join(full_parts), nchannels, sampwidth, framerate)
    return full_wav, per_paragraph_wavs


def encode_audio(
    wav_bytes: bytes,
    *,
    codec: str,
    bitrate_kbps: int = 128,
) -> tuple[bytes, str, str]:
    """Encode WAV audio to compressed MP3 or M4A via ffmpeg.

    Returns (encoded_bytes, media_type, file_ext).
    """
    codec_norm = codec.lower()
    if codec_norm == "mp3":
        media_type = "audio/mpeg"
        ext = "mp3"
        codec_args = ["-c:a", "libmp3lame", "-b:a", f"{bitrate_kbps}k"]
    elif codec_norm == "m4a":
        media_type = "audio/mp4"
        ext = "m4a"
        codec_args = ["-c:a", "aac", "-b:a", f"{bitrate_kbps}k", "-movflags", "+faststart"]
    else:
        raise ValueError(f"Unsupported output codec: {codec!r}. Expected 'mp3' or 'm4a'.")

    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "input.wav"
        out_path = Path(tmp) / f"output.{ext}"
        in_path.write_bytes(wav_bytes)
        proc = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(in_path),
                *codec_args,
                str(out_path),
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg {codec_norm} encoding failed: {stderr}")
        return out_path.read_bytes(), media_type, ext


def probe_audio_duration_seconds(audio_bytes: bytes, ext: str) -> float | None:
    """Measure audio duration via ffprobe (or wave for WAV), returning None if unavailable."""
    if ext.lower() == "wav":
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                if wf.getframerate() > 0:
                    return round(wf.getnframes() / wf.getframerate(), 3)
        except wave.Error:
            return None

    if shutil.which("ffprobe") is None:
        return None

    with tempfile.NamedTemporaryFile(suffix=f".{ext.lstrip('.')}", delete=True) as fh:
        fh.write(audio_bytes)
        fh.flush()
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                fh.name,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        return None
    try:
        parsed = json.loads(proc.stdout)
        raw_dur = parsed.get("format", {}).get("duration")
        return round(float(raw_dur), 3) if raw_dur is not None else None
    except (ValueError, TypeError, json.JSONDecodeError):
        return None
