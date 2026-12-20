"""Deepwell-style document chunking, content-addressed chunk cache keys, and audio stitching."""

from __future__ import annotations

import hashlib
import io
import re
import struct
import wave

# Limits replicated from Deepwell's NarrationScript.swift (originally from readcast)
WORD_LIMIT = 350
CHAR_LIMIT = 1900
TARGET_WORDS = 120
HARD_CUT_WORDS = 200

# Larger chunks for Gemini TTS to reduce independent chunk boundaries and tempo drift
GEMINI_WORD_LIMIT = 700
GEMINI_CHAR_LIMIT = 4500
GEMINI_TARGET_WORDS = 450
GEMINI_HARD_CUT_WORDS = 400

_ABBREVIATIONS: frozenset[str] = frozenset(
    {"mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "e.g.", "i.e.", "vs.", "etc."}
)
_TRAILING_QUOTE_CHARS = "\"'”’)]»*_"
_LEADING_QUOTE_CHARS = "\"'“‘(["


def _word_count(text: str) -> int:
    return len(text.split())


def _fits(text: str, *, word_limit: int = WORD_LIMIT, char_limit: int = CHAR_LIMIT) -> bool:
    return _word_count(text) <= word_limit and len(text) <= char_limit


def _ends_sentence(token: str) -> bool:
    stripped = token.rstrip(_TRAILING_QUOTE_CHARS)
    return bool(stripped) and stripped[-1] in ".!?"


def _is_abbreviation(token: str) -> bool:
    cleaned = token.lstrip(_LEADING_QUOTE_CHARS).rstrip(_TRAILING_QUOTE_CHARS)
    if cleaned.lower() in _ABBREVIATIONS:
        return True
    return len(cleaned) == 2 and cleaned[0].isupper() and cleaned[1] == "."


def _split_sentences(block: str) -> list[str]:
    """Split a block into sentences while keeping abbreviations and initials intact."""
    tokens = block.split()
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


def _hard_cut_words(
    text: str,
    *,
    hard_cut_words: int = HARD_CUT_WORDS,
    char_limit: int = CHAR_LIMIT,
) -> list[str]:
    """Fallback for an oversized single sentence: cut at hard_cut_words while respecting char_limit."""
    tokens = text.split()
    pieces: list[str] = []
    i = 0
    while i < len(tokens):
        batch = tokens[i : i + hard_cut_words]
        candidate = " ".join(batch)
        # If extraordinarily long tokens exceed char_limit, shrink batch to fit
        while len(candidate) > char_limit and len(batch) > 1:
            batch = batch[:-1]
            candidate = " ".join(batch)
        pieces.append(candidate)
        i += len(batch)
    return pieces


def _split_oversized_block(
    block: str,
    *,
    word_limit: int = WORD_LIMIT,
    char_limit: int = CHAR_LIMIT,
    hard_cut_words: int = HARD_CUT_WORDS,
) -> list[str]:
    """Split a block exceeding word_limit/char_limit by sentence, packing up to limits."""
    raw_sentences = _split_sentences(block)
    pieces: list[str] = []
    for sent in raw_sentences:
        if _fits(sent, word_limit=word_limit, char_limit=char_limit):
            pieces.append(sent)
        else:
            pieces.extend(_hard_cut_words(sent, hard_cut_words=hard_cut_words, char_limit=char_limit))

    packed: list[str] = []
    cur: str | None = None
    for piece in pieces:
        if cur is not None:
            joined = f"{cur} {piece}"
            if _fits(joined, word_limit=word_limit, char_limit=char_limit):
                cur = joined
            else:
                packed.append(cur)
                cur = piece
        else:
            cur = piece
    if cur is not None:
        packed.append(cur)
    return packed


def chunk_script(
    text: str,
    *,
    target_words: int = TARGET_WORDS,
    word_limit: int = WORD_LIMIT,
    char_limit: int = CHAR_LIMIT,
    hard_cut_words: int = HARD_CUT_WORDS,
) -> list[str]:
    """Chunk a spoken script using block-aware packing rules.

    - Splits on blank lines into paragraph/heading blocks.
    - Packs whole blocks together up to `target_words`, never exceeding
      `word_limit` or `char_limit`.
    - Splits oversized blocks on sentence boundaries (preserving abbreviations/initials),
      falling back to `hard_cut_words` hard cuts if a single sentence exceeds the limits.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return []

    blocks = [
        re.sub(r"[ \t]+", " ", b.strip())
        for b in re.split(r"\n\s*\n+", cleaned)
        if b.strip()
    ]
    if not blocks:
        return []

    out: list[str] = []
    cur: str | None = None

    def close() -> None:
        nonlocal cur
        if cur is not None:
            out.append(cur)
            cur = None

    for block in blocks:
        pieces = (
            [block]
            if _fits(block, word_limit=word_limit, char_limit=char_limit)
            else _split_oversized_block(
                block,
                word_limit=word_limit,
                char_limit=char_limit,
                hard_cut_words=hard_cut_words,
            )
        )
        for piece in pieces:
            if cur is not None:
                joined = f"{cur}\n\n{piece}"
                if _word_count(cur) < target_words and _fits(joined, word_limit=word_limit, char_limit=char_limit):
                    cur = joined
                else:
                    close()
                    cur = piece
            else:
                cur = piece
        if cur is not None and _word_count(cur) >= target_words:
            close()

    close()
    return out


def chunk_script_for_provider(text: str, provider: str) -> list[str]:
    """Chunk a script using provider-appropriate sizes.

    - Google Gemini TTS uses larger chunks to cut stateless boundary drift.
    - Local MLX (Fish Audio Drama 3) chunks internally while keeping prior turns
      as voice/pacing history, so the full script is passed in one piece.
    - OpenRouter uses the default 120-word target / 1,900-char cap.
    """
    if provider == "mlx":
        cleaned = (text or "").strip()
        return [cleaned] if cleaned else []
    if provider == "google":
        return chunk_script(
            text,
            target_words=GEMINI_TARGET_WORDS,
            word_limit=GEMINI_WORD_LIMIT,
            char_limit=GEMINI_CHAR_LIMIT,
            hard_cut_words=GEMINI_HARD_CUT_WORDS,
        )
    return chunk_script(text)


def chunk_cache_key(
    *,
    provider: str,
    model: str,
    voice_spec: str,
    style_instructions: str,
    speed: float,
    response_format: str,
    chunk_text: str,
    pronunciation_rules_raw: str = "",
    strip_gemini_tags: bool = True,
) -> str:
    """Length-prefixed SHA-256 digest matching Deepwell's content-addressed chunk keys."""
    hasher = hashlib.sha256()
    parts = (
        provider,
        model,
        voice_spec,
        style_instructions.strip(),
        f"{speed:.2f}",
        response_format.lower(),
        pronunciation_rules_raw.strip(),
        "1" if strip_gemini_tags else "0",
        chunk_text,
    )
    for part in parts:
        encoded = part.encode("utf-8")
        hasher.update(struct.pack(">Q", len(encoded)))
        hasher.update(encoded)
    return hasher.hexdigest()


def stitch_wav(chunks: list[bytes], gap_ms: int = 180) -> bytes:
    """Concatenate WAV audio chunks with a brief silence gap between chunks."""
    if not chunks:
        return b""
    if len(chunks) == 1:
        return chunks[0]

    frames_list: list[bytes] = []
    params: tuple[int, int, int] | None = None  # (nchannels, sampwidth, framerate)

    for raw in chunks:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            chunk_params = (wf.getnchannels(), wf.getsampwidth(), wf.getframerate())
            if params is None:
                params = chunk_params
            elif chunk_params != params:
                raise ValueError(
                    f"Incompatible WAV chunk parameters: expected {params}, got {chunk_params}"
                )
            frames_list.append(wf.readframes(wf.getnframes()))

    assert params is not None
    nchannels, sampwidth, framerate = params
    gap_frames = int(framerate * max(0, gap_ms) / 1000)
    silence = b"\x00" * (gap_frames * nchannels * sampwidth)

    out_buf = io.BytesIO()
    with wave.open(out_buf, "wb") as out_wf:
        out_wf.setnchannels(nchannels)
        out_wf.setsampwidth(sampwidth)
        out_wf.setframerate(framerate)
        for idx, frames in enumerate(frames_list):
            if idx > 0 and silence:
                out_wf.writeframes(silence)
            out_wf.writeframes(frames)
    return out_buf.getvalue()


def _strip_id3v2(mp3_bytes: bytes) -> bytes:
    """Strip a leading ID3v2 tag header from an MP3 byte stream if present."""
    if len(mp3_bytes) >= 10 and mp3_bytes[:3] == b"ID3":
        # Synchsafe 28-bit integer in bytes 6..9
        size = (
            ((mp3_bytes[6] & 0x7F) << 21)
            | ((mp3_bytes[7] & 0x7F) << 14)
            | ((mp3_bytes[8] & 0x7F) << 7)
            | (mp3_bytes[9] & 0x7F)
        )
        end = 10 + size
        if end < len(mp3_bytes):
            return mp3_bytes[end:]
    return mp3_bytes


def stitch_mp3(chunks: list[bytes]) -> bytes:
    """Concatenate MP3 chunks, keeping the first chunk's ID3 header and stripping subsequent ones."""
    if not chunks:
        return b""
    if len(chunks) == 1:
        return chunks[0]
    parts = [chunks[0]] + [_strip_id3v2(c) for c in chunks[1:]]
    return b"".join(parts)
