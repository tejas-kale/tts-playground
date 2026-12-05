"""Text processing utilities: pronunciation lexicon, style prompt builder, and PCM-to-WAV encoding."""

from __future__ import annotations

import io
import re
import wave
from dataclasses import dataclass


@dataclass(frozen=True)
class PronunciationRule:
    term: str
    phonetic: str


def parse_pronunciation_rules(raw: str) -> list[PronunciationRule]:
    """Parse newline-separated 'term => phonetic' or 'term = phonetic' rules."""
    rules: list[PronunciationRule] = []
    for line in (raw or "").splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        if "=>" in cleaned:
            term, phonetic = cleaned.split("=>", 1)
        elif "=" in cleaned:
            term, phonetic = cleaned.split("=", 1)
        elif "->" in cleaned:
            term, phonetic = cleaned.split("->", 1)
        else:
            continue
        term = term.strip()
        phonetic = phonetic.strip()
        if term and phonetic:
            rules.append(PronunciationRule(term=term, phonetic=phonetic))
    return rules


def format_pronunciation_rules(rules: list[PronunciationRule] | tuple[tuple[str, str], ...]) -> str:
    """Format rules back into clean 'term => phonetic' lines."""
    lines: list[str] = []
    for item in rules:
        if isinstance(item, PronunciationRule):
            lines.append(f"{item.term} => {item.phonetic}")
        else:
            lines.append(f"{item[0]} => {item[1]}")
    return "\n".join(lines)


def apply_pronunciation_lexicon(text: str, rules: list[PronunciationRule]) -> tuple[str, list[str]]:
    """Apply whole-word case-insensitive pronunciation substitutions.

    Returns the transformed text and a list of descriptions of applied replacements.
    """
    if not text or not rules:
        return text, []

    result = text
    applied: list[str] = []
    # Sort longest terms first so multi-word phrases match before sub-words
    for rule in sorted(rules, key=lambda r: len(r.term), reverse=True):
        pattern = re.compile(rf"(?<!\w){re.escape(rule.term)}(?!\w)", re.IGNORECASE)
        new_result, count = pattern.subn(rule.phonetic, result)
        if count > 0:
            result = new_result
            applied.append(f"{rule.term} → {rule.phonetic} ({count}×)")
    return result, applied


def build_gemini_prompt(text: str, style_instructions: str) -> str:
    """Combine Director's Notes and verbatim transcript for Gemini TTS models.

    When style instructions are provided, wraps the request cleanly so the model
    follows the direction without reading the instructions aloud.
    """
    clean_text = text.strip()
    clean_style = (style_instructions or "").strip()
    if not clean_style:
        return clean_text
    return (
        "# DIRECTOR'S NOTES\n"
        f"{clean_style}\n\n"
        "#### TRANSCRIPT\n"
        f"{clean_text}"
    )


def strip_gemini_tags_for_openrouter(text: str) -> str:
    """Optionally translate Gemini angle-bracket pause tags into natural punctuation for non-Gemini models."""
    replacements = {
        "<short pause>": "...",
        "<long pause>": "... ...",
        "<breath>": "",
        "<sigh>": "",
        "<soft laugh>": "",
        "<laugh>": "",
        "<gasp>": "",
    }
    out = text
    for tag, rep in replacements.items():
        out = re.sub(re.escape(tag), rep, out, flags=re.IGNORECASE)
    # Collapse double spaces left by removed tags
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def pcm_to_wav(
    pcm_bytes: bytes,
    sample_rate: int = 24000,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """Wrap raw signed PCM bytes in a standard RIFF WAV container."""
    if pcm_bytes[:4] == b"RIFF" and pcm_bytes[8:12] == b"WAVE":
        return pcm_bytes
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def estimate_wav_duration_seconds(wav_bytes: bytes) -> float | None:
    """Return duration in seconds if bytes are a valid WAV file, else None."""
    if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF":
        return None
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0:
                return round(frames / rate, 2)
    except wave.Error:
        return None
    return None
