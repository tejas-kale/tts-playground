"""Gemini inline-cue annotator and verbatim-word verification for Fish Audio Drama 3."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Protocol

from tts_playground.deepwell_worker.config import WorkerConfig

_BRACKET_CUE_RE = re.compile(r"\[[^\]]*\]")
_XML_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9_-]*(?:\s+[^>]*)?>")
_BOLD_ITALIC_STAR_RE = re.compile(r"\*\*\*([^*]+?)\*\*\*")
_BOLD_STAR_RE = re.compile(r"\*\*([^*]+?)\*\*")
_ITALIC_STAR_RE = re.compile(r"(?<!\*)\*([^*\n]+?)\*(?!\*)")
_BOLD_UNDER_RE = re.compile(r"(?<!\w)__([^_\n]+?)__(?!\w)")
_ITALIC_UNDER_RE = re.compile(r"(?<!\w)_([^_\n]+?)_(?!\w)")
_WORD_RE = re.compile(r"[^\W_]+(?:['\-][^\W_]+)*", re.UNICODE)

_SYSTEM_INSTRUCTIONS = """\
You are an audiobook narration director preparing plain article or book prose for \
Fish Audio Drama 3 (single-narrator audiobook delivery).

Your job is to insert sparse, natural inline Fish Audio Drama 3 delivery cues while \
keeping EVERY SINGLE SPOKEN WORD 100% VERBATIM.

Allowed annotations:
1. Square-bracket delivery cues placed immediately before the clause they affect, e.g.:
   [curious, questioning], [dryly, quoting], [thoughtful, slightly slower], \
[softly, deliberate], [warm], [calm].
2. Paired XML emphasis tags around italicised or key phrases:
   <emphasis>exact phrase</emphasis>

Strict rules:
- NEVER add, delete, reorder, expand, contract, or rewrite ANY spoken word.
- Strip raw Markdown emphasis markers (*, **, ***, _, __) and express their emphasis \
with <emphasis>...</emphasis> tags instead. Do not leave raw asterisks in the output.
- Do not add commentary, markdown fences, or explanations. Return ONLY the annotated paragraph.
"""

_STRICT_RETRY_ADDENDUM = """\
CRITICAL VERBATIM CHECK FAILED ON THE PREVIOUS ATTEMPT.
You MUST output the EXACT same spoken words in the EXACT same order as the input paragraph.
Only insert [bracketed cues] and <emphasis>...</emphasis> tags, and remove raw Markdown \
emphasis markers (* or _). Do not alter a single word.
"""


class AnnotatorBackend(Protocol):
    def __call__(self, paragraph: str, *, model_id: str, strict_retry: bool) -> str: ...


@dataclass(frozen=True)
class ParagraphAnnotation:
    index: int
    source_text: str
    clean_text: str
    annotated_text: str
    synthesis_text: str
    used_fallback: bool
    fallback_reason: str | None
    attempts: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "source_text": self.source_text,
            "annotated_text": self.annotated_text,
            "synthesis_text": self.synthesis_text,
            "used_fallback": self.used_fallback,
            "fallback_reason": self.fallback_reason,
            "attempts": self.attempts,
        }


def strip_markdown_emphasis(text: str) -> str:
    """Remove raw Markdown emphasis markers (*, **, ***, _, __) while preserving words."""
    out = text
    out = _BOLD_ITALIC_STAR_RE.sub(r"\1", out)
    out = _BOLD_STAR_RE.sub(r"\1", out)
    out = _ITALIC_STAR_RE.sub(r"\1", out)
    out = _BOLD_UNDER_RE.sub(r"\1", out)
    out = _ITALIC_UNDER_RE.sub(r"\1", out)
    # Remove any stray unmatched asterisks so Drama 3 never stumbles on formatting symbols.
    out = out.replace("*", "")
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def strip_drama3_annotations(text: str) -> str:
    """Strip square-bracket delivery cues and paired XML-style tags."""
    out = _BRACKET_CUE_RE.sub(" ", text)
    out = _XML_TAG_RE.sub("", out)
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def normalise_words(text: str) -> list[str]:
    """Extract Unicode-aware normalised spoken word sequence for strict verbatim comparison."""
    normalised = unicodedata.normalize("NFKC", text).replace("\u2019", "'").replace("\u2018", "'")
    return [m.group(0).casefold() for m in _WORD_RE.finditer(normalised)]


def is_verbatim_match(clean_source: str, candidate_annotated: str) -> bool:
    """Return True iff candidate_annotated preserves every spoken word in clean_source."""
    stripped_candidate = strip_markdown_emphasis(strip_drama3_annotations(candidate_annotated))
    return normalise_words(clean_source) == normalise_words(stripped_candidate)


class GeminiAnnotator:
    """Default Gemini API annotator backend using google-genai."""

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key

    def __call__(self, paragraph: str, *, model_id: str, strict_retry: bool) -> str:
        if not self._api_key:
            raise RuntimeError(
                "Gemini API key is not configured. Set GEMINI_API_KEY or gemini_api_key in worker config."
            )
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError("google-genai package is not installed.") from exc

        instructions = _SYSTEM_INSTRUCTIONS
        if strict_retry:
            instructions = f"{instructions}\n\n{_STRICT_RETRY_ADDENDUM}"

        client = genai.Client(api_key=self._api_key)
        response = client.models.generate_content(
            model=model_id,
            contents=paragraph,
            config=types.GenerateContentConfig(
                system_instruction=instructions,
                temperature=0.2 if strict_retry else 0.4,
            ),
        )
        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise RuntimeError(f"Gemini annotator ({model_id}) returned an empty response.")
        return text


def build_default_annotator(config: WorkerConfig) -> AnnotatorBackend:
    return GeminiAnnotator(api_key=config.resolved_gemini_api_key())


def annotate_paragraph(
    index: int,
    paragraph: str,
    *,
    backend: AnnotatorBackend,
    model_id: str,
    annotation_enabled: bool = True,
) -> ParagraphAnnotation:
    """Annotate one paragraph with a strict verbatim-word guard and single retry fallback."""
    clean_source = strip_markdown_emphasis(paragraph)
    if not annotation_enabled or not clean_source:
        return ParagraphAnnotation(
            index=index,
            source_text=paragraph,
            clean_text=clean_source,
            annotated_text=clean_source,
            synthesis_text=clean_source,
            used_fallback=False,
            fallback_reason=None,
            attempts=0,
        )

    last_reason = "verbatim_mismatch"
    for attempt in (1, 2):
        strict_retry = attempt == 2
        try:
            raw_candidate = backend(paragraph, model_id=model_id, strict_retry=strict_retry) or ""
        except Exception as exc:
            last_reason = f"annotator_error: {exc}"
            continue

        # Preserve raw_candidate untouched for golden-set metadata, while cleaning raw
        # Markdown emphasis markers separately for Fish Drama 3 synthesis.
        synthesis_candidate = strip_markdown_emphasis(raw_candidate)
        if synthesis_candidate and is_verbatim_match(clean_source, raw_candidate):
            return ParagraphAnnotation(
                index=index,
                source_text=paragraph,
                clean_text=clean_source,
                annotated_text=raw_candidate,
                synthesis_text=synthesis_candidate,
                used_fallback=False,
                fallback_reason=None,
                attempts=attempt,
            )
        last_reason = "verbatim_mismatch"

    return ParagraphAnnotation(
        index=index,
        source_text=paragraph,
        clean_text=clean_source,
        annotated_text=clean_source,
        synthesis_text=clean_source,
        used_fallback=True,
        fallback_reason=last_reason,
        attempts=2,
    )
