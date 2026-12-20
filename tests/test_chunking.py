"""Tests for Deepwell-style document chunking, cache keys, and audio stitching."""

from __future__ import annotations

import io
import unittest
import wave

from tts_playground.chunking import (
    CHAR_LIMIT,
    GEMINI_CHAR_LIMIT,
    GEMINI_WORD_LIMIT,
    WORD_LIMIT,
    chunk_cache_key,
    chunk_script,
    chunk_script_for_provider,
    stitch_mp3,
    stitch_wav,
)
from tts_playground.text_processing import estimate_wav_duration_seconds, pcm_to_wav


class TestChunkScript(unittest.TestCase):
    def test_empty_and_whitespace_return_no_chunks(self) -> None:
        self.assertEqual(chunk_script(""), [])
        self.assertEqual(chunk_script("   \n\n  "), [])

    def test_short_text_is_single_chunk(self) -> None:
        text = "Good morning. Today we are testing narration."
        self.assertEqual(chunk_script(text), [text])

    def test_packs_small_blocks_up_to_target_words(self) -> None:
        # Heading + two 60-word paragraphs (124 words >= 120 target) pack into chunk 1;
        # the next paragraph starts chunk 2.
        heading = "Chapter One: Getting Started."
        p1 = " ".join(["alpha"] * 60) + "."
        p2 = " ".join(["beta"] * 60) + "."
        p3 = " ".join(["gamma"] * 60) + "."
        chunks = chunk_script(f"{heading}\n\n{p1}\n\n{p2}\n\n{p3}")
        self.assertEqual(len(chunks), 2)
        self.assertIn("Chapter One", chunks[0])
        self.assertIn("alpha", chunks[0])
        self.assertIn("beta", chunks[0])
        self.assertIn("gamma", chunks[1])

    def test_respects_hard_word_and_char_limits_on_long_document(self) -> None:
        # 12 paragraphs of ~80 words each (~960 words total)
        paras = [
            f"Paragraph {i}. " + " ".join([f"word{j}" for j in range(78)]) + "."
            for i in range(12)
        ]
        chunks = chunk_script("\n\n".join(paras))
        self.assertGreater(len(chunks), 3)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.split()), WORD_LIMIT)
            self.assertLessEqual(len(chunk), CHAR_LIMIT)
        # All paragraphs preserved in order
        joined = "\n\n".join(chunks)
        for i in range(12):
            self.assertIn(f"Paragraph {i}.", joined)

    def test_oversized_paragraph_splits_at_sentences_preserving_abbreviations(self) -> None:
        # Single paragraph over 350 words made of sentences with Dr. / e.g. / initials
        sentences = [
            f"Dr. Smith met J. Doe (e.g. case {i}) and discussed narration quality in detail."
            for i in range(45)
        ]
        big_para = " ".join(sentences)
        chunks = chunk_script(big_para)
        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.split()), WORD_LIMIT)
            self.assertLessEqual(len(chunk), CHAR_LIMIT)
            # Never split right after "Dr." or "J."
            self.assertFalse(chunk.endswith("Dr."))
            self.assertFalse(chunk.endswith("J."))

    def test_giant_unpunctuated_sentence_hard_cuts_within_limits(self) -> None:
        giant = " ".join(["word"] * 500)
        chunks = chunk_script(giant)
        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.split()), WORD_LIMIT)
            self.assertLessEqual(len(chunk), CHAR_LIMIT)

    def test_google_provider_uses_larger_chunks_than_openrouter(self) -> None:
        paras = [
            f"Paragraph {i}. " + " ".join([f"word{j}" for j in range(118)]) + "."
            for i in range(6)
        ]
        doc = "\n\n".join(paras)
        google_chunks = chunk_script_for_provider(doc, "google")
        openrouter_chunks = chunk_script_for_provider(doc, "openrouter")
        self.assertLess(len(google_chunks), len(openrouter_chunks))
        for chunk in google_chunks:
            self.assertLessEqual(len(chunk.split()), GEMINI_WORD_LIMIT)
            self.assertLessEqual(len(chunk), GEMINI_CHAR_LIMIT)


class TestChunkCacheKey(unittest.TestCase):
    def test_deterministic_and_sensitive_to_settings(self) -> None:
        k1 = chunk_cache_key(
            provider="google",
            model="gemini-3.8-flash-tts",
            voice_spec="Kore",
            style_instructions="Warm",
            speed=1.0,
            response_format="wav",
            chunk_text="Hello world.",
        )
        k2 = chunk_cache_key(
            provider="google",
            model="gemini-3.8-flash-tts",
            voice_spec="Kore",
            style_instructions="Warm",
            speed=1.0,
            response_format="wav",
            chunk_text="Hello world.",
        )
        k3 = chunk_cache_key(
            provider="google",
            model="gemini-3.8-flash-tts",
            voice_spec="Zephyr",
            style_instructions="Warm",
            speed=1.0,
            response_format="wav",
            chunk_text="Hello world.",
        )
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k3)
        self.assertEqual(len(k1), 64)


class TestAudioStitching(unittest.TestCase):
    def test_stitch_wav_concatenates_with_silence_gap(self) -> None:
        # Two 0.5-second 24kHz mono 16-bit WAV clips
        half_sec_pcm = b"\x01\x00" * 12000
        w1 = pcm_to_wav(half_sec_pcm, sample_rate=24000)
        w2 = pcm_to_wav(half_sec_pcm, sample_rate=24000)

        stitched = stitch_wav([w1, w2], gap_ms=200)
        self.assertEqual(stitched[:4], b"RIFF")
        # 0.5 + 0.2 + 0.5 = 1.2 seconds
        self.assertEqual(estimate_wav_duration_seconds(stitched), 1.2)
        with wave.open(io.BytesIO(stitched), "rb") as wf:
            self.assertEqual(wf.getframerate(), 24000)
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)

    def test_stitch_wav_single_chunk_returns_unchanged(self) -> None:
        w1 = pcm_to_wav(b"\x01\x00" * 1200, sample_rate=24000)
        self.assertEqual(stitch_wav([w1]), w1)

    def test_stitch_mp3_concatenates_frames_and_strips_subsequent_id3(self) -> None:
        # Fake MP3 chunk 1 with ID3v2 header (size = 4 bytes) + frame bytes
        id3_header = b"ID3\x03\x00\x00\x00\x00\x00\x04" + b"TAGS"
        c1 = id3_header + b"\xff\xfb\x90\x00AAA"
        c2 = id3_header + b"\xff\xfb\x90\x00BBB"
        stitched = stitch_mp3([c1, c2])
        self.assertEqual(stitched, id3_header + b"\xff\xfb\x90\x00AAA\xff\xfb\x90\x00BBB")


if __name__ == "__main__":
    unittest.main()
