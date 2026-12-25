"""Tests for working out who said each quote and which voice reads it."""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from tts_playground.quote_speakers import SPEAKER_SCHEMA, Speaker

_STUDIO_PATH = Path(__file__).resolve().parent.parent / "apps" / "narration_studio.py"
_spec = importlib.util.spec_from_file_location("narration_studio", _STUDIO_PATH)
studio = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = studio  # dataclasses look their module up here
_spec.loader.exec_module(studio)

ARTICLE = """I met Ana Silva and Tom Reed.

# Planning

Ana on planning:

> "Plan first."
>
> "Then build."

After that, a document was written:

> "It was a shared document."

# Testing

Nobody is named here:

> "Test everything."

Tom:

> "I agree."
"""
ANA = Speaker("Ana Silva", "female")
TOM = Speaker("Tom Reed", "male")


def fake_model(speakers: dict[str, str], genders: dict[str, str]) -> Any:
    """Answer speaker prompts by a phrase in the quote, and gender prompts by the person's name."""

    def ask(prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        context = json.loads(prompt[prompt.index("{\n") : prompt.rindex("}\n\nReturn") + 1])
        if schema is SPEAKER_SCHEMA:
            return {"speaker": next((n for phrase, n in speakers.items() if phrase in context["quote"]), "unknown")}
        return {"gender": genders.get(context.get("person") or context["first_name"], "unknown")}

    return ask


class QuoteSpeakerTests(unittest.TestCase):
    def find(self, speakers: dict[str, str], genders: dict[str, str]) -> dict[int, Speaker]:
        with mock.patch.object(studio, "ask_gemma", fake_model(speakers, genders)):
            return studio.find_quote_speakers(ARTICLE)

    def test_unnamed_quote_continues_the_last_speaker_only_within_a_section(self) -> None:
        found = self.find({"Plan first": "Ana", "I agree": "Tom"}, {"Ana Silva": "female", "Tom Reed": "male"})
        self.assertEqual(found, {1: ANA, 2: ANA, 4: TOM})

    def test_earlier_text_is_only_used_when_the_introduction_names_nobody(self) -> None:
        def ask(prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
            if schema is not SPEAKER_SCHEMA:
                return {"gender": "male"}
            return {"speaker": "Tom" if '"earlier_text": []' in prompt else "Ana"}

        with mock.patch.object(studio, "ask_gemma", ask):
            found = studio.find_quote_speakers("Ana spoke first.\n\nTom told me:\n\n> One.\n\nThen:\n\n> Two.\n")
        self.assertEqual([s.name for s in found.values()], ["Tom", "Ana"])

    def test_first_name_decides_the_gender_when_the_text_does_not(self) -> None:
        self.assertEqual(self.find({"I agree": "Tom"}, {"Tom": "male"}), {4: TOM})

    def test_name_that_is_not_in_the_article_is_ignored(self) -> None:
        self.assertEqual(self.find({"Plan first": "Grace Hopper"}, {}), {})

    def test_pronoun_is_not_accepted_as_a_name(self) -> None:
        with mock.patch.object(studio, "ask_gemma", lambda prompt, schema: {"speaker": "She"}):
            self.assertEqual(studio.find_quote_speakers("She told me:\n\n> One.\n"), {})

    def test_every_paragraph_of_a_quote_gets_the_speakers_voice(self) -> None:
        units, _, _ = studio.build_narration_plan(
            ARTICLE, list_style="digits", image_mode="skip", speakers={1: ANA, 3: Speaker("Sam", "unknown"), 4: TOM}
        )
        voices = [u.voice for u in units if u.kind == "quote"]
        helen, phil = "fish-hifi:helen_taylor", "fish-hifi:phil_benson"
        self.assertEqual(voices, [helen, helen, "", "", phil])
        self.assertTrue(all(u.voice == "" for u in units if u.kind != "quote"))

    def test_synthesis_uses_each_quotes_voice_and_the_narrator_elsewhere(self) -> None:
        units = [
            studio.SpokenUnit("prose", "Ana:"),
            studio.SpokenUnit("quote", "Plan first.", speaker=ANA, voice="fish-hifi:helen_taylor"),
            studio.SpokenUnit("quote", "Who said this?"),
        ]
        used: list[str] = []

        def fake_fish(text: str, *, ref_audio_override: Path, ref_text_override: str) -> bytes:
            used.append(ref_audio_override.stem)
            return studio._silence_wav(10)

        with mock.patch.object(studio, "_synth_fish_mlx", fake_fish):
            studio.synthesize_units(units, tts_model="fish-hifi:john_van_stan", quote_style="none")
        self.assertEqual(used, ["john_van_stan", "helen_taylor", "john_van_stan"])


if __name__ == "__main__":
    unittest.main()
