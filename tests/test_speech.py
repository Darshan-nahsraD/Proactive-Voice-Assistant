"""Spoken text must contain words only. Regression tests for symbols read aloud."""
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

import numpy as np

from src.speech import speakable
from src.voice import Voice

CASES = {
    "**Gravity** is a *force*.": "Gravity is a force.",
    "# Title\n- **one**: first\n- two": "Title. one: first. two.",
    "1. Open it\n2. Run it": "1, Open it. 2, Run it.",
    "12 * 7 = 84": "12 times 7 equals 84.",
    "a == b": "a equals b.",
    "This is ==important==.": "This is important.",
    "x^2 and 2**10": "x squared and 2 to the power of 10.",
    "Fast — and local - always": "Fast, and local, always.",
    "It takes 3-5 days.": "It takes 3 to 5 days.",
    "calendar_list, local_time": "calendar list, local time.",
    "| a | b |\n|---|---|\n| 1 | 2 |": "a, b. 1, 2.",
    "Use [the docs](https://example.com/a?b=1).": "Use the docs.",
    "```python\nprint(1)\n```\nDone.": "The code is on screen. Done.",
    "It is -3 °C.": "It is minus 3 degrees Celsius.",
    "The result is 3.33333333333333.": "The result is 3.3333.",
    "Hello 🙂!": "Hello!",
    "State-of-the-art, at 3:30 PM for 1,250 people.": "State-of-the-art, at 3:30 PM for 1,250 people.",
    "***": "", "🙂": "",
}


class SpeechTests(unittest.IsolatedAsyncioTestCase):
    def test_symbols_become_words(self):
        for text, spoken in CASES.items():
            with self.subTest(text=text):
                self.assertEqual(speakable(text), spoken)
                self.assertEqual(speakable(spoken), spoken)

    def test_calendar_times_are_readable(self):
        spoken = speakable("Confirm start 2026-12-29T15:00:00? Say confirm.")
        self.assertEqual(spoken, "Confirm start Tuesday 29 December at 3 PM? Say confirm.")

    def test_long_input_is_fast(self):
        for char in "*_=-|~`#[<$ ":
            speakable(char * 2000 + "a")

    async def test_every_playback_path_is_cleaned(self):
        voice = Voice({})
        voice.kokoro = Mock()
        voice.kokoro.create.return_value = (np.zeros(10, dtype="f4"), 24000)
        voice.synthesize("**Hi**")
        self.assertEqual(voice.kokoro.create.call_args.args[0], "Hi.")
        voice.kokoro.create.reset_mock()
        with patch("sounddevice.play"), patch("sounddevice.stop"), \
             patch("sounddevice.get_stream", return_value=SimpleNamespace(active=False)):
            await voice._speak("**One** == 1.\n\n---\n\n* Two")
            self.assertEqual([c.args[0] for c in voice.kokoro.create.call_args_list], ["One equals 1.", "Two."])
            voice.kokoro.create.reset_mock()
            await voice._speak("🙂 ***")
            voice.kokoro.create.assert_not_called()


if __name__ == "__main__":
    unittest.main()
