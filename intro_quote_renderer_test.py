# -*- coding: utf-8 -*-
"""intro_quote_renderer_test.py - Unit tests for intro quote typewriter renderer."""

from __future__ import annotations

import unittest
from intro_quote_renderer import (
    TypewriterConfig,
    build_lines_layout,
    calculate_progress,
    parse_timeline_intro,
    render_frame,
    split_text_lines,
)


class TestIntroQuoteRenderer(unittest.TestCase):
    """Test suite for typewriter parsing, animation math, and frame rendering."""

    def test_parse_timeline_intro_success(self) -> None:
        """Verify timeline.txt parsing splits text1 and the quote remainder accurately."""
        sample_timeline = (
            "Chill Dog on a Sunrise Shore with Lofi Music\n"
            "Hi my friend, welcome the gentle morning light and calm focus.\n"
            "With the new day comes new strength and new thoughts\n"
            "0:00-1:53: Early Song\n"
            "1:53-4:33: Cozy Melody\n"
        )
        title, text1, greeting_rem, quote = parse_timeline_intro(sample_timeline)
        self.assertEqual(title, "Chill Dog on a Sunrise Shore with Lofi Music")
        self.assertEqual(text1, "Hi my friend...")
        self.assertEqual(greeting_rem, "welcome the gentle morning light and calm focus.")
        self.assertEqual(quote, "With the new day comes new strength and new thoughts")

    def test_parse_timeline_intro_varied_openers(self) -> None:
        """Verify non-'Hi my friend' greetings extract their own dynamic opener."""
        cases = [
            (
                "Welcome back, let the rain slow down your evening.",
                "Welcome back...",
                "let the rain slow down your evening.",
            ),
            (
                "Hey there! Settle in beneath the starry sky.",
                "Hey there!",
                "Settle in beneath the starry sky.",
            ),
            (
                "Good evening — step aboard the quiet midnight train.",
                "Good evening...",
                "step aboard the quiet midnight train.",
            ),
        ]
        for greeting_line, expected_t1, expected_rem in cases:
            with self.subTest(greeting_line=greeting_line):
                timeline = f"Midnight Subway Lofi\n{greeting_line}\nStay calm\n0:00-2:00: Track\n"
                _, text1, greeting_rem, quote = parse_timeline_intro(timeline)
                self.assertEqual(text1, expected_t1)
                self.assertEqual(greeting_rem, expected_rem)
                self.assertEqual(quote, "Stay calm")

    def test_parse_timeline_intro_without_short_opener(self) -> None:
        """Verify continuous greetings without a short opener do not inject 'Hi my friend'."""
        timeline = (
            "Rainy Forest Campfire Lofi\n"
            "Take a slow breath and let the gentle beats carry your thoughts away.\n"
            "Silence is a source of great strength\n"
            "0:00-2:00: Forest Drizzle\n"
        )
        _, text1, greeting_rem, quote = parse_timeline_intro(timeline)
        self.assertEqual(text1, "")
        self.assertEqual(
            greeting_rem,
            "Take a slow breath and let the gentle beats carry your thoughts away.",
        )
        self.assertEqual(quote, "Silence is a source of great strength")

    def test_parse_timeline_intro_missing_greeting_leaves_empty(self) -> None:
        """Verify missing greeting/quote lines stay empty instead of injecting hardcoded text."""
        title, text1, greeting_rem, quote = parse_timeline_intro(
            "Cozy Cabin Lofi\n0:00-2:00: Cabin Rain\n"
        )
        self.assertEqual(title, "Cozy Cabin Lofi")
        self.assertEqual(text1, "")
        self.assertEqual(greeting_rem, "")
        self.assertEqual(quote, "")

    def test_calculate_progress_in_out(self) -> None:
        """Verify character progress ramps up 0..1 in 2.5s, holds, and ramps down 1..0."""
        # Typewriter In (0 to 2.5s)
        self.assertAlmostEqual(calculate_progress(0.0, 20.0, 2.5), 0.0)
        self.assertAlmostEqual(calculate_progress(1.25, 20.0, 2.5), 0.5)
        self.assertAlmostEqual(calculate_progress(2.5, 20.0, 2.5), 1.0)

        # Hold duration (2.5 to 17.5s)
        self.assertAlmostEqual(calculate_progress(5.0, 20.0, 2.5), 1.0)
        self.assertAlmostEqual(calculate_progress(10.0, 20.0, 2.5), 1.0)
        self.assertAlmostEqual(calculate_progress(17.5, 20.0, 2.5), 1.0)

        # Typewriter Out (17.5 to 20.0s)
        self.assertAlmostEqual(calculate_progress(18.75, 20.0, 2.5), 0.5)
        self.assertAlmostEqual(calculate_progress(20.0, 20.0, 2.5), 0.0)
        self.assertAlmostEqual(calculate_progress(25.0, 20.0, 2.5), 0.0)

    def test_split_text_lines(self) -> None:
        """Verify line wrapping wraps nicely around character limits."""
        text = "welcome the gentle morning light, breathe in the fresh sea breeze, and start your day."
        lines = split_text_lines(text, max_chars=40)
        self.assertGreater(len(lines), 1)
        for line in lines:
            self.assertLessEqual(len(line), 45)

    def test_render_frame_dimensions_and_mode(self) -> None:
        """Verify rendered frame is RGBA with configured dimensions."""
        cfg = TypewriterConfig(width=640, height=360, total_duration=5.0, anim_duration=1.0)
        layout = build_lines_layout("Welcome back...", "relax today.", "peace", cfg)
        img = render_frame(layout, progress=0.5, config=cfg)
        self.assertEqual(img.size, (640, 360))
        self.assertEqual(img.mode, "RGBA")

    def test_build_lines_layout_skips_empty_text1(self) -> None:
        """Verify empty opening phrase is omitted instead of adding a blank title row."""
        cfg = TypewriterConfig(width=640, height=360, total_duration=5.0, anim_duration=1.0)
        layout = build_lines_layout("", "Take a slow breath and unwind.", "peace", cfg)
        self.assertEqual(layout[0][0], "Take a slow breath and unwind.")
        img = render_frame(layout, progress=0.5, config=cfg)
        self.assertEqual(img.size, (640, 360))


if __name__ == "__main__":
    unittest.main()
