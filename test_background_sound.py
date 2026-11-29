# -*- coding: utf-8 -*-
"""Unit tests for background_sound.py and its integration in make_video.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from background_sound import (
    DEFAULT_BACKGROUND_SOUND_DIR,
    DEFAULT_BACKGROUND_SOUND_VOLUME,
    build_mix_audio_cmd,
    find_background_sound,
    mix_background_sound,
    prepare_seamless_loop,
)
from make_video import main
from video_metadata_generator import VideoMetadata


class TestBackgroundSound(unittest.TestCase):
    """Test ambient background sound discovery, ffmpeg command building, and mixing."""

    def test_find_background_sound_discovers_calming_rain(self) -> None:
        """Verify the bundled calming-rain.mp3 is discovered in automation/background-sound."""
        found = find_background_sound(DEFAULT_BACKGROUND_SOUND_DIR)
        self.assertIsNotNone(found)
        self.assertEqual(found.name, "calming-rain.mp3")

    def test_find_background_sound_returns_none_for_missing_or_empty_dir(self) -> None:
        """Verify missing or non-audio directories return None safely."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(find_background_sound(root / "does_not_exist"))
            (root / "notes.txt").write_text("not audio", encoding="utf-8")
            self.assertIsNone(find_background_sound(root))

    def test_build_mix_audio_cmd_preserves_music_loudness_and_loops_rain(self) -> None:
        """Verify amix uses normalize=0, duration=first, volume scaling, and alimiter."""
        cmd = build_mix_audio_cmd(
            music_path=Path("concat.mp3"),
            bg_sound_path=Path("rain.wav"),
            out_path=Path("mixed.mp3"),
            volume=0.12,
            bitrate="320k",
            threads=16,
        )
        self.assertIn("-stream_loop", cmd)
        self.assertIn("-1", cmd)
        fc_idx = cmd.index("-filter_complex")
        filter_str = cmd[fc_idx + 1]
        self.assertIn("volume=0.1200", filter_str)
        self.assertIn("normalize=0", filter_str)
        self.assertIn("duration=first", filter_str)
        self.assertIn("alimiter=limit=0.95", filter_str)

    @patch("background_sound.subprocess.run")
    @patch("background_sound._probe_audio_duration", return_value=108.6)
    def test_prepare_seamless_loop_builds_crossfade_for_long_track(
        self, mock_probe: MagicMock, mock_run: MagicMock
    ) -> None:
        """Verify long ambient clips are edge-trimmed and crossfaded into a seamless WAV loop."""
        mock_run.return_value = MagicMock(returncode=0)
        src = Path("calming-rain.mp3")
        out = Path("seamless.wav")
        result = prepare_seamless_loop(src, out, crossfade_sec=2.0, edge_trim_sec=1.5)
        self.assertEqual(result, out)
        cmd = mock_run.call_args[0][0]
        self.assertIn("acrossfade=d=2.000", cmd[cmd.index("-filter_complex") + 1])

    @patch("background_sound.prepare_seamless_loop")
    def test_mix_background_sound_uses_runner_and_cleans_temp_wav(
        self, mock_prepare: MagicMock
    ) -> None:
        """Verify mix_background_sound invokes custom runner and cleans up intermediate WAV."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            music = root / "music.mp3"
            rain = root / "calming-rain.mp3"
            out = root / "mixed.mp3"
            seamless_wav = root / "seamless_calming-rain.wav"
            seamless_wav.write_bytes(b"wav")
            mock_prepare.return_value = seamless_wav
            runner = MagicMock()

            res = mix_background_sound(
                music_path=music,
                bg_sound_path=rain,
                out_path=out,
                duration=120.0,
                volume=DEFAULT_BACKGROUND_SOUND_VOLUME,
                runner=runner,
            )

            self.assertEqual(res, out)
            runner.assert_called_once()
            self.assertFalse(seamless_wav.exists())

    @patch("make_video._probe_duration", return_value=10.0)
    @patch("make_video.mix_background_sound")
    @patch("make_video.find_background_sound")
    @patch("make_video.generate_video_metadata")
    @patch("make_video._run_ffmpeg_with_progress")
    @patch("make_video._remux_to_ts")
    @patch("make_video._concat_audio")
    @patch("make_video._upscale_video_to_1080p")
    @patch("make_video._enhance_video_with_realesrgan")
    @patch("make_video.strip_container_metadata")
    @patch("make_video._probe_durations_parallel")
    @patch("make_video._find_input_video")
    @patch("make_video._collect_mp3s")
    @patch("make_video._require_ffmpeg")
    def test_make_video_main_mixes_background_sound_when_enabled(
        self,
        mock_req: MagicMock,
        mock_collect: MagicMock,
        mock_find_vid: MagicMock,
        mock_probe_par: MagicMock,
        mock_strip: MagicMock,
        mock_enhance: MagicMock,
        mock_upscale: MagicMock,
        mock_concat: MagicMock,
        mock_remux: MagicMock,
        mock_run_ffmpeg: MagicMock,
        mock_meta: MagicMock,
        mock_find_bg: MagicMock,
        mock_mix_bg: MagicMock,
        mock_probe_dur: MagicMock,
    ) -> None:
        """Verify make_video.main mixes background rain by default and skips when disabled."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "clip.mp4"
            mp3 = root / "batch_1" / "song.mp3"
            concat_file = root / "concat.mp3"
            rain_file = root / "calming-rain.mp3"
            out_dir = root / "out"
            mp3.parent.mkdir(parents=True)
            for p in (video, mp3, concat_file, rain_file):
                p.write_bytes(b"data")

            mock_meta.return_value = VideoMetadata("Rainy Lofi", "Hi", "Peace", ["Track 1"])
            mock_collect.return_value = [mp3]
            mock_find_vid.return_value = video
            mock_probe_par.return_value = {video: 8.0, mp3: 10.0}
            mock_strip.return_value = video
            mock_enhance.return_value = video
            mock_upscale.return_value = video
            mock_concat.return_value = (10.0, concat_file, "MP3")
            mock_find_bg.return_value = rain_file
            mock_mix_bg.side_effect = lambda **kw: kw["out_path"]

            def fake_ffmpeg(cmd: list[str], *args, **kwargs) -> None:
                Path(cmd[-1]).write_bytes(b"final mp4")

            mock_run_ffmpeg.side_effect = fake_ffmpeg

            main(step_3_enabled=False, archive_enabled=False, bg_sound_enabled=True, output_dir=out_dir)
            mock_mix_bg.assert_called_once()

            mock_mix_bg.reset_mock()
            main(step_3_enabled=False, archive_enabled=False, bg_sound_enabled=False, output_dir=out_dir)
            mock_mix_bg.assert_not_called()


if __name__ == "__main__":
    unittest.main()
