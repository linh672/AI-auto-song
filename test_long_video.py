# -*- coding: utf-8 -*-
"""Unit and FFmpeg integration tests for long_video.py, batch_video.py, and make_video.py."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image, ImageStat

from batch_video import batch_main
from long_video import (
    LONG_VIDEO_THRESHOLD_SECONDS,
    build_long_video_with_audio,
    is_long_video,
    probe_video_duration_safe,
    probe_video_stream_info,
    select_songs_for_duration,
)
from make_video import main as make_video_main
from video_metadata_generator import VideoMetadata


class TestLongVideoHelpers(unittest.TestCase):
    """Unit tests for long-video detection, song selection, and stream probing."""

    def test_is_long_video_threshold(self) -> None:
        self.assertFalse(is_long_video(None))
        self.assertFalse(is_long_video(10.0))
        self.assertFalse(is_long_video(LONG_VIDEO_THRESHOLD_SECONDS))
        self.assertTrue(is_long_video(LONG_VIDEO_THRESHOLD_SECONDS + 0.1))
        self.assertTrue(is_long_video(7200.0))

    def test_probe_video_duration_safe_handles_errors(self) -> None:
        self.assertEqual(probe_video_duration_safe(Path("ok.mp4"), lambda _p: 4200.5), 4200.5)

        def _boom(_p: Path) -> float:
            raise RuntimeError("corrupt file")

        self.assertIsNone(probe_video_duration_safe(Path("bad.mp4"), _boom))

    def test_select_songs_for_duration_minimal_covering_prefix(self) -> None:
        tracks = [Path(f"song_{i}.mp3") for i in range(5)]
        durations = {t: 1500.0 for t in tracks}

        selected, total = select_songs_for_duration(tracks, durations, 4000.0)
        self.assertEqual(selected, tracks[:3])
        self.assertEqual(total, 4500.0)

        exact_sel, exact_tot = select_songs_for_duration(tracks, durations, 3000.0)
        self.assertEqual(exact_sel, tracks[:2])
        self.assertEqual(exact_tot, 3000.0)

        short_sel, short_tot = select_songs_for_duration(tracks[:2], durations, 4000.0)
        self.assertEqual(len(short_sel), 2)
        self.assertLess(short_tot, 4000.0)

    @patch("long_video.subprocess.run")
    def test_probe_video_stream_info_parses_fields(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout=json.dumps(
                {
                    "streams": [
                        {
                            "codec_name": "h264",
                            "profile": "High",
                            "level": 41,
                            "width": 1920,
                            "height": 1080,
                            "pix_fmt": "yuv420p",
                            "avg_frame_rate": "24/1",
                            "r_frame_rate": "90000/1",
                            "time_base": "1/12288",
                            "sample_aspect_ratio": "1:1",
                        }
                    ]
                }
            ),
        )
        info = probe_video_stream_info(Path("movie.mp4"))
        self.assertEqual(info.codec_name, "h264")
        self.assertEqual(info.fps, "24/1")
        self.assertEqual(info.timescale, "12288")
        self.assertEqual(info.sar, "1/1")
        self.assertEqual(info.level, 41)


class TestLongVideoFFmpegIntegration(unittest.TestCase):
    """Real FFmpeg tests verifying untouched stream-copy + faded-black tail."""

    def test_appends_faded_black_tail_without_touching_original(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            orig = tmp / "long_source.mp4"
            audio = tmp / "playlist.mp3"
            out = tmp / "final.mp4"

            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=4",
                    "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
                    str(orig),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=7.5",
                    "-c:a", "libmp3lame", "-b:a", "192k",
                    str(audio),
                ],
                check=True,
            )
            orig_bytes_before = orig.read_bytes()

            build_long_video_with_audio(
                input_video=orig,
                audio_path=audio,
                out_path=out,
                video_duration=4.0,
                audio_duration=7.5,
                tmp_dir=tmp / "work",
                fade_duration=2.5,
            )

            # Original file on disk must be completely untouched
            self.assertEqual(orig.read_bytes(), orig_bytes_before)
            self.assertTrue(out.is_file())

            # Output must decode cleanly across the original->tail seam
            dec = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(out), "-f", "null", "-"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(dec.returncode, 0)
            self.assertEqual(dec.stderr.strip(), "")

            # Brightness must fade from original video -> mid-fade -> pure black
            def _mean_brightness(ts: float) -> float:
                frame = tmp / f"frame_{ts}.png"
                subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-ss", str(ts), "-i", str(out), "-vframes", "1", str(frame)],
                    check=True,
                )
                return sum(ImageStat.Stat(Image.open(frame).convert("RGB")).mean) / 3.0

            b_orig = _mean_brightness(3.5)
            b_mid = _mean_brightness(5.25)
            b_black = _mean_brightness(7.1)
            self.assertGreater(b_orig, 50.0)
            self.assertLess(b_mid, b_orig * 0.8)
            self.assertLess(b_black, 2.0)

    def test_exact_fit_skips_tail_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            orig = tmp / "exact.mp4"
            audio = tmp / "exact.mp3"
            out = tmp / "final_exact.mp4"

            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=24:duration=3",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(orig),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
                    "-c:a", "libmp3lame", "-b:a", "128k", str(audio),
                ],
                check=True,
            )
            with patch("long_video.render_faded_black_tail") as mock_tail:
                build_long_video_with_audio(orig, audio, out, 3.0, 3.02, tmp / "work")
                mock_tail.assert_not_called()
            self.assertTrue(out.is_file())


class TestBatchAndMakeVideoLongMode(unittest.TestCase):
    """Integration tests for long-video handling in batch_video.py and make_video.py."""

    def test_batch_main_selects_duration_matched_songs_for_long_video(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            root = Path(tmp_str)
            in_dir = root / "input"
            g_dir = root / "gradio_outputs"
            arch_dir = root / "archive"
            in_dir.mkdir()
            g_dir.mkdir()
            arch_dir.mkdir()

            v_long = in_dir / "01_long_movie.mp4"
            v_short = in_dir / "02_short_loop.mp4"
            v_long.write_bytes(b"long")
            v_short.write_bytes(b"short")

            tracks = []
            for i in range(8):
                sub = g_dir / f"b_{i:02d}"
                sub.mkdir()
                mp3 = sub / f"song_{i:02d}.mp3"
                mp3.write_bytes(b"mp3")
                tracks.append(mp3)

            def _fake_probe(p: Path) -> float:
                return 4000.0 if p == v_long else 8.0

            with (
                patch("batch_video._probe_duration", side_effect=_fake_probe),
                patch("batch_video._probe_durations_parallel", return_value={t: 1500.0 for t in tracks}),
                patch("batch_video.main") as mock_main,
            ):
                batch_main(
                    batch_size=4,
                    input_dir=in_dir,
                    gradio_outputs_dir=g_dir,
                    archive_dir=arch_dir,
                )

            self.assertEqual(mock_main.call_count, 2)
            # Long video (4000s) selected 3 songs (4500s), NOT batch_size=4
            self.assertEqual(len(mock_main.call_args_list[0].kwargs["mp3_files"]), 3)
            # Remaining 5 songs allowed short video to still run with batch_size=4
            self.assertEqual(len(mock_main.call_args_list[1].kwargs["mp3_files"]), 4)

    def test_batch_main_skips_long_video_when_audio_insufficient(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            root = Path(tmp_str)
            in_dir, g_dir, arch_dir = root / "input", root / "gradio_outputs", root / "archive"
            for d in (in_dir, g_dir, arch_dir):
                d.mkdir()
            v_long = in_dir / "long.mp4"
            v_long.write_bytes(b"long")
            mp3 = g_dir / "s1.mp3"
            mp3.write_bytes(b"mp3")

            with (
                patch("batch_video._probe_duration", return_value=5000.0),
                patch("batch_video._probe_durations_parallel", return_value={mp3: 180.0}),
                patch("batch_video.main") as mock_main,
            ):
                batch_main(batch_size=100, input_dir=in_dir, gradio_outputs_dir=g_dir, archive_dir=arch_dir)

            mock_main.assert_not_called()
            self.assertTrue(mp3.is_file())

    @patch("make_video.build_long_video_with_audio")
    @patch("make_video.generate_video_metadata")
    @patch("make_video.extract_video_frame")
    @patch("make_video._remux_to_ts")
    @patch("make_video._concat_audio")
    @patch("make_video._upscale_video_to_1080p")
    @patch("make_video._enhance_video_with_realesrgan")
    @patch("make_video.strip_container_metadata")
    @patch("make_video._probe_durations_parallel")
    @patch("make_video._find_input_video")
    @patch("make_video._collect_mp3s")
    @patch("make_video._require_ffmpeg")
    def test_make_video_main_skips_video_processing_for_long_video(
        self,
        _mock_ff: MagicMock,
        mock_collect: MagicMock,
        mock_find: MagicMock,
        mock_probe: MagicMock,
        mock_strip: MagicMock,
        mock_enhance: MagicMock,
        mock_upscale: MagicMock,
        mock_concat: MagicMock,
        mock_remux: MagicMock,
        _mock_frame: MagicMock,
        mock_meta: MagicMock,
        mock_build_long: MagicMock,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            root = Path(tmp_str)
            in_vid = root / "two_hour.mp4"
            in_vid.write_bytes(b"v")
            out_dir = root / "out"
            out_dir.mkdir()
            tracks = [root / f"t{i}.mp3" for i in range(5)]
            for t in tracks:
                t.write_bytes(b"a")

            mock_collect.return_value = tracks
            mock_find.return_value = in_vid
            mock_probe.return_value = {in_vid: 4000.0, **{t: 1500.0 for t in tracks}}
            mock_concat.return_value = (4500.0, root / "concat.mp3", "MP3")
            mock_meta.return_value = VideoMetadata("My Long Video", "Hi", "Quote", ["S1", "S2", "S3"])

            def _fake_build_long(**kwargs):
                Path(kwargs["out_path"]).write_bytes(b"final")
                return Path(kwargs["out_path"])

            mock_build_long.side_effect = _fake_build_long

            make_video_main(
                archive_enabled=False,
                bg_sound_enabled=False,
                output_dir=out_dir,
            )

            # Original long video must NOT be stripped, enhanced, upscaled, or looped!
            mock_strip.assert_not_called()
            mock_enhance.assert_not_called()
            mock_upscale.assert_not_called()
            mock_remux.assert_not_called()

            # Auto-selected only 3 songs (4500s) to cover 4000s video
            self.assertEqual(len(mock_concat.call_args[0][0]), 3)
            mock_build_long.assert_called_once()
            self.assertEqual(mock_build_long.call_args.kwargs["video_duration"], 4000.0)
            self.assertEqual(mock_build_long.call_args.kwargs["audio_duration"], 4500.0)
            self.assertTrue((out_dir / "My Long Video.mp4").is_file())


if __name__ == "__main__":
    unittest.main()
