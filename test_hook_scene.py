# -*- coding: utf-8 -*-
"""Unit and FFmpeg integration tests for hook_scene.py, make_video.py, and batch_video.py."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image, ImageStat

from batch_video import batch_main
from hook_scene import (
    DEFAULT_HOOK_SCENE_DIR,
    MAX_SUPER_CHUNK_REPEATS,
    build_hook_and_loop_mux_cmd,
    build_hook_normalize_cmd,
    build_super_chunk_cmd,
    compute_loop_plan,
    find_hook_scene,
    list_hook_scenes,
    normalize_hook_for_long_video,
    pair_hook_scenes,
    write_hook_loop_concat_list,
)
from long_video import build_long_video_with_audio, probe_video_stream_info
from make_video import archive_sources, main as make_video_main
from video_metadata_generator import VideoMetadata


class TestHookSceneDiscoveryAndPlanning(unittest.TestCase):
    """Unit tests for hook discovery, pairing, command building, and loop planning."""

    def test_default_hook_dir_points_to_hook_scene(self) -> None:
        """Verify DEFAULT_HOOK_SCENE_DIR resolves to the workspace hook-scene folder."""
        self.assertEqual(DEFAULT_HOOK_SCENE_DIR.name, "hook-scene")

    def test_list_and_find_hook_scene_filtering_and_stem_matching(self) -> None:
        """Discover only video files, prefer exact stem match, else first alphabetically."""
        with tempfile.TemporaryDirectory() as tmp:
            hook_dir = Path(tmp) / "hook-scene"
            self.assertEqual(list_hook_scenes(hook_dir), [])
            self.assertIsNone(find_hook_scene(hook_dir))

            hook_dir.mkdir()
            (hook_dir / "notes.txt").write_text("ignore", encoding="utf-8")
            (hook_dir / "thumb.jpg").write_bytes(b"img")
            self.assertIsNone(find_hook_scene(hook_dir))

            h1 = hook_dir / "01_generic.mp4"
            h2 = hook_dir / "rainy_cat.mov"
            h1.write_bytes(b"v1")
            h2.write_bytes(b"v2")

            self.assertEqual(list_hook_scenes(hook_dir), [h1, h2])
            self.assertEqual(find_hook_scene(hook_dir), h1)
            self.assertEqual(find_hook_scene(hook_dir, Path("RAINY_CAT.mp4")), h2)
            self.assertEqual(find_hook_scene(hook_dir, Path("other_scene.mp4")), h1)

    def test_pair_hook_scenes_reserves_stem_matches_before_positional(self) -> None:
        """Stem matches are never stolen by earlier unmatched input videos."""
        v1, v2, v3 = Path("a_scene.mp4"), Path("b_scene.mp4"), Path("c_scene.mp4")
        hb, h_extra = Path("b_scene.mp4"), Path("intro_generic.mp4")

        # Only b_scene has a matching hook -> a_scene must NOT steal b_scene's hook
        only_b = pair_hook_scenes([v1, v2], [hb])
        self.assertIsNone(only_b[v1])
        self.assertEqual(only_b[v2], hb)

        # Stem match reserved for v2; remaining generic hook goes to v1; v3 gets None
        mixed = pair_hook_scenes([v1, v2, v3], [hb, h_extra])
        self.assertEqual(mixed[v1], h_extra)
        self.assertEqual(mixed[v2], hb)
        self.assertIsNone(mixed[v3])

    def test_compute_loop_plan_edge_cases_and_super_chunk(self) -> None:
        """Verify 0-loop when hook covers audio, direct loops for short, super-chunk for 10h."""
        # Hook covers entire audio -> zero loops
        self.assertEqual(compute_loop_plan(10.0, 12.0, 5.0), (0, 0, 0))
        self.assertEqual(compute_loop_plan(10.0, 10.0, 5.0), (0, 0, 0))

        # Short audio -> direct repeats without super-chunk
        chunk_rep, full_chunks, rem = compute_loop_plan(30.0, 6.0, 8.0)
        self.assertEqual((chunk_rep, full_chunks), (0, 0))
        self.assertGreaterEqual(rem * 8.0, 24.0)

        # 10-hour mix (36000s) with 8s loop -> bounded super-chunk keeps concat list compact
        chunk_rep, full_chunks, rem = compute_loop_plan(36000.0, 8.0, 8.0)
        self.assertEqual(chunk_rep, MAX_SUPER_CHUNK_REPEATS)
        self.assertGreater(full_chunks, 0)
        self.assertLess(full_chunks + rem, 150)
        total_loop_seconds = (full_chunks * chunk_rep + rem) * 8.0
        self.assertGreater(total_loop_seconds, 36000.0 - 8.0)

    def test_write_hook_loop_concat_list_puts_hook_exactly_once_at_start(self) -> None:
        """Concat list must start with hook_ts exactly once, never repeated."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hook_ts = root / "my's hook.ts"
            loop_ts = root / "loop.ts"
            chunk_ts = root / "chunk.ts"
            list_path = root / "concat.txt"

            write_hook_loop_concat_list(list_path, hook_ts, loop_ts, chunk_ts, full_chunks=2, remainder_loops=3)
            lines = list_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1 + 2 + 3)
            self.assertIn("hook.ts", lines[0])
            self.assertEqual(sum(1 for ln in lines if "hook.ts" in ln), 1)
            self.assertEqual(sum(1 for ln in lines if "chunk.ts" in ln), 2)
            self.assertEqual(sum(1 for ln in lines if "loop.ts" in ln), 3)

    def test_command_builders_enforce_visual_only_stream_parity(self) -> None:
        """Normalize, super-chunk, and mux builders enforce muted, closed-GOP, zero-B-frame streams."""
        cmd_cpu = build_hook_normalize_cmd(
            Path("h.mp4"), Path("h_out.mp4"), 1920, 1080, "24/1", "libx264"
        )
        self.assertIn("-an", cmd_cpu)
        self.assertIn("-bf", cmd_cpu)
        self.assertEqual(cmd_cpu[cmd_cpu.index("-bf") + 1], "0")
        self.assertIn("fps=24/1", cmd_cpu[cmd_cpu.index("-vf") + 1])

        cmd_gpu = build_hook_normalize_cmd(
            Path("h.mp4"), Path("h_out.mp4"), 1080, 1920, "30/1", "h264_nvenc"
        )
        self.assertIn("h264_nvenc", cmd_gpu)
        self.assertIn("-an", cmd_gpu)

        with self.assertRaises(ValueError):
            build_super_chunk_cmd(Path("loop.ts"), Path("chunk.ts"), 1)
        chunk_cmd = build_super_chunk_cmd(Path("loop.ts"), Path("chunk.ts"), 16)
        self.assertEqual(chunk_cmd[chunk_cmd.index("-stream_loop") + 1], "15")

        mux_cmd = build_hook_and_loop_mux_cmd(Path("list.txt"), Path("a.mp3"), Path("out.mp4"), 120.0)
        self.assertIn("concat", mux_cmd)
        self.assertIn("-c:v", mux_cmd)
        self.assertEqual(mux_cmd[mux_cmd.index("-c:v") + 1], "copy")


class TestHookOrchestrationAndArchiving(unittest.TestCase):
    """Tests for make_video.py and batch_video.py hook orchestration and archiving."""

    def test_archive_sources_moves_hook_into_hook_scene_subdir(self) -> None:
        """Archive moves hook video into archive/hook_scene even if filename matches input."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_vid = root / "input" / "scene.mp4"
            hook_vid = root / "hook-scene" / "scene.mp4"
            mp3 = root / "gradio_outputs" / "b1" / "song.mp3"
            arch = root / "archive"
            for p in (in_vid, hook_vid, mp3):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"data")

            archive_sources(
                input_video=in_vid,
                mp3_files=[mp3],
                gradio_outputs_dir=root / "gradio_outputs",
                archive_dir=arch,
                hook_video=hook_vid,
            )

            self.assertFalse(hook_vid.exists())
            self.assertTrue((arch / "scene.mp4").is_file())
            self.assertTrue((arch / "hook_scene" / "scene.mp4").is_file())

    @patch("batch_video.main")
    def test_batch_main_pairs_and_archives_hook_1_to_1_and_preserves_on_failure(
        self, mock_main: MagicMock
    ) -> None:
        """Batch mode pairs hooks 1-to-1, archives into batch/hook_scene, keeps on error."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dir = root / "input"
            hook_dir = root / "hook-scene"
            g_dir = root / "gradio_outputs"
            arch_dir = root / "archive"
            for d in (in_dir, hook_dir, g_dir, arch_dir):
                d.mkdir(parents=True)

            v1 = in_dir / "cat.mp4"
            v2 = in_dir / "dog.mp4"
            v1.write_bytes(b"v1")
            v2.write_bytes(b"v2")

            h1 = hook_dir / "intro_cat.mp4"
            h2 = hook_dir / "dog.mp4"
            h1.write_bytes(b"h1")
            h2.write_bytes(b"h2")

            for i in range(4):
                sub = g_dir / f"b_{i:02d}"
                sub.mkdir()
                (sub / f"s_{i}.mp3").write_bytes(b"a")

            # Batch 1 succeeds, Batch 2 fails -> h1 archived, h2 preserved in hook-scene/
            mock_main.side_effect = [None, RuntimeError("render boom")]

            batch_main(
                batch_size=2,
                step_3_enabled=False,
                hook_scene_enabled=True,
                hook_scene_dir=hook_dir,
                input_dir=in_dir,
                gradio_outputs_dir=g_dir,
                archive_dir=arch_dir,
            )

            self.assertEqual(mock_main.call_count, 2)
            self.assertEqual(mock_main.call_args_list[0].kwargs["hook_video"], h1)
            self.assertTrue(mock_main.call_args_list[0].kwargs["hook_scene_enabled"])
            self.assertEqual(mock_main.call_args_list[1].kwargs["hook_video"], h2)
            self.assertTrue(mock_main.call_args_list[1].kwargs["hook_scene_enabled"])

            # h1 moved to batch_dir/hook_scene (not top-level mp4); h2 still in hook-scene/
            self.assertFalse(h1.exists())
            self.assertTrue(h2.is_file())
            cat_batches = [d for d in arch_dir.iterdir() if d.name.startswith("cat_batch_")]
            self.assertEqual(len(cat_batches), 1)
            self.assertTrue((cat_batches[0] / "hook_scene" / "intro_cat.mp4").is_file())
            self.assertFalse((cat_batches[0] / "intro_cat.mp4").exists())


class TestHookSceneFFmpegIntegration(unittest.TestCase):
    """Real FFmpeg end-to-end tests verifying visual order, zero replay, and clean decoding."""

    @staticmethod
    def _mean_rgb(video_path: Path, timestamp: float, work_dir: Path) -> tuple[float, float, float]:
        """Extract a single frame at *timestamp* and return mean (R, G, B)."""
        frame = work_dir / f"frame_{timestamp:.2f}.png"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{timestamp:.2f}", "-i", str(video_path),
                "-vframes", "1", str(frame),
            ],
            check=True,
        )
        mean = ImageStat.Stat(Image.open(frame).convert("RGB")).mean
        return (mean[0], mean[1], mean[2])

    @staticmethod
    def _assert_clean_decode_and_no_pts_gaps(
        video_path: Path, expected_fps: float, *, allow_bframes: bool = False
    ) -> None:
        """Assert zero FFmpeg decode errors and monotonic frame timestamps without gaps."""
        dec = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(video_path), "-f", "null", "-"],
            capture_output=True,
            text=True,
        )
        assert dec.returncode == 0, dec.stderr
        assert dec.stderr.strip() == "", dec.stderr

        pkts = json.loads(
            subprocess.check_output(
                [
                    "ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "packet=pts_time", "-of", "json", str(video_path),
                ]
            )
        )["packets"]
        assert len(pkts) > 10
        pts_list = [float(p["pts_time"]) for p in pkts]
        if allow_bframes:
            pts_list.sort()
        expected_step = 1.0 / expected_fps
        for idx in range(1, len(pts_list)):
            delta = pts_list[idx] - pts_list[idx - 1]
            assert abs(delta - expected_step) < 0.01, (
                f"PTS gap at frame {idx}: delta={delta:.6f}s (expected {expected_step:.6f}s)"
            )

    @patch("make_video.AI_UPSCALE_ENABLED", False)
    @patch("make_video.generate_video_metadata")
    def test_end_to_end_hook_plays_once_then_main_loops_and_archives(
        self, mock_meta: MagicMock
    ) -> None:
        """Full make_video.main run with mismatched hook (30fps+audio) + main (24fps)."""
        mock_meta.return_value = VideoMetadata("Hook Test Video", "Hi", "Calm", ["Track 1"])
        with tempfile.TemporaryDirectory() as tmp_str:
            root = Path(tmp_str)
            in_dir = root / "input"
            hook_dir = root / "hook-scene"
            g_dir = root / "gradio_outputs" / "b01"
            out_dir = root / "output"
            arch_dir = root / "archive"
            for d in (in_dir, hook_dir, g_dir, out_dir, arch_dir):
                d.mkdir(parents=True)

            # Hook: 3s RED, 1280x720, 30fps, WITH its own audio track (must be muted)
            hook_mp4 = hook_dir / "opening_hook.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=red:s=1280x720:r=30:d=3",
                    "-f", "lavfi", "-i", "sine=frequency=880:duration=3",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    str(hook_mp4),
                ],
                check=True,
            )
            # Main loop: 2s BLUE, 1920x1080, 24fps
            main_mp4 = in_dir / "main_loop.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=blue:s=1920x1080:r=24:d=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(main_mp4),
                ],
                check=True,
            )
            # Lofi audio: 11s MP3
            song_mp3 = g_dir / "song.mp3"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "sine=frequency=220:duration=11",
                    "-c:a", "libmp3lame", "-b:a", "192k",
                    str(song_mp3),
                ],
                check=True,
            )

            with (
                patch("make_video.GRADIO_OUTPUTS_DIR", root / "gradio_outputs"),
                patch("make_video.ARCHIVE_DIR", arch_dir),
            ):
                make_video_main(
                    step_3_enabled=False,
                    archive_enabled=True,
                    bg_sound_enabled=False,
                    hook_scene_enabled=True,
                    hook_scene_dir=hook_dir,
                    input_video=main_mp4,
                    mp3_files=[song_mp3],
                    output_dir=out_dir,
                )

            final_mp4 = out_dir / "Hook Test Video.mp4"
            self.assertTrue(final_mp4.is_file())
            self._assert_clean_decode_and_no_pts_gaps(final_mp4, expected_fps=24.0)

            # Duration matches 11s audio
            dur = float(
                subprocess.check_output(
                    [
                        "ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=noprint_wrappers=1:nokey=1", str(final_mp4),
                    ],
                    text=True,
                ).strip()
            )
            self.assertAlmostEqual(dur, 11.0, delta=0.25)

            # 0..3s is RED (hook plays once); 3..11s is BLUE (loop repeats, hook never replays)
            probe_dir = root / "frames"
            probe_dir.mkdir()
            for ts in (0.5, 2.5):
                r, g, b = self._mean_rgb(final_mp4, ts, probe_dir)
                self.assertGreater(r, 200.0)
                self.assertLess(b, 30.0)
            for ts in (3.5, 5.5, 7.5, 9.8):
                r, g, b = self._mean_rgb(final_mp4, ts, probe_dir)
                self.assertGreater(b, 200.0)
                self.assertLess(r, 30.0)

            # Both main video and hook video archived out of source directories
            self.assertFalse(main_mp4.exists())
            self.assertFalse(hook_mp4.exists())
            self.assertTrue((arch_dir / "main_loop.mp4").is_file())
            self.assertTrue((arch_dir / "hook_scene" / "opening_hook.mp4").is_file())

    @patch("make_video.AI_UPSCALE_ENABLED", False)
    @patch("make_video.generate_video_metadata")
    def test_hook_longer_than_audio_skips_loop_cleanly(self, mock_meta: MagicMock) -> None:
        """When hook duration exceeds audio duration, output plays only trimmed hook (0 loops)."""
        mock_meta.return_value = VideoMetadata("Short Audio Hook", "Hi", "Calm", ["Track 1"])
        with tempfile.TemporaryDirectory() as tmp_str:
            root = Path(tmp_str)
            hook_mp4 = root / "hook.mp4"
            main_mp4 = root / "main.mp4"
            song_mp3 = root / "song.mp3"
            out_dir = root / "out"
            out_dir.mkdir()

            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=red:s=640x360:r=24:d=5",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(hook_mp4),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=blue:s=640x360:r=24:d=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(main_mp4),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "sine=frequency=220:duration=3",
                    "-c:a", "libmp3lame", "-b:a", "192k", str(song_mp3),
                ],
                check=True,
            )

            make_video_main(
                step_3_enabled=False,
                archive_enabled=False,
                bg_sound_enabled=False,
                hook_scene_enabled=True,
                hook_video=hook_mp4,
                input_video=main_mp4,
                mp3_files=[song_mp3],
                output_dir=out_dir,
            )

            final_mp4 = out_dir / "Short Audio Hook.mp4"
            self.assertTrue(final_mp4.is_file())
            self._assert_clean_decode_and_no_pts_gaps(final_mp4, expected_fps=24.0)
            probe_dir = root / "frames"
            probe_dir.mkdir()
            r, _, b = self._mean_rgb(final_mp4, 2.5, probe_dir)
            self.assertGreater(r, 200.0)
            self.assertLess(b, 30.0)

    def test_long_video_with_hook_keeps_original_untouched_and_decodes_cleanly(self) -> None:
        """Hook prepended before untouched long video + faded-black tail decodes cleanly."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            hook_raw = tmp / "hook_raw.mp4"
            orig_long = tmp / "long_orig.mp4"
            audio = tmp / "audio.mp3"
            out = tmp / "final_long.mp4"

            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=red:s=320x240:r=30:d=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(hook_raw),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=blue:s=640x360:r=24:d=4",
                    "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p", str(orig_long),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=8.5",
                    "-c:a", "libmp3lame", "-b:a", "192k", str(audio),
                ],
                check=True,
            )
            orig_bytes = orig_long.read_bytes()

            info = probe_video_stream_info(orig_long)
            matched_hook = normalize_hook_for_long_video(hook_raw, info, tmp / "hook_matched.mp4")
            build_long_video_with_audio(
                input_video=orig_long,
                audio_path=audio,
                out_path=out,
                video_duration=4.0,
                audio_duration=8.5,
                tmp_dir=tmp / "work",
                fade_duration=1.5,
                hook_video=matched_hook,
                hook_duration=2.0,
            )

            self.assertEqual(orig_long.read_bytes(), orig_bytes)
            self._assert_clean_decode_and_no_pts_gaps(out, expected_fps=24.0, allow_bframes=True)
            probe_dir = tmp / "frames"
            probe_dir.mkdir()
            # t=1.0 -> red hook, t=4.0 -> blue untouched long video, t=8.1 -> black tail
            r1, _, b1 = self._mean_rgb(out, 1.0, probe_dir)
            r2, _, b2 = self._mean_rgb(out, 4.0, probe_dir)
            r3, g3, b3 = self._mean_rgb(out, 8.1, probe_dir)
            self.assertGreater(r1, 200.0)
            self.assertLess(b1, 30.0)
            self.assertGreater(b2, 200.0)
            self.assertLess(r2, 30.0)
            self.assertLess((r3 + g3 + b3) / 3.0, 2.0)

    @patch("make_video.AI_UPSCALE_ENABLED", False)
    @patch("make_video.generate_video_metadata")
    def test_hook_disabled_flag_skips_hook_and_preserves_hook_file(
        self, mock_meta: MagicMock
    ) -> None:
        """When hook_scene_enabled=False, hook video is ignored and not archived."""
        mock_meta.return_value = VideoMetadata("No Hook Video", "Hi", "Calm", ["Track 1"])
        with tempfile.TemporaryDirectory() as tmp_str:
            root = Path(tmp_str)
            hook_dir = root / "hook-scene"
            g_dir = root / "gradio_outputs" / "b01"
            out_dir = root / "out"
            arch_dir = root / "archive"
            for d in (hook_dir, g_dir, out_dir, arch_dir):
                d.mkdir(parents=True)
            hook_mp4 = hook_dir / "unused_hook.mp4"
            main_mp4 = root / "main.mp4"
            song_mp3 = g_dir / "song.mp3"

            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=red:s=640x360:r=24:d=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(hook_mp4),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=blue:s=640x360:r=24:d=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(main_mp4),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "sine=frequency=220:duration=4",
                    "-c:a", "libmp3lame", "-b:a", "192k", str(song_mp3),
                ],
                check=True,
            )

            with (
                patch("make_video.GRADIO_OUTPUTS_DIR", root / "gradio_outputs"),
                patch("make_video.ARCHIVE_DIR", arch_dir),
            ):
                make_video_main(
                    step_3_enabled=False,
                    archive_enabled=True,
                    bg_sound_enabled=False,
                    hook_scene_enabled=False,
                    hook_scene_dir=hook_dir,
                    input_video=main_mp4,
                    mp3_files=[song_mp3],
                    output_dir=out_dir,
                )

            final_mp4 = out_dir / "No Hook Video.mp4"
            self.assertTrue(final_mp4.is_file())
            self.assertTrue(hook_mp4.is_file())
            probe_dir = root / "frames"
            probe_dir.mkdir()
            r, _, b = self._mean_rgb(final_mp4, 0.5, probe_dir)
            self.assertGreater(b, 200.0)
            self.assertLess(r, 30.0)


if __name__ == "__main__":
    unittest.main()
