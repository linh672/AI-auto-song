# -*- coding: utf-8 -*-
"""hook_scene.py - Optional non-looping opening hook scene support for make_video.py."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

from long_video import VideoStreamInfo, _H264_PROFILE_MAP

ROOT_DIR = Path(__file__).parent.resolve()
DEFAULT_HOOK_SCENE_DIR = ROOT_DIR / "hook-scene"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
MAX_SUPER_CHUNK_REPEATS = 64
MIN_SUPER_CHUNK_REPEATS = 4
MAX_SUPER_CHUNK_SECONDS = 600.0
_HOOK_DURATION_EPSILON = 0.05


def list_hook_scenes(hook_dir: Path = DEFAULT_HOOK_SCENE_DIR) -> list[Path]:
    """Return all supported video files in *hook_dir* sorted alphabetically."""
    if not hook_dir.is_dir():
        return []
    return sorted(
        p for p in hook_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )


def find_hook_scene(
    hook_dir: Path = DEFAULT_HOOK_SCENE_DIR,
    input_video: Path | None = None,
) -> Path | None:
    """Return exact case-insensitive stem match in *hook_dir*, else first clip or None."""
    candidates = list_hook_scenes(hook_dir)
    if not candidates:
        return None
    if input_video is not None:
        target_stem = input_video.stem.lower()
        for candidate in candidates:
            if candidate.stem.lower() == target_stem:
                return candidate
    return candidates[0]


def pair_hook_scenes(
    input_videos: list[Path],
    hook_videos: list[Path],
) -> dict[Path, Path | None]:
    """Pair input videos 1-to-1 with hooks, reserving exact stem matches first."""
    paired: dict[Path, Path | None] = {v: None for v in input_videos}
    remaining = list(hook_videos)

    for video in input_videos:
        target_stem = video.stem.lower()
        match = next((h for h in remaining if h.stem.lower() == target_stem), None)
        if match is not None:
            paired[video] = match
            remaining.remove(match)

    for video in input_videos:
        if paired[video] is None and remaining:
            paired[video] = remaining.pop(0)

    return paired


def build_hook_normalize_cmd(
    hook_path: Path,
    out_path: Path,
    width: int,
    height: int,
    fps: str,
    encoder: str,
    *,
    nvenc_preset: str = "p2",
    nvenc_tune: str = "hq",
    cpu_threads: int = 16,
) -> list[str]:
    """Build ffmpeg command to normalize a visual-only hook clip to match the loop stream."""
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={width}:{height}:(iw-ow)/2:(ih-oh)/2,fps={fps},setsar=1"
    )
    cmd = ["ffmpeg", "-y", "-threads", str(cpu_threads), "-i", str(hook_path), "-vf", vf]
    if "nvenc" in encoder:
        cmd += [
            "-c:v", encoder, "-preset", nvenc_preset, "-tune", nvenc_tune,
            "-cq", "19", "-rc", "vbr", "-b:v", "0", "-gpu", "0",
            "-g", "30", "-bf", "0", "-pix_fmt", "yuv420p",
        ]
    else:
        cmd += [
            "-c:v", "libx264", "-preset", "slow", "-crf", "18",
            "-threads", str(cpu_threads), "-g", "30", "-bf", "0", "-pix_fmt", "yuv420p",
        ]
    cmd += ["-an", str(out_path)]
    return cmd


def normalize_hook_for_long_video(
    hook_path: Path,
    info: VideoStreamInfo,
    out_path: Path,
) -> Path:
    """Encode a visual-only hook clip to match an untouched long video's stream parameters."""
    vf = (
        f"scale={info.width}:{info.height}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={info.width}:{info.height}:(iw-ow)/2:(ih-oh)/2,"
        f"fps={info.fps},setsar={info.sar},format={info.pix_fmt}"
    )
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(hook_path), "-vf", vf]
    if info.codec_name == "hevc":
        cmd += ["-c:v", "libx265", "-preset", "fast", "-crf", "18", "-x265-params", "repeat-headers=1"]
    elif info.codec_name == "vp9":
        cmd += ["-c:v", "libvpx-vp9", "-crf", "24", "-b:v", "0"]
    else:
        cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-x264-params", "repeat-headers=1"]
        mapped_prof = _H264_PROFILE_MAP.get(info.profile.lower())
        if mapped_prof:
            cmd += ["-profile:v", mapped_prof]
        if 10 <= info.level <= 62:
            cmd += ["-level:v", f"{info.level // 10}.{info.level % 10}"]
    cmd += ["-pix_fmt", info.pix_fmt, "-video_track_timescale", info.timescale, "-an", str(out_path)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to normalize hook video for long-video concat:\n{res.stderr.strip()}")
    return out_path


def compute_loop_plan(
    total_duration: float,
    hook_duration: float,
    loop_duration: float,
) -> tuple[int, int, int]:
    """Return (chunk_repeats, full_chunks, remainder_loops) needed after one hook play."""
    remaining = total_duration - hook_duration
    if remaining <= _HOOK_DURATION_EPSILON or loop_duration <= 0.0:
        return (0, 0, 0)
    safety_margin = max(1.0, remaining * 0.005)
    repeats_needed = max(1, math.ceil((remaining + safety_margin) / loop_duration))
    max_chunk = min(MAX_SUPER_CHUNK_REPEATS, int(MAX_SUPER_CHUNK_SECONDS / loop_duration))
    if max_chunk >= MIN_SUPER_CHUNK_REPEATS and repeats_needed > max_chunk:
        full_chunks, remainder = divmod(repeats_needed, max_chunk)
        return (max_chunk, full_chunks, remainder)
    return (0, 0, repeats_needed)


def _concat_line(path: Path) -> str:
    """Format a safely escaped FFmpeg concat demuxer entry."""
    safe = str(path.resolve()).replace("\\", "/").replace("'", "'\\''")
    return f"file '{safe}'\n"


def write_hook_loop_concat_list(
    list_path: Path,
    hook_ts: Path,
    loop_ts: Path,
    loop_chunk_ts: Path | None,
    full_chunks: int,
    remainder_loops: int,
) -> Path:
    """Write concat list with *hook_ts* once followed by looped main TS entries."""
    lines = [_concat_line(hook_ts)]
    if loop_chunk_ts is not None and full_chunks > 0:
        lines.extend([_concat_line(loop_chunk_ts)] * full_chunks)
    if remainder_loops > 0:
        lines.extend([_concat_line(loop_ts)] * remainder_loops)
    list_path.write_text("".join(lines), encoding="utf-8")
    return list_path


def build_super_chunk_cmd(loop_ts: Path, chunk_ts: Path, repeats: int) -> list[str]:
    """Build ffmpeg command that creates a stream-copied multi-loop TS super-chunk."""
    if repeats < 2:
        raise ValueError(f"repeats must be >= 2, got {repeats}")
    return [
        "ffmpeg", "-y", "-stream_loop", str(repeats - 1),
        "-i", str(loop_ts), "-c:v", "copy", "-an", str(chunk_ts),
    ]


def build_hook_and_loop_mux_cmd(
    concat_list: Path,
    audio: Path,
    out_path: Path,
    total_seconds: float,
    cpu_threads: int = 16,
) -> list[str]:
    """Build ffmpeg command that muxes concat video (hook once + loop) with audio."""
    return [
        "ffmpeg", "-y", "-threads", str(cpu_threads),
        "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "copy",
        "-video_track_timescale", "90000",
        "-t", str(total_seconds), "-shortest",
        "-movflags", "+faststart", str(out_path),
    ]
