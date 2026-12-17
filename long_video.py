# -*- coding: utf-8 -*-
"""long_video.py - Untouched long-video (> 1 hour) audio matching and faded-black tail muxing."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

LONG_VIDEO_THRESHOLD_SECONDS = 3600.0
DEFAULT_FADE_TO_BLACK_SECONDS = 3.0
TAIL_EPSILON_SECONDS = 0.05

_H264_PROFILE_MAP = {
    "baseline": "baseline", "constrained baseline": "baseline", "main": "main",
    "high": "high", "high 10": "high10", "high 4:2:2": "high422", "high 4:4:4 predictive": "high444",
}


@dataclass(frozen=True)
class VideoStreamInfo:
    """Probed video stream parameters used to match a lossless concat tail."""

    codec_name: str
    profile: str
    level: int
    width: int
    height: int
    pix_fmt: str
    fps: str
    timescale: str
    sar: str


def is_long_video(duration_seconds: float | None) -> bool:
    """Return True when *duration_seconds* strictly exceeds 1 hour (3600s)."""
    return duration_seconds is not None and duration_seconds > LONG_VIDEO_THRESHOLD_SECONDS


def probe_video_duration_safe(video_path: Path, probe_fn: Callable[[Path], float]) -> float | None:
    """Probe video duration, returning None instead of raising on invalid files."""
    try:
        return float(probe_fn(video_path))
    except (OSError, RuntimeError, ValueError):
        return None


def select_songs_for_duration(
    mp3_files: list[Path], durations: dict[Path, float], target_duration: float
) -> tuple[list[Path], float]:
    """Select the shortest prefix of *mp3_files* covering *target_duration*."""
    selected: list[Path] = []
    total = 0.0
    for track in mp3_files:
        selected.append(track)
        total += max(0.0, float(durations.get(track, 0.0)))
        if total >= target_duration:
            break
    return selected, total


def _pick_fps(avg_fps: str, r_fps: str) -> str:
    """Select a sane FFmpeg frame-rate string from ffprobe stream fields."""
    for candidate in (avg_fps, r_fps):
        if not candidate or candidate in {"0/0", "N/A"}:
            continue
        try:
            num, den = candidate.split("/", 1) if "/" in candidate else (candidate, "1")
            val = float(num) / float(den)
            if 1.0 <= val <= 120.0:
                return candidate
        except (ValueError, ZeroDivisionError):
            continue
    return "30"


def probe_video_stream_info(video_path: Path) -> VideoStreamInfo:
    """Probe codec, profile, geometry, FPS, SAR, and timescale of *video_path*."""
    fields = "codec_name,profile,level,width,height,pix_fmt,r_frame_rate,avg_frame_rate,time_base,sample_aspect_ratio"
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", f"stream={fields}", "-of", "json", str(video_path)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe stream inspection failed for {video_path}:\n{res.stderr.strip()}")
    streams = json.loads(res.stdout or "{}").get("streams") or []
    if not streams:
        raise RuntimeError(f"No video stream found in {video_path}")
    st = streams[0]
    tb = str(st.get("time_base") or "1/90000")
    timescale = tb.split("/")[1] if "/" in tb and tb.split("/")[1].isdigit() else "90000"
    sar_raw = str(st.get("sample_aspect_ratio") or "1:1")
    sar = sar_raw.replace(":", "/") if ":" in sar_raw and sar_raw not in {"0:1", "0:0"} else "1/1"
    return VideoStreamInfo(
        codec_name=str(st.get("codec_name") or "h264").lower(),
        profile=str(st.get("profile") or ""),
        level=int(st.get("level") or 0),
        width=int(st.get("width") or 1920),
        height=int(st.get("height") or 1080),
        pix_fmt=str(st.get("pix_fmt") or "yuv420p"),
        fps=_pick_fps(str(st.get("avg_frame_rate") or ""), str(st.get("r_frame_rate") or "")),
        timescale=timescale,
        sar=sar,
    )


def extract_last_frame(video_path: Path, out_image: Path, video_duration: float) -> bool:
    """Extract the final frame of *video_path* to seed a smooth fade-to-black tail."""
    attempts = [
        ["ffmpeg", "-y", "-v", "error", "-sseof", "-1", "-i", str(video_path), "-update", "1", "-q:v", "2", str(out_image)],
        ["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0.0, video_duration - 1.0):.2f}", "-i", str(video_path), "-vframes", "1", "-q:v", "2", str(out_image)],
    ]
    for cmd in attempts:
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode == 0 and out_image.is_file() and out_image.stat().st_size > 0:
            return True
    return False


def render_faded_black_tail(
    info: VideoStreamInfo, last_frame: Path | None, out_path: Path,
    tail_duration: float, fade_duration: float = DEFAULT_FADE_TO_BLACK_SECONDS,
) -> Path:
    """Encode a stream-compatible fade-to-black tail matching *info*."""
    effective_fade = min(max(0.0, fade_duration), tail_duration)
    if last_frame and last_frame.is_file():
        in_args = ["-loop", "1", "-framerate", info.fps, "-i", str(last_frame)]
        vf = f"scale={info.width}:{info.height},setsar={info.sar},fade=t=out:st=0:d={effective_fade:.3f},format={info.pix_fmt}"
    else:
        in_args = ["-f", "lavfi", "-i", f"color=c=black:s={info.width}x{info.height}:r={info.fps}:d={tail_duration:.3f}"]
        vf = f"setsar={info.sar},format={info.pix_fmt}"

    cmd = ["ffmpeg", "-y", "-v", "error", *in_args, "-t", f"{tail_duration:.3f}", "-vf", vf]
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
        raise RuntimeError(f"Failed to render faded-black tail:\n{res.stderr.strip()}")
    return out_path


def _concat_line(path: Path) -> str:
    """Format a safely escaped FFmpeg concat demuxer file line."""
    safe = str(path.resolve()).replace("\\", "/").replace("'", "'\\''")
    return f"file '{safe}'\n"


def build_long_video_with_audio(
    input_video: Path, audio_path: Path, out_path: Path,
    video_duration: float, audio_duration: float, tmp_dir: Path,
    *, fade_duration: float = DEFAULT_FADE_TO_BLACK_SECONDS,
    runner: Callable[[list[str], float, str], None] | None = None,
    hook_video: Path | None = None, hook_duration: float = 0.0,
) -> Path:
    """Mux untouched *input_video* with *audio_path*, with optional hook and black tail."""
    effective_video_duration = video_duration + (hook_duration if hook_video is not None else 0.0)
    tail_duration = audio_duration - effective_video_duration
    needs_tail = tail_duration > TAIL_EPSILON_SECONDS
    if hook_video is not None or needs_tail:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        info = probe_video_stream_info(input_video)
        parts: list[Path] = [hook_video, input_video] if hook_video is not None else [input_video]
        if needs_tail:
            last_frame = tmp_dir / "long_video_last_frame.png"
            has_frame = extract_last_frame(input_video, last_frame, video_duration)
            tail_mp4 = render_faded_black_tail(info, last_frame if has_frame else None, tmp_dir / "faded_black_tail.mp4", tail_duration, fade_duration=fade_duration)
            parts.append(tail_mp4)
        list_file = tmp_dir / "long_video_concat.txt"
        list_file.write_text("".join(_concat_line(p) for p in parts), encoding="utf-8")
        cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-i", str(audio_path), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "copy", "-video_track_timescale", info.timescale, "-movflags", "+faststart", str(out_path)]
        desc = "      Stream-copy hook + long video" if hook_video is not None else "      Stream-copy long video + faded-black tail"
    else:
        cmd = ["ffmpeg", "-y", "-i", str(input_video), "-i", str(audio_path), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "copy", "-movflags", "+faststart", str(out_path)]
        desc = "      Stream-copy long video + audio mux"

    if runner is not None:
        runner(cmd, max(effective_video_duration, audio_duration), desc)
    else:
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Long video mux failed:\n{res.stderr.strip()}")
    return out_path
