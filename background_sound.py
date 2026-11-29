# -*- coding: utf-8 -*-
"""background_sound.py - Seamless ambient background sound mixing for make_video.py."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable

ROOT_DIR = Path(__file__).parent.resolve()
DEFAULT_BACKGROUND_SOUND_DIR = ROOT_DIR / "automation" / "background-sound"
DEFAULT_BACKGROUND_SOUND_VOLUME = 0.12
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}


def find_background_sound(sound_dir: Path = DEFAULT_BACKGROUND_SOUND_DIR) -> Path | None:
    """Return the first supported ambient audio file in *sound_dir*, or None.

    Args:
        sound_dir: Directory containing ambient sound tracks (e.g. calming rain).

    Returns:
        Path to the first alphabetically sorted audio file, or None if absent.
    """
    if not sound_dir.is_dir():
        return None
    candidates = sorted(
        p for p in sound_dir.iterdir()
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )
    return candidates[0] if candidates else None


def _probe_audio_duration(path: Path) -> float:
    """Return duration of an audio file in seconds using ffprobe.

    Args:
        path: Path to the audio file.

    Returns:
        Duration in seconds, or 0.0 if probing fails.
    """
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not res.stdout.strip():
        return 0.0
    try:
        return float(res.stdout.strip())
    except ValueError:
        return 0.0


def prepare_seamless_loop(
    src_audio: Path,
    out_wav: Path,
    crossfade_sec: float = 2.0,
    edge_trim_sec: float = 1.5,
) -> Path:
    """Trim faded start/end edges and crossfade seam so the rain loops invisibly.

    Args:
        src_audio: Source ambient sound file.
        out_wav: Destination WAV path for the seamless loopable clip.
        crossfade_sec: Overlap crossfade length in seconds at the loop seam.
        edge_trim_sec: Seconds trimmed from start and end to skip built-in fades.

    Returns:
        Path to the seamless WAV loop, or *src_audio* if too short to crossfade.
    """
    duration = _probe_audio_duration(src_audio)
    min_required = edge_trim_sec * 2 + crossfade_sec * 3
    if duration <= min_required:
        return src_audio

    trim_start = edge_trim_sec
    trim_end = duration - edge_trim_sec
    body_len = trim_end - trim_start
    split_point = body_len - crossfade_sec

    filter_complex = (
        f"[0:a]atrim=start={trim_start:.3f}:end={trim_end:.3f},asetpts=PTS-STARTPTS,"
        f"asplit=2[a][b];"
        f"[a]atrim=start={split_point:.3f},asetpts=PTS-STARTPTS[tail];"
        f"[b]atrim=start=0:end={split_point:.3f},asetpts=PTS-STARTPTS[head];"
        f"[tail][head]acrossfade=d={crossfade_sec:.3f}:c1=tri:c2=tri[loop]"
    )
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(src_audio),
        "-filter_complex", filter_complex,
        "-map", "[loop]",
        "-ar", "44100",
        "-ac", "2",
        str(out_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return src_audio
    return out_wav


def build_mix_audio_cmd(
    music_path: Path,
    bg_sound_path: Path,
    out_path: Path,
    volume: float = DEFAULT_BACKGROUND_SOUND_VOLUME,
    bitrate: str = "320k",
    threads: int = 16,
) -> list[str]:
    """Build ffmpeg command that mixes looped background sound under music.

    Uses ``normalize=0`` so music stays at 100% original loudness, scales the
    ambient track by *volume*, stops at the music's exact duration, and applies
    a gentle limiter to prevent clipping.

    Args:
        music_path: Concatenated music audio path.
        bg_sound_path: Loopable ambient sound path.
        out_path: Destination path for the mixed MP3 track.
        volume: Linear volume multiplier for the ambient sound (e.g. 0.12).
        bitrate: Target MP3 output bitrate.
        threads: Thread count passed to ffmpeg.

    Returns:
        Full ffmpeg argument list.
    """
    filter_complex = (
        f"[1:a]volume={volume:.4f}[bg];"
        "[0:a][bg]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
        "alimiter=limit=0.95[out]"
    )
    return [
        "ffmpeg",
        "-y",
        "-threads", str(threads),
        "-i", str(music_path),
        "-stream_loop", "-1",
        "-i", str(bg_sound_path),
        "-filter_complex", filter_complex,
        "-map", "[out]",
        "-ar", "44100",
        "-ac", "2",
        "-c:a", "libmp3lame",
        "-b:a", bitrate,
        str(out_path),
    ]


def mix_background_sound(
    music_path: Path,
    bg_sound_path: Path,
    out_path: Path,
    duration: float,
    volume: float = DEFAULT_BACKGROUND_SOUND_VOLUME,
    bitrate: str = "320k",
    threads: int = 16,
    runner: Callable[[list[str], float, str], None] | None = None,
) -> Path:
    """Mix a seamlessly looped ambient background sound into *music_path*.

    Args:
        music_path: Concatenated music audio track.
        bg_sound_path: Ambient sound file (e.g. calming-rain.mp3).
        out_path: Destination path for the mixed audio output.
        duration: Music track duration in seconds (for progress reporting).
        volume: Linear volume multiplier for the ambient sound.
        bitrate: Target output bitrate (e.g. '320k').
        threads: Number of ffmpeg worker threads.
        runner: Optional progress runner ``(cmd, total_seconds, desc) -> None``.

    Returns:
        Path to *out_path* after mixing completes.

    Raises:
        RuntimeError: If ffmpeg exits with a non-zero return code.
    """
    seamless_wav = out_path.parent / f"seamless_{bg_sound_path.stem}.wav"
    loop_source = prepare_seamless_loop(bg_sound_path, seamless_wav)
    cmd = build_mix_audio_cmd(
        music_path=music_path,
        bg_sound_path=loop_source,
        out_path=out_path,
        volume=volume,
        bitrate=bitrate,
        threads=threads,
    )
    if runner is not None:
        runner(cmd, duration, f"      Mixing {bg_sound_path.name}")
    else:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Background sound mix failed:\n{proc.stderr.strip()}")
    if seamless_wav.exists():
        seamless_wav.unlink(missing_ok=True)
    return out_path
