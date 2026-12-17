# -*- coding: utf-8 -*-
"""batch_video.py - Batch-process all input videos with audio from gradio_outputs.

Loops through every MP4 in ``input/``, processing each with exactly
BATCH_SIZE audio files from ``gradio_outputs/``. Each batch renders
a final video directly into a dedicated archive subfolder and moves
used source files and folders after successful completion.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from background_sound import DEFAULT_BACKGROUND_SOUND_VOLUME
from hook_scene import (
    DEFAULT_HOOK_SCENE_DIR,
    list_hook_scenes,
    pair_hook_scenes,
)
from long_video import (
    is_long_video,
    probe_video_duration_safe,
    select_songs_for_duration,
)
from make_video import (
    ARCHIVE_DIR,
    GRADIO_OUTPUTS_DIR,
    INPUT_DIR,
    _collect_mp3s,
    _format_seconds,
    _probe_duration,
    _probe_durations_parallel,
    _safe_move_to_archive,
    main,
)
from recycle_bin import AUTOMATION_BACKGROUND_DIR, recycle_directory_files

BATCH_SIZE = 300


def _list_input_videos(input_dir: Path) -> list[Path]:
    """Return all MP4 files in *input_dir*, sorted alphabetically."""
    return sorted(input_dir.glob("*.mp4"))


def _take_batch(pool: list[Path], size: int) -> list[Path]:
    """Remove and return the first *size* items from *pool* in-place."""
    batch = pool[:size]
    del pool[:size]
    return batch


def _archive_batch_files(
    input_video: Path,
    used_audio: list[Path],
    batch_dir: Path,
    gradio_outputs_dir: Path = GRADIO_OUTPUTS_DIR,
    hook_video: Path | None = None,
) -> None:
    """Move used input video, optional hook video, and audio folders into the batch archive.

    Args:
        input_video: Source video file to archive.
        used_audio: Audio files consumed by this batch.
        batch_dir: Destination archive directory for this batch.
        gradio_outputs_dir: Directory containing generated audio files.
        hook_video: Optional opening hook scene video consumed by this batch.
    """
    _safe_move_to_archive(input_video, batch_dir)
    print(f"      Archived video  : {input_video.name}")
    if hook_video is not None and hook_video.is_file():
        archived_hook = _safe_move_to_archive(hook_video, batch_dir / "hook_scene")
        print(f"      Archived hook   : {hook_video.name} -> hook_scene/{archived_hook.name}")

    audio_dst = batch_dir / "used_audio"
    audio_dst.mkdir(parents=True, exist_ok=True)

    used_set = {f.resolve() for f in used_audio}
    moved_items: set[Path] = set()

    for audio_file in used_audio:
        try:
            rel = audio_file.resolve().relative_to(gradio_outputs_dir.resolve())
            top_item = gradio_outputs_dir / rel.parts[0]
        except (ValueError, IndexError):
            top_item = audio_file.parent if audio_file.parent != gradio_outputs_dir else audio_file

        if top_item == gradio_outputs_dir or not top_item.exists() or top_item in moved_items:
            continue

        if top_item.is_dir():
            remaining_mp3s = {p.resolve() for p in top_item.rglob("*.mp3")} - used_set
            if not remaining_mp3s:
                _safe_move_to_archive(top_item, audio_dst)
                moved_items.add(top_item)
            else:
                target_sub = audio_dst / top_item.name
                target_sub.mkdir(parents=True, exist_ok=True)
                for sidecar in top_item.glob(f"{audio_file.stem}.*"):
                    _safe_move_to_archive(sidecar, target_sub)
                moved_items.add(audio_file)
        else:
            _safe_move_to_archive(top_item, audio_dst)
            moved_items.add(top_item)

    for audio_file in used_audio:
        parent = audio_file.parent
        try:
            if parent.exists() and parent != gradio_outputs_dir and not any(parent.iterdir()):
                parent.rmdir()
        except OSError:
            pass

    print(f"      Archived audio  : {len(moved_items)} folders/files -> used_audio/")


def _parse_batch_args() -> argparse.Namespace:
    """Parse command-line options for the batch video workflow."""
    parser = argparse.ArgumentParser(description="Batch-process all input videos with audio from gradio_outputs.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help=f"Number of audio files per video (default: {BATCH_SIZE}).")
    parser.add_argument("--off-step-3", action="store_true", help="Skip step 3: visible-mark and SynthID cleanup.")
    parser.add_argument("--no-intro-overlay", action="store_true", help="Skip baking in typewriter intro quote overlay.")
    parser.add_argument("--no-bg-sound", action="store_true", help="Skip mixing ambient background sound.")
    parser.add_argument(
        "--bg-sound-volume",
        type=float,
        default=DEFAULT_BACKGROUND_SOUND_VOLUME,
        help=f"Volume multiplier for background ambient sound (default: {DEFAULT_BACKGROUND_SOUND_VOLUME}).",
    )
    parser.add_argument("--no-recycle-backgrounds", action="store_true", help="Skip recycling automation/background/ files after completion.")
    parser.add_argument("--no-hook-scene", action="store_true", help="Skip prepending opening hook scene videos from hook-scene/.")
    return parser.parse_args()


def batch_main(
    *,
    batch_size: int = BATCH_SIZE,
    step_3_enabled: bool = True,
    intro_overlay_enabled: bool = True,
    bg_sound_enabled: bool = True,
    bg_sound_volume: float = DEFAULT_BACKGROUND_SOUND_VOLUME,
    recycle_backgrounds: bool = False,
    hook_scene_enabled: bool = True,
    hook_scene_dir: Path = DEFAULT_HOOK_SCENE_DIR,
    background_dir: Path = AUTOMATION_BACKGROUND_DIR,
    input_dir: Path = INPUT_DIR,
    gradio_outputs_dir: Path = GRADIO_OUTPUTS_DIR,
    archive_dir: Path = ARCHIVE_DIR,
) -> None:
    """Process all input videos in batches of *batch_size* audio files each."""
    start = time.perf_counter()
    print("=" * 60)
    print("  ACE-Step - Batch Video Builder")
    print("=" * 60)

    videos = _list_input_videos(input_dir)
    if not videos:
        print("\n[INFO] No input videos found. Nothing to do.")
        return

    try:
        audio_pool = _collect_mp3s(gradio_outputs_dir)
    except FileNotFoundError:
        print("\n[INFO] No audio files found in gradio_outputs/. Nothing to do.")
        return

    hooks = list_hook_scenes(hook_scene_dir) if hook_scene_enabled else []
    hook_by_video = pair_hook_scenes(videos, hooks)

    print(f"\n  Input videos : {len(videos)}")
    if hooks:
        print(f"  Hook scenes  : {len(hooks)}")
    print(f"  Audio files  : {len(audio_pool)}")
    print(f"  Batch size   : {batch_size}")
    max_batches = len(audio_pool) // batch_size
    print(f"  Max batches  : {max_batches} (with {len(audio_pool) % batch_size} leftover)\n")

    completed = 0
    failed = 0
    audio_durations: dict[Path, float] | None = None
    for idx, video in enumerate(videos, 1):
        paired_hook = hook_by_video.get(video)
        video_duration = probe_video_duration_safe(video, _probe_duration)
        if is_long_video(video_duration):
            assert video_duration is not None
            hook_dur = (
                probe_video_duration_safe(paired_hook, _probe_duration) or 0.0
                if paired_hook is not None
                else 0.0
            )
            target_duration = video_duration + hook_dur
            if audio_durations is None:
                audio_durations = _probe_durations_parallel(audio_pool)
            batch_audio, selected_duration = select_songs_for_duration(
                audio_pool, audio_durations, target_duration
            )
            if not batch_audio or selected_duration < target_duration:
                print(
                    f"[WARN] Only {_format_seconds(selected_duration)} of audio remains "
                    f"(need >= {_format_seconds(target_duration)} for {video.name}). Skipping long video."
                )
                continue
            del audio_pool[:len(batch_audio)]
            mode_label = (
                f"LONG VIDEO (>1h: {_format_seconds(video_duration)}, "
                f"selected {_format_seconds(selected_duration)})"
            )
        else:
            if len(audio_pool) < batch_size:
                print(f"[WARN] Only {len(audio_pool)} audio file(s) remain (need {batch_size}). Stopping batch loop.")
                break
            batch_audio = _take_batch(audio_pool, batch_size)
            mode_label = None

        timestamp = int(time.time())
        batch_dir = archive_dir / f"{video.stem}_batch_{timestamp}"
        batch_dir.mkdir(parents=True, exist_ok=True)

        print("-" * 60)
        print(f"  BATCH {idx}/{len(videos)}: {video.name}")
        if paired_hook is not None:
            print(f"  Hook scene   : {paired_hook.name} (plays once at start)")
        if mode_label:
            print(f"  Mode         : {mode_label}")
        print(f"  Audio files  : {len(batch_audio)} (pool remaining: {len(audio_pool)})")
        print(f"  Archive      : {batch_dir.name}/")
        print("-" * 60)

        try:
            main(
                step_3_enabled=step_3_enabled,
                archive_enabled=False,
                intro_overlay_enabled=intro_overlay_enabled,
                bg_sound_enabled=bg_sound_enabled,
                bg_sound_volume=bg_sound_volume,
                hook_scene_enabled=paired_hook is not None,
                hook_video=paired_hook,
                input_video=video,
                mp3_files=batch_audio,
                output_dir=batch_dir,
            )
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"\n[ERROR] Batch {idx} failed: {exc}", file=sys.stderr)
            print("        Skipping archive step — source files left in place.")
            audio_pool = batch_audio + audio_pool
            failed += 1
            continue

        try:
            _archive_batch_files(
                video,
                batch_audio,
                batch_dir,
                gradio_outputs_dir=gradio_outputs_dir,
                hook_video=paired_hook,
            )
        except OSError as exc:
            print(f"\n[WARN] Archive step had errors: {exc}", file=sys.stderr)

        completed += 1
        print()

    if recycle_backgrounds and completed > 0 and failed == 0:
        try:
            recycled = recycle_directory_files(background_dir)
            print(f"  Recycled background files ({len(recycled)}): {background_dir} -> Recycle Bin")
        except OSError as exc:
            print(f"\n[WARN] Failed to recycle background files: {exc}", file=sys.stderr)

    elapsed = time.perf_counter() - start
    print("=" * 60)
    print(f"  Batch run complete: {completed}/{len(videos)} videos processed")
    print(f"  Total time: {_format_seconds(elapsed)}")
    print(f"  Audio files remaining in gradio_outputs/: {len(audio_pool)}")
    print("=" * 60)


if __name__ == "__main__":
    args = _parse_batch_args()
    batch_main(
        batch_size=args.batch_size,
        step_3_enabled=not args.off_step_3,
        intro_overlay_enabled=not args.no_intro_overlay,
        bg_sound_enabled=not args.no_bg_sound,
        bg_sound_volume=args.bg_sound_volume,
        recycle_backgrounds=not args.no_recycle_backgrounds,
        hook_scene_enabled=not args.no_hook_scene,
    )

