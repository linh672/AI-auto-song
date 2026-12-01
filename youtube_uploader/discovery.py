"""Smart asset discovery for ACE-Step batch folders and archive directories.

Distinguishes the multi-hour rendered final MP4 from the short archived loop
clip placed in the same ``*_batch_<timestamp>`` folder by ``batch_video.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from youtube_uploader.thumbnail import MAX_THUMBNAIL_BYTES, prepare_thumbnail_bytes

_BATCH_DIR_RE = re.compile(r"^(.+)_batch_(\d+)$")
_THUMBNAIL_CANDIDATES = (
    "thumbnail.jpg",
    "thumbnail.jpeg",
    "thumbnail.png",
    "preview.jpg",
    "preview.jpeg",
    "preview.png",
)


@dataclass(frozen=True)
class BatchAssets:
    """Resolved uploadable assets and status for one ACE-Step batch folder."""

    project_dir: Path
    video_path: Path | None
    thumbnail_path: Path | None
    metadata_path: Path | None
    receipt_path: Path
    session_path: Path
    status: str  # UPLOADED | RESUMABLE | PENDING | INCOMPLETE


def sanitize_filename(name: str) -> str:
    """Mirror ``video_metadata_generator.sanitize_filename`` for exact MP4 lookup."""
    return re.sub(r'[\\/*?:"<>|]', "", name or "").strip()


def _archived_source_clip_name(project_dir: Path) -> str | None:
    """Infer the archived short loop MP4 filename from ``<stem>_batch_<ts>``."""
    match = _BATCH_DIR_RE.match(project_dir.name)
    return f"{match.group(1)}.mp4".lower() if match else None


def find_final_video(project_dir: Path, title_hint: str | None = None) -> Path | None:
    """Locate the final rendered video inside an ACE-Step batch or project folder.

    Checks ``final/master-1080p.mp4``, then ``<sanitized_title>.mp4``, then the
    largest top-level ``*.mp4`` excluding the archived short input loop clip.
    """
    legacy = project_dir / "final" / "master-1080p.mp4"
    if legacy.is_file():
        return legacy

    if title_hint:
        expected = project_dir / f"{sanitize_filename(title_hint)}.mp4"
        if expected.is_file():
            return expected

    mp4s = [p for p in project_dir.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"]
    if not mp4s:
        return None

    source_clip_name = _archived_source_clip_name(project_dir)
    non_source = [p for p in mp4s if p.name.lower() != source_clip_name]
    return max(non_source or mp4s, key=lambda p: p.stat().st_size)


def find_thumbnail(project_dir: Path) -> Path | None:
    """Locate the preferred thumbnail image (``thumbnail.*`` then ``preview.*``)."""
    for name in _THUMBNAIL_CANDIDATES:
        cand = project_dir / name
        if cand.is_file():
            return cand
    return None


def _title_hint_from_dir(project_dir: Path) -> str | None:
    """Extract first non-empty line of ``timeline.txt`` to assist MP4 matching."""
    timeline = project_dir / "timeline.txt"
    if not timeline.is_file():
        return None
    for line in timeline.read_text(encoding="utf-8").splitlines():
        if line.strip():
            return line.strip()
    return None


def inspect_batch(project_dir: Path) -> BatchAssets:
    """Inspect a single batch/project folder and determine its upload status."""
    resolved = project_dir.resolve()
    video_path = find_final_video(resolved, title_hint=_title_hint_from_dir(resolved))
    thumb_path = find_thumbnail(resolved)
    meta_path = (
        resolved / "metadata.md"
        if (resolved / "metadata.md").is_file()
        else (resolved / "timeline.txt" if (resolved / "timeline.txt").is_file() else None)
    )
    receipt_path = resolved / "upload_receipt.json"
    session_path = resolved / ".upload_session.json"

    if receipt_path.is_file():
        status = "UPLOADED"
    elif video_path is None:
        status = "INCOMPLETE"
    elif session_path.is_file():
        status = "RESUMABLE"
    else:
        status = "PENDING"

    return BatchAssets(
        project_dir=resolved,
        video_path=video_path,
        thumbnail_path=thumb_path,
        metadata_path=meta_path,
        receipt_path=receipt_path,
        session_path=session_path,
        status=status,
    )


def _batch_sort_key(path: Path) -> tuple[int, str]:
    """Order archive folders chronologically by ``_batch_<timestamp>`` then name."""
    match = _BATCH_DIR_RE.match(path.name)
    ts = int(match.group(2)) if match else int(path.stat().st_mtime)
    return (ts, path.name.lower())


def scan_archive_batches(archive_dir: Path) -> list[BatchAssets]:
    """Discover and inspect all batch folders under *archive_dir* chronologically."""
    if not archive_dir.is_dir():
        return []
    subdirs = [
        d for d in archive_dir.iterdir()
        if d.is_dir() and not d.name.startswith((".", "_"))
    ]
    subdirs.sort(key=_batch_sort_key)
    return [inspect_batch(d) for d in subdirs]


__all__ = [
    "BatchAssets",
    "MAX_THUMBNAIL_BYTES",
    "find_final_video",
    "find_thumbnail",
    "inspect_batch",
    "prepare_thumbnail_bytes",
    "sanitize_filename",
    "scan_archive_batches",
]
