"""Resumable upload session state, upload receipts, and schedule helpers.

Persisting the YouTube resumable ``Location`` URI lets 10-25+ GB ACE-Step music
video uploads resume cleanly across network drops or restarts without re-sending
already-committed gigabytes or burning duplicate upload quota.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_REL_SCHEDULE_RE = re.compile(r"^\+(\d+)([mhd])$", re.IGNORECASE)


@dataclass(frozen=True)
class UploadSession:
    """Persisted resumable upload session tied to one exact video file."""

    upload_url: str
    channel_slug: str
    video_path: str
    video_size: int
    video_mtime_ns: int
    created_at: str


def build_session(upload_url: str, channel_slug: str, video_path: Path) -> UploadSession:
    """Construct a session record fingerprinted to *video_path*'s size and mtime."""
    stat = video_path.stat()
    return UploadSession(
        upload_url=upload_url,
        channel_slug=channel_slug,
        video_path=str(video_path.resolve()),
        video_size=stat.st_size,
        video_mtime_ns=stat.st_mtime_ns,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def save_session(session_path: Path, session: UploadSession) -> None:
    """Atomically persist resumable session metadata to *session_path*."""
    session_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = session_path.with_suffix(session_path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(asdict(session), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(session_path)


def load_matching_session(
    session_path: Path,
    video_path: Path,
    channel_slug: str,
) -> UploadSession | None:
    """Load a persisted session only if file size, mtime, and channel match."""
    if not session_path.is_file():
        return None
    try:
        raw = json.loads(session_path.read_text(encoding="utf-8"))
        session = UploadSession(**raw)
    except (OSError, TypeError, ValueError):
        return None

    stat = video_path.stat()
    if (
        session.channel_slug != channel_slug
        or session.video_size != stat.st_size
        or session.video_mtime_ns != stat.st_mtime_ns
        or not session.upload_url
    ):
        return None
    return session


def clear_session(session_path: Path | None) -> None:
    """Delete a persisted upload session file if present."""
    if session_path is not None:
        session_path.unlink(missing_ok=True)


def read_upload_receipt(receipt_path: Path) -> dict[str, Any] | None:
    """Read an existing ``upload_receipt.json`` or return ``None`` if absent."""
    if not receipt_path.is_file():
        return None
    return json.loads(receipt_path.read_text(encoding="utf-8"))


def write_upload_receipt(
    receipt_path: Path,
    result: dict[str, Any],
    *,
    title: str,
    video_path: Path,
) -> Path:
    """Write ``upload_receipt.json`` after a live upload to guard against duplicates."""
    payload = {
        "channelSlug": result.get("channelSlug"),
        "videoId": result["videoId"],
        "channelId": result.get("channelId"),
        "channelTitle": result.get("channelTitle"),
        "url": result["url"],
        "title": title,
        "videoFile": video_path.name,
        "videoBytes": video_path.stat().st_size if video_path.is_file() else None,
        "uploadedAt": datetime.now(timezone.utc).isoformat(),
        "privacyStatus": result.get("privacyStatus"),
        "publishAt": result.get("publishAt"),
        "defaultEarning": result.get("defaultEarning"),
        "studioMonetizationUrl": result.get("studioMonetizationUrl"),
        "thumbnailUploaded": result.get("thumbnailUploaded"),
        "thumbnailError": result.get("thumbnailError"),
        "playlistAdded": result.get("playlistAdded"),
    }
    receipt_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return receipt_path


def parse_schedule_time(
    schedule: str | None,
    *,
    now: datetime | None = None,
) -> str | None:
    """Parse an ISO-8601 UTC string or relative offset (``+30m``, ``+2h``, ``+1d``).

    Returns:
        RFC 3339 UTC timestamp ending in ``Z``, or ``None`` if *schedule* is empty.

    Raises:
        ValueError: If *schedule* cannot be parsed.
    """
    if not schedule or not schedule.strip():
        return None
    raw = schedule.strip()
    ref = now or datetime.now(timezone.utc)
    rel = _REL_SCHEDULE_RE.match(raw)
    if rel:
        amount = int(rel.group(1))
        unit = rel.group(2).lower()
        delta = (
            timedelta(minutes=amount)
            if unit == "m"
            else (timedelta(hours=amount) if unit == "h" else timedelta(days=amount))
        )
        return (ref + delta).astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

    normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def compute_staggered_schedule(
    base_schedule: str | None,
    index: int,
    stagger_hours: float,
    *,
    now: datetime | None = None,
) -> str | None:
    """Compute the scheduled publish timestamp for item *index* in a batch queue."""
    if not base_schedule and stagger_hours <= 0:
        return None
    base_iso = parse_schedule_time(base_schedule or "+1h", now=now)
    assert base_iso is not None
    base_dt = datetime.fromisoformat(base_iso.replace("Z", "+00:00"))
    target = base_dt + timedelta(hours=stagger_hours * index)
    return target.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
