"""Per-channel upload memory and daily 12:00 PM auto-scheduler."""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any

from youtube_uploader.config import ChannelContext

_OFFSET_RE = re.compile(r"^([+-])(\d{2}):?(\d{2})$")
_DMY_RE = re.compile(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{4})$")
_YMD_RE = re.compile(r"^(\d{4})[/-](\d{1,2})[/-](\d{1,2})$")


def parse_date_string(raw: str) -> date:
    """Parse ``YYYY-MM-DD`` or ``DD/MM/YYYY`` into a :class:`datetime.date`."""
    text = (raw or "").strip()
    m_ymd = _YMD_RE.match(text)
    if m_ymd:
        return date(int(m_ymd.group(1)), int(m_ymd.group(2)), int(m_ymd.group(3)))
    m_dmy = _DMY_RE.match(text)
    if m_dmy:
        return date(int(m_dmy.group(3)), int(m_dmy.group(2)), int(m_dmy.group(1)))
    raise ValueError(f"Invalid date {raw!r}; expected YYYY-MM-DD or DD/MM/YYYY.")


def resolve_schedule_tz(tz_spec: str | None = "local") -> tzinfo:
    """Resolve ``local``, ``UTC``, ``+HH:MM``, or an IANA timezone name."""
    spec = (tz_spec or "local").strip()
    if not spec or spec.lower() == "local":
        return datetime.now().astimezone().tzinfo or timezone.utc
    if spec.upper() in {"UTC", "Z"}:
        return timezone.utc
    m_off = _OFFSET_RE.match(spec)
    if m_off:
        sign = 1 if m_off.group(1) == "+" else -1
        return timezone(sign * timedelta(hours=int(m_off.group(2)), minutes=int(m_off.group(3))))
    from zoneinfo import ZoneInfo

    return ZoneInfo(spec)


def load_channel_memory(ctx: ChannelContext, channel_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load ``channels/<slug>/memory.json`` with schedule defaults applied."""
    sched_cfg = (channel_cfg or {}).get("schedule") or {}
    defaults: dict[str, Any] = {
        "schema": "acestep-youtube-schedule-memory-v1",
        "channel_slug": ctx.slug,
        "latest_scheduled_date": str(sched_cfg.get("initial_latest_date") or ""),
        "publish_hour": int(sched_cfg.get("publish_hour", 12)),
        "publish_minute": int(sched_cfg.get("publish_minute", 0)),
        "timezone": str(sched_cfg.get("timezone") or "local"),
        "videos": [],
    }
    if not ctx.memory_path.is_file():
        return defaults
    data = json.loads(ctx.memory_path.read_text(encoding="utf-8"))
    for key, val in defaults.items():
        data.setdefault(key, val)
    return data


def save_channel_memory(ctx: ChannelContext, memory: dict[str, Any]) -> Path:
    """Atomically write *memory* to ``ctx.memory_path``."""
    ctx.memory_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ctx.memory_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(memory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(ctx.memory_path)
    return ctx.memory_path


def find_video_in_memory(
    memory: dict[str, Any], *, batch_name: str | None = None, video_file: str | None = None
) -> dict[str, Any] | None:
    """Return existing memory entry if *batch_name* or *video_file* is already recorded."""
    b_norm, v_norm = (batch_name or "").strip().lower(), (video_file or "").strip().lower()
    for entry in memory.get("videos") or []:
        e_batch = str(entry.get("batch_name") or "").strip().lower()
        e_file = str(entry.get("video_file") or "").strip().lower()
        if (b_norm and e_batch == b_norm) or (not b_norm and v_norm and e_file == v_norm):
            return entry
    return None


def latest_scheduled_date(memory: dict[str, Any], *, override_latest: date | None = None) -> date | None:
    """Return the latest scheduled date across *memory* and *override_latest*."""
    candidates: list[date] = [override_latest] if override_latest is not None else []
    raw_latest = str(memory.get("latest_scheduled_date") or "").strip()
    if raw_latest:
        candidates.append(parse_date_string(raw_latest))
    for entry in memory.get("videos") or []:
        raw_d = str(entry.get("scheduled_date") or "").strip()
        if raw_d:
            try:
                candidates.append(parse_date_string(raw_d))
            except ValueError:
                continue
    return max(candidates) if candidates else None


def compute_next_daily_slot(
    memory: dict[str, Any], *, now: datetime | None = None, override_latest: date | None = None
) -> tuple[date, str, str]:
    """Compute the next daily publish slot (``latest_day + 1`` at 12:00 PM)."""
    tz = resolve_schedule_tz(str(memory.get("timezone") or "local"))
    hour, minute = int(memory.get("publish_hour", 12)), int(memory.get("publish_minute", 0))
    ref_now = (now or datetime.now(tz)).astimezone(tz)

    latest = latest_scheduled_date(memory, override_latest=override_latest)
    target_date = (latest + timedelta(days=1)) if latest is not None else ref_now.date()
    local_dt = datetime(target_date.year, target_date.month, target_date.day, hour, minute, 0, tzinfo=tz)
    while local_dt <= ref_now + timedelta(minutes=5):
        target_date += timedelta(days=1)
        local_dt = datetime(target_date.year, target_date.month, target_date.day, hour, minute, 0, tzinfo=tz)

    publish_utc = local_dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    return target_date, publish_utc, local_dt.isoformat(timespec="minutes")


def record_uploaded_video(
    ctx: ChannelContext,
    memory: dict[str, Any],
    result: dict[str, Any],
    *,
    batch_name: str = "",
    video_file: str = "",
    title: str = "",
    scheduled_date: date | None = None,
) -> dict[str, Any]:
    """Append/update an uploaded video record and advance ``latest_scheduled_date``."""
    sched_str = scheduled_date.isoformat() if scheduled_date else ""
    if not sched_str and result.get("publishAt"):
        tz = resolve_schedule_tz(str(memory.get("timezone") or "local"))
        dt = datetime.fromisoformat(str(result["publishAt"]).replace("Z", "+00:00")).astimezone(tz)
        sched_str, scheduled_date = dt.date().isoformat(), dt.date()

    entry = {
        "batch_name": batch_name,
        "video_file": video_file,
        "title": title or str(result.get("title") or ""),
        "video_id": str(result.get("videoId") or ""),
        "url": str(result.get("url") or ""),
        "scheduled_date": sched_str,
        "publish_at": result.get("publishAt"),
        "studio_monetization_url": result.get("studioMonetizationUrl"),
        "uploaded_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
    }
    videos = [
        v for v in (memory.get("videos") or [])
        if not (
            (batch_name and str(v.get("batch_name") or "").lower() == batch_name.lower())
            or (not batch_name and video_file and str(v.get("video_file") or "").lower() == video_file.lower())
        )
    ]
    videos.append(entry)
    memory["videos"] = videos

    if scheduled_date is not None:
        current = latest_scheduled_date(memory)
        memory["latest_scheduled_date"] = max(current, scheduled_date).isoformat() if current else scheduled_date.isoformat()
    save_channel_memory(ctx, memory)
    return entry


def format_memory_summary(ctx: ChannelContext, memory: dict[str, Any]) -> str:
    """Format channel memory state and upcoming daily publish slot for CLI display."""
    _, next_utc, next_local = compute_next_daily_slot(memory)
    latest = latest_scheduled_date(memory)
    videos = memory.get("videos") or []
    lines = [
        f"\nSchedule Memory: {ctx.memory_path}",
        f"  Channel               : {ctx.slug}",
        f"  Latest Scheduled Date : {latest.isoformat() if latest else '(none)'}",
        f"  Daily Publish Time    : {int(memory.get('publish_hour', 12)):02d}:{int(memory.get('publish_minute', 0)):02d} ({memory.get('timezone', 'local')})",
        f"  Next Video Slot       : {next_local}  (UTC: {next_utc})",
        f"  Recorded Videos       : {len(videos)}",
    ]
    for item in videos[-10:]:
        lines.append(
            f"    - [{item.get('scheduled_date') or 'immediate'}] {item.get('title') or item.get('video_file')} -> {item.get('url')}"
        )
    return "\n".join(lines) + "\n"
