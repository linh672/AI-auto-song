"""Single-batch and archive-queue orchestration with daily schedule memory."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

from loguru import logger

from youtube_uploader.config import ChannelContext, load_channel_config
from youtube_uploader.discovery import BatchAssets, inspect_batch, scan_archive_batches
from youtube_uploader.memory import (
    compute_next_daily_slot,
    find_video_in_memory,
    load_channel_memory,
    record_uploaded_video,
)
from youtube_uploader.metadata import load_project_metadata
from youtube_uploader.recycle import move_to_recycle_bin
from youtube_uploader.session import (
    compute_staggered_schedule,
    parse_schedule_time,
    read_upload_receipt,
    write_upload_receipt,
)
from youtube_uploader.uploader import upload_to_youtube


def _recycle_uploaded_batch(batch_dir: Path, slug: str) -> tuple[bool, str | None]:
    """Move a completed batch folder to the Recycle Bin without failing the upload."""
    try:
        move_to_recycle_bin(batch_dir)
        logger.info("[RECYCLED | {}] Moved {} -> Recycle Bin", slug, batch_dir.name)
        print(f"[Recycle Bin | {slug}] Cleaned {batch_dir}")
        return True, None
    except Exception as exc:
        logger.warning("[RECYCLE WARN | {}] Could not recycle {}: {}", slug, batch_dir, exc)
        return False, str(exc)


def upload_batch_folder(
    ctx: ChannelContext,
    batch_dir: Path,
    *,
    video_override: Path | None = None,
    thumbnail_override: Path | None = None,
    title_override: str | None = None,
    privacy_status: str | None = None,
    schedule: str | None = None,
    auto_schedule: bool | None = None,
    recycle_after_upload: bool | None = None,
    category_id: str | None = None,
    playlist_id: str | None = None,
    chunk_size_mb: int | None = None,
    force: bool = False,
    dry_run: bool = False,
    simulated_auth_channel_id: str | None = None,
    _override_latest_date: date | None = None,
    _now: datetime | None = None,
) -> dict[str, Any]:
    """Upload one ACE-Step batch folder, update memory, and recycle on success."""
    assets = inspect_batch(batch_dir)
    cfg = load_channel_config(ctx)
    memory = load_channel_memory(ctx, cfg)
    batch_name = assets.project_dir.name

    existing = read_upload_receipt(assets.receipt_path)
    if existing and not force and not dry_run:
        logger.info("[SKIP] Already uploaded (receipt): {} ({})", batch_name, existing.get("url"))
        return {
            "success": True, "skipped": True, "reason": "already_uploaded",
            "batchDir": str(assets.project_dir), "videoId": existing.get("videoId"), "url": existing.get("url"),
        }

    mem_hit = find_video_in_memory(
        memory, batch_name=batch_name, video_file=assets.video_path.name if assets.video_path else None
    )
    if mem_hit and not force and not dry_run:
        logger.info("[SKIP] Already in channel memory: {} ({})", batch_name, mem_hit.get("url"))
        return {
            "success": True, "skipped": True, "reason": "already_in_memory",
            "batchDir": str(assets.project_dir), "scheduledDate": mem_hit.get("scheduled_date"),
            "videoId": mem_hit.get("video_id"), "url": mem_hit.get("url"),
        }

    meta = load_project_metadata(assets.project_dir, cfg)
    video_path = video_override or assets.video_path
    if video_path is None:
        raise FileNotFoundError(f"No uploadable MP4 video found in {assets.project_dir}")
    thumb_path = thumbnail_override or assets.thumbnail_path
    final_title = title_override or meta.title

    sched_cfg, up_cfg = cfg.get("schedule") or {}, cfg.get("upload") or {}
    use_auto = bool(sched_cfg.get("auto_daily", True)) if auto_schedule is None else auto_schedule
    do_recycle = bool(up_cfg.get("recycle_after_upload", True)) if recycle_after_upload is None else recycle_after_upload
    scheduled_date, local_slot = None, None
    if schedule:
        publish_at = parse_schedule_time(schedule, now=_now)
    elif use_auto:
        scheduled_date, publish_at, local_slot = compute_next_daily_slot(
            memory, now=_now, override_latest=_override_latest_date
        )
        logger.info("[SCHEDULE | {}] {} -> {} (UTC: {})", ctx.slug, batch_name, local_slot, publish_at)
    else:
        publish_at = None

    result = upload_to_youtube(
        ctx=ctx, video_path=video_path, title=final_title, description=meta.description, tags=meta.tags,
        thumbnail_path=thumb_path, privacy_status=privacy_status, publish_at=publish_at,
        category_id=category_id, playlist_id=playlist_id, chunk_size_mb=chunk_size_mb,
        session_path=assets.session_path, dry_run=dry_run, simulated_auth_channel_id=simulated_auth_channel_id,
    )
    if result.get("success") and not dry_run and not result.get("dryRun"):
        write_upload_receipt(
            assets.receipt_path, result, title=result.get("title", final_title), video_path=video_path
        )
        record_uploaded_video(
            ctx, memory, result, batch_name=batch_name, video_file=video_path.name,
            title=result.get("title", final_title), scheduled_date=scheduled_date,
        )
        if do_recycle:
            recycled, recycle_err = _recycle_uploaded_batch(assets.project_dir, ctx.slug)
            result["recycled"] = recycled
            if recycle_err:
                result["recycleError"] = recycle_err
        else:
            result["recycled"] = False
    result["batchDir"] = str(assets.project_dir)
    result["chaptersCount"] = meta.chapters_count
    if scheduled_date is not None:
        result["scheduledDate"] = scheduled_date.isoformat()
        result["scheduledLocal"] = local_slot
    return result


def upload_archive_queue(
    ctx: ChannelContext,
    archive_dir: Path,
    *,
    limit: int | None = None,
    privacy_status: str | None = None,
    schedule_start: str | None = None,
    stagger_hours: float = 0.0,
    auto_schedule: bool | None = None,
    recycle_after_upload: bool | None = None,
    category_id: str | None = None,
    playlist_id: str | None = None,
    chunk_size_mb: int | None = None,
    force: bool = False,
    dry_run: bool = False,
    simulated_auth_channel_id: str | None = None,
    _now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Upload all pending/unrecorded batches in *archive_dir* (1 video/day at 12pm)."""
    cfg = load_channel_config(ctx)
    memory = load_channel_memory(ctx, cfg)
    targets: list[BatchAssets] = []
    for batch in scan_archive_batches(archive_dir):
        if batch.video_path is None:
            continue
        in_memory = find_video_in_memory(
            memory, batch_name=batch.project_dir.name, video_file=batch.video_path.name
        ) is not None
        if force or (batch.status in {"PENDING", "RESUMABLE"} and not in_memory):
            targets.append(batch)
    if limit is not None and limit > 0:
        targets = targets[:limit]

    results: list[dict[str, Any]] = []
    simulated_latest: date | None = None
    for idx, batch in enumerate(targets):
        explicit_slot = (
            compute_staggered_schedule(schedule_start, idx, stagger_hours, now=_now)
            if (schedule_start or stagger_hours > 0)
            else None
        )
        try:
            res = upload_batch_folder(
                ctx, batch.project_dir, privacy_status=privacy_status,
                schedule=explicit_slot, auto_schedule=auto_schedule,
                recycle_after_upload=recycle_after_upload, category_id=category_id,
                playlist_id=playlist_id, chunk_size_mb=chunk_size_mb,
                force=force, dry_run=dry_run, simulated_auth_channel_id=simulated_auth_channel_id,
                _override_latest_date=simulated_latest, _now=_now,
            )
            if dry_run and res.get("scheduledDate"):
                simulated_latest = date.fromisoformat(str(res["scheduledDate"]))
            results.append(res)
        except PermissionError:
            raise
        except Exception as exc:
            logger.error("Batch upload failed for {}: {}", batch.project_dir.name, exc)
            results.append({"success": False, "batchDir": str(batch.project_dir), "error": str(exc)})
    return results
