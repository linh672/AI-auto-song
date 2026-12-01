"""Single-batch and archive-queue orchestration for ACE-Step YouTube uploads."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from loguru import logger

from youtube_uploader.config import ChannelContext, load_channel_config
from youtube_uploader.discovery import BatchAssets, inspect_batch, scan_archive_batches
from youtube_uploader.metadata import load_project_metadata
from youtube_uploader.session import (
    compute_staggered_schedule,
    parse_schedule_time,
    read_upload_receipt,
    write_upload_receipt,
)
from youtube_uploader.uploader import upload_to_youtube


def upload_batch_folder(
    ctx: ChannelContext,
    batch_dir: Path,
    *,
    video_override: Path | None = None,
    thumbnail_override: Path | None = None,
    title_override: str | None = None,
    privacy_status: str | None = None,
    schedule: str | None = None,
    category_id: str | None = None,
    playlist_id: str | None = None,
    chunk_size_mb: int | None = None,
    force: bool = False,
    dry_run: bool = False,
    simulated_auth_channel_id: str | None = None,
) -> dict[str, Any]:
    """Upload one ACE-Step batch folder (or legacy project folder) with receipt guard."""
    assets = inspect_batch(batch_dir)
    existing = read_upload_receipt(assets.receipt_path)
    if existing and not force and not dry_run:
        logger.info("[SKIP] Already uploaded: {} ({})", assets.project_dir.name, existing.get("url"))
        return {
            "success": True,
            "skipped": True,
            "reason": "already_uploaded",
            "batchDir": str(assets.project_dir),
            "videoId": existing.get("videoId"),
            "url": existing.get("url"),
        }

    cfg = load_channel_config(ctx)
    meta = load_project_metadata(assets.project_dir, cfg)
    video_path = video_override or assets.video_path
    if video_path is None:
        raise FileNotFoundError(f"No uploadable MP4 video found in {assets.project_dir}")
    thumb_path = thumbnail_override or assets.thumbnail_path
    final_title = title_override or meta.title
    publish_at = parse_schedule_time(schedule)

    result = upload_to_youtube(
        ctx=ctx,
        video_path=video_path,
        title=final_title,
        description=meta.description,
        tags=meta.tags,
        thumbnail_path=thumb_path,
        privacy_status=privacy_status,
        publish_at=publish_at,
        category_id=category_id,
        playlist_id=playlist_id,
        chunk_size_mb=chunk_size_mb,
        session_path=assets.session_path,
        dry_run=dry_run,
        simulated_auth_channel_id=simulated_auth_channel_id,
    )
    if result.get("success") and not result.get("dryRun"):
        write_upload_receipt(
            assets.receipt_path,
            result,
            title=result.get("title", final_title),
            video_path=video_path,
        )
    result["batchDir"] = str(assets.project_dir)
    result["chaptersCount"] = meta.chapters_count
    return result


def upload_archive_queue(
    ctx: ChannelContext,
    archive_dir: Path,
    *,
    limit: int | None = None,
    privacy_status: str | None = None,
    schedule_start: str | None = None,
    stagger_hours: float = 0.0,
    category_id: str | None = None,
    playlist_id: str | None = None,
    chunk_size_mb: int | None = None,
    force: bool = False,
    dry_run: bool = False,
    simulated_auth_channel_id: str | None = None,
) -> list[dict[str, Any]]:
    """Upload all pending/resumable batch folders in *archive_dir* in order.

    Aborts immediately on ``PermissionError`` (Channel-ID guard mismatch) while
    isolating per-batch IO/runtime failures so remaining batches can still report.
    """
    batches = scan_archive_batches(archive_dir)
    targets: list[BatchAssets] = [
        b
        for b in batches
        if b.video_path is not None and (force or b.status in {"PENDING", "RESUMABLE"})
    ]
    if limit is not None and limit > 0:
        targets = targets[:limit]

    results: list[dict[str, Any]] = []
    for idx, batch in enumerate(targets):
        slot = compute_staggered_schedule(schedule_start, idx, stagger_hours)
        try:
            res = upload_batch_folder(
                ctx,
                batch.project_dir,
                privacy_status=privacy_status,
                schedule=slot,
                category_id=category_id,
                playlist_id=playlist_id,
                chunk_size_mb=chunk_size_mb,
                force=force,
                dry_run=dry_run,
                simulated_auth_channel_id=simulated_auth_channel_id,
            )
            results.append(res)
        except PermissionError:
            raise
        except Exception as exc:
            logger.error("Batch upload failed for {}: {}", batch.project_dir.name, exc)
            results.append(
                {
                    "success": False,
                    "batchDir": str(batch.project_dir),
                    "error": str(exc),
                }
            )
    return results
