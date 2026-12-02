"""Command-line dispatcher for the ACE-Step isolated YouTube uploader."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from youtube_uploader.auth import verify_channel_binding
from youtube_uploader.batch_runner import upload_archive_queue, upload_batch_folder
from youtube_uploader.channel_scaffold import format_channels_dashboard, scaffold_channel
from youtube_uploader.cli_parser import (
    SUBCOMMANDS,
    build_parser,
    default_archive_dir,
    format_archive_scan,
)
from youtube_uploader.config import load_channel_config, resolve_channel_context
from youtube_uploader.discovery import find_thumbnail
from youtube_uploader.memory import (
    compute_next_daily_slot,
    find_video_in_memory,
    format_memory_summary,
    load_channel_memory,
    parse_date_string,
    record_uploaded_video,
    save_channel_memory,
)
from youtube_uploader.metadata import load_project_metadata
from youtube_uploader.oauth_flow import authenticate_channel
from youtube_uploader.session import parse_schedule_time
from youtube_uploader.uploader import update_existing_video, upload_to_youtube


def _handle_memory_cmd(args: argparse.Namespace) -> int:
    """Inspect or update per-channel daily schedule memory."""
    ctx = resolve_channel_context(channel=args.channel)
    memory = load_channel_memory(ctx, load_channel_config(ctx))
    changed = False
    if args.set_latest:
        memory["latest_scheduled_date"] = parse_date_string(args.set_latest).isoformat()
        changed = True
    if args.hour is not None:
        memory["publish_hour"] = max(0, min(23, int(args.hour)))
        changed = True
    if args.minute is not None:
        memory["publish_minute"] = max(0, min(59, int(args.minute)))
        changed = True
    if args.timezone:
        memory["timezone"] = args.timezone.strip()
        changed = True
    if changed:
        save_channel_memory(ctx, memory)
    print(format_memory_summary(ctx, memory))
    return 0


def _dispatch_single_video(ctx, args: argparse.Namespace) -> int:
    """Handle standalone ``--video`` upload with memory dedup and daily 12pm scheduling."""
    cfg = load_channel_config(ctx)
    memory = load_channel_memory(ctx, cfg)
    mem_hit = find_video_in_memory(memory, video_file=args.video.name)
    if mem_hit and not args.force and not args.dry_run:
        print(json.dumps({
            "success": True, "skipped": True, "reason": "already_in_memory",
            "videoId": mem_hit.get("video_id"), "url": mem_hit.get("url"),
        }, indent=2, ensure_ascii=False))
        return 0

    use_auto = False if args.no_auto_schedule else bool((cfg.get("schedule") or {}).get("auto_daily", True))
    sched_date, publish_at = None, parse_schedule_time(args.schedule)
    if not publish_at and use_auto:
        sched_date, publish_at, _ = compute_next_daily_slot(memory)
    tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()]
    res = upload_to_youtube(
        ctx=ctx, video_path=args.video, title=args.title or args.video.stem,
        description=args.description or "", tags=tags, thumbnail_path=args.thumbnail,
        privacy_status=args.privacy, publish_at=publish_at, category_id=args.category,
        playlist_id=args.playlist, chunk_size_mb=args.chunk_mb,
        dry_run=args.dry_run, simulated_auth_channel_id=args.test_channel_guard,
    )
    if res.get("success") and not res.get("dryRun"):
        record_uploaded_video(
            ctx, memory, res, video_file=args.video.name,
            title=res.get("title", args.video.stem), scheduled_date=sched_date,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _dispatch_upload(args: argparse.Namespace) -> int:
    """Handle ``upload`` subcommand as well as legacy ``--verify`` / ``--update-video-id``."""
    ctx = resolve_channel_context(channel=args.channel, project_dir=args.project)
    if args.verify:
        ch_id, ch_title = verify_channel_binding(ctx)
        print(f"[OK] channels/{ctx.slug}/.env verified -> '{ch_title}' ({ch_id})")
        return 0
    if args.update_video_id:
        if not args.project:
            print("[FAIL] --update-video-id requires --batch / --project.", file=sys.stderr)
            return 1
        meta = load_project_metadata(args.project.resolve(), load_channel_config(ctx))
        res = update_existing_video(
            ctx, args.update_video_id, args.title or meta.title, meta.description, meta.tags,
            category_id=args.category, thumbnail_path=args.thumbnail,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    auto_sched = False if args.no_auto_schedule else None
    recycle_opt = False if args.no_recycle else None
    if args.batch_dir or args.all:
        cfg = load_channel_config(ctx)
        target_dir = args.batch_dir or Path((cfg.get("upload") or {}).get("archive_dir") or default_archive_dir())
        results = upload_archive_queue(
            ctx, target_dir, limit=args.limit, privacy_status=args.privacy,
            schedule_start=args.schedule, stagger_hours=args.stagger_hours,
            auto_schedule=auto_sched, recycle_after_upload=recycle_opt,
            category_id=args.category, playlist_id=args.playlist, chunk_size_mb=args.chunk_mb,
            force=args.force, dry_run=args.dry_run, simulated_auth_channel_id=args.test_channel_guard,
        )
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return 0 if all(r.get("success") for r in results) else 1

    if args.project:
        res = upload_batch_folder(
            ctx, args.project, video_override=args.video, thumbnail_override=args.thumbnail,
            title_override=args.title, privacy_status=args.privacy, schedule=args.schedule,
            auto_schedule=auto_sched, recycle_after_upload=recycle_opt, category_id=args.category,
            playlist_id=args.playlist, chunk_size_mb=args.chunk_mb, force=args.force,
            dry_run=args.dry_run, simulated_auth_channel_id=args.test_channel_guard,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.video:
        return _dispatch_single_video(ctx, args)

    print("[FAIL] Specify --batch, --batch-dir, --all, or --video.", file=sys.stderr)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and execute the requested YouTube uploader command."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] not in SUBCOMMANDS and raw[0] not in {"-h", "--help"}:
        raw = ["upload", *raw]
    parser = build_parser()
    args = parser.parse_args(raw)
    if not args.command:
        parser.print_help()
        return 0

    try:
        if args.command == "channels":
            print(format_channels_dashboard())
            return 0
        if args.command == "init-channel":
            ctx = scaffold_channel(
                args.slug, args.name, niche=args.niche, category_id=args.category,
                default_privacy=args.privacy, archive_dir=args.archive_dir,
            )
            print(f"[CREATED] Isolated channel folder: {ctx.root_dir}")
            print(f'Next: python upload_youtube.py auth --channel {ctx.slug} --secret "<client_secret.json>"')
            return 0
        if args.command == "auth":
            ctx = resolve_channel_context(channel=args.channel)
            ch_id, ch_title = authenticate_channel(
                ctx, args.secret, port=args.port, allow_shared_id=args.allow_shared_id
            )
            print(f"[OK] Bound '{ch_title}' ({ch_id}) -> {ctx.env_path}")
            return 0
        if args.command == "verify":
            ctx = resolve_channel_context(channel=args.channel)
            ch_id, ch_title = verify_channel_binding(ctx)
            print(f"[OK] channels/{ctx.slug}/.env verified -> '{ch_title}' ({ch_id})")
            return 0
        if args.command == "scan":
            print(format_archive_scan(args.dir))
            return 0
        if args.command == "memory":
            return _handle_memory_cmd(args)
        if args.command == "update":
            ctx = resolve_channel_context(channel=args.channel, project_dir=args.project)
            meta = load_project_metadata(args.project.resolve(), load_channel_config(ctx))
            thumb = args.thumbnail or (find_thumbnail(args.project.resolve()) if args.update_thumbnail else None)
            res = update_existing_video(
                ctx, args.video_id, args.title or meta.title, meta.description, meta.tags,
                category_id=args.category, thumbnail_path=thumb,
            )
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0
        return _dispatch_upload(args)
    except (FileExistsError, FileNotFoundError, PermissionError, RuntimeError, ValueError) as exc:
        print(f"\n[ABORTED] {exc}", file=sys.stderr)
        return 1
