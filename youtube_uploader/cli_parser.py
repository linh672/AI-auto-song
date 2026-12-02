"""CLI argument parser definitions and archive-scan table formatting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from youtube_uploader.config import DEFAULT_CONFIG_PATH
from youtube_uploader.discovery import scan_archive_batches
from youtube_uploader.session import read_upload_receipt

SUBCOMMANDS = frozenset({"channels", "init-channel", "auth", "verify", "scan", "memory", "upload", "update"})


def default_archive_dir() -> Path:
    """Read default archive_dir from ``channel_config.default.json``."""
    if DEFAULT_CONFIG_PATH.is_file():
        cfg = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        raw = str((cfg.get("upload") or {}).get("archive_dir") or r"D:\Archive1")
        return Path(raw)
    return Path(r"D:\Archive1")


def format_archive_scan(archive_dir: Path) -> str:
    """Format an upload-readiness table for all batches under *archive_dir*."""
    batches = scan_archive_batches(archive_dir)
    if not batches:
        return f"No batch folders found in: {archive_dir}"
    lines = [
        f"\nArchive scan: {archive_dir} ({len(batches)} folder(s))",
        f"{'STATUS':10s} | {'SIZE GB':7s} | {'THUMB':5s} | {'META':4s} | FOLDER / URL",
        "-" * 100,
    ]
    for item in batches:
        gb = (item.video_path.stat().st_size / (1024**3)) if item.video_path else 0.0
        thumb = "YES" if item.thumbnail_path else "NO"
        meta = "YES" if item.metadata_path else "NO"
        extra = ""
        if item.status == "UPLOADED":
            receipt = read_upload_receipt(item.receipt_path) or {}
            extra = f" -> {receipt.get('url', '')}"
        lines.append(f"{item.status:10s} | {gb:7.2f} | {thumb:5s} | {meta:4s} | {item.project_dir.name}{extra}")
    return "\n".join(lines) + "\n"


def _add_upload_args(parser: argparse.ArgumentParser) -> None:
    """Register upload/legacy flags shared by ``upload`` and legacy invocation."""
    parser.add_argument("--channel", "-c", type=str, default=None, help="Target channel slug")
    parser.add_argument("--batch", "--project", dest="project", type=Path, default=None, help="Single batch/project folder")
    parser.add_argument("--batch-dir", type=Path, default=None, help="Archive folder containing batch subfolders")
    parser.add_argument("--all", action="store_true", help="Upload all pending batches from default archive dir")
    parser.add_argument("--limit", type=int, default=None, help="Max batches to upload in queue mode")
    parser.add_argument("--video", "-v", type=Path, default=None, help="Direct MP4 path")
    parser.add_argument("--thumbnail", "-t", type=Path, default=None, help="Custom thumbnail path")
    parser.add_argument("--title", type=str, default=None, help="Title override")
    parser.add_argument("--description", type=str, default=None, help="Description override (for --video)")
    parser.add_argument("--tags", type=str, default=None, help="Comma-separated tags override")
    parser.add_argument("--privacy", "-p", default=None, choices=["private", "unlisted", "public"])
    parser.add_argument("--schedule", "-s", default=None, help="Override publish time (ISO-8601 UTC or +30m/+2h/+1d)")
    parser.add_argument("--no-auto-schedule", action="store_true", help="Disable automatic daily 12:00 PM memory scheduling")
    parser.add_argument("--no-recycle", action="store_true", help="Keep batch folder in archive instead of moving to Recycle Bin")
    parser.add_argument("--stagger-hours", type=float, default=0.0, help="Hours between queued batch publish times (with --schedule)")
    parser.add_argument("--category", default=None, help="YouTube categoryId override (default: 10 Music)")
    parser.add_argument("--playlist", default=None, help="Optional YouTube playlistId")
    parser.add_argument("--chunk-mb", type=int, default=None, help="Resumable upload chunk size in MB (default: 32)")
    parser.add_argument("--dry-run", "-d", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-upload even if upload_receipt.json exists")
    parser.add_argument("--verify", action="store_true", help="Verify channel OAuth token and channel_id match")
    parser.add_argument("--update-video-id", type=str, default=None, help="Patch metadata of an uploaded videoId")
    parser.add_argument("--test-channel-guard", type=str, default=None, help="Simulate channel_id for mismatch abort")


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser with all subcommands."""
    parser = argparse.ArgumentParser(description="ACE-Step Isolated Multi-Channel YouTube Uploader")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("channels", help="List configured YouTube channels")

    p_init = sub.add_parser("init-channel", help="Create an isolated channel folder")
    p_init.add_argument("--slug", required=True, help="Lowercase channel slug (e.g. lofi-girl)")
    p_init.add_argument("--name", required=True, help="Human-readable channel name")
    p_init.add_argument("--niche", default="Lofi Hip Hop & Relaxing Instrumental Music")
    p_init.add_argument("--category", default="10")
    p_init.add_argument("--privacy", default="private", choices=["private", "unlisted", "public"])
    p_init.add_argument("--archive-dir", default=str(default_archive_dir()))

    p_auth = sub.add_parser("auth", help="Authenticate a channel via browser OAuth2 & lock channel_id")
    p_auth.add_argument("--channel", "-c", required=True, help="Target channel slug")
    p_auth.add_argument("--secret", "-s", required=True, type=Path, help="Path to Google client_secret*.json")
    p_auth.add_argument("--port", "-p", type=int, default=0)
    p_auth.add_argument("--allow-shared-id", action="store_true")

    p_verify = sub.add_parser("verify", help="Verify channel OAuth credentials and Channel-ID guard")
    p_verify.add_argument("--channel", "-c", default=None)

    p_scan = sub.add_parser("scan", help="Scan archive folder for pending/uploaded ACE-Step batches")
    p_scan.add_argument("--dir", "-d", type=Path, default=default_archive_dir())

    p_mem = sub.add_parser("memory", help="Inspect or update per-channel daily schedule memory")
    p_mem.add_argument("--channel", "-c", default=None, help="Target channel slug")
    p_mem.add_argument("--set-latest", type=str, default=None, help="Set latest scheduled date (YYYY-MM-DD or DD/MM/YYYY)")
    p_mem.add_argument("--hour", type=int, default=None, help="Daily publish hour 0-23 (default: 12)")
    p_mem.add_argument("--minute", type=int, default=None, help="Daily publish minute 0-59 (default: 0)")
    p_mem.add_argument("--timezone", type=str, default=None, help="Schedule timezone ('local', 'UTC', '+01:00', or IANA)")

    p_up = sub.add_parser("upload", help="Upload single batch, video file, or archive queue")
    _add_upload_args(p_up)

    p_upd = sub.add_parser("update", help="Update title/description/tags of an already-uploaded video")
    p_upd.add_argument("--channel", "-c", default=None)
    p_upd.add_argument("--video-id", required=True)
    p_upd.add_argument("--batch", "--project", dest="project", required=True, type=Path)
    p_upd.add_argument("--title", default=None)
    p_upd.add_argument("--thumbnail", "-t", type=Path, default=None)
    p_upd.add_argument("--update-thumbnail", action="store_true")
    p_upd.add_argument("--category", default=None)
    return parser
