"""Chunked resumable video transfer engine with server-offset recovery."""

from __future__ import annotations

import time
import urllib.error
from pathlib import Path
from typing import Any

from loguru import logger

from youtube_uploader.api import init_resumable_upload, probe_upload_offset, put_video_chunk
from youtube_uploader.config import ChannelContext
from youtube_uploader.session import (
    build_session,
    clear_session,
    load_matching_session,
    save_session,
)

_RETRYABLE_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
_ALIGN_BYTES = 256 * 1024  # YouTube resumable upload granularity (256 KiB)


def format_eta(seconds: float) -> str:
    """Format remaining seconds into compact H:MM:SS or MM:SS."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hours}h{mins:02d}m{secs:02d}s" if hours else f"{mins}m{secs:02d}s"


def aligned_chunk_bytes(chunk_size_mb: int) -> int:
    """Return a positive 256 KiB-aligned chunk size in bytes."""
    raw = max(1, int(chunk_size_mb)) * 1024 * 1024
    return (raw // _ALIGN_BYTES) * _ALIGN_BYTES


def acquire_resumable_session(
    access_token: str,
    ctx: ChannelContext,
    video_file: Path,
    metadata_payload: dict[str, Any],
    session_path: Path | None,
) -> tuple[str, int, str | None]:
    """Resume a matching persisted upload session or initiate a fresh one.

    Returns:
        Tuple of ``(upload_url, start_offset, already_completed_video_id)``.
    """
    video_size = video_file.stat().st_size
    if session_path is not None:
        existing = load_matching_session(session_path, video_file, ctx.slug)
        if existing:
            state, value = probe_upload_offset(existing.upload_url, video_size)
            if state == "complete" and isinstance(value, str) and value:
                logger.info("[RESUMED COMPLETE] Video already finished: {}", value)
                return existing.upload_url, video_size, value
            if state == "incomplete" and isinstance(value, int):
                logger.info(
                    "[RESUMING | {}] Continuing from {:.1f} / {:.1f} MB",
                    ctx.slug,
                    value / 1_048_576,
                    video_size / 1_048_576,
                )
                return existing.upload_url, value, None
            logger.warning("Previous resumable upload session expired; starting fresh.")
            clear_session(session_path)

    upload_url = init_resumable_upload(access_token, metadata_payload, video_size)
    if session_path is not None:
        save_session(session_path, build_session(upload_url, ctx.slug, video_file))
    return upload_url, 0, None


def stream_chunks_with_recovery(
    upload_url: str,
    video_file: Path,
    start_offset: int,
    chunk_bytes: int,
    max_retries: int,
) -> str:
    """Upload *video_file* in aligned chunks with server-offset recovery on retries."""
    video_size = video_file.stat().st_size
    offset = start_offset
    started_at = time.monotonic()
    bytes_sent = 0
    video_id: str | None = None

    with video_file.open("rb") as handle:
        while offset < video_size:
            handle.seek(offset)
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            chunk_done = False
            last_exc: Exception | None = None
            for attempt in range(1, max_retries + 1):
                try:
                    state, value = put_video_chunk(upload_url, chunk, offset, video_size)
                    if state == "complete":
                        bytes_sent += max(0, video_size - offset)
                        video_id = str(value)
                        offset = video_size
                    else:
                        next_off = int(value)
                        bytes_sent += max(0, next_off - offset)
                        offset = next_off
                    chunk_done = True
                    break
                except urllib.error.HTTPError as exc:
                    last_exc = exc
                    if exc.code not in _RETRYABLE_HTTP_CODES or attempt >= max_retries:
                        body = exc.read().decode("utf-8", errors="replace")
                        raise RuntimeError(
                            f"Chunk upload failed ({exc.code} at offset {offset}): {body}"
                        ) from exc
                except Exception as exc:
                    last_exc = exc
                    if attempt >= max_retries:
                        raise

                backoff = min(60, 3 * (2 ** (attempt - 1)))
                logger.warning("Chunk error at offset {} ({}); probing in {}s...", offset, last_exc, backoff)
                time.sleep(backoff)
                p_state, p_val = probe_upload_offset(upload_url, video_size)
                if p_state == "complete" and isinstance(p_val, str) and p_val:
                    return p_val
                if p_state == "incomplete" and isinstance(p_val, int):
                    offset = p_val
                    handle.seek(offset)
                    chunk = handle.read(chunk_bytes)
                    if not chunk:
                        break
                elif p_state == "expired":
                    raise RuntimeError("Upload session expired mid-transfer; re-run to restart.")

            if not chunk_done:
                raise RuntimeError(f"Chunk upload aborted at offset {offset}: {last_exc}")

            elapsed = max(0.001, time.monotonic() - started_at)
            mb_per_s = (bytes_sent / 1_048_576) / elapsed
            eta = (video_size - offset) / (mb_per_s * 1_048_576) if mb_per_s > 0.01 else 0.0
            pct = (offset / video_size) * 100.0
            print(
                f"  [Upload] {pct:5.1f}% ({offset / 1_048_576:.1f} / {video_size / 1_048_576:.1f} MB) "
                f"| {mb_per_s:.2f} MB/s | ETA {format_eta(eta)}",
                flush=True,
            )

    if not video_id:
        raise RuntimeError("Upload finished without returning a videoId.")
    return video_id
