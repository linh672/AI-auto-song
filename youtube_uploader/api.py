"""Low-level YouTube Data API v3 HTTP operations using Python stdlib."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any

VIDEOS_UPLOAD_URL = (
    "https://www.googleapis.com/upload/youtube/v3/videos"
    "?uploadType=resumable&part=snippet,status"
)
VIDEOS_UPDATE_URL = "https://www.googleapis.com/youtube/v3/videos?part=snippet"
THUMBNAIL_SET_URL = "https://www.googleapis.com/upload/youtube/v3/thumbnails/set?videoId="
PLAYLIST_ITEMS_URL = "https://www.googleapis.com/youtube/v3/playlistItems?part=snippet"
_RANGE_END_RE = re.compile(r"bytes=\d+-(\d+)")


class _NoRedirect308Handler(urllib.request.HTTPRedirectHandler):
    """Prevent urllib from treating YouTube's ``308 Resume Incomplete`` as a redirect."""

    def http_error_308(self, req: Any, fp: Any, code: int, msg: str, headers: Any) -> Any:
        raise urllib.error.HTTPError(req.full_url, code, msg, headers, fp)


_OPENER = urllib.request.build_opener(_NoRedirect308Handler)


def parse_committed_offset(range_header: str | None) -> int | None:
    """Parse ``Range: bytes=0-<end>`` into the next byte offset (``end + 1``)."""
    if not range_header:
        return None
    match = _RANGE_END_RE.search(range_header)
    return int(match.group(1)) + 1 if match else None


def _request_json(
    url: str,
    *,
    method: str,
    headers: dict[str, str],
    data: bytes,
    action: str,
    timeout: int = 30,
) -> dict[str, Any]:
    """Execute an HTTP request and parse its JSON body, raising RuntimeError on failure."""
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return json.loads(body) if body else {"success": True}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{action} failed ({exc.code}): {body}") from exc


def init_resumable_upload(
    access_token: str,
    metadata_payload: dict[str, Any],
    video_size: int,
    *,
    content_type: str = "video/mp4",
    timeout: int = 30,
) -> str:
    """Start a YouTube resumable upload session and return its ``Location`` URI."""
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json; charset=UTF-8",
        "X-Upload-Content-Length": str(video_size),
        "X-Upload-Content-Type": content_type,
    }
    req = urllib.request.Request(
        VIDEOS_UPLOAD_URL, data=json.dumps(metadata_payload).encode("utf-8"), headers=headers, method="POST"
    )
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            upload_url = resp.headers.get("Location")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"Resumable upload init failed ({exc.code}): {exc.read().decode('utf-8', errors='replace')}"
        ) from exc
    if not upload_url:
        raise RuntimeError("YouTube did not return a resumable upload Location URL.")
    return str(upload_url)


def probe_upload_offset(
    upload_url: str, video_size: int, *, timeout: int = 30
) -> tuple[str, int | str]:
    """Query YouTube for the exact byte offset committed for *upload_url*."""
    req = urllib.request.Request(
        upload_url,
        data=b"",
        headers={"Content-Length": "0", "Content-Range": f"bytes */{video_size}"},
        method="PUT",
    )
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return "complete", str((json.loads(body) if body else {}).get("id") or "")
    except urllib.error.HTTPError as exc:
        if exc.code == 308:
            next_off = parse_committed_offset(exc.headers.get("Range"))
            return "incomplete", next_off if next_off is not None else 0
        if exc.code in (404, 410):
            return "expired", 0
        raise RuntimeError(
            f"Upload offset probe failed ({exc.code}): {exc.read().decode('utf-8', errors='replace')}"
        ) from exc


def put_video_chunk(
    upload_url: str,
    chunk: bytes,
    offset: int,
    video_size: int,
    *,
    content_type: str = "video/mp4",
    timeout: int = 240,
) -> tuple[str, int | str]:
    """Upload one chunk at ``bytes offset..end/video_size``."""
    end = offset + len(chunk) - 1
    req = urllib.request.Request(
        upload_url,
        data=chunk,
        headers={
            "Content-Type": content_type,
            "Content-Length": str(len(chunk)),
            "Content-Range": f"bytes {offset}-{end}/{video_size}",
        },
        method="PUT",
    )
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return "complete", str((json.loads(body) if body else {}).get("id") or "")
    except urllib.error.HTTPError as exc:
        if exc.code == 308:
            committed = parse_committed_offset(exc.headers.get("Range"))
            return "incomplete", committed if committed is not None else (end + 1)
        raise


def set_video_thumbnail(
    access_token: str, video_id: str, image_bytes: bytes, mime_type: str, *, timeout: int = 45
) -> dict[str, Any]:
    """Upload a custom thumbnail image for *video_id*."""
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": mime_type,
        "Content-Length": str(len(image_bytes)),
    }
    return _request_json(
        f"{THUMBNAIL_SET_URL}{video_id}",
        method="POST", data=image_bytes, headers=headers, action="thumbnails.set", timeout=timeout,
    )


def update_video_snippet(
    access_token: str, video_id: str, snippet: dict[str, Any], *, timeout: int = 30
) -> dict[str, Any]:
    """Patch snippet metadata (title, description, tags, categoryId) of *video_id*."""
    headers = {"Authorization": f"Bearer {access_token}", "Content-Type": "application/json; charset=UTF-8"}
    return _request_json(
        VIDEOS_UPDATE_URL,
        method="PUT",
        data=json.dumps({"id": video_id, "snippet": snippet}).encode("utf-8"),
        headers=headers,
        action="videos.update",
        timeout=timeout,
    )


def insert_playlist_item(
    access_token: str, playlist_id: str, video_id: str, *, timeout: int = 30
) -> dict[str, Any]:
    """Insert an uploaded *video_id* into *playlist_id*."""
    payload = {
        "snippet": {
            "playlistId": playlist_id,
            "resourceId": {"kind": "youtube#video", "videoId": video_id},
        }
    }
    headers = {"Authorization": f"Bearer {access_token}", "Content-Type": "application/json; charset=UTF-8"}
    return _request_json(
        PLAYLIST_ITEMS_URL,
        method="POST", data=json.dumps(payload).encode("utf-8"), headers=headers,
        action="playlistItems.insert", timeout=timeout,
    )
