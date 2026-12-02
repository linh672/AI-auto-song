"""High-level orchestration for channel-guarded YouTube uploads and updates."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from loguru import logger

from youtube_uploader.api import insert_playlist_item, set_video_thumbnail, update_video_snippet
from youtube_uploader.auth import (
    assert_channel_id_match,
    fetch_authenticated_channel,
    get_channel_access_token,
    load_expected_channel_id,
)
from youtube_uploader.config import ChannelContext, load_channel_config
from youtube_uploader.sanitize import sanitize_description, sanitize_tags, sanitize_title
from youtube_uploader.session import clear_session
from youtube_uploader.thumbnail import prepare_thumbnail_bytes
from youtube_uploader.transfer import (
    acquire_resumable_session,
    aligned_chunk_bytes,
    stream_chunks_with_recovery,
)


def _build_snippet(
    title: str, description: str, tags: list[str], category_id: str, language: str = ""
) -> dict[str, Any]:
    """Build a sanitized YouTube video snippet payload."""
    snippet: dict[str, Any] = {
        "title": sanitize_title(title),
        "description": sanitize_description(description),
        "tags": sanitize_tags(tags),
        "categoryId": str(category_id),
    }
    if language:
        snippet["defaultLanguage"] = language
        snippet["defaultAudioLanguage"] = language
    return snippet


def _build_status(
    yt_cfg: dict[str, Any], privacy: str, publish_at: str | None
) -> tuple[dict[str, Any], bool]:
    """Build YouTube ``status`` object with monetization-eligible defaults."""
    default_earning = bool(yt_cfg.get("default_earning", True))
    status_obj: dict[str, Any] = {
        "privacyStatus": privacy,
        "selfDeclaredMadeForKids": False if default_earning else bool(yt_cfg.get("made_for_kids", False)),
        "license": str(yt_cfg.get("license") or "youtube"),
        "embeddable": bool(yt_cfg.get("embeddable", True)),
        "publicStatsViewable": bool(yt_cfg.get("public_stats_viewable", True)),
    }
    if publish_at:
        status_obj["publishAt"] = publish_at
    return status_obj, default_earning


def _run_post_upload_hooks(
    ctx: ChannelContext, video_id: str, thumbnail_path: Path | None, playlist_id: str, fallback_token: str,
) -> tuple[bool | None, str | None, bool | None]:
    """Upload custom thumbnail and add to playlist with a freshly refreshed token."""
    has_thumb = bool(thumbnail_path and thumbnail_path.is_file())
    if not has_thumb and not playlist_id:
        return None, None, None
    post_token = get_channel_access_token(ctx) or fallback_token
    thumb_ok, thumb_err, playlist_ok = None, None, None
    if has_thumb and thumbnail_path is not None:
        try:
            img_bytes, mime = prepare_thumbnail_bytes(thumbnail_path)
            set_video_thumbnail(post_token, video_id, img_bytes, mime)
            thumb_ok = True
            logger.info("[YouTube | {}] Custom thumbnail uploaded ({}).", ctx.slug, thumbnail_path.name)
        except Exception as exc:
            thumb_ok, thumb_err = False, str(exc)
            logger.warning("[YouTube | {}] Thumbnail upload failed (video kept): {}", ctx.slug, exc)
    if playlist_id:
        try:
            insert_playlist_item(post_token, playlist_id, video_id)
            playlist_ok = True
            logger.info("[YouTube | {}] Added {} to playlist {}.", ctx.slug, video_id, playlist_id)
        except Exception as exc:
            playlist_ok = False
            logger.warning("[YouTube | {}] Playlist insert failed (video kept): {}", ctx.slug, exc)
    return thumb_ok, thumb_err, playlist_ok


def _format_dry_run(
    ctx: ChannelContext, expected_id: str, snippet: dict[str, Any], video_file: Path,
    thumbnail_path: Path | None, privacy: str, publish_at: str | None, default_earning: bool,
) -> dict[str, Any]:
    """Print dry-run upload summary and return simulated response payload."""
    size_mb = video_file.stat().st_size / 1_048_576
    thumb_name = thumbnail_path.name if thumbnail_path else "None"
    earn_label = "ON (API monetization-ready; confirm Earn in Studio)" if default_earning else "OFF"
    print(f"\n[DRY RUN] Channel `{ctx.slug}` ({ctx.config_path}):")
    print(f"  Expected Channel ID: {expected_id or '(UNCONFIGURED -- live upload will block!)'}")
    print(f"  Title ({len(snippet['title'])}/100):  {snippet['title']}")
    print(f"  Category / Privacy:  {snippet['categoryId']} | {privacy} | {publish_at or 'Immediate'}")
    print(f"  Earning Defaults:    {earn_label}")
    print(f"  Description / Tags:  {len(snippet['description'])}/5000 chars | {len(snippet['tags'])} tags")
    print(f"  Video / Thumbnail:   {video_file.name} ({size_mb:.1f} MB) | {thumb_name}")
    return {
        "success": True, "dryRun": True, "channelSlug": ctx.slug, "videoId": f"DRY_RUN_{ctx.slug.upper()}",
        "url": f"https://youtube.com/watch?v=DRY_RUN_{ctx.slug.upper()}", "title": snippet["title"],
        "descriptionChars": len(snippet["description"]), "tagCount": len(snippet["tags"]),
        "privacyStatus": privacy, "publishAt": publish_at, "defaultEarning": default_earning,
    }


def upload_to_youtube(
    ctx: ChannelContext, video_path: Path, title: str, description: str = "", tags: list[str] | None = None,
    *, thumbnail_path: Path | None = None, privacy_status: str | None = None, publish_at: str | None = None,
    category_id: str | None = None, playlist_id: str | None = None, chunk_size_mb: int | None = None,
    max_retries: int | None = None, session_path: Path | None = None, dry_run: bool = False,
    simulated_auth_channel_id: str | None = None,
) -> dict[str, Any]:
    """Upload a video to an isolated YouTube channel with hard Channel-ID guard."""
    cfg = load_channel_config(ctx)
    yt_cfg, up_cfg = cfg.get("youtube") or {}, cfg.get("upload") or {}
    expected_id = load_expected_channel_id(ctx)
    video_file = video_path.resolve()
    if not video_file.is_file():
        raise FileNotFoundError(f"Video file not found: {video_file}")

    cat_id = str(category_id or yt_cfg.get("category_id") or "10")
    effective_privacy = "private" if publish_at else (privacy_status or yt_cfg.get("default_privacy") or "private")
    effective_playlist = (playlist_id if playlist_id is not None else str(yt_cfg.get("playlist_id") or "")).strip()
    snippet = _build_snippet(title, description, tags or [], cat_id, str(yt_cfg.get("default_language") or ""))
    status_obj, default_earning = _build_status(yt_cfg, effective_privacy, publish_at)
    if simulated_auth_channel_id is not None:
        assert_channel_id_match(ctx, simulated_auth_channel_id, "Simulated Channel", expected_id)
    if dry_run:
        return _format_dry_run(
            ctx, expected_id, snippet, video_file, thumbnail_path, effective_privacy, publish_at, default_earning
        )

    access_token = get_channel_access_token(ctx)
    auth_id, auth_title = fetch_authenticated_channel(access_token)
    assert_channel_id_match(ctx, auth_id, auth_title, expected_id)

    upload_url, start_offset, done_id = acquire_resumable_session(
        access_token, ctx, video_file, {"snippet": snippet, "status": status_obj}, session_path
    )
    chunk_bytes = aligned_chunk_bytes(chunk_size_mb or int(up_cfg.get("chunk_size_mb", 32)))
    retries = max(1, int(max_retries or up_cfg.get("max_retries", 5)))
    if done_id:
        video_id = done_id
    else:
        print(
            f"[YouTube | {ctx.slug}] Uploading {video_file.stat().st_size / 1_048_576:.1f} MB "
            f"to '{auth_title}' ({chunk_bytes // 1_048_576} MB chunks)..."
        )
        video_id = stream_chunks_with_recovery(upload_url, video_file, start_offset, chunk_bytes, retries)
    clear_session(session_path)
    thumb_ok, thumb_err, playlist_ok = _run_post_upload_hooks(
        ctx, video_id, thumbnail_path, effective_playlist, access_token
    )
    studio_monetize_url = f"https://studio.youtube.com/video/{video_id}/monetization/ads"
    if default_earning:
        print(f"[Earning | {ctx.slug}] API monetization-ready flags set. Confirm Earn in Studio: {studio_monetize_url}")
    return {
        "success": True, "channelSlug": ctx.slug, "videoId": video_id,
        "channelId": auth_id, "channelTitle": auth_title,
        "url": f"https://youtube.com/watch?v={video_id}", "title": snippet["title"],
        "privacyStatus": effective_privacy, "publishAt": publish_at,
        "defaultEarning": default_earning, "studioMonetizationUrl": studio_monetize_url,
        "thumbnailUploaded": thumb_ok, "thumbnailError": thumb_err, "playlistAdded": playlist_ok,
    }


def update_existing_video(
    ctx: ChannelContext, video_id: str, title: str, description: str, tags: list[str],
    *, category_id: str | None = None, thumbnail_path: Path | None = None,
) -> dict[str, Any]:
    """Patch title/description/tags (and optional thumbnail) of an uploaded video."""
    yt_cfg = (load_channel_config(ctx)).get("youtube") or {}
    access_token = get_channel_access_token(ctx)
    auth_id, auth_title = fetch_authenticated_channel(access_token)
    assert_channel_id_match(ctx, auth_id, auth_title, load_expected_channel_id(ctx))
    snippet = _build_snippet(
        title, description, tags, str(category_id or yt_cfg.get("category_id") or "10"),
        str(yt_cfg.get("default_language") or ""),
    )
    data = update_video_snippet(access_token, video_id, snippet)
    thumb_updated = False
    if thumbnail_path and thumbnail_path.is_file():
        img_bytes, mime = prepare_thumbnail_bytes(thumbnail_path)
        set_video_thumbnail(access_token, video_id, img_bytes, mime)
        thumb_updated = True
    logger.info("[YouTube | {}] Updated https://youtube.com/watch?v={}", ctx.slug, video_id)
    return {
        "success": True, "videoId": data.get("id", video_id), "title": snippet["title"],
        "descriptionChars": len(snippet["description"]), "tagCount": len(snippet["tags"]),
        "thumbnailUpdated": thumb_updated,
    }
