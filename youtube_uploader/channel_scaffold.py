"""Channel folder scaffolding and dashboard formatting."""

from __future__ import annotations

import json
from pathlib import Path

from youtube_uploader.config import (
    CHANNELS_DIR,
    ENV_EXAMPLE_PATH,
    ChannelContext,
    list_channels,
    load_channel_config,
    normalize_channel_slug,
    resolve_channel_context,
)


def scaffold_channel(
    slug: str,
    name: str,
    *,
    niche: str = "Lofi Hip Hop & Relaxing Instrumental Music",
    category_id: str = "10",
    default_privacy: str = "private",
    archive_dir: str = r"D:\Archive1",
    channels_dir: Path | None = None,
) -> ChannelContext:
    """Create an isolated channel folder with config and ``.env.example``.

    Args:
        slug: Channel folder slug (normalized automatically).
        name: Human-readable channel name.
        niche: Channel niche description.
        category_id: YouTube category ID (default ``"10"`` for Music).
        default_privacy: Default privacy (``private``, ``unlisted``, ``public``).
        archive_dir: Default batch archive directory.
        channels_dir: Base directory containing channel folders.

    Returns:
        The created :class:`ChannelContext`.

    Raises:
        FileExistsError: If the channel folder already exists.
    """
    base = channels_dir or CHANNELS_DIR
    clean_slug = normalize_channel_slug(slug)
    root = base / clean_slug
    if (root / "channel_config.json").is_file():
        raise FileExistsError(f"Channel '{clean_slug}' already exists at {root}")

    (root / "projects").mkdir(parents=True, exist_ok=True)
    cfg = {
        "schema": "acestep-youtube-channel-override-v1",
        "channel_slug": clean_slug,
        "channel_name": name,
        "niche": niche,
        "youtube_channel_id": "",
        "youtube": {
            "default_privacy": default_privacy,
            "category_id": str(category_id),
        },
        "upload": {"archive_dir": archive_dir},
    }
    (root / "channel_config.json").write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    template = (
        ENV_EXAMPLE_PATH.read_text(encoding="utf-8")
        if ENV_EXAMPLE_PATH.is_file()
        else "YOUTUBE_CLIENT_ID=\nYOUTUBE_CLIENT_SECRET=\nYOUTUBE_REFRESH_TOKEN=\n"
    )
    (root / ".env.example").write_text(
        template.replace("<slug>", clean_slug),
        encoding="utf-8",
    )
    return resolve_channel_context(channel=clean_slug, channels_dir=base)


def format_channels_dashboard(channels_dir: Path | None = None) -> str:
    """Return a formatted multi-channel status table."""
    base = channels_dir or CHANNELS_DIR
    slugs = list_channels(base)
    if not slugs:
        return (
            "No channels configured yet. Create one with:\n"
            '  python upload_youtube.py init-channel --slug lofi-main --name "My Lofi Channel"'
        )
    lines = [
        f"\n{'SLUG':20s} | {'OAUTH':7s} | {'CAT':3s} | {'CHANNEL ID':26s} | NAME",
        "-" * 88,
    ]
    for slug in slugs:
        ctx = resolve_channel_context(channel=slug, channels_dir=base)
        cfg = load_channel_config(ctx)
        oauth = "BOUND" if ctx.env_path.is_file() else "MISSING"
        cat = str((cfg.get("youtube") or {}).get("category_id") or "10")
        cid = str(cfg.get("youtube_channel_id") or "(unbound)")[:26]
        name = str(cfg.get("channel_name") or "-")
        lines.append(f"{slug:20s} | {oauth:7s} | {cat:3s} | {cid:26s} | {name}")
    return "\n".join(lines) + "\n"
