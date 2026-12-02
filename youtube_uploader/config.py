"""Isolated per-channel configuration and path resolution for YouTube uploads.

Every channel lives under ``youtube_uploader/channels/<slug>/`` with its own
``channel_config.json`` and ``.env``. Credentials never fall back across
channels or parent directories.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

UPLOADER_DIR: Path = Path(__file__).resolve().parent
CHANNELS_DIR: Path = UPLOADER_DIR / "channels"
DEFAULT_CONFIG_PATH: Path = UPLOADER_DIR / "channel_config.default.json"
ENV_EXAMPLE_PATH: Path = UPLOADER_DIR / ".env.example"


@dataclass(frozen=True)
class ChannelContext:
    """Resolved workspace paths for one isolated YouTube channel."""

    slug: str
    root_dir: Path
    config_path: Path
    env_path: Path
    projects_dir: Path
    memory_path: Path


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge *override* into a deep copy of *base*."""
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def normalize_channel_slug(slug: str) -> str:
    """Normalize a channel slug into lowercase alphanumeric/hyphen format."""
    clean = re.sub(r"[^a-z0-9-]+", "-", (slug or "").strip().lower()).strip("-")
    if not clean or clean.startswith("_"):
        raise ValueError(
            f"Invalid channel slug: {slug!r} (use lowercase letters, numbers, hyphens)"
        )
    return clean


def list_channels(channels_dir: Path | None = None) -> list[str]:
    """Return sorted slugs of configured channels under *channels_dir*."""
    base = channels_dir or CHANNELS_DIR
    if not base.is_dir():
        return []
    return sorted(
        entry.name
        for entry in base.iterdir()
        if (
            entry.is_dir()
            and not entry.name.startswith((".", "_"))
            and (entry / "channel_config.json").is_file()
        )
    )


def infer_channel_slug_from_path(
    path: Path | None,
    channels_dir: Path | None = None,
) -> str | None:
    """Infer ``<slug>`` when *path* resides inside ``channels/<slug>/...``."""
    if path is None:
        return None
    base = channels_dir or CHANNELS_DIR
    try:
        rel = path.resolve().relative_to(base.resolve())
    except ValueError:
        return None
    if rel.parts and not rel.parts[0].startswith((".", "_")):
        return rel.parts[0]
    return None


def resolve_channel_context(
    channel: str | None = None,
    project_dir: Path | None = None,
    *,
    require_exists: bool = True,
    channels_dir: Path | None = None,
) -> ChannelContext:
    """Resolve an isolated per-channel workspace with strict mismatch guards.

    Aborts if *channel* and a channel-scoped *project_dir* disagree, or if
    multiple channels exist and none is specified. Auto-selects only when
    exactly one channel is configured.
    """
    base = channels_dir or CHANNELS_DIR
    inferred = infer_channel_slug_from_path(project_dir, channels_dir=base)
    explicit = normalize_channel_slug(channel) if channel else None

    if explicit and inferred and explicit != inferred:
        raise ValueError(
            f"CHANNEL MISMATCH ABORT: --channel '{explicit}' does not match "
            f"project path channel '{inferred}' ({project_dir}). "
            "Refusing to mix channel configs or YouTube OAuth tokens!"
        )

    slug = explicit or inferred
    if not slug:
        available = list_channels(base)
        if len(available) == 1:
            slug = available[0]
        elif not available:
            raise ValueError(
                "No YouTube channels configured yet. Create one with:\n"
                '  python upload_youtube.py init-channel --slug lofi-main --name "My Lofi Channel"'
            )
        else:
            raise ValueError(
                "Multiple channels exist; pass `--channel <slug>` explicitly. "
                f"Available channels: {available}"
            )

    root = base / slug
    if require_exists and not (root / "channel_config.json").is_file():
        available = list_channels(base)
        raise FileNotFoundError(
            f"Channel '{slug}' not found at {root}. Available channels: {available}. "
            f'Create it with: python upload_youtube.py init-channel --slug {slug} --name "<Name>"'
        )

    return ChannelContext(
        slug=slug,
        root_dir=root,
        config_path=root / "channel_config.json",
        env_path=root / ".env",
        projects_dir=root / "projects",
        memory_path=root / "memory.json",
    )


def load_channel_config(
    ctx: ChannelContext,
    default_config_path: Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Load default config merged with a channel's ``channel_config.json``."""
    base_cfg: dict[str, Any] = {}
    if default_config_path.is_file():
        base_cfg = json.loads(default_config_path.read_text(encoding="utf-8"))
    if not ctx.config_path.is_file():
        raise FileNotFoundError(f"Missing channel config: {ctx.config_path}")
    ch_cfg = json.loads(ctx.config_path.read_text(encoding="utf-8"))
    merged = _deep_merge(base_cfg, ch_cfg)
    merged["_channel_slug"] = ctx.slug
    merged["_channel_dir"] = str(ctx.root_dir)
    return merged


def load_strict_channel_env(ctx: ChannelContext) -> dict[str, str]:
    """Read ONLY ``channels/<slug>/.env`` with zero parent/cross-channel fallback."""
    env: dict[str, str] = {}
    if not ctx.env_path.is_file():
        return env
    for line in ctx.env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, val = stripped.split("=", 1)
        env[key.strip()] = val.strip().strip('"').strip("'")
    return env
