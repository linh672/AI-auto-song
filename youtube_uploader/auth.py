"""YouTube OAuth2 token refresh and mandatory startup Channel-ID safety guard."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request

from loguru import logger

from youtube_uploader.config import (
    ChannelContext,
    load_channel_config,
    load_strict_channel_env,
)

SCOPES: tuple[str, ...] = (
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/youtube",
)

OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
CHANNELS_API_URL = "https://www.googleapis.com/youtube/v3/channels?part=snippet&mine=true"


def get_access_token(client_id: str, client_secret: str, refresh_token: str) -> str:
    """Exchange a permanent OAuth2 refresh token for a fresh access token.

    Args:
        client_id: Google OAuth client ID.
        client_secret: Google OAuth client secret.
        refresh_token: Permanent YouTube OAuth refresh token.

    Returns:
        Short-lived Bearer access token string.

    Raises:
        RuntimeError: If Google rejects the token refresh request.
    """
    payload = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        OAUTH_TOKEN_URL,
        data=payload,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return str(data["access_token"])
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OAuth token refresh failed ({exc.code}): {body}") from exc


def get_channel_access_token(ctx: ChannelContext) -> str:
    """Load strictly isolated channel credentials and mint a fresh access token.

    Raises:
        RuntimeError: If required keys are missing in ``ctx.env_path``.
    """
    env = load_strict_channel_env(ctx)
    client_id = env.get("YOUTUBE_CLIENT_ID", "")
    client_secret = env.get("YOUTUBE_CLIENT_SECRET", "")
    refresh_token = env.get("YOUTUBE_REFRESH_TOKEN", "")
    if not (client_id and client_secret and refresh_token):
        raise RuntimeError(
            f"Missing credentials in strictly isolated {ctx.env_path}. "
            "Cross-channel and parent-directory .env fallback are disabled.\n"
            f'Run: python upload_youtube.py auth --channel {ctx.slug} --secret "<client_secret.json>"'
        )
    return get_access_token(client_id, client_secret, refresh_token)


def fetch_authenticated_channel(access_token: str) -> tuple[str, str]:
    """Query YouTube Data API v3 for the authenticated channel ID and title.

    Returns:
        Tuple of ``(channel_id, channel_title)``.

    Raises:
        RuntimeError: If the API call fails or no channel is linked.
    """
    req = urllib.request.Request(
        CHANNELS_API_URL,
        headers={"Authorization": f"Bearer {access_token}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Failed to query authenticated YouTube channel ({exc.code}): {body}"
        ) from exc

    items = data.get("items") or []
    if not items:
        raise RuntimeError("OAuth token is not linked to any YouTube channel.")
    ch_id = str(items[0]["id"])
    ch_title = str((items[0].get("snippet") or {}).get("title") or "Unknown")
    return ch_id, ch_title


def load_expected_channel_id(ctx: ChannelContext) -> str:
    """Return the locked ``youtube_channel_id`` from ``ctx.config_path``."""
    cfg = load_channel_config(ctx)
    return str(cfg.get("youtube_channel_id") or "").strip()


def assert_channel_id_match(
    ctx: ChannelContext,
    authenticated_channel_id: str,
    authenticated_title: str,
    expected_channel_id: str,
) -> None:
    """Abort immediately if the OAuth token belongs to the wrong YouTube channel.

    Raises:
        PermissionError: When ``expected_channel_id`` is empty or mismatched.
    """
    if not expected_channel_id:
        raise PermissionError(
            f"UPLOAD BLOCKED: `youtube_channel_id` is empty in {ctx.config_path}!\n"
            f'Run: python upload_youtube.py auth --channel {ctx.slug} --secret "<client_secret.json>"'
        )
    if authenticated_channel_id != expected_channel_id:
        raise PermissionError(
            f"UPLOAD ABORTED -- CHANNEL ID MISMATCH FOR `channels/{ctx.slug}/`!\n"
            f"  Authenticated OAuth Channel: {authenticated_channel_id} ('{authenticated_title}')\n"
            f"  Expected Channel Config ID:  {expected_channel_id}\n"
            "Refusing to upload to the wrong YouTube channel!"
        )
    logger.info(
        "[CHANNEL GUARD PASS | {}] Verified target channel: {} ({})",
        ctx.slug,
        authenticated_title,
        authenticated_channel_id,
    )


def verify_channel_binding(ctx: ChannelContext) -> tuple[str, str]:
    """Refresh the channel token and verify it matches ``youtube_channel_id``."""
    expected = load_expected_channel_id(ctx)
    token = get_channel_access_token(ctx)
    auth_id, auth_title = fetch_authenticated_channel(token)
    assert_channel_id_match(ctx, auth_id, auth_title, expected)
    return auth_id, auth_title
