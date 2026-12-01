"""Pure-stdlib PKCE OAuth2 loopback login and per-channel credential binding."""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from youtube_uploader.auth import (
    OAUTH_TOKEN_URL,
    SCOPES,
    fetch_authenticated_channel,
    load_expected_channel_id,
)
from youtube_uploader.config import (
    CHANNELS_DIR,
    ChannelContext,
    list_channels,
    resolve_channel_context,
)

OAUTH_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"


def _update_env_file(env_path: Path, updates: dict[str, str]) -> None:
    """Update or append key=value entries in *env_path* preserving comments."""
    lines: list[str] = []
    seen: set[str] = set()
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                key = stripped.split("=", 1)[0].strip()
                if key in updates:
                    lines.append(f"{key}={updates[key]}")
                    seen.add(key)
                    continue
            lines.append(line)
    for key, val in updates.items():
        if key not in seen:
            lines.append(f"{key}={val}")
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _exchange_auth_code(
    client_id: str,
    client_secret: str,
    code: str,
    redirect_uri: str,
    code_verifier: str,
) -> dict[str, Any]:
    """Exchange an OAuth2 authorization code for access and refresh tokens."""
    payload = urllib.parse.urlencode({
        "client_id": client_id,
        "client_secret": client_secret,
        "code": code,
        "redirect_uri": redirect_uri,
        "code_verifier": code_verifier,
        "grant_type": "authorization_code",
    }).encode("utf-8")
    req = urllib.request.Request(
        OAUTH_TOKEN_URL,
        data=payload,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OAuth code exchange failed ({exc.code}): {body}") from exc


def _run_loopback_oauth(client_id: str, client_secret: str, port: int = 0) -> dict[str, Any]:
    """Run local loopback OAuth2 browser consent flow with PKCE S256."""
    state = secrets.token_urlsafe(24)
    code_verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    code_challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    callback: dict[str, str] = {}

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            params = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            callback["code"] = (params.get("code") or [""])[0]
            callback["state"] = (params.get("state") or [""])[0]
            callback["error"] = (params.get("error") or [""])[0]
            ok = bool(callback["code"]) and callback["state"] == state
            html = (
                "<html><body><h2>YouTube OAuth complete.</h2><p>Close this tab.</p></body></html>"
                if ok
                else "<html><body><h2>OAuth authorization failed.</h2></body></html>"
            )
            self.send_response(200 if ok else 400)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html.encode("utf-8"))

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", port), _Handler)
    try:
        redirect_uri = f"http://127.0.0.1:{server.server_address[1]}/"
        auth_url = OAUTH_AUTH_URL + "?" + urllib.parse.urlencode({
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": " ".join(SCOPES),
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        })
        print(f"\nOpening browser for YouTube OAuth2 login...\nURL:\n  {auth_url}\n")
        webbrowser.open(auth_url)
        server.handle_request()
    finally:
        server.server_close()

    if callback.get("error"):
        raise RuntimeError(f"OAuth authorization rejected: {callback['error']}")
    if callback.get("state") != state or not callback.get("code"):
        raise RuntimeError("Invalid OAuth callback (state mismatch or missing code).")
    return _exchange_auth_code(client_id, client_secret, callback["code"], redirect_uri, code_verifier)


def authenticate_channel(
    ctx: ChannelContext,
    secret_path: Path,
    *,
    port: int = 0,
    allow_shared_id: bool = False,
    channels_dir: Path | None = None,
) -> tuple[str, str]:
    """Authenticate a YouTube channel via browser OAuth2 and lock its channel ID."""
    if not secret_path.is_file():
        raise FileNotFoundError(f"Client secrets file not found: {secret_path}")
    secret_data = json.loads(secret_path.read_text(encoding="utf-8"))
    app = secret_data.get("installed") or secret_data.get("web") or {}
    client_id = str(app.get("client_id") or "").strip()
    client_secret = str(app.get("client_secret") or "").strip()
    if not (client_id and client_secret):
        raise ValueError(f"Missing client_id/client_secret in {secret_path}")

    print(f"IMPORTANT: Select the exact YouTube Channel for `channels/{ctx.slug}/`!")
    tokens = _run_loopback_oauth(client_id, client_secret, port=port)
    refresh_token = str(tokens.get("refresh_token") or "").strip()
    access_token = str(tokens.get("access_token") or "").strip()
    if not refresh_token:
        raise RuntimeError("Google did not return a refresh_token. Revoke app access and retry.")

    ch_id, ch_title = fetch_authenticated_channel(access_token)
    base = channels_dir or CHANNELS_DIR
    if not allow_shared_id:
        for other_slug in list_channels(base):
            if other_slug == ctx.slug:
                continue
            other_ctx = resolve_channel_context(channel=other_slug, channels_dir=base)
            if load_expected_channel_id(other_ctx) == ch_id:
                raise PermissionError(
                    f"YouTube channel '{ch_title}' ({ch_id}) is ALREADY bound to "
                    f"`channels/{other_slug}/`! Pick the right channel or pass --allow-shared-id."
                )

    _update_env_file(ctx.env_path, {
        "YOUTUBE_CLIENT_ID": client_id,
        "YOUTUBE_CLIENT_SECRET": client_secret,
        "YOUTUBE_REFRESH_TOKEN": refresh_token,
    })
    cfg = json.loads(ctx.config_path.read_text(encoding="utf-8"))
    cfg["youtube_channel_id"] = ch_id
    cfg["channel_name"] = ch_title
    ctx.config_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return ch_id, ch_title
