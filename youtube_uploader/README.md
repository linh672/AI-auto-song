# ACE-Step YouTube Uploader (`youtube_uploader/`)

Strictly isolated multi-channel YouTube Data API v3 resumable uploader, integrated
from `ggflow-consistent-video/youtube-uploader` and optimized for
`ACE-Step-1.5-Audio` long-form lofi music videos (`make_video.py` / `batch_video.py`).

## Key Capabilities & Safety Guarantees

1. **Zero Extra Dependencies**: Pure Python stdlib for OAuth2 PKCE loopback login,
   token refresh, resumable uploads, metadata updates, and playlist insertion.
   Works identically in `.venv` (`uv run python`) and Conda (`video_creation`).
2. **Strict Per-Channel Isolation**: Each channel lives in
   `youtube_uploader/channels/<slug>/` with its own `.env` and `channel_config.json`
   (zero cross-channel or parent `.env` fallback).
3. **Mandatory Startup Channel-ID Guard**: Queries `youtube/v3/channels?mine=true`
   before every live write and aborts immediately if `authenticated_channel_id`
   does not match `channel_config.json["youtube_channel_id"]`.
4. **Native ACE-Step Batch Support**:
   - Parses `timeline.txt` (title, greeting, quote, and tracklist) and converts
     `0:00-2:55: Track Name` into YouTube chapter syntax (`0:00 Track Name`),
     enforcing YouTube's 100-char title, 5,000-char description, and 500-char tag limits.
   - Distinguishes the multi-hour rendered final `.mp4` from the archived short
     input loop `.mp4` inside `*_batch_<timestamp>` folders.
   - Auto-discovers `preview.jpg` / `thumbnail.*` and compresses >2 MB images in memory.
5. **Large-File (10–25+ GB) Resumable Engine**:
   - 32 MB aligned chunks with live MB/s and ETA reporting.
   - Persists `.upload_session.json` so interrupted uploads resume from the exact
     YouTube-committed byte offset (`Content-Range: bytes */<size>`).
   - Refreshes the OAuth access token after multi-hour transfers before uploading
     thumbnails or adding to playlists, and handles thumbnail/playlist errors
     non-fatally so `upload_receipt.json` is never lost.

## Quickstart

```powershell
# 1. Create an isolated channel folder (Music category 10 by default)
python upload_youtube.py init-channel --slug lofi-main --name "My Lofi Channel"

# 2. Authenticate via browser OAuth2 and lock youtube_channel_id
python upload_youtube.py auth --channel lofi-main --secret "C:\path\to\client_secret.json"

# 3. Verify channel OAuth binding and Channel-ID guard
python upload_youtube.py verify --channel lofi-main

# 4. Inspect schedule memory (latest scheduled date & next 12:00 PM daily slot)
python upload_youtube.py memory --channel lofi-main
python upload_youtube.py memory --channel lofi-main --set-latest 10/12/2026

# 5. Inspect rendered batches waiting in D:\Archive1
python upload_youtube.py scan --dir "D:\Archive1"

# 6. Dry-run all pending batches (auto-schedules latest_day + 1 at 12:00 PM)
python upload_youtube.py upload --channel lofi-main --batch-dir "D:\Archive1" --dry-run

# 7. Upload all pending batches (1 video/day at 12:00 PM, updates memory.json automatically)
python upload_youtube.py upload --channel lofi-main --batch-dir "D:\Archive1"

# 8. Patch metadata of an already-uploaded video from its batch folder
python upload_youtube.py update --channel lofi-main --video-id <VIDEO_ID> --batch "D:\Archive1\<batch_folder>"
```

## Customization

Edit `youtube_uploader/channels/<slug>/channel_config.json` to customize:
- `youtube.default_privacy`: `"private"` | `"unlisted"` | `"public"`
- `youtube.category_id`: `"10"` (Music)
- `youtube.description_footer`: channel welcome blurb appended above the tracklist
- `youtube.default_tags` / `youtube.default_hashtags`
- `youtube.playlist_id`: auto-insert newly uploaded videos into a playlist
- `upload.chunk_size_mb`: chunk size in MB (default `32`)
- `upload.archive_dir`: default batch archive path (default `D:\Archive1`)
- `upload.recycle_after_upload`: move uploaded batch folder to Windows Recycle Bin after success (default `true`; pass `--no-recycle` to keep)
