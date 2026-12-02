"""Isolated multi-channel YouTube uploader optimized for ACE-Step-1.5-Audio."""

from youtube_uploader.auth import (
    assert_channel_id_match,
    fetch_authenticated_channel,
    get_access_token,
    verify_channel_binding,
)
from youtube_uploader.batch_runner import upload_archive_queue, upload_batch_folder
from youtube_uploader.channel_scaffold import format_channels_dashboard, scaffold_channel
from youtube_uploader.config import (
    CHANNELS_DIR,
    ChannelContext,
    list_channels,
    load_channel_config,
    load_strict_channel_env,
    resolve_channel_context,
)
from youtube_uploader.discovery import (
    BatchAssets,
    find_final_video,
    find_thumbnail,
    inspect_batch,
    scan_archive_batches,
)
from youtube_uploader.memory import (
    compute_next_daily_slot,
    find_video_in_memory,
    format_memory_summary,
    load_channel_memory,
    record_uploaded_video,
)
from youtube_uploader.metadata import UploadMetadata, load_project_metadata, parse_timeline_txt
from youtube_uploader.oauth_flow import authenticate_channel
from youtube_uploader.recycle import move_to_recycle_bin
from youtube_uploader.thumbnail import prepare_thumbnail_bytes
from youtube_uploader.uploader import update_existing_video, upload_to_youtube

__all__ = [
    "BatchAssets",
    "CHANNELS_DIR",
    "ChannelContext",
    "UploadMetadata",
    "assert_channel_id_match",
    "authenticate_channel",
    "fetch_authenticated_channel",
    "find_final_video",
    "find_thumbnail",
    "format_channels_dashboard",
    "get_access_token",
    "inspect_batch",
    "list_channels",
    "load_channel_config",
    "load_project_metadata",
    "load_strict_channel_env",
    "parse_timeline_txt",
    "prepare_thumbnail_bytes",
    "resolve_channel_context",
    "scaffold_channel",
    "scan_archive_batches",
    "update_existing_video",
    "upload_archive_queue",
    "upload_batch_folder",
    "upload_to_youtube",
    "verify_channel_binding",
]
