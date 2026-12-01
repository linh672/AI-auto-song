#!/usr/bin/env python3
"""Entry point for the isolated multi-channel YouTube uploader.

Usage:
    python upload_youtube.py channels
    python upload_youtube.py init-channel --slug lofi-main --name "My Lofi Channel"
    python upload_youtube.py auth --channel lofi-main --secret "<client_secret.json>"
    python upload_youtube.py verify --channel lofi-main
    python upload_youtube.py scan --dir "D:\\Archive1"
    python upload_youtube.py upload --batch "D:\\Archive1\\<batch_folder>" --dry-run
    python upload_youtube.py upload --batch-dir "D:\\Archive1" --limit 3 --stagger-hours 24
"""

from __future__ import annotations

import sys

from youtube_uploader.cli import main

if __name__ == "__main__":
    sys.exit(main())
