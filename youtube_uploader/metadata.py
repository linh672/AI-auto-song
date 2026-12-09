"""Project metadata loading for ACE-Step ``timeline.txt`` and legacy ``metadata.md``."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from youtube_uploader.sanitize import (
    MAX_DESCRIPTION_CHARS,
    MAX_TAGS_TOTAL_CHARS,
    MAX_TITLE_CHARS,
    compact_chapters_to_parts,
    extract_title_tags,
    sanitize_description,
    sanitize_tags,
    sanitize_title,
    strip_disallowed_blocks,
)

_TIMESTAMP_LINE_RE = re.compile(
    r"^(\d+:\d{2}(?::\d{2})?)(?:\s*-\s*\d+:\d{2}(?::\d{2})?)?\s*[:\-]?\s+(.+)$"
)


@dataclass(frozen=True)
class UploadMetadata:
    """Sanitized YouTube snippet metadata prepared for upload or update."""

    title: str
    description: str
    tags: list[str]
    chapters_count: int = 0


def parse_timeline_txt(timeline_path: Path) -> tuple[str, str, str, list[str]]:
    """Parse an ACE-Step ``timeline.txt`` into title, greeting, quote, and chapters.

    Converts ``0:00-2:55: Track Name`` entries into YouTube chapter syntax
    (``0:00 Track Name``), saving ~800 chars across 100 tracks while enabling
    clean YouTube scrubber chapters.
    """
    lines = [
        line.strip()
        for line in timeline_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    headers: list[str] = []
    chapters: list[str] = []
    in_chapters = False
    for line in lines:
        match = _TIMESTAMP_LINE_RE.match(line)
        if match:
            in_chapters = True
            chapters.append(f"{match.group(1)} {match.group(2).strip()}")
        elif not in_chapters:
            headers.append(line)

    title = headers[0] if len(headers) >= 1 else ""
    greeting = headers[1] if len(headers) >= 2 else ""
    quote = " ".join(headers[2:]) if len(headers) >= 3 else ""
    return title, greeting, quote, chapters


def build_lofi_description(
    greeting: str,
    quote: str,
    chapters: list[str],
    *,
    footer: str = "",
    hashtags: list[str] | None = None,
    max_chars: int = MAX_DESCRIPTION_CHARS,
) -> tuple[str, int]:
    """Assemble a YouTube-ready description strictly fitting *max_chars*."""
    chapters = compact_chapters_to_parts(chapters)
    intro_blocks = [b.strip() for b in (greeting, quote) if b and b.strip()]
    footer_text = (footer or "").strip()
    hashtag_line = " ".join(
        tag if tag.startswith("#") else f"#{tag}"
        for tag in (hashtags or [])
        if tag.strip()
    ).strip()

    def _assemble(include_footer: bool, chapter_slice: list[str], truncated: bool) -> str:
        blocks = list(intro_blocks)
        if include_footer and footer_text:
            blocks.append(footer_text)
        if chapter_slice:
            ch_lines = list(chapter_slice) + (["..."] if truncated else [])
            blocks.append("Tracklist:\n" + "\n".join(ch_lines))
        if hashtag_line:
            blocks.append(hashtag_line)
        return strip_disallowed_blocks("\n\n".join(blocks))

    for use_footer in (True, False):
        candidate = _assemble(use_footer, chapters, truncated=False)
        if len(candidate) <= max_chars:
            return candidate, len(chapters)

    kept: list[str] = []
    for ch in chapters:
        if len(_assemble(False, kept + [ch], truncated=True)) > max_chars:
            break
        kept.append(ch)
    final_desc = sanitize_description(
        _assemble(False, kept, truncated=len(kept) < len(chapters)),
        max_chars,
    )
    return final_desc, len(kept)


def parse_metadata_md(meta_path: Path, fallback_title: str) -> UploadMetadata:
    """Parse a legacy ``metadata.md`` file (compatible with ggflow projects)."""
    content = meta_path.read_text(encoding="utf-8")
    title = fallback_title
    m_opt = re.search(r"### Option 1[^\n]*\n```[^\n]*\n([^\n]+)", content)
    if m_opt:
        title = m_opt.group(1).strip("`'\" \t")
    else:
        m_head = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
        if m_head:
            title = m_head.group(1).strip()

    desc = ""
    if "## 2. Video Description" in content:
        part = content.split("## 2. Video Description", 1)[1]
        if "```" in part:
            desc = re.split(r"```(?:text)?\n?", part, 1)[1].split("```", 1)[0].strip()

    tags: list[str] = []
    if "## 3. Recommended Tags" in content:
        part = content.split("## 3. Recommended Tags", 1)[1]
        if "```" in part:
            raw_tags = re.split(r"```(?:text)?\n?", part, 1)[1].split("```", 1)[0].strip()
            tags = [t.strip() for t in raw_tags.split(",") if t.strip()]

    clean_desc = sanitize_description(desc)
    chapters = sum(1 for ln in clean_desc.splitlines() if _TIMESTAMP_LINE_RE.match(ln.strip()))
    return UploadMetadata(
        title=sanitize_title(title),
        description=clean_desc,
        tags=sanitize_tags(tags),
        chapters_count=chapters,
    )


def load_project_metadata(
    project_dir: Path,
    channel_cfg: dict[str, Any] | None = None,
) -> UploadMetadata:
    """Resolve YouTube metadata from ``metadata.md`` or ACE-Step ``timeline.txt``."""
    yt_cfg = (channel_cfg or {}).get("youtube") or {}
    fallback_title = project_dir.name.replace("_", " ").replace("-", " ").title()

    if (project_dir / "metadata.md").is_file():
        return parse_metadata_md(project_dir / "metadata.md", fallback_title)

    if (project_dir / "timeline.txt").is_file():
        raw_title, greeting, quote, chapters = parse_timeline_txt(project_dir / "timeline.txt")
        title = sanitize_title(raw_title or fallback_title)
        desc, ch_count = build_lofi_description(
            greeting,
            quote,
            chapters,
            footer=str(yt_cfg.get("description_footer") or ""),
            hashtags=list(yt_cfg.get("default_hashtags") or []),
        )
        tags = extract_title_tags(title, list(yt_cfg.get("default_tags") or []))
        return UploadMetadata(title=title, description=desc, tags=tags, chapters_count=ch_count)

    return UploadMetadata(
        title=sanitize_title(fallback_title),
        description=sanitize_description(str(yt_cfg.get("description_footer") or "")),
        tags=extract_title_tags(fallback_title, list(yt_cfg.get("default_tags") or [])),
        chapters_count=0,
    )


__all__ = [
    "MAX_DESCRIPTION_CHARS",
    "MAX_TAGS_TOTAL_CHARS",
    "MAX_TITLE_CHARS",
    "UploadMetadata",
    "build_lofi_description",
    "extract_title_tags",
    "load_project_metadata",
    "parse_metadata_md",
    "parse_timeline_txt",
    "sanitize_description",
    "sanitize_tags",
    "sanitize_title",
]
