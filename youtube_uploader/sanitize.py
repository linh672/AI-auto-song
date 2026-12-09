"""YouTube Data API v3 snippet sanitization and character-budget guards."""

from __future__ import annotations

import re

MAX_TITLE_CHARS = 100
MAX_DESCRIPTION_CHARS = 5000
MAX_TAGS_TOTAL_CHARS = 500
MAX_SINGLE_TAG_CHARS = 100
MAX_INDIVIDUAL_CHAPTERS = 100
MIN_CHAPTER_PARTS = 20
MAX_CHAPTER_PARTS = 30

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "at", "by", "for", "from", "in", "into", "my",
        "of", "on", "or", "the", "to", "with", "your",
    }
)


def sanitize_title(title: str, max_chars: int = MAX_TITLE_CHARS) -> str:
    """Clean and bound a video title to YouTube's 100-character limit."""
    clean = re.sub(r"\s+", " ", (title or "").replace("<", "").replace(">", "")).strip()
    if not clean:
        return "Untitled Video"
    if len(clean) <= max_chars:
        return clean
    clipped = clean[:max_chars].rstrip()
    if " " in clipped and len(clipped.rsplit(" ", 1)[0]) >= int(max_chars * 0.7):
        return clipped.rsplit(" ", 1)[0].rstrip(" -|:,")
    return clipped


def strip_disallowed_blocks(description: str) -> str:
    """Remove PRODUCTION CREDITS and VISUAL ATTRIBUTIONS (CC-BY) blocks."""
    text = (description or "").replace("<", "").replace(">", "")
    text = re.sub(
        r"(?:━+\s*)?PRODUCTION CREDITS:[\s\S]*?(?=\n\n|\n#[A-Za-z]|$)",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"VISUAL ATTRIBUTIONS \(CC-BY\):[^\n]*(?:\n(?!\n)[^\n]*)*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def sanitize_description(description: str, max_chars: int = MAX_DESCRIPTION_CHARS) -> str:
    """Sanitize description text and enforce YouTube's 5,000-character cap."""
    clean = strip_disallowed_blocks(description)
    if len(clean) <= max_chars:
        return clean
    cut = clean[:max_chars]
    last_nl = cut.rfind("\n")
    if last_nl >= int(max_chars * 0.75):
        return cut[:last_nl].rstrip()
    return cut.rstrip()


def sanitize_tags(
    tags: list[str],
    max_total_chars: int = MAX_TAGS_TOTAL_CHARS,
) -> list[str]:
    """Normalize, deduplicate, and budget tags within YouTube's 500-char limit."""
    result: list[str] = []
    seen: set[str] = set()
    used_chars = 0
    for raw in tags:
        tag = re.sub(r"\s+", " ", raw.replace("#", "").replace("<", "").replace(">", "")).strip()
        key = tag.lower()
        if not tag or key in seen or len(tag) > MAX_SINGLE_TAG_CHARS:
            continue
        cost = len(tag) + (2 if " " in tag else 0) + (1 if result else 0)
        if used_chars + cost > max_total_chars:
            continue
        seen.add(key)
        result.append(tag)
        used_chars += cost
    return result


def extract_title_tags(title: str, default_tags: list[str] | None = None) -> list[str]:
    """Combine channel default tags with scene/mood keywords extracted from *title*."""
    tags = list(default_tags or [])
    words = [
        w.lower()
        for w in re.findall(r"[A-Za-z0-9']+", title or "")
        if len(w) > 2 and w.lower() not in _STOPWORDS
    ]
    for i in range(len(words) - 1):
        tags.append(f"{words[i]} {words[i + 1]}")
    tags.extend(words)
    return sanitize_tags(tags)


def compute_chapter_part_count(chapter_count: int) -> int:
    """Return exact count if <= 100 songs, else 20-30 evenly grouped parts."""
    if chapter_count <= MAX_INDIVIDUAL_CHAPTERS:
        return chapter_count
    return min(MAX_CHAPTER_PARTS, max(MIN_CHAPTER_PARTS, round(chapter_count / 12)))


def compact_chapters_to_parts(chapters: list[str]) -> list[str]:
    """Group > 100 individual song chapters into 20-30 evenly spaced parts.

    Preserves exact song start timestamps (starting at ``0:00``) so YouTube
    video chapters span the entire mix without exceeding the 5,000-char limit.
    """
    if len(chapters) <= MAX_INDIVIDUAL_CHAPTERS:
        return list(chapters)
    part_count = compute_chapter_part_count(len(chapters))
    base, rem = divmod(len(chapters), part_count)
    compacted: list[str] = []
    pos = 0
    for idx in range(part_count):
        size = base + (1 if idx < rem else 0)
        first_line = chapters[pos].strip()
        pos += size
        parts = first_line.split(" ", 1)
        ts = parts[0]
        title = parts[1].strip() if len(parts) > 1 else ""
        if title.lower().startswith("part "):
            compacted.append(f"{ts} {title}")
        elif title:
            compacted.append(f"{ts} Part {idx + 1} - {title}")
        else:
            compacted.append(f"{ts} Part {idx + 1}")
    return compacted
