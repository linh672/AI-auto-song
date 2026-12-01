"""Thumbnail byte preparation with automatic in-memory <= 2 MB compression."""

from __future__ import annotations

import io
from pathlib import Path

from loguru import logger

MAX_THUMBNAIL_BYTES = 2 * 1024 * 1024  # YouTube Data API v3 limit (2 MB)


def prepare_thumbnail_bytes(
    thumbnail_path: Path,
    max_bytes: int = MAX_THUMBNAIL_BYTES,
) -> tuple[bytes, str]:
    """Read *thumbnail_path* and compress to JPEG in memory if larger than *max_bytes*.

    Args:
        thumbnail_path: Source thumbnail image path.
        max_bytes: Maximum byte budget (default 2,097,152 bytes).

    Returns:
        Tuple of ``(image_bytes, mime_type)``.

    Raises:
        ValueError: If the image exceeds *max_bytes* and cannot be compressed.
    """
    raw = thumbnail_path.read_bytes()
    mime = "image/png" if thumbnail_path.suffix.lower() == ".png" else "image/jpeg"
    if len(raw) <= max_bytes:
        return raw, mime

    try:
        from PIL import Image
    except ImportError as exc:
        raise ValueError(
            f"Thumbnail {thumbnail_path.name} is {len(raw)} bytes (> {max_bytes}) "
            "and Pillow is unavailable for auto-compression."
        ) from exc

    with Image.open(io.BytesIO(raw)) as img:
        rgb = img.convert("RGB")
        if rgb.width > 1920 or rgb.height > 1080:
            rgb.thumbnail((1920, 1080))
        for quality in (90, 82, 74, 65, 55):
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=quality, optimize=True)
            data = buf.getvalue()
            if len(data) <= max_bytes:
                logger.info(
                    "Compressed thumbnail {} ({:.2f} MB -> {:.2f} MB, JPEG q={})",
                    thumbnail_path.name,
                    len(raw) / 1_048_576,
                    len(data) / 1_048_576,
                    quality,
                )
                return data, "image/jpeg"

    raise ValueError(
        f"Could not compress thumbnail {thumbnail_path.name} below {max_bytes} bytes."
    )
