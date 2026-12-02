"""Move uploaded batch folders to the Windows Recycle Bin safely."""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from pathlib import Path

from youtube_uploader.config import UPLOADER_DIR

_FO_DELETE = 3
_FOF_SILENT = 0x0004
_FOF_NOCONFIRMATION = 0x0010
_FOF_ALLOWUNDO = 0x0040
_FOF_NOERRORUI = 0x0400
_RECYCLE_FLAGS = _FOF_ALLOWUNDO | _FOF_NOCONFIRMATION | _FOF_NOERRORUI | _FOF_SILENT


class _SHFILEOPSTRUCTW(ctypes.Structure):
    """Windows SHFILEOPSTRUCTW structure for Recycle Bin operations."""

    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("wFunc", wintypes.UINT),
        ("pFrom", wintypes.LPCWSTR),
        ("pTo", wintypes.LPCWSTR),
        ("fFlags", wintypes.WORD),
        ("fAnyOperationsAborted", wintypes.BOOL),
        ("hNameMappings", ctypes.c_void_p),
        ("lpszProgressTitle", wintypes.LPCWSTR),
    ]


def _assert_safe_recycle_target(path: Path) -> Path:
    """Reject filesystem roots or ancestors of the uploader package."""
    resolved = path.resolve()
    if resolved == resolved.parent:
        raise ValueError(f"Refusing to recycle filesystem root: {resolved}")
    uploader_root = UPLOADER_DIR.resolve()
    if resolved == uploader_root or resolved in uploader_root.parents:
        raise ValueError(f"Refusing to recycle protected directory: {resolved}")
    return resolved


def move_to_recycle_bin(path: Path) -> Path:
    """Move an existing file or folder to the Windows Recycle Bin.

    Args:
        path: File or directory to recycle.

    Returns:
        The resolved path that was recycled.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If *path* is a filesystem root or protected ancestor.
        OSError: If the Windows Shell API fails, aborts, or platform is non-Windows.
    """
    resolved = _assert_safe_recycle_target(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Path not found: {resolved}")
    if sys.platform != "win32":
        raise OSError("Windows Recycle Bin requires win32 platform.")

    file_op = _SHFILEOPSTRUCTW(
        hwnd=None,
        wFunc=_FO_DELETE,
        pFrom=f"{resolved}\0\0",
        pTo=None,
        fFlags=_RECYCLE_FLAGS,
        fAnyOperationsAborted=False,
        hNameMappings=None,
        lpszProgressTitle=None,
    )
    code = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(file_op))
    if code != 0 or file_op.fAnyOperationsAborted:
        raise OSError(f"Failed to move '{resolved}' to Recycle Bin (code={code}).")
    return resolved
