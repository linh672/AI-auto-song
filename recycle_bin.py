# -*- coding: utf-8 -*-
"""recycle_bin.py - Move files to the Windows Recycle Bin using Shell API."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from pathlib import Path

ROOT_DIR = Path(__file__).parent.resolve()
AUTOMATION_BACKGROUND_DIR = ROOT_DIR / "automation" / "background"

_FO_DELETE = 3
_FOF_SILENT = 0x0004
_FOF_NOCONFIRMATION = 0x0010
_FOF_ALLOWUNDO = 0x0040
_FOF_NOERRORUI = 0x0400
_RECYCLE_FLAGS = _FOF_ALLOWUNDO | _FOF_NOCONFIRMATION | _FOF_NOERRORUI | _FOF_SILENT


class _SHFILEOPSTRUCTW(ctypes.Structure):
    """Windows SHFILEOPSTRUCTW structure for shell file operations."""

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


def move_file_to_recycle_bin(path: Path) -> None:
    """Move a single existing file to the Windows Recycle Bin.

    Args:
        path: Path to the file to recycle.

    Raises:
        FileNotFoundError: If *path* does not exist.
        OSError: If the Windows Shell API fails or aborts the operation.
    """
    resolved = path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"File not found: {resolved}")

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
    result = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(file_op))
    if result != 0 or file_op.fAnyOperationsAborted:
        raise OSError(f"Failed to move '{resolved}' to Recycle Bin (code={result}).")


def recycle_directory_files(directory: Path = AUTOMATION_BACKGROUND_DIR) -> list[Path]:
    """Move all files directly inside *directory* to the Windows Recycle Bin.

    Preserves *directory* itself and skips subdirectories.

    Args:
        directory: Folder whose files should be recycled.

    Returns:
        List of file paths that were moved to the Recycle Bin.
    """
    if not directory.is_dir():
        return []

    recycled: list[Path] = []
    for item in sorted(directory.iterdir()):
        if item.is_file():
            move_file_to_recycle_bin(item)
            recycled.append(item)
    return recycled
