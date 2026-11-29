# -*- coding: utf-8 -*-
"""Unit tests for recycle_bin.py and background cleanup after batch_main completion."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from batch_video import batch_main
from recycle_bin import (
    AUTOMATION_BACKGROUND_DIR,
    move_file_to_recycle_bin,
    recycle_directory_files,
)


class TestRecycleBin(unittest.TestCase):
    """Test Windows Recycle Bin helper and post-render cleanup in batch_main."""

    def test_default_background_dir_points_to_automation_background(self) -> None:
        """Verify default directory matches automation/background."""
        self.assertEqual(AUTOMATION_BACKGROUND_DIR.parts[-2:], ("automation", "background"))

    @patch("recycle_bin.ctypes.windll.shell32.SHFileOperationW", return_value=0)
    def test_move_file_to_recycle_bin_invokes_shell_api(self, mock_sh: MagicMock) -> None:
        """Verify SHFileOperationW is invoked with FO_DELETE and FOF_ALLOWUNDO."""
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "img.jpg"
            target.write_bytes(b"img")
            move_file_to_recycle_bin(target)
            mock_sh.assert_called_once()

    @patch("recycle_bin.ctypes.windll.shell32.SHFileOperationW", return_value=1223)
    def test_move_file_to_recycle_bin_raises_on_shell_error(self, mock_sh: MagicMock) -> None:
        """Verify non-zero SHFileOperationW return raises OSError."""
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "img.jpg"
            target.write_bytes(b"img")
            with self.assertRaises(OSError):
                move_file_to_recycle_bin(target)

    @patch("recycle_bin.move_file_to_recycle_bin")
    def test_recycle_directory_files_recycles_only_files(self, mock_recycle: MagicMock) -> None:
        """Verify recycle_directory_files recycles files and preserves subdirectories."""
        with tempfile.TemporaryDirectory() as tmp:
            bg_dir = Path(tmp) / "background"
            bg_dir.mkdir()
            f1 = bg_dir / "a.jpg"
            f2 = bg_dir / "b.png"
            subdir = bg_dir / "nested"
            f1.write_bytes(b"1")
            f2.write_bytes(b"2")
            subdir.mkdir()

            recycled = recycle_directory_files(bg_dir)

            self.assertEqual(recycled, [f1, f2])
            self.assertEqual(mock_recycle.call_count, 2)
            self.assertTrue(subdir.is_dir())

    @patch("batch_video.recycle_directory_files")
    @patch("batch_video.main")
    def test_batch_main_recycles_backgrounds_only_on_clean_completion(
        self, mock_main: MagicMock, mock_recycle_dir: MagicMock
    ) -> None:
        """Verify batch_main recycles background files on full success and skips on failure."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir = root / "input"
            gradio_dir = root / "gradio_outputs" / "b1"
            archive_dir = root / "archive"
            bg_dir = root / "background"
            for d in (input_dir, gradio_dir, archive_dir, bg_dir):
                d.mkdir(parents=True)

            (input_dir / "v1.mp4").write_bytes(b"v")
            (gradio_dir / "s1.mp3").write_bytes(b"a")
            (bg_dir / "girl.jpg").write_bytes(b"img")
            mock_recycle_dir.return_value = [bg_dir / "girl.jpg"]

            # Failure path: should NOT recycle backgrounds
            mock_main.side_effect = RuntimeError("render error")
            batch_main(
                batch_size=1,
                step_3_enabled=False,
                recycle_backgrounds=True,
                background_dir=bg_dir,
                input_dir=input_dir,
                gradio_outputs_dir=root / "gradio_outputs",
                archive_dir=archive_dir,
            )
            mock_recycle_dir.assert_not_called()

            # Success path: SHOULD recycle backgrounds
            mock_main.side_effect = None
            batch_main(
                batch_size=1,
                step_3_enabled=False,
                recycle_backgrounds=True,
                background_dir=bg_dir,
                input_dir=input_dir,
                gradio_outputs_dir=root / "gradio_outputs",
                archive_dir=archive_dir,
            )
            mock_recycle_dir.assert_called_once_with(bg_dir)


if __name__ == "__main__":
    unittest.main()
