"""Shared model files across disks: a hard link where possible, a copy when the output and the cache are on different
disks (EXDEV), never a crash. No physics."""

import errno
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from cooke.utils.path_utils import link_or_copy  # noqa: E402

REAL_LINK = os.link


def cross_device(src, dst, *args, **kwargs):
    """os.link that refuses links out of a folder named 'out' (another disk); the copy's own link is allowed."""
    if Path(src).parent.name == "out" and not str(src).endswith(".copy"):
        raise OSError(errno.EXDEV, "Invalid cross-device link", str(src), None, str(dst))
    return REAL_LINK(src, dst, *args, **kwargs)


class LinkOrCopy(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "out").mkdir()
        (self.root / "cache").mkdir()
        self.src = self.root / "out" / "model.mjb"
        self.src.write_bytes(b"model bytes")

    def tearDown(self):
        self.temp.cleanup()

    def test_same_disk_is_a_hard_link(self):
        dst = self.root / "cache" / "a.mjb"
        link_or_copy(self.src, dst)
        self.assertTrue(os.path.samefile(self.src, dst))

    def test_another_disk_gets_a_copy_and_no_leftovers(self):
        dst = self.root / "cache" / "a.mjb"
        with mock.patch("os.link", side_effect=cross_device):
            link_or_copy(self.src, dst)
            self.assertEqual(dst.read_bytes(), b"model bytes")
            self.assertFalse(os.path.samefile(self.src, dst))
            self.assertEqual(sorted(p.name for p in dst.parent.iterdir()), ["a.mjb"])
            with self.assertRaises(FileExistsError):
                link_or_copy(self.src, dst)

    def test_other_errors_still_raise(self):
        with self.assertRaises(FileNotFoundError):
            link_or_copy(self.root / "out" / "missing.mjb", self.root / "cache" / "b.mjb")

    def test_canape_model_sharing_across_disks(self):
        from scripts.run.canape.recording import share_model

        with mock.patch("os.link", side_effect=cross_device):
            row = share_model(self.src, self.root / "cache")
        self.assertEqual(self.src.read_bytes(), b"model bytes")
        self.assertEqual(Path(row["canonical"]).read_bytes(), b"model bytes")
        self.assertEqual(row["bytes"], len(b"model bytes"))


if __name__ == "__main__":
    unittest.main()
