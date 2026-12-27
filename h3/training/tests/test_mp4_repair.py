import struct
import tempfile
import unittest
from pathlib import Path

from scripts.mp4 import repair_zero_mdat


def box(kind, payload):
    return struct.pack(">I4s", 8 + len(payload), kind) + payload


class MediaBoxRepair(unittest.TestCase):
    def test_only_the_open_media_box_size_changes(self):
        prefix = box(b"free", b"padding with mdat inside")
        media = box(b"mdat", b"payload with a false moov marker")
        movie = box(b"moov", b"metadata with a false moov marker")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.mp4"
            path.write_bytes(prefix + bytes(4) + media[4:] + movie)
            self.assertTrue(repair_zero_mdat(path))
            self.assertEqual(path.read_bytes(), prefix + media + movie)
            self.assertFalse(repair_zero_mdat(path))

    def test_truncated_movie_leaves_file_intact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partial.mp4"
            data = bytes(4) + b"mdatpayload" + box(b"moov", b"metadata")[:-1]
            path.write_bytes(data)
            with self.assertRaises(RuntimeError):
                repair_zero_mdat(path)
            self.assertEqual(path.read_bytes(), data)
