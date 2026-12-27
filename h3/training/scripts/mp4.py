"""Repair the media-box length in a completed MP4."""

import mmap
import os
import struct
from pathlib import Path


def repair_zero_mdat(path: Path) -> bool:
    """Set the length of an open-ended MP4 media box preceding the final movie box."""
    with path.open("r+b") as stream:
        if os.fstat(stream.fileno()).st_size < 8:
            raise RuntimeError(f"MP4 is too small to repair: {path}")
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            end = len(data)
            offset = 0
            while offset + 8 <= end:
                length, kind = struct.unpack_from(">I4s", data, offset)
                if kind == b"mdat":
                    if length:
                        return False
                    break
                if length == 1 and offset + 16 <= end:
                    (length,) = struct.unpack_from(">Q", data, offset + 8)
                    if length < 16:
                        return False
                if length < 8:
                    return False
                offset += length
            else:
                return False

            marker = data.rfind(b"moov", offset + 12)
            while marker >= 0:
                movie = marker - 4
                (movie_size,) = struct.unpack_from(">I", data, movie)
                if movie_size >= 8 and movie_size == end - movie:
                    break
                marker = data.rfind(b"moov", offset + 12, marker)
            else:
                raise RuntimeError(f"MP4 is missing a final movie box: {path}")

        media_size = movie - offset
        if media_size > 0xFFFFFFFF:
            raise RuntimeError(f"Media box exceeds its 32-bit size field: {path}")
        stream.seek(offset)
        stream.write(struct.pack(">I", media_size))
    return True
