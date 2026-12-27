from __future__ import annotations

from io import BytesIO

import numpy as np

from third_party.imaginaire.utils.easy_io.handlers.imageio_video_handler import (
    ImageioVideoHandler,
)


def test_mp4_handler_encodes_bytesio_with_legacy_quality_args() -> None:
    frames = np.zeros((3, 16, 16, 3), dtype=np.uint8)
    output = BytesIO()

    ImageioVideoHandler().dump_to_fileobj(
        frames,
        output,
        format="mp4",
        fps=8,
        quality=5,
    )

    assert output.getvalue().startswith(b"\x00\x00\x00")
    assert b"ftyp" in output.getvalue()[:32]


def test_mp4_handler_rejects_invalid_frame_layout() -> None:
    output = BytesIO()
    try:
        ImageioVideoHandler().dump_to_fileobj(
            np.zeros((3, 16, 16), dtype=np.uint8), output
        )
    except ValueError as exc:
        assert "Expected video frames" in str(exc)
    else:
        raise AssertionError("invalid frame layout should be rejected")


def test_mp4_handler_rejects_unsupported_ffmpeg_args() -> None:
    output = BytesIO()
    try:
        ImageioVideoHandler().dump_to_fileobj(
            np.zeros((3, 16, 16, 3), dtype=np.uint8),
            output,
            ffmpeg_params=["-vf", "scale=8:8"],
        )
    except ValueError as exc:
        assert "ffmpeg_params" in str(exc)
    else:
        raise AssertionError("unsupported ffmpeg args should be rejected")


def test_mp4_handler_rejects_non_uint8_tensor() -> None:
    output = BytesIO()
    try:
        import torch

        ImageioVideoHandler().dump_to_fileobj(
            torch.zeros((3, 16, 16, 3), dtype=torch.float32), output
        )
    except TypeError as exc:
        assert "uint8" in str(exc)
    else:
        raise AssertionError("non-uint8 tensor should be rejected")
