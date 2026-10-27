from __future__ import annotations

import cv2
import numpy as np
import pytest

from fallguard.exceptions import FallGuardError, NonMonotonicTimestampError
from fallguard.video import VideoReader


class Capture:
    def __init__(self, timestamps, *, fps=25.0, opened=True, invalid=False):
        self.timestamps = timestamps
        self.frame = -1
        self.fps = fps
        self.opened = opened
        self.invalid = invalid
        self.released = False

    def isOpened(self):
        return self.opened

    def get(self, field):
        if field == cv2.CAP_PROP_FPS:
            return self.fps
        return self.timestamps[self.frame]

    def read(self):
        self.frame += 1
        if self.frame >= len(self.timestamps):
            return False, None
        return True, None if self.invalid else np.zeros((8, 12, 3), dtype=np.uint8)

    def release(self):
        self.released = True


@pytest.mark.unit
@pytest.mark.parametrize("timestamps", [[float("nan"), float("inf"), -1], [0, 0, 0]])
def test_invalid_pts_uses_finite_fps_and_releases_capture(monkeypatch, timestamps):
    capture = Capture(timestamps)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)
    with VideoReader("clip.mp4", source_id="clip", session_id="run") as reader:
        packets = list(reader.frames())
    assert [packet.metadata.timestamp_seconds for packet in packets] == [0, 0.04, 0.08]
    assert capture.released


@pytest.mark.unit
@pytest.mark.parametrize(
    ("capture", "error"),
    [
        (Capture([], opened=False), FallGuardError),
        (Capture([]), FallGuardError),
        (Capture([0], invalid=True), FallGuardError),
        (Capture([0, 0], fps=float("nan")), NonMonotonicTimestampError),
        (Capture([float("inf")], fps=0), NonMonotonicTimestampError),
    ],
)
def test_unusable_videos_fail_explicitly_and_release_capture(monkeypatch, capture, error):
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)
    with (
        pytest.raises(error),
        VideoReader("clip.mp4", source_id="clip", session_id="run") as reader,
    ):
        list(reader.frames())
    assert capture.released
