"""Synthetic video source for the Week 1 WebRTC path.

Real frames arrive from the world model in Week 2. Until then this track keeps
the browser pipeline honest: correct size, real 10 FPS pacing, real timestamps.
"""

import asyncio
import math
import time
from fractions import Fraction

from aiortc import VideoStreamTrack
from aiortc.mediastreams import MediaStreamError
from av import VideoFrame
from PIL import Image, ImageDraw, ImageFont

WIDTH = 640
HEIGHT = 480
FPS = 10
SQUARE = 80

_BACKGROUND = (12, 13, 14)
_SQUARE_COLOR = (224, 82, 43)
_TEXT_COLOR = (236, 236, 235)
_MUTED_COLOR = (141, 145, 149)

try:
    _FONT = ImageFont.load_default(size=22)
except TypeError:  # Pillow < 10.1 has no sized default font
    _FONT = ImageFont.load_default()


class DummyVideoTrack(VideoStreamTrack):
    """640x480 test pattern with a moving square, paced at ``FPS``."""

    def __init__(self) -> None:
        super().__init__()
        self._stopped = False
        self._index = 0
        self._started: float | None = None

    def stop(self) -> None:
        self._stopped = True

    async def recv(self) -> VideoFrame:
        if self._stopped:
            raise MediaStreamError

        # Start the clock on the first frame, not on construction: a slow
        # negotiation would otherwise make the track burst to catch up.
        if self._started is None:
            self._started = time.monotonic()

        # Sleep to an absolute deadline so the rate does not drift frame to frame.
        delay = self._started + self._index / FPS - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)

        if self._stopped:
            raise MediaStreamError

        frame = self._render(self._index)
        self._index += 1
        return frame

    def _render(self, index: int) -> VideoFrame:
        image = Image.new("RGB", (WIDTH, HEIGHT), _BACKGROUND)
        draw = ImageDraw.Draw(image)

        x = (index * 16) % (WIDTH - SQUARE)
        y = (HEIGHT - SQUARE) // 2 + int(60 * math.sin(index / 6))
        draw.rectangle([x, y, x + SQUARE - 1, y + SQUARE - 1], fill=_SQUARE_COLOR)

        draw.text(
            (24, 22), f"WorldForge dummy frame {index}", font=_FONT, fill=_TEXT_COLOR
        )
        draw.text(
            (24, 52), f"t={index / FPS:.1f}s", font=_FONT, fill=_MUTED_COLOR
        )

        frame = VideoFrame.from_image(image)
        frame.pts = index
        frame.time_base = Fraction(1, FPS)
        return frame
