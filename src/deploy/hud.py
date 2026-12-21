"""Gait telemetry for the passive MuJoCo viewer."""

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_TEXT = (30, 41, 59)
_BORDER = (210, 218, 226)
_GREEN = "#22C55E"
_ORANGE = "#F97316"
_OFF = "#CBD5E1"


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Prefer native Windows fonts when available."""
    for name in ("segoeui.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


class GaitHudOverlay:
    """Draw a top-right gait card for viewer.set_images."""

    width = 300
    height = 136
    margin = 16

    def __init__(self) -> None:
        self._label = _font(14)
        self._value = _font(17)

    def render(
        self,
        viewport: mujoco.MjrRect | None,
        stage: str,
        target: tuple[float, float],
        actual: tuple[float, float],
        air: tuple[bool, bool, bool],
    ) -> tuple[mujoco.MjrRect, np.ndarray] | None:
        """Position the RGB card once the viewer has a usable viewport."""
        if viewport is None or viewport.width <= 0 or viewport.height <= 0:
            return None

        image = Image.new("RGB", (self.width, self.height), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, self.width - 1, self.height - 1), outline=_BORDER)
        draw.rounded_rectangle((12, 9, 108, 35), radius=13, fill="#DBEAFE")
        draw.text((60, 21), stage, _TEXT, font=self._label, anchor="mm")
        draw.text((156, 21), "vx (m/s)", _TEXT, font=self._label, anchor="mm")
        draw.text((248, 21), "wz (rad/s)", _TEXT, font=self._label, anchor="mm")

        for y, label, (vx, wz) in (
            (52, "Target", target),
            (79, "Actual (filtered)", actual),
        ):
            draw.text((16, y), label, _TEXT, font=self._label, anchor="lm")
            draw.text((175, y), f"{vx:.2f}", _TEXT, font=self._value, anchor="rm")
            draw.text((272, y), f"{wz:+.2f}", _TEXT, font=self._value, anchor="rm")

        draw.line((14, 98, self.width - 15, 98), fill=_BORDER)
        for x, label, color, active in (
            (22, "L-Air", _GREEN, air[0]),
            (120, "R-Air", _GREEN, air[1]),
            (216, "Flight", _ORANGE, air[2]),
        ):
            draw.ellipse((x, 111, x + 12, 123), fill=color if active else _OFF)
            draw.text((x + 20, 116), label, _TEXT, font=self._label, anchor="lm")

        # MuJoCo positions rectangles from the bottom left.
        left = max(0, viewport.width - self.width - self.margin)
        bottom = max(0, viewport.height - self.height - self.margin)
        return mujoco.MjrRect(left, bottom, self.width, self.height), np.asarray(image)
