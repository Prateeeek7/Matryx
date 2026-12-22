"""Colour-space conversions (full-range ITU-R BT.601, exactly invertible).

Kept separate from image I/O so the reconstruction engine can import it without
importing anything that touches uploaded images.
"""

from __future__ import annotations

import numpy as np

COLOUR_SPACES = ("rgb", "gray", "ycbcr")

_RGB2YCC = np.array(
    [[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]], dtype=np.float64
)
_YCC2RGB = np.linalg.inv(_RGB2YCC)
LUMA = _RGB2YCC[0]


# ------------------------------------------------------------------ colour spaces
def to_working(display: np.ndarray, colour_space: str) -> np.ndarray:
    """Display-space image (H,W,3|1) -> working space used by the encoder."""
    if colour_space not in COLOUR_SPACES:
        raise ValueError(f"colour_space must be one of {COLOUR_SPACES}")
    c = display.shape[2]
    if colour_space == "gray":
        return display if c == 1 else (display @ LUMA)[:, :, None]
    if c == 1:
        if colour_space == "ycbcr":
            out = np.full(display.shape[:2] + (3,), 0.5)
            out[:, :, 0] = display[:, :, 0]
            return out
        return display  # gray source stays single channel under "rgb"
    if colour_space == "rgb":
        return display
    ycc = display @ _RGB2YCC.T
    ycc[:, :, 1:] += 0.5
    return ycc


def to_display(working: np.ndarray, colour_space: str, display_channels: int | None = None) -> np.ndarray:
    """Inverse of :func:`to_working`. Output is clipped to [0, 1]."""
    if colour_space == "ycbcr" and working.shape[2] == 3:
        ycc = working.copy()
        ycc[:, :, 1:] -= 0.5
        out = ycc @ _YCC2RGB.T
        if display_channels == 1:
            out = out[:, :, :1]
    else:
        out = working
    return np.clip(out, 0.0, 1.0)


def reference_display(display: np.ndarray, colour_space: str) -> np.ndarray:
    """The reference against which a reconstruction in ``colour_space`` is scored.

    Gray processing of a colour image is scored against its luminance (the
    information the representation was asked to keep), every other case against
    the normalised display image itself.
    """
    if colour_space == "gray" and display.shape[2] == 3:
        return (display @ LUMA)[:, :, None]
    return display


