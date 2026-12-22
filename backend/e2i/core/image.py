"""Input validation, normalisation and colour-space conversion.

All numerical work happens on float64 arrays in [0, 1] with shape (H, W, C).
Colour conversions use full-range ITU-R BT.601 (the JPEG/JFIF definition), which
is exactly invertible in floating point.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .colour import COLOUR_SPACES, LUMA, reference_display, to_display, to_working  # noqa: F401

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_SOURCE_PIXELS = 60_000_000  # decompression-bomb guard
MAX_WORKING_DIM = 1024
ALLOWED_FORMATS = {"PNG", "JPEG", "BMP", "TIFF", "WEBP", "GIF", "PPM"}

Image.MAX_IMAGE_PIXELS = MAX_SOURCE_PIXELS

class ImageValidationError(ValueError):
    pass


@dataclass
class NormalisedImage:
    """A validated image in display space (RGB or single-channel gray), [0,1] floats."""

    pixels: np.ndarray  # (H, W, 3) or (H, W, 1), float64
    source_format: str
    source_size: tuple[int, int]  # (W, H) as decoded
    steps: list[str]

    @property
    def shape(self):
        return self.pixels.shape

    @property
    def is_gray(self) -> bool:
        return self.pixels.shape[2] == 1

    def digest(self) -> str:
        q = np.rint(self.pixels * 255).astype(np.uint8)
        return hashlib.sha256(q.tobytes() + str(q.shape).encode()).hexdigest()[:20]


def decode_upload(data: bytes) -> Image.Image:
    if len(data) == 0:
        raise ImageValidationError("empty upload")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ImageValidationError(f"upload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB")
    try:
        probe = Image.open(io.BytesIO(data))
        probe.verify()
        img = Image.open(io.BytesIO(data))
        img.load()
    except Image.DecompressionBombError as e:
        raise ImageValidationError(f"image too large: {e}") from e
    except (UnidentifiedImageError, OSError, SyntaxError) as e:
        raise ImageValidationError(f"not a decodable image: {e}") from e
    if img.format not in ALLOWED_FORMATS:
        raise ImageValidationError(f"unsupported format {img.format}")
    if img.width < 8 or img.height < 8:
        raise ImageValidationError("image must be at least 8x8 pixels")
    return img


def normalise(
    img: Image.Image | np.ndarray,
    max_dim: int = 256,
    align: int = 8,
    force_gray: bool = False,
    source_format: str = "array",
) -> NormalisedImage:
    """Bring an image into the canonical working form.

    1. EXIF orientation applied; alpha composited onto white; palette/16-bit expanded.
    2. Downsampled (Lanczos, never upsampled) so that max(H, W) <= max_dim.
    3. Centre-cropped so H and W are multiples of ``align`` (block transforms and
       multi-level wavelets then tile exactly; all methods see identical pixels).
    4. Converted to float64 in [0, 1].
    """
    steps: list[str] = []
    if not 16 <= max_dim <= MAX_WORKING_DIM:
        raise ImageValidationError(f"max_dim must be in [16, {MAX_WORKING_DIM}]")
    if align not in (1, 2, 4, 8, 16, 32):
        raise ImageValidationError("align must be one of 1,2,4,8,16,32")

    if isinstance(img, np.ndarray):
        arr = img
        if arr.dtype != np.uint8:
            arr = np.clip(arr * (255 if arr.max() <= 1.0 else 1), 0, 255).astype(np.uint8)
        img = Image.fromarray(arr.squeeze())
    else:
        source_format = img.format or source_format
        img = ImageOps.exif_transpose(img)
        steps.append("exif_transpose")
    source_size = img.size

    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
        steps.append("alpha_composite_white")
    if img.mode in ("I;16", "I;16B", "I;16L", "I"):
        a = np.asarray(img, dtype=np.float64)
        a = (a - a.min()) / max(a.max() - a.min(), 1)
        img = Image.fromarray(np.rint(a * 255).astype(np.uint8))
        steps.append("rescale_16bit")
    gray_source = img.mode in ("L", "1")
    img = img.convert("L" if (gray_source or force_gray) else "RGB")

    w, h = img.size
    scale = min(1.0, max_dim / max(w, h))
    if scale < 1.0:
        nw, nh = max(8, round(w * scale)), max(8, round(h * scale))
        img = img.resize((nw, nh), Image.Resampling.LANCZOS, reducing_gap=3.0)
        steps.append(f"resize_lanczos_{w}x{h}_to_{nw}x{nh}")
    w, h = img.size
    cw, ch = (w // align) * align, (h // align) * align
    if (cw, ch) != (w, h):
        left, top = (w - cw) // 2, (h - ch) // 2
        img = img.crop((left, top, left + cw, top + ch))
        steps.append(f"centre_crop_to_{cw}x{ch}")

    a = np.asarray(img, dtype=np.float64) / 255.0
    if a.ndim == 2:
        a = a[:, :, None]
    steps.append("float64_unit_range")
    return NormalisedImage(pixels=a, source_format=source_format, source_size=source_size, steps=steps)


def to_uint8(a: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(a, 0, 1) * 255).astype(np.uint8)


def png_bytes(a: np.ndarray) -> bytes:
    u = to_uint8(a)
    if u.ndim == 3 and u.shape[2] == 1:
        u = u[:, :, 0]
    buf = io.BytesIO()
    Image.fromarray(u).save(buf, format="PNG", optimize=False, compress_level=6)
    return buf.getvalue()
