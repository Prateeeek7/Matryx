"""Independent reconstruction engine.

    image = reconstruct_from_bytes(open("model.e2i.npz", "rb").read())

The engine sees only the serialised mathematical representation. It decodes in
the model's working colour space and converts to display RGB (or gray).
"""

from __future__ import annotations

import time

import numpy as np

from ..core.colour import to_display
from ..core.model import MathModel
from .decoders import DECODERS


def reconstruct_working(model: MathModel, options: dict | None = None) -> np.ndarray:
    if model.method not in DECODERS:
        raise ValueError(f"no decoder for method {model.method!r}")
    out = DECODERS[model.method](model, options)
    if out.shape != tuple(model.shape):
        raise RuntimeError(f"decoder produced {out.shape}, model declares {model.shape}")
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("non-finite values in reconstruction (numerical instability)")
    return out


def reconstruct(model: MathModel, options: dict | None = None) -> tuple[np.ndarray, dict]:
    """-> (display image in [0,1], timing/diagnostic info)."""
    t0 = time.perf_counter()
    work = reconstruct_working(model, options)
    t1 = time.perf_counter()
    display = to_display(work, model.colour_space, model.meta.get("display_channels"))
    clipped = float(np.mean((work < 0) | (work > 1)))
    return display, {
        "decode_seconds": t1 - t0,
        "fraction_out_of_range_before_clip": clipped,
        "working_min": float(work.min()),
        "working_max": float(work.max()),
        "options": options or {},
    }


def reconstruct_from_bytes(data: bytes, options: dict | None = None) -> tuple[np.ndarray, dict]:
    return reconstruct(MathModel.from_bytes(data), options)


def main(argv=None):  # pragma: no cover - CLI
    """python -m e2i.reconstruct.engine model.e2i.npz out.png"""
    import argparse

    from PIL import Image

    ap = argparse.ArgumentParser(description="Reconstruct an image from an Equation2Image model archive")
    ap.add_argument("model")
    ap.add_argument("output")
    a = ap.parse_args(argv)
    with open(a.model, "rb") as f:
        img, info = reconstruct_from_bytes(f.read())
    u = np.rint(img * 255).astype(np.uint8)
    Image.fromarray(u[:, :, 0] if u.shape[2] == 1 else u).save(a.output)
    print(f"wrote {a.output} {u.shape} in {info['decode_seconds']:.3f}s")


if __name__ == "__main__":  # pragma: no cover
    main()
