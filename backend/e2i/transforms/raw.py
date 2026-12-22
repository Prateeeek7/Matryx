"""Pixel baseline. Storing every sample is a reference point, NOT a compact formula:

f_c(y, x) = sum_{i,j} p_c[i,j] delta(y - i) delta(x - j)   (the canonical / Kronecker basis)
"""

from __future__ import annotations

import numpy as np

from ..core.model import MathModel
from .base import EncodeContext, Param

SCHEMA = [
    Param("storage", "choice", "uint8", "uint8 = the 8-bit raster (lossless); float64 = exact numerical copy.", options=["uint8", "float32", "float64"]),
]


def encode(X: np.ndarray, colour_space: str, p: dict, ctx: EncodeContext) -> MathModel:
    m = MathModel(
        method="raw",
        representation="lossless_storage",
        shape=X.shape,
        colour_space=colour_space,
        params=p,
        basis={"family": "canonical (Kronecker delta) basis", "note": "baseline, not a compact model"},
    )
    if p["storage"] == "uint8":
        m.put_raw("pixels", np.rint(np.clip(X, 0, 1) * 255).astype(np.uint8))
    else:
        m.put_values("pixels", X, p["storage"])
    m.meta["total_coefficients"] = int(X.size)
    return m
