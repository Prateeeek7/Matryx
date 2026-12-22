"""Discrete Cosine Transform representation (block-wise or whole-image DCT-II).

Model (block b, block origin (Y0, X0), orthonormal)
----------------------------------------------------
f_c(Y0+y, X0+x) = sum_{u,v} a_u a_v C_c(u,v) cos(pi (2y+1) u / 2b) cos(pi (2x+1) v / 2b)

with a_0 = sqrt(1/b), a_k = sqrt(2/b). The ``jpeg`` retention mode stores integer
indices q = round(C / Q(u,v)) for the ITU-T T.81 Annex K tables scaled by quality.
"""

from __future__ import annotations

import numpy as np
import scipy.fft as sfft

from ..core.bases import jpeg_table
from ..core.model import MathModel
from .base import PRECISION_PARAM, EncodeContext, Param, energy_fraction, select_indices

SCHEMA = [
    Param("block", "choice", 8, "Block size in pixels (0 = one DCT over the whole image).", options=[4, 8, 16, 32, 64, 0]),
    Param("retention", "choice", "top_k", "top_k / threshold / energy, zonal (u+v < zonal), or jpeg quantisation.", options=["top_k", "threshold", "energy", "zonal", "jpeg"]),
    Param("keep", "float", 0.05, "Fraction of coefficients kept (top_k).", 1e-5, 1.0, log=True),
    Param("threshold", "float", 0.02, "Keep |C| >= threshold.", 0.0, 1e3),
    Param("energy", "float", 0.999, "Energy fraction retained.", 0.5, 1.0),
    Param("zonal", "int", 4, "Zonal mask: keep (u, v) with u + v < zonal in every block.", 1, 128),
    Param("quality", "int", 75, "IJG quality factor (jpeg mode, block 8 only).", 1, 100),
    Param("allocation", "choice", "global", "Budget shared across channels or equal per channel.", options=["global", "per_channel"]),
    PRECISION_PARAM,
]


def block_dims(shape, block):
    h, w = shape[:2]
    if block == 0:
        return h, w, h, w
    ph = -(-h // block) * block
    pw = -(-w // block) * block
    return block, block, ph, pw


def forward(X: np.ndarray, block: int) -> np.ndarray:
    """-> coefficients with shape (C, nby, nbx, by, bx)."""
    h, w, c = X.shape
    by, bx, ph, pw = block_dims(X.shape, block)
    Xp = np.pad(X, ((0, ph - h), (0, pw - w), (0, 0)), mode="reflect") if (ph, pw) != (h, w) else X
    B = Xp.transpose(2, 0, 1).reshape(c, ph // by, by, pw // bx, bx).transpose(0, 1, 3, 2, 4)
    return sfft.dctn(B, type=2, norm="ortho", axes=(-2, -1))


def inverse(Cf: np.ndarray, shape) -> np.ndarray:
    h, w, c = shape
    c_, nby, nbx, by, bx = Cf.shape
    B = sfft.idctn(Cf, type=2, norm="ortho", axes=(-2, -1))
    Xp = B.transpose(0, 1, 3, 2, 4).reshape(c, nby * by, nbx * bx).transpose(1, 2, 0)
    return Xp[:h, :w, :]


def encode(X: np.ndarray, colour_space: str, p: dict, ctx: EncodeContext) -> MathModel:
    h, w, c = X.shape
    block = p["block"]
    ret = p["retention"]
    if ret == "jpeg" and block != 8:
        raise ValueError("jpeg retention requires block = 8")
    Cf = ctx.cached("dct", {"block": block, "shape": X.shape}, lambda: {"C": forward(X, block)})["C"]
    _, nby, nbx, by, bx = Cf.shape
    model = MathModel(
        method="dct",
        representation="lossy_approximation",
        shape=X.shape,
        colour_space=colour_space,
        params=p,
        basis={
            "family": "dct-ii",
            "normalisation": "orthonormal",
            "block_shape": [by, bx],
            "grid": [nby, nbx],
            "padding": "reflect to block multiple, cropped on reconstruction",
            "index_layout": "flat over (channel, block_y, block_x, u, v)",
        },
    )
    mags = np.abs(Cf)
    if ret == "jpeg":
        tables = np.stack([jpeg_table(p["quality"], chroma=(colour_space == "ycbcr" and k > 0)) for k in range(c)])
        # JPEG level shift: samples in [0,255] minus 128 -> DCT of (255 f - 128)
        Cs = Cf * 255.0
        Cs[:, :, :, 0, 0] -= 128.0 * 8  # DC of a constant 128 block under orthonormal 8x8 DCT is 128*8
        q = np.rint(Cs / tables[:, None, None, :, :]).astype(np.int32)
        idx = np.flatnonzero(q)
        model.put_indices("index", idx, q.size)
        model.put_raw("q", q.ravel()[idx].astype(np.int16))
        model.put_raw("tables", tables.astype(np.uint8))
        kept_mask_vals = idx
    else:
        if ret == "zonal":
            uu, vv = np.meshgrid(np.arange(by), np.arange(bx), indexing="ij")
            zmask = np.broadcast_to((uu + vv) < p["zonal"], Cf.shape)
            idx = np.flatnonzero(zmask)
        elif p["allocation"] == "global":
            idx = select_indices(mags, ret, p["keep"], p["threshold"], p["energy"])
        else:
            per = Cf[0].size
            idx = np.concatenate([select_indices(mags[k], ret, p["keep"], p["threshold"], p["energy"]) + k * per for k in range(c)])
        idx = np.sort(idx)
        model.put_indices("index", idx, Cf.size)
        model.put_values("coef", Cf.ravel()[idx], p["precision"])
        kept_mask_vals = idx
    # per-frequency retention statistics (how often each (u,v) survives)
    uv = np.zeros((by, bx), np.int64)
    np.add.at(uv, np.unravel_index(kept_mask_vals % (by * bx), (by, bx)), 1)
    model.meta.update(
        {
            "total_coefficients": int(Cf.size),
            "energy_retained": energy_fraction(mags, kept_mask_vals) if ret != "jpeg" else None,
            "retention_by_frequency": uv.tolist() if by * bx <= 4096 else None,
        }
    )
    return model
