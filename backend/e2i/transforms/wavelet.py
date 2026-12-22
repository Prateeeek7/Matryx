"""Discrete wavelet representation (multi-level 2D DWT, periodised boundary).

Model
-----
f_c = sum_k a_{J,k} phi_{J,k} + sum_{j=1..J} sum_{o in {H,V,D}} sum_k d^o_{j,k} psi^o_{j,k}

Periodisation makes the transform non-expansive (exactly H*W coefficients when the
dimensions are divisible by 2^J) and, for orthogonal families, orthonormal, so
discarding coefficients removes exactly their squared magnitude from the error.
"""

from __future__ import annotations

import numpy as np
import pywt

from ..core import numerics
from ..core.bases import slices_to_json
from ..core.model import MathModel
from .base import PRECISION_PARAM, EncodeContext, Param, energy_fraction, select_indices

ORTHOGONAL = ["haar", "db2", "db3", "db4", "db6", "db8", "sym4", "sym8", "coif2", "coif3"]
BIORTHOGONAL = ["bior2.2", "bior4.4"]

SCHEMA = [
    Param("wavelet", "choice", "db4", "Wavelet family (haar = db1; dbN = Daubechies with N vanishing moments).", options=ORTHOGONAL + BIORTHOGONAL),
    Param("level", "int", 4, "Decomposition levels (clipped to the maximum useful level).", 1, 8),
    Param("retention", "choice", "top_k", "Coefficient selection rule.", options=["top_k", "threshold", "energy"]),
    Param("keep", "float", 0.05, "Fraction of coefficients kept (top_k).", 1e-5, 1.0, log=True),
    Param("threshold", "float", 0.02, "Keep |d| >= threshold.", 0.0, 1e3),
    Param("energy", "float", 0.999, "Energy fraction retained (energy).", 0.5, 1.0),
    Param("thresholding", "choice", "hard", "hard keeps values; soft shrinks retained details by the cut-off.", options=["hard", "soft"]),
    Param("keep_approximation", "bool", True, "Always keep the coarsest approximation band."),
    Param("allocation", "choice", "global", "Budget shared across channels or equal per channel.", options=["global", "per_channel"]),
    Param("backend", "choice", "pywt", "pywt = PyWavelets C filter bank; native = this project's filter bank (orthogonal only).", options=["pywt", "native"]),
    PRECISION_PARAM,
]


def effective_level(shape, wavelet: str, level: int) -> int:
    w = pywt.Wavelet(wavelet)
    mx = pywt.dwt_max_level(min(shape[0], shape[1]), w.dec_len)
    return max(1, min(level, mx))


def _native_wavedec2(x, wavelet, level):
    w = pywt.Wavelet(wavelet)
    lo, hi = np.array(w.dec_lo), np.array(w.dec_hi)
    coeffs = []
    a = x
    for _ in range(level):
        if a.shape[0] % 2 or a.shape[1] % 2:
            raise ValueError("native backend needs dimensions divisible by 2^level")
        a, d = numerics.dwt2_periodic(a, lo, hi)
        coeffs.append(d)
    return [a] + coeffs[::-1]


def decompose(X: np.ndarray, wavelet: str, level: int, backend: str):
    arrs, slices = [], None
    for k in range(X.shape[2]):
        if backend == "native":
            if wavelet not in ORTHOGONAL:
                raise ValueError("native backend supports orthogonal wavelets only")
            coeffs = _native_wavedec2(X[:, :, k], wavelet, level)
        else:
            coeffs = pywt.wavedec2(X[:, :, k], wavelet, level=level, mode="periodization")
        arr, slices = pywt.coeffs_to_array(coeffs)
        arrs.append(arr)
    return np.stack(arrs), slices


def layout(shape, wavelet: str, level: int):
    """Coefficient-array layout (depends only on shape, wavelet and level)."""
    coeffs = pywt.wavedec2(np.zeros(shape[:2]), wavelet, level=level, mode="periodization")
    return pywt.coeffs_to_array(coeffs)[1]


def band_map(arr_shape, slices) -> np.ndarray:
    """Integer label per coefficient: 0 = approximation, then 3 per level (H,V,D), coarse to fine."""
    lab = np.zeros(arr_shape, dtype=np.int16)
    for j, d in enumerate(slices[1:], start=0):
        for o, key in enumerate(("da", "ad", "dd")):
            lab[d[key]] = 1 + 3 * j + o
    return lab


def encode(X: np.ndarray, colour_space: str, p: dict, ctx: EncodeContext) -> MathModel:
    level = effective_level(X.shape, p["wavelet"], p["level"])
    A = ctx.cached(
        "wavedec2",
        {"wavelet": p["wavelet"], "level": level, "backend": p["backend"], "shape": X.shape},
        lambda: {"A": decompose(X, p["wavelet"], level, p["backend"])[0]},
    )["A"]
    slices = layout(X.shape, p["wavelet"], level)
    slices_js = slices_to_json(slices)
    c, ah, aw = A.shape
    approx_mask = np.zeros((ah, aw), bool)
    approx_mask[slices[0]] = True
    forced_one = np.flatnonzero(approx_mask) if p["keep_approximation"] else np.array([], int)
    mags = np.abs(A)
    if p["allocation"] == "global":
        forced = np.concatenate([forced_one + k * ah * aw for k in range(c)]) if len(forced_one) else None
        idx = select_indices(mags, p["retention"], p["keep"], p["threshold"], p["energy"], forced=forced)
    else:
        idx = np.concatenate(
            [
                select_indices(mags[k], p["retention"], p["keep"], p["threshold"], p["energy"], forced=forced_one) + k * ah * aw
                for k in range(c)
            ]
        )
    vals = A.ravel()[idx].copy()
    if p["thresholding"] == "soft":
        is_detail = ~np.tile(approx_mask.ravel(), c)[idx]
        if is_detail.any():
            tau = float(np.min(np.abs(vals[is_detail])))
            vals[is_detail] = np.sign(vals[is_detail]) * np.maximum(np.abs(vals[is_detail]) - tau, 0)

    lab = band_map((ah, aw), slices)
    band_of = np.tile(lab.ravel(), c)[idx]
    nb = 1 + 3 * level
    kept_per_band = np.bincount(band_of, minlength=nb).tolist()
    total_per_band = (np.bincount(lab.ravel(), minlength=nb) * c).tolist()

    model = MathModel(
        method="wavelet",
        representation="lossy_approximation",
        shape=X.shape,
        colour_space=colour_space,
        params={**p, "effective_level": level},
        basis={
            "family": "wavelet",
            "wavelet": p["wavelet"],
            "orthogonal": p["wavelet"] in ORTHOGONAL,
            "boundary": "periodization",
            "layout": slices_js,
            "array_shape": [ah, aw],
            "bands": ["A"] + [f"{o}{level - j}" for j in range(level) for o in ("H", "V", "D")],
            "filters": {
                "dec_lo": list(pywt.Wavelet(p["wavelet"]).dec_lo),
                "dec_hi": list(pywt.Wavelet(p["wavelet"]).dec_hi),
            },
        },
    )
    model.put_indices("index", idx, A.size)
    model.put_values("coef", vals, p["precision"])
    model.meta.update(
        {
            "total_coefficients": int(A.size),
            "kept_per_band": kept_per_band,
            "total_per_band": total_per_band,
            "energy_retained": energy_fraction(mags, idx),
        }
    )
    return model
