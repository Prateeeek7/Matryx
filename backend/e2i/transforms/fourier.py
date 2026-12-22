"""Fourier-domain representation (2D DFT via FFT, real-input half plane).

Model
-----
f_c(y, x) = (1/sqrt(HW)) * sum_{(u,v) in K_c} m_{uv} |F_c(u,v)| cos(2 pi (u y / H + v x / W) + phi_c(u,v))

where F = rfft2(f) with orthonormal scaling, K_c is the retained coefficient set
and m_{uv} in {1, 2} is the Hermitian multiplicity of a half-plane bin.
"""

from __future__ import annotations

import numpy as np

from ..core import numerics
from ..core.model import MathModel
from .base import PRECISION_PARAM, EncodeContext, Param, energy_fraction, select_indices

SCHEMA = [
    Param(
        "retention",
        "choice",
        "top_k",
        "Coefficient selection: largest-|F| (top_k), absolute threshold, energy fraction, or radial frequency masks.",
        options=["top_k", "threshold", "energy", "lowpass", "highpass", "bandpass"],
    ),
    Param("keep", "float", 0.05, "Fraction of half-plane coefficients kept (top_k).", 1e-5, 1.0, log=True),
    Param("threshold", "float", 0.05, "Keep coefficients with |F| >= threshold (orthonormal scale).", 0.0, 1e4),
    Param("energy", "float", 0.999, "Fraction of spectral energy to retain (energy).", 0.5, 1.0),
    Param("radius_low", "float", 0.1, "Inner radius, fraction of Nyquist (highpass/bandpass).", 0.0, 1.5),
    Param("radius_high", "float", 0.25, "Outer radius, fraction of Nyquist (lowpass/bandpass).", 0.0, 1.5),
    Param("keep_dc", "bool", True, "Always retain the DC (mean) coefficient."),
    Param(
        "allocation",
        "choice",
        "global",
        "global: one budget shared by all channels (MSE-optimal); per_channel: same fraction in each channel.",
        options=["global", "per_channel"],
    ),
    Param("backend", "choice", "numpy", "numpy = pocketfft; native = this project's radix-2/Bluestein FFT.", options=["numpy", "native"]),
    PRECISION_PARAM,
]


def half_plane_weights(h: int, w: int) -> np.ndarray:
    wr = w // 2 + 1
    m = np.full((h, wr), 2.0)
    m[:, 0] = 1.0
    if w % 2 == 0:
        m[:, -1] = 1.0
    return m


def radial_frequency(h: int, w: int) -> np.ndarray:
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    return np.sqrt(fy**2 + fx**2) / 0.5


def rfft2_channels(X: np.ndarray, backend: str) -> np.ndarray:
    h, w, c = X.shape
    if backend == "native":
        full = np.stack([numerics.fft2(X[:, :, k]) for k in range(c)]) / np.sqrt(h * w)
        return full[:, :, : w // 2 + 1]
    return np.fft.rfft2(np.moveaxis(X, 2, 0), norm="ortho")


def encode(X: np.ndarray, colour_space: str, p: dict, ctx: EncodeContext) -> MathModel:
    h, w, c = X.shape
    F = ctx.cached("rfft2", {"backend": p["backend"], "shape": X.shape}, lambda: {"F": rfft2_channels(X, p["backend"])})["F"]
    wr = F.shape[2]
    weights = np.broadcast_to(half_plane_weights(h, w), F.shape)
    mags = np.abs(F)
    dc = np.arange(c) * h * wr  # flat index of (k, 0, 0)
    r = np.broadcast_to(radial_frequency(h, w), F.shape)

    ret = p["retention"]
    if ret in ("lowpass", "highpass", "bandpass"):
        if ret == "lowpass":
            mask = r <= p["radius_high"]
        elif ret == "highpass":
            mask = r > p["radius_low"]
        else:
            mask = (r > p["radius_low"]) & (r <= p["radius_high"])
        idx = np.flatnonzero(mask)
        if p["keep_dc"]:
            idx = np.union1d(idx, dc)
    elif p["allocation"] == "global":
        idx = select_indices(mags, ret, p["keep"], p["threshold"], p["energy"], weights, dc if p["keep_dc"] else None)
    else:
        per = h * wr
        parts = []
        for k in range(c):
            sub = select_indices(
                mags[k], ret, p["keep"], p["threshold"], p["energy"], weights[k], np.array([0]) if p["keep_dc"] else None
            )
            parts.append(sub + k * per)
        idx = np.concatenate(parts)
    idx = np.sort(idx)

    model = MathModel(
        method="fourier",
        representation="lossy_approximation",
        shape=X.shape,
        colour_space=colour_space,
        params=p,
        basis={
            "family": "fourier",
            "kernel": "exp(2*pi*i*(u*y/H + v*x/W))",
            "normalisation": "orthonormal (1/sqrt(HW))",
            "storage": "rfft2 half-plane; Hermitian symmetry supplies the other half",
            "index_layout": "flat over (channel, u in [0,H), v in [0, W//2])",
        },
    )
    model.put_indices("index", idx, F.size)
    model.put_values("F", F.ravel()[idx], p["precision"])
    per_channel = np.bincount(idx // (h * wr), minlength=c)
    model.meta.update(
        {
            "total_coefficients": int(F.size),
            "retained_per_channel": per_channel.tolist(),
            "energy_retained": energy_fraction(mags, idx, weights),
            "real_scalars_per_coefficient": 2,
        }
    )
    return model
