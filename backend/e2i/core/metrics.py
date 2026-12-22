"""Reconstruction quality metrics. All inputs are float arrays in [0, 1].

Nothing here estimates: every number is computed from the two pixel arrays and
the measured byte length of the serialised model.
"""

from __future__ import annotations

import math

import numpy as np
from skimage.metrics import structural_similarity


def mse(ref: np.ndarray, rec: np.ndarray) -> float:
    return float(np.mean((ref - rec) ** 2))


def mae(ref: np.ndarray, rec: np.ndarray) -> float:
    return float(np.mean(np.abs(ref - rec)))


def psnr(ref: np.ndarray, rec: np.ndarray, data_range: float = 1.0) -> float:
    m = mse(ref, rec)
    return math.inf if m == 0 else 10.0 * math.log10(data_range**2 / m)


def ssim(ref: np.ndarray, rec: np.ndarray) -> float:
    """SSIM (Wang et al. 2004): 11x11 Gaussian window, sigma 1.5, K1=.01, K2=.03.

    Colour images: mean of per-channel SSIM.
    """
    kw = dict(data_range=1.0, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
    side = min(ref.shape[0], ref.shape[1])
    if side < 11:  # Gaussian 11x11 window does not fit: uniform odd window instead
        kw = dict(data_range=1.0, win_size=max(3, side - (1 - side % 2)), use_sample_covariance=False)
    if ref.ndim == 3 and ref.shape[2] > 1:
        return float(structural_similarity(ref, rec, channel_axis=2, **kw))
    return float(structural_similarity(ref.squeeze(), rec.squeeze(), **kw))


def quality(ref: np.ndarray, rec: np.ndarray, quantise_8bit: bool = True) -> dict:
    """Full metric set. By default the reconstruction is rounded to 8 bits first,
    because that is what an exported image actually contains."""
    if ref.shape != rec.shape:
        raise ValueError(f"shape mismatch {ref.shape} vs {rec.shape}")
    rec = np.clip(rec, 0, 1)
    if quantise_8bit:
        rec = np.rint(rec * 255) / 255
        ref = np.rint(ref * 255) / 255
    m = mse(ref, rec)
    p = psnr(ref, rec)
    return {
        "mse": m,
        "rmse": math.sqrt(m),
        "mae": mae(ref, rec),
        "psnr": None if math.isinf(p) else p,
        "psnr_infinite": math.isinf(p),
        "ssim": ssim(ref, rec),
        "max_abs_error": float(np.max(np.abs(ref - rec))),
    }


def rate(model_bytes: int, shape: tuple[int, ...], coefficient_count: int, pixel_values: int | None = None) -> dict:
    h, w = shape[0], shape[1]
    c = shape[2] if len(shape) > 2 else 1
    raw = h * w * c  # 8-bit raster baseline
    values = pixel_values if pixel_values is not None else raw
    return {
        "model_bytes": int(model_bytes),
        "raw_bytes_8bit": int(raw),
        "compression_ratio": raw / model_bytes if model_bytes else None,
        "bits_per_pixel": model_bytes * 8.0 / (h * w),
        "coefficient_count": int(coefficient_count),
        "retained_coefficient_pct": 100.0 * coefficient_count / values,
    }


def error_maps(ref: np.ndarray, rec: np.ndarray) -> dict[str, np.ndarray]:
    diff = np.clip(rec, 0, 1) - ref
    return {"abs": np.abs(diff).mean(axis=2), "signed": diff.mean(axis=2)}
