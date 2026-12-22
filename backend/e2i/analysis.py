"""Image-domain analysis used by the visualisation layer (spectra, decompositions,
distributions) and model-domain inspection (individual term contributions).

Analysis functions read the normalised image; inspection functions read a model.
Neither feeds the reconstruction engine.
"""

from __future__ import annotations

import numpy as np
import pywt
from scipy import stats
from sklearn.mixture import GaussianMixture

from .core.model import MathModel
from .reconstruct.decoders import decode_fourier


def _downsample(a: np.ndarray, max_side: int) -> np.ndarray:
    h, w = a.shape[:2]
    s = int(np.ceil(max(h, w) / max_side))
    if s <= 1:
        return a
    hh, ww = (h // s) * s, (w // s) * s
    return a[:hh, :ww].reshape(hh // s, s, ww // s, s, *a.shape[2:]).mean(axis=(1, 3))


def spectrum(X: np.ndarray, channel: int = 0, max_side: int = 256) -> dict:
    """Centred log-magnitude and phase spectra of one channel + radial power profile."""
    x = X[:, :, channel]
    h, w = x.shape
    F = np.fft.fftshift(np.fft.fft2(x, norm="ortho"))
    mag = np.abs(F)
    logmag = np.log10(mag + 1e-8)
    phase = np.angle(F)
    fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    r = np.sqrt(fy**2 + fx**2)
    bins = np.linspace(0, r.max(), 64)
    which = np.clip(np.digitize(r.ravel(), bins) - 1, 0, len(bins) - 2)
    power = np.bincount(which, weights=(mag**2).ravel(), minlength=len(bins) - 1)
    counts = np.bincount(which, minlength=len(bins) - 1)
    return {
        "log_magnitude": _downsample(logmag, max_side),
        "phase": phase if max(h, w) <= max_side else phase[:: int(np.ceil(h / max_side)), :: int(np.ceil(w / max_side))],
        "freq_y": fy.ravel().tolist(),
        "freq_x": fx.ravel().tolist(),
        "radial_frequency": ((bins[:-1] + bins[1:]) / 2).tolist(),
        "radial_power": (power / np.maximum(counts, 1)).tolist(),
        "shape": [h, w],
    }


def frequency_decomposition(X: np.ndarray, cutoff: float) -> dict:
    """Ideal radial split at ``cutoff`` (fraction of Nyquist): X = low + high exactly."""
    h, w, c = X.shape
    F = np.fft.fft2(np.moveaxis(X, 2, 0), norm="ortho")
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    mask = (np.sqrt(fy**2 + fx**2) / 0.5) <= cutoff
    low = np.real(np.fft.ifft2(F * mask, norm="ortho"))
    high = np.real(np.fft.ifft2(F * ~mask, norm="ortho"))
    e = np.sum(np.abs(F) ** 2)
    return {
        "low": np.moveaxis(low, 0, 2),
        "high": np.moveaxis(high, 0, 2),
        "low_energy_fraction": float(np.sum(np.abs(F * mask) ** 2) / e),
        "reconstruction_error": float(np.max(np.abs(np.moveaxis(low + high, 0, 2) - X))),
    }


def wavelet_mosaic(X: np.ndarray, wavelet: str = "db4", level: int = 3, channel: int = 0) -> dict:
    """Standard pyramid layout; each band normalised to its own max |coef| for display."""
    from .transforms.wavelet import effective_level

    level = effective_level(X.shape, wavelet, level)
    coeffs = pywt.wavedec2(X[:, :, channel], wavelet, level=level, mode="periodization")
    arr, slices = pywt.coeffs_to_array(coeffs)
    disp = np.zeros_like(arr)
    a = coeffs[0]
    disp[slices[0]] = (a - a.min()) / max(np.ptp(a), 1e-12)
    energies = [{"band": "A", "level": level, "energy": float(np.sum(a**2))}]
    for j, d in enumerate(slices[1:]):
        for key, name, band in zip(("da", "ad", "dd"), ("H", "V", "D"), coeffs[1 + j]):
            disp[d[key]] = np.abs(band) / max(np.abs(band).max(), 1e-12)
            energies.append({"band": name, "level": level - j, "energy": float(np.sum(band**2))})
    tot = sum(e["energy"] for e in energies)
    for e in energies:
        e["fraction"] = e["energy"] / tot if tot else 0
    boxes = [{"band": "A", "y": [slices[0][0].start, slices[0][0].stop], "x": [slices[0][1].start, slices[0][1].stop]}]
    for j, d in enumerate(slices[1:]):
        for key, name in zip(("da", "ad", "dd"), ("H", "V", "D")):
            boxes.append({"band": f"{name}{level - j}", "y": [d[key][0].start, d[key][0].stop], "x": [d[key][1].start, d[key][1].stop]})
    return {"mosaic": disp, "bands": energies, "boxes": boxes, "level": level, "wavelet": wavelet}


def singular_spectrum(X: np.ndarray) -> dict:
    out = []
    for k in range(X.shape[2]):
        s = np.linalg.svd(X[:, :, k], compute_uv=False)
        e = np.cumsum(s**2) / np.sum(s**2)
        out.append({"singular_values": s.tolist(), "cumulative_energy": e.tolist()})
    return {"channels": out}


def distributions(X: np.ndarray, colour_space_labels: list[str], components: int = 3, seed: int = 0) -> dict:
    """Per-channel intensity histograms with a fitted 1D Gaussian mixture density."""
    out = []
    grid = np.linspace(0, 1, 256)
    rng = np.random.default_rng(seed)
    for k in range(X.shape[2]):
        v = X[:, :, k].ravel()
        hist, edges = np.histogram(v, bins=64, range=(0, 1), density=True)
        sample = v if v.size <= 50000 else rng.choice(v, 50000, replace=False)
        g = GaussianMixture(components, random_state=seed).fit(sample[:, None])
        pdf = np.exp(g.score_samples(grid[:, None]))
        p = np.histogram(v, bins=256, range=(0, 1))[0] / v.size
        out.append(
            {
                "channel": colour_space_labels[k] if k < len(colour_space_labels) else str(k),
                "hist": hist.tolist(),
                "edges": edges.tolist(),
                "gmm_grid": grid.tolist(),
                "gmm_pdf": pdf.tolist(),
                "gmm": {"weights": g.weights_.tolist(), "means": g.means_.ravel().tolist(), "stds": np.sqrt(g.covariances_.ravel()).tolist()},
                "mean": float(v.mean()),
                "std": float(v.std()),
                "skewness": float(stats.skew(v)),
                "kurtosis": float(stats.kurtosis(v)),
                "entropy_bits": float(-np.sum(p[p > 0] * np.log2(p[p > 0]))),
            }
        )
    return {"channels": out}


# ------------------------------------------------------------------ model inspection
def fourier_terms(model: MathModel, n: int = 50, channel: int | None = None) -> list[dict]:
    """The n largest real cosine terms of a Fourier model (by contributed energy)."""
    h, w, c = model.shape
    wr = w // 2 + 1
    idx = model.indices("index")
    vals = model.values("F")
    ch, rem = np.divmod(idx, h * wr)
    u, v = np.divmod(rem, wr)
    mult = np.where((v == 0) | ((w % 2 == 0) & (v == wr - 1)), 1.0, 2.0)
    energy = mult * np.abs(vals) ** 2
    sel = np.arange(len(idx)) if channel is None else np.flatnonzero(ch == channel)
    order = sel[np.argsort(-energy[sel])][:n]
    total = energy.sum()
    out = []
    for i in order:
        uu = int(u[i]) if u[i] <= h // 2 else int(u[i]) - h
        out.append(
            {
                "term": int(i),
                "channel": int(ch[i]),
                "u": uu,
                "v": int(v[i]),
                "amplitude": float(mult[i] * np.abs(vals[i]) / np.sqrt(h * w)),
                "phase": float(np.angle(vals[i])),
                "multiplicity": int(mult[i]),
                "re": float(vals[i].real),
                "im": float(vals[i].imag),
                "energy_fraction": float(energy[i] / total) if total else 0.0,
            }
        )
    return out


def fourier_term_image(model: MathModel, term: int) -> np.ndarray:
    """Contribution of one stored coefficient: a single 2D sinusoid (working space)."""
    return decode_fourier(model, {"only": [term]})
