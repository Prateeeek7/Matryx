"""Curve fitting, metrics, input validation and numerical stability."""

import io
import math

import numpy as np
import pytest
from PIL import Image

from e2i.core import geometry as G
from e2i.core import metrics
from e2i.core.image import ImageValidationError, decode_upload, normalise
from e2i.core.model import MathModel
from e2i.pipeline import encode
from e2i.reconstruct.engine import reconstruct_working


# ------------------------------------------------------------------ geometry
def test_rdp_collinear_and_corner():
    line = np.column_stack([np.linspace(0, 10, 50), np.zeros(50)])
    assert len(G.rdp(line, 0.01)) == 2
    corner = np.vstack([np.column_stack([np.arange(11), np.zeros(11)]), np.column_stack([np.full(10, 10), np.arange(1, 11)])])
    s = G.rdp(corner, 0.1)
    assert len(s) == 3 and np.allclose(s[1], [10, 0])


def test_bezier_fit_recovers_cubic():
    ctrl = np.array([[0, 0], [10, 30], [40, 30], [50, 0]], float)
    pts = G.bezier_eval(ctrl, np.linspace(0, 1, 200))
    fit = G.fit_bezier(pts, 0.05)
    assert len(fit) == 1
    assert np.max(np.abs(fit[0] - ctrl)) < 0.5


@pytest.mark.parametrize("tol", [0.25, 1.0, 3.0])
def test_bezier_fit_respects_tolerance(tol):
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    pts = np.column_stack([60 + 40 * np.cos(t) + 6 * np.cos(5 * t), 60 + 30 * np.sin(t)])
    fit = G.fit_bezier(pts, tol, closed=True)
    dense = G.sample_bezier_path(fit, 200)
    d = np.min(np.hypot(pts[:, None, 0] - dense[None, :, 0], pts[:, None, 1] - dense[None, :, 1]), axis=1)
    assert d.max() <= tol * 1.05 + 0.05


def test_closed_spline_interpolates_knots():
    t = np.linspace(0, 2 * np.pi, 9, endpoint=False)
    knots = np.column_stack([np.cos(t), np.sin(t)]) * 20 + 30
    curve = G.spline_eval(knots, True, 2000)
    for k in knots:
        assert np.min(np.hypot(*(curve - k).T)) < 0.05
    r = np.hypot(*(curve - 30).T)
    assert np.max(np.abs(r - 20)) < 0.2  # periodic cubic spline of a circle


def test_polynomial_curve_of_circle():
    t = np.linspace(0, 2 * np.pi, 300)
    pts = np.column_stack([np.cos(t), np.sin(t)]) * 10
    co = G.fit_polynomial_curve(pts, 14)
    ev = G.polynomial_eval(co, 300)
    assert np.max(np.abs(np.hypot(*ev.T) - 10)) < 0.01


def test_edge_chain_tracing():
    e = np.zeros((20, 20), bool)
    e[5, 2:18] = True
    chains = G.trace_edge_chains(e, 2)
    assert len(chains) == 1 and len(chains[0]) == 16 and not G.chain_is_closed(chains[0])


# ------------------------------------------------------------------ metrics
def test_metrics_known_values():
    ref = np.zeros((10, 10, 1))
    rec = np.full((10, 10, 1), 0.1)
    q = metrics.quality(ref, rec, quantise_8bit=False)
    assert q["mse"] == pytest.approx(0.01)
    assert q["psnr"] == pytest.approx(20.0)
    assert q["mae"] == pytest.approx(0.1)
    same = metrics.quality(ref, ref)
    assert same["psnr"] is None and same["psnr_infinite"] and same["ssim"] == pytest.approx(1.0)


def test_rate_accounting():
    r = metrics.rate(1000, (100, 100, 3), 3000)
    assert r["compression_ratio"] == pytest.approx(30.0)
    assert r["bits_per_pixel"] == pytest.approx(0.8)
    assert r["retained_coefficient_pct"] == pytest.approx(10.0)


# ------------------------------------------------------------------ image input
def _png(arr, mode=None):
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, "PNG")
    return buf.getvalue()


def test_upload_validation():
    with pytest.raises(ImageValidationError):
        decode_upload(b"")
    with pytest.raises(ImageValidationError):
        decode_upload(b"not an image at all" * 10)
    with pytest.raises(ImageValidationError):
        decode_upload(_png(np.zeros((4, 4), np.uint8)))
    img = decode_upload(_png(np.zeros((32, 40, 3), np.uint8)))
    assert img.size == (40, 32)


def test_normalisation_steps():
    rgba = np.zeros((50, 70, 4), np.uint8)
    rgba[..., 3] = 0  # fully transparent -> white
    n = normalise(Image.open(io.BytesIO(_png(rgba))), max_dim=64, align=8)
    assert n.shape == (40, 64, 3) or n.shape[0] % 8 == 0
    assert np.allclose(n.pixels, 1.0)
    assert "alpha_composite_white" in n.steps
    g = normalise(np.full((30, 30), 128, np.uint8), max_dim=64, align=8)
    assert g.shape == (24, 24, 1) and g.is_gray
    big = normalise(np.zeros((900, 300, 3), np.uint8), max_dim=128, align=16)
    assert max(big.shape[:2]) <= 128 and big.shape[0] % 16 == 0 and big.shape[1] % 16 == 0
    with pytest.raises(ImageValidationError):
        normalise(np.zeros((32, 32), np.uint8), max_dim=4096)


def test_sixteen_bit_input():
    a = (np.arange(64 * 64).reshape(64, 64) * 16).astype(np.uint16)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "PNG")
    n = normalise(decode_upload(buf.getvalue()), max_dim=64)
    assert n.pixels.max() == pytest.approx(1.0) and n.pixels.min() == 0.0


# ------------------------------------------------------------------ stability
STABILITY = [("fourier", {}), ("wavelet", {}), ("dct", {}), ("svd", {"rank": 4}), ("pca", {}), ("rbf", {"width": 4.0, "ridge": 0.0}),
             ("polynomial", {"degree_x": 60, "degree_y": 60}), ("piecewise", {"degree": 2}), ("gmm", {"components": 3, "samples": 1000}),
             ("interpolation", {"samples": 100}), ("curves", {}), ("compressive_sensing", {"block": 8}), ("sparse_dictionary", {})]


@pytest.mark.parametrize("method,params", STABILITY, ids=[m for m, _ in STABILITY])
@pytest.mark.parametrize("kind", ["constant", "tiny", "noise"])
def test_degenerate_inputs_stay_finite(method, params, kind, rng):
    img = {"constant": np.full((32, 32, 3), 0.37), "tiny": rng.random((16, 16, 3)), "noise": rng.random((32, 48, 1))}[kind]
    m = MathModel.from_bytes(encode(img, "rgb", method, params).to_bytes())
    rec = reconstruct_working(m)
    assert rec.shape == img.shape and np.all(np.isfinite(rec))
    if kind == "constant" and method in ("fourier", "wavelet", "dct", "svd", "polynomial", "piecewise"):
        assert np.max(np.abs(rec - 0.37)) < 1e-5


def test_coarse_quantisation_finite(portrait96):
    for prec in ("q4", "q6", "float16"):
        m = encode(portrait96, "rgb", "wavelet", {"keep": 0.05, "precision": prec})
        assert np.all(np.isfinite(reconstruct_working(m)))


def test_engine_rejects_non_finite():
    m = MathModel("raw", "lossless_storage", (2, 2, 1), "gray", {"storage": "float64"})
    m.put_values("pixels", np.array([[[0.0], [math.nan]], [[0.0], [0.0]]]), "float64")
    with pytest.raises(FloatingPointError):
        reconstruct_working(m)


def test_param_validation():
    with pytest.raises(ValueError):
        encode(np.zeros((16, 16, 1)), "gray", "fourier", {"keep": 2.0})
    with pytest.raises(ValueError):
        encode(np.zeros((16, 16, 1)), "gray", "fourier", {"bogus": 1})
    with pytest.raises(ValueError):
        encode(np.zeros((16, 16, 1)), "gray", "dct", {"retention": "jpeg", "block": 16})
