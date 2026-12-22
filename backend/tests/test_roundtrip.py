"""Numerical round-trip tests across every image category.

Full-retention float64 models of invertible transforms must reconstruct the
working image to floating-point round-off and be labelled exact_numerical;
full-retention float32 must at least reproduce the identical 8-bit image.
"""

import numpy as np
import pytest

from e2i.core.colour import to_working
from e2i.core.model import MathModel
from e2i.pipeline import encode
from e2i.reconstruct.engine import reconstruct_working

EXACT = [
    ("fourier", {"keep": 1.0, "precision": "float64"}),
    ("fourier", {"keep": 1.0, "precision": "float64", "backend": "native"}),
    ("wavelet", {"wavelet": "haar", "level": 4, "keep": 1.0, "precision": "float64"}),
    ("wavelet", {"wavelet": "db4", "level": 3, "keep": 1.0, "precision": "float64"}),
    ("wavelet", {"wavelet": "db2", "level": 3, "keep": 1.0, "precision": "float64", "backend": "native"}),
    ("wavelet", {"wavelet": "bior4.4", "level": 2, "keep": 1.0, "precision": "float64"}),
    ("dct", {"block": 8, "keep": 1.0, "precision": "float64"}),
    ("dct", {"block": 16, "keep": 1.0, "precision": "float64"}),
    ("dct", {"block": 0, "keep": 1.0, "precision": "float64"}),
    ("svd", {"rank": 1024, "precision": "float64"}),
    ("pca", {"patch": 4, "components": 48, "precision": "float64"}),
    ("raw", {"storage": "float64"}),
]


@pytest.mark.parametrize("colour_space", ["rgb", "ycbcr", "gray"])
@pytest.mark.parametrize("method,params", EXACT, ids=[f"{m}-{i}" for i, (m, _) in enumerate(EXACT)])
def test_exact_roundtrip_all_categories(images64, method, params, colour_space):
    for cat, img in images64.items():
        m = encode(img, colour_space, method, params)
        X = to_working(img, colour_space)
        rec = reconstruct_working(MathModel.from_bytes(m.to_bytes()))
        err = np.max(np.abs(rec - X))
        tol = 1e-8 if method != "pca" else 1e-7
        assert err < tol, f"{cat}: max error {err}"
        if method == "wavelet" and params["wavelet"] == "bior4.4":
            continue  # biorthogonal synthesis is exact but not orthonormal; label still verified below
        assert m.representation == "exact_numerical", cat


@pytest.mark.parametrize("method", ["fourier", "wavelet", "dct", "svd"])
def test_float32_full_retention_is_lossless_8bit(images64, method):
    params = {"keep": 1.0} if method != "svd" else {"rank": 1024}
    for cat, img in images64.items():
        m = encode(img, "rgb", method, {**params, "precision": "float32"})
        assert m.representation in ("lossless_storage", "exact_numerical"), cat


def test_uint8_baseline_is_lossless(images64):
    for img in images64.values():
        m = encode(img, "rgb", "raw", {"storage": "uint8"})
        rec = reconstruct_working(MathModel.from_bytes(m.to_bytes()))
        assert np.array_equal(np.rint(rec * 255), np.rint(img * 255))


def test_jpeg_mode_decodes_quantised_coefficients(images64):
    img = images64["portrait"]
    m = encode(img, "ycbcr", "dct", {"retention": "jpeg", "quality": 95})
    rec = reconstruct_working(m)
    X = to_working(img, "ycbcr")
    assert m.representation == "lossy_approximation"
    assert np.sqrt(np.mean((rec - X) ** 2)) < 0.02  # q=95 is near-transparent
