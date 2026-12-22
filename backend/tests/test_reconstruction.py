"""Reconstruction consistency, monotonicity and Parseval accounting."""

import numpy as np
import pytest

from e2i.core.colour import to_working
from e2i.core.model import MathModel
from e2i.export import model_from_json, model_to_json
from e2i.pipeline import encode, run_experiment
from e2i.reconstruct.engine import reconstruct, reconstruct_from_bytes, reconstruct_working
from e2i.registry import METHODS

ALL_LOSSY = [
    ("fourier", {}), ("fourier", {"retention": "lowpass"}), ("fourier", {"retention": "energy", "energy": 0.99}),
    ("wavelet", {}), ("wavelet", {"thresholding": "soft"}), ("dct", {}), ("dct", {"retention": "zonal"}),
    ("dct", {"retention": "jpeg"}), ("svd", {"rank": 8}), ("svd", {"rank_mode": "energy"}), ("pca", {}),
    ("gmm", {"components": 6, "samples": 2000}), ("rbf", {"centres_x": 12}), ("polynomial", {"degree_x": 10, "degree_y": 10}),
    ("piecewise", {}), ("interpolation", {"samples": 400}), ("interpolation", {"samples": 300, "method": "cubic"}),
    ("curves", {}), ("curves", {"mode": "edges"}), ("curves", {"curve_model": "spline"}), ("curves", {"curve_model": "polynomial"}),
    ("compressive_sensing", {"block": 8, "ratio": 0.4}), ("sparse_dictionary", {"sparsity": 3}), ("hybrid", {}),
]


@pytest.mark.parametrize("method,params", ALL_LOSSY, ids=[f"{m}-{i}" for i, (m, _) in enumerate(ALL_LOSSY)])
def test_every_method_on_every_category(images64, method, params):
    for cat, img in images64.items():
        m = encode(img, "rgb", method, params)
        data = m.to_bytes()
        a, _ = reconstruct_from_bytes(data)
        b, _ = reconstruct_from_bytes(data)
        assert a.shape == img.shape or (a.shape[:2] == img.shape[:2]), cat
        assert np.all(np.isfinite(a)) and a.min() >= 0 and a.max() <= 1
        assert np.array_equal(a, b), f"{cat}: decoding is not deterministic"
        # JSON export reproduces the identical reconstruction
        c, _ = reconstruct(model_from_json(model_to_json(MathModel.from_bytes(data))))
        assert np.array_equal(a, c), cat


@pytest.mark.parametrize("method,budget,values", [
    ("fourier", "keep", [0.005, 0.02, 0.08, 0.3]),
    ("wavelet", "keep", [0.005, 0.02, 0.08, 0.3]),
    ("dct", "keep", [0.005, 0.02, 0.08, 0.3]),
    ("svd", "rank", [1, 4, 16, 48]),
    ("pca", "components", [1, 4, 12, 32]),
])
def test_quality_monotone_in_budget(portrait96, method, budget, values):
    mses = [run_experiment(portrait96, method, {budget: v, "precision": "float64"}, measure_memory=False)["mse"] for v in values]
    assert all(a >= b - 1e-12 for a, b in zip(mses, mses[1:])), mses


@pytest.mark.parametrize("method", ["fourier", "wavelet", "dct"])
def test_parseval_error_equals_discarded_energy(portrait96, method):
    """For orthonormal bases MSE = (discarded energy) / N exactly (before clipping)."""
    X = to_working(portrait96, "rgb")
    params = {"keep": 0.03, "precision": "float64"} | ({"wavelet": "db4"} if method == "wavelet" else {})
    m = encode(portrait96, "rgb", method, params)
    rec = reconstruct_working(m)
    mse = np.mean((rec - X) ** 2)
    total = np.sum(X**2)
    discarded = (1 - m.meta["energy_retained"]) * total
    assert mse * X.size == pytest.approx(discarded, rel=1e-6)


def test_progressive_options(portrait96):
    m = encode(portrait96, "rgb", "fourier", {"keep": 0.1})
    full = reconstruct_working(m)
    few = reconstruct_working(m, {"top_n": 10})
    X = to_working(portrait96, "rgb")
    assert np.mean((few - X) ** 2) > np.mean((full - X) ** 2)
    w = encode(portrait96, "rgb", "wavelet", {"keep": 1.0, "level": 4, "precision": "float64"})
    errs = [np.mean((reconstruct_working(w, {"levels": k}) - X) ** 2) for k in range(5)]
    assert all(a >= b for a, b in zip(errs, errs[1:])) and errs[-1] < 1e-20
    s = encode(portrait96, "rgb", "svd", {"rank": 20})
    assert np.mean((reconstruct_working(s, {"rank": 2}) - X) ** 2) > np.mean((reconstruct_working(s) - X) ** 2)


@pytest.mark.parametrize("method,params", [("gmm", {"components": 5, "samples": 2000}), ("curves", {}), ("interpolation", {"sampling": "random", "samples": 500}), ("pca", {})])
def test_seeded_methods_reproducible(portrait96, method, params):
    from e2i.transforms.base import EncodeContext

    a = encode(portrait96, "rgb", method, params, EncodeContext(seed=3)).to_bytes()
    b = encode(portrait96, "rgb", method, params, EncodeContext(seed=3)).to_bytes()
    ra, rb = reconstruct_from_bytes(a)[0], reconstruct_from_bytes(b)[0]
    assert np.array_equal(ra, rb)


def test_cs_measurement_matrix_is_regenerated_from_seed(portrait96):
    m = encode(portrait96, "gray", "compressive_sensing", {"block": 8, "ratio": 0.5, "measurement_seed": 11})
    assert "Phi" not in m.arrays and m.params["measurement_seed"] == 11
    rec, _ = reconstruct(m)
    m.params["measurement_seed"] = 12  # wrong matrix -> recovery must fail badly
    wrong, _ = reconstruct(m)
    ref = portrait96 @ np.array([0.299, 0.587, 0.114])
    e_ok = np.mean((rec[:, :, 0] - ref) ** 2)
    e_bad = np.mean((wrong[:, :, 0] - ref) ** 2)
    assert e_bad > 5 * e_ok


def test_registry_status_labels():
    assert METHODS["compressive_sensing"].status == "research_preview"
    assert METHODS["sparse_dictionary"].status == "research_preview"
    assert all(METHODS[m].status == "implemented" for m in ("fourier", "wavelet", "dct", "svd", "curves", "hybrid"))
