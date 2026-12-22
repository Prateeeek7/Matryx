"""Method catalogue: schemas, maturity labels, budget parameters for sweeps."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .transforms import curves, dct, fourier, functional, lowrank, raw, sparse, wavelet
from .transforms.base import Param


@dataclass
class MethodSpec:
    name: str
    title: str
    family: str
    status: str  # implemented | research_preview
    representation: str  # nominal representation class
    schema: list[Param]
    encode: Callable
    budget: str | None = None  # parameter swept in rate-distortion analysis
    budget_values: list = field(default_factory=list)
    budget_overrides: dict = field(default_factory=dict)  # params forced during a sweep
    summary: str = ""
    always_lossy: bool = False

    def to_json(self):
        return {
            "name": self.name,
            "title": self.title,
            "family": self.family,
            "status": self.status,
            "representation": self.representation,
            "summary": self.summary,
            "budget": self.budget,
            "budget_values": self.budget_values,
            "params": [p.to_json() for p in self.schema],
        }


_FRACTIONS = [0.002, 0.005, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.25, 0.4]

HYBRID_SCHEMA = [
    Param("base", "object", {"method": "svd", "params": {"rank": 8}}, "Base representation {method, params}."),
    Param("residual", "object", {"method": "wavelet", "params": {"keep": 0.02}}, "Representation of (image - base) {method, params}; linear transforms only."),
]

METHODS: dict[str, MethodSpec] = {}


def _reg(spec: MethodSpec):
    METHODS[spec.name] = spec


_reg(MethodSpec("fourier", "Fourier (2D FFT)", "frequency", "implemented", "lossy_approximation", fourier.SCHEMA, fourier.encode,
                "keep", _FRACTIONS, {"retention": "top_k"}, "Sparse subset of the 2D DFT; reconstruct by inverse FFT."))
_reg(MethodSpec("wavelet", "Discrete wavelet transform", "multiresolution", "implemented", "lossy_approximation", wavelet.SCHEMA, wavelet.encode,
                "keep", _FRACTIONS, {"retention": "top_k"}, "Multi-level 2D DWT (Haar, Daubechies, Symlets, Coiflets); hard/soft thresholding."))
_reg(MethodSpec("dct", "Discrete cosine transform", "frequency", "implemented", "lossy_approximation", dct.SCHEMA, dct.encode,
                "keep", _FRACTIONS, {"retention": "top_k"}, "Block or global orthonormal DCT-II, with zonal and JPEG-table quantisation modes."))
_reg(MethodSpec("svd", "Singular value decomposition", "low-rank", "implemented", "lossy_approximation", lowrank.SVD_SCHEMA, lowrank.encode_svd,
                "rank", [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96], {"rank_mode": "fixed"}, "Eckart-Young optimal rank-k approximation per channel."))
_reg(MethodSpec("pca", "Patch PCA (Karhunen-Loeve)", "low-rank", "implemented", "lossy_approximation", lowrank.PCA_SCHEMA, lowrank.encode_pca,
                "components", [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48], {}, "Principal components of non-overlapping patches."))
_reg(MethodSpec("gmm", "Gaussian mixture regression", "statistical", "implemented", "lossy_approximation", functional.GMM_SCHEMA, functional.encode_gmm,
                "components", [2, 4, 8, 16, 32, 64, 96, 128], {}, "Joint GMM over position and colour; image = E[colour | x, y]."))
_reg(MethodSpec("rbf", "Gaussian radial basis functions", "functional", "implemented", "lossy_approximation", functional.RBF_SCHEMA, functional.encode_rbf,
                "centres_x", [4, 8, 12, 16, 24, 32, 48, 64, 96], {"centres_y": 0}, "Lattice of Gaussians fitted by separable ridge least squares."))
_reg(MethodSpec("polynomial", "Legendre polynomial basis", "functional", "implemented", "lossy_approximation", functional.POLY_SCHEMA, functional.encode_polynomial,
                "degree_x", [2, 4, 8, 12, 16, 24, 32, 48, 64, 96], {"__tie__": "degree_y"}, "Tensor-product Legendre polynomials, least squares."))
_reg(MethodSpec("piecewise", "Piecewise polynomial (quadtree)", "functional", "implemented", "lossy_approximation", functional.PIECEWISE_SCHEMA, functional.encode_piecewise,
                "tolerance", [0.2, 0.12, 0.08, 0.05, 0.035, 0.025, 0.018, 0.012, 0.008], {}, "Adaptive quadtree of constant / planar / quadratic patches."))
_reg(MethodSpec("interpolation", "Spatial colour interpolation", "functional", "implemented", "lossy_approximation", functional.INTERP_SCHEMA, functional.encode_interpolation,
                "samples", [100, 250, 500, 1000, 2000, 4000, 8000, 16000], {}, "Scattered colour samples + Delaunay / Clough-Tocher / thin-plate interpolation."))
_reg(MethodSpec("curves", "Parametric curves (Bezier / spline)", "geometric", "implemented", "geometric_approximation", curves.SCHEMA, curves.encode,
                "tolerance", [8.0, 4.0, 2.0, 1.0, 0.5], {}, "Canny edges or colour-region boundaries fitted with Bezier, spline, polynomial or RDP polylines.",
                always_lossy=True))
_reg(MethodSpec("compressive_sensing", "Block compressive sensing", "sparse", "research_preview", "lossy_approximation", sparse.CS_SCHEMA, sparse.encode_cs,
                "ratio", [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5], {}, "Random Gaussian projections; L1 / OMP / basis-pursuit recovery in a DCT basis.",
                always_lossy=True))
_reg(MethodSpec("sparse_dictionary", "Sparse coding (overcomplete DCT)", "sparse", "research_preview", "lossy_approximation", sparse.DICT_SCHEMA, sparse.encode_dictionary,
                "sparsity", [1, 2, 3, 4, 6, 8, 12, 16], {"solver": "omp"}, "OMP / L1 sparse codes of patches over a redundant DCT dictionary."))
_reg(MethodSpec("raw", "Pixel baseline", "baseline", "implemented", "lossless_storage", raw.SCHEMA, raw.encode,
                None, [], {}, "Every sample stored. A baseline, not a compact formula."))
_reg(MethodSpec("hybrid", "Hybrid (base + residual)", "hybrid", "implemented", "lossy_approximation", HYBRID_SCHEMA, None,
                None, [], {}, "Any base representation plus a linear-transform model of its residual."))


def sweep_params(spec: MethodSpec, base: dict, value) -> dict:
    p = dict(base)
    for k, v in spec.budget_overrides.items():
        if k == "__tie__":
            p[v] = value
        else:
            p[k] = v
    p[spec.budget] = value
    return p


def catalogue() -> list[dict]:
    return [s.to_json() for s in METHODS.values()]


def budget_grid(spec: MethodSpec, n: int | None = None) -> list:
    vals = spec.budget_values
    if n is None or n >= len(vals):
        return list(vals)
    pick = np.unique(np.rint(np.linspace(0, len(vals) - 1, n)).astype(int))
    return [vals[i] for i in pick]
