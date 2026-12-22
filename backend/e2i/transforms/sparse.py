"""RESEARCH PREVIEW: sparse representation and compressive sensing.

compressive_sensing
    Block compressive sensing (Gan 2007). Each b x b block x (one channel) is
    observed only through m << b^2 random Gaussian projections y = Phi x. The
    model stores y and the seed of Phi - not the image, not its DCT. The decoder
    regenerates Phi and recovers x = Psi a by sparse recovery in the 2D-DCT basis
    Psi (FISTA / L1-regularised least squares, OMP, or LP basis pursuit).

sparse_dictionary
    Sparse coding of p x p patches over an overcomplete separable DCT dictionary
    (Elad & Aharon 2006): x_j ~= D a_j with ||a_j||_0 <= k (OMP) or an
    L1 penalty (FISTA). The dictionary is regenerated from its parameters.
"""

from __future__ import annotations

import numpy as np

from ..core.bases import gaussian_measurement_matrix, overcomplete_dct_dictionary
from ..core.model import MathModel
from ..core.solvers import fista, omp
from .base import PRECISION_PARAM, EncodeContext, Param

CS_SCHEMA = [
    Param("block", "choice", 16, "Block side b (signal dimension b^2 per channel).", options=[8, 16, 32]),
    Param("ratio", "float", 0.3, "Measurement ratio m / b^2.", 0.02, 1.0),
    Param("solver", "choice", "fista", "Recovery: fista (L1-regularised LS), omp, basis_pursuit (LP, block 8 only).", options=["fista", "omp", "basis_pursuit"]),
    Param("lam", "float", 0.0005, "L1 weight relative to ||A^T y||_inf (fista).", 1e-5, 0.5, log=True),
    Param("iterations", "int", 400, "FISTA iterations.", 10, 5000),
    Param("sparsity", "int", 16, "Non-zeros per block (omp).", 1, 512),
    Param("measurement_seed", "int", 0, "Seed of the Gaussian measurement matrix Phi (stored in the model).", 0, 2**31 - 1),
    PRECISION_PARAM,
]

DICT_SCHEMA = [
    Param("patch", "choice", 8, "Patch side p.", options=[4, 8, 16]),
    Param("atoms_per_dim", "int", 11, "1D atoms; dictionary has atoms_per_dim^2 atoms.", 4, 32),
    Param("solver", "choice", "omp", "omp (L0-constrained) or lasso (L1-penalised, FISTA).", options=["omp", "lasso"]),
    Param("sparsity", "int", 6, "Non-zeros per patch (omp).", 1, 256),
    Param("lam", "float", 0.01, "L1 weight relative to ||D^T x||_inf (lasso).", 1e-5, 0.9, log=True),
    Param("iterations", "int", 300, "FISTA iterations (lasso).", 10, 5000),
    PRECISION_PARAM,
]


def blocks_of(X: np.ndarray, b: int):
    """(H, W, C) -> (b*b, n_blocks) columns ordered (channel, block_y, block_x)."""
    h, w, c = X.shape
    ph, pw = -(-h // b) * b, -(-w // b) * b
    Xp = np.pad(X, ((0, ph - h), (0, pw - w), (0, 0)), mode="reflect") if (ph, pw) != (h, w) else X
    B = Xp.transpose(2, 0, 1).reshape(c, ph // b, b, pw // b, b).transpose(0, 1, 3, 2, 4).reshape(-1, b * b)
    return B.T, (ph // b, pw // b)


def unblock(cols: np.ndarray, b: int, grid, shape) -> np.ndarray:
    h, w, c = shape
    gy, gx = grid
    B = cols.T.reshape(c, gy, gx, b, b).transpose(0, 1, 3, 2, 4).reshape(c, gy * b, gx * b)
    return B.transpose(1, 2, 0)[:h, :w]


def encode_cs(X, colour_space, p, ctx: EncodeContext) -> MathModel:
    b = p["block"]
    if p["solver"] == "basis_pursuit" and b != 8:
        raise ValueError("basis_pursuit is only offered for block = 8 (LP size)")
    n = b * b
    mrows = max(1, int(round(p["ratio"] * n)))
    cols, grid = blocks_of(X, b)
    if p["solver"] == "basis_pursuit" and cols.shape[1] > 6000:
        raise ValueError("basis_pursuit limited to 6000 blocks; reduce image size or use fista")
    Phi = gaussian_measurement_matrix(mrows, n, p["measurement_seed"])
    Y = Phi @ cols
    m = MathModel(
        method="compressive_sensing",
        representation="lossy_approximation",
        shape=X.shape,
        colour_space=colour_space,
        params={**p, "measurements_per_block": mrows},
        basis={
            "family": "block-compressive-sensing",
            "measurement": "Phi in R^{m x b^2}, Phi_ij ~ N(0, 1/m), numpy PCG64 seeded",
            "sparsity_basis": "orthonormal 2D DCT-II",
            "grid": list(grid),
            "block_layout": "columns ordered (channel, block_y, block_x); pixels row-major",
        },
    )
    m.put_values("y", Y, p["precision"])
    m.meta.update({"blocks": int(cols.shape[1]), "measurement_count": int(Y.size), "total_coefficients": int(X.size)})
    return m


def encode_dictionary(X, colour_space, p, ctx) -> MathModel:
    b = p["patch"]
    cols, grid = blocks_of(X, b)
    D = overcomplete_dct_dictionary(b, p["atoms_per_dim"])
    if p["solver"] == "omp":
        A, info = omp(D, cols, p["sparsity"])
    else:
        lam = p["lam"] * np.max(np.abs(D.T @ cols), axis=0)
        A, info = fista(D, cols, lam, p["iterations"])
    A[np.abs(A) < 1e-12] = 0.0
    idx = np.flatnonzero(A)
    m = MathModel(
        method="sparse_dictionary",
        representation="lossy_approximation",
        shape=X.shape,
        colour_space=colour_space,
        params=p,
        basis={
            "family": "overcomplete-dct-dictionary",
            "atoms": int(D.shape[1]),
            "atom_dimension": int(D.shape[0]),
            "redundancy": float(D.shape[1] / D.shape[0]),
            "grid": list(grid),
            "index_layout": "flat over (atom, patch)",
        },
    )
    m.put_indices("index", idx, A.size)
    m.put_values("coef", A.ravel()[idx], p["precision"])
    m.meta.update({"patches": int(cols.shape[1]), "nonzeros": int(idx.size), "mean_nonzeros_per_patch": float(idx.size / cols.shape[1]), "solver_info": info, "total_coefficients": int(X.size)})
    return m
