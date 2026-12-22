"""Low-rank representations: per-channel SVD and patch-space PCA.

SVD (Eckart-Young-Mirsky):
    f_c ~= sum_{i=1..k} sigma_i u_i v_i^T  is the best rank-k approximation in
    Frobenius and spectral norm.

Patch PCA:
    each non-overlapping p x p x C patch x_j ~= mu + W^T z_j, with W the top-n
    principal axes of the patch population (Karhunen-Loeve transform).
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA

from ..core.model import MathModel
from .base import PRECISION_PARAM, EncodeContext, Param

SVD_SCHEMA = [
    Param("rank_mode", "choice", "fixed", "fixed rank k, or smallest k reaching an energy fraction.", options=["fixed", "energy"]),
    Param("rank", "int", 20, "Retained rank k (fixed).", 1, 1024),
    Param("energy", "float", 0.99, "Fraction of sum(sigma^2) retained (energy).", 0.5, 1.0),
    PRECISION_PARAM,
]

PCA_SCHEMA = [
    Param("patch", "choice", 8, "Patch side length p.", options=[4, 8, 16]),
    Param("components", "int", 8, "Number of principal components n.", 1, 768),
    PRECISION_PARAM,
]


def full_svd(X: np.ndarray) -> dict:
    out = {}
    for k in range(X.shape[2]):
        U, S, Vt = np.linalg.svd(X[:, :, k], full_matrices=False)
        out[f"U{k}"], out[f"S{k}"], out[f"Vt{k}"] = U, S, Vt
    return out


def encode_svd(X: np.ndarray, colour_space: str, p: dict, ctx: EncodeContext) -> MathModel:
    h, w, c = X.shape
    full = ctx.cached("svd", {"shape": X.shape}, lambda: full_svd(X))
    model = MathModel(
        method="svd",
        representation="lossy_approximation",
        shape=X.shape,
        colour_space=colour_space,
        params=p,
        basis={"family": "singular-value-decomposition", "form": "f_c = U_k diag(S_k) V_k^T"},
    )
    ranks, energy, spectra = [], [], []
    kept_e = total_e = 0.0
    for k in range(c):
        S = full[f"S{k}"]
        e = np.cumsum(S**2) / np.sum(S**2) if np.sum(S**2) > 0 else np.ones_like(S)
        r = min(p["rank"], len(S)) if p["rank_mode"] == "fixed" else int(np.searchsorted(e, p["energy"]) + 1)
        r = max(1, min(r, len(S)))
        model.put_values(f"U{k}", full[f"U{k}"][:, :r], p["precision"])
        model.put_values(f"S{k}", S[:r], p["precision"] if p["precision"].startswith("float") else "float32")
        model.put_values(f"Vt{k}", full[f"Vt{k}"][:r, :], p["precision"])
        ranks.append(r)
        energy.append(float(e[r - 1]))
        kept_e += float(np.sum(S[:r] ** 2))
        total_e += float(np.sum(S**2))
        spectra.append(S.tolist())
    model.meta.update(
        {
            "ranks": ranks,
            "energy_retained_per_channel": energy,
            # Frobenius energy of the rank-k truncation over all channels (before quantisation)
            "energy_retained": kept_e / total_e if total_e > 0 else 1.0,
            "full_rank": int(min(h, w)),
            "singular_values": spectra,  # complete spectrum, for decay plots
            "total_coefficients": int(h * w * c),
        }
    )
    return model


def to_patches(X: np.ndarray, p: int):
    h, w, c = X.shape
    ph, pw = -(-h // p) * p, -(-w // p) * p
    Xp = np.pad(X, ((0, ph - h), (0, pw - w), (0, 0)), mode="reflect") if (ph, pw) != (h, w) else X
    P = Xp.reshape(ph // p, p, pw // p, p, c).transpose(0, 2, 1, 3, 4).reshape(-1, p * p * c)
    return P, (ph // p, pw // p)


def from_patches(P: np.ndarray, grid, p: int, shape) -> np.ndarray:
    h, w, c = shape
    gy, gx = grid
    X = P.reshape(gy, gx, p, p, c).transpose(0, 2, 1, 3, 4).reshape(gy * p, gx * p, c)
    return X[:h, :w]


def encode_pca(X: np.ndarray, colour_space: str, p: dict, ctx: EncodeContext) -> MathModel:
    P, grid = to_patches(X, p["patch"])
    d = P.shape[1]
    n = int(min(p["components"], d, P.shape[0]))
    pca = PCA(n_components=n, svd_solver="full", random_state=ctx.seed)
    Z = pca.fit_transform(P)
    full_var = ctx.cached(
        "pca_spectrum", {"patch": p["patch"], "shape": X.shape}, lambda: {"ev": np.linalg.svd(P - P.mean(0), compute_uv=False) ** 2 / (P.shape[0] - 1)}
    )["ev"]
    model = MathModel(
        method="pca",
        representation="lossy_approximation",
        shape=X.shape,
        colour_space=colour_space,
        params={**p, "components_effective": n},
        basis={
            "family": "principal-component-analysis",
            "form": "x_j = mu + Z_j W",
            "patch": p["patch"],
            "grid": list(grid),
            "patch_layout": "row-major (py, px, channel)",
            "dimension": d,
        },
    )
    model.put_values("mean", pca.mean_, "float32" if not p["precision"].startswith("float") else p["precision"])
    model.put_values("components", pca.components_, p["precision"])
    model.put_values("scores", Z, p["precision"])
    model.meta.update(
        {
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "variance_spectrum": (full_var / full_var.sum()).tolist() if full_var.sum() > 0 else [],
            "patches": int(P.shape[0]),
            "total_coefficients": int(X.size),
        }
    )
    return model
