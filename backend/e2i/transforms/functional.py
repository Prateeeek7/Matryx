"""Statistical and functional representations of the intensity / colour field.

All models are continuous functions of normalised coordinates (x, y) in [-1, 1]^2
(pixel centres), evaluated on the pixel grid by the decoder.

* gmm          – Gaussian mixture regression: a joint GMM over (x, y, colour);
                 the image is the conditional expectation E[colour | x, y].
* rbf          – Gaussian radial basis functions on a regular lattice, separable
                 ridge least squares.
* polynomial   – tensor-product Legendre polynomials, separable least squares.
* piecewise    – adaptive quadtree of low-order polynomial patches.
* interpolation– scattered colour samples + spatial interpolation.
"""

from __future__ import annotations

import numpy as np
from sklearn.mixture import GaussianMixture

from ..core.bases import gaussian_rbf_basis, leaf_design, legendre_basis, unit_coords
from ..core.model import MathModel
from .base import PRECISION_PARAM, EncodeContext, Param

# =============================================================== GMM regression
GMM_SCHEMA = [
    Param("components", "int", 32, "Number of Gaussian components K.", 1, 512),
    Param("colour_scale", "float", 1.0, "Weight of colour relative to position in the joint feature space.", 0.05, 10.0),
    Param("samples", "int", 30000, "Pixels sampled (seeded) for EM fitting.", 1000, 400000),
    Param("max_iter", "int", 200, "EM iterations.", 10, 2000),
    PRECISION_PARAM,
]


def _grid_coords(h, w):
    yy, xx = np.meshgrid(unit_coords(h), unit_coords(w), indexing="ij")
    return np.stack([xx.ravel(), yy.ravel()], axis=1)


def encode_gmm(X, colour_space, p, ctx: EncodeContext) -> MathModel:
    h, w, c = X.shape
    S = _grid_coords(h, w)
    V = X.reshape(-1, c) * p["colour_scale"]
    feats = np.hstack([S, V])
    rng = np.random.default_rng(ctx.seed)
    n = min(p["samples"], feats.shape[0])
    sample = feats[rng.choice(feats.shape[0], n, replace=False)]
    gmm = GaussianMixture(
        n_components=p["components"], covariance_type="full", max_iter=p["max_iter"], reg_covar=1e-6, random_state=ctx.seed, init_params="kmeans"
    )
    gmm.fit(sample)
    m = MathModel(
        method="gmm",
        representation="lossy_approximation",
        shape=X.shape,
        colour_space=colour_space,
        params=p,
        basis={
            "family": "gaussian-mixture-regression",
            "features": ["x", "y"] + [f"c{k}" for k in range(c)],
            "coordinates": "pixel centres mapped to [-1,1]",
            "form": "f(s) = sum_k gamma_k(s) [mu_c,k + S_cs,k S_ss,k^-1 (s - mu_s,k)] / colour_scale",
        },
    )
    m.put_values("weights", gmm.weights_, "float32" if not p["precision"].startswith("float") else p["precision"])
    m.put_values("means", gmm.means_, p["precision"])
    # store upper triangles of the covariance matrices (symmetric)
    d = gmm.means_.shape[1]
    iu = np.triu_indices(d)
    m.put_values("cov_upper", gmm.covariances_[:, iu[0], iu[1]], "float32" if not p["precision"].startswith("float") else p["precision"])
    m.meta.update({"converged": bool(gmm.converged_), "em_iterations": int(gmm.n_iter_), "log_likelihood_lower_bound": float(gmm.lower_bound_), "total_coefficients": int(X.size)})
    return m


# =============================================================== separable LS bases
def separable_ridge(By: np.ndarray, Bx: np.ndarray, F: np.ndarray, lam: float) -> np.ndarray:
    """argmin_W ||By W Bx^T - F||_F^2 + lam ||W||_F^2 via the SVDs of By and Bx."""
    Uy, sy, Vty = np.linalg.svd(By, full_matrices=False)
    Ux, sx, Vtx = np.linalg.svd(Bx, full_matrices=False)
    G = Uy.T @ F @ Ux
    S = np.outer(sy, sx)
    Z = S * G / (S * S + lam)
    return Vty.T @ Z @ Vtx


RBF_SCHEMA = [
    Param("centres_x", "int", 32, "Gaussian centres along x.", 2, 256),
    Param("centres_y", "int", 0, "Gaussian centres along y (0 = match aspect ratio).", 0, 256),
    Param("width", "float", 1.0, "Gaussian standard deviation in units of centre spacing.", 0.3, 4.0),
    Param("ridge", "float", 1e-4, "Tikhonov regularisation lambda.", 0.0, 10.0, log=True),
    PRECISION_PARAM,
]


def encode_rbf(X, colour_space, p, ctx) -> MathModel:
    h, w, c = X.shape
    kx = p["centres_x"]
    ky = p["centres_y"] or max(2, round(kx * h / w))
    Bx = gaussian_rbf_basis(w, kx, p["width"])
    By = gaussian_rbf_basis(h, ky, p["width"])
    W = np.stack([separable_ridge(By, Bx, X[:, :, k], p["ridge"]) for k in range(c)])
    m = MathModel(
        method="rbf",
        representation="lossy_approximation",
        shape=X.shape,
        colour_space=colour_space,
        params={**p, "centres_y_effective": ky},
        basis={
            "family": "gaussian-radial-basis-functions",
            "lattice": [ky, kx],
            "sigma_x": p["width"] * 2.0 / max(kx - 1, 1),
            "sigma_y": p["width"] * 2.0 / max(ky - 1, 1),
            "form": "f(x,y) = sum_ij w_ij exp(-(x-cx_j)^2/(2 sx^2) - (y-cy_i)^2/(2 sy^2))",
        },
    )
    m.put_values("weights", W, p["precision"])
    m.meta.update({"basis_functions": int(kx * ky), "condition_x": float(np.linalg.cond(Bx)), "condition_y": float(np.linalg.cond(By)), "total_coefficients": int(X.size)})
    return m


POLY_SCHEMA = [
    Param("degree_x", "int", 24, "Legendre degree along x.", 0, 200),
    Param("degree_y", "int", 24, "Legendre degree along y.", 0, 200),
    Param("ridge", "float", 0.0, "Tikhonov regularisation lambda.", 0.0, 10.0),
    PRECISION_PARAM,
]


def encode_polynomial(X, colour_space, p, ctx) -> MathModel:
    h, w, c = X.shape
    dx, dy = min(p["degree_x"], w - 1), min(p["degree_y"], h - 1)
    Bx, By = legendre_basis(w, dx), legendre_basis(h, dy)
    Cf = np.stack([separable_ridge(By, Bx, X[:, :, k], p["ridge"]) for k in range(c)])
    m = MathModel(
        method="polynomial",
        representation="lossy_approximation",
        shape=X.shape,
        colour_space=colour_space,
        params={**p, "degree_x_effective": dx, "degree_y_effective": dy},
        basis={"family": "legendre-tensor-product", "form": "f(x,y) = sum_{m<=Dy} sum_{n<=Dx} c_mn P_m(y) P_n(x)"},
    )
    m.put_values("coef", Cf, p["precision"])
    m.meta.update({"basis_functions": int((dx + 1) * (dy + 1)), "total_coefficients": int(X.size)})
    return m


# =============================================================== quadtree piecewise
PIECEWISE_SCHEMA = [
    Param("degree", "choice", 1, "Total polynomial degree per leaf (0 constant, 1 planar, 2 quadratic).", options=[0, 1, 2]),
    Param("tolerance", "float", 0.03, "Split a leaf while its RMS error exceeds this.", 0.001, 0.5, log=True),
    Param("min_size", "choice", 2, "Smallest leaf side.", options=[1, 2, 4, 8, 16]),
    Param("max_size", "choice", 32, "Root block side.", options=[8, 16, 32, 64, 128]),
    PRECISION_PARAM,
]


def encode_piecewise(X, colour_space, p, ctx) -> MathModel:
    h, w, c = X.shape
    R, mn, deg = p["max_size"], p["min_size"], p["degree"]
    if mn > R:
        raise ValueError("min_size must not exceed max_size")
    ph, pw = -(-h // R) * R, -(-w // R) * R
    Xp = np.pad(X, ((0, ph - h), (0, pw - w), (0, 0)), mode="reflect") if (ph, pw) != (h, w) else X
    leaves_pos, leaves_size, leaves_coef = [], [], []
    ys, xs = np.meshgrid(np.arange(0, ph, R), np.arange(0, pw, R), indexing="ij")
    pending = np.stack([ys.ravel(), xs.ravel()], axis=1)
    size = R
    while len(pending):
        A = leaf_design(size, deg)
        nb = A.shape[1] if size > 1 else 1
        A = A[:, :nb]
        pinv = np.linalg.pinv(A)
        oy = pending[:, 0][:, None, None] + np.arange(size)[None, :, None]
        ox = pending[:, 1][:, None, None] + np.arange(size)[None, None, :]
        blocks = Xp[oy, ox].reshape(len(pending), size * size, c)  # (n, s*s, c)
        coef = np.einsum("bp,npc->nbc", pinv, blocks)
        fit = np.einsum("pb,nbc->npc", A, coef)
        rmse = np.sqrt(np.mean((fit - blocks) ** 2, axis=(1, 2)))
        split = (rmse > p["tolerance"]) & (size // 2 >= mn)
        keep = ~split
        leaves_pos.append(pending[keep])
        leaves_size.append(np.full(keep.sum(), size))
        pad_coef = np.zeros((keep.sum(), c, 6))
        pad_coef[:, :, :nb] = coef[keep].transpose(0, 2, 1)
        leaves_coef.append(pad_coef)
        s2 = size // 2
        sp = pending[split]
        pending = np.concatenate([sp, sp + [0, s2], sp + [s2, 0], sp + [s2, s2]]) if len(sp) else np.zeros((0, 2), int)
        size = s2
    pos = np.concatenate(leaves_pos)
    sz = np.concatenate(leaves_size)
    nbasis = {0: 1, 1: 3, 2: 6}[deg]
    coef = np.concatenate(leaves_coef)[:, :, :nbasis]
    # size-1 leaves only need the constant term; keep the array rectangular for clarity
    m = MathModel(
        method="piecewise",
        representation="lossy_approximation",
        shape=X.shape,
        colour_space=colour_space,
        params=p,
        basis={
            "family": "piecewise-polynomial-quadtree",
            "leaf_basis": ["1", "x", "y", "x^2", "xy", "y^2"][:nbasis],
            "leaf_coordinates": "pixel centres of the leaf mapped to [-1,1]^2",
            "padded_shape": [ph, pw],
        },
    )
    m.put_raw("leaves", np.column_stack([pos, sz]).astype(np.uint16))
    m.put_values("coef", coef, p["precision"])
    m.meta.update({"leaf_count": int(len(sz)), "leaf_size_histogram": {int(s): int((sz == s).sum()) for s in np.unique(sz)}, "total_coefficients": int(X.size)})
    return m


# =============================================================== interpolation
INTERP_SCHEMA = [
    Param("sampling", "choice", "adaptive", "Sample placement: regular grid, uniform random, or gradient-adaptive.", options=["grid", "random", "adaptive"]),
    Param("samples", "int", 3000, "Number of colour samples.", 16, 200000),
    Param("method", "choice", "linear", "Interpolant (Delaunay linear / Clough-Tocher cubic / nearest / thin-plate RBF).", options=["linear", "cubic", "nearest", "thin_plate"]),
    PRECISION_PARAM,
]


def encode_interpolation(X, colour_space, p, ctx) -> MathModel:
    h, w, c = X.shape
    n = int(min(p["samples"], h * w))
    rng = np.random.default_rng(ctx.seed)
    border = []
    for t in np.linspace(0, 1, 9):
        border += [(0, t * (w - 1)), (h - 1, t * (w - 1)), (t * (h - 1), 0), (t * (h - 1), w - 1)]
    border = np.unique(np.rint(np.array(border)).astype(int), axis=0)
    if p["sampling"] == "grid":
        k = max(2, int(round(np.sqrt(n * w / h))))
        r = max(2, int(round(n / k)))
        yy, xx = np.meshgrid(np.rint(np.linspace(0, h - 1, r)), np.rint(np.linspace(0, w - 1, k)), indexing="ij")
        pts = np.stack([yy.ravel(), xx.ravel()], 1).astype(int)
    else:
        if p["sampling"] == "random":
            prob = np.ones(h * w)
        else:
            g = X.mean(axis=2)
            gy, gx = np.gradient(g)
            mag = np.hypot(gx, gy).ravel()
            prob = mag + 0.15 * mag.mean() + 1e-12
        prob = prob / prob.sum()
        flat = rng.choice(h * w, size=max(n - len(border), 1), replace=False, p=prob)
        pts = np.stack(np.unravel_index(flat, (h, w)), 1)
    pts = np.unique(np.vstack([pts, border]), axis=0)
    vals = X[pts[:, 0], pts[:, 1], :]
    m = MathModel(
        method="interpolation",
        representation="lossy_approximation",
        shape=X.shape,
        colour_space=colour_space,
        params=p,
        basis={"family": "scattered-data-interpolation", "interpolant": p["method"], "sample_coordinates": "integer pixel (row, col)"},
    )
    m.put_raw("points", pts.astype(np.uint16))
    m.put_values("values", vals, p["precision"])
    m.meta.update({"sample_count": int(len(pts)), "total_coefficients": int(X.size)})
    return m
