"""Synthesis: one decoder per representation.

INDEPENDENCE CONTRACT: every function here takes a ``MathModel`` (and optional
progressive-reconstruction ``options``) and nothing else. This package imports
only e2i.core.{model, colour, bases, geometry, solvers, numerics}; it never
imports the transforms (encoders), the image I/O module, or the storage layer.
``tests/test_independence.py`` enforces this statically and by decoding in a
fresh interpreter from the archive bytes alone.
"""

from __future__ import annotations

import cv2
import numpy as np
import pywt
import scipy.fft as sfft
from scipy.interpolate import RBFInterpolator, griddata

from ..core import geometry as G
from ..core.bases import (
    dct2_basis_matrix,
    gaussian_measurement_matrix,
    gaussian_rbf_basis,
    leaf_design,
    legendre_basis,
    overcomplete_dct_dictionary,
    slices_from_json,
    unit_coords,
)
from ..core.model import MathModel
from ..core.solvers import basis_pursuit, fista, omp


def _hwc(arr_chw):
    return np.moveaxis(arr_chw, 0, 2)


def _top_n(values: np.ndarray, n: int | None, weights=None) -> np.ndarray:
    """Indices (into values) of the n largest-magnitude entries, or all."""
    if n is None or n >= values.size:
        return np.arange(values.size)
    score = np.abs(values) * (np.sqrt(weights) if weights is not None else 1)
    return np.sort(np.argpartition(-score, max(n - 1, 0))[: max(n, 0)])


# ----------------------------------------------------------------- Fourier
def decode_fourier(m: MathModel, options: dict | None = None) -> np.ndarray:
    o = options or {}
    h, w, c = m.shape
    wr = w // 2 + 1
    idx = m.indices("index")
    vals = m.values("F")
    if o.get("top_n") is not None or o.get("only") is not None:
        v = idx % wr
        mult = np.where((v == 0) | ((w % 2 == 0) & (v == wr - 1)), 1.0, 2.0)
        sel = np.asarray(o["only"]) if o.get("only") is not None else _top_n(vals, int(o["top_n"]), mult)
        idx, vals = idx[sel], vals[sel]
    F = np.zeros(c * h * wr, np.complex128)
    F[idx] = vals
    x = np.fft.irfft2(F.reshape(c, h, wr), s=(h, w), norm="ortho")
    return _hwc(x)


# ----------------------------------------------------------------- wavelet
def decode_wavelet(m: MathModel, options: dict | None = None) -> np.ndarray:
    o = options or {}
    h, w, c = m.shape
    ah, aw = m.basis["array_shape"]
    slices = slices_from_json(m.basis["layout"])
    A = np.zeros(c * ah * aw)
    idx, vals = m.indices("index"), m.values("coef")
    if o.get("top_n") is not None:
        sel = _top_n(vals, int(o["top_n"]))
        idx, vals = idx[sel], vals[sel]
    A[idx] = vals
    A = A.reshape(c, ah, aw)
    levels = o.get("levels")  # number of detail levels (coarse -> fine) to include
    out = []
    for k in range(c):
        coeffs = pywt.array_to_coeffs(A[k], slices, output_format="wavedec2")
        if levels is not None:
            for j in range(1 + int(levels), len(coeffs)):
                coeffs[j] = tuple(np.zeros_like(d) for d in coeffs[j])
        r = pywt.waverec2(coeffs, m.basis["wavelet"], mode="periodization")
        out.append(r[:h, :w])
    return np.stack(out, axis=2)


# ----------------------------------------------------------------- DCT
def decode_dct(m: MathModel, options: dict | None = None) -> np.ndarray:
    o = options or {}
    h, w, c = m.shape
    by, bx = m.basis["block_shape"]
    nby, nbx = m.basis["grid"]
    shape5 = (c, nby, nbx, by, bx)
    idx = m.indices("index")
    if m.params["retention"] == "jpeg":
        tables = m.raw("tables").astype(np.float64)
        q = m.raw("q").astype(np.float64)
        dense = np.zeros(int(np.prod(shape5)))
        dense[idx] = q
        Cs = dense.reshape(shape5) * tables[:, None, None, :, :]
        Cs[:, :, :, 0, 0] += 128.0 * 8
        Cf = Cs / 255.0
    else:
        vals = m.values("coef")
        if o.get("top_n") is not None:
            sel = _top_n(vals, int(o["top_n"]))
            idx, vals = idx[sel], vals[sel]
        dense = np.zeros(int(np.prod(shape5)))
        dense[idx] = vals
        Cf = dense.reshape(shape5)
    B = sfft.idctn(Cf, type=2, norm="ortho", axes=(-2, -1))
    X = B.transpose(0, 1, 3, 2, 4).reshape(c, nby * by, nbx * bx).transpose(1, 2, 0)
    return X[:h, :w, :]


# ----------------------------------------------------------------- SVD / PCA
def decode_svd(m: MathModel, options: dict | None = None) -> np.ndarray:
    o = options or {}
    h, w, c = m.shape
    out = np.zeros((h, w, c))
    for k in range(c):
        U, S, Vt = m.values(f"U{k}"), m.values(f"S{k}"), m.values(f"Vt{k}")
        r = len(S) if o.get("rank") is None else min(int(o["rank"]), len(S))
        out[:, :, k] = (U[:, :r] * S[:r]) @ Vt[:r]
    return out


def decode_pca(m: MathModel, options: dict | None = None) -> np.ndarray:
    o = options or {}
    h, w, c = m.shape
    p = m.basis["patch"]
    gy, gx = m.basis["grid"]
    W, Z, mu = m.values("components"), m.values("scores"), m.values("mean")
    n = W.shape[0] if o.get("components") is None else min(int(o["components"]), W.shape[0])
    P = Z[:, :n] @ W[:n] + mu
    X = P.reshape(gy, gx, p, p, c).transpose(0, 2, 1, 3, 4).reshape(gy * p, gx * p, c)
    return X[:h, :w]


# ----------------------------------------------------------------- functional
def decode_gmm(m: MathModel, options=None) -> np.ndarray:
    h, w, c = m.shape
    mu = m.values("means")
    K, d = mu.shape
    iu = np.triu_indices(d)
    cov = np.zeros((K, d, d))
    cu = m.values("cov_upper")
    cov[:, iu[0], iu[1]] = cu
    cov[:, iu[1], iu[0]] = cu
    pi = m.values("weights")
    yy, xx = np.meshgrid(unit_coords(h), unit_coords(w), indexing="ij")
    S = np.stack([xx.ravel(), yy.ravel()], 1)
    logr = np.zeros((S.shape[0], K))
    cond = np.zeros((S.shape[0], K, d - 2))
    for k in range(K):
        Sss, Scs = cov[k, :2, :2], cov[k, 2:, :2]
        inv = np.linalg.inv(Sss)
        diff = S - mu[k, :2]
        maha = np.einsum("ni,ij,nj->n", diff, inv, diff)
        logr[:, k] = np.log(max(pi[k], 1e-300)) - 0.5 * maha - 0.5 * np.log(np.linalg.det(Sss))
        cond[:, k, :] = mu[k, 2:] + diff @ (Scs @ inv).T
    logr -= logr.max(axis=1, keepdims=True)
    r = np.exp(logr)
    r /= r.sum(axis=1, keepdims=True)
    out = np.einsum("nk,nkc->nc", r, cond) / m.params["colour_scale"]
    return out.reshape(h, w, c)


def decode_rbf(m: MathModel, options=None) -> np.ndarray:
    h, w, c = m.shape
    ky, kx = m.basis["lattice"]
    Bx = gaussian_rbf_basis(w, kx, m.params["width"])
    By = gaussian_rbf_basis(h, ky, m.params["width"])
    W = m.values("weights")
    return np.stack([By @ W[k] @ Bx.T for k in range(c)], axis=2)


def decode_polynomial(m: MathModel, options=None) -> np.ndarray:
    o = options or {}
    h, w, c = m.shape
    Cf = m.values("coef")
    dy, dx = Cf.shape[1] - 1, Cf.shape[2] - 1
    if o.get("degree") is not None:
        d = int(o["degree"])
        Cf = Cf.copy()
        Cf[:, d + 1 :, :] = 0
        Cf[:, :, d + 1 :] = 0
    By, Bx = legendre_basis(h, dy), legendre_basis(w, dx)
    return np.stack([By @ Cf[k] @ Bx.T for k in range(c)], axis=2)


def decode_piecewise(m: MathModel, options=None) -> np.ndarray:
    h, w, c = m.shape
    ph, pw = m.basis["padded_shape"]
    deg = int(m.params["degree"])
    leaves = m.raw("leaves").astype(np.int64)
    coef = m.values("coef")
    out = np.zeros((ph, pw, c))
    for s in np.unique(leaves[:, 2]):
        sel = leaves[:, 2] == s
        A = leaf_design(int(s), deg)
        vals = np.einsum("pb,nbc->npc", A, coef[sel].transpose(0, 2, 1)).reshape(-1, s, s, c)
        oy = leaves[sel, 0][:, None, None] + np.arange(s)[None, :, None]
        ox = leaves[sel, 1][:, None, None] + np.arange(s)[None, None, :]
        out[oy, ox] = vals
    return out[:h, :w]


def decode_interpolation(m: MathModel, options=None) -> np.ndarray:
    h, w, c = m.shape
    pts = m.raw("points").astype(np.float64)
    vals = m.values("values")
    yy, xx = np.mgrid[0:h, 0:w]
    grid = np.stack([yy.ravel(), xx.ravel()], 1).astype(np.float64)
    meth = m.params["method"]
    if meth == "thin_plate":
        f = RBFInterpolator(pts, vals, kernel="thin_plate_spline", neighbors=min(32, len(pts)), smoothing=0.0)
        out = f(grid)
    else:
        out = griddata(pts, vals, grid, method=meth)
        bad = np.isnan(out).any(axis=1)
        if bad.any():
            out[bad] = griddata(pts, vals, grid[bad], method="nearest")
    return out.reshape(h, w, c)


# ----------------------------------------------------------------- geometry
def curve_polylines(m: MathModel) -> list[dict]:
    """Evaluate every stored curve to a dense polyline (also used for overlays)."""
    table = m.raw("curve_table")
    data = m.values("curve_data")
    cm = m.params["curve_model"]
    out = []
    for lab, hole, closed, off, cnt in table:
        if cm == "bezier":
            ctrl = data[off : off + 8 * cnt].reshape(cnt, 4, 2)
            pts = G.sample_bezier_path(ctrl, 10)
        elif cm == "spline":
            knots = data[off : off + 2 * cnt].reshape(cnt, 2)
            pts = G.spline_eval(knots, bool(closed), max(16, 6 * cnt))
        elif cm == "polyline":
            pts = data[off : off + 2 * cnt].reshape(cnt, 2)
        else:
            d = m.params["poly_degree"]
            coef = data[off : off + 2 * (d + 1)].reshape(2, d + 1)
            pts = G.polynomial_eval(coef, 200)
        out.append({"label": int(lab), "is_hole": bool(hole), "closed": bool(closed), "points": pts})
    return out


def decode_curves(m: MathModel, options=None) -> np.ndarray:
    h, w, c = m.shape
    shift = 4
    curves = curve_polylines(m)
    if m.params["mode"] == "edges":
        canvas = np.full((h, w), 255, np.uint8)
        for cv in curves:
            pts = np.rint(cv["points"] * (1 << shift)).astype(np.int32)
            cv2.polylines(canvas, [pts], cv["closed"], 0, 1, cv2.LINE_AA, shift)
        g = canvas.astype(np.float64) / 255.0
        return np.repeat(g[:, :, None], c, axis=2)
    palette = m.values("palette")
    order = m.raw("draw_order").astype(int)
    out = np.empty((h, w, c))
    out[:] = palette[order[0]]
    by_label: dict[int, list] = {}
    for cv in curves:
        by_label.setdefault(cv["label"], []).append(cv["points"])
    for lab in order:
        polys = by_label.get(int(lab))
        if not polys:
            continue
        # exact supersampled even-odd coverage (outer contours and holes of this label)
        a = G.polygon_coverage(polys, h, w)[:, :, None]
        out = out * (1 - a) + palette[lab][None, None, :] * a
    return out


# ----------------------------------------------------------------- sparse (preview)
def _blocks_back(cols, b, grid, shape):
    h, w, c = shape
    gy, gx = grid
    B = cols.T.reshape(c, gy, gx, b, b).transpose(0, 1, 3, 2, 4).reshape(c, gy * b, gx * b)
    return B.transpose(1, 2, 0)[:h, :w]


def decode_compressive_sensing(m: MathModel, options=None) -> np.ndarray:
    p = m.params
    b = p["block"]
    n = b * b
    Phi = gaussian_measurement_matrix(p["measurements_per_block"], n, p["measurement_seed"])
    Psi = dct2_basis_matrix(b)
    A = Phi @ Psi
    Y = m.values("y")
    if p["solver"] == "fista":
        lam = p["lam"] * np.max(np.abs(A.T @ Y), axis=0)
        alpha, info = fista(A, Y, lam, p["iterations"])
    elif p["solver"] == "omp":
        alpha, info = omp(A, Y, p["sparsity"])
    else:
        alpha, info = basis_pursuit(A, Y)
    m.meta["decoder_info"] = info
    return _blocks_back(Psi @ alpha, b, m.basis["grid"], m.shape)


def decode_sparse_dictionary(m: MathModel, options=None) -> np.ndarray:
    p = m.params
    b = p["patch"]
    D = overcomplete_dct_dictionary(b, p["atoms_per_dim"])
    gy, gx = m.basis["grid"]
    npatch = gy * gx * m.shape[2]
    A = np.zeros(D.shape[1] * npatch)
    A[m.indices("index")] = m.values("coef")
    return _blocks_back(D @ A.reshape(D.shape[1], npatch), b, m.basis["grid"], m.shape)


# ----------------------------------------------------------------- baseline / hybrid
def decode_raw(m: MathModel, options=None) -> np.ndarray:
    if m.params["storage"] == "uint8":
        return m.raw("pixels").astype(np.float64) / 255.0
    return m.values("pixels")


def decode_hybrid(m: MathModel, options=None) -> np.ndarray:
    from .engine import reconstruct_working

    return reconstruct_working(m.children["base"]) + reconstruct_working(m.children["residual"])


DECODERS = {
    "fourier": decode_fourier,
    "wavelet": decode_wavelet,
    "dct": decode_dct,
    "svd": decode_svd,
    "pca": decode_pca,
    "gmm": decode_gmm,
    "rbf": decode_rbf,
    "polynomial": decode_polynomial,
    "piecewise": decode_piecewise,
    "interpolation": decode_interpolation,
    "curves": decode_curves,
    "compressive_sensing": decode_compressive_sensing,
    "sparse_dictionary": decode_sparse_dictionary,
    "raw": decode_raw,
    "hybrid": decode_hybrid,
}
