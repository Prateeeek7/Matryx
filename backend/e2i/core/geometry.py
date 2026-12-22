"""Planar curve mathematics: simplification, fitting, evaluation and rasterisation.

Implemented from the literature (no tracing library is used for fitting):

* Ramer-Douglas-Peucker polyline simplification (Ramer 1972; Douglas & Peucker 1973)
* Least-squares piecewise cubic Bezier fitting with Newton-Raphson
  reparameterisation and recursive splitting (Schneider, Graphics Gems I, 1990)
* Chord-length parameterised cubic interpolating splines (periodic for closed curves)
* Chebyshev polynomial parametric curves x(t), y(t)
* Edge-pixel chain tracing for Canny maps

Coordinates are (x, y) in pixel units with the origin at the top-left pixel centre.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.interpolate import CubicSpline


# ------------------------------------------------------------------- RDP
def rdp(points: np.ndarray, epsilon: float) -> np.ndarray:
    """Iterative Ramer-Douglas-Peucker; returns the retained vertices."""
    pts = np.asarray(points, dtype=np.float64)
    return pts[rdp_indices(pts, epsilon)]


def rdp_indices(points: np.ndarray, epsilon: float) -> np.ndarray:
    """Indices of the vertices Ramer-Douglas-Peucker retains (ascending)."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 3 or epsilon <= 0:
        return np.arange(n)
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = pts[i], pts[j]
        seg = pts[i + 1 : j]
        ab = b - a
        L = np.hypot(*ab)
        if L < 1e-12:
            d = np.hypot(*(seg - a).T)
        else:
            d = np.abs(ab[0] * (seg[:, 1] - a[1]) - ab[1] * (seg[:, 0] - a[0])) / L
        k = int(np.argmax(d))
        if d[k] > epsilon:
            m = i + 1 + k
            keep[m] = True
            stack.append((i, m))
            stack.append((m, j))
    return np.flatnonzero(keep)


def rdp_closed(points: np.ndarray, epsilon: float) -> np.ndarray:
    """RDP for a closed curve: split at the two mutually farthest-ish vertices."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 4:
        return pts.copy()
    far = int(np.argmax(np.hypot(*(pts - pts[0]).T)))
    a = rdp(pts[: far + 1], epsilon)
    b = rdp(np.vstack([pts[far:], pts[:1]]), epsilon)
    return np.vstack([a[:-1], b[:-1]])


# ------------------------------------------------------------------- Bezier
def bezier_eval(ctrl: np.ndarray, t: np.ndarray) -> np.ndarray:
    """ctrl: (4, 2); t: (k,) -> (k, 2)."""
    t = t[:, None]
    mt = 1 - t
    return mt**3 * ctrl[0] + 3 * mt**2 * t * ctrl[1] + 3 * mt * t**2 * ctrl[2] + t**3 * ctrl[3]


def _bezier_d1(ctrl, t):
    t = t[:, None]
    mt = 1 - t
    return 3 * mt**2 * (ctrl[1] - ctrl[0]) + 6 * mt * t * (ctrl[2] - ctrl[1]) + 3 * t**2 * (ctrl[3] - ctrl[2])


def _bezier_d2(ctrl, t):
    t = t[:, None]
    return 6 * (1 - t) * (ctrl[2] - 2 * ctrl[1] + ctrl[0]) + 6 * t * (ctrl[3] - 2 * ctrl[2] + ctrl[1])


def _unit(v):
    n = np.hypot(*v)
    return v / n if n > 1e-12 else np.array([1.0, 0.0])


def _chord_param(pts):
    d = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    return d / d[-1] if d[-1] > 0 else np.linspace(0, 1, len(pts))


def _generate_bezier(pts, u, t1, t2):
    p0, p3 = pts[0], pts[-1]
    A1 = t1[None, :] * (3 * (1 - u) ** 2 * u)[:, None]
    A2 = t2[None, :] * (3 * (1 - u) * u**2)[:, None]
    c00 = np.sum(A1 * A1)
    c01 = np.sum(A1 * A2)
    c11 = np.sum(A2 * A2)
    base = bezier_eval(np.array([p0, p0, p3, p3]), u)
    tmp = pts - base
    x0 = np.sum(A1 * tmp)
    x1 = np.sum(A2 * tmp)
    det = c00 * c11 - c01 * c01
    seg = np.hypot(*(p3 - p0))
    eps = 1e-6 * seg
    if abs(det) > 1e-12:
        a1 = (x0 * c11 - x1 * c01) / det
        a2 = (c00 * x1 - c01 * x0) / det
    else:
        a1 = a2 = 0.0
    if a1 < eps or a2 < eps:
        a1 = a2 = seg / 3.0
    return np.array([p0, p0 + t1 * a1, p3 + t2 * a2, p3])


def _reparam(ctrl, pts, u):
    d = bezier_eval(ctrl, u) - pts
    q1 = _bezier_d1(ctrl, u)
    q2 = _bezier_d2(ctrl, u)
    num = np.sum(d * q1, axis=1)
    den = np.sum(q1 * q1 + d * q2, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        step = np.where(np.abs(den) > 1e-12, num / den, 0.0)
    return np.clip(u - step, 0, 1)


def _max_error(ctrl, pts, u):
    d = np.sum((bezier_eval(ctrl, u) - pts) ** 2, axis=1)
    k = int(np.argmax(d))
    return float(d[k]), k


def fit_bezier(points: np.ndarray, error: float, closed: bool = False, max_segments: int = 400) -> np.ndarray:
    """Schneider's algorithm. Returns control points with shape (segments, 4, 2).

    ``error`` is the maximum allowed Euclidean deviation (pixels) between any input
    sample and the fitted curve at its parameter value.
    """
    pts = np.asarray(points, dtype=np.float64)
    if closed:
        pts = np.vstack([pts, pts[:1]])
    # drop consecutive duplicates
    keep = np.concatenate([[True], np.any(np.abs(np.diff(pts, axis=0)) > 1e-9, axis=1)])
    pts = pts[keep]
    if len(pts) < 2:
        p = pts[0] if len(pts) else np.zeros(2)
        return np.array([[p, p, p, p]])
    err2 = error * error
    if closed and len(pts) > 3:
        t1 = _unit(pts[1] - pts[-2])
        t2 = -t1
    else:
        t1 = _unit(pts[1] - pts[0])
        t2 = _unit(pts[-2] - pts[-1])
    out: list[np.ndarray] = []
    stack = [(0, len(pts) - 1, t1, t2)]
    while stack:
        i, j, ta, tb = stack.pop()
        seg = pts[i : j + 1]
        if len(seg) == 2 or len(out) + len(stack) >= max_segments:
            dist = np.hypot(*(seg[-1] - seg[0])) / 3.0
            out.append(np.array([seg[0], seg[0] + ta * dist, seg[-1] + tb * dist, seg[-1]]))
            continue
        u = _chord_param(seg)
        ctrl = _generate_bezier(seg, u, ta, tb)
        e, k = _max_error(ctrl, seg, u)
        if e < err2:
            out.append(ctrl)
            continue
        # Newton-Raphson reparameterisation is attempted whenever the fit is within
        # max(4 eps^2, 9 px^2) - Schneider's 4 eps^2 alone splits needlessly at tight eps.
        if e < max(4 * err2, 9.0):
            best = (e, k, ctrl)
            for _ in range(20):
                u = _reparam(ctrl, seg, u)
                ctrl = _generate_bezier(seg, u, ta, tb)
                e, k = _max_error(ctrl, seg, u)
                if e < best[0]:
                    improved = (best[0] - e) / max(best[0], 1e-12)
                    best = (e, k, ctrl)
                    if e < err2 or improved < 1e-3:
                        break
                else:
                    break
            e, k, ctrl = best
            if e < err2:
                out.append(ctrl)
                continue
        k = int(np.clip(k, 1, len(seg) - 2))
        tc = _unit(seg[k - 1] - seg[k + 1])
        # push right half first so the left half is emitted first (stack is LIFO)
        stack.append((i + k, j, -tc, tb))
        stack.append((i, i + k, ta, tc))
    return np.stack(out)


def sample_bezier_path(ctrl: np.ndarray, per_segment: int = 12) -> np.ndarray:
    t = np.linspace(0, 1, per_segment, endpoint=False)
    pts = [bezier_eval(c, t) for c in ctrl]
    pts.append(ctrl[-1, 3:4])
    return np.vstack(pts)


def offset_closed(points: np.ndarray, d: float, miter_limit: float = 4.0, orientation: float | None = None) -> np.ndarray:
    """Offset a closed polygon by ``d`` along its outward normals (d > 0 grows it).

    Each vertex moves so that both adjacent edges shift by exactly ``d``
    (miter join: d (n1 + n2) / (1 + n1.n2)), limited to ``miter_limit * |d|``.
    Used to move OpenCV border-following contours, which pass through the
    centres of a region's boundary pixels, onto the pixel edges (d = 0.5).

    ``orientation`` fixes the sign of the polygon's signed area instead of
    measuring it; needed for degenerate contours (a 1-px-wide strip is traced
    out and back and has zero area). OpenCV keeps the region on the same side
    of the direction of travel for outer and hole contours alike, so
    ``orientation=-1`` moves every border-following contour away from its
    region's pixels.
    """
    P = np.asarray(points, dtype=np.float64)
    n = len(P)
    if n < 3 or d == 0:
        return P.copy()
    x, y = P[:, 0], P[:, 1]
    signed = float(orientation) if orientation else 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    if signed == 0:
        return P.copy()
    E = np.roll(P, -1, axis=0) - P  # edge i: P[i] -> P[i+1]
    L = np.linalg.norm(E, axis=1, keepdims=True)
    L[L == 0] = 1.0
    T = E / L
    # outward normal: rotate the tangent away from the interior (orientation from the signed area)
    N = np.column_stack([T[:, 1], -T[:, 0]]) * (1.0 if signed > 0 else -1.0)
    n_in, n_out = np.roll(N, 1, axis=0), N  # edges entering and leaving each vertex
    s = n_in + n_out
    denom = np.maximum(1.0 + np.sum(n_in * n_out, axis=1, keepdims=True), 1e-9)
    off = d * s / denom
    norm = np.linalg.norm(off, axis=1, keepdims=True)
    lim = miter_limit * abs(d)
    off = np.where(norm > lim, off * (lim / np.maximum(norm, 1e-12)), off)
    out = P + off
    # reversals (the trace turns back on itself, e.g. the tip of a 1-px strip): square cap,
    # two vertices pushed |d| past the tip on either side, instead of a collapsed point
    rev = np.flatnonzero(np.sum(n_in * n_out, axis=1) < -0.99)
    if rev.size:
        t_in = np.roll(T, 1, axis=0)[rev]
        a = P[rev] + d * n_in[rev] + abs(d) * t_in
        b = P[rev] + d * n_out[rev] + abs(d) * t_in
        pieces, start = [], 0
        for k, i in enumerate(rev):
            pieces += [out[start:i], a[k : k + 1], b[k : k + 1]]
            start = i + 1
        pieces.append(out[start:])
        out = np.vstack(pieces)
    return out


def polygon_coverage(polys: list[np.ndarray], h: int, w: int, supersample: int | None = None) -> np.ndarray:
    """Fractional pixel coverage of a set of closed polygons, even-odd rule.

    Coordinates are in pixel units with pixel centres at integers (pixel (r, c)
    spans [c-0.5, c+0.5] x [r-0.5, r+0.5]). The polygons are scan-converted
    exactly on an S x S supersampled grid (a sample is inside iff its centre is
    inside, half-open crossing rule, so shared edges are never counted twice)
    and box-averaged: coverage is quantised to 1/S^2, with no systematic bias.
    """
    S = supersample or int(max(2, min(8, 2048 // max(h, w, 1))))
    H, W = h * S, w * S
    xs, ys = [], []
    for P in polys:
        P = np.asarray(P, dtype=np.float64)
        if len(P) < 3:
            continue
        Q = (P + 0.5) * S - 0.5  # to supersampled pixel-centre coordinates
        xs.append((Q[:, 0], np.roll(Q[:, 0], -1)))
        ys.append((Q[:, 1], np.roll(Q[:, 1], -1)))
    if not xs:
        return np.zeros((h, w))
    x0 = np.concatenate([a for a, _ in xs]); x1 = np.concatenate([b for _, b in xs])
    y0 = np.concatenate([a for a, _ in ys]); y1 = np.concatenate([b for _, b in ys])
    keep = y0 != y1
    x0, x1, y0, y1 = x0[keep], x1[keep], y0[keep], y1[keep]
    lo, hi = np.minimum(y0, y1), np.maximum(y0, y1)
    j0 = np.clip(np.ceil(lo), 0, H).astype(np.int64)  # rows j with lo <= j < hi
    j1 = np.clip(np.ceil(hi), 0, H).astype(np.int64)
    cnt = np.maximum(j1 - j0, 0)
    if cnt.sum() == 0:
        return np.zeros((h, w))
    e = np.repeat(np.arange(len(cnt)), cnt)
    j = j0[e] + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    x = x0[e] + (j - y0[e]) * (x1[e] - x0[e]) / (y1[e] - y0[e])
    o = np.lexsort((x, j))
    j, x = j[o], x[o]
    # consecutive crossings on a row pair up (even-odd); samples i with x_a <= i < x_b are inside
    first = np.r_[True, j[1:] != j[:-1]]
    rank = np.arange(len(j)) - np.maximum.accumulate(np.where(first, np.arange(len(j)), 0))
    a = (rank % 2 == 0)
    a &= np.r_[j[1:] == j[:-1], False]
    ja, xa, xb = j[a], x[a], x[np.flatnonzero(a) + 1]
    diff = np.zeros((H, W + 1), np.int32)
    np.add.at(diff, (ja, np.clip(np.ceil(xa), 0, W).astype(np.int64)), 1)
    np.add.at(diff, (ja, np.clip(np.ceil(xb), 0, W).astype(np.int64)), -1)
    inside = np.cumsum(diff[:, :W], axis=1) > 0
    return inside.reshape(h, S, w, S).mean(axis=(1, 3))


def smooth_contour(points: np.ndarray, sigma: float, closed: bool) -> np.ndarray:
    """Gaussian smoothing of a sampled contour (removes the pixel staircase)."""
    if sigma <= 0 or len(points) < 5:
        return np.asarray(points, dtype=np.float64)
    from scipy.ndimage import gaussian_filter1d

    return gaussian_filter1d(np.asarray(points, dtype=np.float64), sigma, axis=0, mode="wrap" if closed else "nearest")


# ------------------------------------------------------------------- splines
def fit_spline_knots(points: np.ndarray, epsilon: float, closed: bool, max_rounds: int = 64) -> np.ndarray:
    """Interpolation points (knots) of a chord-length cubic spline that follows the contour.

    Starts from the RDP vertices, then repeatedly inserts, in every span whose spline
    deviates from the contour by more than ``epsilon``, the contour point of largest
    deviation. Deviation is measured at each contour point against the spline at the
    proportional arc-length position within its span (an upper bound on the distance to
    the curve). This makes ``epsilon`` a real bound, as it is for the Bezier fit: without
    it, a spline through only the corners of a thin region balloons into an ellipse.
    Terminates because a spline through every point has zero deviation at the points.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 4 or epsilon <= 0:
        return pts.copy()
    if closed:
        far = int(np.argmax(np.hypot(*(pts - pts[0]).T)))
        a = rdp_indices(pts[: far + 1], epsilon)
        b = far + rdp_indices(np.vstack([pts[far:], pts[:1]]), epsilon)
        idx = np.unique(np.concatenate([a, b[b < n]]))
    else:
        idx = rdp_indices(pts, epsilon)
    for _ in range(max_rounds):
        idx = _drop_repeated(pts, idx, closed)
        if len(idx) < 3:
            break
        dev, worst = _span_deviation(pts, idx, closed)
        add = worst[dev > epsilon]
        if add.size == 0:
            break
        idx = np.unique(np.concatenate([idx, add]))
    return pts[idx]


def _drop_repeated(pts, idx, closed):
    """Remove knots that coincide with the previous knot (zero-length chords)."""
    k = pts[idx]
    dup = np.zeros(len(k), dtype=bool)
    dup[1:] = np.hypot(*(k[1:] - k[:-1]).T) < 1e-9
    if closed and len(k) > 1 and np.hypot(*(k[-1] - k[0])) < 1e-9:
        dup[-1] = True
    return idx[~dup]


def _span_deviation(pts, idx, closed):
    """Max deviation of contour points from the spline per span, and where it occurs."""
    n = len(pts)
    knots = pts[idx]
    kk = np.vstack([knots, knots[:1]]) if closed else knots
    t = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(kk, axis=0).T))])
    cs = CubicSpline(t, kk, bc_type="periodic" if closed else "not-a-knot")
    ends = np.append(idx[1:], idx[0] + n) if closed else idx[1:]
    dev = np.zeros(len(ends))
    worst = np.zeros(len(ends), dtype=int)
    for s, (i0, i1) in enumerate(zip(idx[: len(ends)], ends)):
        if i1 - i0 < 2:
            continue
        seg = pts[np.arange(i0, i1 + 1) % n]
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(seg, axis=0).T))])
        if arc[-1] < 1e-12:
            continue
        u = t[s] + (t[s + 1] - t[s]) * arc / arc[-1]
        d = np.hypot(*(cs(u[1:-1]) - seg[1:-1]).T)
        k = int(np.argmax(d))
        dev[s], worst[s] = d[k], (i0 + 1 + k) % n
    return dev, worst


def spline_eval(knots: np.ndarray, closed: bool, samples: int) -> np.ndarray:
    pts = np.asarray(knots, dtype=np.float64)
    if len(pts) < 3:
        return pts
    if closed:
        pts = np.vstack([pts, pts[:1]])
    t = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    keep = np.concatenate([[True], np.diff(t) > 1e-9])
    pts, t = pts[keep], t[keep]
    if len(pts) < 3:
        return pts
    if closed and np.hypot(*(pts[-1] - pts[0])) > 1e-9:
        pts = np.vstack([pts, pts[:1]])
        t = np.append(t, t[-1] + np.hypot(*(pts[-1] - pts[-2])))
    cs = CubicSpline(t, pts, bc_type="periodic" if closed else "not-a-knot")
    return cs(np.linspace(0, t[-1], samples))


def spline_piece_coefficients(knots: np.ndarray, closed: bool) -> dict:
    """Per-piece polynomial coefficients S_i(s) = a + b(s-s_i) + c(s-s_i)^2 + d(s-s_i)^3."""
    pts = np.asarray(knots, dtype=np.float64)
    if closed:
        pts = np.vstack([pts, pts[:1]])
    t = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    keep = np.concatenate([[True], np.diff(t) > 1e-9])
    pts, t = pts[keep], t[keep]
    if len(pts) < 3:
        return {"breaks": t.tolist(), "coef_x": [], "coef_y": []}
    cs = CubicSpline(t, pts, bc_type="periodic" if closed and np.allclose(pts[0], pts[-1]) else "not-a-knot")
    c = cs.c  # (4, pieces, 2), highest power first
    return {"breaks": t.tolist(), "coef_x": c[::-1, :, 0].T.tolist(), "coef_y": c[::-1, :, 1].T.tolist()}


# ------------------------------------------------------------------- polynomial
def fit_polynomial_curve(points: np.ndarray, degree: int) -> np.ndarray:
    """Chebyshev coefficients (2, degree+1) for x(t), y(t), t in [-1, 1] by chord length."""
    pts = np.asarray(points, dtype=np.float64)
    t = _chord_param(pts) * 2 - 1
    deg = int(min(degree, max(len(pts) - 1, 1)))
    cx = C.chebfit(t, pts[:, 0], deg)
    cy = C.chebfit(t, pts[:, 1], deg)
    out = np.zeros((2, degree + 1))
    out[0, : deg + 1] = cx
    out[1, : deg + 1] = cy
    return out


def polynomial_eval(coef: np.ndarray, samples: int) -> np.ndarray:
    t = np.linspace(-1, 1, samples)
    return np.stack([C.chebval(t, coef[0]), C.chebval(t, coef[1])], axis=1)


# ------------------------------------------------------------------- edge chains
_NB = [(-1, 0), (0, 1), (1, 0), (0, -1), (-1, 1), (1, 1), (1, -1), (-1, -1)]


def trace_edge_chains(edges: np.ndarray, min_length: int = 8) -> list[np.ndarray]:
    """Link 8-connected edge pixels into open/closed chains of (x, y) points.

    Chains start at endpoints (one neighbour) so open edges are traced end to end;
    remaining pixels belong to loops and are traced from an arbitrary pixel.
    """
    e = edges.astype(bool).copy()
    h, w = e.shape
    pad = np.pad(e, 1)
    nb = sum(np.roll(np.roll(pad, dy, 0), dx, 1) for dy, dx in _NB)[1:-1, 1:-1] * e
    ys, xs = np.nonzero(e)
    order = np.argsort(nb[ys, xs] != 1, kind="stable")  # endpoints first
    visited = np.zeros_like(e)
    chains = []
    for idx in order:
        y0, x0 = ys[idx], xs[idx]
        if visited[y0, x0]:
            continue
        chain = [(x0, y0)]
        visited[y0, x0] = True
        y, x = y0, x0
        while True:
            nxt = None
            for dy, dx in _NB:
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and e[yy, xx] and not visited[yy, xx]:
                    nxt = (yy, xx)
                    break
            if nxt is None:
                break
            y, x = nxt
            visited[y, x] = True
            chain.append((x, y))
        if len(chain) >= min_length:
            chains.append(np.array(chain, dtype=np.float64))
    return chains


def chain_is_closed(chain: np.ndarray) -> bool:
    return len(chain) > 3 and np.max(np.abs(chain[0] - chain[-1])) <= 1.5
