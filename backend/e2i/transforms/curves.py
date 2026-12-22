"""Geometric representation: image structure as parametric planar curves.

Two extraction modes
--------------------
regions  colour quantisation (seeded k-means) -> per-colour region boundaries
         (OpenCV border following, outer contours + holes) -> fitted curves.
         Reconstruction fills the curves in painter's order (largest area first).
edges    Canny edge map (scikit-image) -> 8-connected pixel chains -> fitted
         curves. Reconstruction draws strokes; this is a line drawing, not a
         photograph, and is scored as such.

Curve models
------------
bezier      piecewise cubic Bezier, Schneider least-squares fit (error = tolerance px)
spline      cubic interpolating spline (periodic if closed) through RDP vertices
polynomial  Chebyshev series x(t), y(t) of fixed degree
polyline    Ramer-Douglas-Peucker simplified polygon
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import median_filter
from skimage.feature import canny
from sklearn.cluster import KMeans

from ..core import geometry as G
from ..core.model import MathModel
from .base import EncodeContext, Param

SCHEMA = [
    Param("mode", "choice", "regions", "regions: filled colour regions; edges: Canny edge strokes.", options=["regions", "edges"]),
    Param("curve_model", "choice", "bezier", "Parametric curve family.", options=["bezier", "spline", "polynomial", "polyline"]),
    Param("tolerance", "float", 1.0, "Curve-fitting tolerance in pixels (max deviation of the Bezier / spline fit; RDP epsilon for polylines).", 0.1, 20.0, log=True),
    Param("contour_smoothing", "float", 1.0, "Gaussian sigma (samples) applied to traced contours before fitting.", 0.0, 10.0),
    Param("colours", "int", 12, "Palette size for region extraction (k-means, seeded).", 2, 64),
    Param("label_smoothing", "choice", 3, "Median filter on the label map before tracing (0 = off).", options=[0, 3, 5, 7]),
    Param("min_area", "float", 6.0, "Discard region contours with smaller area (px^2).", 0.0, 10000.0),
    Param("canny_sigma", "float", 1.5, "Gaussian sigma of the Canny detector.", 0.3, 8.0),
    Param("canny_low", "float", 0.75, "Canny low hysteresis threshold (quantile of gradient magnitude).", 0.0, 0.99),
    Param("canny_high", "float", 0.9, "Canny high hysteresis threshold (quantile).", 0.01, 0.999),
    Param("min_length", "int", 10, "Discard edge chains shorter than this (pixels).", 2, 1000),
    Param("poly_degree", "int", 12, "Degree for the polynomial curve model.", 1, 60),
    Param("max_curves", "int", 5000, "Upper bound on stored curves (largest kept).", 1, 50000),
    Param("precision", "choice", "float32", "Precision of stored curve parameters.", options=["float64", "float32", "float16", "q16", "q12", "q10", "q8"]),
]

CURVE_TABLE_COLUMNS = ["label", "is_hole", "closed", "offset", "count"]


def fit_curve(pts: np.ndarray, closed: bool, p: dict) -> np.ndarray:
    """Return a flat float array of curve parameters (layout depends on curve_model)."""
    cm = p["curve_model"]
    pts = G.smooth_contour(pts, p["contour_smoothing"], closed)
    if cm == "bezier":
        return G.fit_bezier(pts, p["tolerance"], closed=closed).reshape(-1)
    if cm == "spline":
        return G.fit_spline_knots(pts, p["tolerance"], closed).reshape(-1)
    if cm == "polyline":
        return (G.rdp_closed(pts, p["tolerance"]) if closed else G.rdp(pts, p["tolerance"])).reshape(-1)
    loop = np.vstack([pts, pts[:1]]) if closed else pts
    return G.fit_polynomial_curve(loop, p["poly_degree"]).reshape(-1)


def _regions(X, p, ctx):
    h, w, c = X.shape
    feats = X.reshape(-1, c)
    def fit_palette():
        distinct = len(np.unique(np.rint(feats[:: max(1, len(feats) // 20000)] * 255), axis=0))
        k = KMeans(n_clusters=max(1, min(p["colours"], distinct)), n_init=4, random_state=ctx.seed).fit(feats)
        return {"centres": k.cluster_centers_, "labels": k.labels_.astype(np.int32)}

    km = ctx.cached("kmeans_palette", {"k": p["colours"], "shape": X.shape, "seed": ctx.seed}, fit_palette)
    labels = km["labels"].reshape(h, w)
    if p["label_smoothing"]:
        labels = median_filter(labels, size=p["label_smoothing"], mode="nearest")
    palette = km["centres"]
    areas = np.bincount(labels.ravel(), minlength=len(palette))
    order = np.argsort(-areas)
    curves = []  # (label, is_hole, closed, params, area)
    for lab in order:
        if areas[lab] == 0:
            continue
        mask = (labels == lab).astype(np.uint8)
        contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hier is None:
            continue
        for cnt, hh in zip(contours, hier[0]):
            if len(cnt) < 3:
                continue
            pts = cnt[:, 0, :].astype(np.float64)
            is_hole = hh[3] >= 0
            # border following returns boundary-pixel centres; move half a pixel away from the
            # region's pixels so the filled polygon covers whole pixels (outer grows, hole shrinks;
            # the region lies on a fixed side of the traversal, so one orientation serves both)
            pts = G.offset_closed(pts, 0.5, orientation=-1)
            # area of the pixel-edge polygon ~ pixel count (a 1-px-wide strip is not "area 0")
            area = abs(0.5 * float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])))
            if area < p["min_area"]:
                continue
            curves.append((int(lab), int(is_hole), 1, fit_curve(pts, True, p), area))
    return curves, palette, order, areas


def _edges(X, p):
    g = X.mean(axis=2)
    lo, hi = min(p["canny_low"], p["canny_high"] - 1e-3), p["canny_high"]
    e = canny(g, sigma=p["canny_sigma"], low_threshold=lo, high_threshold=hi, use_quantiles=True)
    chains = G.trace_edge_chains(e, p["min_length"])
    curves = []
    for ch in chains:
        closed = G.chain_is_closed(ch)
        curves.append((0, 0, int(closed), fit_curve(ch, closed, p), float(len(ch))))
    return curves, int(e.sum())


def encode(X: np.ndarray, colour_space: str, p: dict, ctx: EncodeContext) -> MathModel:
    h, w, c = X.shape
    m = MathModel(
        method="curves",
        representation="geometric_approximation",
        shape=X.shape,
        colour_space=colour_space,
        params=p,
        basis={
            "family": "parametric-planar-curves",
            "curve_model": p["curve_model"],
            "mode": p["mode"],
            "coordinates": "(x, y) pixel units, origin at top-left pixel centre",
            "parameter_layout": {
                "bezier": "count segments x 4 control points x (x, y)",
                "spline": "count interpolation knots x (x, y); chord-length parameter",
                "polyline": "count vertices x (x, y)",
                "polynomial": "2 x (degree+1) Chebyshev coefficients for x(t), y(t), t in [-1,1]",
            }[p["curve_model"]],
            "curve_table_columns": CURVE_TABLE_COLUMNS,
        },
    )
    if p["mode"] == "regions":
        curves, palette, order, areas = _regions(X, p, ctx)
        m.put_values("palette", palette, "float32")
        m.put_raw("draw_order", order.astype(np.uint8 if len(order) < 256 else np.uint16))
        extra = {"palette_size": int(len(palette)), "region_area_px": areas.tolist()}
    else:
        curves, edge_px = _edges(X, p)
        extra = {"edge_pixels": edge_px}
    # keep the largest curves if over budget, but preserve painter's order
    if len(curves) > p["max_curves"]:
        keep = np.sort(np.argsort([-cv[4] for cv in curves])[: p["max_curves"]])
        curves = [curves[i] for i in keep]
    table, data, off = [], [], 0
    stride = {"bezier": 8, "spline": 2, "polyline": 2, "polynomial": 2 * (p["poly_degree"] + 1)}[p["curve_model"]]
    for lab, hole, closed, prm, _ in curves:
        cnt = len(prm) // stride if p["curve_model"] != "polynomial" else 1
        table.append((lab, hole, closed, off, cnt))
        data.append(prm)
        off += len(prm)
    table = np.array(table, dtype=np.int32).reshape(-1, 5)
    m.put_raw("curve_table", table)
    m.put_values("curve_data", np.concatenate(data) if data else np.zeros(0), p["precision"])
    m.meta.update(
        {
            "curve_count": int(len(table)),
            "parameter_count": int(off),
            "closed_curves": int(table[:, 2].sum()) if len(table) else 0,
            "holes": int(table[:, 1].sum()) if len(table) else 0,
            "total_coefficients": int(X.size),
            **extra,
        }
    )
    return m
