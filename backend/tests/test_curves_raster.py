"""Region-curve geometry: contours on pixel edges and unbiased polygon rasterisation.

Regression for two biases that compounded: OpenCV border following returns the
centres of a region's boundary pixels (regions shrank by half a pixel), and
anti-aliased cv2.fillPoly bleeds roughly half a pixel outside a polygon.
"""

import numpy as np
import pytest

from e2i.core import geometry as G
from e2i.pipeline import encode, evaluate


def test_offset_square_both_orientations():
    sq = np.array([[0, 0], [0, 1], [0, 2], [1, 2], [2, 2], [2, 1], [2, 0], [1, 0]], float)
    for P in (sq, sq[::-1]):
        Q = G.offset_closed(P, 0.5)
        assert Q[:, 0].min() == pytest.approx(-0.5) and Q[:, 0].max() == pytest.approx(2.5)
        assert Q[:, 1].min() == pytest.approx(-0.5) and Q[:, 1].max() == pytest.approx(2.5)


def test_offset_degenerate_strip_gets_unit_width():
    # out-and-back trace of a 1-px horizontal line: zero signed area
    line = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [2, 0], [1, 0]], float)
    Q = G.offset_closed(line, 0.5, orientation=-1)
    assert np.ptp(Q[:, 1]) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "poly,area",
    [
        ([[1.5, 1.5], [1.5, 4.5], [4.5, 4.5], [4.5, 1.5]], 9.0),  # on pixel edges
        ([[1.0, 1.0], [1.0, 4.0], [4.0, 4.0], [4.0, 1.0]], 9.0),  # through pixel centres
        ([[0.25, 0.25], [0.25, 3.75], [5.25, 3.75], [5.25, 0.25]], 17.5),
    ],
)
def test_polygon_coverage_area(poly, area):
    c = G.polygon_coverage([np.array(poly)], 8, 8, supersample=8)
    assert c.sum() == pytest.approx(area, abs=0.05)
    assert c.min() >= 0 and c.max() <= 1


def test_polygon_coverage_even_odd_hole():
    frame = np.array([[-0.5, -0.5], [7.5, -0.5], [7.5, 7.5], [-0.5, 7.5]])
    hole = np.array([[1.5, 1.5], [1.5, 5.5], [5.5, 5.5], [5.5, 1.5]])
    c = G.polygon_coverage([frame, hole], 8, 8)
    assert c.sum() == pytest.approx(48.0)
    assert c[2:6, 2:6].max() == 0


def test_piecewise_constant_regions_reconstruct_exactly():
    X = np.zeros((64, 64, 1))
    X[10:30, 12:40] = 1.0
    X[40:60, 5:20] = 0.5
    X[15:25, 20:30] = 0.25  # island inside a region (hole + nested region)
    m = encode(X, "rgb", "curves", {"curve_model": "polyline", "tolerance": 0.3, "contour_smoothing": 0, "label_smoothing": 0, "min_area": 0})
    ev = evaluate(m.to_bytes(), X)
    assert ev["quality"]["psnr"] is None and ev["quality"]["psnr_infinite"]  # identical 8-bit image


def test_one_pixel_strips_are_kept():
    X = np.zeros((48, 48, 1))
    X[20, 5:40] = 1.0  # a 1-px line region (zero contour area through pixel centres)
    m = encode(X, "rgb", "curves", {"curve_model": "polyline", "tolerance": 0.3, "contour_smoothing": 0, "label_smoothing": 0})
    rec = evaluate(m.to_bytes(), X)["reconstruction"][:, :, 0]
    assert rec[20, 8:37].min() > 0.95
    assert np.abs(rec - X[:, :, 0]).max() < 0.05


@pytest.mark.parametrize("eps", [0.25, 0.5])
def test_spline_knots_respect_tolerance(eps):
    # pixel-edge outline of a 25 x 1 strip: a spline through its corners alone is a fat ellipse
    xs = np.arange(0, 26.0)
    strip = np.vstack([np.c_[xs, np.zeros_like(xs)], np.c_[xs[::-1], np.ones_like(xs)]])
    knots = G.fit_spline_knots(strip, eps, closed=True)
    c = G.spline_eval(knots, True, 4000)
    margin = eps + 0.05  # deviation is controlled at the contour points; allow a little between them
    assert c[:, 1].min() > -margin and c[:, 1].max() < 1 + margin
    assert c[:, 0].min() > -margin and c[:, 0].max() < 25 + margin
    th = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    k = G.fit_spline_knots(np.c_[40 * np.cos(th), 40 * np.sin(th)], eps, closed=True)
    assert np.abs(np.hypot(*G.spline_eval(k, True, 3000).T) - 40).max() < eps
    assert len(k) < 60  # smooth curves still need few knots


def test_spline_regions_follow_thin_structures():
    X = np.zeros((64, 64, 1))
    X[8:56:8, 4:60] = 1.0  # 1-px lines
    X[30:50, 30:50] = 0.5
    p = {"tolerance": 0.5, "contour_smoothing": 0, "label_smoothing": 0, "min_area": 0}
    poly = evaluate(encode(X, "rgb", "curves", {**p, "curve_model": "polyline"}).to_bytes(), X)["quality"]
    spl = evaluate(encode(X, "rgb", "curves", {**p, "curve_model": "spline"}).to_bytes(), X)["quality"]
    assert spl["psnr"] is None or spl["psnr"] > 24
    assert poly["psnr"] is None or spl["psnr"] is None or spl["psnr"] > poly["psnr"] - 6
