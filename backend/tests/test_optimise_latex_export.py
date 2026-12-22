import numpy as np
import pytest

from e2i import latex
from e2i.export import coefficient_table, model_from_json, model_to_json, records_csv, table_csv
from e2i.optimise.engine import knee_point, mark_pareto, rate_distortion, scalarised_choice, search_budget
from e2i.pipeline import encode
from e2i.registry import METHODS


def test_pareto_marking():
    recs = [
        {"model_bytes": 100, "psnr": 20, "error": None},
        {"model_bytes": 200, "psnr": 19, "error": None},  # dominated
        {"model_bytes": 300, "psnr": 25, "error": None},
        {"model_bytes": 50, "psnr": None, "error": "boom"},
    ]
    mark_pareto(recs)
    assert [r["pareto_psnr"] for r in recs] == [True, False, True, False]


def test_scalarised_choice():
    recs = [{"mse": 0.01, "bits_per_pixel": 0.5, "error": None}, {"mse": 0.001, "bits_per_pixel": 4.0, "error": None}]
    assert scalarised_choice(recs, 0.0)["bits_per_pixel"] == 4.0
    assert scalarised_choice(recs, 1.0)["bits_per_pixel"] == 0.5


def test_rd_sweep_and_knee(portrait96):
    recs = rate_distortion(portrait96, [{"method": "dct"}, {"method": "svd"}], points=4)
    assert len(recs) == 8 and all(r["error"] is None for r in recs)
    assert any(r["pareto_psnr"] for r in recs)
    assert knee_point(recs) is not None


@pytest.mark.parametrize("method,metric,value", [("wavelet", "psnr", 26.0), ("svd", "ssim", 0.8), ("dct", "model_bytes", 6000), ("piecewise", "psnr", 24.0)])
def test_search_meets_target(portrait96, method, metric, value):
    r = search_budget(portrait96, method, {}, metric, value, max_evals=10)
    assert r["found"]
    best = r["best"]
    if metric == "model_bytes":
        assert best[metric] <= value
    else:
        assert best[metric] is None or best[metric] >= value
    # no evaluated point that satisfies the target is strictly smaller (quality) / better (rate)
    sat = [t for t in r["trace"] if t["satisfies"]]
    if metric == "model_bytes":
        assert best["model_bytes"] == max(t["model_bytes"] for t in sat)
    else:
        assert best["model_bytes"] == min(t["model_bytes"] for t in sat)


def test_unreachable_target(portrait96):
    r = search_budget(portrait96, "rbf", {}, "psnr", 80.0, max_evals=4)
    assert not r["found"]


ALL = [m for m in METHODS]


@pytest.mark.parametrize("method", ALL)
def test_latex_tables_and_json_for_every_method(portrait96, method):
    params = {"gmm": {"components": 4, "samples": 2000}, "compressive_sensing": {"block": 8}}.get(method, {})
    m = encode(portrait96, "rgb", method, params)
    d = latex.describe(m, 5)
    assert d["general"] and "instantiated" in d
    assert "nan" not in d["instantiated"].lower()
    cols, rows = coefficient_table(m)
    assert rows.ndim == 2 and rows.shape[1] == len(cols)
    assert table_csv(m).count("\n") == len(rows) + 2
    m2 = model_from_json(model_to_json(m))
    for k in m.arrays:
        assert np.array_equal(m.arrays[k], m2.arrays[k]) and m.arrays[k].dtype == m2.arrays[k].dtype
    doc = latex.document(m)
    assert doc.startswith(r"\documentclass") and doc.rstrip().endswith(r"\end{document}")


def test_records_csv():
    s = records_csv([{"a": 1, "b": {"x": 1}}, {"a": 2, "c": [1, 2], "_hidden": 3}])
    lines = s.strip().splitlines()
    assert lines[0] == "a,b,c" and len(lines) == 3
