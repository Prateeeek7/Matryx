"""Plain-text formulas: exported formula == model reconstruction; the evaluator is safe."""

import base64
import io
import os

import numpy as np
import pytest
from PIL import Image

from e2i import formula as FM
from e2i.pipeline import encode
from e2i.reconstruct.engine import reconstruct_working


@pytest.mark.parametrize(
    "method,params,cs",
    [
        ("fourier", {"keep": 0.1}, "rgb"),
        ("fourier", {"keep": 0.05}, "ycbcr"),
        ("fourier", {"keep": 1.0, "precision": "float64"}, "gray"),
        ("polynomial", {"degree_x": 10, "degree_y": 8}, "rgb"),
        ("rbf", {"centres_x": 12}, "ycbcr"),
    ],
)
def test_exported_formula_renders_the_reconstruction(images64, method, params, cs):
    m = encode(images64["portrait"], cs, method, params)
    text = FM.model_to_formula(m)
    out = FM.evaluate(text)  # size comes from the '# @size' pragma
    ref = reconstruct_working(m)
    assert out["array"].shape == ref.shape
    tol = 1e-12 if params.get("precision") == "float64" else 1e-6
    assert np.abs(out["array"] - ref).max() < tol


def test_long_exports_are_chunked_and_parse(images64):
    m = encode(images64["grayscale"], "gray", "fourier", {"keep": 1.0, "precision": "float64"})
    text = FM.model_to_formula(m)
    assert "f_1 =" in text
    assert np.abs(FM.evaluate(text)["array"] - reconstruct_working(m)).max() < 1e-12


def test_unsupported_and_oversized_exports_are_refused(images64):
    with pytest.raises(ValueError, match="equation file"):
        FM.model_to_formula(encode(images64["portrait"], "rgb", "wavelet", {}))


def test_channels_and_colour_spaces():
    assert FM.evaluate("x", 8, 4)["array"].shape == (4, 8, 1)
    assert FM.evaluate("R = x\nG = y\nB = r", 8, 8)["colour_space"] == "rgb"
    assert FM.evaluate("Y = x\nCb = 0.5\nCr = 0.5", 8, 8)["colour_space"] == "ycbcr"
    a = FM.evaluate("f = i + 10*j", 4, 3)["array"][:, :, 0]
    assert a[2, 3] == 23
    x = FM.evaluate("f = x", 4, 4)["array"][0, :, 0]
    assert np.allclose(x, [0.125, 0.375, 0.625, 0.875])


@pytest.mark.parametrize(
    "src",
    ['__import__("os").system("true")', "x.__class__", "f = (lambda: 1)()", "f = [1, 2]", 'f = "a"', "open('x')",
     "W = 3", "f = P(1000, s)", "f = sin(x, y)", "f = undefined_name", "f = x if x else y", "import os"],
)
def test_unsafe_or_invalid_input_is_rejected(src):
    with pytest.raises(FM.FormulaError):
        FM.render(src, 16, 16)


def test_overflow_is_reported_not_hidden():
    r = FM.render("f = 9**9**9**9 * x", 16, 16)
    assert r["stats"]["non_finite_fraction"] == 1.0
    r = FM.render("f = 2*x", 16, 16)
    assert 0.4 < r["stats"]["out_of_range_fraction"] < 0.6


def test_examples_render():
    for text in FM.EXAMPLES.values():
        assert FM.render(text)["display"].shape[:2] == (256, 256)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    os.environ["E2I_DATA_DIR"] = str(tmp_path_factory.mktemp("data"))
    os.environ["E2I_WORKERS"] = "1"
    import importlib

    import api.jobs
    import api.main
    import api.store

    importlib.reload(api.store)
    importlib.reload(api.jobs)
    importlib.reload(api.main)
    from fastapi.testclient import TestClient

    with TestClient(api.main.app) as c:
        yield c


def test_api_image_to_formula_to_image(client):
    y, x = np.mgrid[0:48, 0:64]
    a = np.stack([x / 64, y / 48, 0.5 + 0.3 * np.sin(x / 5)], 2)
    buf = io.BytesIO()
    Image.fromarray((a * 255).astype(np.uint8)).save(buf, "PNG")
    img = client.post("/api/images", files={"file": ("t.png", buf.getvalue(), "image/png")}, data={"max_dim": "64"}).json()
    model = client.post("/api/models", json={"image_id": img["id"], "method": "fourier", "params": {"keep": 0.2}}).json()
    text = client.get(f"/api/models/{model['id']}/export", params={"format": "formula"}).text
    assert text.startswith("# Equation2Image formula")
    r = client.post("/api/formula/render", json={"formula": text, "reference_image_id": img["id"], "save": True, "name": "from formula"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["size"] == [64, 48]
    rec = client.post("/api/reconstructions", json={"model_id": model["id"]}).json()
    # the formula and the archive describe the same image
    assert body["comparison"]["psnr"] == pytest.approx(rec["quality"]["psnr"], abs=0.05)
    assert body["png"].startswith("data:image/png;base64,")
    png = Image.open(io.BytesIO(base64.b64decode(body["png"].split(",", 1)[1])))
    assert png.size == (64, 48)
    assert body["image"]["shape"] == [48, 64, 3]
    # unsupported model kind -> 422 with an explanation
    wm = client.post("/api/models", json={"image_id": img["id"], "method": "wavelet", "params": {}}).json()
    assert client.get(f"/api/models/{wm['id']}/export", params={"format": "formula"}).status_code == 422
    # invalid formula -> 422
    bad = client.post("/api/formula/render", json={"formula": "f = x.__class__"})
    assert bad.status_code == 422 and "not allowed" in bad.json()["detail"]
    assert "functions" in client.get("/api/formula/language").json()
