"""API validation and end-to-end workflow through the HTTP layer."""

import io
import os
import time

import numpy as np
import pytest
from PIL import Image


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    os.environ["E2I_DATA_DIR"] = str(tmp_path_factory.mktemp("data"))
    os.environ["E2I_WORKERS"] = "2"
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


def _png(shape=(64, 80, 3)):
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]]
    a = np.stack([x / shape[1], y / shape[0], 0.5 + 0.2 * rng.random(shape[:2])], 2)
    buf = io.BytesIO()
    Image.fromarray((a * 255).astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def _wait(client, jid, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "error", "cancelled"):
            return j
        time.sleep(0.5)
    raise TimeoutError


def test_health_and_catalogue(client):
    assert client.get("/api/health").json()["status"] == "ok"
    ms = client.get("/api/methods").json()["methods"]
    assert {m["name"] for m in ms} >= {"fourier", "wavelet", "dct", "svd", "curves", "hybrid"}
    assert any(m["status"] == "research_preview" for m in ms)


def test_upload_validation(client):
    assert client.post("/api/images", files={"file": ("x.png", b"garbage", "image/png")}).status_code == 422
    assert client.post("/api/images", files={"file": ("x.png", _png(), "image/png")}, data={"max_dim": "4"}).status_code == 422
    r = client.post("/api/images", files={"file": ("x.png", _png(), "image/png")}, data={"max_dim": "64"})
    assert r.status_code == 200 and r.json()["shape"] == [48, 64, 3]


@pytest.mark.slow
def test_full_workflow(client):
    iid = client.post("/api/images", files={"file": ("g.png", _png(), "image/png")}, data={"max_dim": "64"}).json()["id"]
    for a in ("spectrum", "decomposition", "wavelet", "svd", "distribution", "edges"):
        assert client.get(f"/api/images/{iid}/analysis/{a}").status_code == 200, a
    assert client.post("/api/models", json={"image_id": iid, "method": "wavelet", "params": {"keep": 3}}).status_code == 422
    assert client.post("/api/models", json={"image_id": "abcdef123456", "method": "wavelet"}).status_code == 404
    m = client.post("/api/models", json={"image_id": iid, "method": "wavelet", "params": {"keep": 0.1}}).json()
    assert m["rate"]["model_bytes"] > 0 and m["representation"] == "lossy_approximation"
    eq = client.get(f"/api/models/{m['id']}/equation").json()
    assert "psi" in eq["instantiated"] or "varphi" in eq["instantiated"]
    tab = client.get(f"/api/models/{m['id']}/coefficients?limit=5").json()
    assert len(tab["rows"]) == 5 and tab["total"] > 5
    rec = client.post("/api/reconstructions", json={"model_id": m["id"]}).json()
    assert rec["quality"]["psnr"] > 15 and client.get(f"/api/reconstructions/{rec['id']}/png").status_code == 200
    # exported JSON re-imported (no original attached) reconstructs identically
    js = client.get(f"/api/models/{m['id']}/export?format=json").content
    im = client.post("/api/models/import", files={"file": ("m.json", js, "application/json")}).json()
    rec2 = client.post("/api/reconstructions", json={"model_id": im["id"]}).json()
    a = np.asarray(Image.open(io.BytesIO(client.get(f"/api/reconstructions/{rec['id']}/png").content)))
    b = np.asarray(Image.open(io.BytesIO(client.get(f"/api/reconstructions/{rec2['id']}/png").content)))
    assert np.array_equal(a, b) and "quality" not in rec2
    for fmt in ("npz", "csv", "tex"):
        assert client.get(f"/api/models/{m['id']}/export?format={fmt}").status_code == 200
    job = client.post("/api/experiments/compare", json={"image_id": iid, "configs": [{"method": "fourier"}, {"method": "dct"}, {"method": "svd", "params": {"rank": 4}}]}).json()
    j = _wait(client, job["id"])
    assert j["status"] == "done" and all(r.get("error") is None for r in j["result"]["records"])
    assert all(r["recon_id"] for r in j["result"]["records"])
    csv = client.get(f"/api/experiments/{job['id']}/export?format=csv").text
    assert csv.splitlines()[0].startswith("method") and len(csv.splitlines()) == 4
    rd = client.post("/api/experiments/rate-distortion", json={"image_id": iid, "configs": [{"method": "wavelet"}], "points": 3}).json()
    assert _wait(client, rd["id"])["status"] == "done"
    s = client.post("/api/experiments/search", json={"image_id": iid, "method": "dct", "target_metric": "psnr", "target_value": 28, "max_evals": 6}).json()
    js = _wait(client, s["id"])
    assert js["status"] == "done" and js["result"]["found"]
