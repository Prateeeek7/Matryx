"""Client scoping for public deployments (E2I_SCOPE_BY_CLIENT=1).

Each browser sends a random id in the e2i_client cookie; listings and deletions
must only show what that browser created, while fetching by id keeps working.
"""

import io
import os

import numpy as np
import pytest
from PIL import Image

A, B = "a" * 32, "b" * 32


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    os.environ["E2I_DATA_DIR"] = str(tmp_path_factory.mktemp("data"))
    os.environ["E2I_WORKERS"] = "1"
    os.environ["E2I_SCOPE_BY_CLIENT"] = "1"
    import importlib

    import api.jobs
    import api.main
    import api.store

    try:
        importlib.reload(api.store)
        importlib.reload(api.jobs)
        importlib.reload(api.main)
        from fastapi.testclient import TestClient

        with TestClient(api.main.app) as c:
            yield c
    finally:
        os.environ.pop("E2I_SCOPE_BY_CLIENT")
        importlib.reload(api.main)


def _png():
    buf = io.BytesIO()
    Image.fromarray(np.tile(np.arange(64, dtype=np.uint8)[None, :, None], (48, 1, 3))).save(buf, "PNG")
    return buf.getvalue()


def _as(client, cid):
    client.cookies.clear()
    if cid:
        client.cookies.set("e2i_client", cid)
    return client


def test_listings_and_deletes_are_per_client(client):
    img = _as(client, A).post("/api/images", files={"file": ("a.png", _png(), "image/png")}).json()
    model = client.post("/api/models", json={"image_id": img["id"], "method": "dct", "params": {}}).json()
    sample = client.post("/api/samples/checkerboard/load").json()

    ids_a = {m["id"] for m in client.get("/api/images").json()["images"]}
    assert ids_a == {img["id"], sample["id"]}
    assert [m["id"] for m in client.get("/api/models").json()["models"]] == [model["id"]]

    # another browser, and a request without a valid id, see nothing and cannot delete
    for other in (B, None, "not-hex"):
        c = _as(client, other)
        assert c.get("/api/images").json()["images"] == []
        assert c.get("/api/models").json()["models"] == []
        assert c.delete(f"/api/images/{img['id']}").status_code == 404
        assert c.delete(f"/api/models/{model['id']}").status_code == 404
        # direct access by id still works (ids are random and unlisted)
        assert c.get(f"/api/images/{img['id']}").status_code == 200
        assert c.get(f"/api/models/{model['id']}").status_code == 200

    # the owner can delete
    c = _as(client, A)
    assert c.delete(f"/api/models/{model['id']}").status_code == 200
    assert c.delete(f"/api/images/{img['id']}").status_code == 200
    assert {m["id"] for m in c.get("/api/images").json()["images"]} == {sample["id"]}


def test_saved_formula_and_imported_model_are_claimed(client):
    c = _as(client, B)
    out = c.post("/api/formula/render", json={"formula": "f = x", "width": 16, "height": 16, "save": True}).json()
    img_id = out["image"]["id"]
    model = c.post("/api/models", json={"image_id": img_id, "method": "dct", "params": {}}).json()
    archive = c.get(f"/api/models/{model['id']}/export?format=npz").content
    imported = c.post("/api/models/import", files={"file": ("m.npz", archive, "application/octet-stream")}).json()

    assert img_id in {m["id"] for m in c.get("/api/images").json()["images"]}
    assert {model["id"], imported["id"]} <= {m["id"] for m in c.get("/api/models").json()["models"]}
    c = _as(client, A)
    assert img_id not in {m["id"] for m in c.get("/api/images").json()["images"]}
    assert not {model["id"], imported["id"]} & {m["id"] for m in c.get("/api/models").json()["models"]}


def test_ledger_never_exposes_the_cookie(client):
    c = _as(client, A)
    img = c.post("/api/images", files={"file": ("a.png", _png(), "image/png")}).json()
    assert A not in str(c.get(f"/api/images/{img['id']}").json())
    import api.main

    assert api.main.store.owner(img["id"]) not in (None, A)
