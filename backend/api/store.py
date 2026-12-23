"""Filesystem storage for images, models, reconstructions and experiment results.

Layout (under E2I_DATA_DIR, default backend/data):

    images/<id>/meta.json, pixels.npz (uint8, exact), display.png
    models/<id>.e2i.npz   (the archive - the only input of the reconstruction engine)
    models/<id>.json      (summary: image id, method, params, sizes)
    recons/<id>/recon.npz, meta.json
    experiments/<id>.json
    cache/                (TransformCache .npz intermediates)
"""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.environ.get("E2I_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def _safe(id_: str) -> str:
    if not id_ or not all(c in "0123456789abcdef" for c in id_) or len(id_) > 32:
        raise KeyError(id_)
    return id_


class Store:
    def __init__(self, root: Path = DATA_DIR):
        self.root = Path(root)
        for d in ("images", "models", "recons", "experiments", "cache", "owners"):
            (self.root / d).mkdir(parents=True, exist_ok=True)

    @property
    def cache_dir(self) -> Path:
        return self.root / "cache"

    # ---------------- ownership ledger (used only when the API scopes data by client)
    # owners/<id> holds a hash of the creating client's cookie; it is never returned by the API
    def claim(self, id_: str, owner: str):
        (self.root / "owners" / _safe(id_)).write_text(owner)

    def owner(self, id_: str) -> str | None:
        try:
            return (self.root / "owners" / _safe(id_)).read_text()
        except (KeyError, FileNotFoundError):
            return None

    # ---------------- images
    def image_dir(self, iid: str) -> Path:
        return self.root / "images" / _safe(iid)

    def image_pixels_path(self, iid: str) -> Path:
        return self.image_dir(iid) / "pixels.npz"

    def save_image(self, pixels: np.ndarray, meta: dict, png: bytes) -> dict:
        iid = new_id()
        d = self.image_dir(iid)
        d.mkdir(parents=True)
        np.savez_compressed(d / "pixels.npz", pixels=np.rint(pixels * 255).astype(np.uint8))
        (d / "display.png").write_bytes(png)
        meta = {**meta, "id": iid, "created": time.time()}
        (d / "meta.json").write_text(json.dumps(meta))
        return meta

    def load_pixels(self, iid: str) -> np.ndarray:
        with np.load(self.image_pixels_path(iid)) as z:
            return z["pixels"].astype(np.float64) / 255.0

    def image_meta(self, iid: str) -> dict:
        p = self.image_dir(iid) / "meta.json"
        if not p.exists():
            raise KeyError(iid)
        return json.loads(p.read_text())

    def list_images(self) -> list[dict]:
        out = []
        for d in (self.root / "images").iterdir():
            if (d / "meta.json").exists():
                out.append(json.loads((d / "meta.json").read_text()))
        return sorted(out, key=lambda m: -m["created"])

    def delete_image(self, iid: str):
        shutil.rmtree(self.image_dir(iid), ignore_errors=True)

    # ---------------- models
    def model_path(self, mid: str) -> Path:
        return self.root / "models" / f"{_safe(mid)}.e2i.npz"

    def save_model_summary(self, mid: str, summary: dict):
        (self.root / "models" / f"{_safe(mid)}.json").write_text(json.dumps(summary, default=str))

    def model_summary(self, mid: str) -> dict:
        p = self.root / "models" / f"{_safe(mid)}.json"
        if not p.exists():
            raise KeyError(mid)
        return json.loads(p.read_text())

    def model_bytes(self, mid: str) -> bytes:
        p = self.model_path(mid)
        if not p.exists():
            raise KeyError(mid)
        return p.read_bytes()

    def list_models(self, image_id: str | None = None) -> list[dict]:
        out = []
        for p in (self.root / "models").glob("*.json"):
            s = json.loads(p.read_text())
            if image_id is None or s.get("image_id") == image_id:
                out.append(s)
        return sorted(out, key=lambda m: -m.get("created", 0))

    def delete_model(self, mid: str):
        self.model_path(mid).unlink(missing_ok=True)
        (self.root / "models" / f"{_safe(mid)}.json").unlink(missing_ok=True)

    # ---------------- reconstructions
    def recon_dir(self, rid: str) -> Path:
        return self.root / "recons" / _safe(rid)

    def recon_meta(self, rid: str) -> dict:
        p = self.recon_dir(rid) / "meta.json"
        if not p.exists():
            raise KeyError(rid)
        return json.loads(p.read_text())

    def load_recon(self, rid: str) -> dict:
        with np.load(self.recon_dir(rid) / "recon.npz") as z:
            return {k: z[k] for k in z.files}

    # ---------------- experiments
    def save_experiment(self, eid: str, doc: dict):
        (self.root / "experiments" / f"{_safe(eid)}.json").write_text(json.dumps(doc, default=str))

    def experiment(self, eid: str) -> dict:
        p = self.root / "experiments" / f"{_safe(eid)}.json"
        if not p.exists():
            raise KeyError(eid)
        return json.loads(p.read_text())

    def list_experiments(self) -> list[dict]:
        out = []
        for p in (self.root / "experiments").glob("*.json"):
            d = json.loads(p.read_text())
            out.append({k: d.get(k) for k in ("id", "kind", "image_id", "created", "status", "request")})
        return sorted(out, key=lambda m: -(m.get("created") or 0))
