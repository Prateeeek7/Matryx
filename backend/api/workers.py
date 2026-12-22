"""Functions executed in worker processes.

They receive identifiers and paths (never large arrays) and read/write the
shared filesystem store. ``reconstruct_task`` deliberately takes only a model id:
it opens nothing but the model archive.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np


def _init_worker():  # pragma: no cover - process initialiser
    # One BLAS thread per process: parallelism comes from the pool, not from BLAS.
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(v, "1")
    limit = os.environ.get("E2I_WORKER_MEMORY_MB")
    if limit:
        try:
            import resource

            b = int(limit) * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (b, b))
        except (ValueError, OSError, ImportError):
            pass  # not enforceable on this platform (e.g. macOS); documented


def _store(data_dir):
    from .store import Store

    return Store(Path(data_dir))


def _progress_writer(path):
    if not path:
        return None

    def cb(frac, msg):
        tmp = f"{path}.tmp"
        with open(tmp, "w") as f:
            json.dump({"progress": frac, "message": msg, "t": time.time()}, f)
        os.replace(tmp, path)

    return cb


def model_summary(model, data: bytes, mid: str, image_id: str | None) -> dict:
    from e2i.core.metrics import rate

    meta = {k: v for k, v in model.meta.items() if k not in ("encodings", "singular_values", "variance_spectrum")}
    if "variance_spectrum" in model.meta:  # leading part only; the archive keeps the full spectrum
        meta["variance_spectrum"] = model.meta["variance_spectrum"][:256]
    return {
        "id": mid,
        "image_id": image_id,
        "created": time.time(),
        "method": model.method,
        "representation": model.representation,
        "status": meta.get("status"),
        "colour_space": model.colour_space,
        "shape": list(model.shape),
        "params": model.params,
        "basis": {k: v for k, v in model.basis.items() if k not in ("layout",)},
        "arrays": {k: {"dtype": str(v.dtype), "shape": list(v.shape), "encoding": model.meta["encodings"].get(k, {}).get("kind")} for k, v in model.arrays.items()},
        "children": {k: {"method": c.method, "representation": c.representation, "params": c.params} for k, c in model.children.items()},
        "meta": meta,
        "rate": rate(len(data), model.shape, model.coefficient_count(), int(np.prod(model.shape))),
        # distribution of the values actually stored in the archive (all children)
        "value_histogram": coefficient_histogram(model),
    }


def encode_task(data_dir, image_id, method, params, colour_space, seed):
    from e2i.core.cache import TransformCache
    from e2i.pipeline import encode
    from e2i.transforms.base import EncodeContext

    from .store import new_id

    st = _store(data_dir)
    pixels = st.load_pixels(image_id)
    meta = st.image_meta(image_id)
    ctx = EncodeContext(TransformCache(st.cache_dir), image_digest=meta["digest"], seed=seed)
    model = encode(pixels, colour_space, method, params, ctx)
    data = model.to_bytes()
    mid = new_id()
    st.model_path(mid).write_bytes(data)
    s = model_summary(model, data, mid, image_id)
    st.save_model_summary(mid, s)
    return s


def import_task(data_dir, payload: bytes, kind: str):
    """Store an exported model (npz or json) so it can be reconstructed again."""
    from e2i.core.model import MathModel
    from e2i.export import model_from_json

    from .store import new_id

    st = _store(data_dir)
    model = MathModel.from_bytes(payload) if kind == "npz" else model_from_json(payload.decode("utf-8"))
    data = model.to_bytes()
    mid = new_id()
    st.model_path(mid).write_bytes(data)
    s = model_summary(model, data, mid, None)
    s["imported"] = True
    st.save_model_summary(mid, s)
    return s


def reconstruct_task(data_dir, model_id, options):
    """INDEPENDENT RECONSTRUCTION: input is the model archive and nothing else."""
    from e2i.reconstruct.engine import reconstruct_from_bytes

    from .store import new_id

    st = _store(data_dir)
    data = st.model_bytes(model_id)
    t0 = time.perf_counter()
    img, info = reconstruct_from_bytes(data, options)
    info["wall_seconds"] = time.perf_counter() - t0
    rid = new_id()
    d = st.recon_dir(rid)
    d.mkdir(parents=True)
    np.savez_compressed(d / "recon.npz", image=img.astype(np.float32))
    meta = {"id": rid, "model_id": model_id, "created": time.time(), "decode": info, "shape": list(img.shape), "inputs": ["model archive " + st.model_path(model_id).name]}
    (d / "meta.json").write_text(json.dumps(meta))
    return meta


def evaluate_task(data_dir, recon_id, image_id, colour_space):
    """Scoring step (separate from reconstruction): compares against the stored original."""
    from e2i.core import metrics
    from e2i.core.colour import reference_display

    st = _store(data_dir)
    meta = st.recon_meta(recon_id)
    rec = st.load_recon(recon_id)["image"].astype(np.float64)
    ref = reference_display(st.load_pixels(image_id), colour_space)
    q = metrics.quality(ref, rec)
    summ = st.model_summary(meta["model_id"])
    maps = metrics.error_maps(np.rint(ref * 255) / 255, np.rint(np.clip(rec, 0, 1) * 255) / 255)
    np.savez_compressed(st.recon_dir(recon_id) / "error.npz", abs=maps["abs"].astype(np.float32), signed=maps["signed"].astype(np.float32))
    meta["quality"] = q
    meta["rate"] = summ["rate"]
    meta["image_id"] = image_id
    (st.recon_dir(recon_id) / "meta.json").write_text(json.dumps(meta))
    return meta


def experiment_task(data_dir, image_id, method, params, colour_space, seed, save_artifacts, measure_memory=True):
    from e2i.core.cache import TransformCache
    from e2i.core.metrics import error_maps
    from e2i.pipeline import run_experiment

    from .store import new_id

    st = _store(data_dir)
    pixels = st.load_pixels(image_id)
    meta = st.image_meta(image_id)
    t0 = time.perf_counter()
    r = run_experiment(pixels, method, params, colour_space, seed, TransformCache(st.cache_dir), meta["digest"], measure_memory=measure_memory, keep_arrays=save_artifacts)
    r["wall_seconds"] = time.perf_counter() - t0
    if save_artifacts:
        model, data, rec, ref = r.pop("_model"), r.pop("_bytes"), r.pop("_reconstruction"), r.pop("_reference")
        mid = new_id()
        st.model_path(mid).write_bytes(data)
        st.save_model_summary(mid, model_summary(model, data, mid, image_id))
        rid = new_id()
        d = st.recon_dir(rid)
        d.mkdir(parents=True)
        np.savez_compressed(d / "recon.npz", image=rec.astype(np.float32))
        maps = error_maps(np.rint(ref * 255) / 255, np.rint(np.clip(rec, 0, 1) * 255) / 255)
        np.savez_compressed(d / "error.npz", abs=maps["abs"].astype(np.float32), signed=maps["signed"].astype(np.float32))
        (d / "meta.json").write_text(json.dumps({"id": rid, "model_id": mid, "image_id": image_id, "created": time.time(), "quality": {k: r[k] for k in ("mse", "rmse", "mae", "psnr", "psnr_infinite", "ssim", "max_abs_error")}, "rate": {k: r[k] for k in ("model_bytes", "raw_bytes_8bit", "compression_ratio", "bits_per_pixel", "coefficient_count", "retained_coefficient_pct")}, "decode": {"decode_seconds": r["decode_seconds"]}, "shape": list(rec.shape)}))
        r["model_id"], r["recon_id"] = mid, rid
        r["coefficient_histogram"] = coefficient_histogram(model)
    return r


def coefficient_histogram(model, bins: int = 48) -> dict:
    """Histogram of log10 |stored coefficient| over all value arrays (all children)."""
    vals = []

    def collect(m):
        for k, e in m.meta["encodings"].items():
            if e.get("kind") in ("float", "uniform") and not k.endswith((".re", ".im")):
                vals.append(np.abs(m.values(k)).ravel())
            elif e.get("kind") == "complex":
                vals.append(np.abs(m.values(k)).ravel())
        for c in m.children.values():
            collect(c)

    collect(model)
    if not vals:
        return {"edges": [], "counts": []}
    v = np.concatenate(vals)
    v = v[v > 0]
    if v.size == 0:
        return {"edges": [], "counts": []}
    lv = np.log10(v)
    counts, edges = np.histogram(lv, bins=bins)
    return {"edges": edges.tolist(), "counts": counts.tolist(), "n": int(v.size)}


def search_task(data_dir, image_id, method, params, metric, value, colour_space, seed, max_evals, progress_path=None):
    from e2i.core.cache import TransformCache
    from e2i.optimise.engine import search_budget

    st = _store(data_dir)
    return search_budget(st.load_pixels(image_id), method, params, metric, value, colour_space, seed, TransformCache(st.cache_dir), st.image_meta(image_id)["digest"], max_evals, _progress_writer(progress_path))


def allocation_task(data_dir, image_id, method, params, colour_space, seed):
    from e2i.core.cache import TransformCache
    from e2i.optimise.engine import allocation_study

    st = _store(data_dir)
    return allocation_study(st.load_pixels(image_id), method, params, colour_space, seed, TransformCache(st.cache_dir), st.image_meta(image_id)["digest"])


def formula_task(text: str, width, height, range_mode: str):
    """Render a formula program (e2i.formula) in a worker: bounded by the task timeout."""
    from e2i import formula

    r = formula.render(text, width, height, range_mode)
    return {"display": r["display"], "channels": r["channels"], "colour_space": r["colour_space"], "size": r["size"], "stats": r["stats"]}
