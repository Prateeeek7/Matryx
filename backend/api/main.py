"""Equation2Image HTTP API (FastAPI).

Run:  uvicorn api.main:app --port 8765     (from backend/)
Docs: http://localhost:8765/docs (OpenAPI), docs/API.md
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from e2i import __version__, analysis, export, latex
from e2i import formula as formula_mod
from e2i.core import metrics
from e2i.core.colour import COLOUR_SPACES, reference_display, to_working
from e2i.core.image import ImageValidationError, decode_upload, normalise, png_bytes
from e2i.core.model import MathModel
from e2i.optimise.engine import knee_point, mark_pareto
from e2i.reconstruct.decoders import curve_polylines
from e2i.registry import METHODS, budget_grid, catalogue, sweep_params
from e2i.transforms.base import resolve_params

from . import workers as W
from .jobs import JobManager, TaskTimeout
from .store import DATA_DIR, Store

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
MAX_CONFIGS = 32
MAX_RD_POINTS = 240

store = Store(DATA_DIR)
jobs: JobManager | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global jobs
    jobs = JobManager(progress_dir=DATA_DIR / "progress")
    yield
    jobs.shutdown()


app = FastAPI(title="Equation2Image API", version=__version__, lifespan=lifespan,
              description="Mathematical image representation, independent reconstruction and rate-distortion analysis.")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"], allow_methods=["*"], allow_headers=["*"])


# ====================================================================== helpers
def b64_array(a: np.ndarray, dtype=np.float32) -> dict:
    a = np.ascontiguousarray(a, dtype=dtype)
    return {"shape": list(a.shape), "dtype": np.dtype(dtype).name, "data": base64.b64encode(a.tobytes()).decode()}


def b64_png(a: np.ndarray) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes(a)).decode()


def not_found(what: str, id_: str):
    raise HTTPException(404, f"{what} {id_} not found")


def _image_meta(iid):
    try:
        return store.image_meta(iid)
    except KeyError:
        not_found("image", iid)


def _model_summary(mid):
    try:
        return store.model_summary(mid)
    except KeyError:
        not_found("model", mid)


def _load_model(mid) -> MathModel:
    try:
        return MathModel.from_bytes(store.model_bytes(mid))
    except KeyError:
        not_found("model", mid)


def validate_method(method: str, params: dict | None):
    if method not in METHODS:
        raise HTTPException(422, f"unknown method {method!r}; see GET /api/methods")
    try:
        if method == "hybrid":
            p = resolve_params(METHODS["hybrid"].schema, params)
            for part in ("base", "residual"):
                validate_method(p[part].get("method"), p[part].get("params"))
        else:
            resolve_params(METHODS[method].schema, params)
    except (ValueError, TypeError) as e:
        raise HTTPException(422, str(e))


async def _run(fn, *args, timeout=None):
    try:
        return await (jobs.run(fn, *args, timeout=timeout) if timeout else jobs.run(fn, *args))
    except TaskTimeout as e:
        raise HTTPException(504, str(e))
    except (ValueError, TypeError, FloatingPointError, ImageValidationError) as e:
        raise HTTPException(422, f"{type(e).__name__}: {e}")
    except KeyError as e:
        raise HTTPException(404, f"not found: {e}")


# ====================================================================== client scoping
# On a public deployment (E2I_SCOPE_BY_CLIENT=1) each browser sends a random id in the
# e2i_client cookie. Listings and deletions are limited to what that browser created:
# images and imported models it uploaded, and models, experiments and jobs of its images.
# Fetching an item by its (random, unlisted) id still works, so shared links keep working.
SCOPED = os.environ.get("E2I_SCOPE_BY_CLIENT") == "1"
CLIENT_COOKIE = "e2i_client"


def _client(request: Request) -> str:
    c = request.cookies.get(CLIENT_COOKIE, "")
    if not re.fullmatch(r"[0-9a-f]{32}", c):
        return ""  # no valid id: owns nothing
    return hashlib.sha256(c.encode()).hexdigest()[:32]


def _claim(request: Request, id_: str):
    if SCOPED and (owner := _client(request)):
        store.claim(id_, owner)


def _owns(request: Request, *ids: str | None) -> bool:
    """True when scoping is off, or the client created any of the given items."""
    if not SCOPED:
        return True
    owner = _client(request)
    return bool(owner) and any(i and store.owner(i) == owner for i in ids)


def _require_owner(request: Request, kind: str, *ids: str | None):
    if not _owns(request, *ids):
        not_found(kind, ids[0] or "")


# ====================================================================== meta
@app.get("/api/health")
def health():
    return {"status": "ok", "version": __version__, "workers": jobs.workers if jobs else None, "data_dir": str(DATA_DIR)}


@app.get("/api/methods")
def methods():
    return {"methods": catalogue(), "colour_spaces": list(COLOUR_SPACES)}


@app.get("/api/configs")
def example_configs():
    out = []
    for p in sorted(CONFIG_DIR.glob("*.json")):
        out.append({"name": p.stem, "config": json.loads(p.read_text())})
    return {"configs": out}


# ====================================================================== images
class NormaliseOptions(BaseModel):
    max_dim: int = Field(256, ge=16, le=1024)
    align: Literal[1, 2, 4, 8, 16, 32] = 8
    force_gray: bool = False


def _ingest(img_or_arr, name: str, opts: NormaliseOptions, source_format="upload", category=None) -> dict:
    try:
        n = normalise(img_or_arr, opts.max_dim, opts.align, opts.force_gray, source_format)
    except ImageValidationError as e:
        raise HTTPException(422, str(e))
    meta = {
        "name": name,
        "category": category,
        "source_format": n.source_format,
        "source_size": list(n.source_size),
        "shape": list(n.shape),
        "is_gray": n.is_gray,
        "normalisation": {"steps": n.steps, **opts.model_dump()},
        "digest": n.digest(),
    }
    return store.save_image(n.pixels, meta, png_bytes(n.pixels))


@app.get("/api/samples")
def samples():
    m = SAMPLES_DIR / "manifest.json"
    if not m.exists():
        raise HTTPException(500, "sample manifest missing: run python samples/generate_samples.py")
    return {"samples": json.loads(m.read_text())}


@app.post("/api/samples/{name}/load")
async def load_sample(name: str, request: Request, opts: NormaliseOptions = NormaliseOptions()):
    entries = {s["name"]: s for s in samples()["samples"]}
    if name not in entries:
        not_found("sample", name)
    from PIL import Image

    img = Image.open(SAMPLES_DIR / entries[name]["file"])
    img.load()
    meta = await run_in_threadpool(_ingest, img, name, opts, "PNG", entries[name]["category"])
    _claim(request, meta["id"])
    return meta


@app.post("/api/images")
async def upload_image(request: Request, file: UploadFile = File(...), max_dim: int = Form(256), align: int = Form(8), force_gray: bool = Form(False)):
    data = await file.read()
    try:
        opts = NormaliseOptions(max_dim=max_dim, align=align, force_gray=force_gray)
        img = decode_upload(data)
    except ImageValidationError as e:
        raise HTTPException(422, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))
    meta = await run_in_threadpool(_ingest, img, file.filename or "upload", opts)
    _claim(request, meta["id"])
    return meta


@app.get("/api/images")
def list_images(request: Request):
    return {"images": [m for m in store.list_images() if _owns(request, m["id"])]}


@app.get("/api/images/{iid}")
def get_image(iid: str):
    return _image_meta(iid)


@app.delete("/api/images/{iid}")
def delete_image(iid: str, request: Request):
    _image_meta(iid)
    _require_owner(request, "image", iid)
    store.delete_image(iid)
    return {"deleted": iid}


@app.get("/api/images/{iid}/png")
def image_png(iid: str, colour_space: str = "rgb"):
    _image_meta(iid)
    px = store.load_pixels(iid)
    if colour_space != "rgb":
        px = reference_display(px, colour_space)
    return Response(png_bytes(px), media_type="image/png")


def _pixels(iid, colour_space):
    _image_meta(iid)
    if colour_space not in COLOUR_SPACES:
        raise HTTPException(422, f"colour_space must be one of {COLOUR_SPACES}")
    return store.load_pixels(iid)


@app.get("/api/images/{iid}/analysis/spectrum")
def spectrum(iid: str, channel: int = 0, colour_space: str = "rgb", max_side: int = Query(256, ge=32, le=1024)):
    X = to_working(_pixels(iid, colour_space), colour_space)
    ch = min(channel, X.shape[2] - 1)
    s = analysis.spectrum(X, ch, max_side)
    return {**{k: v for k, v in s.items() if k not in ("log_magnitude", "phase")}, "channel": ch, "log_magnitude": b64_array(s["log_magnitude"]), "phase": b64_array(s["phase"])}


@app.get("/api/images/{iid}/analysis/decomposition")
def decomposition(iid: str, cutoff: float = Query(0.15, gt=0, le=1.5), colour_space: str = "rgb"):
    px = _pixels(iid, colour_space)
    X = to_working(px, colour_space)
    d = analysis.frequency_decomposition(X, cutoff)
    from e2i.core.colour import to_display

    low = to_display(d["low"], colour_space, 1 if px.shape[2] == 1 or colour_space == "gray" else 3)
    hi = d["high"]
    hi_vis = np.clip(0.5 + 2.0 * hi.mean(axis=2, keepdims=True), 0, 1)
    return {"cutoff": cutoff, "low_png": b64_png(low), "high_png": b64_png(hi_vis), "high_display_mapping": "0.5 + 2 * mean_c(high)",
            "low_energy_fraction": d["low_energy_fraction"], "max_abs_error_low_plus_high": d["reconstruction_error"]}


@app.get("/api/images/{iid}/analysis/wavelet")
def wavelet_analysis(iid: str, wavelet: str = "db4", level: int = Query(3, ge=1, le=8), channel: int = 0, colour_space: str = "rgb"):
    import pywt

    if wavelet not in pywt.wavelist(kind="discrete"):
        raise HTTPException(422, "unknown wavelet")
    X = to_working(_pixels(iid, colour_space), colour_space)
    d = analysis.wavelet_mosaic(X, wavelet, level, min(channel, X.shape[2] - 1))
    return {**{k: v for k, v in d.items() if k != "mosaic"}, "mosaic": b64_array(d["mosaic"])}


@app.get("/api/images/{iid}/analysis/svd")
def svd_analysis(iid: str, colour_space: str = "rgb"):
    return analysis.singular_spectrum(to_working(_pixels(iid, colour_space), colour_space))


@app.get("/api/images/{iid}/analysis/distribution")
def distribution(iid: str, colour_space: str = "rgb", components: int = Query(3, ge=1, le=8), seed: int = 0):
    px = _pixels(iid, colour_space)
    X = to_working(px, colour_space)
    labels = {"rgb": ["R", "G", "B"], "gray": ["Y"], "ycbcr": ["Y", "Cb", "Cr"]}[colour_space] if X.shape[2] > 1 or colour_space == "gray" else ["L"]
    return analysis.distributions(X, labels, components, seed)


@app.get("/api/images/{iid}/analysis/edges")
def edges(iid: str, sigma: float = Query(1.5, gt=0, le=8), low: float = Query(0.75, ge=0, lt=1), high: float = Query(0.9, gt=0, lt=1)):
    from skimage.feature import canny

    X = _pixels(iid, "rgb")
    g = X.mean(axis=2)
    e = canny(g, sigma=sigma, low_threshold=min(low, high - 1e-3), high_threshold=high, use_quantiles=True)
    return {"edge_pixels": int(e.sum()), "fraction": float(e.mean()), "png": b64_png(e[:, :, None].astype(float))}


# ====================================================================== models
class EncodeRequest(BaseModel):
    image_id: str
    method: str
    params: dict[str, Any] = {}
    colour_space: Literal["rgb", "gray", "ycbcr"] = "rgb"
    seed: int = Field(0, ge=0, le=2**31 - 1)


@app.post("/api/models")
async def create_model(req: EncodeRequest):
    _image_meta(req.image_id)
    validate_method(req.method, req.params)
    return await _run(W.encode_task, str(DATA_DIR), req.image_id, req.method, req.params, req.colour_space, req.seed)


@app.post("/api/models/import")
async def import_model(request: Request, file: UploadFile = File(...)):
    data = await file.read()
    kind = "json" if (file.filename or "").endswith(".json") or data[:1] == b"{" else "npz"
    s = await _run(W.import_task, str(DATA_DIR), data, kind)
    _claim(request, s["id"])
    return s


@app.get("/api/models")
def list_models(request: Request, image_id: str | None = None):
    return {"models": [m for m in store.list_models(image_id) if _owns(request, m["id"], m.get("image_id"))]}


@app.get("/api/models/{mid}")
def get_model(mid: str):
    return _model_summary(mid)


@app.delete("/api/models/{mid}")
def delete_model(mid: str, request: Request):
    m = _model_summary(mid)
    _require_owner(request, "model", mid, m.get("image_id"))
    store.delete_model(mid)
    return {"deleted": mid}


@app.get("/api/models/{mid}/equation")
def equation(mid: str, n_terms: int = Query(8, ge=1, le=200), channel: int = 0):
    m = _load_model(mid)
    return latex.describe(m, n_terms, channel)


@app.get("/api/models/{mid}/coefficients")
def coefficients(mid: str, offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=2000), sort: Literal["index", "magnitude"] = "magnitude", array: str | None = None):
    m = _load_model(mid)
    cols, rows = export.coefficient_table(m, array)
    total = len(rows)
    if sort == "magnitude" and total:
        mag_col = {"fourier": "magnitude", "wavelet": "value", "dct": cols[-1], "svd": cols[-1]}.get(m.method)
        if mag_col in cols:
            rows = rows[np.argsort(-np.abs(rows[:, cols.index(mag_col)]), kind="stable")]
    page = rows[offset : offset + limit]
    return {"columns": cols, "rows": page.tolist(), "total": total, "offset": offset, "limit": limit, "sort": sort}


@app.get("/api/models/{mid}/export")
def export_model(mid: str, format: Literal["npz", "json", "csv", "tex", "formula"] = "npz"):
    s = _model_summary(mid)
    stem = f"e2i_{s['method']}_{mid}"
    if format == "npz":
        return Response(store.model_bytes(mid), media_type="application/octet-stream", headers={"Content-Disposition": f'attachment; filename="{stem}.e2i.npz"'})
    m = _load_model(mid)
    if format == "json":
        return Response(export.model_to_json(m), media_type="application/json", headers={"Content-Disposition": f'attachment; filename="{stem}.json"'})
    if format == "csv":
        return PlainTextResponse(export.table_csv(m), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{stem}.csv"'})
    if format == "formula":
        try:
            text = formula_mod.model_to_formula(m)
        except ValueError as e:
            raise HTTPException(422, str(e))
        return PlainTextResponse(text, media_type="text/plain", headers={"Content-Disposition": f'attachment; filename="{stem}.formula.txt"'})
    return PlainTextResponse(latex.document(m), media_type="application/x-tex", headers={"Content-Disposition": f'attachment; filename="{stem}.tex"'})


@app.get("/api/models/{mid}/curves")
def curves(mid: str, limit: int = Query(2000, ge=1, le=50000), max_points: int = Query(200, ge=4, le=5000)):
    m = _load_model(mid)
    if m.method == "hybrid" and m.children["base"].method == "curves":
        m = m.children["base"]
    if m.method != "curves":
        raise HTTPException(422, "model is not a curve model")
    polys = curve_polylines(m)[:limit]
    table = m.raw("curve_table")
    data = m.values("curve_data")
    out = []
    for i, cv in enumerate(polys):
        pts = cv["points"]
        step = max(1, int(np.ceil(len(pts) / max_points)))
        lab, hole, closed, off, cnt = (int(v) for v in table[i])
        stride = {"bezier": 8, "spline": 2, "polyline": 2}.get(m.params["curve_model"])
        nparams = cnt * stride if stride else 2 * (m.params["poly_degree"] + 1)
        out.append({"index": i, "label": lab, "is_hole": bool(hole), "closed": bool(closed), "segments": cnt,
                    "points": np.round(pts[::step], 2).tolist(), "parameters": np.round(data[off : off + nparams], 3).tolist()})
    palette = m.values("palette").tolist() if m.params["mode"] == "regions" else None
    return {"curve_model": m.params["curve_model"], "mode": m.params["mode"], "shape": list(m.shape), "palette": palette, "count": len(table), "curves": out}


@app.get("/api/models/{mid}/fourier/terms")
def fourier_terms(mid: str, n: int = Query(40, ge=1, le=1000), channel: int | None = None):
    m = _load_model(mid)
    if m.method != "fourier":
        raise HTTPException(422, "not a Fourier model")
    return {"terms": analysis.fourier_terms(m, n, channel), "shape": list(m.shape)}


@app.get("/api/models/{mid}/fourier/term/{term}")
def fourier_term(mid: str, term: int):
    m = _load_model(mid)
    if m.method != "fourier":
        raise HTTPException(422, "not a Fourier model")
    if not 0 <= term < m.indices("index").size:
        raise HTTPException(422, "term out of range")
    img = analysis.fourier_term_image(m, term)
    ch = int(m.indices("index")[term] // (m.shape[0] * (m.shape[1] // 2 + 1)))
    g = img[:, :, ch]
    amp = float(np.max(np.abs(g))) or 1.0
    return {"channel": ch, "amplitude": amp, "png": b64_png((0.5 + 0.5 * g / amp)[:, :, None]), "mapping": "0.5 + 0.5 * term / max|term|"}


# ====================================================================== formulas (equation text -> image)
class FormulaRequest(BaseModel):
    formula: str = Field(..., max_length=formula_mod.MAX_FORMULA_CHARS)
    width: int | None = Field(None, ge=1, le=formula_mod.MAX_SIDE)
    height: int | None = Field(None, ge=1, le=formula_mod.MAX_SIDE)
    range: Literal["clip", "minmax"] = "clip"
    save: bool = False
    name: str = Field("formula", max_length=120)
    reference_image_id: str | None = None


@app.get("/api/formula/language")
def formula_language():
    return formula_mod.LANGUAGE


@app.post("/api/formula/render")
async def formula_render(req: FormulaRequest, request: Request):
    r = await _run(W.formula_task, req.formula, req.width, req.height, req.range)
    disp = r["display"]
    out = {k: r[k] for k in ("channels", "colour_space", "size", "stats")}
    out["png"] = b64_png(disp)
    if req.reference_image_id:
        _image_meta(req.reference_image_id)
        ref_px = store.load_pixels(req.reference_image_id)
        ref = reference_display(ref_px, "gray") if disp.shape[2] == 1 else ref_px
        if ref.shape != disp.shape:
            out["comparison"] = {"error": f"shape {list(disp.shape)} differs from the reference {list(ref.shape)}"}
        else:
            out["comparison"] = {"reference_image_id": req.reference_image_id, **metrics.quality(ref, disp)}
    if req.save:
        h, w = disp.shape[:2]
        if min(h, w) < 8:
            raise HTTPException(422, "images must be at least 8x8 to be saved")
        u8 = np.rint(np.clip(disp, 0, 1) * 255).astype(np.uint8)
        opts = NormaliseOptions(max_dim=min(max(16, h, w), 1024), align=1)
        out["image"] = await run_in_threadpool(_ingest, u8, req.name or "formula", opts, "formula", "formula")
        _claim(request, out["image"]["id"])
    return out


# ====================================================================== reconstruction
class ReconstructRequest(BaseModel):
    model_id: str
    options: dict[str, Any] = {}
    evaluate: bool = True


@app.post("/api/reconstructions")
async def create_reconstruction(req: ReconstructRequest):
    s = _model_summary(req.model_id)
    allowed = {"top_n", "levels", "rank", "components", "degree"}
    if set(req.options) - allowed:
        raise HTTPException(422, f"options must be among {sorted(allowed)}")
    meta = await _run(W.reconstruct_task, str(DATA_DIR), req.model_id, req.options)
    if req.evaluate and s.get("image_id"):
        try:
            store.image_meta(s["image_id"])
            meta = await _run(W.evaluate_task, str(DATA_DIR), meta["id"], s["image_id"], s["colour_space"])
        except KeyError:
            meta["evaluation"] = "original image no longer available"
    return meta


@app.get("/api/reconstructions/{rid}")
def get_recon(rid: str):
    try:
        return store.recon_meta(rid)
    except KeyError:
        not_found("reconstruction", rid)


@app.get("/api/reconstructions/{rid}/png")
def recon_png(rid: str):
    get_recon(rid)
    return Response(png_bytes(store.load_recon(rid)["image"].astype(np.float64)), media_type="image/png")


@app.get("/api/reconstructions/{rid}/error")
def recon_error(rid: str, kind: Literal["abs", "signed"] = "abs"):
    get_recon(rid)
    p = store.recon_dir(rid) / "error.npz"
    if not p.exists():
        raise HTTPException(404, "no error map (reconstruction was not evaluated)")
    with np.load(p) as z:
        e = z[kind]
    return {"kind": kind, "max": float(np.abs(e).max()), "mean": float(np.abs(e).mean()), "map": b64_array(e)}


@app.get("/api/reconstructions/{rid}/spectrum")
def recon_spectrum(rid: str, channel: int = 0, max_side: int = Query(256, ge=32, le=1024)):
    get_recon(rid)
    X = store.load_recon(rid)["image"].astype(np.float64)
    s = analysis.spectrum(X, min(channel, X.shape[2] - 1), max_side)
    return {"log_magnitude": b64_array(s["log_magnitude"]), "radial_frequency": s["radial_frequency"], "radial_power": s["radial_power"]}


# ====================================================================== experiments
class Config(BaseModel):
    method: str
    params: dict[str, Any] = {}
    colour_space: Literal["rgb", "gray", "ycbcr"] | None = None
    label: str | None = None
    budgets: list[float] | None = None


class CompareRequest(BaseModel):
    image_id: str
    colour_space: Literal["rgb", "gray", "ycbcr"] = "rgb"
    seed: int = 0
    configs: list[Config]
    save_artifacts: bool = True


def _finish_experiment(kind):
    def done(job):
        store.save_experiment(job.id, {"id": job.id, "kind": kind, "image_id": job.request.get("image_id"), "created": job.created, "status": job.status, "request": job.request, "result": job.result})

    return done


@app.post("/api/experiments/compare")
async def compare(req: CompareRequest):
    _image_meta(req.image_id)
    if not 1 <= len(req.configs) <= MAX_CONFIGS:
        raise HTTPException(422, f"1..{MAX_CONFIGS} configs")
    for c in req.configs:
        validate_method(c.method, c.params)
    tasks = [(W.experiment_task, (str(DATA_DIR), req.image_id, c.method, c.params, c.colour_space or req.colour_space, req.seed, req.save_artifacts, True)) for c in req.configs]

    def combine(results):
        for c, r in zip(req.configs, results):
            r["label"] = c.label or c.method
            r.setdefault("method", c.method)
        mark_pareto(results)
        return {"records": results}

    job = jobs.submit("compare", req.model_dump(), tasks, combine, on_done=_finish_experiment("compare"))
    return job.view()


class RDRequest(BaseModel):
    image_id: str
    colour_space: Literal["rgb", "gray", "ycbcr"] = "rgb"
    seed: int = 0
    configs: list[Config]
    points: int | None = Field(None, ge=2, le=40)


@app.post("/api/experiments/rate-distortion")
async def rate_distortion(req: RDRequest):
    _image_meta(req.image_id)
    tasks, labels = [], []
    for c in req.configs:
        validate_method(c.method, c.params)
        spec = METHODS[c.method]
        if spec.budget is None:
            tasks.append((W.experiment_task, (str(DATA_DIR), req.image_id, c.method, c.params, c.colour_space or req.colour_space, req.seed, False, False)))
            labels.append((c.label or c.method, None, None))
            continue
        for b in c.budgets or budget_grid(spec, req.points):
            p = sweep_params(spec, c.params, b)
            validate_method(c.method, p)
            tasks.append((W.experiment_task, (str(DATA_DIR), req.image_id, c.method, p, c.colour_space or req.colour_space, req.seed, False, False)))
            labels.append((c.label or c.method, spec.budget, b))
    if len(tasks) > MAX_RD_POINTS:
        raise HTTPException(422, f"at most {MAX_RD_POINTS} sweep points")

    def combine(results):
        for (lab, bp, bv), r in zip(labels, results):
            r.update({"label": lab, "budget_param": bp, "budget_value": bv})
        mark_pareto(results, quality_key="psnr")
        mark_pareto(results, quality_key="ssim")
        k = knee_point(results)
        return {"records": results, "knee": {"label": k["label"], "budget_value": k["budget_value"]} if k else None}

    job = jobs.submit("rate_distortion", req.model_dump(), tasks, combine, on_done=_finish_experiment("rate_distortion"))
    return job.view()


class SearchRequest(BaseModel):
    image_id: str
    method: str
    params: dict[str, Any] = {}
    target_metric: Literal["psnr", "ssim", "mse", "rmse", "mae", "model_bytes", "bits_per_pixel", "compression_ratio"]
    target_value: float
    colour_space: Literal["rgb", "gray", "ycbcr"] = "rgb"
    seed: int = 0
    max_evals: int = Field(14, ge=3, le=40)


@app.post("/api/experiments/search")
async def search(req: SearchRequest):
    _image_meta(req.image_id)
    validate_method(req.method, req.params)
    if METHODS[req.method].budget is None:
        raise HTTPException(422, f"{req.method} has no budget parameter")
    task = (W.search_task, (str(DATA_DIR), req.image_id, req.method, req.params, req.target_metric, req.target_value, req.colour_space, req.seed, req.max_evals))
    job = jobs.submit("search", req.model_dump(), [task], lambda r: r[0], timeout=900, on_done=_finish_experiment("search"), progress_file=True)
    return job.view()


class AllocationRequest(BaseModel):
    image_id: str
    method: Literal["fourier", "wavelet", "dct"]
    params: dict[str, Any] = {}
    colour_space: Literal["rgb", "gray", "ycbcr"] = "ycbcr"
    seed: int = 0


@app.post("/api/experiments/allocation")
async def allocation(req: AllocationRequest):
    _image_meta(req.image_id)
    validate_method(req.method, req.params)
    job = jobs.submit("allocation", req.model_dump(), [(W.allocation_task, (str(DATA_DIR), req.image_id, req.method, req.params, req.colour_space, req.seed))], lambda r: {"records": r[0]}, on_done=_finish_experiment("allocation"))
    return job.view()


@app.get("/api/jobs")
def list_jobs(request: Request):
    return {"jobs": [j.view(include_result=False) for j in sorted(jobs.jobs.values(), key=lambda j: -j.created) if _owns(request, j.request.get("image_id"))]}


@app.get("/api/jobs/{jid}")
def get_job(jid: str):
    j = jobs.jobs.get(jid)
    if j is None:
        try:
            d = store.experiment(jid)
            return {"id": jid, "kind": d["kind"], "status": d["status"], "progress": 1.0, "result": d["result"], "request": d["request"], "created": d["created"]}
        except KeyError:
            not_found("job", jid)
    return j.view()


@app.delete("/api/jobs/{jid}")
def cancel_job(jid: str, request: Request):
    j = jobs.jobs.get(jid)
    if j is not None:
        _require_owner(request, "job", j.request.get("image_id"))
    return {"cancelled": jobs.cancel(jid)}


@app.get("/api/experiments")
def list_experiments(request: Request):
    return {"experiments": [e for e in store.list_experiments() if _owns(request, e.get("image_id"))]}


@app.get("/api/experiments/{eid}/export")
def export_experiment(eid: str, format: Literal["csv", "json"] = "csv"):
    try:
        d = store.experiment(eid)
    except KeyError:
        not_found("experiment", eid)
    res = d["result"]
    records = res.get("records") if isinstance(res, dict) and "records" in res else res.get("trace", []) if isinstance(res, dict) else res
    for r in records:
        r.pop("coefficient_histogram", None) if format == "csv" else None
    name = f"e2i_{d['kind']}_{eid}"
    if format == "json":
        doc = {"experiment": {k: d[k] for k in ("id", "kind", "image_id", "created", "request")}, "image": store.image_meta(d["image_id"]) if d.get("image_id") else None, "result": res}
        return JSONResponse(doc, headers={"Content-Disposition": f'attachment; filename="{name}.json"'})
    return PlainTextResponse(export.records_csv(records), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{name}.csv"'})
