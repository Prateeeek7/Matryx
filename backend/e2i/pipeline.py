"""End-to-end pipeline: normalised image -> model -> bytes -> independent decode -> metrics.

``run_experiment`` is the unit of every comparison, sweep and optimisation in the
project. It always round-trips through the serialised archive, so the reported
reconstruction is produced from exactly the bytes that are counted as the rate.
"""

from __future__ import annotations

import platform
import time
import tracemalloc

import numpy as np

from . import __version__
from .core import metrics
from .core.cache import NullCache, TransformCache, cache_key
from .core.colour import reference_display, to_working
from .core.model import MathModel
from .reconstruct.engine import reconstruct, reconstruct_working
from .registry import METHODS
from .transforms.base import EncodeContext, resolve_params

LINEAR_RESIDUAL_METHODS = {"fourier", "wavelet", "dct", "svd", "pca", "sparse_dictionary"}


def _versions():
    import cv2
    import pywt
    import scipy
    import skimage
    import sklearn

    return {
        "e2i": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pywavelets": pywt.__version__,
        "opencv": cv2.__version__,
        "scikit-image": skimage.__version__,
        "scikit-learn": sklearn.__version__,
    }


def encode_working(X: np.ndarray, colour_space: str, method: str, params: dict | None, ctx: EncodeContext) -> MathModel:
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    spec = METHODS[method]
    if method == "hybrid":
        return _encode_hybrid(X, colour_space, params or {}, ctx)
    p = resolve_params(spec.schema, params)
    t0 = time.perf_counter()
    model = spec.encode(X, colour_space, p, ctx.bind(X))
    model.meta["encode_seconds"] = time.perf_counter() - t0
    model.meta["status"] = spec.status
    return model


def _encode_hybrid(X, colour_space, params, ctx: EncodeContext) -> MathModel:
    spec = METHODS["hybrid"]
    p = resolve_params(spec.schema, params)
    base, resid = p["base"], p["residual"]
    if base.get("method") in (None, "hybrid") or resid.get("method") not in LINEAR_RESIDUAL_METHODS:
        raise ValueError(f"hybrid needs a non-hybrid base and a residual method in {sorted(LINEAR_RESIDUAL_METHODS)}")
    t0 = time.perf_counter()
    bm = encode_working(X, colour_space, base["method"], base.get("params"), ctx)
    R = X - reconstruct_working(bm)
    rm = encode_working(R, colour_space, resid["method"], resid.get("params"), ctx.derive("residual:" + cache_key(base)))
    rep = "geometric_approximation" if bm.representation == "geometric_approximation" else "lossy_approximation"
    m = MathModel(
        method="hybrid",
        representation=rep,
        shape=X.shape,
        colour_space=colour_space,
        params={"base": {"method": bm.method, "params": bm.params}, "residual": {"method": rm.method, "params": rm.params}},
        basis={"form": "f = f_base + f_residual", "base": bm.method, "residual": rm.method},
        children={"base": bm, "residual": rm},
    )
    m.meta.update(
        {
            "encode_seconds": time.perf_counter() - t0,
            "status": "implemented",
            "residual_rms": float(np.sqrt(np.mean(R**2))),
            "total_coefficients": int(X.size),
        }
    )
    return m


def classify(model: MathModel, X: np.ndarray) -> None:
    """Replace the nominal representation label by a verified one where possible.

    exact_numerical  : decode equals the working image to 1e-9 (float round-off)
    lossless_storage : decode rounds to the identical 8-bit image
    otherwise the encoder's label (lossy / geometric) stands.
    """
    if METHODS[model.method].always_lossy or model.representation == "geometric_approximation":
        model.meta["representation_verified"] = False
        return
    rec = reconstruct_working(model)
    err = float(np.max(np.abs(rec - X)))
    model.meta["verification_max_abs_error"] = err
    model.meta["representation_verified"] = True
    if err < 1e-9:
        model.representation = "exact_numerical"
    elif np.array_equal(np.rint(np.clip(rec, 0, 1) * 255), np.rint(np.clip(X, 0, 1) * 255)):
        model.representation = "lossless_storage"
    elif model.representation in ("exact_numerical", "lossless_storage"):
        model.representation = "lossy_approximation"


def encode(display: np.ndarray, colour_space: str, method: str, params: dict | None, ctx: EncodeContext | None = None, verify: bool = True) -> MathModel:
    ctx = ctx or EncodeContext()
    X = to_working(display, colour_space)
    model = encode_working(X, colour_space, method, params, ctx)
    model.meta["display_channels"] = 1 if (colour_space == "gray" or display.shape[2] == 1) else 3
    model.meta["seed"] = ctx.seed
    model.meta["cache"] = list(ctx.cache_log)
    model.meta["software"] = _versions()
    if verify:
        classify(model, X)
    return model


def evaluate(model_bytes: bytes, display: np.ndarray, options: dict | None = None) -> dict:
    """Decode from bytes alone, then score against the reference."""
    model = MathModel.from_bytes(model_bytes)
    rec, info = reconstruct(model, options)
    ref = reference_display(display, model.colour_space)
    q = metrics.quality(ref, rec)
    r = metrics.rate(len(model_bytes), ref.shape, model.coefficient_count(), pixel_values=int(np.prod(model.shape)))
    return {"quality": q, "rate": r, "decode": info, "reconstruction": rec, "reference": ref, "model": model}


def run_experiment(
    display: np.ndarray,
    method: str,
    params: dict | None = None,
    colour_space: str = "rgb",
    seed: int = 0,
    cache: TransformCache | None = None,
    image_digest: str = "",
    measure_memory: bool = True,
    keep_arrays: bool = False,
) -> dict:
    ctx = EncodeContext(cache=cache or NullCache(), image_digest=image_digest, seed=seed)
    if measure_memory:
        tracing = tracemalloc.is_tracing()
        if not tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
    t0 = time.perf_counter()
    model = encode(display, colour_space, method, params, ctx)
    data = model.to_bytes()
    t1 = time.perf_counter()
    enc_peak = tracemalloc.get_traced_memory()[1] if measure_memory else None
    if measure_memory:
        tracemalloc.reset_peak()
    ev = evaluate(data, display)
    t2 = time.perf_counter()
    dec_peak = tracemalloc.get_traced_memory()[1] if measure_memory else None
    if measure_memory and not tracing:
        tracemalloc.stop()
    rec = {
        "method": method,
        "params": model.params,
        "colour_space": colour_space,
        "seed": seed,
        "status": METHODS[method].status,
        "representation": model.representation,
        "shape": list(ev["reference"].shape),
        **ev["quality"],
        **ev["rate"],
        "encode_seconds": t1 - t0,
        "decode_seconds": ev["decode"]["decode_seconds"],
        "total_seconds": t2 - t0,
        "encode_peak_bytes": enc_peak,
        "decode_peak_bytes": dec_peak,
        "cache": model.meta.get("cache", []),
        "out_of_range_fraction": ev["decode"]["fraction_out_of_range_before_clip"],
    }
    if keep_arrays:
        rec["_model"] = model
        rec["_bytes"] = data
        rec["_reconstruction"] = ev["reconstruction"]
        rec["_reference"] = ev["reference"]
    return rec
