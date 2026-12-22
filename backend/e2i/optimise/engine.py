"""Optimisation: rate-distortion sweeps, budget search, Pareto analysis.

Every evaluation calls :func:`e2i.pipeline.run_experiment`, i.e. an actual
encode -> serialise -> decode-from-bytes -> measure cycle. The rate axis is the
measured archive length in bytes.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from ..pipeline import run_experiment
from ..registry import METHODS, budget_grid, sweep_params

QUALITY_METRICS = {"psnr": +1, "ssim": +1, "mse": -1, "rmse": -1, "mae": -1}

Progress = Callable[[float, str], None] | None


def _strip(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if not k.startswith("_")}


# ------------------------------------------------------------------ sweeps
def rate_distortion(
    display: np.ndarray,
    configs: list[dict],
    colour_space: str = "rgb",
    seed: int = 0,
    cache=None,
    digest: str = "",
    points: int | None = None,
    progress: Progress = None,
) -> list[dict]:
    """configs: [{"method", "params"?, "budgets"?}] -> one record per (method, budget)."""
    jobs = []
    for cfg in configs:
        spec = METHODS[cfg["method"]]
        if spec.budget is None:
            jobs.append((cfg["method"], cfg.get("params") or {}, None, None))
            continue
        budgets = cfg.get("budgets") or budget_grid(spec, points)
        for b in budgets:
            jobs.append((cfg["method"], sweep_params(spec, cfg.get("params") or {}, b), spec.budget, b))
    out = []
    for i, (m, p, bname, b) in enumerate(jobs):
        if progress:
            progress(i / max(len(jobs), 1), f"{m} {bname}={b}")
        try:
            r = run_experiment(display, m, p, colour_space, seed, cache, digest, measure_memory=False)
            r.update({"budget_param": bname, "budget_value": b, "error": None})
        except Exception as e:  # keep the sweep going; record the failure honestly
            r = {"method": m, "params": p, "budget_param": bname, "budget_value": b, "error": f"{type(e).__name__}: {e}"}
        out.append(_strip(r))
    if progress:
        progress(1.0, "done")
    mark_pareto(out)
    return out


def mark_pareto(records: list[dict], rate_key: str = "model_bytes", quality_key: str = "psnr") -> None:
    """Flag records that are non-dominated in (lower rate, higher quality)."""
    ok = [r for r in records if r.get("error") is None and r.get(rate_key) is not None]
    for r in records:
        r[f"pareto_{quality_key}"] = False

    def q(r):
        v = r.get(quality_key)
        if quality_key == "psnr" and r.get("psnr_infinite"):
            return math.inf
        return -math.inf if v is None else v * QUALITY_METRICS.get(quality_key, 1)

    pts = sorted(ok, key=lambda r: (r[rate_key], -q(r)))
    best = -math.inf
    for r in pts:
        if q(r) > best:
            r[f"pareto_{quality_key}"] = True
            best = q(r)


def knee_point(records: list[dict], rate_key="model_bytes", quality_key="psnr") -> dict | None:
    """Pareto point maximising distance to the chord between the front's ends (log-rate)."""
    front = sorted([r for r in records if r.get(f"pareto_{quality_key}") and r.get(quality_key) is not None], key=lambda r: r[rate_key])
    if len(front) < 3:
        return front[-1] if front else None
    x = np.log([r[rate_key] for r in front])
    y = np.array([r[quality_key] for r in front], float)
    xn = (x - x.min()) / max(np.ptp(x), 1e-12)
    yn = (y - y.min()) / max(np.ptp(y), 1e-12)
    d = np.abs((yn[-1] - yn[0]) * xn - (xn[-1] - xn[0]) * yn + xn[-1] * yn[0] - yn[-1] * xn[0])
    return front[int(np.argmax(d))]


def scalarised_choice(records: list[dict], lam: float, quality_key="mse") -> dict | None:
    """argmin_r D(r) + lam * R(r)  with D = MSE and R = bits per pixel (Lagrangian RD)."""
    ok = [r for r in records if r.get("error") is None and r.get(quality_key) is not None]
    if not ok:
        return None
    return min(ok, key=lambda r: r[quality_key] + lam * r["bits_per_pixel"])


# ------------------------------------------------------------------ search
def _budget_bounds(method: str, shape) -> tuple[float, float, str, int]:
    """(lo, hi, scale, direction): direction +1 if a larger value means more coefficients."""
    spec = METHODS[method]
    b = spec.budget
    par = next(p for p in spec.schema if p.name == b)
    lo, hi = par.min, par.max
    h, w = shape[:2]
    caps = {
        ("svd", "rank"): min(h, w),
        ("polynomial", "degree_x"): w - 1,
        ("interpolation", "samples"): h * w,
        ("rbf", "centres_x"): min(256, w),
        ("gmm", "components"): 256,
        ("pca", "components"): 3 * 16 * 16,
        ("sparse_dictionary", "sparsity"): 64,
    }
    hi = min(hi, caps.get((method, b), hi))
    if b == "keep":
        lo = max(lo, 1e-4)
    direction = -1 if b == "tolerance" else +1
    scale = "int" if par.type == "int" else ("log" if (par.log or b == "tolerance") else "linear")
    return float(lo), float(hi), scale, direction


def search_budget(
    display: np.ndarray,
    method: str,
    params: dict | None,
    target_metric: str,
    target_value: float,
    colour_space: str = "rgb",
    seed: int = 0,
    cache=None,
    digest: str = "",
    max_evals: int = 14,
    progress: Progress = None,
) -> dict:
    """Bisection on the method's budget parameter.

    Quality targets (psnr, ssim >= v; mse, rmse, mae <= v): the *smallest*
    representation meeting the target. Rate target (model_bytes <= v): the
    *best-quality* representation that fits. Assumes monotonicity of the metric
    in the budget, which holds for nested retention sets (top_k, rank, ...) and is
    checked: the returned trace contains every evaluation.
    """
    spec = METHODS[method]
    if spec.budget is None:
        raise ValueError(f"{method} has no budget parameter to optimise")
    lo, hi, scale, direction = _budget_bounds(method, display.shape)
    rate_target = target_metric in ("model_bytes", "bits_per_pixel", "compression_ratio")
    trace = []

    def to_param(t):  # t in [0,1] -> budget value, increasing in coefficient count
        u = t if direction > 0 else 1 - t
        if scale == "log":
            v = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
        else:
            v = lo + u * (hi - lo)
        return int(round(v)) if scale == "int" else float(v)

    def ok(rec):
        v = rec.get(target_metric)
        if target_metric == "psnr" and rec.get("psnr_infinite"):
            return True
        if v is None:
            return False
        if target_metric == "compression_ratio":
            return v >= target_value
        if rate_target:
            return v <= target_value
        return v >= target_value if QUALITY_METRICS[target_metric] > 0 else v <= target_value

    def evaluate(t):
        v = to_param(t)
        for r in trace:
            if r["budget_value"] == v:
                return r
        r = _strip(run_experiment(display, method, sweep_params(spec, params or {}, v), colour_space, seed, cache, digest, measure_memory=False))
        r.update({"budget_param": spec.budget, "budget_value": v, "satisfies": ok(r)})
        trace.append(r)
        if progress:
            progress(min(len(trace) / max_evals, 0.99), f"{spec.budget}={v}")
        return r

    a, b = 0.0, 1.0
    ra, rb = evaluate(a), evaluate(b)
    if rate_target:
        # feasible set is t <= t*; maximise t
        if not ra["satisfies"]:
            return {"found": False, "best": None, "trace": trace, "reason": "even the smallest budget exceeds the rate target"}
        if rb["satisfies"]:
            best = rb
        else:
            for _ in range(4 * max_evals):
                if len(trace) >= max_evals or to_param(a) == to_param(b) or (scale == "int" and abs(to_param(b) - to_param(a)) <= 1):
                    break
                mid = (a + b) / 2
                (a, b) = (mid, b) if evaluate(mid)["satisfies"] else (a, mid)
            best = max((r for r in trace if r["satisfies"]), key=lambda r: r["model_bytes"])
    else:
        if not rb["satisfies"]:
            return {"found": False, "best": None, "trace": trace, "reason": "target not reachable within the parameter range"}
        if ra["satisfies"]:
            best = ra
        else:
            for _ in range(4 * max_evals):
                if len(trace) >= max_evals or to_param(a) == to_param(b) or (scale == "int" and abs(to_param(b) - to_param(a)) <= 1):
                    break
                mid = (a + b) / 2
                (a, b) = (a, mid) if evaluate(mid)["satisfies"] else (mid, b)
            best = min((r for r in trace if r["satisfies"]), key=lambda r: r["model_bytes"])
    if progress:
        progress(1.0, "done")
    vals = sorted(trace, key=lambda r: r["model_bytes"])
    q = [r.get("psnr") or 1e9 for r in vals]
    return {
        "found": True,
        "best": best,
        "trace": trace,
        "monotone_in_rate": bool(np.all(np.diff(q) >= -1e-6)),
        "bounds": {"lo": lo, "hi": hi, "scale": scale, "direction": direction},
    }


# ------------------------------------------------------------------ allocation
def allocation_study(display, method: str, params: dict | None, colour_space="ycbcr", seed=0, cache=None, digest="") -> list[dict]:
    """Global (MSE-optimal under Parseval) vs equal per-channel coefficient allocation."""
    if method not in ("fourier", "wavelet", "dct"):
        raise ValueError("allocation study applies to fourier, wavelet and dct")
    out = []
    for alloc in ("global", "per_channel"):
        p = {**(params or {}), "allocation": alloc}
        r = _strip(run_experiment(display, method, p, colour_space, seed, cache, digest, measure_memory=False))
        r["allocation"] = alloc
        out.append(r)
    return out
