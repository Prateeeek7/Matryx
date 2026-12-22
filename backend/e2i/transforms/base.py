"""Shared encoder infrastructure: context, parameter schema, coefficient selection."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np

from ..core.cache import NullCache, TransformCache, cache_key
from ..core.model import PRECISIONS


@dataclass
class EncodeContext:
    cache: TransformCache = field(default_factory=NullCache)
    image_digest: str = ""
    seed: int = 0
    cache_log: list = field(default_factory=list)

    def cached(self, name: str, params: dict, fn: Callable[[], dict[str, np.ndarray]]):
        if not self.image_digest:
            v, hit = fn(), False
        else:
            v, hit = self.cache.get_or_compute(cache_key(self.image_digest, name, params), fn)
        self.cache_log.append({"intermediate": name, "hit": hit})
        return v

    def bind(self, X: np.ndarray) -> "EncodeContext":
        """Context whose cache keys are tied to the exact array being encoded.

        The caller's digest identifies the source image only; the same image in
        another colour space, or a hybrid residual, is a different array, so the
        key also carries dtype, shape and a SHA-256 of the array bytes."""
        if not self.image_digest:
            return self
        a = np.ascontiguousarray(X)
        h = hashlib.sha256(a.view(np.uint8).reshape(-1)).hexdigest()[:32]
        return EncodeContext(self.cache, f"{self.image_digest}|{a.dtype}{a.shape}|{h}", self.seed, self.cache_log)

    def derive(self, suffix: str) -> "EncodeContext":
        return EncodeContext(self.cache, f"{self.image_digest}:{suffix}" if self.image_digest else "", self.seed, self.cache_log)


@dataclass
class Param:
    name: str
    type: str  # int | float | choice | bool | object
    default: Any
    description: str
    min: float | None = None
    max: float | None = None
    options: list | None = None
    step: float | None = None
    log: bool = False

    def to_json(self):
        return {k: v for k, v in asdict(self).items() if v is not None}


PRECISION_PARAM = Param(
    "precision",
    "choice",
    "float32",
    "Numerical precision of stored coefficients. qB = uniform scalar quantisation with 2^B levels.",
    options=list(PRECISIONS),
)


def resolve_params(schema: list[Param], given: dict | None) -> dict:
    given = dict(given or {})
    out = {}
    for p in schema:
        v = given.pop(p.name, p.default)
        if p.type == "int":
            v = int(v)
        elif p.type == "float":
            v = float(v)
        elif p.type == "bool":
            v = bool(v)
        elif p.type == "choice" and v not in p.options:
            raise ValueError(f"{p.name} must be one of {p.options}, got {v!r}")
        if p.type in ("int", "float"):
            if p.min is not None and v < p.min:
                raise ValueError(f"{p.name}={v} below minimum {p.min}")
            if p.max is not None and v > p.max:
                raise ValueError(f"{p.name}={v} above maximum {p.max}")
        out[p.name] = v
    if given:
        raise ValueError(f"unknown parameters: {sorted(given)}")
    return out


# ------------------------------------------------------------------ selection
RETENTION = ["top_k", "threshold", "energy"]


def select_indices(
    mags: np.ndarray,
    strategy: str,
    keep: float = 0.1,
    threshold: float = 0.0,
    energy: float = 0.99,
    weights: np.ndarray | None = None,
    forced: np.ndarray | None = None,
) -> np.ndarray:
    """Return sorted flat indices of retained coefficients.

    * ``top_k``     – the ceil(keep * N) largest magnitudes (MSE-optimal for an
                      orthonormal basis, by Parseval's theorem)
    * ``threshold`` – every |c| >= threshold
    * ``energy``    – the smallest set whose (weighted) energy reaches ``energy``
                      of the total
    ``weights`` gives the multiplicity of each coefficient in the full basis
    (e.g. 2 for non-self-conjugate rfft bins). ``forced`` indices are always kept.
    """
    m = np.asarray(mags, dtype=np.float64).ravel()
    w = np.ones_like(m) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    n = m.size
    if strategy == "top_k":
        k = int(np.clip(np.ceil(keep * n), 1, n))
        sel = np.argpartition(-(m * np.sqrt(w)), k - 1)[:k] if k < n else np.arange(n)
    elif strategy == "threshold":
        sel = np.flatnonzero(m >= threshold)
    elif strategy == "energy":
        e = w * m * m
        order = np.argsort(-e, kind="stable")
        c = np.cumsum(e[order])
        total = c[-1] if c.size else 0.0
        k = n if total <= 0 else int(np.searchsorted(c, energy * total) + 1)
        sel = order[: min(k, n)]
    else:
        raise ValueError(f"unknown retention strategy {strategy}")
    if forced is not None and len(forced):
        sel = np.union1d(sel, forced)
    return np.sort(sel)


def energy_fraction(all_mags: np.ndarray, kept: np.ndarray, weights: np.ndarray | None = None) -> float:
    m = np.asarray(all_mags, dtype=np.float64).ravel()
    w = np.ones_like(m) if weights is None else np.asarray(weights).ravel()
    tot = float(np.sum(w * m * m))
    return 1.0 if tot == 0 else float(np.sum(w[kept] * m[kept] ** 2) / tot)
