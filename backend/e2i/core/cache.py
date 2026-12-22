"""Cache for intermediate mathematical representations.

Full transforms (complete FFT spectra, complete wavelet decompositions, complete
SVDs, k-means palettes ...) depend only on the image and the *transform*
parameters, not on the retention budget. Caching them makes parameter sweeps
cheap while keeping every reported result an actual computation: each encoder
records in ``model.meta['cache']`` whether its intermediate came from the cache.

Two tiers: an in-process LRU bounded by bytes, and an optional on-disk ``.npz``
store shared between worker processes.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Callable

import numpy as np


def cache_key(*parts) -> str:
    blob = json.dumps(parts, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:32]


class TransformCache:
    def __init__(self, directory: str | os.PathLike | None = None, max_bytes: int = 512 * 1024 * 1024):
        self.dir = Path(directory) if directory else None
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self._mem: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _size(v: dict[str, np.ndarray]) -> int:
        return sum(a.nbytes for a in v.values())

    def _put_mem(self, key, value):
        with self._lock:
            if key in self._mem:
                return
            self._mem[key] = value
            self._bytes += self._size(value)
            while self._bytes > self.max_bytes and self._mem:
                _, old = self._mem.popitem(last=False)
                self._bytes -= self._size(old)

    def get(self, key: str) -> dict[str, np.ndarray] | None:
        with self._lock:
            if key in self._mem:
                self._mem.move_to_end(key)
                return self._mem[key]
        if self.dir:
            p = self.dir / f"{key}.npz"
            if p.exists():
                try:
                    with np.load(p, allow_pickle=False) as z:
                        v = {k: z[k] for k in z.files}
                    self._put_mem(key, v)
                    return v
                except Exception:
                    p.unlink(missing_ok=True)
        return None

    def put(self, key: str, value: dict[str, np.ndarray]) -> None:
        self._put_mem(key, value)
        if self.dir:
            tmp = self.dir / f"{key}.{os.getpid()}.tmp.npz"
            np.savez(tmp, **value)
            os.replace(tmp, self.dir / f"{key}.npz")

    def get_or_compute(self, key: str, fn: Callable[[], dict[str, np.ndarray]]) -> tuple[dict[str, np.ndarray], bool]:
        v = self.get(key)
        if v is not None:
            self.hits += 1
            return v, True
        self.misses += 1
        v = fn()
        self.put(key, v)
        return v, False


class NullCache(TransformCache):
    def __init__(self):
        super().__init__(None, 0)

    def get(self, key):
        return None

    def put(self, key, value):
        pass
