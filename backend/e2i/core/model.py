"""The MathModel container: the ONLY object passed from analysis to synthesis.

A MathModel holds everything needed to regenerate an image from mathematics:

* ``method``          – which decoder to run
* ``representation``  – exact_numerical | lossless_storage | lossy_approximation |
                        geometric_approximation (honesty label, see docs/METHODOLOGY.md)
* ``shape``           – (H, W, C) of the image in the working colour space
* ``colour_space``    – rgb | gray | ycbcr (the decoder converts back to display RGB)
* ``params``          – transformation parameters used by the encoder
* ``basis``           – human/machine readable description of the basis functions
* ``arrays``          – coefficient arrays (possibly quantised / sparse-indexed)
* ``meta``            – quantisation tables, precision, counts, timing, provenance
* ``children``        – nested sub-models (hybrid representations)

Serialisation is a NumPy ``.npz`` (zip, deflate) archive. The JSON header lives in
the archive as a uint8 array named ``__header__``; arrays are stored under
``<prefix>a/<name>``.  The byte length of this archive is the *rate* reported by
every experiment: no metric in this project is computed from an estimated size.
"""

from __future__ import annotations

import io
import json
import zlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

FORMAT = "e2i-model"
FORMAT_VERSION = 1

REPRESENTATIONS = (
    "exact_numerical",  # full-precision coefficients of an invertible transform
    "lossless_storage",  # quantised/integer storage that decodes to the exact 8-bit image
    "lossy_approximation",  # retained subset of coefficients and/or quantised values
    "geometric_approximation",  # curves / regions; not a pixel-exact representation
)

PRECISIONS = ("float64", "float32", "float16", "q16", "q12", "q10", "q8", "q6", "q4")


# --------------------------------------------------------------------------- values
def _q_bits(precision: str) -> int | None:
    return int(precision[1:]) if precision.startswith("q") else None


def encode_values(values: np.ndarray, precision: str) -> tuple[np.ndarray, dict]:
    """Encode a real array at the requested numerical precision.

    Floating precisions cast. ``qB`` precisions apply uniform scalar quantisation
    on [min, max] with 2**B levels (mid-rise reconstruction at level centres is not
    used: levels include both end-points so min and max are exactly representable).
    """
    values = np.asarray(values)
    if np.iscomplexobj(values):
        raise TypeError("encode_values expects a real array; split complex first")
    if precision not in PRECISIONS:
        raise ValueError(f"unknown precision {precision!r}")
    bits = _q_bits(precision)
    if bits is None:
        return values.astype(precision), {"kind": "float", "dtype": precision}
    v = values.astype(np.float64)
    if v.size == 0:
        return v.astype(np.uint8), {"kind": "uniform", "bits": bits, "lo": 0.0, "hi": 0.0}
    lo, hi = float(v.min()), float(v.max())
    levels = (1 << bits) - 1
    if hi - lo < 1e-300:
        q = np.zeros(v.shape, np.uint8 if bits <= 8 else np.uint16)
    else:
        q = np.rint((v - lo) / (hi - lo) * levels)
        q = q.astype(np.uint8 if bits <= 8 else np.uint16)
    return q, {"kind": "uniform", "bits": bits, "lo": lo, "hi": hi}


def decode_values(stored: np.ndarray, info: dict) -> np.ndarray:
    if info["kind"] == "float":
        return stored.astype(np.float64)
    levels = (1 << info["bits"]) - 1
    lo, hi = info["lo"], info["hi"]
    if hi - lo < 1e-300:
        return np.full(stored.shape, lo, np.float64)
    return lo + stored.astype(np.float64) * ((hi - lo) / levels)


# -------------------------------------------------------------------------- indices
def _min_uint(maxval: int):
    for dt in (np.uint8, np.uint16, np.uint32, np.uint64):
        if maxval <= np.iinfo(dt).max:
            return dt
    raise OverflowError


def encode_indices(flat_idx: np.ndarray, total: int) -> tuple[np.ndarray, dict]:
    """Encode a sorted set of flat indices into ``range(total)``.

    Two encodings are evaluated and the one with the smaller deflate size wins:
    a packed occupancy bitmask (total/8 bytes before deflate) or first-order
    deltas in the narrowest unsigned dtype.
    """
    idx = np.unique(np.asarray(flat_idx, dtype=np.int64))
    mask = np.zeros(total, dtype=bool)
    mask[idx] = True
    packed = np.packbits(mask)
    deltas = np.diff(idx, prepend=0) if idx.size else idx
    deltas = deltas.astype(_min_uint(int(deltas.max()) if deltas.size else 0))
    size_mask = len(zlib.compress(packed.tobytes(), 6))
    size_delta = len(zlib.compress(deltas.tobytes(), 6))
    if size_mask <= size_delta:
        return packed, {"kind": "bitmask", "total": int(total), "count": int(idx.size)}
    return deltas, {"kind": "delta", "total": int(total), "count": int(idx.size)}


def decode_indices(stored: np.ndarray, info: dict) -> np.ndarray:
    if info["kind"] == "bitmask":
        mask = np.unpackbits(stored, count=info["total"]).astype(bool)
        return np.flatnonzero(mask)
    return np.cumsum(stored.astype(np.int64))


# ---------------------------------------------------------------------------- model
@dataclass
class MathModel:
    method: str
    representation: str
    shape: tuple[int, int, int]
    colour_space: str
    params: dict[str, Any] = field(default_factory=dict)
    basis: dict[str, Any] = field(default_factory=dict)
    arrays: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    children: dict[str, "MathModel"] = field(default_factory=dict)

    def __post_init__(self):
        if self.representation not in REPRESENTATIONS:
            raise ValueError(f"representation must be one of {REPRESENTATIONS}")
        self.shape = tuple(int(s) for s in self.shape)
        self.meta.setdefault("encodings", {})

    # ---- typed helpers used by encoders and decoders -------------------------
    def put_values(self, name: str, values: np.ndarray, precision: str = "float32") -> None:
        values = np.asarray(values)
        if np.iscomplexobj(values):
            self.put_values(name + ".re", values.real, precision)
            self.put_values(name + ".im", values.imag, precision)
            self.meta["encodings"][name] = {"kind": "complex"}
            return
        stored, info = encode_values(values, precision)
        self.arrays[name] = stored
        self.meta["encodings"][name] = info

    def values(self, name: str) -> np.ndarray:
        info = self.meta["encodings"].get(name)
        if info is None:
            return self.arrays[name].astype(np.float64)
        if info["kind"] == "complex":
            return self.values(name + ".re") + 1j * self.values(name + ".im")
        if info["kind"] in ("bitmask", "delta"):
            raise TypeError(f"{name} holds indices; use indices()")
        return decode_values(self.arrays[name], info)

    def put_indices(self, name: str, flat_idx: np.ndarray, total: int) -> None:
        stored, info = encode_indices(flat_idx, total)
        self.arrays[name] = stored
        self.meta["encodings"][name] = info

    def indices(self, name: str) -> np.ndarray:
        return decode_indices(self.arrays[name], self.meta["encodings"][name])

    def put_raw(self, name: str, arr: np.ndarray) -> None:
        """Store an array verbatim (integers, structural tables)."""
        self.arrays[name] = np.ascontiguousarray(arr)
        self.meta["encodings"][name] = {"kind": "raw", "dtype": str(arr.dtype)}

    def raw(self, name: str) -> np.ndarray:
        return self.arrays[name]

    # ---- accounting ----------------------------------------------------------
    def coefficient_count(self) -> int:
        """Number of stored scalar numbers (all arrays, all children)."""
        n = 0
        for name, arr in self.arrays.items():
            info = self.meta["encodings"].get(name, {})
            if info.get("kind") == "bitmask":
                continue  # occupancy map is side information, not coefficients
            if info.get("kind") == "delta":
                continue
            n += int(arr.size)
        return n + sum(c.coefficient_count() for c in self.children.values())

    def header(self) -> dict:
        return {
            "format": FORMAT,
            "format_version": FORMAT_VERSION,
            "method": self.method,
            "representation": self.representation,
            "shape": list(self.shape),
            "colour_space": self.colour_space,
            "params": self.params,
            "basis": self.basis,
            "meta": self.meta,
            "arrays": {k: {"dtype": str(v.dtype), "shape": list(v.shape)} for k, v in self.arrays.items()},
            "children": {k: c.header() for k, c in self.children.items()},
        }

    # ---- serialisation -------------------------------------------------------
    def _flatten(self, prefix: str, out: dict) -> None:
        for k, v in self.arrays.items():
            out[f"{prefix}a/{k}"] = v
        for ck, c in self.children.items():
            c._flatten(f"{prefix}c/{ck}/", out)

    def to_bytes(self) -> bytes:
        payload: dict[str, np.ndarray] = {}
        self._flatten("", payload)
        header = json.dumps(self.header(), separators=(",", ":"), default=_json_default)
        payload["__header__"] = np.frombuffer(header.encode("utf-8"), dtype=np.uint8)
        buf = io.BytesIO()
        np.savez_compressed(buf, **payload)
        return buf.getvalue()

    @staticmethod
    def from_bytes(data: bytes) -> "MathModel":
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            files = {k: z[k] for k in z.files}
        header = json.loads(files.pop("__header__").tobytes().decode("utf-8"))
        if header.get("format") != FORMAT:
            raise ValueError("not an Equation2Image model archive")
        return MathModel._from_header(header, files, "")

    @staticmethod
    def _from_header(h: dict, files: dict, prefix: str) -> "MathModel":
        arrays = {k: files[f"{prefix}a/{k}"] for k in h["arrays"]}
        m = MathModel(
            method=h["method"],
            representation=h["representation"],
            shape=tuple(h["shape"]),
            colour_space=h["colour_space"],
            params=h["params"],
            basis=h["basis"],
            arrays=arrays,
            meta=h["meta"],
        )
        m.children = {k: MathModel._from_header(ch, files, f"{prefix}c/{k}/") for k, ch in h["children"].items()}
        return m


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")
