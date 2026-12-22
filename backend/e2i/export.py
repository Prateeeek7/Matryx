"""Export formats and semantic coefficient tables.

* npz   the native archive (NumPy-compatible: ``np.load(path)``; header in ``__header__``)
* json  the full model with every array base64-encoded (dtype + shape preserved);
        ``model_from_json`` restores a bit-identical MathModel
* csv   one tidy row per stored coefficient, with semantic coordinates
* tex   standalone LaTeX document (see e2i.latex)
"""

from __future__ import annotations

import base64
import csv
import io
import json

import numpy as np

from .core.model import MathModel, _json_default


# ------------------------------------------------------------------ JSON
def model_to_json(m: MathModel) -> str:
    def enc(mm: MathModel):
        h = mm.header()
        h["array_data"] = {
            k: {"dtype": str(v.dtype), "shape": list(v.shape), "encoding": "base64-little-endian", "data": base64.b64encode(np.ascontiguousarray(v).astype(v.dtype.newbyteorder("<")).tobytes()).decode()}
            for k, v in mm.arrays.items()
        }
        h["children"] = {k: enc(c) for k, c in mm.children.items()}
        return h

    return json.dumps(enc(m), default=_json_default, indent=1)


def model_from_json(text: str) -> MathModel:
    def dec(h):
        arrays = {k: np.frombuffer(base64.b64decode(a["data"]), dtype=np.dtype(a["dtype"]).newbyteorder("<")).astype(a["dtype"]).reshape(a["shape"]) for k, a in h["array_data"].items()}
        m = MathModel(h["method"], h["representation"], tuple(h["shape"]), h["colour_space"], h["params"], h["basis"], arrays, h["meta"])
        m.children = {k: dec(c) for k, c in h["children"].items()}
        return m

    return dec(json.loads(text))


# ------------------------------------------------------------------ tables
def coefficient_table(m: MathModel, array: str | None = None) -> tuple[list[str], np.ndarray]:
    """(columns, rows) of decoded coefficients with semantic indices."""
    h, w, c = m.shape
    meth = m.method
    if meth == "hybrid":
        child = array if array in m.children else "base"
        return coefficient_table(m.children[child], None)
    if meth == "rbf":
        W = m.values("weights")
        ky, kx = W.shape[1:]
        ch, i, j = np.indices(W.shape)
        cy, cx = np.linspace(-1, 1, ky)[i], np.linspace(-1, 1, kx)[j]
        return ["channel", "i", "j", "centre_y", "centre_x", "weight"], np.column_stack([a.ravel() for a in (ch, i, j, cy, cx, W)])
    if meth == "polynomial":
        Cf = m.values("coef")
        ch, a, b = np.indices(Cf.shape)
        return ["channel", "degree_y", "degree_x", "coefficient"], np.column_stack([v.ravel() for v in (ch, a, b, Cf)])
    if meth == "pca":
        ev = np.array(m.meta["explained_variance_ratio"])
        Z = m.values("scores")
        return ["component", "explained_variance_ratio", "score_mean", "score_std"], np.column_stack([np.arange(len(ev)), ev, Z.mean(0), Z.std(0)])
    if meth == "interpolation":
        P = m.raw("points").astype(float)
        return ["row", "col"] + [f"c{k}" for k in range(c)], np.column_stack([P, m.values("values")])
    if meth == "compressive_sensing":
        Y = m.values("y")
        mm, nb = Y.shape
        i, j = np.indices(Y.shape)
        return ["measurement", "block", "y"], np.column_stack([i.ravel(), j.ravel(), Y.ravel()])
    if meth == "fourier":
        wr = w // 2 + 1
        idx, v = m.indices("index"), m.values("F")
        ch, rem = np.divmod(idx, h * wr)
        u, vv = np.divmod(rem, wr)
        us = np.where(u <= h // 2, u, u - h)
        return ["channel", "u", "v", "re", "im", "magnitude", "phase"], np.column_stack([ch, us, vv, v.real, v.imag, np.abs(v), np.angle(v)])
    if meth == "wavelet":
        from .core.bases import slices_from_json
        from .transforms.wavelet import band_map

        ah, aw = m.basis["array_shape"]
        idx, v = m.indices("index"), m.values("coef")
        ch, rem = np.divmod(idx, ah * aw)
        r, col = np.divmod(rem, aw)
        lab = band_map((ah, aw), slices_from_json(m.basis["layout"])).ravel()[rem]
        return ["channel", "row", "col", "band_id", "value"], np.column_stack([ch, r, col, lab, v])
    if meth == "dct":
        by, bx = m.basis["block_shape"]
        nby, nbx = m.basis["grid"]
        idx = m.indices("index")
        v = m.raw("q").astype(float) if m.params["retention"] == "jpeg" else m.values("coef")
        ch, rem = np.divmod(idx, nby * nbx * by * bx)
        blk, uv = np.divmod(rem, by * bx)
        bj, bi = np.divmod(blk, nbx)
        u, vv = np.divmod(uv, bx)
        return ["channel", "block_y", "block_x", "u", "v", "q" if m.params["retention"] == "jpeg" else "value"], np.column_stack([ch, bj, bi, u, vv, v])
    if meth == "svd":
        rows = []
        for k in range(c):
            S = m.values(f"S{k}")
            rows += [[k, i, s] for i, s in enumerate(S)]
        if array:
            M = m.values(array)
            ii, jj = np.indices(M.shape)
            return ["row", "col", "value"], np.column_stack([ii.ravel(), jj.ravel(), M.ravel()])
        return ["channel", "index", "sigma"], np.array(rows, float)
    if meth == "curves":
        t = m.raw("curve_table")
        return ["label", "is_hole", "closed", "offset", "count"], t.astype(float)
    if meth == "gmm":
        pi, mu = m.values("weights"), m.values("means")
        return ["component", "weight"] + [f"mu_{i}" for i in range(mu.shape[1])], np.column_stack([np.arange(len(pi)), pi, mu])
    if meth == "piecewise":
        L = m.raw("leaves").astype(float)
        co = m.values("coef").reshape(len(L), -1)
        names = [f"c{ch}_{b}" for ch in range(c) for b in m.basis["leaf_basis"]]
        return ["y", "x", "size"] + names, np.column_stack([L, co])
    if meth in ("sparse_dictionary",):
        idx, v = m.indices("index"), m.values("coef")
        npatch = len(idx) and (m.basis["grid"][0] * m.basis["grid"][1] * c)
        atom, patch = np.divmod(idx, npatch) if npatch else (idx, idx)
        return ["atom", "patch", "value"], np.column_stack([atom, patch, v])
    # generic: first non-index array
    name = array or next(k for k, e in m.meta["encodings"].items() if e.get("kind") not in ("bitmask", "delta", "complex") and k in m.arrays)
    vals = m.values(name) if m.meta["encodings"].get(name, {}).get("kind") != "raw" else m.raw(name).astype(float)
    flat = np.asarray(vals).reshape(len(vals), -1) if np.ndim(vals) > 1 else np.asarray(vals)[:, None]
    return ["row"] + [f"{name}_{j}" for j in range(flat.shape[1])], np.column_stack([np.arange(len(flat)), flat])


def table_csv(m: MathModel, array: str | None = None) -> str:
    cols, rows = coefficient_table(m, array)
    buf = io.StringIO()
    wr = csv.writer(buf)
    wr.writerow(["# method=" + m.method, "representation=" + m.representation, "shape=" + "x".join(map(str, m.shape)), "colour_space=" + m.colour_space])
    wr.writerow(cols)
    for r in rows:
        wr.writerow([int(x) if float(x).is_integer() and abs(x) < 2**53 and i < len(cols) - 1 else repr(float(x)) for i, x in enumerate(r)])
    return buf.getvalue()


def records_csv(records: list[dict]) -> str:
    keys = []
    for r in records:
        for k in r:
            if k not in keys and not k.startswith("_"):
                keys.append(k)
    buf = io.StringIO()
    wr = csv.DictWriter(buf, keys, extrasaction="ignore")
    wr.writeheader()
    for r in records:
        wr.writerow({k: (json.dumps(v, default=_json_default) if isinstance(v, (dict, list)) else v) for k, v in r.items() if not k.startswith("_")})
    return buf.getvalue()
