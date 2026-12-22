"""Plain-text image formulas: export a model as f(x, y), and render any formula.

The formula language is a small, safe subset of Python expression syntax,
evaluated with NumPy over the pixel grid. It is the human-readable form of an
equation: the *same* text that :func:`model_to_formula` writes can be pasted
into :func:`render` to regenerate the image, with no access to the original.

Program
    Lines of ``name = expression``; ``#`` starts a comment. Output channels are
    the assigned names ``R, G, B`` (RGB), ``Y, Cb, Cr`` (BT.601 YCbCr, as used by
    the encoders) or a single ``f`` / ``gray`` / ``Y``. A program that is a
    single bare expression is read as ``f = <expression>``. Other names are
    intermediate variables. ``# @size WxH`` sets the default raster size.

Coordinates (pixel row j, column i of an H x W raster)
    i, j      column / row index, 0-based          W, H    width / height
    x, y      (i + 0.5) / W, (j + 0.5) / H in (0, 1)  (pixel centres)
    s, t      2x - 1, 2y - 1 in (-1, 1)
    r, theta  polar coordinates of (s, t) about the image centre
    pi, e     constants

Functions
    sin cos tan arcsin arccos arctan arctan2 sinh cosh tanh exp log log2 log10
    sqrt abs floor ceil sign minimum maximum clip where hypot mod step
    P(k, u)   Legendre polynomial of degree k (integer 0..200)
    gauss(u)  exp(-u^2 / 2)

Values are intensities in [0, 1]; anything outside is clipped for display
(or min-max normalised on request) and the fraction is reported.
"""

from __future__ import annotations

import ast
import re

import numpy as np
from scipy.special import eval_legendre

from .core.colour import to_display
from .core.model import MathModel

MAX_FORMULA_CHARS = 3_000_000
MAX_NODES = 800_000  # an exported 20,000-term Fourier formula has ~36 syntax nodes per term
MAX_SIDE = 1024
MAX_EXPORT_TERMS = 20000
CHUNK = 400  # terms per line of an exported sum (keeps the parser's nesting shallow)
CHANNEL_SETS = (("R", "G", "B"), ("Y", "Cb", "Cr"))
SINGLE = ("f", "gray", "Y")

_FUNCS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "arcsin": np.arcsin, "arccos": np.arccos, "arctan": np.arctan,
    "arctan2": np.arctan2, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh, "exp": np.exp, "log": np.log,
    "log2": np.log2, "log10": np.log10, "sqrt": np.sqrt, "abs": np.abs, "floor": np.floor, "ceil": np.ceil,
    "sign": np.sign, "minimum": np.minimum, "maximum": np.maximum, "clip": np.clip, "where": np.where,
    "hypot": np.hypot, "mod": np.mod, "step": lambda u: np.heaviside(u, 1.0), "gauss": lambda u: np.exp(-0.5 * np.square(u)),
}
_ARITY = {"arctan2": 2, "minimum": 2, "maximum": 2, "hypot": 2, "mod": 2, "clip": 3, "where": 3, "P": 2}
_BINOPS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power, ast.Mod: np.mod, ast.FloorDiv: np.floor_divide}
_CMPOPS = {ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal}
RESERVED = {"i", "j", "x", "y", "s", "t", "r", "theta", "W", "H", "pi", "e", "P", *_FUNCS}


class FormulaError(ValueError):
    """The formula is not valid in the formula language (message says where)."""


# ============================================================================ evaluation
def parse(text: str) -> tuple[list[tuple[str, ast.expr, int]], tuple[int, int] | None]:
    if len(text) > MAX_FORMULA_CHARS:
        raise FormulaError(f"formula longer than {MAX_FORMULA_CHARS:,} characters")
    size = None
    m = re.search(r"^\s*#\s*@size\s+(\d+)\s*[x×]\s*(\d+)", text, flags=re.M)
    if m:
        size = (int(m.group(1)), int(m.group(2)))
    src = text.replace("^", "**").replace("×", "*").replace("·", "*").replace("−", "-")
    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError as e:
        raise FormulaError(f"syntax error on line {e.lineno}: {e.msg}") from None
    except (RecursionError, MemoryError):
        raise FormulaError("expression nested too deeply; split long sums over several lines (a = ...; b = ...; f = a + b)") from None
    n = 0
    for _ in ast.walk(tree):
        n += 1
        if n > MAX_NODES:
            raise FormulaError(f"formula has more than {MAX_NODES:,} syntax nodes")
    body = tree.body
    if len(body) == 1 and isinstance(body[0], ast.Expr):
        return [("f", body[0].value, body[0].lineno)], size
    out = []
    for st in body:
        if not isinstance(st, ast.Assign) or len(st.targets) != 1 or not isinstance(st.targets[0], ast.Name):
            raise FormulaError(f"line {st.lineno}: expected 'name = expression'")
        name = st.targets[0].id
        if name in RESERVED:
            raise FormulaError(f"line {st.lineno}: '{name}' is reserved")
        out.append((name, st.value, st.lineno))
    if not out:
        raise FormulaError("empty formula")
    return out, size


class _Evaluator:
    def __init__(self, env: dict[str, object]):
        self.env = env

    def __call__(self, node: ast.expr):
        # left-nested chains of + / - (exported formulas have thousands of terms) are
        # walked iteratively so that the evaluator's recursion depth stays small
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            chain = []
            while isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
                chain.append((node.op, node.right))
                node = node.left
            acc = self(node)
            for op, rhs in reversed(chain):
                v = self(rhs)
                acc = acc + v if isinstance(op, ast.Add) else acc - v
            return acc
        if isinstance(node, ast.BinOp):
            fn = _BINOPS.get(type(node.op))
            if fn is None:
                raise FormulaError(f"operator {type(node.op).__name__} is not allowed")
            return fn(self(node.left), self(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = self(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise FormulaError("only numeric constants are allowed")
            try:
                return np.float64(node.value)
            except OverflowError:
                raise FormulaError("numeric constant out of range") from None
        if isinstance(node, ast.Name):
            if node.id not in self.env:
                raise FormulaError(f"unknown name '{node.id}'")
            v = self.env[node.id]
            if callable(v):
                raise FormulaError(f"'{node.id}' is a function; call it with arguments")
            return v
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMPOPS:
            return _CMPOPS[type(node.ops[0])](self(node.left), self(node.comparators[0])).astype(np.float64)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise FormulaError("only plain calls of the listed functions are allowed")
            name = node.func.id
            args = [self(a) for a in node.args]
            want = _ARITY.get(name, 1)
            if len(args) != want:
                raise FormulaError(f"{name}() takes {want} argument{'s' if want > 1 else ''}")
            if name == "P":
                k = np.asarray(args[0])
                if k.ndim or k != np.floor(k) or not 0 <= k <= 200:
                    raise FormulaError("P(k, u): k must be an integer constant in 0..200")
                return eval_legendre(int(k), args[1])
            if name not in _FUNCS:
                raise FormulaError(f"unknown function '{name}'")
            return _FUNCS[name](*args)
        raise FormulaError(f"expression element {type(node).__name__} is not allowed")


def evaluate(text: str, width: int | None = None, height: int | None = None) -> dict:
    """Formula text -> working-space array (H, W, C), channel names and colour space."""
    stmts, size = parse(text)
    W, H = (width, height) if width and height else (size or (256, 256))
    if not (1 <= W <= MAX_SIDE and 1 <= H <= MAX_SIDE):
        raise FormulaError(f"raster size must be within 1..{MAX_SIDE} per side")
    jj, ii = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    x, y = (ii + 0.5) / W, (jj + 0.5) / H
    s, t = 2 * x - 1, 2 * y - 1
    env: dict[str, object] = {"i": ii, "j": jj, "x": x, "y": y, "s": s, "t": t, "r": np.hypot(s, t), "theta": np.arctan2(t, s),
                              "W": np.float64(W), "H": np.float64(H), "pi": np.float64(np.pi), "e": np.float64(np.e), **_FUNCS}
    ev = _Evaluator(env)
    with np.errstate(all="ignore"):
        for name, node, line in stmts:
            try:
                v = ev(node)
            except FormulaError as err:
                raise FormulaError(f"line {line}: {err}") from None
            except (TypeError, ValueError) as err:
                raise FormulaError(f"line {line}: {err}") from None
            except RecursionError:
                raise FormulaError(f"line {line}: expression nested too deeply") from None
            env[name] = np.broadcast_to(np.asarray(v, dtype=np.float64), (H, W)).copy()
    assigned = [n for n, _, _ in stmts]
    for names, cs in zip(CHANNEL_SETS, ("rgb", "ycbcr")):
        if all(n in assigned for n in names):
            return {"array": np.stack([env[n] for n in names], axis=2), "channels": list(names), "colour_space": cs, "size": [W, H]}
    for n in SINGLE:
        if n in assigned:
            return {"array": env[n][:, :, None], "channels": [n], "colour_space": "gray", "size": [W, H]}
    raise FormulaError("define the output: R, G, B  or  Y, Cb, Cr  or a single f")


def render(text: str, width: int | None = None, height: int | None = None, range_mode: str = "clip") -> dict:
    """Formula text -> display image in [0, 1] plus honest statistics about the raw values."""
    out = evaluate(text, width, height)
    X = out["array"]
    finite = np.isfinite(X)
    stats = {
        "min": float(X[finite].min()) if finite.any() else None,
        "max": float(X[finite].max()) if finite.any() else None,
        "non_finite_fraction": float(1 - finite.mean()),
    }
    X = np.where(finite, X, 0.0)
    if range_mode == "minmax":
        lo, hi = float(X.min()), float(X.max())
        X = (X - lo) / (hi - lo) if hi > lo else np.zeros_like(X)
        stats["mapping"] = f"min-max: [{lo:.6g}, {hi:.6g}] -> [0, 1]"
    else:
        stats["mapping"] = "values clipped to [0, 1]"
    raw_rgb = X if out["colour_space"] != "ycbcr" else _ycc_unclipped(X)
    stats["out_of_range_fraction"] = float(np.mean((raw_rgb < 0) | (raw_rgb > 1)))
    disp = to_display(X, out["colour_space"]) if out["colour_space"] == "ycbcr" else np.clip(X, 0, 1)
    return {**out, "display": disp, "stats": stats}


def _ycc_unclipped(X):
    from .core.colour import _YCC2RGB

    ycc = X.copy()
    ycc[:, :, 1:] -= 0.5
    return ycc @ _YCC2RGB.T


# ============================================================================ export
def _num(v: float, digits: int) -> str:
    return f"{float(v):.{digits}g}"


def _freq(k: int, var: str, n: int) -> str:
    if k == 0:
        return ""
    return f"{'-' if k < 0 else ''}{'' if abs(k) == 1 else f'{abs(k)}*'}{var}/{n}"


def _signed(v: float, digits: int) -> str:
    v = float(v) + 0.0  # no "-0"
    return f" - {_num(-v, digits)}" if v < 0 else f" + {_num(v, digits)}"


def _gauss(var: str, centre: float, sigma: float) -> str:
    inner = var if float(centre) == 0 else f"({var}{_signed(-centre, 17)})"
    return f"gauss({inner}/{_num(sigma, 17)})"


def _channel_names(m: MathModel) -> list[str]:
    c = m.shape[2]
    if c == 1:
        return ["f"]
    return ["Y", "Cb", "Cr"] if m.colour_space == "ycbcr" else ["R", "G", "B"]


def _join(terms: list[str]) -> str:
    if not terms:
        return "0"
    out = terms[0]
    for tm in terms[1:]:
        out += (" - " + tm[1:]) if tm.startswith("-") else (" + " + tm)
    return out


def model_to_formula(m: MathModel) -> str:
    """Write a model as a formula program that renders to the model's reconstruction.

    Supported: Fourier (sum of cosines), polynomial (Legendre products) and
    Gaussian RBF models, each written out in full: every stored coefficient
    is a term. Other bases (wavelets, DCT blocks, SVD vectors, curves) have no
    compact closed form; use the equation file (.json / .npz) for those.
    """
    if m.method not in ("fourier", "polynomial", "rbf"):
        raise ValueError(f"no plain-text formula for '{m.method}' models; export the equation file (.json or .npz) instead")
    h, w, c = m.shape
    digits = 17 if any(e.get("dtype") == "float64" or e.get("precision") == "float64" for e in m.meta.get("encodings", {}).values()) else 9
    names = _channel_names(m)
    rows: list[list[str]] = [[] for _ in range(c)]
    if m.method == "fourier":
        wr = w // 2 + 1
        idx, F = m.indices("index"), m.values("F")
        ch, rem = np.divmod(idx, h * wr)
        u, v = np.divmod(rem, wr)
        mult = np.where((v == 0) | ((w % 2 == 0) & (v == wr - 1)), 1.0, 2.0)
        amp = mult * np.abs(F) / np.sqrt(h * w)
        ph = np.angle(F)
        for k in np.argsort(-amp, kind="stable"):
            a = amp[k]
            if a == 0:
                continue
            uu, vv = int(u[k]), int(v[k])
            if uu == 0 and vv == 0:
                rows[ch[k]].append(_num(a * np.cos(ph[k]), digits))
                continue
            if uu > h // 2:  # signed frequency: identical at integer rows (shift by a whole period)
                uu -= h
            arg = _join([t for t in (_freq(uu, "j", h), _freq(vv, "i", w)) if t])
            rows[ch[k]].append(f"{_num(a, digits)}*cos(2*pi*({arg}){_signed(ph[k], digits)})")
    elif m.method == "polynomial":
        C = m.values("coef")
        for k in range(c):
            for a in range(C.shape[1]):
                for b in range(C.shape[2]):
                    if C[k, a, b] != 0:
                        rows[k].append(f"{_num(C[k, a, b], digits)}*P({a}, t)*P({b}, s)")
    else:  # rbf
        ky, kx = m.basis["lattice"]
        width = m.params["width"]
        cy = np.linspace(-1, 1, ky) if ky > 1 else np.zeros(1)
        cx = np.linspace(-1, 1, kx) if kx > 1 else np.zeros(1)
        sy, sx = width * 2.0 / max(ky - 1, 1), width * 2.0 / max(kx - 1, 1)
        Wt = m.values("weights")
        for k in range(c):
            for a in range(ky):
                for b in range(kx):
                    if Wt[k, a, b] != 0:
                        rows[k].append(f"{_num(Wt[k, a, b], digits)}*{_gauss('t', cy[a], sy)}*{_gauss('s', cx[b], sx)}")
    n_terms = sum(len(r) for r in rows)
    if n_terms > MAX_EXPORT_TERMS:
        raise ValueError(f"{n_terms:,} terms exceeds the {MAX_EXPORT_TERMS:,}-term limit for a text formula; reduce the budget or export the equation file")
    head = [
        f"# Equation2Image formula — {m.method} model, {n_terms:,} terms, working colour space {m.colour_space}",
        f"# Rendering this text regenerates the model's reconstruction (no other input is used).",
        "# Coordinates: i, j = column, row index; s, t = 2(i+0.5)/W - 1, 2(j+0.5)/H - 1.",
        f"# @size {w}x{h}",
    ]
    if m.method == "fourier":
        head.append("# f_c(i, j) = sum over stored coefficients of m|F|/sqrt(HW) cos(2 pi (u j/H + v i/W) + phase)")
    elif m.method == "polynomial":
        head.append("# f_c(s, t) = sum_ab c_ab P_a(t) P_b(s)   (P_k = Legendre polynomial)")
    else:
        head.append("# f_c(s, t) = sum_ab w_ab gauss((t - c_a)/sigma_y) gauss((s - c_b)/sigma_x),  gauss(u) = exp(-u^2/2)")
    body = []
    for nm, r in zip(names, rows):
        if len(r) <= CHUNK:
            body.append(f"{nm} = {_join(r)}")
            continue
        parts = [f"{nm}_{q + 1}" for q in range(0, (len(r) + CHUNK - 1) // CHUNK)]
        body += [f"{p} = {_join(r[q * CHUNK : (q + 1) * CHUNK])}" for q, p in enumerate(parts)]
        body.append(f"{nm} = {' + '.join(parts)}")
    return "\n".join(head + body) + "\n"


EXAMPLES = {
    "concentric rings": "# @size 256x256\nf = 0.5 + 0.5*cos(40*pi*r)",
    "plane waves": "# @size 256x256\nf = 0.5 + 0.25*sin(2*pi*(6*x + 2*y)) + 0.25*cos(2*pi*(3*x - 5*y))",
    "Gaussian blobs": "# @size 256x256\nf = gauss((s - 0.3)/0.2)*gauss((t + 0.2)/0.2) + 0.6*gauss((s + 0.4)/0.15)*gauss((t - 0.4)/0.3)",
    "colour field": "# @size 256x256\nR = x\nG = 0.5 + 0.5*sin(3*pi*y)\nB = 1 - r/sqrt(2)",
    "Legendre surface": "# @size 256x256\nf = 0.5 + 0.2*P(3, s) + 0.15*P(2, t)*P(4, s)",
    "zone plate": "# @size 256x256\nf = 0.5 + 0.5*cos(60*r^2)",
}

LANGUAGE = {
    "variables": {
        "i, j": "column / row index (0-based)",
        "x, y": "(i + 0.5)/W, (j + 0.5)/H in (0, 1)",
        "s, t": "2x - 1, 2y - 1 in (-1, 1)",
        "r, theta": "polar coordinates of (s, t)",
        "W, H": "raster width / height",
        "pi, e": "constants",
    },
    "functions": sorted([*_FUNCS, "P"]),
    "outputs": "R, G, B  |  Y, Cb, Cr  |  f (gray)",
    "operators": "+ - * / ^ (or **) % //  and comparisons < <= > >= (give 0/1)",
    "size_pragma": "# @size WxH",
    "examples": EXAMPLES,
}


def main(argv=None):  # pragma: no cover - CLI
    """python -m e2i.formula formula.txt out.png [--size WxH] [--minmax]"""
    import argparse

    from PIL import Image

    ap = argparse.ArgumentParser(description="Render an Equation2Image formula f(x, y) to a PNG (no server, no source image)")
    ap.add_argument("formula")
    ap.add_argument("output")
    ap.add_argument("--size", help="WxH; default from '# @size' or 256x256")
    ap.add_argument("--minmax", action="store_true", help="stretch the value range to [0, 1] instead of clipping")
    a = ap.parse_args(argv)
    w = h = None
    if a.size:
        w, h = (int(v) for v in a.size.lower().split("x"))
    with open(a.formula, encoding="utf-8") as f:
        r = render(f.read(), w, h, "minmax" if a.minmax else "clip")
    u = np.rint(r["display"] * 255).astype(np.uint8)
    Image.fromarray(u[:, :, 0] if u.shape[2] == 1 else u).save(a.output)
    s = r["stats"]
    print(f"wrote {a.output} {u.shape} ({r['colour_space']}); {100 * s['out_of_range_fraction']:.3g}% of samples outside [0, 1], {100 * s['non_finite_fraction']:.3g}% non-finite")


if __name__ == "__main__":  # pragma: no cover
    main()
