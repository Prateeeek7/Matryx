"""Structured LaTeX for every representation.

Three levels of detail, so thousands of coefficients never become one equation:

* ``general``      the closed form of the model family with symbolic coefficients
* ``symbols``      definitions of every symbol, with this model's actual values
* ``instantiated`` the model with its n most significant terms written out
                   numerically, followed by "+ R_n" where R_n names how many
                   stored terms were omitted from the display (never from the model)
"""

from __future__ import annotations

import numpy as np

from .core.model import MathModel


def num(v: float, sig: int = 4) -> str:
    v = float(v)
    if v == 0:
        return "0"
    if abs(v) >= 1e4 or abs(v) < 1e-3:
        m, e = f"{v:.{sig - 1}e}".split("e")
        return rf"{m}\times10^{{{int(e)}}}"
    return f"{v:.{sig}g}"


def signed(v: float, sig: int = 4) -> str:
    return ("+ " if v >= 0 else "- ") + num(abs(v), sig)


def _sym(name, latex, value, meaning):
    return {"name": name, "latex": latex, "value": value, "meaning": meaning}


def _common_symbols(m: MathModel):
    h, w, c = m.shape
    return [
        _sym("H", "H", h, "image height (pixels)"),
        _sym("W", "W", w, "image width (pixels)"),
        _sym("C", "C", c, f"channels in working space ({m.colour_space})"),
    ]


def _remainder(shown: int, total: int, what: str) -> str:
    rest = total - shown
    return rf" + \mathcal{{R}}_{{{rest}}}" if rest > 0 else ""


# ---------------------------------------------------------------- per method
def _fourier(m: MathModel, n: int, channel: int):
    from .analysis import fourier_terms

    h, w, c = m.shape
    terms = fourier_terms(m, n, channel)
    total = int(np.sum(m.indices("index") // (h * (w // 2 + 1)) == channel))
    parts = []
    for t in terms:
        if t["u"] == 0 and t["v"] == 0:
            parts.append(num(t["amplitude"] * np.cos(t["phase"])))
        else:
            arg = ""
            for k, var, size in ((t["u"], "y", h), (t["v"], "x", w)):
                if k:
                    frac = rf"\tfrac{{{abs(k) if abs(k) != 1 else ''}{var}}}{{{size}}}"
                    arg += ("-" if k < 0 else ("+" if arg else "")) + frac
            parts.append(rf"{signed(t['amplitude'])}\cos\!\big(2\pi({arg}) {signed(t['phase'], 3)}\big)")
    body = " ".join(parts).lstrip("+ ")
    return {
        "general": r"f_c(x,y)=\frac{1}{\sqrt{HW}}\sum_{(u,v)\in\mathcal{K}_c} m_{uv}\,\lvert F_c(u,v)\rvert\cos\!\Big(2\pi\big(\tfrac{uy}{H}+\tfrac{vx}{W}\big)+\phi_c(u,v)\Big)",
        "transform": r"F_c(u,v)=\frac{1}{\sqrt{HW}}\sum_{y=0}^{H-1}\sum_{x=0}^{W-1} f_c(x,y)\,e^{-2\pi i\left(\frac{uy}{H}+\frac{vx}{W}\right)}",
        "instantiated": rf"f_{{{channel}}}(x,y)\approx {body}{_remainder(len(terms), total, 'terms')}",
        "symbols": _common_symbols(m)
        + [
            _sym("K", r"\lvert\mathcal{K}\rvert", int(m.indices("index").size), "retained half-plane coefficients (all channels)"),
            _sym("m", "m_{uv}", "1 or 2", "Hermitian multiplicity of a half-plane bin"),
            _sym("E", r"E_{\mathrm{ret}}", m.meta.get("energy_retained"), "fraction of spectral energy retained"),
        ],
    }


def _wavelet(m: MathModel, n: int, channel: int):
    h, w, c = m.shape
    ah, aw = m.basis["array_shape"]
    idx, vals = m.indices("index"), m.values("coef")
    ch, rem = np.divmod(idx, ah * aw)
    sel = np.flatnonzero(ch == channel)
    from .core.bases import slices_from_json
    from .transforms.wavelet import band_map

    lab = band_map((ah, aw), slices_from_json(m.basis["layout"])).ravel()
    bands = m.basis["bands"]
    order = sel[np.argsort(-np.abs(vals[sel]))][:n]
    L = m.params["effective_level"]
    parts = []
    for i in order:
        r, col = divmod(int(rem[i]), aw)
        b = bands[lab[rem[i]]]
        if b == "A":
            parts.append(rf"{signed(vals[i])}\,\varphi_{{{L},({r},{col})}}")
        else:
            parts.append(rf"{signed(vals[i])}\,\psi^{{{b[0]}}}_{{{b[1:]},({r},{col})}}")
    return {
        "general": r"f_c=\sum_{\mathbf k} a_{J,\mathbf k}\,\varphi_{J,\mathbf k}+\sum_{j=1}^{J}\sum_{o\in\{H,V,D\}}\sum_{\mathbf k} d^{o}_{j,\mathbf k}\,\psi^{o}_{j,\mathbf k}",
        "transform": r"\varphi_{j,\mathbf k}(x,y)=2^{-j}\varphi(2^{-j}x-k_2)\varphi(2^{-j}y-k_1),\quad \psi^{H}=\psi(x)\varphi(y),\ \psi^{V}=\varphi(x)\psi(y),\ \psi^{D}=\psi(x)\psi(y)",
        "instantiated": rf"f_{{{channel}}}\approx {' '.join(parts).lstrip('+ ')}{_remainder(len(order), len(sel), 'coefficients')}",
        "symbols": _common_symbols(m)
        + [
            _sym("J", "J", L, "decomposition levels"),
            _sym("wavelet", r"\psi", m.basis["wavelet"], "mother wavelet (periodised)"),
            _sym("K", r"\lvert\mathcal{K}\rvert", int(idx.size), "retained coefficients (all channels)"),
            _sym("h", r"h[n]", "[" + ", ".join(num(v, 5) for v in m.basis["filters"]["dec_lo"]) + "]", "analysis low-pass filter"),
        ],
    }


def _dct(m: MathModel, n: int, channel: int):
    by, bx = m.basis["block_shape"]
    nby, nbx = m.basis["grid"]
    idx = m.indices("index")
    if m.params["retention"] == "jpeg":
        tables = m.raw("tables").astype(float)
        q = m.raw("q").astype(float)
        uv = idx % (by * bx)
        chn = idx // (nby * nbx * by * bx)
        vals = q * tables[chn, uv // bx, uv % bx] / 255.0
    else:
        vals = m.values("coef")
    per = nby * nbx * by * bx
    ch, rem = np.divmod(idx, per)
    sel = np.flatnonzero(ch == channel)
    order = sel[np.argsort(-np.abs(vals[sel]))][:n]
    parts = []
    for i in order:
        blk, uv = divmod(int(rem[i]), by * bx)
        bj, bi = divmod(blk, nbx)
        u, v = divmod(uv, bx)
        parts.append(rf"{signed(vals[i])}\,B^{{({bj},{bi})}}_{{{u},{v}}}")
    return {
        "general": r"f_c(Y_0+y,X_0+x)=\sum_{u=0}^{b-1}\sum_{v=0}^{b-1} \alpha_u\alpha_v\, C_c^{(Y_0,X_0)}(u,v)\cos\frac{\pi(2y+1)u}{2b}\cos\frac{\pi(2x+1)v}{2b}",
        "transform": r"\alpha_0=\sqrt{1/b},\quad \alpha_k=\sqrt{2/b}\ (k>0)" + (r",\qquad C=\tfrac{1}{255}\,Q(u,v)\,q(u,v)" if m.params["retention"] == "jpeg" else ""),
        "instantiated": rf"f_{{{channel}}}\approx {' '.join(parts).lstrip('+ ')}{_remainder(len(order), len(sel), 'coefficients')}",
        "symbols": _common_symbols(m)
        + [
            _sym("b", "b", f"{by}x{bx}", "block size"),
            _sym("blocks", r"N_b", nby * nbx, "blocks per channel"),
            _sym("B", r"B^{(j,i)}_{u,v}", "basis", "DCT basis image (u,v) of block (j,i)"),
            _sym("K", r"\lvert\mathcal{K}\rvert", int(idx.size), "retained (non-zero) coefficients"),
        ],
    }


def _svd(m: MathModel, n: int, channel: int):
    S = m.values(f"S{channel}")
    k = len(S)
    shown = min(n, k)
    parts = " ".join(rf"{signed(s)}\,\mathbf u_{{{i + 1}}}\mathbf v_{{{i + 1}}}^{{\top}}" for i, s in enumerate(S[:shown])).lstrip("+ ")
    return {
        "general": r"f_c \approx \sum_{i=1}^{k}\sigma_i\,\mathbf u_i\mathbf v_i^{\top}=U_k\Sigma_kV_k^{\top},\qquad \lVert f_c - f_c^{(k)}\rVert_F^2=\sum_{i>k}\sigma_i^2",
        "instantiated": rf"f_{{{channel}}}\approx {parts}{_remainder(shown, k, 'rank-1 terms')}",
        "symbols": _common_symbols(m)
        + [
            _sym("k", "k", m.meta["ranks"], "retained rank per channel"),
            _sym("E", r"E_{\mathrm{ret}}", m.meta["energy_retained_per_channel"], "energy retained per channel"),
            _sym("r", r"\operatorname{rank}", m.meta["full_rank"], "full rank min(H, W)"),
        ],
    }


def _pca(m: MathModel, n: int, channel: int):
    ev = m.meta["explained_variance_ratio"]
    k = len(ev)
    return {
        "general": r"\mathbf x_j \approx \boldsymbol\mu+\sum_{k=1}^{n} z_{jk}\,\mathbf w_k,\qquad \mathbf w_k=\text{eigvec}_k\Big(\tfrac{1}{N-1}\sum_j(\mathbf x_j-\boldsymbol\mu)(\mathbf x_j-\boldsymbol\mu)^{\top}\Big)",
        "instantiated": r"\text{explained variance: }" + ", ".join(rf"\lambda_{{{i + 1}}}={num(v * 100, 3)}\%" for i, v in enumerate(ev[:n])) + (r",\ \dots" if k > n else ""),
        "symbols": _common_symbols(m)
        + [
            _sym("p", "p", m.basis["patch"], "patch side"),
            _sym("n", "n", m.params["components_effective"], "principal components"),
            _sym("N", "N", m.meta["patches"], "patches"),
            _sym("d", "d", m.basis["dimension"], "patch dimension p^2 C"),
        ],
    }


def _gmm(m: MathModel, n: int, channel: int):
    pi, mu = m.values("weights"), m.values("means")
    order = np.argsort(-pi)[: min(n, 8)]
    lines = []
    for k in order:
        lines.append(rf"k={k}:\ \pi_k={num(pi[k])},\ \boldsymbol\mu_k=({', '.join(num(v, 3) for v in mu[k])})")
    return {
        "general": r"\hat f(\mathbf s)=\frac{1}{\kappa}\sum_{k=1}^{K}\gamma_k(\mathbf s)\Big[\boldsymbol\mu_{c,k}+\Sigma_{cs,k}\Sigma_{ss,k}^{-1}(\mathbf s-\boldsymbol\mu_{s,k})\Big],\quad \gamma_k(\mathbf s)=\frac{\pi_k\,\mathcal N(\mathbf s;\boldsymbol\mu_{s,k},\Sigma_{ss,k})}{\sum_j\pi_j\,\mathcal N(\mathbf s;\boldsymbol\mu_{s,j},\Sigma_{ss,j})}",
        "instantiated": r"\begin{aligned}" + r"\\ ".join(lines) + r"\end{aligned}",
        "symbols": _common_symbols(m)
        + [_sym("K", "K", len(pi), "mixture components"), _sym("kappa", r"\kappa", m.params["colour_scale"], "colour scale"), _sym("s", r"\mathbf s", "(x,y)", "position in [-1,1]^2")],
    }


def _rbf(m: MathModel, n: int, channel: int):
    W = m.values("weights")[channel]
    ky, kx = W.shape
    cy, cx = np.linspace(-1, 1, ky), np.linspace(-1, 1, kx)
    order = np.argsort(-np.abs(W.ravel()))[:n]
    sx, sy = m.basis["sigma_x"], m.basis["sigma_y"]
    parts = []
    for f in order:
        i, j = divmod(int(f), kx)
        parts.append(rf"{signed(W[i, j])}\,e^{{-\frac{{(x{signed(-cx[j], 3)})^2}}{{{num(2 * sx * sx, 3)}}}-\frac{{(y{signed(-cy[i], 3)})^2}}{{{num(2 * sy * sy, 3)}}}}}")
    return {
        "general": r"f_c(x,y)=\sum_{i=1}^{K_y}\sum_{j=1}^{K_x} w_{c,ij}\exp\!\Big(-\frac{(x-c^x_j)^2}{2\sigma_x^2}-\frac{(y-c^y_i)^2}{2\sigma_y^2}\Big),\quad W=\arg\min\lVert B_yWB_x^{\top}-F\rVert^2+\lambda\lVert W\rVert^2",
        "instantiated": rf"f_{{{channel}}}\approx {' '.join(parts).lstrip('+ ')}{_remainder(len(order), W.size, 'Gaussians')}",
        "symbols": _common_symbols(m)
        + [_sym("K", "K_y\\times K_x", f"{ky}x{kx}", "Gaussian lattice"), _sym("sx", r"\sigma_x", sx, "x width"), _sym("sy", r"\sigma_y", sy, "y width"), _sym("lam", r"\lambda", m.params["ridge"], "ridge")],
    }


def _polynomial(m: MathModel, n: int, channel: int):
    Cf = m.values("coef")[channel]
    order = np.argsort(-np.abs(Cf.ravel()))[:n]
    parts = []
    for f in order:
        a, b = divmod(int(f), Cf.shape[1])
        parts.append(rf"{signed(Cf[a, b])}\,P_{{{a}}}(y)P_{{{b}}}(x)")
    return {
        "general": r"f_c(x,y)=\sum_{m=0}^{D_y}\sum_{n=0}^{D_x} c_{c,mn}\,P_m(y)\,P_n(x),\qquad P_{n+1}(t)=\tfrac{(2n+1)tP_n(t)-nP_{n-1}(t)}{n+1}",
        "instantiated": rf"f_{{{channel}}}\approx {' '.join(parts).lstrip('+ ')}{_remainder(len(order), Cf.size, 'terms')}",
        "symbols": _common_symbols(m) + [_sym("D", "D_y,D_x", f"{Cf.shape[0] - 1}, {Cf.shape[1] - 1}", "degrees")],
    }


def _piecewise(m: MathModel, n: int, channel: int):
    leaves = m.raw("leaves")
    coef = m.values("coef")
    names = m.basis["leaf_basis"]
    lines = []
    for i in range(min(n, 6, len(leaves))):
        y, x, s = (int(v) for v in leaves[i])
        poly = " ".join(f"{signed(c)}{'' if nm == '1' else nm}" for c, nm in zip(coef[i, channel], names)).lstrip("+ ")
        lines.append(rf"R_{{{i}}}=[{x},{x + s})\times[{y},{y + s}):\ {poly}")
    return {
        "general": r"f_c(x,y)=\sum_{\ell}\mathbb 1_{R_\ell}(x,y)\,\sum_{k} a_{c,\ell k}\,\beta_k(\tilde x_\ell,\tilde y_\ell),\quad \beta\in\{" + ",".join(names) + r"\}",
        "instantiated": r"\begin{aligned}" + r"\\ ".join(lines) + r"\end{aligned}" + (rf"\ \ (+{len(leaves) - len(lines)}\text{{ leaves}})" if len(leaves) > len(lines) else ""),
        "symbols": _common_symbols(m) + [_sym("L", r"\lvert\{R_\ell\}\rvert", int(len(leaves)), "quadtree leaves"), _sym("tol", r"\tau", m.params["tolerance"], "split tolerance (RMS)")],
    }


def _interpolation(m: MathModel, n: int, channel: int):
    kind = {"linear": r"\text{piecewise-linear on the Delaunay triangulation}", "cubic": r"\text{Clough-Tocher } C^1 \text{ cubic}", "nearest": r"\text{nearest sample (Voronoi)}", "thin_plate": r"\sum_i w_i\,\lVert\mathbf s-\mathbf s_i\rVert^2\log\lVert\mathbf s-\mathbf s_i\rVert + \mathbf a^{\top}[1,x,y]"}
    return {
        "general": r"f_c(\mathbf s)=\mathcal I\big(\{(\mathbf s_i, f_c(\mathbf s_i))\}_{i=1}^{N}\big)(\mathbf s),\quad \mathcal I=" + kind[m.params["method"]],
        "instantiated": rf"N={m.meta['sample_count']}\ \text{{samples, placement: {m.params['sampling']}}}",
        "symbols": _common_symbols(m) + [_sym("N", "N", m.meta["sample_count"], "colour samples")],
    }


def _curves(m: MathModel, n: int, channel: int):
    from .core.geometry import spline_piece_coefficients

    cm = m.params["curve_model"]
    table = m.raw("curve_table")
    data = m.values("curve_data")
    gen = {
        "bezier": r"\mathbf B_s(t)=(1-t)^3\mathbf P_{s,0}+3(1-t)^2t\,\mathbf P_{s,1}+3(1-t)t^2\,\mathbf P_{s,2}+t^3\mathbf P_{s,3},\ t\in[0,1]",
        "spline": r"\mathbf S_i(\tau)=\mathbf a_i+\mathbf b_i(\tau-\tau_i)+\mathbf c_i(\tau-\tau_i)^2+\mathbf d_i(\tau-\tau_i)^3,\ \tau\in[\tau_i,\tau_{i+1}]",
        "polynomial": r"x(t)=\sum_{k=0}^{D}a_kT_k(t),\quad y(t)=\sum_{k=0}^{D}b_kT_k(t),\quad t\in[-1,1]",
        "polyline": r"\mathbf p(t)=(1-t)\mathbf v_i+t\,\mathbf v_{i+1}\ \text{(RDP vertices)}",
    }[cm]
    lines = []
    if len(table):
        lab, hole, closed, off, cnt = (int(v) for v in table[0])
        if cm == "bezier":
            ctrl = data[off : off + 8 * cnt].reshape(cnt, 4, 2)
            for s in range(min(cnt, n, 4)):
                P = ", ".join(rf"({num(a, 4)},{num(b, 4)})" for a, b in ctrl[s])
                lines.append(rf"\text{{curve 0, seg {s}: }}\mathbf P=\{{{P}\}}")
        elif cm == "spline":
            pc = spline_piece_coefficients(data[off : off + 2 * cnt].reshape(cnt, 2), bool(closed))
            for i, (cxs, cys) in enumerate(list(zip(pc["coef_x"], pc["coef_y"]))[: min(n, 4)]):
                t0 = pc["breaks"][i]
                lines.append(rf"S_{{{i}}}:\ x={num(cxs[0])}{signed(cxs[1])}\Delta{signed(cxs[2])}\Delta^2{signed(cxs[3])}\Delta^3,\ y={num(cys[0])}{signed(cys[1])}\Delta{signed(cys[2])}\Delta^2{signed(cys[3])}\Delta^3,\ \Delta=\tau-{num(t0)}")
        elif cm == "polynomial":
            d = m.params["poly_degree"]
            co = data[off : off + 2 * (d + 1)].reshape(2, d + 1)
            lines.append(r"x(t)=" + " ".join(rf"{signed(a)}T_{{{k}}}" for k, a in enumerate(co[0][: n])).lstrip("+ "))
            lines.append(r"y(t)=" + " ".join(rf"{signed(a)}T_{{{k}}}" for k, a in enumerate(co[1][: n])).lstrip("+ "))
        else:
            v = data[off : off + 2 * cnt].reshape(cnt, 2)
            lines.append(r"\mathbf v=\{" + ", ".join(rf"({num(a, 4)},{num(b, 4)})" for a, b in v[: min(n, 8)]) + (r",\dots" if cnt > 8 else "") + r"\}")
    return {
        "general": gen,
        "instantiated": r"\begin{aligned}" + r"\\ ".join(lines) + r"\end{aligned}",
        "symbols": _common_symbols(m)
        + [_sym("curves", "N_c", m.meta["curve_count"], "stored curves"), _sym("params", "N_p", m.meta["parameter_count"], "stored curve parameters"), _sym("tol", r"\varepsilon", m.params["tolerance"], "fitting tolerance (px)")],
    }


def _cs(m: MathModel, n: int, channel: int):
    p = m.params
    return {
        "general": r"\mathbf y_j=\Phi\,\mathbf x_j,\qquad \hat{\mathbf x}_j=\Psi\hat{\boldsymbol\alpha}_j,\quad \hat{\boldsymbol\alpha}_j=\arg\min_{\boldsymbol\alpha}\tfrac12\lVert\Phi\Psi\boldsymbol\alpha-\mathbf y_j\rVert_2^2+\lambda_j\lVert\boldsymbol\alpha\rVert_1",
        "instantiated": rf"\Phi\in\mathbb R^{{{p['measurements_per_block']}\times{p['block'] ** 2}}},\ \Phi_{{ij}}\sim\mathcal N(0,1/m),\ \text{{seed}}={p['measurement_seed']},\ \text{{solver}}=\text{{{p['solver']}}}",
        "symbols": _common_symbols(m) + [_sym("m", "m", p["measurements_per_block"], "measurements per block"), _sym("b", "b", p["block"], "block side"), _sym("blocks", "N_b", m.meta["blocks"], "blocks (all channels)")],
    }


def _sparse_dict(m: MathModel, n: int, channel: int):
    return {
        "general": r"\mathbf x_j\approx D\boldsymbol\alpha_j,\quad \lVert\boldsymbol\alpha_j\rVert_0\le s\ \ (\text{OMP})\ \ \text{or}\ \ \min\tfrac12\lVert D\boldsymbol\alpha-\mathbf x_j\rVert^2+\lambda\lVert\boldsymbol\alpha\rVert_1,\quad D=D_1\otimes D_1",
        "instantiated": rf"D\in\mathbb R^{{{m.basis['atom_dimension']}\times{m.basis['atoms']}}}\ (\text{{redundancy }}{num(m.basis['redundancy'], 3)}),\ \bar s={num(m.meta['mean_nonzeros_per_patch'], 3)}",
        "symbols": _common_symbols(m) + [_sym("nnz", r"\lVert A\rVert_0", m.meta["nonzeros"], "non-zero coefficients")],
    }


def _raw(m: MathModel, n: int, channel: int):
    return {
        "general": r"f_c(x,y)=\sum_{i=0}^{H-1}\sum_{j=0}^{W-1}p_{c,ij}\,\delta(y-i)\,\delta(x-j)",
        "instantiated": r"\text{every sample stored (" + m.params["storage"] + r")}: HWC \text{ numbers; a baseline, not a compact formula}",
        "symbols": _common_symbols(m),
    }


_TABLE = {
    "fourier": _fourier, "wavelet": _wavelet, "dct": _dct, "svd": _svd, "pca": _pca, "gmm": _gmm, "rbf": _rbf,
    "polynomial": _polynomial, "piecewise": _piecewise, "interpolation": _interpolation, "curves": _curves,
    "compressive_sensing": _cs, "sparse_dictionary": _sparse_dict, "raw": _raw,
}


def describe(m: MathModel, n_terms: int = 8, channel: int = 0) -> dict:
    channel = int(min(channel, m.shape[2] - 1))
    if m.method == "hybrid":
        b = describe(m.children["base"], n_terms, channel)
        r = describe(m.children["residual"], n_terms, channel)
        return {
            "method": "hybrid",
            "general": r"f=f_{\mathrm{base}}+f_{\mathrm{res}},\qquad f_{\mathrm{res}}\approx \mathcal T^{-1}\big(\mathcal T(f-f_{\mathrm{base}})\big|_{\mathcal K}\big)",
            "instantiated": r"f_{\mathrm{base}}:\ " + b["general"],
            "symbols": [],
            "children": {"base": b, "residual": r},
        }
    d = _TABLE[m.method](m, n_terms, channel)
    d["method"] = m.method
    d["channel"] = channel
    d["colour_transform"] = {
        "rgb": None,
        "gray": r"Y=0.299R+0.587G+0.114B",
        "ycbcr": r"\begin{bmatrix}Y\\C_b\\C_r\end{bmatrix}=\begin{bmatrix}0.299&0.587&0.114\\-0.1687&-0.3313&0.5\\0.5&-0.4187&-0.0813\end{bmatrix}\begin{bmatrix}R\\G\\B\end{bmatrix}+\begin{bmatrix}0\\0.5\\0.5\end{bmatrix}",
    }[m.colour_space]
    return d


def document(m: MathModel, n_terms: int = 12) -> str:
    """Standalone .tex document describing the model."""
    out = [r"\documentclass{article}", r"\usepackage{amsmath,amssymb,bm}", r"\usepackage[margin=2cm]{geometry}", r"\begin{document}",
           rf"\section*{{Equation2Image model: {m.method}}}", rf"Representation: \texttt{{{m.representation.replace('_', ' ')}}}; working colour space: {m.colour_space}; shape {m.shape}.", ""]

    def emit(mm: MathModel, title: str):
        for ch in range(mm.shape[2] if mm.method != "hybrid" else 1):
            d = describe(mm, n_terms, ch)
            if ch == 0:
                out.append(rf"\subsection*{{{title}: general form}}")
                out.append(r"\[" + d["general"] + r"\]")
                if d.get("transform"):
                    out.append(r"\[" + d["transform"] + r"\]")
            if mm.method != "hybrid":
                out.append(rf"\paragraph{{Channel {ch} (leading terms)}}")
                out.append(r"\begin{multline*}" + d["instantiated"] + r"\end{multline*}")
        if mm.method == "hybrid":
            emit(mm.children["base"], "Base")
            emit(mm.children["residual"], "Residual")

    emit(m, m.method)
    out.append(r"\end{document}")
    return "\n".join(out)
