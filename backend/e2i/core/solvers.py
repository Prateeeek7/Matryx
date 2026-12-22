"""Sparse-recovery solvers (used by decoders of the research-preview modules).

All solvers act on many independent problems at once: Y has one column per block.

* fista            min_a 1/2 ||A a - y||^2 + lam ||a||_1   (Beck & Teboulle 2009)
* omp              greedy k-sparse solution (Pati et al. 1993) via scikit-learn
* basis_pursuit    min ||a||_1 s.t. A a = y as a linear programme (HiGHS)
"""

from __future__ import annotations

import time
import warnings

import numpy as np
from scipy.optimize import linprog
from sklearn.linear_model import orthogonal_mp


def soft(x, t):
    return np.sign(x) * np.maximum(np.abs(x) - t, 0.0)


def fista(A: np.ndarray, Y: np.ndarray, lam: np.ndarray | float, iterations: int = 300, tol: float = 1e-7):
    """Vectorised FISTA. lam may be a scalar or one value per column of Y."""
    L = np.linalg.norm(A, 2) ** 2
    At = A.T
    x = np.zeros((A.shape[1], Y.shape[1]))
    z = x.copy()
    t = 1.0
    lam = np.broadcast_to(np.asarray(lam, dtype=np.float64), (Y.shape[1],))
    it = 0
    for it in range(1, iterations + 1):
        g = At @ (A @ z - Y)
        x_new = soft(z - g / L, lam / L)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = x_new + ((t - 1) / t_new) * (x_new - x)
        delta = np.linalg.norm(x_new - x) / max(np.linalg.norm(x), 1e-12)
        x, t = x_new, t_new
        if delta < tol:
            break
    return x, {"iterations": it, "lipschitz": float(L)}


def omp(A: np.ndarray, Y: np.ndarray, k: int):
    k = int(min(k, A.shape[0], A.shape[1]))
    norms = np.linalg.norm(A, axis=0)
    norms[norms == 0] = 1
    with warnings.catch_warnings():
        # early termination on exact fits / dependent atoms is expected, not an error
        warnings.simplefilter("ignore")
        coef = orthogonal_mp(A / norms, Y, n_nonzero_coefs=k)
    coef = coef.reshape(A.shape[1], -1) / norms[:, None]
    return coef, {"sparsity": k}


def basis_pursuit(A: np.ndarray, Y: np.ndarray, time_limit: float = 60.0):
    m, n = A.shape
    out = np.zeros((n, Y.shape[1]))
    Aeq = np.hstack([A, -A])
    cost = np.ones(2 * n)
    t0 = time.perf_counter()
    status = []
    for j in range(Y.shape[1]):
        if time.perf_counter() - t0 > time_limit:
            raise TimeoutError(f"basis pursuit exceeded {time_limit}s after {j} of {Y.shape[1]} blocks")
        res = linprog(cost, A_eq=Aeq, b_eq=Y[:, j], bounds=(0, None), method="highs")
        status.append(res.status)
        if res.status == 0:
            out[:, j] = res.x[:n] - res.x[n:]
    return out, {"lp_failures": int(sum(s != 0 for s in status))}
