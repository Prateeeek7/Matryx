"""From-scratch reference implementations of the core transforms.

Production paths use NumPy/SciPy/PyWavelets (pocketfft and C filter banks), but
every one of them is cross-validated in the test-suite against the
implementations below, which are written directly from the definitions:

* ``dft2_direct``  - the 2D DFT as two dense matrix products, O(N^3)
* ``fft``          - iterative radix-2 Cooley-Tukey (decimation in time) for
                     power-of-two lengths; Bluestein chirp-z for any other length
* ``fft2 / ifft2`` - separable application of ``fft``
* ``dwt_periodic`` - one level of an orthogonal two-channel filter bank with
                     periodic extension, plus its exact inverse
* ``dct_matrix``   - orthonormal DCT-II matrix
"""

from __future__ import annotations

import numpy as np


# ------------------------------------------------------------------------- DFT
def dft_matrix(n: int) -> np.ndarray:
    k = np.arange(n)
    return np.exp(-2j * np.pi * np.outer(k, k) / n)


def dft2_direct(x: np.ndarray) -> np.ndarray:
    """F(u,v) = sum_x sum_y f(x,y) exp(-2*pi*i*(u x / M + v y / N))."""
    m, n = x.shape
    return dft_matrix(m) @ x @ dft_matrix(n).T


# ------------------------------------------------------------------------- FFT
def _bit_reverse(n: int) -> np.ndarray:
    bits = n.bit_length() - 1
    idx = np.arange(n)
    rev = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        rev |= ((idx >> b) & 1) << (bits - 1 - b)
    return rev


def _fft_pow2(x: np.ndarray) -> np.ndarray:
    n = x.shape[-1]
    lead = x.shape[:-1]
    X = x[..., _bit_reverse(n)].astype(np.complex128)
    size = 2
    while size <= n:
        half = size // 2
        tw = np.exp(-2j * np.pi * np.arange(half) / size)
        X = X.reshape(lead + (n // size, size))
        even = X[..., :half]
        odd = X[..., half:] * tw
        X = np.concatenate([even + odd, even - odd], axis=-1).reshape(lead + (n,))
        size *= 2
    return X


def _fft_bluestein(x: np.ndarray) -> np.ndarray:
    n = x.shape[-1]
    k = np.arange(n)
    chirp = np.exp(-1j * np.pi * ((k * k) % (2 * n)) / n)
    m = 1 << int(np.ceil(np.log2(2 * n - 1)))
    a = np.zeros(x.shape[:-1] + (m,), np.complex128)
    a[..., :n] = x * chirp
    b = np.zeros(m, np.complex128)
    b[:n] = np.conj(chirp)
    b[m - n + 1 :] = np.conj(chirp[1:][::-1])
    conv = _ifft_pow2(_fft_pow2(a) * _fft_pow2(b))
    return conv[..., :n] * chirp


def _ifft_pow2(X: np.ndarray) -> np.ndarray:
    return np.conj(_fft_pow2(np.conj(X))) / X.shape[-1]


def fft(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.moveaxis(np.asarray(x, dtype=np.complex128), axis, -1)
    n = x.shape[-1]
    out = _fft_pow2(x) if n & (n - 1) == 0 else _fft_bluestein(x)
    return np.moveaxis(out, -1, axis)


def ifft(X: np.ndarray, axis: int = -1) -> np.ndarray:
    X = np.asarray(X, dtype=np.complex128)
    return np.conj(fft(np.conj(X), axis=axis)) / X.shape[axis]


def fft2(x: np.ndarray) -> np.ndarray:
    return fft(fft(x, axis=-1), axis=-2)


def ifft2(X: np.ndarray) -> np.ndarray:
    return ifft(ifft(X, axis=-1), axis=-2)


# ------------------------------------------------------------------------- DWT
def _circ_conv_down(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """y[k] = sum_j h[j] x[(2k + L/2 - j) mod N]  (L = filter length).

    The phase L/2 matches PyWavelets' ``periodization`` mode exactly, so the two
    implementations agree coefficient-for-coefficient.
    """
    n = x.shape[-1]
    k = np.arange(n // 2)
    off = len(h) // 2
    y = np.zeros(x.shape[:-1] + (n // 2,), dtype=np.float64)
    for j, hj in enumerate(h):
        y += hj * x[..., (2 * k + off - j) % n]
    return y


def dwt_periodic(x: np.ndarray, dec_lo: np.ndarray, dec_hi: np.ndarray):
    """One analysis level along the last axis (length must be even)."""
    return _circ_conv_down(x, dec_lo), _circ_conv_down(x, dec_hi)


def idwt_periodic(a: np.ndarray, d: np.ndarray, dec_lo: np.ndarray, dec_hi: np.ndarray) -> np.ndarray:
    """Exact inverse: transpose of the (orthogonal) analysis operator."""
    n = a.shape[-1] * 2
    k = np.arange(n // 2)
    x = np.zeros(a.shape[:-1] + (n,), dtype=np.float64)
    off = len(dec_lo) // 2
    for j in range(len(dec_lo)):
        idx = (2 * k + off - j) % n
        np.add.at(x, (..., idx), dec_lo[j] * a + dec_hi[j] * d)
    return x


def dwt2_periodic(x: np.ndarray, dec_lo, dec_hi):
    """Single-level separable 2D DWT -> (cA, (cH, cV, cD)) in PyWavelets order."""
    lo, hi = dwt_periodic(x, dec_lo, dec_hi)  # along columns (x axis)
    ll, lh = dwt_periodic(lo.swapaxes(-1, -2), dec_lo, dec_hi)
    hl, hh = dwt_periodic(hi.swapaxes(-1, -2), dec_lo, dec_hi)
    t = lambda a: a.swapaxes(-1, -2)  # noqa: E731
    return t(ll), (t(lh), t(hl), t(hh))


def idwt2_periodic(cA, details, dec_lo, dec_hi):
    cH, cV, cD = details
    t = lambda a: a.swapaxes(-1, -2)  # noqa: E731
    lo = t(idwt_periodic(t(cA), t(cH), dec_lo, dec_hi))
    hi = t(idwt_periodic(t(cV), t(cD), dec_lo, dec_hi))
    return idwt_periodic(lo, hi, dec_lo, dec_hi)


# ------------------------------------------------------------------------- DCT
def dct_matrix(n: int) -> np.ndarray:
    """Orthonormal DCT-II: C[k, i] = a_k cos(pi (2i+1) k / 2n)."""
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    c = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    c[0] /= np.sqrt(2.0)
    return c
