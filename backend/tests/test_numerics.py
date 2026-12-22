"""From-scratch transforms agree with library implementations to round-off."""

import numpy as np
import pytest
import pywt
import scipy.fft as sfft

from e2i.core import numerics as N


@pytest.mark.parametrize("n", [1, 2, 8, 64, 256, 3, 17, 30, 100, 243])
def test_fft_matches_numpy(n, rng):
    x = rng.standard_normal((4, n)) + 1j * rng.standard_normal((4, n))
    assert np.allclose(N.fft(x), np.fft.fft(x), atol=1e-9 * max(n, 1))
    assert np.allclose(N.ifft(N.fft(x)), x, atol=1e-10)


@pytest.mark.parametrize("shape", [(16, 16), (24, 40), (17, 9)])
def test_fft2_and_direct_dft(shape, rng):
    x = rng.standard_normal(shape)
    ref = np.fft.fft2(x)
    assert np.allclose(N.fft2(x), ref, atol=1e-9)
    assert np.allclose(N.dft2_direct(x), ref, atol=1e-8)
    assert np.allclose(N.ifft2(ref).real, x, atol=1e-10)


def test_parseval_orthonormal_fft(rng):
    x = rng.standard_normal((32, 48))
    F = N.fft2(x) / np.sqrt(x.size)
    assert np.isclose(np.sum(np.abs(F) ** 2), np.sum(x**2))


@pytest.mark.parametrize("wavelet", ["haar", "db2", "db4", "db8", "sym4", "coif2"])
def test_native_dwt_matches_pywavelets(wavelet, rng):
    w = pywt.Wavelet(wavelet)
    lo, hi = np.array(w.dec_lo), np.array(w.dec_hi)
    x = rng.standard_normal((32, 64))
    cA, det = N.dwt2_periodic(x, lo, hi)
    pA, pdet = pywt.dwt2(x, wavelet, mode="periodization")
    assert np.allclose(cA, pA, atol=1e-12)
    for a, b in zip(det, pdet):
        assert np.allclose(a, b, atol=1e-12)
    # perfect reconstruction (sym filters are tabulated to ~1e-12 precision)
    assert np.allclose(N.idwt2_periodic(cA, det, lo, hi), x, atol=1e-10)
    # orthonormality: energy preserved
    e = np.sum(cA**2) + sum(np.sum(d**2) for d in det)
    assert np.isclose(e, np.sum(x**2), rtol=1e-9)


@pytest.mark.parametrize("n", [4, 8, 16, 31])
def test_dct_matrix_orthonormal(n, rng):
    C = N.dct_matrix(n)
    assert np.allclose(C @ C.T, np.eye(n), atol=1e-12)
    x = rng.standard_normal(n)
    assert np.allclose(C @ x, sfft.dct(x, norm="ortho"), atol=1e-12)
