"""Model container: quantisation bounds, index codecs, serialisation round trips."""

import numpy as np
import pytest

from e2i.core.model import MathModel, decode_indices, decode_values, encode_indices, encode_values


@pytest.mark.parametrize("bits", [4, 6, 8, 10, 12, 16])
def test_uniform_quantisation_error_bound(bits, rng):
    v = rng.standard_normal(5000) * 3
    q, info = encode_values(v, f"q{bits}")
    r = decode_values(q, info)
    step = (v.max() - v.min()) / ((1 << bits) - 1)
    assert np.max(np.abs(r - v)) <= step / 2 + 1e-12
    assert r.min() == pytest.approx(v.min()) and r.max() == pytest.approx(v.max())


def test_float_precisions(rng):
    v = rng.standard_normal(100)
    for p, tol in (("float64", 0), ("float32", 1e-6), ("float16", 2e-3)):
        s, info = encode_values(v, p)
        assert np.allclose(decode_values(s, info), v, atol=tol * 4 + 1e-15)


def test_constant_values_quantise():
    q, info = encode_values(np.full(10, 2.5), "q8")
    assert np.all(decode_values(q, info) == 2.5)


@pytest.mark.parametrize("density", [0.001, 0.05, 0.5, 0.95])
def test_index_codecs(density, rng):
    total = 20000
    idx = np.sort(rng.choice(total, int(total * density), replace=False))
    s, info = encode_indices(idx, total)
    assert np.array_equal(decode_indices(s, info), idx)
    assert info["kind"] in ("bitmask", "delta")


def test_serialisation_roundtrip_with_children(rng):
    a = MathModel("fourier", "lossy_approximation", (4, 4, 1), "gray", {"keep": 0.5}, {"family": "x"})
    a.put_values("F", rng.standard_normal(5) + 1j * rng.standard_normal(5), "float64")
    a.put_indices("index", np.array([0, 3, 7, 8, 11]), 16)
    b = MathModel("svd", "lossy_approximation", (4, 4, 1), "gray")
    b.put_values("U0", rng.standard_normal((4, 2)), "q8")
    h = MathModel("hybrid", "lossy_approximation", (4, 4, 1), "gray", children={"base": a, "residual": b})
    h2 = MathModel.from_bytes(h.to_bytes())
    assert np.array_equal(h2.children["base"].values("F"), a.values("F"))
    assert np.array_equal(h2.children["base"].indices("index"), [0, 3, 7, 8, 11])
    assert np.array_equal(h2.children["residual"].values("U0"), b.values("U0"))
    assert h2.coefficient_count() == h.coefficient_count() == 10 + 8


def test_rejects_foreign_archive():
    import io

    buf = io.BytesIO()
    np.savez(buf, __header__=np.frombuffer(b'{"format":"other"}', np.uint8))
    with pytest.raises(ValueError):
        MathModel.from_bytes(buf.getvalue())


def test_invalid_representation():
    with pytest.raises(ValueError):
        MathModel("raw", "magic", (1, 1, 1), "rgb")
