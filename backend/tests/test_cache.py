"""Cache consistency: a cached intermediate must never change a result.

Regression for a key collision in which the cache key named only the source
image, so an encode in one colour space reused the transform of another.
"""

import numpy as np
import pytest

from e2i.core.cache import NullCache, TransformCache
from e2i.pipeline import run_experiment

CACHED = [
    ("fourier", {"keep": 0.1}),
    ("wavelet", {"keep": 0.1}),
    ("dct", {"keep": 0.1}),
    ("svd", {"rank": 6}),
    ("pca", {"components": 4}),
    ("curves", {"colours": 6}),
    ("hybrid", {"base": {"method": "svd", "params": {"rank": 4}}, "residual": {"method": "dct", "params": {"keep": 0.05}}}),
]


@pytest.mark.parametrize("method,params", CACHED, ids=[m for m, _ in CACHED])
def test_cached_results_equal_uncached_across_colour_spaces(tmp_path, portrait96, method, params):
    cache = TransformCache(tmp_path)
    digest = "same-source-image"
    # warm the cache in one colour space, then encode the same image in the others
    order = ["rgb", "ycbcr", "gray", "rgb", "ycbcr"]
    for cs in order:
        cached = run_experiment(portrait96, method, params, cs, 0, cache, digest, measure_memory=False)
        fresh = run_experiment(portrait96, method, params, cs, 0, NullCache(), "", measure_memory=False)
        # the archive header records the cache hit/miss log, so sizes may differ by a few bytes
        assert abs(cached["model_bytes"] - fresh["model_bytes"]) <= 16, cs
        assert cached["coefficient_count"] == fresh["coefficient_count"], cs
        assert cached["mse"] == pytest.approx(fresh["mse"], rel=1e-12, abs=1e-15), cs
    # second pass in each space must actually have hit the cache
    again = run_experiment(portrait96, method, params, "ycbcr", 0, cache, digest, measure_memory=False)
    assert any(e["hit"] for e in again["cache"])


def test_cache_key_depends_on_array_not_label(tmp_path):
    from e2i.transforms.base import EncodeContext

    ctx = EncodeContext(TransformCache(tmp_path), image_digest="label")
    a = np.zeros((8, 8, 1))
    b = np.ones((8, 8, 1))
    assert ctx.bind(a).image_digest != ctx.bind(b).image_digest
    assert ctx.bind(a).image_digest == ctx.bind(a.copy()).image_digest
    assert EncodeContext().bind(a).image_digest == ""  # no digest: caching disabled
