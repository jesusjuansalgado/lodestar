"""
The chunked, threaded reference must equal the readable one bit for bit.

lodestar() computes each object's reference with _reference (chunked, on a
thread pool, one np.partition per scale). _local_reference is the plain
np.quantile version it replaced. These tests pin the two together, and pin
the result to be independent of chunk size and thread count.

    pytest tests/
"""
import numpy as np
import pytest
from scipy.spatial import cKDTree

from lodestar import lodestar
from lodestar.lodestar import _local_reference, _quantile_linear, _reference

K = np.array([4, 8, 16, 32])


def _plain(X, k_bg, qref):
    tree = cKDTree(X)
    r_k = tree.query(X, k=[int(v) + 1 for v in K])[0]
    d, idx = tree.query(X, k=k_bg + 1)
    r_ref = np.column_stack([_local_reference(r_k[:, i], idx[:, 1:], qref) for i in range(len(K))])
    return tree, r_k, r_ref, d[:, k_bg]


@pytest.mark.parametrize("n,D,k_bg,qref", [
    (60, 2, 40, 0.75),          # tiny sample
    (500, 3, 401, 0.75),        # integer virtual index: 0.75 * 400 = 300
    (2000, 2, 400, 0.75),
    (2000, 3, 800, 0.5),
    (1500, 3, 300, 0.9),
    (1200, 2, 1000, 0.6),
    (3000, 3, 2500, 0.85),     # every qref this project has used
    (3000, 3, 2500, 0.95),
    (4500, 3, 4000, 0.9),
])
def test_reference_is_bit_identical(n, D, k_bg, qref):
    X = np.random.default_rng(n + D).uniform(0, 100, (n, D))
    tree, r_k, r_ref, r_bg = _plain(X, k_bg, qref)
    for workers, chunk in ((1, 128), (None, 128), (3, 7), (None, 10_000)):
        got, got_bg, _ = _reference(tree, X, r_k, k_bg, qref, chunk=chunk, workers=workers)
        assert np.array_equal(got, r_ref), (workers, chunk)
        assert np.array_equal(got_bg, r_bg), (workers, chunk)


@pytest.mark.parametrize("q", [0.0, 0.1, 1 / 3, 0.25, 0.5, 0.6, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0])
@pytest.mark.parametrize("m", [1, 2, 3, 5, 40, 300, 400, 401, 800, 2500, 4000])
def test_quantile_matches_numpy(q, m):
    a = np.random.default_rng(m).normal(size=(50, m))
    assert np.array_equal(_quantile_linear(a, q), np.quantile(a, q, axis=-1))


def test_lodestar_does_not_depend_on_workers_or_chunk():
    X = np.random.default_rng(1).uniform(0, 100, (3000, 3))
    X[:200] = np.random.default_rng(2).normal(50, 2, (200, 3))
    a = lodestar(X, k_bg=800)
    for kw in (dict(workers=1), dict(workers=2, chunk=33), dict(chunk=5000)):
        b = lodestar(X, k_bg=800, **kw)
        for f in ("p", "Lambda", "r_ref", "object_detected"):
            assert np.array_equal(getattr(a, f), getattr(b, f)), (kw, f)
