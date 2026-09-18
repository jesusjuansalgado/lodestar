"""The border-corrected reference (lodestar.window)."""
import numpy as np
import pytest

from lodestar import BoxWindow, MaskWindow, SkyShellWindow, lodestar
from lodestar.lodestar import _quantile_linear, _quantile_linear_masked


@pytest.mark.parametrize("q", [0.0, 0.25, 0.5, 0.75, 0.9, 1.0])
@pytest.mark.parametrize("m", [1, 2, 5, 400, 2500])
def test_masked_quantile_all_valid_is_bit_identical(q, m):
    a = np.random.default_rng(m).normal(size=(40, m))
    assert np.array_equal(_quantile_linear_masked(a, np.ones_like(a, bool), q, 0),
                          _quantile_linear(a, q))


@pytest.mark.parametrize("q", [0.25, 0.5, 0.75, 0.9])
def test_masked_quantile_matches_numpy_on_the_subset(q):
    rng = np.random.default_rng(3)
    a = rng.normal(size=(60, 500))
    ok = rng.uniform(size=a.shape) < 0.6
    got = _quantile_linear_masked(a, ok, q, 1)
    want = np.array([np.quantile(r[o], q) for r, o in zip(a, ok)])
    assert np.allclose(got, want, rtol=0, atol=1e-12)


def test_masked_quantile_falls_back_below_min_valid():
    a = np.random.default_rng(4).normal(size=(10, 100))
    ok = np.zeros_like(a, bool); ok[:, :5] = True
    assert np.array_equal(_quantile_linear_masked(a, ok, 0.75, 50), _quantile_linear(a, 0.75))


def test_a_window_that_touches_nothing_changes_nothing():
    X = np.random.default_rng(1).uniform(0, 100, (3000, 3))
    X[:200] = np.random.default_rng(2).normal(50, 2, (200, 3))
    a = lodestar(X, k_bg=800)
    b = lodestar(X, k_bg=800, window=BoxWindow([-1e6] * 3, [1e6] * 3))
    for f in ("p", "Lambda", "r_ref", "object_detected"):
        assert np.array_equal(getattr(a, f), getattr(b, f)), f
    assert np.all(b.meta["valid"] == 1.0)


def test_border_correction_removes_the_interior_bias():
    X = np.random.default_rng(5).uniform(0, 100, (6000, 3))
    w = BoxWindow([0, 0, 0], [100, 100, 100])
    interior = w.distance(X) > 10
    plain = np.median(lodestar(X, k_bg=2500).Lambda[interior, -1])
    corr = np.median(lodestar(X, k_bg=2500, window=w).Lambda[interior, -1])
    assert plain > 0.1 and abs(corr) < 0.05


def test_box_and_mask_windows_agree():
    X = np.random.default_rng(6).uniform(0, 100, (500, 2))
    box = BoxWindow([0, 0], [100, 100])
    mask = MaskWindow(np.ones((200, 200), bool), [0, 0], [100, 100])
    assert np.allclose(box.distance(X), mask.distance(X), atol=0.5)


def test_sky_shell_distances():
    w = SkyShellWindow((190, 220), (-30, 0), (250, 555))
    def at(l, b, d):
        l, b = np.radians(l), np.radians(b)
        return np.array([[d * np.cos(b) * np.cos(l), d * np.cos(b) * np.sin(l), d * np.sin(b)]])
    assert np.isclose(w.distance(at(205, -15, 260))[0], 10)                    # inner shell
    assert np.isclose(w.distance(at(205, -1, 400))[0], 400 * np.sin(np.radians(1)))   # b edge
    assert w.distance(at(230, -15, 400))[0] == 0                                # outside in l
    wrap = SkyShellWindow((340, 20), (-10, 10), (50, 250))                     # crosses l = 0
    assert wrap.distance(at(0, 0, 150))[0] > 0 and wrap.distance(at(30, 0, 150))[0] == 0
