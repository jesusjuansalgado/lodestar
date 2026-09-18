"""
A chunked, threaded reference computation against the current one.

Same neighbours, same quantile, same arithmetic -- the results must be
bit-identical; only memory and parallelism change:
  * rows are processed in chunks, so memory is O(chunk * k_bg), not O(n * k_bg)
  * the four scales are gathered in one pass instead of four
  * chunks run on a thread pool (scipy's query and numpy's partition and
    fancy indexing release the GIL)

    python scripts/bench_reference.py
"""
import os
import time
import tracemalloc
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree

from lodestar import lodestar
from lodestar.paths import data

warnings.filterwarnings("ignore")
K = np.array([4, 8, 16, 32])


def reference_chunked(X, k_bg, qref=0.75, chunk=512, workers=os.cpu_count()):
    X = np.asarray(X, float)
    n = len(X)
    tree = cKDTree(X)
    r_k = tree.query(X, k=[int(v) + 1 for v in K], workers=-1)[0]
    r_ref = np.empty_like(r_k)
    r_bg = np.empty(n)

    def one(s):
        e = min(s + chunk, n)
        d, idx = tree.query(X[s:e], k=k_bg + 1, workers=1)
        r_bg[s:e] = d[:, k_bg]
        r_ref[s:e] = np.quantile(r_k[idx[:, 1:]], qref, axis=1)   # (c, k_bg, n_k) -> (c, n_k)

    starts = range(0, n, chunk)
    if workers <= 1:
        for s in starts:
            one(s)
    else:
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, starts))
    return r_k, r_ref, r_bg


def timed(fn, *a, **kw):
    tracemalloc.start(); tracemalloc.reset_peak()
    t0 = time.perf_counter(); out = fn(*a, **kw); dt = time.perf_counter() - t0
    _, pk = tracemalloc.get_traced_memory(); tracemalloc.stop()
    return out, dt, pk / 1e9


if __name__ == "__main__":
    t = Table.read(data("scocen_sigma.ecsv"))
    sets = [("Carina", np.column_stack([Table.read(data("kuhn_carina_Ipos.ecsv"))[c] for c in ("x_pc", "y_pc")]).astype(float), 800),
            ("Orion", np.column_stack([Table.read(data("orion_lodestar.ecsv"))[c] for c in "XYZ"]).astype(float), 2500),
            ("Sco-Cen", np.column_stack([t[c] for c in "XYZ"]).astype(float), 4000)]
    print(f"{'sample':10s} {'n':>7s} | {'current':>16s} | {'chunked, 1 thread':>18s} | {'chunked, 11 threads':>20s} | identical")
    for name, X, kb in sets:
        ref, t_cur, m_cur = timed(lodestar, X, k_bg=kb)
        (_, rr1, _), t_1, m_1 = timed(reference_chunked, X, kb, workers=1)
        (_, rrN, _), t_N, m_N = timed(reference_chunked, X, kb)
        same = np.array_equal(ref.r_ref, rr1) and np.array_equal(ref.r_ref, rrN)
        print(f"{name:10s} {len(X):7d} | {t_cur:6.2f} s {m_cur:5.2f} GB | {t_1:7.2f} s {m_1:5.2f} GB | "
              f"{t_N:8.2f} s {m_N:5.2f} GB | {same}", flush=True)
    print("\nsynthetic 3D, k_bg = 4000 (reference step only for the chunked version)")
    for n in (50000, 100000, 200000):
        X = np.random.default_rng(1).uniform(0, 100, (n, 3))
        cur = "  (skipped: ~%.0f GB)" % (n * 4000 * 20 / 1e9) if n > 50000 else ""
        if not cur:
            _, t_cur, m_cur = timed(lodestar, X, k_bg=4000)
            cur = f"{t_cur:6.2f} s {m_cur:5.2f} GB"
        _, t_N, m_N = timed(reference_chunked, X, 4000)
        print(f"  n={n:7d}: current {cur:>16s} | chunked, 11 threads {t_N:7.2f} s {m_N:5.2f} GB", flush=True)


def _quantile_linear(a, q):
    """np.quantile(a, q, axis=-1), method 'linear', via one np.partition.

    Reproduces numpy's own virtual index and _lerp formula so the result is
    bit-identical, without np.quantile's generic overhead.
    """
    n = a.shape[-1]
    vi = n * q + (1 - q) - 1                      # numpy's _compute_virtual_index, alpha=beta=1
    lo = int(np.floor(vi)); t = vi - lo
    hi = min(lo + 1, n - 1)
    part = np.partition(a, [lo, hi], axis=-1)
    x, y = part[..., lo], part[..., hi]
    d = y - x
    return y - d * (1 - t) if t >= 0.5 else x + d * t


def reference_fast(X, k_bg, qref=0.75, chunk=512, workers=os.cpu_count()):
    X = np.asarray(X, float)
    n = len(X)
    tree = cKDTree(X)
    r_k = tree.query(X, k=[int(v) + 1 for v in K], workers=-1)[0]
    r_kT = np.ascontiguousarray(r_k.T)            # (n_k, n): contiguous per scale
    r_ref = np.empty_like(r_k)

    def one(s):
        e = min(s + chunk, n)
        _, idx = tree.query(X[s:e], k=k_bg + 1, workers=1)
        idx = idx[:, 1:]
        for i in range(len(K)):
            r_ref[s:e, i] = _quantile_linear(r_kT[i][idx], qref)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, range(0, n, chunk)))
    return r_k, r_ref


def tune():
    s = Table.read(data("scocen_sigma.ecsv"))
    X = np.column_stack([s[c] for c in "XYZ"]).astype(float)
    ref = lodestar(X, k_bg=4000)
    print("\nSco-Cen, contiguous gather + partition quantile (bit-identical?)")
    for chunk in (128, 256, 512):
        for w in (4, 8, 11):
            (_, rr), dt, pk = timed(reference_fast, X, 4000, chunk=chunk, workers=w)
            print(f"  chunk {chunk:4d}, {w:2d} threads: {dt:5.2f} s  {pk:4.2f} GB  identical={np.array_equal(rr, ref.r_ref)}",
                  flush=True)
    for n in (50000, 200000):
        Xs = np.random.default_rng(1).uniform(0, 100, (n, 3))
        _, dt, pk = timed(reference_fast, Xs, 4000, chunk=256, workers=11)
        print(f"  synthetic n={n:7d}: {dt:6.2f} s  {pk:4.2f} GB", flush=True)
