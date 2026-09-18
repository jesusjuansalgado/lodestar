"""
Where does lodestar() spend its time and memory, and how does it scale?

Times each stage of the current implementation on the three real samples and
on synthetic 3D samples up to DR4-like sizes, with peak memory from
tracemalloc (numpy allocations are tracked).

    python scripts/profile_lodestar.py
"""
import json
import time
import tracemalloc
import warnings

import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree
from scipy.special import gammainc
from scipy.stats import gamma as gamma_dist

from lodestar import decide, lodestar
from lodestar.paths import DATA, data

warnings.filterwarnings("ignore")
K = np.array([4, 8, 16, 32])


def staged(X, k_bg, qref=0.75):
    """The body of lodestar(), stage by stage, with timers."""
    t = {}
    n, D = X.shape
    t0 = time.perf_counter(); tree = cKDTree(X); t["kd-tree build"] = time.perf_counter() - t0
    t0 = time.perf_counter(); r_k = tree.query(X, k=[int(v) + 1 for v in K], workers=-1)[0]
    t["ladder query"] = time.perf_counter() - t0
    t0 = time.perf_counter(); d_bg, idx_bg = tree.query(X, k=k_bg + 1, workers=-1)
    t["k_bg query"] = time.perf_counter() - t0
    t0 = time.perf_counter(); idx_bg = idx_bg[:, 1:].astype(np.int32); del d_bg
    t["index copy"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    r_ref = np.column_stack([np.quantile(r_k[:, i][idx_bg], qref, axis=1) for i in range(len(K))])
    t["reference (gather+quantile)"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    Mk = gamma_dist.ppf(qref, K.astype(float))
    u = Mk[None, :] * (r_k / r_ref) ** D
    p = gammainc(K[None, :].astype(float), u)
    decide(p, 0.01, "bonferroni")
    t["p-values + FDR"] = time.perf_counter() - t0
    return t


def peak(fn, *a, **kw):
    tracemalloc.start(); tracemalloc.reset_peak()
    t0 = time.perf_counter(); fn(*a, **kw); dt = time.perf_counter() - t0
    _, pk = tracemalloc.get_traced_memory(); tracemalloc.stop()
    return dt, pk / 1e9


def samples():
    t = Table.read(data("kuhn_carina_Ipos.ecsv"))
    yield "Carina", np.column_stack([t["x_pc"], t["y_pc"]]).astype(float), 800
    o = Table.read(data("orion_lodestar.ecsv"))
    yield "Orion", np.column_stack([o["X"], o["Y"], o["Z"]]).astype(float), 2500
    s = Table.read(data("scocen_sigma.ecsv"))
    yield "Sco-Cen", np.column_stack([s["X"], s["Y"], s["Z"]]).astype(float), 4000


if __name__ == "__main__":
    OUT = {"stages": {}, "scaling": {}}
    print("STAGES (seconds)")
    for name, X, kb in samples():
        staged(X, kb)                                  # warm-up
        t = staged(X, kb)
        tot = sum(t.values())
        OUT["stages"][name] = dict(n=len(X), k_bg=kb, **t)
        print(f"\n  {name}: n={len(X)}, D={X.shape[1]}, k_bg={kb}   total {tot:.2f} s")
        for k, v in t.items():
            print(f"    {k:28s} {v:7.3f} s  {100*v/tot:5.1f}%")
    print("\nSCALING, synthetic 3D, k_bg = 4000 (time, peak memory)")
    for n in (13103, 25000, 50000):
        X = np.random.default_rng(1).uniform(0, 100, (n, 3))
        dt, pk = peak(lodestar, X, k_bg=4000)
        OUT["scaling"][str(n)] = dict(seconds=dt, peak_gb=pk)
        print(f"  n={n:6d}: {dt:6.2f} s   peak {pk:5.2f} GB", flush=True)
    (DATA / "results_profile.json").write_text(json.dumps(OUT, indent=2))
    print("\nwrote data/results_profile.json")
