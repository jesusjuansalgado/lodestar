"""
Speed and memory: LODESTAR against INDICATE.

Two INDICATEs:
  original   the algorithm of the 2019 reference code (github.com/abuckner89/
             INDICATE), ported from Python 2 to 3 with its logic kept verbatim:
             a full cdist to the control field, each row sorted with Python's
             sorted(), then a full data-data cdist scanned with a list
             comprehension; the significance threshold repeats it for 100
             random realisations (file I/O excluded, which only adds)
  vectorised this package's lodestar.indicate: the same index via KD-trees,
             verified against the published Table 2, threshold from 100
             realisations as in Buckner et al. (2019)

LODESTAR returns its per-object significance from one call; the astrometric
resampling that gives it error bars is an extra LODESTAR has no INDICATE
counterpart for, timed separately.

    python scripts/bench_vs_indicate.py       # -> data/results_bench_indicate.json
"""
import json
import time
import tracemalloc
import warnings

import numpy as np
from astropy.table import Table
from scipy.spatial.distance import cdist

from lodestar import lodestar
from lodestar.indicate import control_field, indicate, random_threshold
from lodestar.paths import DATA, data

warnings.filterwarnings("ignore")
NREAL = 100
OUT = {}


def original_index(xy_dataset, xy_control, NN=5):
    """calculate_index_values_2D.py, the computational core, verbatim in Python 3."""
    dist_array1 = cdist(xy_dataset, xy_control, "euclidean")
    nth_dist = []
    for i in range(0, len(dist_array1)):
        dist_control = dist_array1[i]
        sorted_control = sorted(dist_control)
        distance_NN = sorted_control[NN - 1]
        nth_dist.append(distance_NN)
    ndist = np.mean(nth_dist)
    dataset_index = []
    dist_array2 = cdist(xy_dataset, xy_dataset, "euclidean")
    for i in range(0, len(dist_array2)):
        dist_dataset = dist_array2[i]
        neighbours = [j for j in dist_dataset if j <= ndist]
        count_ndataset = len(neighbours) - 1
        dataset_index.append(float(count_ndataset) / float(NN))
    return np.array(dataset_index)


def ctrl_for(A, bounds, S):
    """The control lattice at area A, as in the reproduction (08_ipos_iv.py)."""
    bounds = np.asarray(bounds, float); span = bounds[:, 1] - bounds[:, 0]
    spacing = np.sqrt(A / S); axes = []
    for (lo, hi), L in zip(bounds, span):
        start = (lo - 0.5 * L) + 0.5 * spacing; stop = (hi + 0.5 * L) - 0.5 * spacing
        axes.append(start + spacing * np.arange(int((stop - start) / spacing) + 1))
    gx, gy = np.meshgrid(*axes, indexing="ij")
    return np.column_stack([gx.ravel(), gy.ravel()])


def measure(fn, *a, **kw):
    tracemalloc.start(); tracemalloc.reset_peak()
    t0 = time.perf_counter(); out = fn(*a, **kw); dt = time.perf_counter() - t0
    _, pk = tracemalloc.get_traced_memory(); tracemalloc.stop()
    return out, dt, pk / 1e9


def indicate_full(X, control=None):
    """Index + 100-realisation threshold, vectorised."""
    b = np.column_stack([X.min(0), X.max(0)])
    if control is None:
        control, _ = control_field(b, len(X))
    I = indicate(X, N=5, control=control)
    Isig, _ = random_threshold(len(X), b, N=5, nreal=NREAL, control=control, seed=0)
    return I > Isig


def carina_original():
    print("\n1. CARINA (n = 2790, 2D): the original INDICATE algorithm", flush=True)
    t = Table.read(data("kuhn_carina_Ipos.ecsv"))
    xy = np.column_stack([t["x_pc"], t["y_pc"]]).astype(float)
    A = 0.38 * (np.radians(1.0) * 2350.0) ** 2
    ctrl = ctrl_for(A, np.column_stack([xy.min(0), xy.max(0)]), len(xy))
    I_orig, dt, pk = measure(original_index, xy, ctrl)
    I_vec = indicate(xy, N=5, control=ctrl)
    agree = float(np.mean(I_orig == I_vec))
    rng = np.random.default_rng(0)
    b = np.column_stack([xy.min(0), xy.max(0)])
    t_ran = []
    for _ in range(3):                                   # the random runs cost the same; time three
        pts = rng.uniform(b[:, 0], b[:, 1], size=xy.shape)
        _, d, _ = measure(original_index, pts, ctrl); t_ran.append(d)
    total = dt + NREAL * np.mean(t_ran)
    OUT["carina_original"] = dict(n=len(xy), control_points=len(ctrl), one_index_s=dt, peak_gb=pk,
                                  random_run_s=float(np.mean(t_ran)), total_with_threshold_s=float(total),
                                  identical_to_vectorised=agree)
    print(f"   control field {len(ctrl)} points; one index run {dt:.1f} s, peak {pk:.2f} GB", flush=True)
    print(f"   one random realisation {np.mean(t_ran):.1f} s -> index + 100-realisation threshold "
          f"~{total/60:.0f} min (extrapolated from 3 timed realisations)", flush=True)
    print(f"   index values identical to the vectorised implementation for {100*agree:.2f}% of stars", flush=True)
    return xy, ctrl


def index_only(X, control=None):
    """INDICATE's index with no significance threshold -- not a result on its own."""
    b = np.column_stack([X.min(0), X.max(0)])
    if control is None:
        control, _ = control_field(b, len(X))
    return indicate(X, N=5, control=control)


def compare(name, X, k_bg, control=None):
    _, t_idx, _ = measure(index_only, X, control)
    _, t_ind, m_ind = measure(indicate_full, X, control)
    _, t_lod, m_lod = measure(lodestar, X, k_bg=k_bg)
    OUT.setdefault("vectorised", {})[name] = dict(n=len(X), D=X.shape[1], k_bg=k_bg,
                                                  indicate_s=t_ind, indicate_gb=m_ind,
                                                  indicate_index_only_s=t_idx,
                                                  lodestar_s=t_lod, lodestar_gb=m_lod)
    print(f"   {name:18s} n={len(X):7d} {X.shape[1]}D | INDICATE {t_ind:7.2f} s {m_ind:5.2f} GB | "
          f"LODESTAR {t_lod:7.2f} s {m_lod:5.2f} GB | ratio {t_lod/t_ind:5.2f}x", flush=True)


def platform_info():
    """Where the timings were measured -- they mean nothing without it."""
    import os, platform, subprocess
    import scipy
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                             capture_output=True, text=True).stdout.strip()
    except Exception:
        cpu = ""
    return dict(cpu=cpu or platform.processor(), cores=os.cpu_count(),
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)


if __name__ == "__main__":
    OUT["platform"] = platform_info()
    xy, ctrl = carina_original()
    print("\n2. VECTORISED INDICATE (index + 100-realisation threshold) against LODESTAR", flush=True)
    compare("Carina", xy, 800, control=ctrl)
    o = Table.read(data("orion_lodestar.ecsv"))
    compare("Orion", np.column_stack([o[c] for c in "XYZ"]).astype(float), 2500)
    s = Table.read(data("scocen_sigma.ecsv"))
    compare("Sco-Cen", np.column_stack([s[c] for c in "XYZ"]).astype(float), 4000)
    for n in (50000, 200000):
        compare(f"synthetic {n // 1000}k", np.random.default_rng(1).uniform(0, 100, (n, 3)), 4000)
    unit_draws = 30
    s3 = np.column_stack([s[c] for c in "XYZ"]).astype(float)
    t0 = time.perf_counter()
    for i in range(unit_draws):
        lodestar(s3 * (1 + np.random.default_rng(i).normal(0, 0.007, (len(s3), 1))), k_bg=4000)
    OUT["scocen_resampling_30_s"] = time.perf_counter() - t0
    print(f"\n   LODESTAR's 30-draw astrometric resampling on Sco-Cen (no INDICATE counterpart): "
          f"{OUT['scocen_resampling_30_s']:.1f} s", flush=True)
    (DATA / "results_bench_indicate.json").write_text(json.dumps(OUT, indent=2))
    print("\nwrote data/results_bench_indicate.json")
