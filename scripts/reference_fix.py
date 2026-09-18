"""
Can the local reference be fixed so LODESTAR matches or beats INDICATE on the
3D benchmark without losing what it gains elsewhere?

why_indicate_wins.py found (a) near rich clusters the reference is inflated
1.4-5.7x because neighbours' k-NN radii are shortened by the cluster, and
(b) a clipped reference -- detected objects excluded from the quantile set --
recovers the oracle's completeness. But the benchmark scores MEMBERSHIP, and a
correct density test also flags background stars sitting inside a cluster.
Membership needs contrast as well as significance: Lambda >= 1 means the local
density is at least twice the background, i.e. membership more likely than not.

Variants, each on the 3D benchmark, the 2D benchmarks, 10 3D and 20 2D Poisson
fields, 10 ramp fields, and the real regions:
  default            v0.2
  qref 0.85          the qref search extended past its old upper edge
  clipped            detected objects excluded from the reference quantile
  default, Lam>=1    significance AND contrast >= 2x
  clipped, Lam>=1    both

"Fair purity" counts as false only background stars more than 3 sigma from
every cluster centre: background inside a cluster cannot be told apart from
members by position, by any method.

    python scripts/reference_fix.py     # -> data/results_reffix.json
"""
import json
import time
import warnings

import numpy as np
from astropy.table import Table

import baselines as B
from compare_methods import clusters2d, indicate_flags, matched_gap, poisson2d, ramp2d
from why_indicate_wins import K, SPEC, clipped, gen3d
from lodestar import decide, lodestar
from lodestar.carina import local_surface_density, nw_se_masks
from lodestar.paths import DATA, data

warnings.filterwarnings("ignore")
OUT = {}


def log(*a):
    print(*a, flush=True)


def lam_at_best(p, u):
    """Contrast at each object's most significant scale."""
    i = np.argmin(p, axis=1)
    lam = np.log2(K[None, :] / np.maximum(u, 1e-300))
    return lam[np.arange(len(p)), i]


def run(X, kb, variant):
    if variant == "default":
        return lodestar(X, k=tuple(K), k_bg=kb).any_detected
    if variant == "qref 0.85":
        return lodestar(X, k=tuple(K), k_bg=kb, qref=0.85).any_detected
    if variant == "default, Lam>=1":
        r = lodestar(X, k=tuple(K), k_bg=kb)
        return r.any_detected & (r.Lambda_star >= 1)
    d, _, p, u = clipped(X, kb)
    if variant == "clipped":
        return d
    if variant == "clipped, Lam>=1":
        return d & (lam_at_best(p, u) >= 1)
    raise ValueError(variant)


VARIANTS = ["default", "qref 0.85", "clipped", "default, Lam>=1", "clipped, Lam>=1"]


def fair_purity(flag, lab, X, cen):
    far = np.ones(len(X), bool)
    for i, (_, sig) in enumerate(SPEC):
        far &= np.linalg.norm(X - cen[i], axis=1) > 3 * sig
    tp = (flag & (lab >= 0)).sum(); fp_far = (flag & (lab < 0) & far).sum()
    return tp / max(tp + fp_far, 1)


def bench3d_stage():
    log("\n1. 3D BENCHMARK")
    acc = {m: [] for m in ["INDICATE"] + VARIANTS}
    for seed in range(300, 304):
        t0 = time.time()
        X, lab, cen = gen3d(seed); truth = lab >= 0
        flags = {"INDICATE": indicate_flags(X)}
        for v in VARIANTS:
            flags[v] = run(X, 4000, v)
        for m, f in flags.items():
            sc = B.score(f, truth)
            acc[m].append((sc["completeness"], sc["purity"], fair_purity(f, lab, X, cen)))
        log(f"  seed {seed} ({time.time()-t0:.0f} s)")
    res = {}
    log(f"  {'method':18s} {'compl':>6s} {'purity':>7s} {'F1':>6s} | {'fair purity':>11s} {'fair F1':>8s}")
    for m, rows in acc.items():
        c, p, fp = (float(np.mean([r[i] for r in rows])) for i in range(3))
        res[m] = dict(completeness=c, purity=p, f1=2*c*p/(c+p), fair_purity=fp, fair_f1=2*c*fp/(c+fp))
        log(f"  {m:18s} {100*c:5.1f}% {100*p:6.1f}% {100*res[m]['f1']:5.1f}% | {100*fp:10.1f}% {100*res[m]['fair_f1']:7.1f}%")
    OUT["bench3d"] = res


def guards_stage():
    log("\n2. GUARDS")
    res = {}
    for v in VARIANTS:
        t0 = time.time()
        n3 = [int(run(np.random.default_rng(200 + s).uniform(0, 100, (13103, 3)), 4000, v).sum()) for s in range(10)]
        n2 = [int(run(np.random.default_rng(5000 + 97 * 8000 + s).uniform(0, 100, (8000, 2)), 400, v).sum()) for s in range(20)]
        rp = [int(run(ramp2d(8000, np.random.default_rng(2000 + s)), 400, v).sum()) for s in range(10)]
        f2 = {}
        for tag, bgf, s0 in (("uniform", poisson2d, 3000), ("ramp", ramp2d, 4000)):
            cs, ps = [], []
            for s in range(3):
                X, truth = clusters2d(np.random.default_rng(s0 + s), bgf)
                sc = B.score(run(X, 400, v), truth); cs.append(sc["completeness"]); ps.append(sc["purity"])
            c, p = np.mean(cs), np.mean(ps); f2[tag] = float(2 * c * p / (c + p))
        res[v] = dict(null3d_any=int(np.sum(np.array(n3) > 0)), null2d_any=int(np.sum(np.array(n2) > 0)),
                      ramp_any=int(np.sum(np.array(rp) > 0)), ramp_max=int(max(rp)),
                      f1_2d_uniform=f2["uniform"], f1_2d_ramp=f2["ramp"])
        r = res[v]
        log(f"  {v:18s} nulls 3D {r['null3d_any']}/10  2D {r['null2d_any']}/20  ramp {r['ramp_any']}/10 (max {r['ramp_max']})"
            f"  |  2D F1 uniform {100*f2['uniform']:.1f}  ramp {100*f2['ramp']:.1f}   ({time.time()-t0:.0f} s)")
    OUT["guards"] = res


def real_stage():
    log("\n3. REAL REGIONS")
    t = Table.read(data("kuhn_carina_Ipos.ecsv"))
    xy = np.column_stack([t["x_pc"], t["y_pc"]]).astype(float)
    nw, se = nw_se_masks(np.asarray(t["RAJ2000"], float), np.asarray(t["DEJ2000"], float))
    dens = local_surface_density(xy, k=10)
    s = Table.read(data("scocen_sigma.ecsv"))
    XS = np.column_stack([s["X"], s["Y"], s["Z"]]).astype(float)
    o = Table.read(data("orion_lodestar.ecsv"))
    XO = np.column_stack([o["X"], o["Y"], o["Z"]]).astype(float)
    res = {}
    for v in VARIANTS:
        dc = run(xy, 800, v); g = matched_gap(dc, nw, se, dens)
        res[v] = dict(carina=float(100 * dc.mean()), carina_raw=g["raw"], carina_matched=g["matched"],
                      scocen=float(100 * run(XS, 4000, v).mean()), orion=float(100 * run(XO, 2500, v).mean()))
        r = res[v]
        log(f"  {v:18s} Carina {r['carina']:5.1f}% (NW-SE {r['carina_raw']:+.1f} -> {r['carina_matched']:+.1f})"
            f"   Sco-Cen {r['scocen']:5.1f}%   Orion {r['orion']:5.1f}%")
    OUT["real"] = res


if __name__ == "__main__":
    t0 = time.time()
    for st in (bench3d_stage, guards_stage, real_stage):
        st()
        (DATA / "results_reffix.json").write_text(json.dumps(OUT, indent=2))
    log(f"\nwrote data/results_reffix.json ({(time.time()-t0)/60:.1f} min)")
