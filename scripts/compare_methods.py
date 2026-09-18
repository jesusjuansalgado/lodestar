"""
LODESTAR against the other ways of doing the job.

Per-object methods, on synthetic fields with known truth and on Carina:
  LODESTAR, INDICATE, the naive k-NN contrast, a fixed-grid background
  (CANDiSC-style, 4x4) and a global background (1x1), HDBSCAN, S2D2.
Region-level statistics on Carina:
  Q (Cartwright & Whitworth), Lambda_MSR (Allison et al.), Sigma_LDR
  (Maschberger & Clarke).

Every realisation uses a fixed seed; everything is written to
data/results_compare.json for the figure and the manuscript.

    S2D2_PATH=/path/to/S2D2 python scripts/compare_methods.py
"""
import json
import sys
import time
import warnings

import numpy as np
from astropy.table import Table
from scipy.spatial import Delaunay

import baselines as B
from lodestar import lodestar
from lodestar.indicate import indicate, random_threshold, control_field
from lodestar.carina import (CLUSTERS, NW_CLUSTERS, SE_CLUSTERS, box_bounds,
                             nw_se_masks, local_surface_density, I_SIG)
from lodestar.paths import DATA, data

warnings.filterwarnings("ignore")
K = (4, 8, 16, 32)
OUT = {}


def log(*a):
    print(*a, flush=True)


def indicate_flags(X, nreal=20, seed=0):
    b = np.column_stack([X.min(0), X.max(0)])
    ctrl, _ = control_field(b, len(X))
    I = indicate(X, N=5, control=ctrl)
    Isig, _ = random_threshold(len(X), b, N=5, nreal=nreal, control=ctrl, seed=seed)
    return I > Isig


def run_all(X, k_bg, s2d2_force=False, dim2=True):
    """Every per-object method on one point set -> {name: flag}."""
    f = {}
    f["LODESTAR"] = lodestar(X, k=K, k_bg=k_bg, q=0.01, qref=0.75).any_detected
    f["INDICATE"] = indicate_flags(X)
    f["naive k-NN (x2)"] = B.naive_adaptive(X, k=10, k_bg=k_bg, ratio=2.0)[0]
    f["grid 4x4 (5sig)"] = B.grid_background(X, g=4)
    f["global (5sig)"] = B.grid_background(X, g=1)
    f["HDBSCAN (10,10)"] = B.hdbscan_flags(X, 10, 10)[0]
    f["HDBSCAN (40,10)"] = B.hdbscan_flags(X, 40, 10)[0]
    s = B.s2d2(X)
    f["S2D2"] = s["labels"] >= 0
    meta = dict(s2d2_ran=s["ran"], s2d2_note=s["note"], q=s["q"],
                s2d2_eps=s["eps"], s2d2_nmin=s["nmin"])
    if s2d2_force and not s["ran"]:
        sf = B.s2d2(X, force=True, q=s["q"])
        f["S2D2 (forced)"] = sf["labels"] >= 0
    return f, meta


# ----------------------------------------------------------------- generators
def poisson2d(n, r):
    return r.uniform(0, 100, (n, 2))


def ramp2d(n, r):
    return np.column_stack([100 * np.sqrt(r.uniform(0, 1, n)), r.uniform(0, 100, n)])


def clusters2d(r, background):
    cen = r.uniform(15, 85, (6, 2))
    mem = [r.normal(c, 1.5, (120, 2)) for c in cen]
    bg = background(6000, r)
    X = np.vstack(mem + [bg])
    truth = np.r_[np.ones(720, bool), np.zeros(6000, bool)]
    return X, truth


def bench3d(seed):
    """Sco-Cen-like: eight clusters incl. one of 1800 stars, on a gradient."""
    r = np.random.default_rng(seed)
    n_bg = 7000
    bg = np.column_stack([100 * np.sqrt(r.uniform(0, 1, n_bg)),
                          r.uniform(0, 100, n_bg), r.uniform(0, 100, n_bg)])
    spec = [(1800, 6.0), (1000, 5.0), (600, 4.0), (350, 3.0),
            (200, 2.5), (120, 2.0), (60, 1.5), (40, 1.2)]
    mem = [r.normal(np.array([r.uniform(20, 80), r.uniform(20, 80), r.uniform(20, 80)]),
                    sig, (N, 3)) for N, sig in spec]
    X = np.vstack(mem + [bg])
    truth = np.r_[np.ones(sum(s[0] for s in spec), bool), np.zeros(n_bg, bool)]
    rich = np.r_[np.ones(1800, bool), np.zeros(len(X) - 1800, bool)]
    return X, truth, rich


def agg(rows):
    """Mean and max over realisations, per method, per key."""
    out = {}
    for m in rows[0]:
        out[m] = {k: dict(mean=float(np.mean([r[m][k] for r in rows])),
                          max=float(np.max([r[m][k] for r in rows])))
                  for k in rows[0][m]}
    return out


# ================================================================= 1. nulls
def stage_nulls():
    log("\n1. POISSON NULLS -- fraction of stars flagged (should be 0)")
    res = {}
    for n in (2000, 8000, 32000):
        rows, qs, notes = [], [], set()
        for s in range(3):
            X = poisson2d(n, np.random.default_rng(1000 + 10 * n + s))
            t0 = time.time()
            f, meta = run_all(X, 400, s2d2_force=True)
            rows.append({m: dict(pct=100 * v.mean()) for m, v in f.items()})
            qs.append(meta["q"]); notes.add(meta["s2d2_note"])
        a = agg(rows)
        res[str(n)] = dict(methods=a, q_mean=float(np.mean(qs)), s2d2=sorted(notes))
        log(f"  n={n:6d}  Q={np.mean(qs):.3f}  S2D2: {'; '.join(sorted(notes)) or 'ran'}"
            f"   ({time.time()-t0:.0f} s last realisation)")
        for m, v in a.items():
            log(f"     {m:20s} {v['pct']['mean']:7.3f}%  (max {v['pct']['max']:.3f}%)")
    OUT["nulls"] = res


# ================================================================= 2. ramp
def stage_ramp():
    log("\n2. PURE 3.1x RAMP, NO SUBSTRUCTURE -- flagged %, and dense vs sparse quarter")
    rows, qs = [], []
    for s in range(3):
        X = ramp2d(8000, np.random.default_rng(2000 + s))
        f, meta = run_all(X, 400, s2d2_force=True)
        dense, sparse = X[:, 0] > 75, X[:, 0] < 25
        rows.append({m: dict(pct=100 * v.mean(), dense=100 * v[dense].mean(),
                             sparse=100 * v[sparse].mean()) for m, v in f.items()})
        qs.append(meta["q"])
    a = agg(rows)
    OUT["ramp"] = dict(methods=a, q_mean=float(np.mean(qs)))
    log(f"  Q = {np.mean(qs):.3f}")
    for m, v in a.items():
        log(f"     {m:20s} all {v['pct']['mean']:6.2f}%   dense {v['dense']['mean']:6.2f}%"
            f"   sparse {v['sparse']['mean']:6.2f}%")


# ================================================================= 3-4. clusters
def stage_clusters(tag, background, seed0):
    log(f"\n{tag}")
    rows, qs, notes = [], [], set()
    for s in range(3):
        r = np.random.default_rng(seed0 + s)
        X, truth = clusters2d(r, background)
        f, meta = run_all(X, 400, s2d2_force=True)
        dense, sparse = (X[:, 0] > 75) & ~truth, (X[:, 0] < 25) & ~truth
        row = {}
        for m, v in f.items():
            sc = B.score(v, truth)
            sc.update(bg_dense=100 * v[dense].mean(), bg_sparse=100 * v[sparse].mean())
            row[m] = sc
        rows.append(row); qs.append(meta["q"]); notes.add(meta["s2d2_note"])
    a = agg(rows)
    log(f"  Q = {np.mean(qs):.3f}   S2D2: {'; '.join(sorted(notes)) or 'ran'}")
    log(f"     {'method':20s} {'compl':>7s} {'purity':>7s} {'F1':>6s}   "
        f"background flagged: dense  sparse")
    for m, v in a.items():
        log(f"     {m:20s} {100*v['completeness']['mean']:6.1f}% {100*v['purity']['mean']:6.1f}%"
            f" {100*v['f1']['mean']:5.1f}%            {v['bg_dense']['mean']:6.2f}% "
            f"{v['bg_sparse']['mean']:6.2f}%")
    return dict(methods=a, q_mean=float(np.mean(qs)), s2d2=sorted(notes))


# ================================================================= 5. 3D
def stage_3d():
    log("\n5. 3D SCO-CEN-LIKE BENCHMARK -- 8 clusters incl. one of 1800, on a gradient")
    rows = []
    for seed in range(300, 304):
        X, truth, rich = bench3d(seed)
        f, meta = run_all(X, 4000, dim2=False)
        row = {}
        for m, v in f.items():
            sc = B.score(v, truth)
            sc["rich"] = float((v & rich).sum() / rich.sum())
            row[m] = sc
        rows.append(row)
        log(f"  seed {seed} done  (S2D2 eps={meta['s2d2_eps']:.2f}, Nmin={meta['s2d2_nmin']})")
    a = agg(rows)
    OUT["bench3d"] = dict(methods=a)
    log(f"     {'method':20s} {'compl':>7s} {'purity':>7s} {'F1':>6s} {'richest':>8s}")
    for m, v in a.items():
        log(f"     {m:20s} {100*v['completeness']['mean']:6.1f}% {100*v['purity']['mean']:6.1f}%"
            f" {100*v['f1']['mean']:5.1f}% {100*v['rich']['mean']:7.1f}%")


# ================================================================= 6. Carina per object
def matched_gap(flag, nw, se, dens):
    lg = np.log10(dens)
    edges = np.percentile(lg[nw | se], [0, 25, 50, 75, 100])
    gaps, wts = [], []
    for i in range(4):
        m = (lg >= edges[i]) & (lg <= edges[i + 1])
        a, c = m & nw, m & se
        if a.sum() < 20 or c.sum() < 20:
            continue
        gaps.append(flag[a].mean() - flag[c].mean()); wts.append(min(a.sum(), c.sum()))
    raw = flag[nw].mean() - flag[se].mean()
    return dict(nw=100 * flag[nw].mean(), se=100 * flag[se].mean(), raw=100 * raw,
                matched=100 * np.average(gaps, weights=wts))


def stage_carina():
    log("\n6. CARINA -- NW/SE gap, raw and at matched local surface density")
    t = Table.read(data("kuhn_carina_Ipos.ecsv"))
    ra = np.asarray(t["RAJ2000"], float); de = np.asarray(t["DEJ2000"], float)
    xy = np.column_stack([t["x_pc"], t["y_pc"]]).astype(float)
    nw, se = nw_se_masks(ra, de)
    dens = local_surface_density(xy, k=10)
    f, meta = run_all(xy, 800, s2d2_force=True)
    f["INDICATE"] = np.asarray(t["I_pos"], float) > I_SIG     # the reproduced published run
    res = {m: matched_gap(v, nw, se, dens) for m, v in f.items()}
    for m in res:
        res[m]["all"] = 100 * f[m].mean()
    OUT["carina"] = dict(methods=res, q=meta["q"], s2d2_note=meta["s2d2_note"],
                         s2d2_eps_pc=meta["s2d2_eps"], s2d2_nmin=meta["s2d2_nmin"])
    log(f"  whole-field Q = {meta['q']:.3f}   S2D2: {meta['s2d2_note'] or 'ran'}"
        + (f" (eps = {meta['s2d2_eps']:.2f} pc, Nmin = {meta['s2d2_nmin']})" if meta['s2d2_ran'] else ""))
    log(f"     {'method':20s} {'all':>6s} {'NW':>6s} {'SE':>6s} {'raw gap':>8s} {'matched':>8s} {'survives':>9s}")
    for m, v in res.items():
        surv = 100 * v["matched"] / v["raw"] if abs(v["raw"]) > 0.5 else float("nan")
        log(f"     {m:20s} {v['all']:5.1f}% {v['nw']:5.1f}% {v['se']:5.1f}% {v['raw']:+7.1f}"
            f" {v['matched']:+7.1f} {surv:8.1f}%")
    return t, ra, de, xy, nw, se, dens


# ================================================================= 7. Carina regions
def affine_radec_to_xy(ra, de, xy):
    A = np.column_stack([ra, de, np.ones_like(ra)])
    coef, *_ = np.linalg.lstsq(A, xy, rcond=None)
    return lambda r, d: np.column_stack([r, d, np.ones_like(r)]) @ coef


def stage_regions(t, ra, de, xy, nw, se, dens):
    log("\n7. CARINA REGION-LEVEL -- Q against uniform points in the same footprint;"
        " Lambda_MSR and Sigma_LDR for the OB stars")
    to_xy = affine_radec_to_xy(ra, de, xy)
    ob = np.asarray(t["OB"], int) == 1
    rng = np.random.default_rng(77)

    def aperture(name):
        c_ra, c_de, r1 = CLUSTERS[name]
        sep = np.hypot((ra - c_ra) * np.cos(np.radians(c_de)), de - c_de)
        return sep <= r1

    def uniform_box(names, n, exclude=None):
        r1, r2, d1, d2 = box_bounds(names)
        pts = []
        while sum(len(p) for p in pts) < n:
            rr = rng.uniform(r1, r2, 4 * n); dd = rng.uniform(d1, d2, 4 * n)
            keep = np.ones(len(rr), bool)
            if exclude:
                e1, e2, f1, f2 = box_bounds(exclude)
                keep &= ~((rr >= e1) & (rr <= e2) & (dd >= f1) & (dd <= f2))
            pts.append(to_xy(rr[keep], dd[keep]))
        return np.vstack(pts)[:n]

    def uniform_disc(name, n):
        c_ra, c_de, r1 = CLUSTERS[name]
        rad = r1 * np.sqrt(rng.uniform(0, 1, n)); th = rng.uniform(0, 2 * np.pi, n)
        return to_xy(c_ra + rad * np.cos(th) / np.cos(np.radians(c_de)),
                     c_de + rad * np.sin(th))

    hull = Delaunay(xy)

    def uniform_hull(n):
        lo, hi = xy.min(0), xy.max(0); pts = []
        while sum(len(p) for p in pts) < n:
            p = rng.uniform(lo, hi, (4 * n, 2)); pts.append(p[hull.find_simplex(p) >= 0])
        return np.vstack(pts)[:n]

    regions = {"whole field": (np.ones(len(t), bool), uniform_hull),
               "NW box": (nw, lambda n: uniform_box(NW_CLUSTERS, n, exclude=SE_CLUSTERS)),
               "SE box": (se, lambda n: uniform_box(SE_CLUSTERS, n, exclude=NW_CLUSTERS)),
               "Tr14 (r1)": (aperture("Tr14"), lambda n: uniform_disc("Tr14", n)),
               "Tr16 (r1)": (aperture("Tr16"), lambda n: uniform_disc("Tr16", n))}
    res = {}
    log(f"     {'region':12s} {'N':>5s} {'Q':>6s} {'Q uniform':>14s} {'N_OB':>5s} "
        f"{'Lambda_MSR':>18s} {'p':>6s} {'Sigma_LDR':>10s} {'KS p':>8s}")
    for name, (m, ref) in regions.items():
        q = B.q_parameter(xy[m])
        qu = [B.q_parameter(ref(m.sum())) for _ in range(100)]
        row = dict(n=int(m.sum()), q=q, q_uniform=float(np.mean(qu)),
                   q_uniform_sd=float(np.std(qu)), n_ob=int((m & ob).sum()))
        if row["n_ob"] >= 5:
            row["msr"] = B.lambda_msr(xy[m], ob[m], ndraw=500, seed=5)
            row["ldr"] = B.sigma_ldr(dens, ob, m)
        res[name] = row
        msr = (f"{row['msr']['lam']:5.2f} [{row['msr']['lo']:.2f},{row['msr']['hi']:.2f}]"
               f" {row['msr']['p']:6.3f}" if "msr" in row else f"{'-':>25s}")
        ldr = (f"{row['ldr']['ldr']:10.2f} {row['ldr']['p']:8.1e}" if "ldr" in row else "")
        log(f"     {name:12s} {row['n']:5d} {q:6.3f} {row['q_uniform']:7.3f}+/-{row['q_uniform_sd']:.3f}"
            f" {row['n_ob']:5d} {msr} {ldr}")
    OUT["regions"] = res


def main():
    t0 = time.time()
    stage_nulls()
    stage_ramp()
    OUT["clusters_uniform"] = stage_clusters(
        "3. SIX CLUSTERS ON A UNIFORM FIELD", poisson2d, 3000)
    OUT["clusters_ramp"] = stage_clusters(
        "4. SIX CLUSTERS ON THE 3.1x RAMP -- the realistic case", ramp2d, 4000)
    stage_3d()
    carina = stage_carina()
    stage_regions(*carina)
    (DATA / "results_compare.json").write_text(json.dumps(OUT, indent=2, default=float))
    log(f"\nwrote data/results_compare.json   ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
