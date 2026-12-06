"""
Investigation G4: alternative population decompositions (brief, section 2.1).

The baseline (disc_generations.py) is a Gaussian mixture on tangential velocity, per group, with K
chosen by BIC. Here, per group:
  algorithms   k-means (K = 2, 3), Ward hierarchical clustering (K = 2, 3) and density-based
               clustering (dgn.dbscan, eps = the median distance to the 8th neighbour in velocity
               space, not tuned to the baseline) on tangential velocity; the "cold" population is the
               cluster with the smallest velocity dispersion (for density-based clustering, the
               densest clusters together, noise counted as warm).
  inputs       a Gaussian mixture on velocity plus the photometric age proxy dM (scaled to the velocity
               spread), and a Gaussian mixture on 3D velocity for stars with precise radial velocities
               (APOGEE or LAMOST MRS, error < 1.5 km/s).
For each: agreement of the cold/not-cold assignment with the baseline (on the stars both classify), and
the test with velocity-component strata and on the warm stars alone.

Exploratory.
    python scripts/disc_inv_populations2.py   -> data/results_inv_populations2.json
"""
import json
import warnings

import numpy as np
from astropy.table import Table, join
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree

from lodestar.paths import DATA

import disc_checks as dc
import disc_generations as dgn
import disc_inv_populations as dip
import disc_origins as dor
import disc_spectra as dsp

warnings.filterwarnings("ignore")
NAMED = dc.NAMED


def log(*a):
    print(*a, flush=True)


def kmeans(X, k, rng, n_init=10, n_iter=100):
    best = None
    for _ in range(n_init):
        c = X[rng.choice(len(X), k, replace=False)]
        for _ in range(n_iter):
            lab = np.argmin(((X[:, None, :] - c[None]) ** 2).sum(-1), 1)
            new = np.array([X[lab == j].mean(0) if np.any(lab == j) else c[j] for j in range(k)])
            if np.allclose(new, c):
                break
            c = new
        inertia = float(((X - c[lab]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, lab)
    return best[1]


def cold_from_labels(V, lab):
    """Cold = the cluster (label >= 0) with the smallest velocity dispersion."""
    ids = [j for j in np.unique(lab) if j >= 0 and np.sum(lab == j) >= 10]
    disp = {j: np.sqrt(np.mean(np.var(V[lab == j], 0))) for j in ids}
    jc = min(disp, key=disp.get)
    return lab == jc


def decompositions(ft, base_lab, extra=None, seed=4):
    rng = np.random.default_rng(seed)
    g = np.asarray(ft["grp_all"]).astype(str)
    V = np.column_stack([ft["vx"], ft["vy"]])
    out_lab = {}
    methods = ["kmeans2", "kmeans3", "ward2", "ward3", "density", "gmm_vel_age"]
    for m in methods:
        out_lab[m] = np.full(len(ft), "", dtype=object)
    agree = {m: {} for m in methods}
    for gg in NAMED:
        k = np.flatnonzero(g == gg)
        keep = np.linalg.norm(V[k] - np.median(V[k], 0), axis=1) < 10
        kk = k[keep]
        X = V[kk]
        bcold = np.char.endswith(base_lab[kk].astype(str), "|cold")
        labs = {"kmeans2": kmeans(X, 2, rng), "kmeans3": kmeans(X, 3, rng),
                "ward2": fcluster(linkage(X, "ward"), 2, "maxclust") - 1, "ward3": fcluster(linkage(X, "ward"), 3, "maxclust") - 1}
        eps = float(np.median(cKDTree(X).query(X, k=9)[0][:, 8]))
        dl = dgn.dbscan(X, eps)
        labs["density"] = dl
        if extra is not None:
            a = extra[kk]
            ok = np.isfinite(a)
            Xa = np.column_stack([X, (a - np.nanmean(a[ok])) / np.nanstd(a[ok]) * np.mean(np.std(X, 0))])
            la = np.full(len(kk), -1)
            if ok.sum() > 50:
                fits = {kc: dgn.gmm(Xa[ok], kc, rng, n_init=6) for kc in (1, 2, 3)}
                kb = max(2, min(fits, key=lambda kc: fits[kc][1]))
                r, _, w, mu, cov = fits[kb]
                la[ok] = np.argmax(r, 1)
            labs["gmm_vel_age"] = la
        for m, lab in labs.items():
            if len(np.unique(lab[lab >= 0])) < 2:
                cold = np.zeros(len(kk), bool)
            else:
                cold = cold_from_labels(X, lab)
            valid = lab >= 0 if m in ("gmm_vel_age",) else np.ones(len(kk), bool)
            out_lab[m][kk] = np.where(valid, np.where(cold, f"{gg}|cold", f"{gg}|warm"), f"{gg}|none")
            agree[m][gg] = dict(agreement=float(np.mean(cold[valid] == bcold[valid])) if valid.any() else None,
                                cold_fraction=float(cold[valid].mean()) if valid.any() else None, baseline_cold_fraction=float(bcold.mean()))
    return {m: lab.astype(str) for m, lab in out_lab.items()}, agree


def tests_for(o, lab_of):
    vc = np.array([lab_of.get(int(s), "") for s in np.asarray(o["dr4_source_id"], np.int64)])
    sel = (vc != "") & ~np.char.endswith(vc, "none")
    t = o[sel].copy()
    t["group"] = vc[sel]
    b, e, n = dc.strat_or(t)
    warm = np.char.endswith(vc[sel], "|warm")
    b2, e2, n2 = dc.strat_or(t[warm])
    ci = lambda b, e: [float(np.exp(b - 1.96 * e)), float(np.exp(b + 1.96 * e))]
    return dict(components=[float(np.exp(b)), *ci(b, e)], n=n, warm=[float(np.exp(b2)), *ci(b2, e2)], n_warm=n2)


def rv_mixtures(o, ft, base_lab, seed=9):
    """3D velocity mixtures for test stars with precise RVs."""
    rng = np.random.default_rng(seed)
    o2, _ = dsp.attach(o.copy())
    rv, rve, src = np.asarray(o2["rv_comb"], float), np.asarray(o2["rv_comb_err"], float), np.asarray(o2["rv_src"]).astype(str)
    good = np.isfinite(rv) & (rve < 1.5) & np.isin(src, ["APOGEE", "LAMOST MRS"])
    pos = {int(s): i for i, s in enumerate(np.asarray(ft["dr4_source_id"], np.int64))}
    oi = np.array([pos.get(int(s), -1) for s in np.asarray(o2["dr4_source_id"], np.int64)])
    g = np.asarray(o2["group"]).astype(str)
    out = {}
    for gg in NAMED:
        k = np.flatnonzero(good & (g == gg) & (oi >= 0))
        if len(k) < 60:
            out[gg] = dict(n=int(len(k)), note="too few precise RVs")
            continue
        V3 = np.column_stack([np.asarray(ft["vx"])[oi[k]], np.asarray(ft["vy"])[oi[k]], rv[k] - np.median(rv[k])])
        ok = np.linalg.norm(V3 - np.median(V3, 0), axis=1) < 10
        fits = {kc: dgn.gmm(V3[ok], kc, rng, n_init=10) for kc in (1, 2, 3)}
        kb = min(fits, key=lambda kc: fits[kc][1])
        kk = max(kb, 2)
        r, _, w, mu, cov = fits[kk]
        disp = np.array([np.sqrt(np.trace(c) / 3) for c in cov])
        cold = np.argmax(r, 1) == np.argmin(disp)
        bcold = np.char.endswith(base_lab[oi[k][ok]].astype(str), "|cold")
        out[gg] = dict(n=int(ok.sum()), k_bic=int(kb), agreement=float(np.mean(cold == bcold)),
                       cold_fraction=float(cold.mean()), baseline_cold_fraction=float(bcold.mean()),
                       cold_disc=[int(np.asarray(o2["disc"], int)[k][ok][cold].sum()), int(cold.sum())],
                       warm_disc=[int(np.asarray(o2["disc"], int)[k][ok][~cold].sum()), int((~cold).sum())])
    return out


def main():
    o = dc.sample()
    g = np.asarray(o["group"]).astype(str)
    o = o[np.isin(g, NAMED) & (np.asarray(o["disc12"], int) >= 0)]
    ft = dor.frame_table()
    base_lab, _ = dip.baseline(ft)
    # photometric age proxy for every group member (dM exists for the test stars; others get NaN)
    dmap = dict(zip(np.asarray(o["dr4_source_id"], np.int64), np.asarray(o["dM"], float)))
    extra = np.array([dmap.get(int(s), np.nan) for s in np.asarray(ft["dr4_source_id"], np.int64)])
    labs, agree = decompositions(ft, base_lab, extra=extra)
    ids = np.asarray(ft["dr4_source_id"], np.int64)
    out = {"baseline": tests_for(o, dict(zip(ids, [x.replace("|mid", "|warm").replace("|hot", "|warm").replace("|single", "|warm") for x in base_lab])))}
    log("== G4 alternative decompositions (agreement of cold/not-cold with the baseline; component and warm-only odds)")
    b = out["baseline"]
    log(f"   baseline (GMM, velocity)  components {b['components'][0]:.2f} [{b['components'][1]:.2f}, {b['components'][2]:.2f}]; "
        f"warm {b['warm'][0]:.2f} [{b['warm'][1]:.2f}, {b['warm'][2]:.2f}] (n {b['n_warm']})")
    for m, lab in labs.items():
        r = tests_for(o, dict(zip(ids, lab)))
        r["agreement"] = agree[m]
        out[m] = r
        ag = ", ".join(f"{gg.replace('$', '').replace(chr(92), '')} {v['agreement']:.2f}" for gg, v in agree[m].items() if v["agreement"] is not None)
        log(f"   {m:24s} components {r['components'][0]:.2f} [{r['components'][1]:.2f}, {r['components'][2]:.2f}]; "
            f"warm {r['warm'][0]:.2f} [{r['warm'][1]:.2f}, {r['warm'][2]:.2f}] (n {r['n_warm']}); agreement {ag}")
    out["rv_3d"] = rv_mixtures(o, ft, base_lab)
    log("   3D velocity mixtures (precise RVs): " + "; ".join(
        f"{gg.replace('$', '').replace(chr(92), '')}: n {v['n']}" + (f", agreement {v['agreement']:.2f}, cold discs {v['cold_disc']}, warm discs {v['warm_disc']}" if "agreement" in v else f" ({v['note']})")
        for gg, v in out["rv_3d"].items()))
    (DATA / "results_inv_populations2.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
