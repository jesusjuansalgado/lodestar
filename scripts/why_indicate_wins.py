"""
Why does INDICATE beat LODESTAR on the 3D Sco-Cen-like benchmark, and can it
be fixed?

The benchmark's background density is known exactly (a ramp in x), so the
local reference LODESTAR estimates can be compared with the truth, and an
ORACLE -- LODESTAR's own test with the true background as its reference -- sets
the ceiling any local reference could reach.

Candidate fixes are scored on the 3D benchmark AND on the 2D benchmarks and
Poisson nulls, since a fix that wins in 3D by breaking calibration is no fix.

    python scripts/why_indicate_wins.py       # -> data/results_why3d.json
"""
import json
import time
import warnings

import numpy as np
from scipy.special import gammainc
from scipy.stats import gamma as gamma_dist
from scipy.spatial import cKDTree

import baselines as B
from compare_methods import bench3d, clusters2d, indicate_flags, poisson2d, ramp2d
from lodestar import ball_volume, decide, lodestar
from lodestar.paths import DATA

warnings.filterwarnings("ignore")
K = np.array([4, 8, 16, 32])
SPEC = [(1800, 6.0), (1000, 5.0), (600, 4.0), (350, 3.0),
        (200, 2.5), (120, 2.0), (60, 1.5), (40, 1.2)]
OUT = {}


def log(*a):
    print(*a, flush=True)


def gen3d(seed):
    """bench3d with cluster labels, centres and widths (same RNG sequence)."""
    r = np.random.default_rng(seed)
    n_bg = 7000
    bg = np.column_stack([100 * np.sqrt(r.uniform(0, 1, n_bg)),
                          r.uniform(0, 100, n_bg), r.uniform(0, 100, n_bg)])
    mem, cen = [], []
    for N, sig in SPEC:
        c = np.array([r.uniform(20, 80), r.uniform(20, 80), r.uniform(20, 80)])
        cen.append(c); mem.append(r.normal(c, sig, (N, 3)))
    X = np.vstack(mem + [bg])
    lab = np.concatenate([np.full(N, i) for i, (N, _) in enumerate(SPEC)] + [np.full(n_bg, -1)])
    Xref, _, _ = bench3d(seed)
    assert np.array_equal(X, Xref), "generator drifted from compare_methods.bench3d"
    return X, lab, np.array(cen)


def rho_bg(X):
    """Exact background density of the benchmark: 7000 stars, x = 100 sqrt(U)."""
    return 7000 * (2 * X[:, 0] / 100 ** 2) / 100 ** 2


# ------------------------------------------------------------------ variants
def masked(X, k_bg, qref=0.75, n_iter=4, k=K):
    """Source-masked reference: after each pass, the reference is rebuilt from
    the objects NOT yet detected, with their k-NN radii measured among
    themselves -- i.e. the background is estimated with the structure masked.

    On a field with no detections this is identical to lodestar(); the first
    pass is exactly the default.
    """
    X = np.asarray(X, float)
    D = X.shape[1]
    res = lodestar(X, k=tuple(k), k_bg=k_bg, qref=qref)
    det = res.any_detected.copy()
    r_k = res.r_k
    Mk = gamma_dist.ppf(qref, k.astype(float))
    hist = [int(det.sum())]
    p = res.p
    for _ in range(n_iter):
        keep = ~det
        Y = X[keep]
        if len(Y) <= k_bg + 1:
            break
        tY = cKDTree(Y)
        rY = tY.query(Y, k=[int(v) + 1 for v in k], workers=-1)[0]
        _, idx = tY.query(X, k=k_bg + 1, workers=-1)
        idx = np.where(keep[:, None], idx[:, 1:], idx[:, :-1])   # drop self if undetected
        r_ref = np.column_stack([np.quantile(rY[idx, i], qref, axis=1) for i in range(len(k))])
        u = Mk[None, :] * (r_k / r_ref) ** D
        p = gammainc(k[None, :].astype(float), u)
        new, _ = decide(p, 0.01, "bonferroni")
        hist.append(int(new.sum()))
        if np.array_equal(new, det):
            break
        det = new
    return det, hist, p


def oracle(X, res):
    """LODESTAR's test with the TRUE background density as the reference."""
    D = X.shape[1]
    u = rho_bg(X)[:, None] * ball_volume(D) * res.r_k ** D
    p = gammainc(K[None, :].astype(float), u)
    return decide(p, 0.01, "bonferroni")[0]


def lam_ref(res, D=3, ki=-1):
    """Reference density implied by LODESTAR's r_ref at scale index ki."""
    Mk = gamma_dist.ppf(res.meta["qref"], float(res.k[ki]))
    return Mk / (ball_volume(D) * res.r_ref[:, ki] ** D)


# ------------------------------------------------------------------ scoring
def summarise(flag, lab, X, cen):
    truth = lab >= 0
    sc = B.score(flag, truth)
    per = [float(flag[lab == i].mean()) for i in range(len(SPEC))]
    rr = np.full(len(X), np.nan)
    for i, (_, sig) in enumerate(SPEC):
        m = lab == i
        rr[m] = np.linalg.norm(X[m] - cen[i], axis=1) / sig
    rad = {}
    for lo, hi in ((0, 1), (1, 2), (2, 2.5), (2.5, 3), (3, 99)):
        m = truth & (rr >= lo) & (rr < hi)
        rad[f"{lo}-{hi}"] = float(flag[m].mean()) if m.any() else float("nan")
    return dict(c=sc["completeness"], p=sc["purity"], per_cluster=per, radial=rad)


def aggregate(rows):
    c = np.mean([r["c"] for r in rows]); p = np.mean([r["p"] for r in rows])
    return dict(completeness=float(c), purity=float(p), f1=float(2 * c * p / (c + p)),
                per_cluster=list(np.mean([r["per_cluster"] for r in rows], axis=0)),
                radial={k: float(np.nanmean([r["radial"][k] for r in rows])) for k in rows[0]["radial"]})


def stage_3d():
    log("\n1. THE 3D BENCHMARK -- where the difference comes from")
    methods = ["INDICATE", "LODESTAR", "oracle reference", "masked x1", "masked (converged)",
               "qref 0.85", "qref 0.90", "k_bg 2000", "k_bg 8000"]
    rows = {m: [] for m in methods}
    bias = {"member": {i: [] for i in range(len(SPEC))}, "background": [], "masked_member": {i: [] for i in range(len(SPEC))}}
    iters = []
    for seed in range(300, 304):
        t0 = time.time()
        X, lab, cen = gen3d(seed)
        res = lodestar(X, k=tuple(K), k_bg=4000)
        f = {"INDICATE": indicate_flags(X), "LODESTAR": res.any_detected,
             "oracle reference": oracle(X, res)}
        d1, h1, _ = masked(X, 4000, n_iter=1); f["masked x1"] = d1
        dc, hc, _ = masked(X, 4000, n_iter=4); f["masked (converged)"] = dc; iters.append(hc)
        f["qref 0.85"] = lodestar(X, k=tuple(K), k_bg=4000, qref=0.85).any_detected
        f["qref 0.90"] = lodestar(X, k=tuple(K), k_bg=4000, qref=0.90).any_detected
        f["k_bg 2000"] = lodestar(X, k=tuple(K), k_bg=2000).any_detected
        f["k_bg 8000"] = lodestar(X, k=tuple(K), k_bg=8000).any_detected
        for m in methods:
            rows[m].append(summarise(f[m], lab, X, cen))
        ratio = lam_ref(res) / rho_bg(X)
        for i in range(len(SPEC)):
            bias["member"][i].append(float(np.median(ratio[lab == i])))
        bias["background"].append(float(np.median(ratio[lab < 0])))
        log(f"  seed {seed} ({time.time()-t0:.0f} s)   masked iterations: {hc}")
    agg = {m: aggregate(rows[m]) for m in methods}
    OUT["bench3d"] = agg
    OUT["reference_bias"] = {"member": {f"{SPEC[i][0]}": float(np.mean(v)) for i, v in bias["member"].items()},
                             "background": float(np.mean(bias["background"]))}
    OUT["masked_iterations"] = iters
    log("\n  reference density / true background density (median, k=32):")
    log("    background stars: " + f"{OUT['reference_bias']['background']:.2f}")
    log("    cluster members:  " + "  ".join(f"N={k}: {v:.2f}" for k, v in OUT["reference_bias"]["member"].items()))
    log(f"\n  {'method':20s} {'compl':>6s} {'purity':>7s} {'F1':>6s} | per cluster (N=1800 ... 40)")
    for m in methods:
        a = agg[m]
        log(f"  {m:20s} {100*a['completeness']:5.1f}% {100*a['purity']:6.1f}% {100*a['f1']:5.1f}% | "
            + " ".join(f"{100*x:4.0f}" for x in a["per_cluster"]))
    log(f"\n  completeness of members by distance from their centre (units of sigma):")
    log(f"  {'method':20s} " + " ".join(f"{k:>8s}" for k in agg['LODESTAR']['radial']))
    for m in ("INDICATE", "LODESTAR", "oracle reference", "masked (converged)"):
        log(f"  {m:20s} " + " ".join(f"{100*v:7.1f}%" for v in agg[m]["radial"].values()))


def stage_guards():
    log("\n2. GUARDS -- the fix must not break calibration or 2D recovery")
    res = {}
    variants = {
        "LODESTAR": lambda X, kb: lodestar(X, k=tuple(K), k_bg=kb).any_detected,
        "masked (converged)": lambda X, kb: masked(X, kb, n_iter=4)[0],
        "qref 0.85": lambda X, kb: lodestar(X, k=tuple(K), k_bg=kb, qref=0.85).any_detected,
        "qref 0.90": lambda X, kb: lodestar(X, k=tuple(K), k_bg=kb, qref=0.90).any_detected,
    }
    for name, fn in variants.items():
        t0 = time.time()
        n3 = [int(fn(np.random.default_rng(200 + s).uniform(0, 100, (13103, 3)), 4000).sum()) for s in range(5)]
        n2 = [int(fn(np.random.default_rng(5000 + 97 * 8000 + s).uniform(0, 100, (8000, 2)), 400).sum())
              for s in range(10)]
        ramp = [100 * fn(ramp2d(8000, np.random.default_rng(2000 + s)), 400).mean() for s in range(3)]
        f1 = {}
        for tag, bgf, s0 in (("uniform", poisson2d, 3000), ("ramp", ramp2d, 4000)):
            cs, ps = [], []
            for s in range(3):
                X, truth = clusters2d(np.random.default_rng(s0 + s), bgf)
                sc = B.score(fn(X, 400), truth); cs.append(sc["completeness"]); ps.append(sc["purity"])
            c, p = np.mean(cs), np.mean(ps); f1[tag] = float(2 * c * p / (c + p))
        res[name] = dict(null3d_fields_any=int(np.sum(np.array(n3) > 0)), null3d_max=int(max(n3)),
                         null2d_fields_any=int(np.sum(np.array(n2) > 0)), null2d_max=int(max(n2)),
                         ramp_pct=float(np.mean(ramp)), f1_2d_uniform=f1["uniform"], f1_2d_ramp=f1["ramp"])
        v = res[name]
        log(f"  {name:20s} nulls 3D {v['null3d_fields_any']}/5 (max {v['null3d_max']})  2D {v['null2d_fields_any']}/10"
            f" (max {v['null2d_max']})  ramp {v['ramp_pct']:.2f}%  F1 2D uniform {100*v['f1_2d_uniform']:.1f}%"
            f"  2D ramp {100*v['f1_2d_ramp']:.1f}%   ({time.time()-t0:.0f} s)")
    OUT["guards"] = res


def clipped(X, k_bg, qref=0.75, n_iter=4, k=K):
    """Clipped reference: every object keeps its k-NN radius measured on the
    FULL data, but objects already detected are excluded from the set whose
    qref-quantile forms the reference -- the background statistic is clipped,
    not the background itself, so the background density is never depleted.
    The analogue of a sigma-clipped background. Identical to lodestar() when
    nothing is detected.
    """
    X = np.asarray(X, float)
    D = X.shape[1]
    res = lodestar(X, k=tuple(k), k_bg=k_bg, qref=qref)
    det = res.any_detected.copy()
    _, idx = cKDTree(X).query(X, k=k_bg + 1, workers=-1)
    idx = idx[:, 1:]
    Mk = gamma_dist.ppf(qref, k.astype(float))
    hist = [int(det.sum())]
    p = res.p
    u = Mk[None, :] * (res.r_k / res.r_ref) ** D
    for _ in range(n_iter):
        keep = ~det[idx]                                   # neighbours not yet detected
        r_ref = np.empty_like(res.r_k)
        for i in range(len(k)):
            v = np.where(keep, res.r_k[idx, i], np.nan)
            r_ref[:, i] = np.nanquantile(v, qref, axis=1)
        u = Mk[None, :] * (res.r_k / r_ref) ** D
        p = gammainc(k[None, :].astype(float), u)
        new, _ = decide(p, 0.01, "bonferroni")
        hist.append(int(new.sum()))
        if np.array_equal(new, det):
            break
        det = new
    return det, hist, p, u


def stage_clipped():
    log("\n3. CLIPPED REFERENCE -- the corrected form of masking")
    rows, hists = [], []
    for seed in range(300, 304):
        X, lab, cen = gen3d(seed)
        d, h, *_ = clipped(X, 4000); rows.append(summarise(d, lab, X, cen)); hists.append(h)
    a = aggregate(rows)
    fn = lambda X, kb: clipped(X, kb)[0]
    n3 = [int(fn(np.random.default_rng(200 + s).uniform(0, 100, (13103, 3)), 4000).sum()) for s in range(5)]
    n2 = [int(fn(np.random.default_rng(5000 + 97 * 8000 + s).uniform(0, 100, (8000, 2)), 400).sum()) for s in range(10)]
    ramp = [100 * fn(ramp2d(8000, np.random.default_rng(2000 + s)), 400).mean() for s in range(3)]
    f1 = {}
    for tag, bgf, s0 in (("uniform", poisson2d, 3000), ("ramp", ramp2d, 4000)):
        cs, ps = [], []
        for s in range(3):
            X, truth = clusters2d(np.random.default_rng(s0 + s), bgf)
            sc = B.score(fn(X, 400), truth); cs.append(sc["completeness"]); ps.append(sc["purity"])
        c, pp = np.mean(cs), np.mean(ps); f1[tag] = float(2 * c * pp / (c + pp))
    OUT["clipped"] = dict(bench3d=a, iterations=hists, null3d_fields_any=int(np.sum(np.array(n3) > 0)),
                          null3d_max=int(max(n3)), null2d_fields_any=int(np.sum(np.array(n2) > 0)),
                          null2d_max=int(max(n2)), ramp_pct=float(np.mean(ramp)),
                          f1_2d_uniform=f1["uniform"], f1_2d_ramp=f1["ramp"])
    v = OUT["clipped"]
    log(f"  3D benchmark: compl {100*a['completeness']:.1f}%  purity {100*a['purity']:.1f}%  F1 {100*a['f1']:.1f}%"
        f"   per cluster " + " ".join(f"{100*x:.0f}" for x in a["per_cluster"]))
    log(f"  radial: " + " ".join(f"{k}: {100*x:.1f}%" for k, x in a["radial"].items()))
    log(f"  iterations: {hists}")
    log(f"  nulls 3D {v['null3d_fields_any']}/5 (max {v['null3d_max']})  2D {v['null2d_fields_any']}/10 (max {v['null2d_max']})"
        f"  ramp {v['ramp_pct']:.2f}%  F1 2D uniform {100*v['f1_2d_uniform']:.1f}%  2D ramp {100*v['f1_2d_ramp']:.1f}%")


if __name__ == "__main__":
    t0 = time.time()
    stage_3d()
    (DATA / "results_why3d.json").write_text(json.dumps(OUT, indent=2))
    stage_guards()
    (DATA / "results_why3d.json").write_text(json.dumps(OUT, indent=2))
    stage_clipped()
    (DATA / "results_why3d.json").write_text(json.dumps(OUT, indent=2))
    log(f"\nwrote data/results_why3d.json ({(time.time()-t0)/60:.1f} min)")
