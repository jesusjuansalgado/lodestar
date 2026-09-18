"""
Held-out validation (referee report 1: major concern 3 and comment 4.3).

The configuration of Sect. 2.4 (q_ref = 0.75, k <= 32) was chosen on the
calibration fields: the 3D Sco-Cen-like benchmark (seeds 300-303), the
six-cluster 2D fields (seeds 3000-3002 on a uniform background, 4000-4002 on
the 3.1x ramp) and matched Poisson nulls.  Nothing here reuses them.

Held-out fields are drawn from generator families that were never looked at
while choosing anything:

  background   uniform | 3x linear ramp | patchy (3x sinusoidal modulation)
  profile      Gaussian | Plummer | filament (Gaussian, axis ratio 4)
  membership   N = 20 ... 320 (2D), 40 ... 640 (3D)
  contrast     central density / local background = 3, 10, 30, 100

eight clusters per field, 2D and 3D.  LODESTAR is run FROZEN: the default
configuration, with k_bg set by the rule of Sect. 2.4 (about three times
the richest structure) rather than tuned, with and without the border
correction for the field's box.  The competitors are given the
advantage instead: INDICATE's threshold and HDBSCAN's two parameters are
tuned for F1 on the calibration fields and then applied here unchanged,
alongside their defaults.

Output: per-cluster completeness (for performance curves against contrast,
membership and profile) and per-field completeness / purity / F1, to
data/results_heldout.json.

    S2D2_PATH=/path/to/S2D2 python scripts/heldout_validation.py    # ~30 min
"""
import json
import time
import warnings

import numpy as np

import baselines as B
from compare_methods import bench3d, clusters2d, poisson2d, ramp2d
from lodestar import BoxWindow, lodestar
from lodestar.indicate import control_field, indicate, random_threshold
from lodestar.paths import DATA

warnings.filterwarnings("ignore")
K = (4, 8, 16, 32)
L = 100.0
N_GRID = {2: (20, 40, 80, 160, 320), 3: (40, 80, 160, 320, 640)}
C_GRID = (3, 10, 30, 100)
PROFILES = ("gauss", "plummer", "filament")
BACKGROUNDS = ("uniform", "ramp", "patchy")
N_BG = {2: 6000, 3: 7000}
N_FIELDS = {2: 16, 3: 6}              # per background
HDB_GRID = [(m, s) for m in (10, 20, 40, 80) for s in (5, 10, 20)]
IND_MULT = np.round(np.arange(0.6, 2.61, 0.1), 2)
#: the k_bg rule of Sect. 2.4: about three times the richest structure
KBG_RULE = {2: 1000, 3: 2000}
OUT = {}


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ generators
def bg_density(kind, X):
    if kind == "uniform":
        return np.ones(len(X))
    if kind == "ramp":                                   # 3x from x = 0 to x = L
        return 0.5 + X[:, 0] / L
    s = np.prod(np.sin(2 * np.pi * X / 50.0), axis=1)    # 3x between troughs and peaks
    return 1.0 + 0.5 * s


def background(kind, n, D, rng):
    out = np.empty((0, D))
    fmax = 1.5
    while len(out) < n:
        X = rng.uniform(0, L, (3 * n, D))
        keep = rng.uniform(0, fmax, len(X)) < bg_density(kind, X)
        out = np.vstack([out, X[keep]])
    return out[:n]


def mean_bg_density(kind, D, n):
    """Background number density at a point, per unit volume, for each point."""
    norm = {"uniform": 1.0, "ramp": 1.0, "patchy": 1.0}[kind]   # all three average to 1
    return lambda X: n / L ** D * bg_density(kind, X) / norm


def cluster(profile, N, c, rho, D, rng):
    """N members with central density c * rho."""
    if profile == "plummer":
        a = (N / (np.pi * c * rho)) ** 0.5 if D == 2 else (3 * N / (4 * np.pi * c * rho)) ** (1 / 3)
        u = rng.uniform(0, 1, 3 * N)
        r = a / np.sqrt(u ** (-2 / 3) - 1)
        v = rng.normal(size=(3 * N, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
        Z = (v * r[:, None])[r < 10 * a][:N, :D]       # projected for D = 2
        return Z, a
    sig = (N / ((2 * np.pi) ** (D / 2) * c * rho)) ** (1 / D)
    Z = rng.normal(size=(N, D)) * sig
    if profile == "filament":                           # axis ratio 4, same central density
        s = np.full(D, 4.0 ** (-1 / D)); s[0] = 4.0 ** ((D - 1) / D)
        Q, _ = np.linalg.qr(rng.normal(size=(D, D)))
        Z = (Z * s) @ Q.T
    return Z, sig


def heldout_field(D, bgkind, rng):
    bg = background(bgkind, N_BG[D], D, rng)
    rho = mean_bg_density(bgkind, D, N_BG[D])
    cen = []
    while len(cen) < 8:
        c = rng.uniform(15, 85, D)
        if all(np.linalg.norm(c - q) > (14 if D == 2 else 20) for q in cen):
            cen.append(c)
    X, lab, meta = [bg], [np.full(len(bg), -1)], []
    for i, c in enumerate(cen):
        prof = PROFILES[rng.integers(len(PROFILES))]
        N = int(rng.choice(N_GRID[D])); con = float(rng.choice(C_GRID))
        Z, size = cluster(prof, N, con, float(rho(c[None])[0]), D, rng)
        P = c + Z
        ok = np.all((P >= 0) & (P <= L), axis=1)
        X.append(P[ok]); lab.append(np.full(ok.sum(), i))
        meta.append(dict(profile=prof, N=N, contrast=con, size=float(size)))
    return np.vstack(X), np.concatenate(lab), meta


# ------------------------------------------------------------------ methods
def indicate_parts(X, nreal=20, seed=0):
    b = np.column_stack([X.min(0), X.max(0)])
    ctrl, _ = control_field(b, len(X))
    I = indicate(X, N=5, control=ctrl)
    Isig, _ = random_threshold(len(X), b, N=5, nreal=nreal, control=ctrl, seed=seed)
    return I, Isig


def run_methods(X, D, tuned):
    f = {}
    kb = KBG_RULE[D]
    f["LODESTAR"] = lodestar(X, k=K, k_bg=kb).any_detected
    f["LODESTAR (border)"] = lodestar(X, k=K, k_bg=kb, window=BoxWindow([0] * D, [L] * D)).any_detected
    f["LODESTAR k_bg/2"] = lodestar(X, k=K, k_bg=kb // 2).any_detected
    f["LODESTAR 2k_bg"] = lodestar(X, k=K, k_bg=2 * kb).any_detected
    I, Isig = indicate_parts(X)
    f["INDICATE"] = I > Isig
    f["INDICATE (tuned)"] = I > tuned["ind"][D] * Isig
    f["HDBSCAN (40,10)"] = B.hdbscan_flags(X, 40, 10)[0]
    f["HDBSCAN (tuned)"] = B.hdbscan_flags(X, *tuned["hdb"][D])[0]
    f["naive k-NN (x2)"] = B.naive_adaptive(X, k=10, k_bg=kb, ratio=2.0)[0]
    f["grid 4x4 (5sig)"] = B.grid_background(X, g=4)
    f["global (5sig)"] = B.grid_background(X, g=1)
    s = B.s2d2(X)
    f["S2D2"] = s["labels"] >= 0
    if not s["ran"]:
        f["S2D2 (forced)"] = B.s2d2(X, force=True, q=s["q"])["labels"] >= 0
    else:
        f["S2D2 (forced)"] = f["S2D2"]
    return f


# ------------------------------------------------------------------ tuning on calibration
def calibration_fields():
    """The fields Sect. 2.4 and Sect. 4 were developed on -- tuning only."""
    fl = {2: [], 3: []}
    for s in range(3):
        fl[2].append(clusters2d(np.random.default_rng(3000 + s), poisson2d))
        fl[2].append(clusters2d(np.random.default_rng(4000 + s), ramp2d))
    for s in range(300, 304):
        X, truth, _ = bench3d(s)
        fl[3].append((X, truth))
    return fl


def tune():
    log("TUNING the competitors on the calibration fields (for F1)")
    fl = calibration_fields()
    tuned = {"ind": {}, "hdb": {}}
    for D in (2, 3):
        parts = [(indicate_parts(X), truth) for X, truth in fl[D]]
        f1 = {m: np.mean([B.score(I > m * Isig, t)["f1"] for (I, Isig), t in parts]) for m in IND_MULT}
        tuned["ind"][D] = float(max(f1, key=f1.get))
        h = {}
        for ms in HDB_GRID:
            h[ms] = np.mean([B.score(B.hdbscan_flags(X, *ms)[0], t)["f1"] for X, t in fl[D]])
        tuned["hdb"][D] = tuple(int(v) for v in max(h, key=h.get))
        log(f"  {D}D: INDICATE threshold x{tuned['ind'][D]:.1f} (F1 {100*f1[tuned['ind'][D]]:.1f}%, "
            f"x1.0: {100*f1[1.0]:.1f}%);  HDBSCAN {tuned['hdb'][D]} (F1 {100*max(h.values()):.1f}%, "
            f"(40,10): {100*h[(40, 10)]:.1f}%)")
    OUT["tuned"] = {"indicate_mult": {str(k): v for k, v in tuned["ind"].items()},
                    "hdbscan": {str(k): list(v) for k, v in tuned["hdb"].items()}}
    return tuned


# ------------------------------------------------------------------ held-out run
def main():
    t0 = time.time()
    tuned = tune()
    clusters, fields = [], []
    for D in (2, 3):
        for bi, bgk in enumerate(BACKGROUNDS):
            t1 = time.time()
            for s in range(N_FIELDS[D]):
                rng = np.random.default_rng(50_000 + 1000 * D + 100 * bi + s)
                X, lab, meta = heldout_field(D, bgk, rng)
                f = run_methods(X, D, tuned)
                truth = lab >= 0
                row = dict(D=D, background=bgk, seed=s, n=int(len(X)))
                for m, v in f.items():
                    row[m] = B.score(v, truth)
                fields.append(row)
                for i, mt in enumerate(meta):
                    mm = lab == i
                    rec = dict(D=D, background=bgk, **mt, n_in=int(mm.sum()))
                    rec.update({m: float(v[mm].mean()) if mm.any() else float("nan") for m, v in f.items()})
                    clusters.append(rec)
            log(f"  {D}D {bgk:8s}: {N_FIELDS[D]} fields ({time.time()-t1:.0f} s)")
    OUT["fields"] = fields
    OUT["clusters"] = clusters
    methods = [k for k in fields[0] if k not in ("D", "background", "seed", "n")]
    summ = {}
    for D in (2, 3):
        for bgk in BACKGROUNDS + ("all",):
            rows = [r for r in fields if r["D"] == D and (bgk == "all" or r["background"] == bgk)]
            summ[f"{D}D {bgk}"] = {m: {k: float(np.mean([r[m][k] for r in rows]))
                                       for k in ("completeness", "purity", "f1")} for m in methods}
    OUT["summary"] = summ
    log(f"\n{'':22s}" + "".join(f"{k:>16s}" for k in summ))
    for m in methods:
        log(f"  {m:20s}" + "".join(f"  {100*summ[k][m]['completeness']:4.0f}/{100*summ[k][m]['purity']:3.0f}/"
                                   f"{100*summ[k][m]['f1']:3.0f}" for k in summ))
    # completeness against contrast, per N, for LODESTAR and the tuned competitors
    curves = {}
    for D in (2, 3):
        for m in ("LODESTAR", "LODESTAR (border)", "INDICATE", "INDICATE (tuned)",
                  "HDBSCAN (tuned)", "S2D2 (forced)"):
            curves[f"{D}D {m}"] = {str(c): float(np.nanmean([r[m] for r in clusters
                                                               if r["D"] == D and r["contrast"] == c]))
                                   for c in C_GRID}
    OUT["curves_contrast"] = curves
    log("\ncompleteness against contrast (all N, profiles, backgrounds):")
    for k, v in curves.items():
        log(f"  {k:24s} " + "  ".join(f"c={c}: {100*x:5.1f}%" for c, x in v.items()))
    out = DATA / "results_heldout.json"
    out.write_text(json.dumps(OUT, indent=1, default=float))
    log(f"\nwrote {out} ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
