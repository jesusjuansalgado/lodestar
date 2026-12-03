"""
Sco-Cen core splitting: is a split SigMA group more than one structure?

At DR3, single-linkage at 2 pc on the LODESTAR detections splits eight SigMA
groups into two or more cores of >= 15 stars (scripts/scocen_followup.py;
sigma Cen into 4, phi Lup into 5). SigMA itself kept each as one group: its
mode-merging step judged the density dips between them not significant. This
script turns the visual split into a test of that judgement.

Null hypothesis, per group: the members are ONE smooth component -- what SigMA's
merging accepted -- with the group's own mean and covariance, the covariance
deconvolved of the measurement errors. Two shapes bracket "smooth":

  gauss    a 3D Gaussian (centrally concentrated)
  tophat   a uniform ellipsoid with the same covariance (the flattest unimodal
           shape; at a fixed linking length it fragments most easily)

Each mock draws the group's N members from the null, gives them the real
members' parallax errors (randomly reassigned), perturbs them along the line of
sight, puts them back into the otherwise unchanged Sco-Cen field, and runs the
same pipeline as the data: LODESTAR on the full field (k=4..32, k_bg=4000,
qref=0.75, q=0.01), single-linkage at 2 pc on the group's detected members,
cores >= 15 stars. Only the tested group is replaced, so its surroundings and
the background reference stay real.

Statistic: the size of the second-largest core (0 if the group stays whole).
p = (1 + #{null >= observed}) / (1 + n_mocks). A split counts as real if it
passes both nulls after Benjamini-Hochberg across the tested groups (q < 0.05).

The test runs on the DR3/DR4 common stars (dr4_compare.load_scocen), at DR3
and at DR4, so a split that is instrumental should lose significance as the
errors fall while a real one should keep or gain it. The statistic is computed
on single-run detections, the same for data and mocks; the published count
(detections with resampling stability > 0.5) is reported alongside.

    python scripts/core_split_test.py [n_mocks]       # default 100; resumes
    -> data/results_core_split.json
"""
import json
import sys
import time
import warnings

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from lodestar import lodestar, lodestar_resampled
from lodestar.paths import DATA

import dr4_compare as dc

warnings.filterwarnings("ignore")
K, KBG, QREF, Q = (4, 8, 16, 32), 4000, 0.75, 0.01
LINK_PC, MIN_CORE, MIN_DET = 2.0, 15, 40
NULLS = ("gauss", "tophat")
OUT = DATA / "results_core_split.json"
CACHE = DATA / "core_split_cache.json"


def log(*a):
    print(*a, flush=True)


def cores(P):
    """Sizes of the single-linkage cores (>= MIN_CORE), largest first."""
    if len(P) < 2:
        return []
    pr = cKDTree(P).query_pairs(LINK_PC, output_type="ndarray")
    g = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(P),) * 2)
    _, cc = connected_components(g, directed=False)
    sz = sorted((int(s) for s in np.bincount(cc)), reverse=True)
    return [s for s in sz if s >= MIN_CORE]


def second(sz):
    return sz[1] if len(sz) > 1 else 0


def detect(XYZ):
    return lodestar(XYZ, k=K, k_bg=KBG, q=Q, qref=QREF).any_detected


def null_model(P, plx, eplx):
    """Mean and error-deconvolved covariance (Cholesky factor) of a group."""
    d = np.linalg.norm(P, axis=1)
    u = P / d[:, None]
    sd = d ** 2 * eplx / 1000.0                      # pc, along the line of sight
    E = np.einsum("i,ij,ik->jk", sd ** 2, u, u) / len(P)
    C = np.cov(P.T) - E
    w, V = np.linalg.eigh(C)
    w = np.clip(w, 0.05 ** 2, None)                  # a degenerate axis stays 5 cm, not negative
    return P.mean(0), V @ np.diag(np.sqrt(w))


def draw(kind, mu, L, n, rng):
    if kind == "gauss":
        z = rng.normal(size=(n, 3))
    else:                                            # uniform in the unit ball, scaled to unit variance
        z = rng.normal(size=(n, 3))
        z /= np.linalg.norm(z, axis=1)[:, None]
        z *= rng.uniform(size=(n, 1)) ** (1 / 3) * np.sqrt(5.0)
    return mu + z @ L.T


def observe(Y, eplx, rng):
    """Put true positions Y through the parallax errors (randomly reassigned)."""
    d = np.linalg.norm(Y, axis=1)
    e = rng.permutation(eplx)
    plx = 1000.0 / d + rng.normal(0, e)
    return Y / d[:, None] * (1000.0 / np.clip(plx, 0.5, None))[:, None]


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.clip(q, 0, 1)
    return out


def main(n_mocks):
    S = dc.load_scocen()
    groups = S["groups"]
    rel = {"DR3": (S["XYZ3"], S["plx3"], S["eplx3"]), "DR4": (S["XYZ4"], S["plx4"], S["eplx4"])}
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}

    # observed: single-run detections (the test statistic) and the stable count (as published)
    obs, det_by = {}, {}
    for r, (XYZ, plx, eplx) in rel.items():
        t0 = time.time()
        det = detect(XYZ)
        d = np.linalg.norm(XYZ, axis=1)
        unit = XYZ / d[:, None]
        mc = lodestar_resampled(lambda g: unit * (1000.0 / np.clip(plx + g.normal(0, eplx), 0.5, None))[:, None],
                                n_draws=dc.N_DRAWS, k=K, k_bg=KBG, q=Q, qref=QREF, seed=2)
        stab = mc["stability"]
        det_by[r] = det
        obs[r] = {}
        for g in np.unique(groups):
            m = groups == g
            if (m & det).sum() < MIN_DET:
                continue
            obs[r][g] = dict(n=int(m.sum()), n_det=int((m & det).sum()),
                             sizes=cores(XYZ[m & det]), sizes_stable=cores(XYZ[m & det & (stab > 0.5)]))
        log(f"{r}: observed in {time.time() - t0:.0f} s")

    tested = sorted({g for r in obs for g, v in obs[r].items() if len(v["sizes"]) >= 2 or len(v["sizes_stable"]) >= 2},
                    key=lambda g: -int((groups == g).sum()))
    log(f"tested groups (split at DR3 or DR4, single-run or stable): {len(tested)}")
    for g in tested:
        log(f"  {g:24s} N={int((groups == g).sum()):5d}   " + "   ".join(
            f"{r}: {obs[r].get(g, {}).get('sizes', '-')} (stable {obs[r].get(g, {}).get('sizes_stable', '-')})"
            for r in rel))

    res = {}
    for r, (XYZ, plx, eplx) in rel.items():
        res[r] = {}
        for gi, g in enumerate(tested):
            m = np.flatnonzero(groups == g)
            mu, L = null_model(XYZ[m], plx[m], eplx[m])
            T_obs = second(obs[r][g]["sizes"]) if g in obs[r] else 0
            res[r][g] = dict(observed=obs[r].get(g), T_obs=T_obs,
                             sigma_axes_pc=[float(x) for x in np.sort(np.linalg.norm(L, axis=0))[::-1]])
            for kind in NULLS:
                key = f"{r}|{g}|{kind}"
                T = cache.get(key, [])
                t0 = time.time()
                while len(T) < n_mocks:
                    rng = np.random.default_rng([gi, NULLS.index(kind), int(r[-1]), len(T)])
                    Y = observe(draw(kind, mu, L, len(m), rng), eplx[m], rng)
                    X = XYZ.copy()
                    X[m] = Y
                    det = detect(X)
                    T.append(second(cores(X[m][det[m]])))
                    if len(T) % 10 == 0:
                        cache[key] = T
                        CACHE.write_text(json.dumps(cache))
                cache[key] = T
                CACHE.write_text(json.dumps(cache))
                T = np.asarray(T[:n_mocks])
                p = (1 + (T >= T_obs).sum()) / (1 + len(T)) if T_obs > 0 else 1.0
                res[r][g][kind] = dict(p=float(p), n_mocks=int(len(T)), frac_split=float((T > 0).mean()),
                                       T_q50=float(np.median(T)), T_q95=float(np.percentile(T, 95)),
                                       T_max=int(T.max()))
                log(f"  {r} {g:24s} {kind:6s} T_obs={T_obs:4d}  null: split {100 * (T > 0).mean():5.1f}%"
                    f"  median {np.median(T):5.1f}  95% {np.percentile(T, 95):5.1f}  max {T.max():4d}"
                    f"   p={p:.3f}   ({time.time() - t0:.0f} s)")
        for kind in NULLS:
            q = bh([res[r][g][kind]["p"] for g in tested])
            for g, qq in zip(tested, q):
                res[r][g][kind]["q_bh"] = float(qq)
        for g in tested:
            res[r][g]["significant"] = bool(all(res[r][g][k]["q_bh"] < 0.05 for k in NULLS))
        sig = [g for g in tested if res[r][g]["significant"]]
        log(f"{r}: {len(sig)} of {len(tested)} splits significant under both nulls (BH q < 0.05): {sig}")

    OUT.write_text(json.dumps(dict(
        n_mocks=n_mocks, link_pc=LINK_PC, min_core=MIN_CORE, min_det=MIN_DET, k=list(K), k_bg=KBG,
        qref=QREF, q=Q, nulls=list(NULLS), n_common=int(len(groups)), tested=tested, results=res), indent=2))
    log(f"wrote {OUT}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
