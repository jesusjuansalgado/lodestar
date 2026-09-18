"""
Null calibration of the complete procedure (referee report 1: major concern 1
and comment 4.1).

A -- WHY the p-value is not exact, and by how much.  Under a homogeneous
     Poisson process of known intensity lambda, X = lambda V_D r_k^D is exactly
     Gamma(k, 1).  LODESTAR does not know lambda: it estimates it from the
     q_ref quantile of the neighbours' r_k, so u = X exp(-eps) with
     eps = log(Qhat / M_k).  The p-value is exact only conditionally on eps = 0.
     If eps were independent of X,
         P(p <= alpha) = E[ G_k(G_k^{-1}(alpha) e^eps) ]  ->  alpha E[e^(k eps)],
     a tail inflation growing like exp(k^2 sd_eps^2 / 2).  On PERIODIC Poisson
     fields there are no edges and lambda is known, so eps is observed directly
     and the prediction can be checked against the realised tail.

B -- the complete procedure (Bonferroni over scales, then BH) on bounded
     fields: the realised family-wise error rate -- the fraction of null fields
     with ANY discovery -- against the nominal q from 0.01 to 0.5.  Under the
     global null BH with independent p-values has FWER = q exactly.

C -- a broader null suite in the configurations used in the paper: holes,
     irregular footprints, patchy completeness, steep ramps, heliocentric
     cones, line-of-sight smearing, and sharp density steps -- each field run
     as it stands and with the border-corrected reference of lodestar.window.

    python scripts/null_calibration.py            # ~25 min on 11 cores
"""
import json
import time
import warnings

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.special import gammainc, gammaincinv
from scipy.stats import gamma as gamma_dist

from lodestar import BoxWindow, MaskWindow, lodestar
from lodestar.lodestar import _reference, ball_volume
from lodestar.paths import DATA

warnings.filterwarnings("ignore")
K = np.array([4, 8, 16, 32])
QREF = 0.75
ALPHAS = np.array([1e-1, 1e-2, 1e-3, 1e-4, 1e-5])
QS = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
OUT = {}

#: the four configurations the paper actually runs
CONFIGS = {
    "2D n=8000 kbg=400":   dict(D=2, n=8000, k_bg=400),     # synthetic 2D benchmark
    "2D n=2790 kbg=800":   dict(D=2, n=2790, k_bg=800),     # Carina
    "3D n=5512 kbg=2500":  dict(D=3, n=5512, k_bg=2500),    # Orion
    "3D n=13103 kbg=4000": dict(D=3, n=13103, k_bg=4000),   # Sco-Cen
}


def log(*a):
    print(*a, flush=True)


# ============================================================ A. the theory
def periodic_fields(D, n, k_bg, n_fields, seed0):
    """eps, X and p for every object of n_fields periodic Poisson fields."""
    L = 100.0
    lam, VD = n / L ** D, ball_volume(D)
    M = gamma_dist.ppf(QREF, K.astype(float))
    E, Xs, P = [], [], []
    for s in range(n_fields):
        X = np.random.default_rng(seed0 + s).uniform(0, L, (n, D))
        tree = cKDTree(X, boxsize=L)
        r_k = tree.query(X, k=[int(k) + 1 for k in K], workers=-1)[0]
        r_ref, _, _ = _reference(tree, X, r_k, k_bg, QREF)
        E.append(np.log(lam * VD * r_ref ** D / M))
        Xs.append(lam * VD * r_k ** D)
        P.append(gammainc(K.astype(float), M * (r_k / r_ref) ** D))
    return np.vstack(E), np.vstack(Xs), np.vstack(P)


def stage_theory(n_obj=600_000):
    log("\nA. THE REFERENCE ESTIMATE AND THE TAIL (periodic Poisson, no edges)")
    res = {}
    for tag, c in CONFIGS.items():
        t0 = time.time()
        nf = int(np.ceil(n_obj / c["n"]))
        E, Xs, P = periodic_fields(c["D"], c["n"], c["k_bg"], nf, 30_000)
        M = gamma_dist.ppf(QREF, K.astype(float))
        f = gamma_dist.pdf(M, K.astype(float))
        rows = {}
        for i, k in enumerate(K):
            e, p = E[:, i], P[:, i]
            sd = float(e.std())
            n_eff = QREF * (1 - QREF) / (f[i] ** 2 * M[i] ** 2 * sd ** 2)
            meas, pred = [], []
            for a in ALPHAS:
                meas.append(float(np.mean(p <= a) / a))
                x_a = gammaincinv(float(k), a)
                pred.append(float(np.mean(gammainc(float(k), x_a * np.exp(e))) / a))
            rows[int(k)] = dict(mu_eps=float(e.mean()), sd_eps=sd, n_eff=float(n_eff),
                                corr=float(np.corrcoef(np.log(Xs[:, i]), e)[0, 1]),
                                infl_limit=float(np.mean(np.exp(k * e))),
                                measured=meas, predicted=pred,
                                counts=[int(np.sum(p <= a)) for a in ALPHAS])
        p_obj = np.minimum(1, len(K) * P.min(1))
        obj = [float(np.mean(p_obj <= a) / a) for a in ALPHAS]
        res[tag] = dict(n_objects=int(len(P)), n_fields=nf, per_k=rows, per_object=obj)
        log(f"  {tag}   {len(P)} objects, {nf} fields ({time.time()-t0:.0f} s)")
        log(f"     k   mu_eps  sd_eps  n_eff/k_bg  corr(logX,eps)   P(p<=a)/a measured"
            f" [predicted if independent] at a = 1e-2 .. 1e-5")
        for k, r in rows.items():
            cells = "  ".join(f"{m:5.2f} [{q:5.2f}]" for m, q in zip(r["measured"][1:], r["predicted"][1:]))
            log(f"    {k:2d}  {r['mu_eps']:+.4f}  {r['sd_eps']:.4f}   {r['n_eff']/c['k_bg']:6.3f}"
                f"        {r['corr']:+.3f}        {cells}")
        log(f"    per-object (Bonferroni) P(p<=a)/a: " + "  ".join(f"{v:5.2f}" for v in obj[1:]))
    OUT["theory"] = res


# ============================================================ C. null geometries
# every generator returns (X, window): the points and the survey window they
# were drawn in, so each field can be run with and without border correction
def box(D):
    return BoxWindow([0] * D, [100] * D)


def rejection(rng, n, D, accept, L=100.0):
    out = np.empty((0, D))
    while len(out) < n:
        X = rng.uniform(0, L, (4 * n, D))
        out = np.vstack([out, X[accept(X)]])
    return out[:n]


def density_sample(rng, n, D, rho, rho_max):
    """Inhomogeneous Poisson by thinning; rho(X) <= rho_max."""
    return rejection(rng, n, D, lambda X: rng.uniform(0, rho_max, len(X)) < rho(X))


def uniform(rng, n, D):
    return rng.uniform(0, 100, (n, D)), box(D)


def _grid_window(inside, D, g):
    """MaskWindow for a boolean function of position, on a g^D grid."""
    c = (np.arange(g) + 0.5) * 100 / g
    pts = np.stack(np.meshgrid(*([c] * D), indexing="ij"), -1).reshape(-1, D)
    return MaskWindow(inside(pts).reshape((g,) * D), [0] * D, [100] * D)


def holes(rng, n, D):
    nh = 6 if D == 2 else 5
    cen = rng.uniform(15, 85, (nh, D))
    rad = rng.uniform(6, 12, nh) if D == 2 else rng.uniform(10, 16, nh)
    def ok(X):
        return np.all(np.linalg.norm(X[:, None, :] - cen[None], axis=2) > rad[None], axis=1)
    return rejection(rng, n, D, ok), _grid_window(ok, D, 256 if D == 2 else 96)


def footprint(frac):
    """Irregular, multiply connected footprint: the top `frac` of a smoothed
    random field. frac = 0.5 is ragged; frac = 0.2 is islands and necks."""
    def gen(rng, n, D):
        g = 128 if D == 2 else 48
        F = gaussian_filter(rng.normal(size=(g,) * D), sigma=g * 0.12, mode="wrap")
        F = F > np.quantile(F, 1 - frac)
        def ok(X):
            idx = np.minimum((X / 100 * g).astype(int), g - 1)
            return F[tuple(idx.T)]
        return rejection(rng, n, D, ok), MaskWindow(F, [0] * D, [100] * D)
    return gen


def patchy(rng, n, D):
    """Smooth completeness pattern varying 4x on a 25-unit half-wavelength."""
    def rho(X):
        s = np.prod(np.sin(2 * np.pi * X / 50), axis=1)
        return 0.25 + 0.75 * (1 + s) / 2
    return density_sample(rng, n, D, rho, 1.0), box(D)


def ramp10(rng, n, D):
    return density_sample(rng, n, D, lambda X: 1 + 9 * X[:, 0] / 100, 10.0), box(D)


def step(ratio):
    def gen(rng, n, D):
        return density_sample(rng, n, D, lambda X: np.where(X[:, 0] > 50, ratio, 1.0), ratio), box(D)
    return gen


class ConeWindow:
    """A circular cone about +z from the origin, between radii r_lo and r_hi."""

    def __init__(self, half_deg, r_lo, r_hi):
        self.half, self.r_lo, self.r_hi = np.radians(half_deg), r_lo, r_hi

    def distance(self, X):
        r = np.linalg.norm(X, axis=1)
        th = np.arccos(np.clip(X[:, 2] / r, -1, 1))
        out = np.minimum(np.minimum(r - self.r_lo, self.r_hi - r),
                         r * np.sin(np.clip(self.half - th, 0, np.pi / 2)))
        return np.maximum(out, 0.0)


def cone(half_deg, r_lo, r_hi, sigma_d_at=None):
    """Uniform density in a heliocentric cone (observer at the origin) --
    the geometry of a parallax sample; optionally smeared along the line of
    sight with sigma_d = s0 (r / r0)^2, as a parallax error would."""
    def gen(rng, n, D):
        ca = np.cos(np.radians(half_deg))
        mu = rng.uniform(ca, 1, 3 * n)
        phi = rng.uniform(0, 2 * np.pi, 3 * n)
        r = (rng.uniform(r_lo ** 3, r_hi ** 3, 3 * n)) ** (1 / 3)
        s = np.sqrt(1 - mu ** 2)
        u = np.column_stack([s * np.cos(phi), s * np.sin(phi), mu])
        if sigma_d_at is not None:
            s0, r0 = sigma_d_at
            r = r + rng.normal(0, 1, len(r)) * s0 * (r / r0) ** 2
        return (u * r[:, None])[:n], ConeWindow(half_deg, r_lo, r_hi)
    return gen


def qmin_bh(p):
    """Smallest q at which BH makes at least one discovery: min_i p_(i) n / i."""
    ps = np.sort(p)
    return float(np.min(ps * len(ps) / np.arange(1, len(ps) + 1)))


def run_null(tag, gen, D, n, k_bg, n_fields, seed0, step_x=None):
    out = {}
    t0 = time.time()
    acc = {v: dict(qm=[], ndet=[], dist=[], lam=[]) for v in ("plain", "window")}
    for s in range(n_fields):
        rng = np.random.default_rng(seed0 + s)
        X, W = gen(rng, n, D)
        for v in acc:
            r = lodestar(X, k=tuple(K), k_bg=k_bg, q=0.01, qref=QREF,
                         window=W if v == "window" else None)
            a = acc[v]
            a["qm"].append(qmin_bh(r.p_object))
            a["ndet"].append(int(r.any_detected.sum()))
            a["lam"].append(float(np.median(r.Lambda[:, -1])))
            if step_x is not None and r.any_detected.any():
                a["dist"] += list(X[r.any_detected, 0] - step_x)
    for v, a in acc.items():
        qm = np.array(a["qm"])
        o = dict(n_fields=n_fields, fields_any_q01=int(np.sum(np.array(a["ndet"]) > 0)),
                 det_mean=float(np.mean(a["ndet"])), det_max=int(np.max(a["ndet"])),
                 fwer={f"{q:g}": float(np.mean(qm <= q)) for q in QS},
                 median_lambda32=float(np.mean(a["lam"])), qmin=[float(x) for x in qm])
        if step_x is not None and a["dist"]:
            d = np.array(a["dist"])
            o["step_offset"] = dict(median=float(np.median(d)), p05=float(np.percentile(d, 5)),
                                    p95=float(np.percentile(d, 95)))
        out[v] = o
    for v, o in out.items():
        log(f"    {tag if v == 'plain' else '':22s} {v:6s} {n_fields:3d} fields  any at q=0.01: "
            f"{o['fields_any_q01']:3d}  (mean {o['det_mean']:5.1f}, max {o['det_max']:3d})"
            f"   FWER at q=0.05/0.1/0.2: {o['fwer']['0.05']:.2f}/{o['fwer']['0.1']:.2f}/{o['fwer']['0.2']:.2f}"
            f"   med Lambda32 {o['median_lambda32']:+.3f}"
            + (f"   offset from step {o['step_offset']['median']:+.1f}"
               f" [{o['step_offset']['p05']:+.1f}, {o['step_offset']['p95']:+.1f}]"
               if "step_offset" in o else "")
            + (f"   ({time.time()-t0:.0f} s)" if v == "window" else ""))
    return out


def stage_suite():
    log("\nB+C. THE COMPLETE PROCEDURE ON BOUNDED NULL FIELDS, without and with border correction")
    suites = {
        "2D n=8000 kbg=400": [("box", uniform, 60), ("holes", holes, 20),
                              ("footprint 50%", footprint(0.5), 20),
                              ("footprint 20%", footprint(0.2), 20),
                              ("patchy completeness", patchy, 20), ("ramp 10x", ramp10, 20),
                              ("step 1.5x", step(1.5), 10), ("step 2x", step(2.0), 10),
                              ("step 3x", step(3.0), 10), ("step 5x", step(5.0), 10)],
        "2D n=2790 kbg=800": [("box", uniform, 100), ("holes", holes, 30),
                              ("footprint 50%", footprint(0.5), 30),
                              ("footprint 20%", footprint(0.2), 30),
                              ("ramp 10x", ramp10, 30)],
        "3D n=5512 kbg=2500": [("box", uniform, 30), ("holes", holes, 10),
                               ("footprint 50%", footprint(0.5), 10),
                               ("footprint 20%", footprint(0.2), 10),
                               ("ramp 10x", ramp10, 10),
                               ("cone 12deg 250-520pc", cone(12, 250, 520), 10),
                               ("cone + LOS smearing", cone(12, 250, 520, (6.0, 360.0)), 10)],
        "3D n=13103 kbg=4000": [("box", uniform, 30), ("holes", holes, 8),
                                ("footprint 50%", footprint(0.5), 8),
                                ("footprint 20%", footprint(0.2), 8),
                                ("ramp 10x", ramp10, 8),
                                ("cone 35deg 50-250pc", cone(35, 50, 250), 8),
                                ("cone + LOS smearing", cone(35, 50, 250, (1.0, 140.0)), 8)],
    }
    res = {}
    for ci, (tag, lst) in enumerate(suites.items()):
        c = CONFIGS[tag]
        log(f"  {tag}")
        res[tag] = {}
        for ni, (name, gen, nf) in enumerate(lst):
            res[tag][name] = run_null(name, gen, c["D"], c["n"], c["k_bg"], nf,
                                      40_000 + 1000 * ci + 100 * ni,
                                      step_x=50.0 if name.startswith("step") else None)
    # the realised FWER against nominal, pooled over every box field
    tags = list(suites)
    for v in ("plain", "window"):
        pooled = np.concatenate([res[t]["box"][v]["qmin"] for t in tags])
        res[f"box_pooled_{v}"] = dict(n_fields=int(len(pooled)),
                                      fwer={f"{q:g}": float(np.mean(pooled <= q)) for q in QS})
        log(f"  pooled box fields, {v:6s}: " + "  ".join(f"q={q:g}: {np.mean(pooled <= q):.3f}" for q in QS)
            + f"   ({len(pooled)} fields)")
    OUT["suite"] = res


def main():
    t0 = time.time()
    stage_theory()
    stage_suite()
    out = DATA / "results_nullcal.json"
    out.write_text(json.dumps(OUT, indent=1))
    log(f"\nwrote {out} ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
