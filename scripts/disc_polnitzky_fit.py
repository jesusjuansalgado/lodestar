"""
Reproduce the disc e-folding time of Polnitzky et al. (2026, A&A 707, A216) with their fitting choices, then walk
from their value to ours one choice at a time.

Their model (Sect. 4 and Appendix B): f(t) = f0 exp(-(t - t0)/tau) for the 33 Sco-Cen clusters of their table, ages
the PARSEC BP-RP values of Ratzenboeck et al. (their column Age; age uncertainties not used). The observed fraction
f_i = k_i/N_i (10^-7 where k_i = 0) has the likelihood w1 Beta(N_i f + 1, N_i (1 - f) + 1) + w2 HalfNormal(sigma):
the second component absorbs outlying clusters. Priors of the fiducial model: tau ~ HalfCauchy(5), f0 ~ Beta(5, 1),
t0 ~ TruncatedNormal(0.1, 10) on [0, 10], sigma ~ TruncatedNormal(0.1, 0.1) on [0.01, 0.5], (w1, w2) ~
Dirichlet(1, 1) (the weights' prior is not stated; this is the usual choice). They sample with NUTS (pymc) and quote
posterior medians with 68% highest-density intervals. Here the same posterior is sampled with an affine-invariant
ensemble sampler (Goodman & Weare 2010), which needs nothing beyond numpy.

  reproduce  their fiducial, no-shift (t0 = 0) and data-driven models, with and without the outlier component, and
             the SED, Luhman and RUWE selections of their table, against their published values
  path       from their fiducial value to the binomial fit of disc_polnitzky.py: fitting method, cluster set, age
             scale, disc census, one change at a time
  grid       on the 22 clusters both studies classify: their fit or the binomial one, PARSEC or BHAC15 BP-RP ages,
             their census or ours (all eight combinations), and the mean factor each choice contributes

    python scripts/disc_polnitzky_fit.py   -> data/results_disc_polnitzky_fit.json
"""
import json

import numpy as np
from scipy.special import betaln, gammaln
from scipy.stats import norm

from lodestar.paths import DATA

import disc_polnitzky as dpz
import disc_validation as dv
import scocen_discs as scd

N_WALK, N_STEP, N_BURN = 40, 4000, 1500

# their Table 1: median, and the 68% HDI as (minus, plus)
PUBLISHED = {
    "fiducial CCD": (5.76, 0.31, 0.28), "data-driven CCD": (5.87, 0.42, 0.34), "no-shift CCD": (5.82, 0.40, 0.31),
    "fiducial SED": (6.45, 0.26, 0.27), "fiducial Luhman": (6.92, 0.38, 0.40),
    "fiducial CCD, RUWE<1.4": (6.49, 0.39, 0.48), "fiducial CCD, RUWE>=1.4": (5.39, 0.35, 0.38),
    "fiducial CCD, no outlier component": (6.16, 0.20, 0.18),
}
SELECTIONS = {"CCD": ("nD-CCD", "NCCD"), "SED": ("nD-SED", "NSED"), "Luhman": ("nDLuhman", "NLuhman"),
              "RUWE<1.4": ("nDsmallRUWE", "NsmallRUWE"), "RUWE>=1.4": ("nDlargeRUWE", "NlargeRUWE")}


def log(*a):
    print(*a, flush=True)


def lognorm_trunc(x, mu, sd, lo, hi):
    if not lo <= x <= hi:
        return -np.inf
    return norm.logpdf(x, mu, sd) - np.log(norm.cdf(hi, mu, sd) - norm.cdf(lo, mu, sd))


def make_logpost(t, k, n, model="fiducial", outliers=True):
    """Log posterior of (tau, f0, t0, sigma, w1); parameters a model does not use are ignored."""
    fobs = np.where(k > 0, k / n, 1e-7)
    lf, l1f = np.log(fobs), np.log1p(-fobs)

    def logpost(p):
        tau, f0, t0, sig, w1 = p
        if tau <= 0:
            return -np.inf
        if model in ("data-driven", "no-shift, data-driven priors"):
            lp = lognorm_trunc(tau, 5, 10, 0, np.inf) + lognorm_trunc(f0, 1, 0.5, 0, 10)
            if model == "data-driven":
                lp += lognorm_trunc(t0, 0, 5, -5, 5)
            else:
                lp, t0 = lp - 0.5 * t0 ** 2, 0.0                         # t0 unused: kept bounded
        else:
            if not 0 < f0 < 1:
                return -np.inf
            lp = -np.log1p((tau / 5) ** 2) + 4 * np.log(f0)          # HalfCauchy(5), Beta(5, 1)
            if model == "fiducial":
                lp += lognorm_trunc(t0, 0.1, 10, 0, 10)
            else:                                                     # no-shift; t0 unused, kept bounded
                lp, t0 = lp - 0.5 * t0 ** 2, 0.0
        if not np.isfinite(lp):
            return -np.inf
        f = f0 * np.exp(-(t - t0) / tau)
        a, b = n * f + 1, n * (1 - f) + 1
        if np.any(b <= 0) or np.any(a <= 0):
            return -np.inf
        ls = (a - 1) * lf + (b - 1) * l1f - betaln(a, b)               # Beta(f_obs | a, b)
        if not outliers:                                              # sigma, w1 unused, kept bounded
            return lp + ls.sum() - 0.5 * (sig ** 2 + w1 ** 2)
        if not 0 < w1 < 1:
            return -np.inf
        lp += lognorm_trunc(sig, 0.1, 0.1, 0.01, 0.5)
        lb = np.log(2) + norm.logpdf(fobs, 0, sig)                     # HalfNormal(sigma)
        return lp + np.logaddexp(np.log(w1) + ls, np.log1p(-w1) + lb).sum()
    return logpost


def ensemble(logpost, p0, rng, n_walk=N_WALK, n_step=N_STEP, n_burn=N_BURN, a=2.0):
    """Goodman & Weare (2010) stretch move; returns the post-burn-in samples, shape (n, dim)."""
    dim = len(p0)
    X = p0 * (1 + 1e-2 * rng.standard_normal((n_walk, dim))) + 1e-3 * rng.standard_normal((n_walk, dim))
    L = np.array([logpost(x) for x in X])
    for i in range(n_walk):                       # start every walker inside the support
        while not np.isfinite(L[i]):
            X[i] = p0 * (1 + 1e-2 * rng.standard_normal(dim)) + 1e-3 * rng.standard_normal(dim)
            L[i] = logpost(X[i])
    out, acc = [], 0
    half = n_walk // 2
    for s in range(n_step):
        for S, C in ((slice(0, half), slice(half, n_walk)), (slice(half, n_walk), slice(0, half))):
            Xs, Xc, Ls = X[S], X[C], L[S]           # views: updating them updates X and L
            z = ((a - 1) * rng.random(len(Xs)) + 1) ** 2 / a
            j = rng.integers(0, len(Xc), len(Xs))
            Y = Xc[j] + z[:, None] * (Xs - Xc[j])
            LY = np.array([logpost(y) for y in Y])
            ok = np.log(rng.random(len(Xs))) < (dim - 1) * np.log(z) + LY - Ls
            Xs[ok], Ls[ok] = Y[ok], LY[ok]
            acc += ok.sum()
        if s >= n_burn:
            out.append(X.copy())
    return np.concatenate(out), acc / (n_step * n_walk)


def hdi(x, mass=0.68):
    x = np.sort(x)
    m = int(np.ceil(mass * len(x)))
    w = x[m - 1:] - x[:len(x) - m + 1]
    i = int(np.argmin(w))
    return float(x[i]), float(x[i + m - 1])


def summarise(samples, names=("tau", "f0", "t0", "sigma", "w1")):
    r = {}
    for j, nm in enumerate(names):
        med = float(np.median(samples[:, j]))
        lo, hi = hdi(samples[:, j])
        r[nm] = dict(median=med, hdi68=[lo, hi], minus=med - lo, plus=hi - med)
    return r


def run(t, k, n, rng, model="fiducial", outliers=True):
    p0 = np.array([5.0, 0.8 if model != "data-driven" else 1.0, 1.0 if model != "no-shift" else 0.0, 0.1, 0.8])
    s, acc = ensemble(make_logpost(t, k, n, model, outliers), p0, rng)
    r = summarise(s)
    r["acceptance"] = float(acc)
    r["n_clusters"] = int(len(t))
    return r


def binomial(t, k, n):
    """The fit of disc_polnitzky.py: f0 exp(-t/tau) by binomial maximum likelihood."""
    return dpz.fit_exp(np.asarray(t, float), np.asarray(k, float), np.asarray(n, float))[0]


def main():
    rng = np.random.default_rng(2026)
    C = dv.ref("J/A+A/707/A216/clusters", "polnitzky2026_clusters")
    age = np.asarray(C["Age"], float)
    out = {"reproduce": {}, "published": {k: dict(median=v[0], minus=v[1], plus=v[2]) for k, v in PUBLISHED.items()}}

    def counts(sel):
        kc, nc = SELECTIONS[sel]
        k = np.ma.filled(np.ma.asarray(C[kc]).astype(float), np.nan)
        n = np.ma.filled(np.ma.asarray(C[nc]).astype(float), np.nan)
        m = np.isfinite(k) & np.isfinite(n) & (n > 0)
        return age[m], k[m], n[m]

    jobs = [("fiducial CCD", "CCD", "fiducial", True), ("no-shift CCD", "CCD", "no-shift, data-driven priors", True),
            ("data-driven CCD", "CCD", "data-driven", True), ("fiducial CCD, no outlier component", "CCD", "fiducial", False),
            ("fiducial SED", "SED", "fiducial", True), ("fiducial Luhman", "Luhman", "fiducial", True),
            ("fiducial CCD, RUWE<1.4", "RUWE<1.4", "fiducial", True), ("fiducial CCD, RUWE>=1.4", "RUWE>=1.4", "fiducial", True)]
    for name, sel, model, outl in jobs:
        t, k, n = counts(sel)
        r = run(t, k, n, rng, model, outl)
        out["reproduce"][name] = r
        pub = PUBLISHED[name]
        log(f"   {name:36s} tau {r['tau']['median']:.2f} (-{r['tau']['minus']:.2f}, +{r['tau']['plus']:.2f})  "
            f"published {pub[0]:.2f} (-{pub[1]:.2f}, +{pub[2]:.2f});  f0 {r['f0']['median']:.2f} t0 {r['t0']['median']:.2f}"
            f"  [{r['n_clusters']} clusters, acceptance {r['acceptance']:.2f}]")
    # their no-shift model with the fiducial priors (f0 below 1) does not reproduce their value; recorded as a check
    t, k, n = counts("CCD")
    out["reproduce"]["no-shift CCD, fiducial priors"] = run(t, k, n, rng, "no-shift", True)
    log(f"   no-shift CCD with the fiducial priors: tau {out['reproduce']['no-shift CCD, fiducial priors']['tau']['median']:.2f}")

    # == path: from their value to the binomial fit of disc_polnitzky.py, one choice at a time (their CCD census)
    C_, theirs, unmatched, ours, shared_all, shared, ages, _ = dpz.matched()
    tag = {str(r["Cluster"]).strip(): i for i, r in enumerate(C)}
    by_sub = {x: tag[next(c for c in tag if dpz.ALIAS.get(c, c) == x.split("/", 1)[1])] for x in theirs}
    in_shared = np.zeros(len(C), bool)
    in_shared[[by_sub[x] for x in shared]] = True
    embedded = np.zeros(len(C), bool)
    embedded[[by_sub[x] for x in shared_all if x in scd.EMBEDDED]] = True
    t, k, n = counts("CCD")
    path = []

    def step(label, value, note=""):
        path.append(dict(step=label, tau=float(value), note=note))
        log(f"   path: {label:62s} tau {value:.2f} Myr {note}")

    step("their fit (fiducial: outlier component, t0, priors), 33 clusters", out["reproduce"]["fiducial CCD"]["tau"]["median"])
    step("without the outlier component", out["reproduce"]["fiducial CCD, no outlier component"]["tau"]["median"])
    step("binomial maximum likelihood, f0 exp(-t/tau), 33 clusters", binomial(t, k, n))
    step("without the embedded subgroups", binomial(t[~embedded], k[~embedded], n[~embedded]),
         f"({int(embedded.sum())} left out: {', '.join(str(C['Cluster'][i]).strip() for i in np.where(embedded)[0])})")
    step("only the clusters both studies classify", binomial(t[in_shared], k[in_shared], n[in_shared]),
         f"({int(in_shared.sum())} clusters; not in ours: "
         f"{', '.join(str(C['Cluster'][i]).strip() for i in np.where(~in_shared & ~embedded)[0])})")
    tP = np.array([ages["AgeP-BpRp"][x] for x in shared])
    tB = np.array([ages["AgeB-BpRp"][x] for x in shared])
    kT = np.array([theirs[x][0] for x in shared], float)
    nT = np.array([theirs[x][1] for x in shared], float)
    kO = np.array([ours[x][0] for x in shared], float)
    nO = np.array([ours[x][1] for x in shared], float)
    step("PARSEC BP-RP ages from the SigMA catalogue (same scale)", binomial(tP, kT, nT))
    step("BHAC15 BP-RP ages", binomial(tB, kT, nT))
    step("our census (strong W1-W2 discs, isolated stars)", binomial(tB, kO, nO))
    out["path"] = path
    out["clusters"] = dict(embedded=[str(C["Cluster"][i]).strip() for i in np.where(embedded)[0]],
                           not_shared=[str(C["Cluster"][i]).strip() for i in np.where(~in_shared & ~embedded)[0]],
                           shared=shared)

    # == factorial on the shared clusters: fit x age scale x census
    grid, grid_fit = {}, {}
    rng_b = np.random.default_rng(111)            # cluster bootstrap of the binomial fits, as in disc_polnitzky.py
    for census, (kk, nn) in (("theirs", (kT, nT)), ("ours", (kO, nO))):
        for scale, tt in (("PARSEC", tP), ("BHAC15", tB)):
            b = run(tt, kk, nn, rng, "fiducial", True)
            grid[f"their fit|{scale}|{census}"] = b["tau"]["median"]
            grid_fit[f"their fit|{scale}|{census}"] = b
            bc = dpz.fit_with_ci(tt, kk, nn, rng_b)
            grid_fit[f"binomial|{scale}|{census}"] = bc
            grid[f"binomial|{scale}|{census}"] = binomial(tt, kk, nn)
            log(f"   grid {census:6s} {scale:6s}: their fit {b['tau']['median']:.2f} "
                f"(-{b['tau']['minus']:.2f}, +{b['tau']['plus']:.2f}), binomial {grid[f'binomial|{scale}|{census}']:.2f}")
    lg = {key: np.log(v) for key, v in grid.items()}

    def main_effect(pos, a, b):
        """Mean ratio tau(a)/tau(b) of one factor over the levels of the other two (geometric mean)."""
        d = [lg[key] - lg["|".join(b if i == pos else p_ for i, p_ in enumerate(key.split("|")))]
             for key in lg if key.split("|")[pos] == a]
        return float(np.exp(np.mean(d)))
    out["grid"] = grid
    out["grid_detail"] = grid_fit
    out["factors"] = {"fit (their Bayesian fit over binomial ML)": main_effect(0, "their fit", "binomial"),
                      "age scale (PARSEC over BHAC15)": main_effect(1, "PARSEC", "BHAC15"),
                      "census (theirs over ours)": main_effect(2, "theirs", "ours")}
    for kf, v in out["factors"].items():
        log(f"   factor {kf:45s} {v:.2f}")
    (DATA / "results_disc_polnitzky_fit.json").write_text(json.dumps(out, indent=1))
    log("wrote data/results_disc_polnitzky_fit.json")


if __name__ == "__main__":
    main()
