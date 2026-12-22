"""
Design curves for studies of disk occurrence and environment in associations (made after the tests; no disk
labels are used).

Synthetic associations of J subgroups whose disk fraction declines exponentially with age, with an environmental
variable z (standardised, like Lambda*) correlated with the subgroup age, ask two questions:

  A. spurious signal   with no environmental effect, how often does z appear to add information beyond the
                       subgroup ages, when those ages have errors?  Model fitted across subgroups:
                       logit p = a + b t_obs + g z, with standard errors clustered by subgroup; a detection is
                       g different from zero at p < 0.05 (two-sided).
  B. power             with an effect of known size, how often does a comparison among stars of the same
                       subgroup (subgroup fixed effects + g z, which no subgroup-age error can bias) detect it?

Generator (defaults calibrated on Sco-Cen, docs/disc_catalogue.md): subgroup log ages uniform over a span with a
standard deviation of S_AGE dex around 6 Myr; disk fraction f0 exp(-t / TAU) with TAU = 2.6 Myr (the joint model
of the paper) and f0 such that 7% of the stars have disks; a random subgroup intercept with a standard deviation of
SIG_U; z = rho s_g + sqrt(1 - rho^2) e, with s_g the standardised true subgroup log age and e ~ N(0, 1) for each
star; observed subgroup log ages carry Gaussian errors of sigma_age dex.

Age errors of the paper's regions, from the two colours (sd of the difference / sqrt 2; a lower limit because the
two colours share stars and extinction): Sco-Cen 0.06-0.09 dex for a spread of 0.18-0.25 dex; Orion (Kounkel's
subgroups) 0.15-0.21 dex for a spread of 0.15-0.17 dex.

    python scripts/disc_design.py   -> data/results_disc_design.json
"""
import json
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.special import expit, logit  # noqa: E402
from scipy.stats import norm  # noqa: E402

from lodestar.paths import DATA  # noqa: E402

TAU = 2.6            # Myr, e-folding time of the joint model
FRAC = 0.07          # overall disk fraction (Sco-Cen W1-W2: 253 of 3547)
S_AGE = 0.18         # dex, standard deviation of the subgroup log ages (Sco-Cen literature ages)
LOGT_MID = np.log10(6e6)
SIG_U = 0.5          # subgroup scatter in log-odds
N_SIM = 300
SIGMAS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)
RHOS = (0.3, 0.5, 0.7)
JS = (10, 30, 100)
ORS = (0.5, 0.6, 0.7, 0.8, 0.9)
NTOTS = (1000, 3500, 10000)


def log(*a):
    print(*a, flush=True)


def f0_for(frac):
    half = S_AGE * np.sqrt(3)
    lt = np.linspace(LOGT_MID - half, LOGT_MID + half, 2001)
    t = 10 ** lt / 1e6
    return brentq(lambda f0: np.mean(np.clip(f0 * np.exp(-t / TAU), 1e-6, 1 - 1e-6)) - frac, 1e-3, 50)


F0 = f0_for(FRAC)


def fit(X, y, cluster=None):
    """Logistic regression by Newton's method; covariance model-based or clustered (CR1)."""
    b = np.zeros(X.shape[1])
    b[0] = logit(np.clip(y.mean(), 1e-3, 1 - 1e-3))
    for _ in range(50):
        p = expit(X @ b)
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-8 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    p = expit(X @ b)
    Hinv = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]) + 1e-8 * np.eye(X.shape[1]))
    if cluster is None:
        return b, Hinv
    U = X * (y - p)[:, None]
    labs = np.unique(cluster)
    G = np.array([U[cluster == g].sum(0) for g in labs])
    J = len(labs)
    return b, Hinv @ (G.T @ G) @ Hinv * J / (J - 1)


def simulate(rng, J, ntot, rho, sigma_age, lnor):
    half = S_AGE * np.sqrt(3)
    lt = rng.uniform(LOGT_MID - half, LOGT_MID + half, J)
    s = (lt - lt.mean()) / lt.std()
    n = np.full(J, ntot // J)
    g = np.repeat(np.arange(J), n)
    z = rho * s[g] + np.sqrt(1 - rho ** 2) * rng.normal(size=g.size)
    z = (z - z.mean()) / z.std()
    t = 10 ** lt / 1e6
    eta = logit(np.clip(F0 * np.exp(-t / TAU), 1e-6, 1 - 1e-6))[g] + rng.normal(0, SIG_U, J)[g] + lnor * z
    y = (rng.uniform(size=g.size) < expit(eta)).astype(float)
    lt_obs = lt + rng.normal(0, sigma_age, J)
    return g, z, y, 10 ** lt_obs[g] / 1e6


def between(args):
    J, ntot, rho, sigma_age, seed = args
    rng = np.random.default_rng(seed)
    det, ors = 0, []
    for _ in range(N_SIM):
        g, z, y, t_obs = simulate(rng, J, ntot, -rho, sigma_age, 0.0)
        X = np.column_stack([np.ones_like(z), t_obs, z])
        b, C = fit(X, y, cluster=g)
        pz = 2 * norm.sf(abs(b[2]) / np.sqrt(C[2, 2]))
        det += pz < 0.05
        ors.append(np.exp(b[2]))
    return dict(J=J, ntot=ntot, rho=rho, sigma_age=sigma_age, rate=det / N_SIM,
                or_median=float(np.median(ors)), or_p16=float(np.percentile(ors, 16)), or_p84=float(np.percentile(ors, 84)))


def within(args):
    J, ntot, rho, odds, seed = args
    rng = np.random.default_rng(seed)
    det = 0
    for _ in range(N_SIM):
        g, z, y, _ = simulate(rng, J, ntot, -rho, 0.1, np.log(odds))
        keep = np.isin(g, [k for k in range(J) if 0 < y[g == k].sum() < (g == k).sum()])
        D = (g[keep][:, None] == np.unique(g[keep])[None, :]).astype(float)
        X = np.column_stack([D, z[keep]])
        b, C = fit(X, y[keep])
        det += 2 * norm.sf(abs(b[-1]) / np.sqrt(C[-1, -1])) < 0.05
    return dict(J=J, ntot=ntot, rho=rho, odds=odds, rate=det / N_SIM)


def main():
    jobs_a = [(30, 3500, r, s, 1000 + i) for i, (r, s) in enumerate((r, s) for r in RHOS for s in SIGMAS)]
    jobs_a += [(J, 3500, 0.5, s, 2000 + i) for i, (J, s) in enumerate((J, s) for J in JS if J != 30 for s in SIGMAS)]
    jobs_b = [(30, n, 0.5, o, 3000 + i) for i, (n, o) in enumerate((n, o) for n in NTOTS for o in ORS)]
    with Pool(4) as pool:
        A = pool.map(between, jobs_a)
        B = pool.map(within, jobs_b)
    out = dict(config=dict(tau_myr=TAU, frac=FRAC, f0=F0, s_age_dex=S_AGE, sig_u=SIG_U, n_sim=N_SIM,
                           regions=dict(scocen=dict(sigma_age=[0.06, 0.09], s_age=[0.18, 0.25], rho=0.46, J=29, n=3547),
                                        orion=dict(sigma_age=[0.15, 0.21], s_age=[0.15, 0.17], J=15, n=783))),
               spurious=A, power_within=B)
    (DATA / "results_disc_design.json").write_text(json.dumps(out, indent=1))
    for r in A:
        log(f"A J={r['J']:3d} rho={r['rho']:.1f} sigma={r['sigma_age']:.2f}: false detections {r['rate']:.2f}, "
            f"odds per sd {r['or_median']:.2f} [{r['or_p16']:.2f}, {r['or_p84']:.2f}]")
    for r in B:
        log(f"B N={r['ntot']:5d} odds {r['odds']:.1f}: power {r['rate']:.2f}")
    log("wrote data/results_disc_design.json")


if __name__ == "__main__":
    main()
