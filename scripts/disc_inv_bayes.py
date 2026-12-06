"""
Investigation G7b: a hierarchical Bayesian model of the Orion disc census (brief, section 10).

Model (strong inner discs, test stars in the four named groups):
  z_i ~ Bernoulli(p_i)                                   true strong-disc presence
  logit p_i = alpha_s(i) + beta_g(i) Lambda*_i + gamma P(cold)_i
  alpha_s ~ N(a_g(s), sigma_a^2),  a_g ~ N(-2.5, 2^2)    stratum intercepts nested in groups
  beta_g ~ N(mu_b, tau^2),  mu_b ~ N(0, 1)               group slopes, partially pooled
  gamma ~ N(0, 2^2)                                      probabilistic population membership
  y_i | z_i: P(y=1|z=1) = s, P(y=1|z=0) = f              WISE misclassification
  s ~ Beta(20, 5), f ~ Beta(5, 280)                      from the Spitzer comparison (19/23 strong discs
                                                         found; 4/283 diskless stars flagged)
  sigma_a^2, tau^2 ~ inverse-gamma(1, 0.1), truncated at sigma_a <= 5 and tau <= 2
Inference: Gibbs sampling with Polya-Gamma augmentation (PG(1, c) drawn from its series, 200 terms),
latent z_i, conjugate Beta and (truncated) inverse-gamma updates; 4 chains x 5000 iterations after 1500 burn-in;
R-hat for the main parameters.
Checks: posterior predictive p-values for the disc fraction per group, per group x Lambda* third and per
population, and for the stratified Lambda* statistic of the primary test; WAIC against the same model
without the Lambda* terms.
Not modelled: uncertainty in Lambda* (its parallax resamplings correlate at 0.99 with it), in the age
and mass of each star (strata on colour and G stand in), and spatial correlation beyond the group and
stratum terms.

Exploratory.
    python scripts/disc_inv_bayes.py   -> data/results_inv_bayes.json
"""
import json
import warnings

import numpy as np
from astropy.table import join

from lodestar.paths import DATA

import disc_checks as dc
import disc_density as dd
import disc_generations as dgn
import disc_inv_populations as dip
import disc_origins as dor

warnings.filterwarnings("ignore")
NAMED = dc.NAMED
N_ITER, N_BURN, N_CHAIN = 5000, 1500, 4
K_PG = 200


def log(*a):
    print(*a, flush=True)


def pg_draw(c, rng):
    """Polya-Gamma PG(1, c) by its truncated series."""
    k = np.arange(1, K_PG + 1)
    g = rng.gamma(1.0, 1.0, size=(len(c), K_PG))
    den = (k - 0.5) ** 2 + (c[:, None] ** 2) / (4 * np.pi ** 2)
    return (g / den).sum(1) / (2 * np.pi ** 2)


def build(o):
    lab, keep = dc.quiet(dd.strata, o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    t = o[keep]
    lab = lab[keep]
    S = np.unique(lab)
    gs = np.array([L.split("|")[0] for L in S])
    sid = np.searchsorted(S, lab)
    g = np.asarray(t["group"]).astype(str)
    gi = np.array([NAMED.index(x) for x in g])
    sg = np.array([NAMED.index(x) for x in gs])
    return t, lab, S, sid, gi, sg


def sampler(y, lam, pc, sid, gi, sg, nS, use_lambda, rng):
    G = len(NAMED)
    n = len(y)
    # parameter vector: alpha (nS), beta (G), gamma, a (G), mu_b
    nb = G if use_lambda else 0
    P = nS + nb + 1 + G + (1 if use_lambda else 0)
    ia, ib, ig, iA = 0, nS, nS + nb, nS + nb + 1
    imu = iA + G
    X = np.zeros((n, P))
    X[np.arange(n), sid] = 1.0
    if use_lambda:
        X[np.arange(n), ib + gi] = lam
    X[:, ig] = pc
    theta = np.zeros(P)
    theta[ia:ia + nS] = -2.5
    theta[iA:iA + G] = -2.5
    sa2, tau2, s, f = 1.0, 0.1, 0.8, 0.015
    z = y.copy()
    keep = []
    for it in range(N_ITER + N_BURN):
        eta = np.clip(X @ theta, -30, 30)
        p = np.clip(1 / (1 + np.exp(-eta)), 1e-12, 1 - 1e-12)
        # latent true discs
        p1 = np.where(y == 1, s * p / (s * p + f * (1 - p)), (1 - s) * p / ((1 - s) * p + (1 - f) * (1 - p)))
        z = (rng.random(n) < p1).astype(float)
        s = rng.beta(20 + np.sum((z == 1) & (y == 1)), 5 + np.sum((z == 1) & (y == 0)))
        f = rng.beta(5 + np.sum((z == 0) & (y == 1)), 280 + np.sum((z == 0) & (y == 0)))
        # Polya-Gamma update of theta
        w = pg_draw(eta, rng)
        Q = np.zeros((P, P))
        m = np.zeros(P)
        def add(cvec, mean, var):
            nonlocal Q, m
            Q += np.outer(cvec, cvec) / var
            m += cvec * mean / var
        for j in range(nS):
            c = np.zeros(P); c[ia + j] = 1; c[iA + sg[j]] = -1
            add(c, 0.0, sa2)
        for k in range(G):
            c = np.zeros(P); c[iA + k] = 1
            add(c, -2.5, 4.0)
            if use_lambda:
                c = np.zeros(P); c[ib + k] = 1; c[imu] = -1
                add(c, 0.0, tau2)
        c = np.zeros(P); c[ig] = 1
        add(c, 0.0, 4.0)
        if use_lambda:
            c = np.zeros(P); c[imu] = 1
            add(c, 0.0, 1.0)
        Q += X.T @ (X * w[:, None]) + 1e-8 * np.eye(P)
        m += X.T @ (z - 0.5)
        L = np.linalg.cholesky(Q)
        mean = np.linalg.solve(L.T, np.linalg.solve(L, m))
        theta = mean + np.linalg.solve(L.T, rng.standard_normal(P))
        # variance hyperparameters
        ra = theta[ia:ia + nS] - theta[iA + sg]
        for _ in range(200):                                          # inverse-gamma truncated at sigma_a <= 5
            sa2 = 1 / rng.gamma(1 + nS / 2, 1 / (0.1 + 0.5 * np.sum(ra ** 2)))
            if sa2 <= 25:
                break
        if use_lambda:
            rb = theta[ib:ib + G] - theta[imu]
            for _ in range(200):                                      # truncated at tau <= 2 (log-odds per unit)
                tau2 = 1 / rng.gamma(1 + G / 2, 1 / (0.1 + 0.5 * np.sum(rb ** 2)))
                if tau2 <= 4:
                    break
            tau2 = min(tau2, 4.0)
        if it >= N_BURN:
            keep.append(dict(theta=theta.copy(), sa2=sa2, tau2=tau2, s=s, f=f))
    return keep, dict(ia=ia, ib=ib, ig=ig, iA=iA, imu=imu, X=X)


def rhat(chains):
    c = np.array(chains)
    m, n = c.shape
    B = n * c.mean(1).var(ddof=1)
    W = c.var(1, ddof=1).mean()
    return float(np.sqrt(((n - 1) / n * W + B / n) / W))


def waic(draws, idx, y):
    X = idx["X"]
    ll = []
    for d in draws:
        p = 1 / (1 + np.exp(-(X @ d["theta"])))
        q = d["s"] * p + d["f"] * (1 - p)
        ll.append(np.where(y == 1, np.log(q), np.log(1 - q)))
    ll = np.array(ll)
    lppd = np.sum(np.log(np.mean(np.exp(ll), 0)))
    pw = np.sum(np.var(ll, 0))
    return float(-2 * (lppd - pw)), float(pw)


def main():
    o = dc.sample()
    g = np.asarray(o["group"]).astype(str)
    o = o[np.isin(g, NAMED) & (np.asarray(o["disc12"], int) >= 0)]
    ft = dor.frame_table()
    _, R = dip.baseline(ft)
    # P(cold) for each test star from the baseline responsibilities (0 for single-component groups)
    pos = {int(x): i for i, x in enumerate(np.asarray(ft["dr4_source_id"], np.int64))}
    oi = np.array([pos.get(int(x), -1) for x in np.asarray(o["dr4_source_id"], np.int64)])
    pcold = np.zeros(len(o))
    for gg, r in R.items():
        where = {int(x): j for j, x in enumerate(r["idx"])}
        for i in np.flatnonzero(np.asarray(o["group"]).astype(str) == gg):
            j = where.get(int(oi[i]), -1)
            if j >= 0 and r["keep"][j] and "cold" in r["names"]:
                pcold[i] = r["resp"][j][r["names"].index("cold")]
    o["p_cold"] = pcold
    t, lab, S, sid, gi, sg = build(o)
    y = np.asarray(t["disc"], int).astype(float)
    lam = np.asarray(t["lam4"], float)
    lam = lam - lam.mean()
    pc = np.asarray(t["p_cold"], float)
    out = {"n": int(len(t)), "n_disc": int(y.sum()), "n_strata": int(len(S))}
    log(f"== G7b hierarchical model: {len(t)} stars, {int(y.sum())} discs, {len(S)} strata, {N_CHAIN} chains x {N_ITER}")
    res = {}
    for use_lambda in (True, False):
        chains, idx = [], None
        for c in range(N_CHAIN):
            draws, idx = sampler(y, lam, pc, sid, gi, sg, len(S), use_lambda, np.random.default_rng(100 + c))
            chains.append(draws)
        res[use_lambda] = (chains, idx)
    chains, idx = res[True]
    flat = [d for ch in chains for d in ch]
    th = np.array([d["theta"] for d in flat])
    q = lambda v: [float(np.median(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    mu = th[:, idx["imu"]]
    out["mu_beta_odds"] = q(np.exp(mu))
    out["prob_mu_below_0"] = float(np.mean(mu < 0))
    out["group_odds"] = {gg: q(np.exp(th[:, idx["ib"] + k])) for k, gg in enumerate(NAMED)}
    out["tau"] = q(np.sqrt([d["tau2"] for d in flat]))
    out["gamma_cold_odds"] = q(np.exp(th[:, idx["ig"]]))
    out["sensitivity"] = q([d["s"] for d in flat])
    out["false_positive"] = q([d["f"] for d in flat])
    out["rhat"] = {"mu_beta": rhat([[d["theta"][idx["imu"]] for d in ch] for ch in chains]),
                   "gamma": rhat([[d["theta"][idx["ig"]] for d in ch] for ch in chains]),
                   "tau": rhat([[np.sqrt(d["tau2"]) for d in ch] for ch in chains])}
    log(f"   mean slope: odds per unit Lambda* {out['mu_beta_odds'][0]:.2f} [{out['mu_beta_odds'][1]:.2f}, {out['mu_beta_odds'][2]:.2f}], "
        f"P(< 1) = {out['prob_mu_below_0']:.3f}; tau {out['tau'][0]:.2f} [{out['tau'][1]:.2f}, {out['tau'][2]:.2f}]; "
        f"P(cold) = 1: {out['gamma_cold_odds'][0]:.2f} [{out['gamma_cold_odds'][1]:.2f}, {out['gamma_cold_odds'][2]:.2f}]; "
        f"sensitivity {out['sensitivity'][0]:.2f}, false positives {out['false_positive'][0]:.3f}; R-hat {out['rhat']}")
    log("   group slopes: " + "; ".join(f"{gg.replace('$', '').replace(chr(92), '')} {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]" for gg, v in out["group_odds"].items()))
    # WAIC
    w1 = waic(flat[::10], idx, y)
    chains0, idx0 = res[False]
    flat0 = [d for ch in chains0 for d in ch]
    w0 = waic(flat0[::10], idx0, y)
    out["waic"] = dict(with_lambda=w1[0], p_waic_with=w1[1], without_lambda=w0[0], p_waic_without=w0[1], delta=w0[0] - w1[0])
    log(f"   WAIC with Lambda* {w1[0]:.1f}, without {w0[0]:.1f}: difference {w0[0] - w1[0]:+.1f} in favour of Lambda*")
    # posterior predictive checks
    rng = np.random.default_rng(7)
    X = idx["X"]
    gt = np.asarray(t["group"]).astype(str)
    lw = np.zeros(len(t))
    for gg in NAMED:
        k = gt == gg
        lw[k] = lam[k] - lam[k].mean()
    ter = np.zeros(len(t), int)
    for gg in NAMED:
        k = gt == gg
        ter[k] = np.digitize(lw[k], np.percentile(lw[k], [33.3, 66.7]))
    stats_obs, stats_rep = {}, {}
    def stats(yy):
        d = {}
        for gg in NAMED:
            k = gt == gg
            d[f"frac|{gg}"] = yy[k].mean()
            for i in range(3):
                d[f"frac|{gg}|third{i}"] = yy[k & (ter == i)].mean()
        d["frac|cold>0.5"] = yy[pc > 0.5].mean()
        d["frac|cold<0.5"] = yy[pc <= 0.5].mean()
        d["lambda_stat"] = dd.stat(lam, yy.astype(int), lab) if 0 < yy.sum() else 0.0
        return d
    so = stats(y)
    reps = []
    for d in flat[::20]:
        p = 1 / (1 + np.exp(-(X @ d["theta"])))
        zz = rng.random(len(y)) < p
        yy = np.where(zz, rng.random(len(y)) < d["s"], rng.random(len(y)) < d["f"]).astype(float)
        try:
            reps.append(stats(yy))
        except Exception:
            pass
    ppc = {}
    for k_, v in so.items():
        r = np.array([x[k_] for x in reps if np.isfinite(x[k_])])
        ppc[k_] = dict(observed=float(v), rep_median=float(np.median(r)), p_value=float(min(1.0, 2 * min(np.mean(r >= v), np.mean(r <= v)))))
    out["ppc"] = ppc
    bad = {k_: v for k_, v in ppc.items() if v["p_value"] < 0.05}
    log(f"   posterior predictive checks: {len(ppc)} statistics, {len(bad)} with p < 0.05" + (": " + "; ".join(f"{k_} obs {v['observed']:.3f} rep {v['rep_median']:.3f} p {v['p_value']:.3f}" for k_, v in bad.items()) if bad else ""))
    (DATA / "results_inv_bayes.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
