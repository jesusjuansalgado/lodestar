"""
Why the residual Orion association has a model interval that excludes one but a permutation p of 0.53.
A check made after the tests, in response to a pre-submission review.

The paper's residual association within Orion's warmer kinematic components had been quoted with numbers from two
analyses: odds per unit Lambda* with a model (Wald) interval from disc_origins.py (hot, mid and single components),
and a permutation p from disc_generations.py (hot and single components). Here both samples get the same four numbers:

  model       odds per unit Lambda* from the logistic model with one intercept per stratum (velocity component x
              colour x G), with its model (Wald) interval, which treats the stars as independent;
  perm_mean   the permutation p of disc_density.test: Lambda* permuted within strata, statistic the stratum-size-weighted
              difference in mean Lambda* between stars with and without discs (two-sided);
  perm_slope  the same within-strata permutation with the logistic coefficient itself as the statistic (two-sided);
  block       the 1-degree sky-block bootstrap interval of the odds, the interval the paper uses for clustered stars.

    python scripts/disc_residual_check.py   -> data/results_disc_residual_check.json
"""
import json

import numpy as np
from astropy.table import join
from scipy.stats import norm

from lodestar.paths import DATA

import disc_density as dd
import disc_generations as dg
import disc_review as dr

N_PERM = 4000


def log(*a):
    print(*a, flush=True)


def slope(lam, y, lab):
    return dr.fit(lam, y, lab)[0]


def check(name, t):
    lab, keep = dd.strata(t, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    s, L = t[keep], lab[keep]
    lam, y = np.asarray(s["lam4"], float), np.asarray(s["disc"], int)
    rng = np.random.default_rng(91)
    S = np.unique(L)
    X = np.column_stack([lam] + [(L == u).astype(float) for u in S])
    b = slope(lam, y, L)
    pr = 1 / (1 + np.exp(-np.clip(X @ dr.logit_fit(X, y.astype(float))[0], -30, 30)))
    cov = np.linalg.inv(X.T @ (X * (pr * (1 - pr))[:, None]) + 1e-6 * np.eye(X.shape[1]))
    se = float(np.sqrt(cov[0, 0]))
    obs_mean = dd.stat(lam, y, L)
    null_mean, null_slope = [], []
    for _ in range(N_PERM):
        lp = dd.permute(lam, L, rng)
        null_mean.append(dd.stat(lp, y, L))
        null_slope.append(slope(lp, y, L))
    null_mean, null_slope = np.array(null_mean), np.array(null_slope)
    p_mean = (1 + np.sum(np.abs(null_mean) >= abs(obs_mean))) / (1 + N_PERM)
    p_slope = (1 + np.sum(np.abs(null_slope) >= abs(b))) / (1 + N_PERM)
    blk = dr.block_bootstrap(t, lab, keep, 1.0, np.random.default_rng(92))
    # how the two statistics weight the strata: discs and stars per stratum
    per = [dict(stratum=str(u), n=int((L == u).sum()), discs=int(y[L == u].sum()),
                dmean=float(lam[(L == u) & (y == 1)].mean() - lam[(L == u) & (y == 0)].mean())) for u in S]
    r = dict(n=int(len(s)), n_disc=int(y.sum()), n_strata=int(len(S)),
             odds=float(np.exp(b)), model_ci=[float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))],
             wald_p=float(2 * norm.sf(abs(b / se))),
             mean_diff=float(obs_mean), p_perm_mean=float(p_mean), p_perm_slope=float(p_slope),
             block_ci=blk["ci95"], block_n_blocks=blk["n_blocks"], block_frac_above_1=blk["frac_above_1"],
             strata=per)
    log(f"== {name}: {r['n']} stars, {r['n_disc']} discs, {r['n_strata']} strata")
    log(f"   odds per unit Lambda* {r['odds']:.2f}, model interval [{r['model_ci'][0]:.2f}, {r['model_ci'][1]:.2f}] "
        f"(Wald p {r['wald_p']:.3f}); 1-degree block interval [{r['block_ci'][0]:.2f}, {r['block_ci'][1]:.2f}] "
        f"({r['block_n_blocks']} blocks)")
    log(f"   permutation within strata: mean-difference statistic {r['mean_diff']:+.3f}, p = {p_mean:.3f}; "
        f"logistic-slope statistic p = {p_slope:.3f}")
    return r


def main():
    o = dg.with_indicators()
    vel, _ = dg.assign_components()
    oo = join(o, vel["dr4_source_id", "vcomp"], keys="dr4_source_id")
    g, vc = np.asarray(oo["group"]).astype(str), np.asarray(oo["vcomp"]).astype(str)
    named = ~np.isin(g, list(dd.ORI_NOT_GROUPS))
    out = {}
    for name, ends in (("hot and single components", ("|hot", "|single")),
                       ("hot, mid and single components", ("|hot", "|mid", "|single"))):
        t = oo[named & np.array([x.endswith(ends) for x in vc])].copy()
        t["group"] = t["vcomp"]
        out[name] = check(name, t)
    (DATA / "results_disc_residual_check.json").write_text(json.dumps(out, indent=1))
    log("wrote data/results_disc_residual_check.json")


if __name__ == "__main__":
    main()
