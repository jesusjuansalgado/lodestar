"""
Investigation I2: population structure versus environment (brief, section 2).

  1 stability      For each group, Gaussian mixtures on (a) tangential velocity (the baseline of
                   disc_generations.py) and (b) velocity and sky position together (velocity x
                   3 Myr), K = 1..4, ten seeds each: the K that BIC prefers and the agreement of
                   the cold/not-cold assignment with the baseline. An independent, physically
                   defined decomposition: membership of a compact Hunt & Reffert (2023) cluster.
  2 membership     Probabilistic membership: component labels drawn from the baseline
                   responsibilities (200 draws) and the component-stratified and warm-only
                   tests repeated (Rubin's rules); a model with P(cold) as a continuous covariate.
  3 per population The Lambda* odds within each velocity component of each group.
  4 cross-validation
                   Ten-fold cross-validation with 1-degree sky blocks as the units (20 random fold
                   assignments): held-out log-likelihood of strata alone, + P(cold), + Lambda*,
                   + distance from the population centre, and combinations.
  5 finer structure
                   Within the warm components, mixtures on velocity and position with K = 1..6;
                   cross-validated gain of the finer partition (as strata) against Lambda*.

Exploratory.
    python scripts/disc_inv_populations.py   -> data/results_inv_populations.json
"""
import json
import warnings

import numpy as np
from astropy.table import Table, join

from carina_inference import logit_fit
from lodestar.paths import DATA, data

import disc_checks as dc
import disc_density as dd
import disc_generations as dgn
import disc_origins as dor
import disc_review as drv

warnings.filterwarnings("ignore")
NAMED = dc.NAMED
GROUPS3 = ("ONC", "25 Ori/OB1a", "$\\sigma$ Ori")


def log(*a):
    print(*a, flush=True)


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c], float), np.nan)


def names_by_dispersion(cov, kb, vdims=(0, 1)):
    disp = np.array([np.sqrt(np.trace(c[np.ix_(vdims, vdims)]) / 2) for c in cov])
    order = np.argsort(disp)
    if kb == 1:
        return {0: "single"}, disp
    return {j: ("cold" if j == order[0] else "hot" if j == order[-1] else "mid") for j in range(kb)}, disp


def baseline(ft):
    """Re-run the baseline decomposition of disc_generations.assign_components, keeping responsibilities."""
    gall = np.asarray(ft["grp_all"]).astype(str)
    V = np.column_stack([ft["vx"], ft["vy"]])
    lab = np.full(len(ft), "", dtype=object)
    R = {}
    for ig, gg in enumerate(NAMED):
        k = np.flatnonzero(gall == gg)
        X = V[k]
        keep = np.linalg.norm(X - np.median(X, 0), axis=1) < 10
        grng = np.random.default_rng(100 + ig)
        fits = {kk: dgn.gmm(X[keep], kk, grng, n_init=20) for kk in (1, 2, 3)}
        kb = min(fits, key=lambda kk: fits[kk][1])
        r, _, w, mu, cov = fits[kb]
        nm, _ = names_by_dispersion(cov, kb)
        full = np.full((len(k), kb), np.nan)
        full[keep] = r
        l = np.full(len(k), "none", dtype=object)
        l[keep] = [nm[j] for j in np.argmax(r, 1)]
        lab[k] = [f"{gg}|{x}" for x in l]
        R[gg] = dict(idx=k, keep=keep, resp=full, names=[nm[j] for j in range(kb)])
    return lab.astype(str), R


def stability(ft, base_lab, rng_seed=7):
    gall = np.asarray(ft["grp_all"]).astype(str)
    V = np.column_stack([ft["vx"], ft["vy"]])
    P = np.column_stack([ft["px"], ft["py"]])
    out = {}
    log("\n== 1 stability of the cold component (agreement of cold / not-cold with the baseline)")
    for gg in GROUPS3:
        k = np.flatnonzero(gall == gg)
        keep = np.linalg.norm(V[k] - np.median(V[k], 0), axis=1) < 10
        bcold = np.char.endswith(base_lab[k][keep], "|cold")
        r_g = {}
        for kind in ("velocity", "velocity+position"):
            X = V[k][keep] if kind == "velocity" else np.column_stack([V[k][keep] * dor.T_SCALE, P[k][keep]])
            vd = (0, 1)
            agree, kbest, fcold = [], [], []
            for seed in range(10):
                rng = np.random.default_rng(rng_seed * 100 + seed)
                fits = {kk: dgn.gmm(X, kk, rng, n_init=4, n_iter=200) for kk in (1, 2, 3, 4)}
                kb = min(fits, key=lambda kk: fits[kk][1])
                kbest.append(int(kb))
                kk = max(kb, 2)
                r, _, w, mu, cov = fits[kk]
                nm, _ = names_by_dispersion(cov, kk, vd)
                cold = np.array([nm[j] == "cold" for j in np.argmax(r, 1)])
                agree.append(float(np.mean(cold == bcold)))
                fcold.append(float(cold.mean()))
            r_g[kind] = dict(k_best=kbest, agreement=agree, cold_fraction=fcold,
                             agreement_median=float(np.median(agree)), agreement_min=float(np.min(agree)))
            log(f"   {gg:14s} {kind:18s}: BIC K {sorted(set(kbest))}; agreement median {np.median(agree):.2f} (min {np.min(agree):.2f});"
                f" cold fraction {np.median(fcold):.2f} (baseline {bcold.mean():.2f})")
        out[gg] = r_g
    return out


def membership(o, ft, R, n_draw=200, seed=11):
    """Multiple imputation of the component labels from the responsibilities."""
    rng = np.random.default_rng(seed)
    pos = {int(s): i for i, s in enumerate(np.asarray(ft["dr4_source_id"], np.int64))}
    oi = np.array([pos.get(int(s), -1) for s in np.asarray(o["dr4_source_id"], np.int64)])
    g = np.asarray(o["group"]).astype(str)
    # responsibilities per test star
    probs = [None] * len(o)
    names = [None] * len(o)
    pcold = np.full(len(o), np.nan)
    for gg, r in R.items():
        where = {int(x): j for j, x in enumerate(r["idx"])}
        for i in np.flatnonzero(g == gg):
            j = where.get(int(oi[i]), -1)
            if j >= 0 and r["keep"][j]:
                probs[i], names[i] = r["resp"][j], r["names"]
                pcold[i] = r["resp"][j][r["names"].index("cold")] if "cold" in r["names"] else 0.0
    have = np.array([p is not None for p in probs])
    o["p_cold"] = pcold
    t = o[have]
    pr = [probs[i] for i in np.flatnonzero(have)]
    nmz = [names[i] for i in np.flatnonzero(have)]
    tg = np.asarray(t["group"]).astype(str)
    comp_or, warm_or, comp_v, warm_v = [], [], [], []
    for _ in range(n_draw):
        lab = np.array([f"{tg[i]}|{nmz[i][rng.choice(len(pr[i]), p=pr[i] / pr[i].sum())]}" for i in range(len(t))])
        tt = t.copy()
        tt["group"] = lab
        b, e, _ = dc.strat_or(tt)
        comp_or.append(b); comp_v.append(e ** 2)
        warm = np.array([x.endswith(("|hot", "|mid", "|single")) for x in lab])
        b, e, _ = dc.strat_or(tt[warm])
        warm_or.append(b); warm_v.append(e ** 2)
    out = {}
    for name, bb, vv in (("components", comp_or, comp_v), ("warm", warm_or, warm_v)):
        bb, vv = np.array(bb), np.array(vv)
        qbar, ubar, bvar = bb.mean(), vv.mean(), bb.var(ddof=1)
        tv = ubar + (1 + 1 / n_draw) * bvar
        out[name] = dict(odds=float(np.exp(qbar)), ci95=[float(np.exp(qbar - 1.96 * np.sqrt(tv))), float(np.exp(qbar + 1.96 * np.sqrt(tv)))],
                         draws_2p5_97p5=[float(np.exp(np.percentile(bb, 2.5))), float(np.exp(np.percentile(bb, 97.5)))],
                         between_share=float((1 + 1 / n_draw) * bvar / tv))
    # soft model: P(cold) as a covariate, group strata
    lab, keep = dc.quiet(dd.strata, o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    ok = keep & np.isfinite(pcold)
    kk = dc.df.informative(lab, np.asarray(o["disc"], int), ok)
    b, e = dc.df.logit_terms(np.asarray(o["disc"], int)[kk].astype(float), [fl(o, "lam4")[kk], pcold[kk]], lab[kk])
    out["soft"] = dict(n=int(kk.sum()), lambda_odds=float(np.exp(b[0])), lambda_ci95=[float(np.exp(b[0] - 1.96 * e[0])), float(np.exp(b[0] + 1.96 * e[0]))],
                       pcold_odds=float(np.exp(b[1])), pcold_ci95=[float(np.exp(b[1] - 1.96 * e[1])), float(np.exp(b[1] + 1.96 * e[1]))])
    log(f"\n== 2 probabilistic membership ({n_draw} draws): components {out['components']['odds']:.2f} [{out['components']['ci95'][0]:.2f}, "
        f"{out['components']['ci95'][1]:.2f}], warm {out['warm']['odds']:.2f} [{out['warm']['ci95'][0]:.2f}, {out['warm']['ci95'][1]:.2f}] "
        f"(membership share of the variance {out['warm']['between_share']:.2f}); soft model: Lambda* {out['soft']['lambda_odds']:.2f} "
        f"[{out['soft']['lambda_ci95'][0]:.2f}, {out['soft']['lambda_ci95'][1]:.2f}], P(cold)=1 vs 0 {out['soft']['pcold_odds']:.2f} "
        f"[{out['soft']['pcold_ci95'][0]:.2f}, {out['soft']['pcold_ci95'][1]:.2f}]")
    return out


def per_population(o):
    vc = np.asarray(o["vcomp"]).astype(str)
    out = {}
    log("\n== 3 Lambda* within each velocity component (colour x G strata)")
    for c in sorted(set(vc)):
        if not c or c.endswith("none"):
            continue
        t = o[vc == c].copy()
        t["group"] = c
        lab, keep = dc.quiet(dd.strata, t, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
        y = np.asarray(t["disc"], int)
        if keep.sum() < 30 or y[keep].sum() < 5:
            out[c] = dict(n=int(len(t)), n_disc=int(y.sum()), odds=None)
            log(f"   {c:22s} n={len(t):4d} discs={y.sum():3d}: too few")
            continue
        b, e = dc.orfit(fl(t, "lam4")[keep], y[keep], lab[keep])
        out[c] = dict(n=int(keep.sum()), n_disc=int(y[keep].sum()), odds=float(np.exp(b)),
                      ci95=[float(np.exp(b - 1.96 * e)), float(np.exp(b + 1.96 * e))], disc_fraction=float(y.mean()))
        log(f"   {c:22s} n={keep.sum():4d} discs={y[keep].sum():3d} (fraction {y.mean():.3f}): {np.exp(b):.2f} [{np.exp(b - 1.96 * e):.2f}, {np.exp(b + 1.96 * e):.2f}]")
    return out


def cv(o, models, n_rep=20, n_fold=10, seed=5):
    lab, keep = dc.quiet(dd.strata, o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    y = np.asarray(o["disc"], int)
    cols_all = sorted({c for m in models.values() for c in m})
    V = np.column_stack([fl(o, c) for c in cols_all]) if cols_all else np.zeros((len(o), 0))
    ok = keep & np.all(np.isfinite(V), axis=1)
    kk = dc.df.informative(lab, y, ok)
    l, b = drv.lb(o)
    blk = np.char.add(np.floor(l).astype(int).astype(str), np.char.add(":", np.floor(b).astype(int).astype(str)))
    ub = np.unique(blk[kk])
    rng = np.random.default_rng(seed)
    res = {m: [] for m in models}
    for _ in range(n_rep):
        fold_of = dict(zip(ub, rng.permutation(len(ub)) % n_fold))
        f = np.array([fold_of.get(x, -1) for x in blk])
        tot = {m: 0.0 for m in models}
        for fo in range(n_fold):
            tr, te = kk & (f != fo), kk & (f == fo)
            for m, cols in models.items():
                Z = np.column_stack([fl(o, c) for c in cols]) if cols else np.zeros((len(o), 0))
                S = np.unique(lab[tr])
                X = np.column_stack([Z] + [(lab == L).astype(float) for L in S])
                bb, _ = logit_fit(X[tr], y[tr].astype(float))
                seen = te & np.isin(lab, S)
                p = np.clip(1 / (1 + np.exp(-np.clip(X[seen] @ bb, -30, 30))), 1e-9, 1 - 1e-9)
                tot[m] += float(np.sum(y[seen] * np.log(p) + (1 - y[seen]) * np.log(1 - p)))
        for m in models:
            res[m].append(tot[m])
    base = np.array(res["strata only"])
    out = {m: dict(gain_mean=float(np.mean(np.array(v) - base)), gain_sd=float(np.std(np.array(v) - base))) for m, v in res.items()}
    return out


def finer(o, ft, seed=3):
    """Within warm components: finer velocity+position partitions as strata, against Lambda*, cross-validated."""
    vc = np.asarray(o["vcomp"]).astype(str)
    gall = np.asarray(ft["grp_all"]).astype(str)
    V = np.column_stack([ft["vx"], ft["vy"]])
    P = np.column_stack([ft["px"], ft["py"]])
    pos = {int(s): i for i, s in enumerate(np.asarray(ft["dr4_source_id"], np.int64))}
    oi = np.array([pos.get(int(s), -1) for s in np.asarray(o["dr4_source_id"], np.int64)])
    warm = np.array([x.endswith(("|hot", "|mid", "|single")) for x in vc])
    t = o[warm].copy()
    toi = oi[warm]
    out = {}
    rng = np.random.default_rng(seed)
    for K in (1, 2, 3, 4, 6):
        part = np.asarray(t["group"]).astype(str).astype(object)
        for gg in NAMED:
            k = np.flatnonzero(gall == gg)
            keepg = np.linalg.norm(V[k] - np.median(V[k], 0), axis=1) < 10
            X = np.column_stack([V[k][keepg] * dor.T_SCALE, P[k][keepg]])
            r, _, _, _, _ = dgn.gmm(X, K, rng, n_init=4, n_iter=200) if K > 1 else (np.ones((keepg.sum(), 1)), 0, 0, 0, 0)
            labk = np.full(len(k), -1)
            labk[keepg] = np.argmax(r, 1)
            m = dict(zip(k, labk))
            sel = np.asarray(t["group"]).astype(str) == gg
            part[sel] = [f"{gg}|f{m.get(int(i), -1)}" for i in toi[sel]]
        tt = t.copy()
        tt["group"] = part.astype(str)
        tt["one"] = np.zeros(len(tt))
        res = cv(tt, {"strata only": [], "Lambda*": ["lam4"]}, n_rep=10)
        b, e, n = dc.strat_or(tt)
        out[str(K)] = dict(cv_gain_lambda=res["Lambda*"]["gain_mean"], cv_gain_sd=res["Lambda*"]["gain_sd"],
                           odds=float(np.exp(b)), ci95=[float(np.exp(b - 1.96 * e)), float(np.exp(b + 1.96 * e))], n=n)
        log(f"   warm components split into K={K} by velocity+position: Lambda* {np.exp(b):.2f} [{np.exp(b - 1.96 * e):.2f}, {np.exp(b + 1.96 * e):.2f}],"
            f" cross-validated gain {res['Lambda*']['gain_mean']:+.2f} +- {res['Lambda*']['gain_sd']:.2f}")
    return out


def hr_decomposition(o):
    """An independent, physically defined decomposition: in a compact Hunt & Reffert cluster or not."""
    import disc_populations as dp
    mt, _ = dp.hunt2023()
    oo = join(o, mt, keys="dr3_source_id", join_type="left")
    h = np.ma.filled(np.ma.asarray(oo["hr_cluster"]).astype(str), "")
    oo["hr_in"] = (h != "").astype(float)
    g = np.asarray(oo["group"]).astype(str)
    tt = oo.copy()
    tt["group"] = np.char.add(g, np.where(h != "", "|cluster", "|diffuse"))
    b, e, n = dc.strat_or(tt)
    d = tt[np.char.endswith(np.asarray(tt["group"]).astype(str), "|diffuse")]
    b2, e2, n2 = dc.strat_or(d)
    agree = None
    vc = np.asarray(oo["vcomp"]).astype(str)
    cold = np.char.endswith(vc, "|cold")
    tab = [[int(np.sum(cold & (h != ""))), int(np.sum(cold & (h == "")))], [int(np.sum(~cold & (h != ""))), int(np.sum(~cold & (h == "")))]]
    out = dict(n_in_cluster=int(np.sum(h != "")), strata_odds=float(np.exp(b)), strata_ci95=[float(np.exp(b - 1.96 * e)), float(np.exp(b + 1.96 * e))],
               diffuse_odds=float(np.exp(b2)), diffuse_ci95=[float(np.exp(b2 - 1.96 * e2)), float(np.exp(b2 + 1.96 * e2))], diffuse_n=n2,
               cold_vs_cluster=tab)
    log(f"\n== 1b Hunt & Reffert decomposition: {out['n_in_cluster']} test stars in compact clusters; cluster/diffuse strata "
        f"{out['strata_odds']:.2f} [{out['strata_ci95'][0]:.2f}, {out['strata_ci95'][1]:.2f}]; diffuse only {out['diffuse_odds']:.2f} "
        f"[{out['diffuse_ci95'][0]:.2f}, {out['diffuse_ci95'][1]:.2f}]; cold & in cluster {tab}")
    return out


def main():
    o = dc.sample()
    g = np.asarray(o["group"]).astype(str)
    o = o[np.isin(g, NAMED) & (np.asarray(o["disc12"], int) >= 0)]
    env = Table.read(data("inv_orion_environment.ecsv"))["dr4_source_id", "d_centre"]
    o = join(o, env, keys="dr4_source_id", join_type="left")
    ft = dor.frame_table()
    base_lab, R = baseline(ft)
    chk = dict(zip(np.asarray(ft["dr4_source_id"], np.int64), base_lab))
    same = np.mean([chk.get(int(s), "") == v for s, v in zip(np.asarray(o["dr4_source_id"], np.int64), np.asarray(o["vcomp"]).astype(str))])
    log(f"baseline decomposition reproduced for {100 * same:.1f}% of test stars")
    out = {"baseline_reproduced": float(same)}
    out["stability"] = stability(ft, base_lab)
    out["hunt_reffert"] = hr_decomposition(o)
    out["membership"] = membership(o, ft, R)
    out["per_population"] = per_population(o)
    models = {"strata only": [], "P(cold)": ["p_cold"], "Lambda*": ["lam4"], "distance from centre": ["d_centre"],
              "Lambda* + P(cold)": ["lam4", "p_cold"], "Lambda* + distance from centre": ["lam4", "d_centre"],
              "Lambda* + P(cold) + distance": ["lam4", "p_cold", "d_centre"]}
    out["cv"] = cv(o, models)
    log("\n== 4 cross-validated gain in held-out log-likelihood over strata alone (20 x 10-fold, sky blocks)")
    for m, r in out["cv"].items():
        log(f"   {m:34s} {r['gain_mean']:+6.2f} +- {r['gain_sd']:.2f}")
    log("\n== 5 finer structure within the warm components")
    out["finer"] = finer(o, ft)
    (DATA / "results_inv_populations.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
