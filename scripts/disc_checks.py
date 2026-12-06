"""
Young-star discs against local density: step 20, checks of the disc census and the statistics.

The Orion result (odds 0.62 per unit Lambda*) rests on a WISE W1-W2 census of
strong discs and on Lambda*, whose neighbour scale is chosen per star. Two
questions decide whether the correlation could be manufactured:

  1 census     Does the probability that WISE finds a disc, given that there
               is one, depend on local density or on the kinematic population?
               Spitzer classifications cover all four named Orion groups:
               Hernandez et al. (2007a, sigma Ori; 2007b, Ori OB1a/b, which
               contains 25 Ori; 2010, lambda Ori) classify members as thick
               (class II), evolved, transitional or diskless, and Megeath et
               al. (2012) list the IRAC-excess sources of the Orion A/B clouds
               (ONC; stars in its area and not listed count as diskless). For
               the Spitzer discs among our test stars: the WISE detection rate
               against Lambda* (within groups), G, BP-RP, the W2 background and
               the velocity population, and a logistic model of detection; the
               bias in the odds ratio that a detection gradient could produce;
               and the primary test redone with the Spitzer classes, for all
               discs (weak and evolved included) and strong discs only.

  2 null       Simulations through the full pipeline. Disc labels are drawn
               independently of position, with each stratum's disc fraction;
               Lambda* is the scale-selected statistic as used, so if scale
               selection or the velocity-population split could create a
               correlation, the null odds would move away from 1 or the false
               positive rate from 5 %. A second null gives each velocity
               population its observed disc fraction and nothing else: what the
               group-level and within-population tests return when discs depend
               on population alone. Also: Lambda* at fixed neighbour scales
               (no selection), Lambda* measured from tracer stars that exclude
               the test stars, a model with a random Lambda* slope per group,
               and Lambda* in bins instead of a line.

    python scripts/disc_checks.py   -> data/results_disc_checks.json
"""
import json
import warnings

import numpy as np
from astropy.table import Table, join
from scipy.stats import spearmanr

from lodestar.paths import DATA

import disc_density as dd
import disc_fuv as df
import disc_generations as dgn
import disc_robustness as dr
import disc_specage as ds
import disc_validation as dv

warnings.filterwarnings("ignore")
NAMED = ("ONC", "25 Ori/OB1a", "$\\lambda$ Ori", "$\\sigma$ Ori")
STRONG = {"CII", "II", "I", "I 3", "Thk", "Ev/Thk"}
WEAK = {"EV", "Ev", "TD", "PTD", "TD-CII", "disk[8]?"}
NONE = {"CIII", "III", "diskless"}


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ 1 census
def spitzer_classes(o):
    """Spitzer class for each star of o: 2 strong disc, 1 weak/evolved/transitional, 0 diskless, -1 unknown."""
    cls = np.full(len(o), -1)
    src = np.full(len(o), "", dtype=object)
    tabs = [("J/ApJ/671/1784/members", "hernandez2007_ob1_members", "RAdeg", "DEdeg", "DType", "H07 OB1"),
            ("J/ApJ/671/1784/cand", "hernandez2007_ob1_cand", "RAdeg", "DEdeg", "DType", "H07 OB1"),
            ("J/ApJ/662/1067/sigOri", "hernandez2007_sigori", "RAJ2000", "DEJ2000", "Disk", "H07 sigma Ori"),
            ("J/ApJ/722/1226/table2", "hernandez2010_lamori", "RAJ2000", "DEJ2000", "DType", "H10 lambda Ori")]
    for cat, name, ra, de, col, lab in tabs:
        t = dv.ref(cat, name)
        idx = dv.match(o, t[ra], t[de])
        c = dv.st(t, col)
        for j in np.flatnonzero(idx >= 0):
            v = 2 if c[j] in STRONG else 1 if c[j] in WEAK else 0 if c[j] in NONE else -1
            if v >= 0 and cls[idx[j]] < 0:
                cls[idx[j]], src[idx[j]] = v, lab
    # Megeath et al. 2012: IRAC-excess sources of the Orion A/B clouds; others in its area are diskless
    me = dv.ref("J/AJ/144/192/table4", "megeath2012_ysos")
    idx = dv.match(o, me["RAJ2000"], me["DEJ2000"])
    c, alpha = dv.st(me, "Cl"), dv.fl(me, "alpha")
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    mc = SkyCoord(np.asarray(me["RAJ2000"]).astype(str), np.asarray(me["DEJ2000"]).astype(str), unit=(u.hourangle, u.deg))
    _, sep, _ = dv.sky(o).match_to_catalog_sky(mc)
    area = sep < 0.25 * u.deg
    meg = np.full(len(o), -1)
    meg[area] = 0
    for j in np.flatnonzero(idx >= 0):
        meg[idx[j]] = 2 if (c[j] in ("P", "FP", "RP") or alpha[j] > -1.8) else 1     # thick / anemic (Lada et al. 2006)
    use = (cls < 0) & (meg >= 0)
    cls[use], src[use] = meg[use], "M12 Orion A/B"
    return cls, src.astype(str)


def within(v, g):
    out = np.full(len(v), np.nan)
    for gg in np.unique(g):
        k = (g == gg) & np.isfinite(v)
        out[k] = v[k] - v[k].mean()
    return out


def rate(d):
    return [int(d.sum()), int(len(d)), float(d.mean()) if len(d) else float("nan")]


def census(o):
    g = np.asarray(o["group"]).astype(str)
    named = np.isin(g, NAMED)
    cls, src = spitzer_classes(o)
    o["spz"], o["spz_src"] = cls, src
    wise = np.asarray(o["disc12"], int)
    lam = np.asarray(o["lam4"], float)
    lw = within(lam, g)
    vc = np.asarray(o["vcomp"]).astype(str)
    pop = np.where(np.char.endswith(vc, "|cold"), "cold", np.where(np.array([x.endswith(("|mid", "|hot", "|single")) for x in vc]), "warm", "other"))
    bg = np.asarray(o["bg_err"], float)
    out = {"n_named": int(named.sum()), "n_classified": int((named & (cls >= 0)).sum()),
           "by_source": {s: dict(n=int(np.sum(named & (src == s))), strong=int(np.sum(named & (src == s) & (cls == 2))),
                                 weak=int(np.sum(named & (src == s) & (cls == 1))), none=int(np.sum(named & (src == s) & (cls == 0))))
                         for s in np.unique(src[named & (cls >= 0)])}}
    log(f"\n== 1 census: {out['n_classified']} of {out['n_named']} test stars in the named groups have a Spitzer class")
    for s, r in out["by_source"].items():
        log(f"   {s:16s} {r['n']:4d}: strong {r['strong']:3d}, weak/evolved {r['weak']:3d}, diskless {r['none']:4d}")
    ok = named & (wise >= 0)
    # detection rates
    det = {}
    for nm, sel in (("strong", cls == 2), ("weak", cls == 1), ("any", cls >= 1), ("none", cls == 0)):
        k = ok & sel
        det[nm] = rate(wise[k] == 1)
    out["wise_given_spitzer"] = det
    log("   WISE disc rate given the Spitzer class: " + ", ".join(f"{k} {v[0]}/{v[1]} = {v[2]:.2f}" for k, v in det.items()))
    any_ = ok & (cls >= 1)
    strong = ok & (cls == 2)
    t = np.nanpercentile(lw[ok & (cls >= 0)], [33.3, 66.7])
    ter = np.digitize(lw, t)
    out["by_lambda_tercile"] = {nm: [rate(wise[sel & (ter == i) & np.isfinite(lw)] == 1) for i in range(3)]
                                for nm, sel in (("any", any_), ("strong", strong), ("none", ok & (cls == 0)))}
    out["lambda_tercile_edges_within"] = [float(x) for x in t]
    out["lambda_tercile_medians_within"] = [float(np.median(lw[ok & (cls >= 0) & (ter == i) & np.isfinite(lw)])) for i in range(3)]
    for nm in ("any", "strong", "none"):
        log(f"   detection by Lambda* tercile (within groups), Spitzer {nm:6s}: "
            + "  ".join(f"{a}/{b} = {c:.2f}" for a, b, c in out["by_lambda_tercile"][nm]))
    out["by_population"] = {nm: {p: rate(wise[sel & (pop == p)] == 1) for p in ("cold", "warm")} for nm, sel in (("any", any_), ("strong", strong))}
    log("   detection by population, any disc: " + "  ".join(f"{p} {v[0]}/{v[1]}" for p, v in out["by_population"]["any"].items())
        + ";  strong: " + "  ".join(f"{p} {v[0]}/{v[1]}" for p, v in out["by_population"]["strong"].items()))
    out["by_group"] = {gg: rate(wise[any_ & (g == gg)] == 1) for gg in NAMED}
    # logistic model of detection among Spitzer discs
    models = {}
    G, col = np.asarray(o["G"], float), np.asarray(o["bp_rp"], float)
    for nm, sel in (("any", any_), ("strong", strong)):
        k = sel & np.isfinite(lw) & np.isfinite(G) & np.isfinite(col)
        y = (wise[k] == 1).astype(float)
        terms = [lw[k], G[k] - 16, col[k] - 2]
        gk = g[k]
        b, e = df.logit_terms(y, terms, gk)
        r = dict(n=int(k.sum()), n_det=int(y.sum()), or_lambda=float(np.exp(b[0])),
                 or_lambda_ci95=[float(np.exp(b[0] - 1.96 * e[0])), float(np.exp(b[0] + 1.96 * e[0]))],
                 or_G=float(np.exp(b[1])), or_G_ci95=[float(np.exp(b[1] - 1.96 * e[1])), float(np.exp(b[1] + 1.96 * e[1]))],
                 or_bprp=float(np.exp(b[2])), or_bprp_ci95=[float(np.exp(b[2] - 1.96 * e[2])), float(np.exp(b[2] + 1.96 * e[2]))])
        kb = k & np.isfinite(bg)
        if kb.sum() > 20:
            b2, e2 = df.logit_terms((wise[kb] == 1).astype(float), [lw[kb], G[kb] - 16, col[kb] - 2, bg[kb]], g[kb])
            r["with_background"] = dict(n=int(kb.sum()), or_lambda=float(np.exp(b2[0])),
                                        or_lambda_ci95=[float(np.exp(b2[0] - 1.96 * e2[0])), float(np.exp(b2[0] + 1.96 * e2[0]))],
                                        or_bg=float(np.exp(b2[3])))
        kp = k & np.isin(pop, ["cold", "warm"])
        b3, e3 = df.logit_terms((wise[kp] == 1).astype(float), [lw[kp], (pop[kp] == "cold").astype(float)], g[kp])
        r["with_population"] = dict(n=int(kp.sum()), or_lambda=float(np.exp(b3[0])), or_cold=float(np.exp(b3[1])),
                                    or_cold_ci95=[float(np.exp(b3[1] - 1.96 * e3[1])), float(np.exp(b3[1] + 1.96 * e3[1]))])
        models[nm] = r
        log(f"   detection model, Spitzer {nm} discs ({r['n']}, {r['n_det']} found by WISE): odds per unit Lambda* "
            f"{r['or_lambda']:.2f} [{r['or_lambda_ci95'][0]:.2f}, {r['or_lambda_ci95'][1]:.2f}], per mag G {r['or_G']:.2f}, "
            f"per mag BP-RP {r['or_bprp']:.2f}"
            + (f"; with background {r['with_background']['or_lambda']:.2f}" if "with_background" in r else "")
            + f"; cold population {r['with_population']['or_cold']:.2f} [{r['with_population']['or_cold_ci95'][0]:.2f}, "
              f"{r['with_population']['or_cold_ci95'][1]:.2f}]")
    out["detection_model"] = models
    # the bias a detection gradient could cause: for rare discs, observed odds ~ true odds x detection odds
    m = models["any"]
    out["bias_bound"] = dict(central=m["or_lambda"], lower=m["or_lambda_ci95"][0], upper=m["or_lambda_ci95"][1])
    # the primary test with Spitzer classes
    tests = {}
    base = named & (cls >= 0)
    for nm, sel, lab in (("spitzer_any", base, cls >= 1), ("spitzer_strong", base & (cls != 1), cls == 2),
                         ("spitzer_weak_vs_none", base & (cls != 2), cls == 1),
                         ("wise_same_stars", base & (wise >= 0), wise == 1)):
        t = o[sel]
        t["disc"] = lab[sel].astype(int)
        labs, keep = dd.strata(t, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
        r = dd.test(f"Orion, {nm}", t, labs, keep)
        tests[nm] = {k: r[k] for k in ("n", "n_disc", "n_strata", "p_perm", "odds_ratio_per_lambda", "or_ci95")}
    out["tests"] = tests
    log("   tests with Spitzer classes: " + "; ".join(f"{k} {v['odds_ratio_per_lambda']:.2f} [{v['or_ci95'][0]:.2f}, "
                                                    f"{v['or_ci95'][1]:.2f}] (n {v['n']}, discs {v['n_disc']}, p {v['p_perm']:.3f})"
                                                    for k, v in tests.items()))
    return out


def wise_terms():
    """Per-star W1-W2 colour above the photosphere (mag) and its total noise (photometry and locus scatter), Orion."""
    import wise_discs as wd
    R = wd.regions()
    allp = [wd.phot(t) for t in R.values()]
    x = np.concatenate([p["bprp"] for p in allp])
    ok = np.concatenate([p["ok12"] for p in allp])
    L12 = wd.locus(x, np.concatenate([p["w1"] - p["w2"] for p in allp]), ok)
    t = R["orion"]
    p = wd.phot(t)
    exc = (p["w1"] - p["w2"]) - L12[0](p["bprp"])
    sig = np.hypot(np.hypot(p["e1"], p["e2"]), L12[1](p["bprp"]))
    return Table({"dr4_source_id": np.asarray(t["dr4_source_id"], np.int64), "exc12": exc, "sig12": sig})


def injection(o, rng, n_draw=200):
    """Inject W1-W2 disc excesses into the photometry of every discless test star and ask whether WISE would see them."""
    g = np.asarray(o["group"]).astype(str)
    named = np.isin(g, NAMED)
    wise = np.asarray(o["disc12"], int)
    exc, sig = np.asarray(o["exc12"], float), np.asarray(o["sig12"], float)
    lam = np.asarray(o["lam4"], float)
    lw = within(lam, g)
    ex = exc / sig                                                     # the star's own measured excess, in sigma
    # excess distribution of real discs: Spitzer-confirmed discs in Orion, as measured by WISE (mag above the locus)
    spz = np.asarray(o["spz"], int)
    pool = exc[named & (spz >= 1) & np.isfinite(exc)]
    out = {"pool_n": int(len(pool)), "pool_median_mag": float(np.median(pool)),
           "pool_quantiles_mag": [float(q) for q in np.percentile(pool, [10, 25, 50, 75, 90])]}
    k = named & (wise == 0) & np.isfinite(ex) & np.isfinite(lw)
    log(f"\n== 1b injection: {k.sum()} discless test stars in the named groups; excesses from {len(pool)} Spitzer discs "
        f"(median {np.median(pool):.2f} mag above the photosphere)")
    # detection probability per star for a disc drawn from the pool, and for fixed excesses
    D = rng.choice(pool, size=(n_draw, k.sum()))
    pdet = np.mean(ex[k][None, :] + D / sig[k][None, :] > 4.0, axis=0)
    o["p_inject"] = np.nan
    o["p_inject"][np.flatnonzero(k)] = pdet
    rho = spearmanr(lw[k], pdet)
    out["p_det_mean"] = float(pdet.mean())
    out["spearman_lambda_pdet"] = [float(rho.statistic), float(rho.pvalue)]
    t = np.nanpercentile(lw[k], [33.3, 66.7])
    ter = np.digitize(lw[k], t)
    out["p_det_by_tercile"] = [float(pdet[ter == i].mean()) for i in range(3)]
    fixed = {}
    for d in (0.1, 0.2, 0.3, 0.5):
        pd_ = (ex[k] + d / sig[k] > 4.0).astype(float)
        fixed[str(d)] = [float(pd_[ter == i].mean()) for i in range(3)]
    out["fixed_excess_by_tercile"] = fixed
    vc = np.asarray(o["vcomp"]).astype(str)[k]
    pop = np.where(np.char.endswith(vc, "|cold"), "cold", np.where(np.array([x.endswith(("|mid", "|hot", "|single")) for x in vc]), "warm", "other"))
    out["p_det_by_population"] = {p: float(pdet[pop == p].mean()) for p in ("cold", "warm")}
    qe = np.nanpercentile(lw[k], [20, 40, 60, 80])
    qb = np.digitize(lw[k], qe)
    out["quintiles"] = [dict(lam_within=float(np.median(lw[k][qb == i])), p_det=float(pdet[qb == i].mean()),
                             p_det_cold=float(pdet[(qb == i) & (pop == "cold")].mean()) if np.any((qb == i) & (pop == "cold")) else None,
                             p_det_warm=float(pdet[(qb == i) & (pop == "warm")].mean()) if np.any((qb == i) & (pop == "warm")) else None)
                        for i in range(5)]
    # the odds-ratio bias: logistic model of injected detections on Lambda* with the primary strata
    labs, keep = dd.strata(o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    kk = k & keep
    sel = np.flatnonzero(kk)
    pk = np.asarray(o["p_inject"], float)[sel]
    # expected-count logistic fit (weights = n_draw), equivalent to fitting all draws
    y = np.concatenate([np.ones(len(sel)), np.zeros(len(sel))])
    w = np.concatenate([pk, 1 - pk])
    X = np.column_stack([np.concatenate([lam[sel]] * 2)] + [np.concatenate([(labs[sel] == L)] * 2).astype(float) for L in np.unique(labs[sel])])
    b = np.zeros(X.shape[1])
    for _ in range(50):
        pr = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        H = X.T @ (X * (w * pr * (1 - pr))[:, None]) + 1e-6 * np.eye(X.shape[1])
        b = b + np.linalg.solve(H, X.T @ (w * (y - pr)))
    out["detection_or_per_lambda"] = float(np.exp(b[0]))
    log(f"   mean detection probability {pdet.mean():.2f}; against Lambda* within groups Spearman {rho.statistic:+.3f} "
        f"(p={rho.pvalue:.2g}); by tercile " + " / ".join(f"{x:.2f}" for x in out["p_det_by_tercile"])
        + f"; detection odds per unit Lambda* {np.exp(b[0]):.3f}")
    log("   fixed excess (mag) by Lambda* tercile: " + "; ".join(f"{d}: " + "/".join(f"{x:.2f}" for x in v) for d, v in fixed.items()))
    log("   by population: " + ", ".join(f"{p} {v:.2f}" for p, v in out["p_det_by_population"].items()))
    # the primary test with each star weighted by its inverse detection probability (discless stars) is not
    # defined for the discs themselves; instead correct the odds ratio by the detection gradient
    return out


def thresholds(o):
    """The primary test with stricter and looser WISE excess thresholds, in sigma and in magnitudes."""
    w = np.asarray(o["disc12"], int)
    ex = np.asarray(o["exc12"], float) / np.asarray(o["sig12"], float)
    ok = np.isfinite(ex) & (w >= 0)
    out = {}
    for name, flag in ([(f"{c}sigma", ex > c) for c in (3, 4, 5, 6, 8)]
                       + [(f"4sigma_{a}mag", (ex > 4) & (np.asarray(o["exc12"], float) > a)) for a in (0.15, 0.2, 0.3)]):
        t = o[ok]
        t["disc"] = flag[ok].astype(int)
        r = quiet(dd.test, name, t, *quiet(dd.strata, t, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS))
        out[name] = {kk: r[kk] for kk in ("n", "n_disc", "p_perm", "odds_ratio_per_lambda", "or_ci95")}
    log("\n== 1c thresholds: " + "; ".join(f"{k} {v['odds_ratio_per_lambda']:.2f} ({v['n_disc']} discs, p={v['p_perm']:.3f})" for k, v in out.items()))
    return out


# ------------------------------------------------------------------ 2 statistics
def quiet(f, *a, **k):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def orfit(lam, y, lab):
    b, e = df.logit_terms(y.astype(float), [lam], lab)
    return float(b[0]), float(e[0])


def strat_or(t, col="lam4"):
    """Odds per unit Lambda* with the primary strata (group x colour x G) of table t, Wald interval."""
    labs, keep = quiet(dd.strata, t, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    b, e = orfit(np.asarray(t[col], float)[keep], np.asarray(t["disc"], int)[keep], labs[keep])
    return b, e, int(keep.sum())


def lambda_oos(Xq, Xt, ks, k_bg, qref, self_in_tracers=False):
    """Lambda* of query points measured against a separate tracer set (same estimator as lodestar())."""
    from scipy.spatial import cKDTree
    from scipy.special import gammainc
    from scipy.stats import gamma as gamma_dist
    ks = np.asarray(ks, int)
    tree = cKDTree(Xt)
    r_t = tree.query(Xt, k=[int(k) + 1 for k in ks], workers=-1)[0]
    off = 1 if self_in_tracers else 0
    r_q = tree.query(Xq, k=[int(k) + off for k in ks], workers=-1)[0]
    _, idx = tree.query(Xq, k=k_bg + off, workers=-1)
    idx = idx[:, off:]
    r_ref = np.stack([np.quantile(r_t[idx, i], qref, axis=1) for i in range(len(ks))], axis=1)
    u = gamma_dist.ppf(qref, ks.astype(float))[None, :] * (r_q / r_ref) ** 3
    Lam = np.log2(ks[None, :] / u)
    p = gammainc(ks[None, :].astype(float), u)
    i = np.argmin(p, axis=1)
    return Lam[np.arange(len(Xq)), i], Lam


def scale_checks(o):
    """Lambda at fixed neighbour scales (no selection) and Lambda* from tracers that exclude every test star."""
    import dr4_compare as dc
    from lodestar import lodestar
    t, ok3, ok4 = dc.load_orion()
    both = ok3 & ok4 & ~t.meta["moved"]
    f = lambda c: np.asarray(t[f"{c}_4"], float)[both]
    X = dc.unit_vec(np.radians(f("l")), np.radians(f("b"))) * (1000 / f("parallax"))[:, None]
    ids = np.asarray(t["dr4_source_id"], np.int64)[both]
    r = lodestar(X, k=dc.K, k_bg=dc.KBG["Orion"], q=0.01, qref=dc.QREF)
    pos = {s: i for i, s in enumerate(ids)}
    oi = np.array([pos.get(int(s), -1) for s in np.asarray(o["dr4_source_id"], np.int64)])
    g = np.asarray(o["group"]).astype(str)
    test = np.isin(g, NAMED) & (np.asarray(o["disc12"], int) >= 0) & (oi >= 0)
    out = {"n_test": int(test.sum()), "n_all": int(len(X))}
    lam_rec = r.Lambda_star[oi[test]]
    out["recomputed_vs_used_max_abs"] = float(np.nanmax(np.abs(lam_rec - np.asarray(o["lam4"], float)[test])))
    kstar = r.k_star[oi[test]]
    out["k_star_fraction"] = {str(k): float(np.mean(kstar == k)) for k in dc.K}
    ref = strat_or(o[test])
    out["selected"] = dict(odds=float(np.exp(ref[0])), ci95=[float(np.exp(ref[0] - 1.96 * ref[1])), float(np.exp(ref[0] + 1.96 * ref[1]))], n=ref[2])
    log(f"\n== 2a scale selection: {test.sum()} test stars; Lambda* recomputed matches (max diff {out['recomputed_vs_used_max_abs']:.1e}); "
        f"k* = " + ", ".join(f"{k}: {v:.2f}" for k, v in out["k_star_fraction"].items()) + f"; selected scale {out['selected']['odds']:.2f}")
    out["fixed_k"] = {}
    tt = o[test]
    for i, k in enumerate(dc.K):
        tt["lam_k"] = r.Lambda[oi[test], i]
        res = quiet(dd.test, f"k={k}", _with_lam(tt, "lam_k"), *quiet(dd.strata, _with_lam(tt, "lam_k"), gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS))
        out["fixed_k"][str(k)] = {kk: res[kk] for kk in ("n", "n_disc", "p_perm", "odds_ratio_per_lambda", "or_ci95")}
    log("   fixed scales, no selection: " + "; ".join(f"k={k}: {v['odds_ratio_per_lambda']:.2f} [{v['or_ci95'][0]:.2f}, {v['or_ci95'][1]:.2f}] "
                                                     f"p={v['p_perm']:.4f}" for k, v in out["fixed_k"].items()))
    # tracers without the test stars
    tracer = np.ones(len(X), bool)
    tracer[oi[test]] = False
    chk, _ = lambda_oos(X[oi[test]], X, dc.K, dc.KBG["Orion"], dc.QREF, self_in_tracers=True)
    lo, _ = lambda_oos(X[oi[test]], X[tracer], dc.K, dc.KBG["Orion"], dc.QREF)
    out["oos_check_corr"] = float(np.corrcoef(chk, lam_rec)[0, 1])
    tt["lam_oos"] = lo
    res = dd.test("Orion, Lambda* from tracers without the test stars", _with_lam(tt, "lam_oos"),
                  *quiet(dd.strata, _with_lam(tt, "lam_oos"), gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS), by_group=False)
    out["tracers_without_test_stars"] = {kk: res[kk] for kk in ("n", "n_disc", "p_perm", "odds_ratio_per_lambda", "or_ci95")}
    out["tracers_without_test_stars"].update(n_tracers=int(tracer.sum()), corr_with_lam4=float(np.corrcoef(lo, lam_rec)[0, 1]))
    log(f"   estimator check (all stars as tracers) correlation {out['oos_check_corr']:.4f}; without the {test.sum()} test stars "
        f"({tracer.sum()} tracers): correlation with Lambda* {out['tracers_without_test_stars']['corr_with_lam4']:.3f}")
    return out


def _with_lam(t, col):
    t = t.copy()
    t["lam4"] = t[col]
    return t


def model_checks(o):
    """Per-group slopes and their random-effects pooling; Lambda* in bins and with a spline term."""
    from scipy.stats import chi2
    g = np.asarray(o["group"]).astype(str)
    t = o[np.isin(g, NAMED) & (np.asarray(o["disc12"], int) >= 0)]
    labs, keep = quiet(dd.strata, t, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    t, labs = t[keep], labs[keep]
    lam, y = np.asarray(t["lam4"], float), np.asarray(t["disc"], int)
    gg = np.array([L.split("|")[0] for L in labs])
    out = {"per_group": {}}
    bs, vs = [], []
    for G_ in NAMED:
        k = gg == G_
        b, e = orfit(lam[k], y[k], labs[k])
        out["per_group"][G_] = dict(n=int(k.sum()), n_disc=int(y[k].sum()), odds=float(np.exp(b)),
                                    ci95=[float(np.exp(b - 1.96 * e)), float(np.exp(b + 1.96 * e))])
        bs.append(b); vs.append(e ** 2)
    bs, vs = np.array(bs), np.array(vs)
    w = 1 / vs
    bf = np.sum(w * bs) / w.sum()
    Q = float(np.sum(w * (bs - bf) ** 2))
    tau2 = max(0.0, (Q - (len(bs) - 1)) / (w.sum() - np.sum(w ** 2) / w.sum()))
    wr = 1 / (vs + tau2)
    br, er = np.sum(wr * bs) / wr.sum(), np.sqrt(1 / wr.sum())
    out["random_effects"] = dict(odds=float(np.exp(br)), ci95=[float(np.exp(br - 1.96 * er)), float(np.exp(br + 1.96 * er))],
                                 tau=float(np.sqrt(tau2)), Q=Q, p_heterogeneity=float(chi2.sf(Q, len(bs) - 1)),
                                 I2=float(max(0.0, (Q - (len(bs) - 1)) / Q)) if Q > 0 else 0.0)
    R = out["random_effects"]
    log("\n== 2b models: per group " + "; ".join(f"{k} {v['odds']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]" for k, v in out["per_group"].items())
        + f"\n   random slopes (DerSimonian-Laird): {R['odds']:.2f} [{R['ci95'][0]:.2f}, {R['ci95'][1]:.2f}], tau {R['tau']:.2f}, "
          f"heterogeneity p = {R['p_heterogeneity']:.2f}")

    def loglik(cols):
        X = np.column_stack(cols + [(labs == L).astype(float) for L in np.unique(labs)])
        from carina_inference import logit_fit
        bb, _ = logit_fit(X, y.astype(float))
        pr = np.clip(1 / (1 + np.exp(-np.clip(X @ bb, -30, 30))), 1e-12, 1 - 1e-12)
        return float(np.sum(y * np.log(pr) + (1 - y) * np.log(1 - pr))), bb
    l0, _ = loglik([])
    l1, b1 = loglik([lam])
    q = np.quantile(lam, [0.25, 0.5, 0.75])
    qb = np.digitize(lam, q)
    l4, b4 = loglik([(qb == i).astype(float) for i in (1, 2, 3)])
    kn = np.quantile(lam, [0.1, 0.5, 0.9])
    rcs = lambda x: (np.clip(x - kn[0], 0, None) ** 3 - np.clip(x - kn[1], 0, None) ** 3 * (kn[2] - kn[0]) / (kn[2] - kn[1])
                     + np.clip(x - kn[2], 0, None) ** 3 * (kn[1] - kn[0]) / (kn[2] - kn[1])) / (kn[2] - kn[0]) ** 2
    l2, _ = loglik([lam, rcs(lam)])
    out["quartiles"] = dict(edges=[float(x) for x in q], odds_vs_lowest=[1.0] + [float(np.exp(b4[i])) for i in range(3)],
                            disc_rate=[float(y[qb == i].mean()) for i in range(4)], n=[int(np.sum(qb == i)) for i in range(4)],
                            p_vs_linear=float(chi2.sf(2 * (l4 - l1), 2)), p_vs_none=float(chi2.sf(2 * (l4 - l0), 3)))
    out["spline"] = dict(p_nonlinear=float(chi2.sf(2 * (l2 - l1), 1)))
    out["linear"] = dict(p_lr=float(chi2.sf(2 * (l1 - l0), 1)))
    Qr = out["quartiles"]
    log(f"   Lambda* quartiles: odds vs lowest " + " / ".join(f"{x:.2f}" for x in Qr["odds_vs_lowest"])
        + f"; disc rate " + " / ".join(f"{x:.3f}" for x in Qr["disc_rate"])
        + f"; bins vs line p = {Qr['p_vs_linear']:.2f}; spline non-linearity p = {out['spline']['p_nonlinear']:.2f}; line vs none p = {out['linear']['p_lr']:.4f}")
    return out


def population_nulls(o, rng, nsim=300):
    """What the group-level and population tests return when discs follow population only, density only, or neither."""
    g = np.asarray(o["group"]).astype(str)
    vc = np.asarray(o["vcomp"]).astype(str)
    base = np.isin(g, NAMED) & (np.asarray(o["disc12"], int) >= 0) & ~np.char.endswith(vc, "none") & (vc != "")
    t = o[base].copy()
    vc = np.asarray(t["vcomp"]).astype(str)
    cold = np.char.endswith(vc, "|cold").astype(float)
    warm = np.array([x.endswith(("|hot", "|mid", "|single")) for x in vc])
    lam = np.asarray(t["lam4"], float)
    labs, _ = quiet(dd.strata, t, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    from carina_inference import logit_fit
    y0 = np.asarray(t["disc"], int)

    def fitp(cols):
        X = np.column_stack(cols + [(labs == L).astype(float) for L in np.unique(labs)])
        bb, _ = logit_fit(X, y0.astype(float))
        return 1 / (1 + np.exp(-np.clip(X @ bb, -30, 30))), bb

    p_null, _ = fitp([])
    p_pop, bpop = fitp([cold])
    p_lam, blam = fitp([lam])
    p_both, bboth = fitp([lam, cold])

    def three(y):
        tt = t.copy()
        tt["disc"] = y
        r = {}
        r["group"] = np.exp(strat_or(tt)[0])
        tc = tt.copy()
        tc["group"] = tc["vcomp"]
        r["components"] = np.exp(strat_or(tc)[0])
        b, e, _ = strat_or(tc[warm])
        r["warm"], r["warm_sig"] = np.exp(b), abs(b / e) > 1.96
        return r
    obs = three(y0)
    out = {"observed": {k: float(v) for k, v in obs.items() if k != "warm_sig"},
           "fitted": dict(cold_odds_population_only=float(np.exp(bpop[0])), lambda_odds_density_only=float(np.exp(blam[0])),
                          both=[float(np.exp(bboth[0])), float(np.exp(bboth[1]))])}
    log(f"\n== 2c population nulls ({len(t)} stars): observed group {obs['group']:.2f}, velocity components {obs['components']:.2f}, "
        f"warm only {obs['warm']:.2f}")
    for name, pp in (("neither", p_null), ("population only", p_pop), ("density only", p_lam), ("both", p_both)):
        R = [three(rng.binomial(1, pp)) for _ in range(nsim)]
        r = {}
        for key in ("group", "components", "warm"):
            v = np.log([x[key] for x in R])
            r[key] = dict(median=float(np.exp(np.median(v))), ci95=[float(np.exp(np.percentile(v, 2.5))), float(np.exp(np.percentile(v, 97.5)))])
        r["warm_significant_fraction"] = float(np.mean([x["warm_sig"] for x in R]))
        lg = np.log([x["group"] for x in R]); lc = np.log([x["components"] for x in R])
        r["share_removed_by_components"] = float(np.median(1 - lc / lg)) if name != "neither" else None
        out[name] = r
        log(f"   {name:16s}: group {r['group']['median']:.2f} [{r['group']['ci95'][0]:.2f}, {r['group']['ci95'][1]:.2f}], "
            f"components {r['components']['median']:.2f}, warm {r['warm']['median']:.2f} [{r['warm']['ci95'][0]:.2f}, "
            f"{r['warm']['ci95'][1]:.2f}] (significant in {r['warm_significant_fraction']:.2f})"
            + (f"; share removed by components {r['share_removed_by_components']:.2f}" if r["share_removed_by_components"] is not None else ""))
    out["observed_share_removed"] = float(1 - np.log(obs["components"]) / np.log(obs["group"]))
    return out


def spatial_null(o, rng, nsim=200, n_perm=1000, n_boot=200):
    """Discs that vary smoothly over the sky but not with Lambda*: how often each test calls it significant."""
    import disc_review as drv
    g = np.asarray(o["group"]).astype(str)
    t = o[np.isin(g, NAMED) & (np.asarray(o["disc12"], int) >= 0)].copy()
    labs, keep = quiet(dd.strata, t, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    t, labs = t[keep], labs[keep]
    lam, y0 = np.asarray(t["lam4"], float), np.asarray(t["disc"], int)
    l, b = drv.lb(t)
    rate = {L: y0[labs == L].mean() for L in np.unique(labs)}
    base = np.log(np.array([rate[L] for L in labs]) / (1 - np.array([rate[L] for L in labs])))
    blk = np.char.add(np.floor(l).astype(int).astype(str), np.char.add(":", np.floor(b).astype(int).astype(str)))
    ub = np.unique(blk)
    members = {u: np.flatnonzero(blk == u) for u in ub}
    nodes_l = np.arange(l.min() - 2, l.max() + 2, 0.5)
    nodes_b = np.arange(b.min() - 2, b.max() + 2, 0.5)
    NL, NB = np.meshgrid(nodes_l, nodes_b)
    NL, NB = NL.ravel(), NB.ravel()
    W = np.exp(-0.5 * (((l[:, None] - NL[None, :]) * np.cos(np.radians(b))[:, None]) ** 2 + (b[:, None] - NB[None, :]) ** 2) / 1.0 ** 2)
    out = {}
    for amp in (0.5, 1.0):
        hits = {"perm": 0, "wald": 0, "block": 0}
        corr = []
        for _ in range(nsim):
            f = W @ rng.normal(size=len(NL))
            f = amp * (f - f.mean()) / f.std()
            y = rng.binomial(1, 1 / (1 + np.exp(-(base + f))))
            corr.append(spearmanr(lam, f).statistic)
            inf = df.informative(labs, y, np.ones(len(y), bool))      # as in the real test: strata with both classes
            li, yi, si = lam[inf], y[inf], labs[inf]
            obs = dd.stat(li, yi, si)
            null = np.array([dd.stat(dd.permute(li, si, rng), yi, si) for _ in range(n_perm)])
            hits["perm"] += (1 + np.sum(np.abs(null) >= abs(obs))) / (1 + n_perm) < 0.05
            bb, ee = orfit(li, yi, si)
            hits["wald"] += abs(bb / ee) > 1.96
            bs = []
            for _ in range(n_boot):
                idx = np.concatenate([members[u] for u in rng.choice(ub, len(ub), replace=True)])
                idx = idx[inf[idx]]
                if y[idx].sum() >= 5:
                    bs.append(orfit(lam[idx], y[idx], labs[idx])[0])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            hits["block"] += (lo > 0) or (hi < 0)
        out[str(amp)] = {k: float(v / nsim) for k, v in hits.items()}
        out[str(amp)]["field_lambda_corr_sd"] = float(np.std(corr))
        log(f"   smooth sky field, logit amplitude {amp}: false positives permutation {out[str(amp)]['perm']:.3f}, "
            f"Wald {out[str(amp)]['wald']:.3f}, 1-degree blocks {out[str(amp)]['block']:.3f}")
    return out


def embedded(o):
    """Densities and encounter probabilities if each group began as a compact embedded cluster (Plummer, half-mass radius r_h)."""
    import disc_age_env as dae
    import disc_traceback as dt
    s, _, _ = dt.sample()
    g = np.asarray(s["group"]).astype(str)
    out = {}
    log("\n== 2d embedded phase: mean density inside r_h and P(encounter < 100 au) in 1 Myr (0.5-2 Myr)")
    for G_ in NAMED:
        n_obs = int(np.sum(g == G_))
        N = n_obs * dae.COMPLETENESS
        M = 0.5 * N
        r = {"n_observed": n_obs, "n_total": float(N), "rows": {}}
        for rh in (0.1, 0.3, 0.5, 1.0):
            rho = 0.5 * N / (4 / 3 * np.pi * rh ** 3)
            v = np.sqrt(0.4 * dae.G_PC * M / rh)
            b = dae.B_AU / 206265.0
            sig = np.pi * b ** 2 * (1 + 2 * dae.G_PC * dae.M_TOT / (b * v ** 2))
            pe = {str(t_): float(1 - np.exp(-rho * sig * v * 1.0227 * t_)) for t_ in (0.5, 1.0, 2.0)}
            r["rows"][str(rh)] = dict(density=float(rho), v_kms=float(v), p_enc=pe)
        out[G_] = r
        log(f"   {G_:14s} N ~ {N:.0f}: " + "; ".join(f"r_h {rh} pc: {x['density']:.1e} pc^-3, {100 * x['p_enc']['1.0']:.1f}% "
                                                  f"({100 * x['p_enc']['0.5']:.1f}-{100 * x['p_enc']['2.0']:.1f})" for rh, x in r["rows"].items()))
    return out


def sample():
    o = ds.sample()
    o = dr.background({"orion": o})["orion"]
    vel, _ = dgn.assign_components()
    o = join(o, vel["dr4_source_id", "vcomp"], keys="dr4_source_id", join_type="left")
    o["vcomp"] = np.ma.filled(np.ma.asarray(o["vcomp"]).astype(str), "")
    o = join(o, wise_terms(), keys="dr4_source_id", join_type="left")
    for c in ("exc12", "sig12"):
        o[c] = np.ma.filled(np.ma.asarray(o[c], float), np.nan)
    return o


def main(parts=("census", "injection", "thresholds", "scale", "models", "populations", "spatial", "embedded")):
    o = sample()
    rng = np.random.default_rng(2027)
    f = DATA / "results_disc_checks.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    if "census" in parts:
        out["census"] = census(o)
    else:
        o["spz"], o["spz_src"] = spitzer_classes(o)
    if "injection" in parts:
        out["injection"] = injection(o, rng)
    if "thresholds" in parts:
        out["thresholds"] = thresholds(o)
    if "scale" in parts:
        out["scale"] = scale_checks(o)
    if "models" in parts:
        out["models"] = model_checks(o)
    if "populations" in parts:
        out["populations"] = population_nulls(o, rng)
    if "spatial" in parts:
        out["spatial"] = spatial_null(o, rng)
    if "embedded" in parts:
        out["embedded"] = embedded(o)
    f.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    import sys
    main(tuple(sys.argv[1:]) or ("census", "injection", "thresholds", "scale", "models", "populations", "spatial", "embedded"))
