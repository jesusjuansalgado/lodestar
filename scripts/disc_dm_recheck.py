"""
Recheck of the photometric age proxy dM without GSP-Phot reddening.

dM (disc_age.add_age) is G minus the GSP-Phot extinction A_G minus the distance modulus, relative to the
median sequence at the GSP-Phot intrinsic colour (positive = fainter = older). For these pre-main-sequence
stars GSP-Phot reddening is too large: for the isolated stars of the named groups the median E(BP-RP) is
1.30, which puts the median intrinsic BP-RP at 0.83 against an observed 2.60; the isochrone fit of
disc_inv_mass.py gives 0.49. This recomputes every dM-based number in the disc paper with two versions that
do not use GSP-Phot:
  uncorrected   G minus the distance modulus, relative to the median sequence at the observed BP-RP (bins of
                0.1 mag with at least 15 stars, as in add_age). Reddening moves a star along A_G = R E(BP-RP),
                R ~ 1.9; where the pre-main-sequence sequence has a similar slope the proxy barely moves (the
                slope is measured from BHAC15 below).
  clear         the same, on lines of sight with total Galactic A0 <= 0.5 only (as dM_raw in
                disc_origins.py)
Each version is validated first: within-group Spearman correlation with APOGEE log g and CIDA lithium (a
better age proxy correlates more strongly with them). Then, for each version, the paper's statements:
  Q1 disc rate by dM third (AgY, AgM, AgO) and its fall with age
  Q2 Lambda* with a dM-third stratum (AgSOR)        Q3 Lambda* within each dM third (AgTYOR, AgTMOR, AgTOOR)
  Q4 Spearman of Lambda* and dM within the named groups (AgRho)
  Q5 the age budget: the dM gradient per unit Lambda* (AbPhSlope; the paper's "the dense parts are older by
     photometric ages" needs its lower limit > 0), the odds it implies, its share of the signal, the
     shortfall (claim: > 2x), and the share combined over indicators (CombShare)
  Q6 within the warm components, Lambda* with dM added (ResORage; claim: changes by < 0.05)
  Q7 the young tail with dM (YtPh...)

    python scripts/disc_dm_recheck.py   -> data/results_disc_dm_recheck.json
"""
import json
import warnings

import numpy as np
from astropy.table import Table, join, unique
from scipy.stats import spearmanr

from lodestar.paths import DATA, data

import disc_age as da
import disc_age_env as dae
import disc_checks as dc
import disc_density as dd
import disc_generations as dgn
import disc_inv_mass as dim
import disc_origins as dor
import disc_robustness as dr

warnings.filterwarnings("ignore")
NAMED = ("ONC", "25 Ori/OB1a", "$\\lambda$ Ori", "$\\sigma$ Ori")
R_EXT = 1.9


def log(*a):
    print(*a, flush=True)


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c], float), np.nan) if c in t.colnames else np.full(len(t), np.nan)


def uncorrected(o, sel):
    """G minus distance modulus, relative to the running median at the observed BP-RP (stars in sel)."""
    X, Y, Z = (np.asarray(o[c], float) for c in "XYZ")
    M = np.asarray(o["G"], float) - 5 * np.log10(np.sqrt(X ** 2 + Y ** 2 + Z ** 2) / 10)
    col = np.asarray(o["bp_rp"], float)
    ok = sel & np.isfinite(M) & np.isfinite(col)
    edges = np.arange(np.nanmin(col[ok]), np.nanmax(col[ok]) + da.CBIN, da.CBIN)
    cen, med = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = ok & (col >= lo) & (col < hi)
        if k.sum() >= 15:
            cen.append(0.5 * (lo + hi)); med.append(np.median(M[k]))
    return np.where(ok, M - np.interp(col, cen, med), np.nan)


def isochrone_slopes():
    iso = dim.bhac15()
    out = {}
    for age in (2.0, 5.0, 8.0):
        I = dim.isochrone_at(iso, age)
        G, bp, rp = I[:, 2], I[:, 3], I[:, 4]
        c = bp - rp
        k = (c >= 1.2) & (c <= 3.4)
        s = np.gradient(G[k], c[k])
        out[str(age)] = dict(median=float(np.median(s)), p10=float(np.percentile(s, 10)), p90=float(np.percentile(s, 90)))
    return out


def within_spearman(v, w, g, sel):
    xs, ys = [], []
    for gg in NAMED:
        k = sel & (g == gg) & np.isfinite(v) & np.isfinite(w)
        if k.sum() >= 5:
            xs.append(v[k] - v[k].mean()); ys.append(w[k] - w[k].mean())
    if not xs:
        return dict(n=0)
    r = spearmanr(np.concatenate(xs), np.concatenate(ys))
    return dict(n=int(sum(len(x) for x in xs)), rho=float(r.statistic), p=float(r.pvalue))


def statements(o, name, rng):
    """Q1-Q7 for the dM now in o['dM']."""
    out = {}
    disc, dM, lam = np.asarray(o["disc"], int), fl(o, "dM"), np.asarray(o["lam4"], float)
    g = np.asarray(o["group"]).astype(str)
    named = np.isin(g, NAMED)
    has = np.isfinite(dM)
    ter = np.digitize(dM, np.nanpercentile(dM[has], [33.3, 66.7]))
    rates = [float(disc[has & (ter == i)].mean()) for i in range(3)]
    out["Q1_disc_rate_by_third"] = dict(n=int(has.sum()), rates=rates, falls=bool(rates[0] > rates[1] > rates[2]))
    oa = o[has]
    s = dc.quiet(da.stratified, "Orion, isolated", oa, "dM")
    out["Q2_age_stratum"] = dict(or_=s["odds_ratio_per_lambda"], ci=s["or_ci95"], p=s["p_perm"], n=s["n"], n_disc=s["n_disc"])
    terc = np.digitize(np.asarray(oa["dM"], float), np.nanpercentile(np.asarray(oa["dM"], float), [33.3, 66.7]))
    out["Q3_by_third"] = {}
    for i, nm in enumerate(("youngest", "middle", "oldest")):
        sub = oa[terc == i]
        r = dc.quiet(dd.test, f"{nm}", sub, *dd.strata(sub, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS))
        out["Q3_by_third"][nm] = dict(or_=r["odds_ratio_per_lambda"], ci=r["or_ci95"], p=r["p_perm"])
    out["Q4_lambda_dM"] = within_spearman(lam, dM, g, named)
    # Q5: age budget (disc_age_env.age_budget, dM part), with the stored reference odds and sensitivity
    AE = json.loads((DATA / "results_disc_age_env.json").read_text())["age_budget"]
    ln_or, sens = np.log(AE["observed_or"]), AE["dlogit_dlogt"]["2.5"]
    gr = dae.gradient(o, "dM", rng)
    boot = np.asarray(gr.pop("boot"))
    c0 = dae.CONV["dM"][0]
    dlt = c0 * gr["slope"]
    imp = float(np.exp(dlt * sens))
    out["Q5_budget"] = dict(gradient=gr, dlogt_per_lambda=float(dlt), implied_or=imp,
                            implied_or_ci95=[float(x) for x in np.sort(np.exp(np.percentile(c0 * boot * sens, [2.5, 97.5])))],
                            share=float(np.log(imp) / ln_or),
                            needed_over_measured=float((ln_or / sens) / dlt) if dlt > 0 else float("inf"))
    GE = json.loads((DATA / "results_disc_ges.json").read_text())["combined"]["estimates"]
    est = {k: (v["dlogt"], v["err"]) for k, v in GE.items()}
    est["dM"] = (dlt, c0 * (gr["ci95"][1] - gr["ci95"][0]) / 3.92)
    w = np.array([1 / e ** 2 for _, e in est.values()])
    mean = float(np.sum(w * np.array([v for v, _ in est.values()])) / w.sum())
    err = float(1 / np.sqrt(w.sum()))
    out["Q5_combined_share"] = dict(share=float(mean * sens / ln_or),
                                    ci=[float((mean - 1.96 * err) * sens / ln_or), float((mean + 1.96 * err) * sens / ln_or)])
    # Q6 and Q7
    W = dc.quiet(dor.residual, o)["warm_test"]
    out["Q6_warm"] = dict(or_=W["or_lambda"], or_with_age=W["or_lambda_with_age"], change=float(W["or_lambda_with_age"] - W["or_lambda"]),
                          n=W["n"], n_disc=W["n_disc"])
    yt = dc.quiet(dgn.young_tail, o, "dM", rng)
    out["Q7_young_tail"] = dict(n=yt["n"], young_fifth=dict(or_=yt["young_fifth"]["or_per_lambda"], ci=yt["young_fifth"]["or_ci95"],
                                                            p=yt["young_fifth"]["p_perm"])) if "young_fifth" in yt else dict(n=yt["n"])
    return out


def show(name, r):
    f = lambda x: f"{x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]"
    q1, q2, q3, q4, q5, c, q6 = (r[k] for k in ("Q1_disc_rate_by_third", "Q2_age_stratum", "Q3_by_third", "Q4_lambda_dM",
                                                 "Q5_budget", "Q5_combined_share", "Q6_warm"))
    log(f"\n== {name}")
    log(f"   Q1 disc rate youngest/middle/oldest third: " + " / ".join(f"{100 * x:.1f}%" for x in q1["rates"])
        + f" (n {q1['n']}; falls: {q1['falls']})")
    log(f"   Q2 Lambda* with a dM-third stratum: {f([q2['or_'], *q2['ci']])} (p {q2['p']:.4f}; {q2['n']} stars, {q2['n_disc']} discs)")
    log("   Q3 within thirds: " + ", ".join(f"{k} {f([v['or_'], *v['ci']])}" for k, v in q3.items()))
    log(f"   Q4 Spearman Lambda* vs dM within groups: {q4['rho']:+.3f} (p {q4['p']:.2g}, n {q4['n']})")
    gr = q5["gradient"]
    log(f"   Q5 dM gradient per unit Lambda*: {gr['slope']:+.3f} [{gr['ci95'][0]:+.3f}, {gr['ci95'][1]:+.3f}] (n {gr['n']}); "
        f"implied odds {q5['implied_or']:.2f} [{q5['implied_or_ci95'][0]:.2f}, {q5['implied_or_ci95'][1]:.2f}]; share {100 * q5['share']:.0f}%; "
        f"needed {q5['needed_over_measured']:.1f} x measured; combined share {100 * c['share']:.0f}% [{100 * c['ci'][0]:.0f}, {100 * c['ci'][1]:.0f}]")
    log(f"   Q6 warm components: Lambda* {q6['or_']:.2f}, with dM {q6['or_with_age']:.2f} (change {q6['change']:+.3f})")
    if "young_fifth" in r["Q7_young_tail"]:
        y = r["Q7_young_tail"]["young_fifth"]
        log(f"   Q7 young tail (youngest fifth): {f([y['or_'], *y['ci']])} (p {y['p']:.3f}, n {r['Q7_young_tail']['n']})")


def main():
    out = {"isochrone_slopes": isochrone_slopes(), "R": R_EXT}
    log("== BHAC15 sequence slope dG/d(BP-RP) for 1.2 <= BP-RP <= 3.4 (reddening vector R = 1.9): "
        + "; ".join(f"{a} Myr median {v['median']:.2f} (10-90%: {v['p10']:.2f}-{v['p90']:.2f})" for a, v in out["isochrone_slopes"].items()))
    o = dc.quiet(dgn.with_indicators)
    m = Table.read(data("orion_dr4_match.ecsv"))["dr4_source_id", "dr3_source_id"]
    m["dr4_source_id"] = np.ma.filled(np.ma.asarray(m["dr4_source_id"]).astype(np.int64), -1)
    if "dr3_source_id" not in o.colnames:
        o = join(o, unique(m[m["dr4_source_id"] > 0], keys="dr4_source_id"), keys="dr4_source_id", join_type="left")
    a0 = dr.tge("orion", np.ma.filled(np.ma.asarray(o["dr3_source_id"]).astype(np.int64), 0))
    allstars = np.ones(len(o), bool)
    versions = {"GSP-Phot (paper)": fl(o, "dM"),
                "uncorrected": uncorrected(o, allstars),
                "uncorrected, clear lines of sight (A0 <= 0.5)": uncorrected(o, np.isfinite(a0) & (a0 <= 0.5))}
    g = np.asarray(o["group"]).astype(str)
    named = np.isin(g, NAMED)
    # reddening: GSP-Phot against the isochrone fit (disc_inv_mass.masses: along A_G = 1.9 E(BP-RP) onto BHAC15 at
    # the group ages), on the same stars: the isolated stars of the named groups
    _, e_iso = dim.masses(o[named], dim.bhac15())
    e_gsp = fl(o, "ebpminrp_gspphot")[named]
    both = np.isfinite(e_iso) & np.isfinite(e_gsp)
    out["reddening"] = dict(n=int(both.sum()), median_ebprp_gspphot=float(np.median(e_gsp[both])),
                            median_ebprp_isochrone=float(np.median(e_iso[both])),
                            median_bprp_observed=float(np.nanmedian(fl(o, "bp_rp")[named])),
                            median_bprp_intrinsic_gspphot=float(np.nanmedian(fl(o, "c0")[named])))
    rd = out["reddening"]
    log(f"\n== reddening, isolated stars of the named groups ({rd['n']}): median E(BP-RP) GSP-Phot {rd['median_ebprp_gspphot']:.2f}, "
        f"isochrone fit {rd['median_ebprp_isochrone']:.2f}; median BP-RP observed {rd['median_bprp_observed']:.2f}, "
        f"intrinsic by GSP-Phot {rd['median_bprp_intrinsic_gspphot']:.2f}")
    out["validation"] = {}
    log("\n== validation: within-group Spearman with spectroscopic age indicators (positive = consistent)")
    for name, v in versions.items():
        out["validation"][name] = {ind: within_spearman(v, fl(o, ind), g, named) for ind in ("age_logg", "age_li")}
        e = out["validation"][name]
        log(f"   {name:46s} log g {e['age_logg']['rho']:+.2f} (n {e['age_logg']['n']}, p {e['age_logg']['p']:.2g}); "
            f"lithium {e['age_li']['rho']:+.2f} (n {e['age_li']['n']}, p {e['age_li']['p']:.2g})")
    out["versions"] = {}
    for i, (name, v) in enumerate(versions.items()):
        oo = o.copy()
        oo["dM"] = v
        out["versions"][name] = statements(oo, name, np.random.default_rng(100 + i))
        show(name, out["versions"][name])
    (DATA / "results_disc_dm_recheck.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
