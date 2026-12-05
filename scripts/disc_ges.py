"""
Young-star discs against local density: step 14, Gaia-ESO ages.

The age budget (disc_age_env.py) says the dense parts of Orion's groups would
have to be 2.5 (log g) to 9 (photometry) times older than measured for age to
account for the density effect. The log g gradient comes from APOGEE, which
favoured stars with infrared excess. The Gaia-ESO Survey (GES) observed
25 Ori and lambda Ori with photometrically selected targets, and gives two
age indicators from the same GIRAFFE HR15N spectra:

  gamma    the gravity-sensitive index of Damiani et al. (2014); it falls as a
           pre-main-sequence star contracts and its gravity rises (so minus
           gamma is used: higher = older at fixed Teff)
  Li       the Li 6708 A equivalent width; low-mass stars burn lithium within
           ~5-20 Myr (lower = older at fixed Teff)

Sources: GES DR5.1 (Hourihane et al. 2023, J/A+A/676/A129) for gamma, EW(Li),
Teff and the H-alpha 10% width; Jackson et al. (2022, J/MNRAS/509/1664) for
cluster targets, Gaia EDR3 ids and 3D membership probabilities.

Calibration: both indicators are put on an age scale with GES members
(P3D > 0.9, 3300 K < Teff < 5000 K) of seven young clusters of known age.
Each indicator minus its running median at the star's Teff (pooled over all
calibration stars) is averaged per cluster, and a line in log age through
the cluster medians gives d(indicator)/d(log t). Then, for the isolated Orion
test stars with GES spectra: the disc rate across the indicator, the
within-group gradient of the indicator with Lambda* (1-deg sky-block
bootstrap) converted to log age, and the age budget of disc_age_env.py.

    python scripts/disc_ges.py   -> data/results_disc_ges.json
"""
import json
import warnings

import numpy as np
from astropy.table import Table, join
from scipy.stats import spearmanr

from lodestar.paths import DATA, data

import disc_age_env as dae
import disc_density as dd
import disc_specage as ds
import disc_validation as dv

warnings.filterwarnings("ignore")
# calibration clusters and adopted ages (Myr): rho Oph (Wilking et al. 2008), Cha I (Luhman 2007),
# NGC 6530 (Prisinzano et al. 2019), NGC 2264 (Dahm 2008), lambda Ori (Dolan & Mathieu 2001),
# 25 Ori (Briceno et al. 2019), gamma2 Vel (Jeffries et al. 2017)
CAL = {"Rho_Oph": 1.0, "Cha_I": 2.0, "NGC6530": 2.0, "NGC2264": 3.0, "lam_Ori": 5.0, "25_Ori": 8.0, "gamma2_Vel": 19.0}
ORION = ("25_Ori", "lam_Ori", "lam_Ori_B35")
TEFF = (3300.0, 5000.0)
P3D = 0.9
HA10_ACC = 270.0            # km/s, accretor threshold (White & Basri 2003)
SIGN = {"gamma": -1.0, "ewli": -1.0}   # both oriented so that higher = older (gamma falls as gravity rises)


def log(*a):
    print(*a, flush=True)


def ges():
    g = dv.ref("J/A+A/676/A129/catalog", "ges_dr51")
    j = dv.ref("J/MNRAS/509/1664/table3", "jackson2022_members")
    gt = Table({"cname": dv.st(g, "Object"), "teff": dv.fl(g, "Teff"), "gamma": dv.fl(g, "Gamma"),
                "ewli": dv.fl(g, "EWLi"), "ha10": dv.fl(g, "Ha10")})
    jt = Table({"cname": dv.st(j, "ID"), "cluster": dv.st(j, "Cluster"), "p3d": dv.fl(j, "P3D"),
                "dr3_source_id": np.ma.filled(np.ma.asarray(j["GaiaEDR3"]).astype(np.int64), -1)})
    from astropy.table import unique
    gt = unique(gt, keys="cname")
    return join(jt, gt, keys="cname")


def reference(t, col):
    """Running median of col against Teff over the calibration members (bins of 150 K)."""
    ok = np.isfinite(t[col]) & np.isfinite(t["teff"])
    edges = np.arange(TEFF[0], TEFF[1] + 150, 150)
    cen, med = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = ok & (t["teff"] >= lo) & (t["teff"] < hi)
        if k.sum() >= 15:
            cen.append(0.5 * (lo + hi)); med.append(float(np.median(t[col][k])))
    return np.array(cen), np.array(med)


def indicator(t, col, ref):
    v = SIGN[col] * (np.asarray(t[col], float) - np.interp(np.asarray(t["teff"], float), *ref))
    ok = np.isfinite(v) & (np.asarray(t["teff"], float) > TEFF[0]) & (np.asarray(t["teff"], float) < TEFF[1])
    return np.where(ok, v, np.nan)


def calibrate(G):
    cal = G[np.isin(G["cluster"], list(CAL)) & (G["p3d"] > P3D)]
    cal = cal[(cal["teff"] > TEFF[0]) & (cal["teff"] < TEFF[1])]
    out, refs = {}, {}
    for col in ("gamma", "ewli"):
        ref = reference(cal, col)
        refs[col] = ref
        v = indicator(cal, col, ref)
        rows = []
        for c, age in CAL.items():
            k = (np.asarray(cal["cluster"]) == c) & np.isfinite(v)
            if k.sum() >= 10:
                boot = [np.median(np.random.default_rng(1).choice(v[k], k.sum())) for _ in range(200)]
                rows.append(dict(cluster=c, age=age, n=int(k.sum()), median=float(np.median(v[k])), err=float(np.std(boot))))
        x = np.log10([r["age"] for r in rows]); y = np.array([r["median"] for r in rows]); w = 1 / np.array([max(r["err"], 1e-3) for r in rows]) ** 2
        A = np.column_stack([np.ones_like(x), x])
        cov = np.linalg.inv(A.T @ (A * w[:, None]))
        coef = cov @ (A.T @ (w * y))
        chi2 = float(np.sum(w * (y - A @ coef) ** 2) / (len(y) - 2))
        err = float(np.sqrt(cov[1, 1] * max(chi2, 1.0)))       # inflated by the scatter of the cluster medians
        name = "gamma" if col == "gamma" else "li"
        out[name] = dict(clusters=rows, slope_per_dex=float(coef[1]), slope_err=err, reduced_chi2=chi2,
                         teff_range=list(TEFF), p3d_min=P3D)
        log(f"   {name}: d(indicator)/d(log t) = {coef[1]:+.4f} +- {err:.4f} (reduced chi2 {chi2:.1f})   "
            + "  ".join(f"{r['cluster']} ({r['age']:g} Myr, {r['n']}) {r['median']:+.3f}" for r in rows))
    return out, refs


def main():
    rng = np.random.default_rng(14)
    G = ges()
    log(f"GES DR5.1 x Jackson et al. (2022): {len(G)} cluster targets with GES parameters")
    log("\n== calibration on young clusters (members, Teff 3300-5000 K)")
    out, refs = {}, None
    out["calibration"], refs = calibrate(G)

    o, _, _ = ds.attach(ds.sample())
    w = Table.read(data("wise_discs_orion.ecsv"))["dr4_source_id", "dr3_source_id"]
    o = join(o, w, keys="dr4_source_id", join_type="left")
    go = G[np.isin(G["cluster"], ORION)]
    go = go[np.argsort(-np.asarray(go["p3d"]))]
    from astropy.table import unique
    go = unique(go, keys="dr3_source_id", keep="first")
    o = join(o, go["dr3_source_id", "teff", "gamma", "ewli", "ha10", "cluster"], keys="dr3_source_id", join_type="left")
    for col, name in (("gamma", "age_gamma"), ("ewli", "age_li_ges")):
        t = Table({"teff": dv.fl(o, "teff"), col: dv.fl(o, col)})
        o[name] = indicator(t, col, refs[col])
    lab, keep = dd.strata(o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    g = np.asarray(o["group"]).astype(str)
    disc = np.asarray(o["disc"], int)
    has = np.isfinite(dv.fl(o, "gamma")) | np.isfinite(dv.fl(o, "ewli"))
    out["matched"] = dict(n=int(has.sum()), n_test=int((has & keep).sum()), n_disc=int(disc[has].sum()),
                          by_group={gg: int((has & (g == gg)).sum()) for gg in np.unique(g[has])})
    log(f"\nisolated Orion stars with GES spectra: {has.sum()} ({(has & keep).sum()} in the test sample, "
        f"{disc[has].sum()} discs); by group {out['matched']['by_group']}")

    # an independent disc indicator: accretors from the H-alpha 10% width
    ha = dv.fl(o, "ha10")
    k = np.isfinite(ha)
    acc = ha > HA10_ACC
    out["halpha"] = dict(n=int(k.sum()), accretors=int((acc & k).sum()), accretors_with_wise_disc=int((acc & k & (disc == 1)).sum()),
                         wise_discs=int((k & (disc == 1)).sum()))
    log(f"H-alpha 10% width for {k.sum()} stars: {out['halpha']['accretors']} accretors (> {HA10_ACC:.0f} km/s), "
        f"{out['halpha']['accretors_with_wise_disc']} of them with a WISE disc; WISE discs among them {out['halpha']['wise_discs']}")

    sens = dae.dlogit_dlogt(o, keep, 2.5)
    R = json.loads((DATA / "results_disc_robustness.json").read_text())
    ln_or = np.log(R["isolated"]["orion_groups"]["odds_ratio_per_lambda"])
    for ind, cal in (("age_gamma", "gamma"), ("age_li_ges", "li")):
        v = np.asarray(o[ind], float)
        ok = np.isfinite(v)
        r = {"n": int(ok.sum()), "n_disc": int(disc[ok].sum())}
        if ok.sum() >= 30:
            ter = np.digitize(v, np.nanpercentile(v[ok], [33.3, 66.7]))
            r["disc_rate_young_mid_old"] = [float(disc[ok & (ter == j)].mean()) for j in range(3)]
            for other in ("age_logg", "dM"):
                kk = ok & np.isfinite(np.asarray(o[other], float))
                if kk.sum() >= 15:
                    rr = spearmanr(v[kk], np.asarray(o[other], float)[kk])
                    r[f"spearman_with_{other}"], r[f"n_with_{other}"] = float(rr.statistic), int(kk.sum())
            gr = dae.gradient(o, ind, rng)
            boot = np.asarray(gr.pop("boot"))
            nod = dae.gradient(o[disc == 0], ind, rng)
            gr["slope_discless_only"] = nod["slope"]
            c = out["calibration"][cal]["slope_per_dex"]
            dlt = gr["slope"] / c
            imp_ci = np.exp(np.percentile(boot / c * sens, [2.5, 97.5]))
            r["gradient"] = gr
            r["dlogt_per_lambda"] = float(dlt)
            r["dlogt_ci95"] = [float(x) for x in np.percentile(boot / c, [2.5, 97.5])]
            r["implied_or"] = float(np.exp(dlt * sens))
            r["implied_or_ci95"] = [float(min(imp_ci)), float(max(imp_ci))]
            r["share_of_signal"] = float(dlt * sens / ln_or)
            r["needed_over_measured"] = float((ln_or / sens) / dlt) if dlt > 0 else float("inf")
            log(f"\n== {ind}: {r['n']} stars ({r['n_disc']} discs); disc rate youngest / middle / oldest third "
                f"{r['disc_rate_young_mid_old'][0]:.3f} / {r['disc_rate_young_mid_old'][1]:.3f} / {r['disc_rate_young_mid_old'][2]:.3f}")
            log("   correlation with the other indicators: " + ", ".join(
                f"{o_} {r[f'spearman_with_{o_}']:+.2f} (n={r[f'n_with_{o_}']})" for o_ in ("age_logg", "dM") if f"spearman_with_{o_}" in r))
            log(f"   gradient with Lambda* within groups ({gr['n']} stars): {gr['slope']:+.4f} [{gr['ci95'][0]:+.4f}, {gr['ci95'][1]:+.4f}]"
                f" (discless only {gr['slope_discless_only']:+.4f}) -> {dlt:+.3f} dex in age "
                f"[{r['dlogt_ci95'][0]:+.3f}, {r['dlogt_ci95'][1]:+.3f}]")
            log(f"   age budget (tau 2.5 Myr): implied odds from age alone {r['implied_or']:.2f} "
                f"[{r['implied_or_ci95'][0]:.2f}, {r['implied_or_ci95'][1]:.2f}]; share {r['share_of_signal']:.2f};"
                f" needed {r['needed_over_measured']:.1f} x measured")
            sub = o[ok]
            r["density_test"] = {kk: vv for kk, vv in dd.test(f"Orion, isolated, with GES {ind}", sub,
                                 *dd.strata(sub, gbins=None, drop=dd.ORI_NOT_GROUPS)).items() if kk != "groups"}
        out[ind] = r
    out["sensitivity_tau_2p5"] = float(sens)

    # all age-gradient estimates in dex of age per unit Lambda*, and their inverse-variance mean
    # (statistical errors only; GES lithium is left out: its age response is a step between 6 and 8 Myr)
    AE = json.loads((DATA / "results_disc_age_env.json").read_text())["age_budget"]
    est = {}
    for ind, conv in (("age_logg", 1.5), ("dM", 0.6)):
        gr = AE[ind]["gradient"]
        est[ind] = (conv * gr["slope"], conv * (gr["ci95"][1] - gr["ci95"][0]) / 3.92)
    if "dlogt_per_lambda" in out["age_gamma"]:
        r = out["age_gamma"]
        est["age_gamma"] = (r["dlogt_per_lambda"], (r["dlogt_ci95"][1] - r["dlogt_ci95"][0]) / 3.92)
    wts = np.array([1 / e ** 2 for _, e in est.values()])
    mean = float(np.sum(wts * np.array([v for v, _ in est.values()])) / wts.sum())
    err = float(1 / np.sqrt(wts.sum()))
    chi2 = float(np.sum(wts * (np.array([v for v, _ in est.values()]) - mean) ** 2))
    out["combined"] = dict(estimates={k: dict(dlogt=v, err=e) for k, (v, e) in est.items()}, mean=mean, err=err, chi2=chi2,
                           dof=len(est) - 1, implied_or=float(np.exp(mean * sens)),
                           implied_or_ci95=[float(np.exp((mean + 1.96 * err) * sens)), float(np.exp((mean - 1.96 * err) * sens))],
                           share=float(mean * sens / ln_or),
                           share_ci95=[float((mean - 1.96 * err) * sens / ln_or), float((mean + 1.96 * err) * sens / ln_or)],
                           needed=float(ln_or / sens))
    C = out["combined"]
    log(f"\n== age gradient per unit Lambda*, all indicators: " + ", ".join(f"{k} {v:+.3f} +- {e:.3f}" for k, (v, e) in est.items()))
    log(f"   inverse-variance mean {mean:+.3f} +- {err:.3f} dex (chi2 {chi2:.1f} for {len(est) - 1} dof); needed {C['needed']:+.3f};"
        f" implied odds from age alone {C['implied_or']:.2f} [{C['implied_or_ci95'][0]:.2f}, {C['implied_or_ci95'][1]:.2f}];"
        f" share {C['share']:.2f} [{C['share_ci95'][0]:.2f}, {C['share_ci95'][1]:.2f}]")
    (DATA / "results_disc_ges.json").write_text(json.dumps(out, indent=2))
    log(f"\nwrote {DATA / 'results_disc_ges.json'}")


if __name__ == "__main__":
    main()
