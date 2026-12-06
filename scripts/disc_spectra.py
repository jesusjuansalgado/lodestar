"""
Young-star discs against local density: step 19, more spectra.

Step 18 left a weaker density effect within the warm populations (0.68) with
no measurable age gradient, but the spectroscopic age samples were small.
This step adds every large spectroscopic survey that covers Orion:

  GALAH DR4      (Buder et al. 2025; J/other/PASA/42.51): spectroscopic Teff,
                 [Li/Fe], and log g constrained by the parallax
  LAMOST DR11    (V/162): low-resolution M-star and AFGK parameters (Teff,
                 log g), medium-resolution parameters and radial velocities
  APOGEE DR17    (Abdurro'uf et al. 2022; III/286): ASPCAP Teff, log g, and
                 heliocentric radial velocities
  Gaia DR4       radial velocities (gaiadr4.gaia_source, ARI mirror), and the
                 gaia_source log g, tested before use

Every indicator is the residual at fixed Teff (running median), oriented so
that higher = older, and validated before use: the disc fraction must fall from
its youngest to its oldest third, and it must agree with the APOGEE log g of
Kounkel et al. (2018) where they overlap. Then, with the validated ones:

  ages           cold against warm components (25 Ori, ONC); within the warm
                 (and single) components, the age gradient with Lambda*, and the
                 density effect with and without the age as a covariate; also
                 with a combined age (mean of the standardised indicators each
                 star has).
  velocities     a combined radial velocity per star (APOGEE, Gaia-ESO, LAMOST
                 medium resolution, then DR4), and for each component the mean
                 and intrinsic dispersion by maximum likelihood with the
                 individual errors; within the warm components, whether stars
                 with discs differ in radial velocity, and whether radial
                 velocity tracks Lambda*.

    python scripts/disc_spectra.py   -> data/results_disc_spectra.json
"""
import io
import json
import time
import warnings
from pathlib import Path

import numpy as np
import requests
from astropy.io.votable import parse_single_table
from astropy.table import Table, join, unique
from scipy.optimize import minimize
from scipy.stats import mannwhitneyu, spearmanr

from lodestar.paths import DATA, data

import disc_density as dd
import disc_fuv as df
import disc_generations as dgn
import disc_specage as ds
import disc_validation as dv

warnings.filterwarnings("ignore")
ARI = "https://gaia.ari.uni-heidelberg.de/tap/sync"
BOX = {"RAJ2000": "75..92", "DEJ2000": "-14..16"}
NAMED = ("ONC", "25 Ori/OB1a", "$\\lambda$ Ori", "$\\sigma$ Ori")
SURVEYS = {"galah_dr4": ("J/other/PASA/42.51/allstar", "GaiaDR3,Teff,logg,[Li/Fe]"),
           "apogee_dr17": ("III/286/catalog", "GaiaEDR3,Teff,logg,HRV,e_HRV,s_HRV,SNR"),
           "lamost_dr11sm": ("V/162/dr11sm", None),
           "lamost_dr11ml": ("V/162/dr11ml", None),
           "lamost_dr11sl": ("V/162/dr11sl", None)}


def log(*a):
    print(*a, flush=True)


def survey(name):
    src, cols = SURVEYS[name]
    f = Path(data(f"ref_{name}_orion.ecsv"))
    if not f.exists():
        params = {"-source": src, "-out.max": "unlimited", **BOX}
        params.update({"-out": cols} if cols else {"-out.all": ""})
        r = requests.get(dv.VIZ, params=params, timeout=900)
        r.raise_for_status()
        t = parse_single_table(io.BytesIO(r.content)).to_table()
        t[[c for c in t.colnames if t[c].dtype.kind != "O"]].write(f, format="ascii.ecsv", overwrite=True)
    t = Table.read(f)
    idc = "GaiaEDR3" if "GaiaEDR3" in t.colnames else "GaiaDR3"
    t["dr3_source_id"] = np.ma.filled(np.ma.asarray(t[idc]).astype(np.int64), -1)
    t = t[t["dr3_source_id"] > 0]
    return t


def dr4_rv(ids):
    f = Path(data("orion_dr4_rv.ecsv"))
    if not f.exists():
        rows = []
        for i in range(0, len(ids), 500):
            q = ("SELECT source_id, radial_velocity, radial_velocity_error, rv_nb_transits, logg FROM gaiadr4.gaia_source "
                 "WHERE source_id IN (" + ",".join(str(x) for x in ids[i:i + 500]) + ")")
            for k in range(5):
                r = requests.post(ARI, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "QUERY": q}, timeout=300)
                if r.status_code == 200:
                    rows.append(parse_single_table(io.BytesIO(r.content)).to_table())
                    break
                time.sleep(10 * (k + 1))
        from astropy.table import vstack
        t = vstack(rows)
        t.rename_column("source_id", "dr4_source_id")
        t.write(f, format="ascii.ecsv", overwrite=True)
    return Table.read(f)


def attach(o):
    """Join every survey to the test sample; build oriented age indicators and a combined radial velocity."""
    cols = {}
    for name in SURVEYS:
        t = survey(name)
        keep = {"dr3_source_id": t["dr3_source_id"]}
        for c in t.colnames:
            if c in ("Teff", "logg", "[Li/Fe]", "__Li_Fe_", "HRV", "e_HRV", "Tefflasp", "logglasp", "Teffcnn", "loggcnn", "RVbr1", "RVlasp1", "snr", "SNR"):
                keep[f"{name}_{'LiFe' if c in ('[Li/Fe]', '__Li_Fe_') else c}"] = dv.fl(t, c)
        tt = unique(Table(keep), keys="dr3_source_id")
        o = join(o, tt, keys="dr3_source_id", join_type="left")
        cols[name] = int(np.isfinite(dv.fl(o, [c for c in tt.colnames if c != "dr3_source_id"][0])).sum())
    rv4 = dr4_rv(np.asarray(o["dr4_source_id"], np.int64))
    rv4 = Table({"dr4_source_id": np.asarray(rv4["dr4_source_id"], np.int64), "dr4_rv": dv.fl(rv4, "radial_velocity"),
                 "dr4_rv_err": dv.fl(rv4, "radial_velocity_error"), "dr4_logg": dv.fl(rv4, "logg")})
    o = join(o, rv4, keys="dr4_source_id", join_type="left")
    teff = lambda c: np.asarray(dv.fl(o, c), float)

    def ind(x_teff, y, lo, hi, width, sign):
        x, y = np.asarray(x_teff, float), np.asarray(y, float)
        ok = np.isfinite(x) & np.isfinite(y) & (x > lo) & (x < hi)
        if ok.sum() < 20:
            return np.full(len(x), np.nan)
        return sign * ds.residual(x, y, ok, width)

    o["galah_li"] = ind(teff("galah_dr4_Teff"), dv.fl(o, "galah_dr4_LiFe"), 3500, 6500, 200, -1)
    o["galah_logg"] = ind(teff("galah_dr4_Teff"), dv.fl(o, "galah_dr4_logg"), 3500, 6500, 200, +1)
    o["lamost_m_logg"] = ind(teff("lamost_dr11ml_Teff"), dv.fl(o, "lamost_dr11ml_logg"), 2800, 4500, 150, +1)
    o["lamost_k_logg"] = ind(teff("lamost_dr11sl_Teff"), dv.fl(o, "lamost_dr11sl_logg"), 3800, 6500, 200, +1)
    o["apogee17_logg"] = ind(teff("apogee_dr17_Teff"), dv.fl(o, "apogee_dr17_logg"), 3200, 5500, 200, +1)
    o["dr4_logg_res"] = ind(np.asarray(o["bp_rp"], float), dv.fl(o, "dr4_logg"), 0.5, 4.5, 0.2, +1)
    # combined radial velocity: the most precise source available
    rv, err, src = np.full(len(o), np.nan), np.full(len(o), np.nan), np.full(len(o), "", dtype=object)
    for c, e, name, floor in (("dr4_rv", "dr4_rv_err", "DR4", 0.0), ("lamost_dr11sm_RVbr1", None, "LAMOST MRS", 1.0),
                              ("apogee_dr17_HRV", "apogee_dr17_e_HRV", "APOGEE", 0.3)):
        v = dv.fl(o, c)
        ev = dv.fl(o, e) if e else np.full(len(o), floor)
        ev = np.where(np.isfinite(ev), np.maximum(ev, floor), floor)
        k = np.isfinite(v) & (~np.isfinite(err) | (ev < err))
        rv[k], err[k], src[k] = v[k], ev[k], name
    o["rv_comb"], o["rv_comb_err"], o["rv_src"] = rv, err, src.astype(str)
    return o, cols


def validate(o, ind):
    v = np.asarray(o[ind], float)
    d = np.asarray(o["disc"], int)
    ok = np.isfinite(v)
    r = dict(n=int(ok.sum()))
    if ok.sum() < 40:
        return r
    ter = np.digitize(v, np.nanpercentile(v[ok], [33.3, 66.7]))
    r["disc_rate_young_mid_old"] = [float(d[ok & (ter == j)].mean()) for j in range(3)]
    for other in ("age_logg", "dM", "age_li"):
        w = np.asarray(o[other], float)
        k = ok & np.isfinite(w)
        if k.sum() >= 20:
            rr = spearmanr(v[k], w[k])
            r[f"rho_{other}"], r[f"n_{other}"], r[f"p_{other}"] = float(rr.statistic), int(k.sum()), float(rr.pvalue)
    y, old = r["disc_rate_young_mid_old"][0], r["disc_rate_young_mid_old"][2]
    r["valid"] = bool(y > old and (r.get("rho_age_logg", 0.3) > 0.15 or r.get("rho_dM", 0.0) > 0.15))
    return r


def ml_dispersion(v, e):
    """Mean and intrinsic dispersion with per-star errors (3-sigma clipped about the median first)."""
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med))
    k = np.abs(v - med) < max(3 * np.sqrt(mad ** 2 + np.median(e) ** 2), 3.0)
    v, e = v[k], e[k]
    nll = lambda p: 0.5 * np.sum((v - p[0]) ** 2 / (p[1] ** 2 + e ** 2) + np.log(p[1] ** 2 + e ** 2))
    res = minimize(nll, [np.mean(v), 1.0], method="Nelder-Mead")
    m, s = res.x
    return float(m), float(abs(s)), int(k.sum())


def main():
    rng = np.random.default_rng(19)
    o = dgn.with_indicators()
    o, counts = attach(o)
    vel, _ = dgn.assign_components()
    o = join(o, vel["dr4_source_id", "vcomp"], keys="dr4_source_id", join_type="left")
    vc = dv.st(o, "vcomp")
    out = dict(matched=counts)
    log("matched rows per survey: " + ", ".join(f"{k} {v}" for k, v in counts.items()))

    log("\n== validating the age indicators (disc rate youngest/middle/oldest third; agreement with APOGEE log g and photometry)")
    indicators = ("galah_li", "galah_logg", "lamost_m_logg", "lamost_k_logg", "apogee17_logg", "dr4_logg_res", "age_logg", "age_li", "dM")
    out["validation"] = {}
    for ind in indicators:
        r = validate(o, ind)
        out["validation"][ind] = r
        if "disc_rate_young_mid_old" in r:
            log(f"   {ind:14s} n={r['n']:4d}  discs {r['disc_rate_young_mid_old'][0]:.3f}/{r['disc_rate_young_mid_old'][1]:.3f}/"
                f"{r['disc_rate_young_mid_old'][2]:.3f}  vs APOGEE log g {r.get('rho_age_logg', np.nan):+.2f} (n={r.get('n_age_logg', 0)})"
                f"  vs dM {r.get('rho_dM', np.nan):+.2f}  -> {'used' if r['valid'] else 'not used'}")
        else:
            log(f"   {ind:14s} n={r['n']} -- too few")
    use = [i for i in indicators if out["validation"][i].get("valid")]
    # combined age: mean of the standardised valid indicators
    Z = []
    for i in use:
        v = np.asarray(o[i], float)
        Z.append((v - np.nanmedian(v)) / np.nanstd(v))
    Z = np.array(Z)
    with np.errstate(invalid="ignore"):
        o["age_comb"] = np.where(np.isfinite(Z).any(0), np.nanmean(Z, 0), np.nan)
    use_all = use + ["age_comb"]
    out["used"] = use

    g = np.asarray(o["group"]).astype(str)
    lam = np.asarray(o["lam4"], float)
    disc = np.asarray(o["disc"], int)
    log("\n== ages: cold against warm components")
    out["cold_vs_warm"] = {}
    for gg in ("25 Ori/OB1a", "ONC"):
        c = vc == f"{gg}|cold"
        w = np.char.startswith(vc, f"{gg}|") & ~np.isin(vc, [f"{gg}|cold", f"{gg}|none"])
        r = {}
        for i in use_all:
            v = np.asarray(o[i], float)
            a, b = v[c & np.isfinite(v)], v[w & np.isfinite(v)]
            if len(a) >= 8 and len(b) >= 8:
                r[i] = dict(n_cold=int(len(a)), n_warm=int(len(b)), diff_sd=float((np.median(a) - np.median(b)) / np.nanstd(v)),
                            p=float(mannwhitneyu(a, b).pvalue))
        out["cold_vs_warm"][gg] = r
        log(f"   {gg:12s} " + "; ".join(f"{i} {x['diff_sd']:+.2f} sd (p={x['p']:.2g}, {x['n_cold']}/{x['n_warm']})" for i, x in r.items()))

    log("\n== within the warm and single components")
    warm = np.array([x.endswith(("|hot", "|mid", "|single")) for x in vc]) & np.isin(g, NAMED)
    out["within_warm"] = {}
    for i in use_all:
        v = np.asarray(o[i], float)
        k = warm & np.isfinite(v)
        if k.sum() < 30:
            continue
        lc, vcn = np.full(len(o), np.nan), np.full(len(o), np.nan)
        for L in np.unique(vc[k]):
            m = k & (vc == L)
            lc[m], vcn[m] = lam[m] - lam[m].mean(), v[m] - v[m].mean()
        rr = spearmanr(lc[k], vcn[k])
        t = o[k]
        t["group"] = t["vcomp"]
        lab, keep = dd.strata(t, gbins=None, drop=dd.ORI_NOT_GROUPS)
        dk, lk, vk = np.asarray(t["disc"], int), np.asarray(t["lam4"], float), np.asarray(t[i], float)
        kk = df.informative(lab, dk, keep)
        r = dict(n=int(k.sum()), n_disc=int(disc[k].sum()), rho_lambda=float(rr.statistic), p_lambda=float(rr.pvalue))
        if kk.sum() >= 30 and dk[kk].sum() >= 5:
            b0, e0 = df.logit_terms(dk[kk], [lk[kk]], lab[kk])
            b1, e1 = df.logit_terms(dk[kk], [lk[kk], vk[kk]], lab[kk])
            r.update(n_test=int(kk.sum()), n_test_disc=int(dk[kk].sum()), or_lambda=float(np.exp(b0[0])),
                     or_lambda_ci95=[float(np.exp(b0[0] - 1.96 * e0[0])), float(np.exp(b0[0] + 1.96 * e0[0]))],
                     or_lambda_with_age=float(np.exp(b1[0])),
                     or_lambda_with_age_ci95=[float(np.exp(b1[0] - 1.96 * e1[0])), float(np.exp(b1[0] + 1.96 * e1[0]))],
                     age_coef=float(b1[1]), age_coef_se=float(e1[1]))
        out["within_warm"][i] = r
        log(f"   {i:14s} {r['n']:4d} stars ({r['n_disc']} discs): age vs Lambda* rho {r['rho_lambda']:+.2f} (p={r['p_lambda']:.2g})"
            + (f";  Lambda* odds {r['or_lambda']:.2f} -> {r['or_lambda_with_age']:.2f} with age (age coef {r['age_coef']:+.2f} +- "
               f"{r['age_coef_se']:.2f}; {r['n_test']} stars)" if "or_lambda" in r else ""))

    log("\n== radial velocities (APOGEE DR17, LAMOST MRS, Gaia DR4; maximum likelihood with the errors)")
    rv, rve, src = np.asarray(o["rv_comb"], float), np.asarray(o["rv_comb_err"], float), dv.st(o, "rv_src")
    out["rv_sources"] = {s_: int(np.sum(src == s_)) for s_ in np.unique(src) if s_}
    e4 = dv.fl(o, "dr4_rv_err")
    out["dr4_rv_err_median"] = float(np.nanmedian(e4))
    out["dr4_rv_n"] = int(np.isfinite(e4).sum())
    log("   stars with a radial velocity: " + ", ".join(f"{k} {v}" for k, v in out["rv_sources"].items()))
    out["rv_components"] = {}
    for gg in NAMED:
        res = {}
        for comp in ("cold", "warm", "single"):
            if comp == "warm":
                m = np.char.startswith(vc, f"{gg}|") & np.isin(vc, [f"{gg}|hot", f"{gg}|mid"])
            else:
                m = vc == f"{gg}|{comp}"
            m &= np.isfinite(rv) & np.isfinite(rve) & (rve < 10)
            if m.sum() >= 15:
                mu, sig, n = ml_dispersion(rv[m], rve[m])
                boot = [ml_dispersion(*(lambda i: (rv[m][i], rve[m][i]))(rng.integers(0, m.sum(), m.sum())))[1] for _ in range(200)]
                res[comp] = dict(n=n, mean=mu, sigma=sig, sigma_ci95=[float(x) for x in np.percentile(boot, [2.5, 97.5])])
        out["rv_components"][gg] = res
        if res:
            log(f"   {gg:14s} " + "; ".join(f"{c} n={x['n']}: mean {x['mean']:.2f}, intrinsic sd {x['sigma']:.2f} "
                                         f"[{x['sigma_ci95'][0]:.2f}, {x['sigma_ci95'][1]:.2f}]" for c, x in res.items()))
    k = warm & np.isfinite(rv) & (rve < 10)
    rvr = np.full(len(o), np.nan)
    for L in np.unique(vc[k]):
        m = k & (vc == L)
        rvr[m] = rv[m] - np.median(rv[m])
    kd = k & (np.abs(rvr) < 15)
    a, b = rvr[kd & (disc == 1)], rvr[kd & (disc == 0)]
    out["rv_warm_discs"] = dict(n_disc=int(len(a)), n_nodisc=int(len(b)),
                                median_disc=float(np.median(a)) if len(a) else None, median_nodisc=float(np.median(b)),
                                p=float(mannwhitneyu(a, b).pvalue) if len(a) >= 5 else None,
                                rho_lambda_rv=float(spearmanr(lam[kd], np.abs(rvr[kd])).statistic),
                                p_lambda_rv=float(spearmanr(lam[kd], np.abs(rvr[kd])).pvalue))
    R = out["rv_warm_discs"]
    log(f"   warm components: radial velocity relative to the component, discs {R['median_disc']:+.2f} (n={R['n_disc']}) vs "
        f"{R['median_nodisc']:+.2f} (n={R['n_nodisc']}), p={R['p']:.2g};  |offset| vs Lambda* rho {R['rho_lambda_rv']:+.2f} "
        f"(p={R['p_lambda_rv']:.2g})")
    (DATA / "results_disc_spectra.json").write_text(json.dumps(out, indent=2))
    log(f"\nwrote {DATA / 'results_disc_spectra.json'}")


if __name__ == "__main__":
    main()
