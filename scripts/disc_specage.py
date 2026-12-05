"""
Young-star discs against local density: step 10, spectroscopic ages.

The Orion signal -- discs rarer towards the dense parts of the named groups --
survives the photometric age proxy (disc_age.py), but that proxy is noisy
(binaries alone add up to 0.75 mag). Two spectroscopic indicators sharpen it:

  log g      APOGEE-2 Orion survey (Kounkel et al. 2018, AJ 156, 84; VizieR
             J/AJ/156/84, table 1): at fixed Teff a pre-main-sequence star
             contracts as it ages, so log g rises. Indicator: log g minus the
             running median at the star's Teff (positive = older), for
             3200 K < Teff < 5500 K.
  lithium    CIDA Variability Survey of Orion OB1 (Briceno et al. 2019, AJ 157,
             85; J/AJ/157/85, table 3): low-mass stars burn lithium within a
             few Myr. Indicator: minus the Li I 6708 equivalent width relative
             to the running median at the star's Teff (positive = more
             depleted = older), for 3200 K < Teff < 4500 K.

Both are matched to the isolated, WISE-classified Orion stars within 1.5
arcsec. Each indicator is first checked the way the photometric proxy was:
the disc fraction should fall with age. Then: does Lambda* correlate with it
within the named groups, and does the density effect survive with it as a
stratum (tercile) and as a covariate in one logistic model.

Because the per-star log g errors are comparable to the age signal, adding
it as a covariate under-corrects. SIMEX (Cook & Stefanski 1994) measures by
how much: noise of variance zeta * sigma_u^2 is added to the indicator
(zeta = 0.5, 1, 1.5, 2; 100 replicates each), the logistic model is refitted,
and the Lambda* coefficient is extrapolated quadratically to zeta = -1, the
error-free indicator. The catalogue gives no log g errors, so sigma_u = 0.10,
0.15 and 0.20 dex are tried; a star bootstrap (200 resamples) gives the
interval.

    python scripts/disc_specage.py   -> data/results_disc_specage.json
"""
import json
import warnings

import numpy as np
from astropy.table import Table, join
from scipy.stats import spearmanr

from lodestar.paths import DATA, data

import disc_age as da
import disc_density as dd
import disc_fuv as df
import disc_robustness as dr
import disc_validation as dv

warnings.filterwarnings("ignore")


def log(*a):
    print(*a, flush=True)


def residual(x, y, ok, width):
    """y minus its running median in x (bins of `width`), where ok."""
    out = np.full(len(x), np.nan)
    edges = np.arange(np.nanmin(x[ok]), np.nanmax(x[ok]) + width, width)
    cen, med = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = ok & (x >= lo) & (x < hi)
        if k.sum() >= 8:
            cen.append(0.5 * (lo + hi)); med.append(np.median(y[k]))
    if len(cen) >= 2:
        out[ok] = y[ok] - np.interp(x[ok], cen, med)
    return out


def sample():
    S = dr.with_neighbours("orion")
    o = S[np.asarray(S["n_nb"]) == 0]
    return da.add_age(o, "orion", "bp_rp")


def attach(o):
    ap = dv.ref("J/AJ/156/84/table1", "kounkel2018_apogee")
    i = dv.match(o, ap["RAJ2000"], ap["DEJ2000"])
    teff, logg = dv.fl(ap, "Teff"), dv.fl(ap, "logg")
    o["ap_teff"], o["ap_logg"] = np.nan, np.nan
    k = i >= 0
    o["ap_teff"][i[k]] = teff[k]
    o["ap_logg"][i[k]] = logg[k]
    ok = np.isfinite(o["ap_teff"]) & np.isfinite(o["ap_logg"]) & (o["ap_teff"] > 3200) & (o["ap_teff"] < 5500)
    o["age_logg"] = residual(np.asarray(o["ap_teff"], float), np.asarray(o["ap_logg"], float), ok, 200)

    cv = dv.ref("J/AJ/157/85/table3", "briceno2019_cvso")
    i = dv.match(o, cv["RAJ2000"], cv["DEJ2000"])
    teff, li = dv.fl(cv, "Teff"), dv.fl(cv, "EWLiI")
    o["cv_teff"], o["cv_li"] = np.nan, np.nan
    k = i >= 0
    o["cv_teff"][i[k]] = teff[k]
    o["cv_li"][i[k]] = li[k]
    ok = np.isfinite(o["cv_teff"]) & np.isfinite(o["cv_li"]) & (o["cv_teff"] > 3200) & (o["cv_teff"] < 4500)
    o["age_li"] = -residual(np.asarray(o["cv_teff"], float), np.asarray(o["cv_li"], float), ok, 150)
    return o, len(ap), len(cv)


def check(o, ind):
    v = np.asarray(o[ind], float)
    ok = np.isfinite(v)
    disc = np.asarray(o["disc"], int)
    g = np.asarray(o["group"]).astype(str)
    named = ~np.isin(g, list(dd.ORI_NOT_GROUPS))
    r = dict(n=int(ok.sum()), n_named=int((ok & named).sum()), n_disc=int(disc[ok].sum()))
    if ok.sum() < 30:
        log(f"   {ind}: only {ok.sum()} stars -- too few")
        return r
    ter = np.digitize(v, np.nanpercentile(v[ok], [33.3, 66.7]))
    r["disc_rate_young_mid_old"] = [float(disc[ok & (ter == j)].mean()) for j in range(3)]
    rp = spearmanr(v[ok], np.asarray(o["dM"], float)[ok], nan_policy="omit")
    r["spearman_with_photometric_dM"] = float(rp.statistic)
    lam = np.asarray(o["lam4"], float)
    rl, rv = [], []
    for gg in np.unique(g[named & ok]):
        k = named & ok & (g == gg)
        if k.sum() >= 5:
            rl.append(lam[k] - lam[k].mean()); rv.append(v[k] - v[k].mean())
    if rl:
        rho = spearmanr(np.concatenate(rl), np.concatenate(rv))
        r["spearman_lambda_within_groups"], r["p_lambda"] = float(rho.statistic), float(rho.pvalue)
    log(f"   {ind}: {r['n']} stars ({r['n_named']} in named groups, {r['n_disc']} discs); disc rate youngest / middle"
        f" / oldest third {r['disc_rate_young_mid_old'][0]:.3f} / {r['disc_rate_young_mid_old'][1]:.3f} / "
        f"{r['disc_rate_young_mid_old'][2]:.3f};  vs photometric dM {r['spearman_with_photometric_dM']:+.2f};"
        f"  Lambda* vs age within named groups {r.get('spearman_lambda_within_groups', np.nan):+.3f}"
        f" (p={r.get('p_lambda', np.nan):.2g})")
    return r


def density_with(o, ind):
    """Density test on the stars that have the indicator: without and with it (stratum and covariate)."""
    v = np.asarray(o[ind], float)
    sub = o[np.isfinite(v)]
    out = {"plain": dd.test(f"Orion, isolated, with {ind}, named group x colour x G", sub,
                            *dd.strata(sub, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS))}
    lab, keep = dd.strata(sub, gbins=None, drop=dd.ORI_NOT_GROUPS)  # coarser strata: these samples are small
    disc = np.asarray(sub["disc"], int)
    k = df.informative(lab, disc, keep)
    if k.sum() >= 30 and len(np.unique(lab[k])) >= 2:
        b, e = df.logit_terms(disc[k], [np.asarray(sub["lam4"], float)[k], np.asarray(sub[ind], float)[k]], lab[k])
        b0, e0 = df.logit_terms(disc[k], [np.asarray(sub["lam4"], float)[k]], lab[k])
        out["covariate"] = dict(n=int(k.sum()), n_disc=int(disc[k].sum()),
                                or_lambda_alone=float(np.exp(b0[0])),
                                or_lambda_alone_ci95=[float(np.exp(b0[0] - 1.96 * e0[0])), float(np.exp(b0[0] + 1.96 * e0[0]))],
                                or_lambda=float(np.exp(b[0])),
                                or_lambda_ci95=[float(np.exp(b[0] - 1.96 * e[0])), float(np.exp(b[0] + 1.96 * e[0]))],
                                coef_age=float(b[1]), coef_age_se=float(e[1]))
        c = out["covariate"]
        log(f"   logistic, named group x colour strata ({c['n']} stars, {c['n_disc']} discs): Lambda* alone "
            f"{c['or_lambda_alone']:.2f} [{c['or_lambda_alone_ci95'][0]:.2f}, {c['or_lambda_alone_ci95'][1]:.2f}];"
            f" with {ind} {c['or_lambda']:.2f} [{c['or_lambda_ci95'][0]:.2f}, {c['or_lambda_ci95'][1]:.2f}]"
            f"  ({ind} coefficient {c['coef_age']:+.2f} +- {c['coef_age_se']:.2f})")
    return out


ZETAS = (0.0, 0.5, 1.0, 1.5, 2.0)
N_REP = 100
N_BOOT = 200


def simex_path(lam, age, disc, lab, sigma_u, rng):
    """Mean Lambda* coefficient at each zeta, and its quadratic extrapolation to zeta = -1."""
    path = []
    for z in ZETAS:
        reps = 1 if z == 0 else N_REP
        b = [df.logit_terms(disc, [lam, age + np.sqrt(z) * sigma_u * rng.standard_normal(len(age))], lab)[0][0]
             for _ in range(reps)]
        path.append(float(np.mean(b)))
    c = np.polyfit(ZETAS, path, 2)
    return path, float(np.polyval(c, -1.0))


def simex(o, ind="age_logg"):
    v = np.asarray(o[ind], float)
    sub = o[np.isfinite(v)]
    lab, keep = dd.strata(sub, gbins=None, drop=dd.ORI_NOT_GROUPS)
    disc = np.asarray(sub["disc"], int)
    k = df.informative(lab, disc, keep)
    lam, age, d, L = (np.asarray(sub["lam4"], float)[k], np.asarray(sub[ind], float)[k], disc[k], lab[k])
    sd_total = float(np.std(age))
    log(f"\n== SIMEX on {ind}: {k.sum()} stars ({d.sum()} discs), indicator scatter {sd_total:.3f} dex")
    out = dict(n=int(k.sum()), n_disc=int(d.sum()), indicator_sd=sd_total, zetas=list(ZETAS))
    rng = np.random.default_rng(1994)
    for su in (0.10, 0.15, 0.20):
        if su >= sd_total:
            log(f"   sigma_u {su:.2f}: not below the indicator's total scatter -- skipped")
            continue
        path, ext = simex_path(lam, age, d, L, su, rng)
        boots = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(d), len(d))
            if d[i].sum() < 5 or len(np.unique(L[i])) < 2:
                continue
            try:
                boots.append(simex_path(lam[i], age[i], d[i], L[i], su, rng)[1])
            except np.linalg.LinAlgError:
                continue
        lo, hi = np.percentile(boots, [2.5, 97.5])
        r = dict(path_odds=[float(np.exp(x)) for x in path], extrapolated_odds=float(np.exp(ext)),
                 ci95=[float(np.exp(lo)), float(np.exp(hi))], n_boot=len(boots),
                 reliability=float(1 - su ** 2 / sd_total ** 2))
        out[f"sigma_u_{su:.2f}"] = r
        log(f"   sigma_u {su:.2f} (reliability {r['reliability']:.2f}): Lambda* odds along zeta "
            f"{' '.join(f'{x:.2f}' for x in r['path_odds'])}  ->  error-free {r['extrapolated_odds']:.2f} "
            f"[{lo and np.exp(lo):.2f}, {np.exp(hi):.2f}]")
    return out


def main():
    o, nap, ncv = attach(sample())
    log(f"isolated, WISE-classified Orion stars: {len(o)};  APOGEE catalogue {nap} rows, CIDA catalogue {ncv} rows")
    log(f"   matched: APOGEE {np.isfinite(np.asarray(o['ap_logg'], float)).sum()}, "
        f"CIDA {np.isfinite(np.asarray(o['cv_li'], float)).sum()}")
    out = {}
    log("\n== indicators")
    for ind in ("age_logg", "age_li"):
        out[ind] = {"check": check(o, ind)}
    log("\n== density test with the spectroscopic indicators")
    for ind in ("age_logg", "age_li"):
        if out[ind]["check"].get("n", 0) >= 30:
            out[ind].update(density_with(o, ind))
    out["simex_age_logg"] = simex(o, "age_logg")
    (DATA / "results_disc_specage.json").write_text(json.dumps(out, indent=2))
    log(f"\nwrote {DATA / 'results_disc_specage.json'}")


if __name__ == "__main__":
    main()
