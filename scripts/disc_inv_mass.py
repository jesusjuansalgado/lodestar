"""
Investigation G5: stellar masses from pre-main-sequence models, and whether mass modifies the
environmental relations (brief, section 6).

Masses   BHAC15 isochrones (Baraffe et al. 2015; BHAC15_iso.GAIA from the authors' site, Gaia G, BP,
         RP in the pre-launch passbands), interpolated in log age to each group's literature age
         (disc_age_env.AGES). Each star (absolute G from its DR4 parallax, observed BP-RP) is moved
         back along the reddening vector, A_G = R x E(BP-RP) with R = 1.9, to the isochrone: the
         mass and E >= 0 that minimise the distance in the colour-magnitude diagram. Uncertainty
         and method checks: group ages x 0.7 and x 1.3; R = 1.6 and 2.2; and, for stars with a DR4
         ESP-CS temperature, the mass at that Teff on the same isochrone (no extinction needed).
Tests    With group strata only and mass as an explicit covariate (log M and its square):
         the odds per unit Lambda* in mass thirds, and the interactions of log M with Lambda*,
         absolute density (3D lower bound), present-day FUV and the density exposure E_rho
         (disc_inv_exposure.py, to the group age, nominal).

Exploratory.
    python scripts/disc_inv_mass.py   -> data/results_inv_mass.json
"""
import json
import warnings
from pathlib import Path

import numpy as np
import requests
from astropy.table import Table, join

from carina_inference import logit_fit
from lodestar.paths import DATA, data

import disc_age_env as dae
import disc_checks as dc
import disc_inv_environment as die

warnings.filterwarnings("ignore")
URL = "http://perso.ens-lyon.fr/isabelle.baraffe/BHAC15dir/BHAC15_iso.GAIA"


def log(*a):
    print(*a, flush=True)


def bhac15():
    f = Path(data("ref_bhac15_iso_gaia.txt"))
    if not f.exists():
        r = requests.get(URL, timeout=120)
        r.raise_for_status()
        f.write_text(r.text)
    iso, age, rows = {}, None, []
    for line in f.read_text().splitlines():
        if "t (Gyr)" in line:
            if age is not None and rows:
                iso[age] = np.array(rows)
            age, rows = float(line.split("=")[1]) * 1e3, []           # Myr
        elif age is not None and line.strip() and not line.strip().startswith("!"):
            v = line.split()
            # M/Ms Teff L/Ls g R/Rs Li/Li0 ... G_RSV G G_BP G_RP  (the last four columns)
            rows.append([float(v[0]), float(v[1]), float(v[-3]), float(v[-2]), float(v[-1])])
    if rows:
        iso[age] = np.array(rows)
    return iso


def isochrone_at(iso, age_myr):
    ages = np.array(sorted(iso))
    lo = ages[ages <= age_myr].max()
    hi = ages[ages >= age_myr].min()
    a, b = iso[lo], iso[hi]
    m = np.intersect1d(a[:, 0], b[:, 0])
    A = a[np.isin(a[:, 0], m)]
    Bq = b[np.isin(b[:, 0], m)]
    w = 0.0 if hi == lo else (np.log10(age_myr) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))
    out = A * (1 - w) + Bq * w
    out[:, 0] = A[:, 0]
    # fine grid in mass
    mg = np.exp(np.linspace(np.log(out[:, 0].min()), np.log(out[:, 0].max()), 600))
    cols = [np.interp(np.log(mg), np.log(out[:, 0]), out[:, j]) for j in range(1, 5)]
    return np.column_stack([mg] + cols)                                # M, Teff, G, BP, RP


def masses(o, iso, fage=1.0, R=1.9):
    g = np.asarray(o["group"]).astype(str)
    d = np.sqrt(np.asarray(o["X"], float) ** 2 + np.asarray(o["Y"], float) ** 2 + np.asarray(o["Z"], float) ** 2)
    MG = np.asarray(o["G"], float) - 5 * np.log10(d / 10)
    col = np.asarray(o["bp_rp"], float)
    M = np.full(len(o), np.nan)
    E = np.full(len(o), np.nan)
    for gg, a in dae.AGES.items():
        k = np.flatnonzero(g == gg)
        I = isochrone_at(iso, a * fage)
        ci, gi = I[:, 3] - I[:, 4], I[:, 2]
        for i in k:
            # for each isochrone point: E = projection of the offset on the reddening direction, >= 0
            dc_, dm_ = col[i] - ci, MG[i] - gi
            e = np.clip((dc_ + R * dm_) / (1 + R * R), 0, None)
            res = (dc_ - e) ** 2 + (dm_ - R * e) ** 2
            j = int(np.argmin(res))
            M[i], E[i] = I[j, 0], e[j]
    return M, E


def teff_masses(o, iso):
    g = np.asarray(o["group"]).astype(str)
    te = np.ma.filled(np.ma.asarray(o["teff_espcs"], float), np.nan) if "teff_espcs" in o.colnames else np.full(len(o), np.nan)
    M = np.full(len(o), np.nan)
    for gg, a in dae.AGES.items():
        I = isochrone_at(iso, a)
        k = (g == gg) & np.isfinite(te)
        order = np.argsort(I[:, 1])
        M[k] = np.interp(te[k], I[order, 1], I[order, 0], left=np.nan, right=np.nan)
    return M


def group_strata(o):
    g = np.asarray(o["group"]).astype(str)
    Gb = np.digitize(np.asarray(o["G"], float), [15.0, 16.5])
    return np.char.add(g, np.char.add("|", Gb.astype(str)))


def fitb(y, cols, lab):
    S = np.unique(lab)
    X = np.column_stack(cols + [(lab == L).astype(float) for L in S])
    b, _ = logit_fit(X, y.astype(float))
    pr = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
    cov = np.linalg.inv(X.T @ (X * (pr * (1 - pr))[:, None]) + 1e-6 * np.eye(X.shape[1]))
    return b[:len(cols)], np.sqrt(np.diag(cov))[:len(cols)]


def tests(o, logm, tag):
    y = np.asarray(o["disc"], int)
    lab = group_strata(o)
    ok = np.isfinite(logm)
    kk = dc.df.informative(lab, y, ok)
    lm = logm - np.nanmedian(logm[kk])
    out = {"n": int(kk.sum()), "n_disc": int(y[kk].sum())}
    ci = lambda b, e: [float(np.exp(b)), float(np.exp(b - 1.96 * e)), float(np.exp(b + 1.96 * e))]
    # mass dependence of the disc fraction itself
    b, e = fitb(y[kk], [lm[kk]], lab[kk])
    out["odds_per_dex_mass"] = ci(b[0], e[0])
    # Lambda* in mass thirds
    q = np.nanpercentile(logm[kk], [33.3, 66.7])
    th = np.digitize(logm, q)
    out["lambda_by_mass_third"] = []
    for i in range(3):
        k3 = dc.df.informative(lab, y, kk & (th == i))
        b3, e3 = fitb(y[k3], [np.asarray(o["lam4"], float)[k3], lm[k3]], lab[k3])
        out["lambda_by_mass_third"].append(dict(mass_range=[float(10 ** np.nanmin(logm[kk & (th == i)])), float(10 ** np.nanmax(logm[kk & (th == i)]))],
                                                n=int(k3.sum()), n_disc=int(y[k3].sum()), odds=ci(b3[0], e3[0])))
    # interactions with log M
    out["interactions"] = {}
    for name, col in (("Lambda*", "lam4"), ("absolute density (3D lower bound)", "log_n3d"), ("FUV", "log_g0_3d"), ("density exposure", "logE")):
        v = np.asarray(o[col], float)
        k2 = dc.df.informative(lab, y, kk & np.isfinite(v))
        z = (v - np.nanmean(v[k2])) / np.nanstd(v[k2])
        b, e = fitb(y[k2], [z[k2], lm[k2], lm[k2] ** 2, z[k2] * lm[k2]], lab[k2])
        out["interactions"][name] = dict(n=int(k2.sum()), main_per_sd=ci(b[0], e[0]), interaction_per_dex=ci(b[3], e[3]))
    log(f"   [{tag}] n={out['n']} ({out['n_disc']} discs): disc odds per dex of mass {out['odds_per_dex_mass'][0]:.2f} "
        f"[{out['odds_per_dex_mass'][1]:.2f}, {out['odds_per_dex_mass'][2]:.2f}]; Lambda* by mass third: "
        + "; ".join(f"{r['mass_range'][0]:.2f}-{r['mass_range'][1]:.2f} Msun {r['odds'][0]:.2f} [{r['odds'][1]:.2f}, {r['odds'][2]:.2f}] ({r['n_disc']} discs)"
                    for r in out["lambda_by_mass_third"]))
    log("      interactions with log M (per dex): " + "; ".join(f"{k}: main {v['main_per_sd'][0]:.2f}/sd, x log M {v['interaction_per_dex'][0]:.2f} "
                                                           f"[{v['interaction_per_dex'][1]:.2f}, {v['interaction_per_dex'][2]:.2f}]" for k, v in out["interactions"].items()))
    return out


def main():
    iso = bhac15()
    log(f"BHAC15 isochrones: {len(iso)} ages, {min(iso):.1f}-{max(iso):.0f} Myr")
    o = die.assemble()
    # density exposure to the group age (nominal realisation of disc_inv_exposure.py)
    import disc_inv_exposure as dix
    import disc_traceback as dt
    s, _, _ = dt.sample()
    t4 = Table.read(data("orion_dr4_match.ecsv"))["dr4_source_id", "parallax_error"]
    s = join(s, t4, keys="dr4_source_id", join_type="left")
    nominal, _ = dix.one_realisation(s, np.random.default_rng(0), scale_err=False)
    E = nominal["age"][0]
    pos = {int(x): i for i, x in enumerate(np.asarray(s["dr4_source_id"], np.int64))}
    oi = np.array([pos.get(int(x), -1) for x in np.asarray(o["dr4_source_id"], np.int64)])
    o["logE"] = np.where(oi >= 0, np.log10(E[np.clip(oi, 0, None)]), np.nan)
    out = {"variants": {}}
    log("== G5 masses and mass interactions")
    base_m, base_e = masses(o, iso)
    o["mass"], o["ebprp_iso"] = base_m, base_e
    out["mass_summary"] = dict(median=float(np.nanmedian(base_m)), p10=float(np.nanpercentile(base_m, 10)), p90=float(np.nanpercentile(base_m, 90)),
                               median_E_bprp=float(np.nanmedian(base_e)), at_grid_edge=float(np.mean((base_m <= 0.011) | (base_m >= 1.39))))
    log(f"   masses: median {out['mass_summary']['median']:.2f} Msun (10-90%: {out['mass_summary']['p10']:.2f}-{out['mass_summary']['p90']:.2f}); "
        f"median E(BP-RP) {out['mass_summary']['median_E_bprp']:.2f}; at a grid edge {out['mass_summary']['at_grid_edge']:.3f}")
    out["variants"]["nominal"] = tests(o, np.log10(base_m), "nominal (age, R = 1.9)")
    for tag, fage, R in (("ages x 0.7", 0.7, 1.9), ("ages x 1.3", 1.3, 1.9), ("R = 1.6", 1.0, 1.6), ("R = 2.2", 1.0, 2.2)):
        m, _ = masses(o, iso, fage=fage, R=R)
        out["variants"][tag] = tests(o, np.log10(m), tag)
        out["variants"][tag]["median_abs_dlogm_vs_nominal"] = float(np.nanmedian(np.abs(np.log10(m) - np.log10(base_m))))
    mt = teff_masses(o, iso)
    ok = np.isfinite(mt) & np.isfinite(base_m)
    out["teff_check"] = dict(n=int(ok.sum()), median_dlogm=float(np.median(np.log10(mt[ok]) - np.log10(base_m[ok]))),
                             scatter_dex=float(np.std(np.log10(mt[ok]) - np.log10(base_m[ok]))))
    log(f"   Teff (ESP-CS) masses for {ok.sum()} stars: median offset {out['teff_check']['median_dlogm']:+.2f} dex, scatter {out['teff_check']['scatter_dex']:.2f} dex")
    if ok.sum() > 150:
        out["variants"]["Teff masses"] = tests(o, np.where(np.isfinite(mt), np.log10(mt), np.nan), "Teff (ESP-CS) masses")
    (DATA / "results_inv_mass.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
