"""
Investigation I4 and I6: disc diagnostics beyond the WISE flag, and stellar mass.

  accretion   CIDA spectroscopic census of Orion OB1 (Briceno et al. 2019): classical (C),
              borderline (CW) and weak-line (W) T Tauri stars from H-alpha. Accretion against
              Lambda* within the primary strata, for all test stars with a CIDA class and among
              WISE-discless stars; and among WISE discs, whether accretion goes with Lambda*.
              CIDA selected its targets by optical variability, which favours accretors.
  dust mass   ALMA 1.3 mm surveys verified in VizieR: sigma Ori (Ansdell et al. 2017,
              J/AJ/153/240) and Upper Sco (Barenfeld et al. 2016, J/ApJ/827/142). Dust mass
              against Lambda* and stellar mass with a censored-normal (Tobit) regression that keeps
              the upper limits; in sigma Ori also against the projected distance from sigma Ori AB
              (whose FUV field Ansdell et al. found to deplete nearby discs). All sample stars are
              used, not only isolated ones, since ALMA does not suffer the WISE blending.
  mass        Does the Orion density effect depend on stellar mass? The Lambda* odds in bluer and
              redder halves of each stratum and a Lambda* x BP-RP interaction. BP-RP is a mass
              proxy at fixed age and extinction; no isochrone masses are derived here.

Exploratory.
    python scripts/disc_inv_diagnostics.py   -> data/results_inv_diagnostics.json
"""
import json
import warnings

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
from scipy.optimize import minimize
from scipy.stats import norm, spearmanr

from lodestar.paths import DATA, data

import disc_checks as dc
import disc_density as dd
import disc_validation as dv

warnings.filterwarnings("ignore")
NAMED = dc.NAMED
SIGMA_ORI_AB = SkyCoord(84.68652 * u.deg, -2.60006 * u.deg)


def log(*a):
    print(*a, flush=True)


def fl(t, c):
    return dv.fl(t, c)


def tobit(y, X, cens):
    """Censored-normal regression; y is the value or the upper limit, cens True for limits."""
    def nll(p):
        b, s = p[:-1], np.exp(p[-1])
        mu = X @ b
        ll = np.sum(norm.logpdf(y[~cens], mu[~cens], s)) + np.sum(norm.logcdf((y[cens] - mu[cens]) / s))
        return -ll
    b0 = np.linalg.lstsq(X, y, rcond=None)[0]
    p0 = np.concatenate([b0, [np.log(np.std(y - X @ b0) + 1e-3)]])
    r = minimize(nll, p0, method="BFGS")
    # numerical Hessian for the errors
    h = 1e-4
    k = len(r.x)
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            e_i, e_j = np.eye(k)[i] * h, np.eye(k)[j] * h
            H[i, j] = (nll(r.x + e_i + e_j) - nll(r.x + e_i - e_j) - nll(r.x - e_i + e_j) + nll(r.x - e_i - e_j)) / (4 * h * h)
    cov = np.linalg.inv(H)
    return r.x[:-1], np.sqrt(np.diag(cov))[:-1], float(np.exp(r.x[-1]))


def accretion(o):
    cv = dv.ref("J/AJ/157/85/table3", "briceno2019_cvso")
    idx = dv.match(o, cv["RAJ2000"], cv["DEJ2000"])
    typ = np.full(len(o), "", dtype=object)
    ty = dv.st(cv, "Type")
    for j in np.flatnonzero(idx >= 0):
        typ[idx[j]] = ty[j]
    typ = typ.astype(str)
    o["cida"] = typ
    g = np.asarray(o["group"]).astype(str)
    has = typ != ""
    out = {"n_matched": int(has.sum()), "by_group": {gg: int(np.sum(has & (g == gg))) for gg in NAMED},
           "classes": {c: int(np.sum(typ == c)) for c in ("C", "CW", "W")}}
    wise = np.asarray(o["disc12"], int)
    out["wise_disc_rate_by_class"] = {c: [int(np.sum((typ == c) & (wise == 1))), int(np.sum(typ == c))] for c in ("C", "CW", "W")}
    tests = {}
    for name, sel, lab in (("C vs W", has & (typ != "CW"), typ == "C"), ("C+CW vs W", has, np.isin(typ, ["C", "CW"])),
                           ("C vs W, WISE-discless only", has & (typ != "CW") & (wise == 0), typ == "C"),
                           ("WISE disc, same stars", has, wise == 1)):
        t = o[sel]
        t["disc"] = lab[sel].astype(int)
        r = dc.quiet(dd.test, name, t, *dc.quiet(dd.strata, t, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS))
        tests[name] = {k: r[k] for k in ("n", "n_disc", "p_perm", "odds_ratio_per_lambda", "or_ci95")}
    out["tests"] = tests
    log(f"\n== accretion (CIDA): {has.sum()} test stars matched ({out['by_group']}); classes {out['classes']}; "
        f"WISE disc rate C {out['wise_disc_rate_by_class']['C']}, CW {out['wise_disc_rate_by_class']['CW']}, W {out['wise_disc_rate_by_class']['W']}")
    for k, r in tests.items():
        log(f"   {k:28s} n={r['n']:4d} accretors/discs={r['n_disc']:3d}: {r['odds_ratio_per_lambda']:.2f} [{r['or_ci95'][0]:.2f}, {r['or_ci95'][1]:.2f}] p={r['p_perm']:.3f}")
    return out


def full_sample(region):
    t = Table.read(data(f"disc_env_{region}.ecsv"))["dr4_source_id", "X", "Y", "Z", "lam4", "group", "G", "bp_rp"]
    return t


def alma_sigma_ori():
    a = dv.ref("J/AJ/153/240/sources", "ansdell2017_sigori")
    s = full_sample("orion")
    idx = dv.match(s, a["RAJ2000"], a["DEJ2000"])
    k = idx >= 0
    F, eF, rms = fl(a, "F1.33"), fl(a, "e_F1.33"), fl(a, "rms")
    md, mstar = fl(a, "Mdust"), fl(a, "Mass")
    det = F > 3 * rms
    # dust mass per mJy from the detections (the survey's own conversion), for the upper limits
    scale = np.nanmedian(md[det & (F > 0)] / F[det & (F > 0)])
    val = np.where(det, md, 3 * rms * scale)
    lam = np.full(len(a), np.nan)
    lam[k] = np.asarray(s["lam4"], float)[idx[k]]
    ra, de = np.asarray(a["RAJ2000"]), np.asarray(a["DEJ2000"])
    c = SkyCoord(ra.astype(str), de.astype(str), unit=(u.hourangle, u.deg)) if ra.dtype.kind in "US" else SkyCoord(ra * u.deg, de * u.deg)
    dsig = c.separation(SIGMA_ORI_AB).radian * 400.0                      # pc at 400 pc
    ok = k & np.isfinite(val) & (val > 0) & np.isfinite(mstar) & (mstar > 0)
    y = np.log10(val[ok])
    cens = ~det[ok]
    out = {"n_catalogue": int(len(a)), "n_matched": int(k.sum()), "n_used": int(ok.sum()), "n_detected": int((~cens).sum())}
    X1 = np.column_stack([np.ones(ok.sum()), np.log10(mstar[ok]), lam[ok]])
    b, e, s_ = tobit(y, X1, cens)
    out["lambda"] = dict(slope=float(b[2]), se=float(e[2]), mstar_slope=float(b[1]), scatter=s_)
    X2 = np.column_stack([np.ones(ok.sum()), np.log10(mstar[ok]), lam[ok], np.log10(dsig[ok])])
    b2, e2, _ = tobit(y, X2, cens)
    out["lambda_and_distance"] = dict(lambda_slope=float(b2[2]), lambda_se=float(e2[2]), logd_slope=float(b2[3]), logd_se=float(e2[3]))
    X3 = np.column_stack([np.ones(ok.sum()), np.log10(mstar[ok]), np.log10(dsig[ok])])
    b3, e3, _ = tobit(y, X3, cens)
    out["distance"] = dict(logd_slope=float(b3[2]), logd_se=float(e3[2]))
    out["spearman_lambda_dsig"] = float(spearmanr(lam[ok], dsig[ok]).statistic)
    log(f"\n== ALMA sigma Ori (Ansdell+2017): {out['n_catalogue']} sources, {out['n_matched']} in our sample, {out['n_used']} used "
        f"({out['n_detected']} detected). Tobit log Mdust: per unit Lambda* {b[2]:+.2f} +- {e[2]:.2f} dex (with log M*); "
        f"per dex of distance from sigma Ori AB {b3[2]:+.2f} +- {e3[2]:.2f}; both: Lambda* {b2[2]:+.2f} +- {e2[2]:.2f}, "
        f"distance {b2[3]:+.2f} +- {e2[3]:.2f}; Spearman(Lambda*, distance) {out['spearman_lambda_dsig']:+.2f}")
    return out


def alma_upper_sco():
    a = dv.ref("J/ApJ/827/142/stars", "barenfeld2016_usco")
    s = full_sample("scocen")
    idx = dv.match(s, a["_RA"], a["_DE"])
    k = idx >= 0
    # disc type from Luhman & Esplin (2020); the cached VizieR table carries none
    lu = dv.ref("J/AJ/160/44/table5", "luhman2020_disks")
    from astropy.coordinates import SkyCoord as SC
    ca = SC(np.asarray(a["_RA"], float) * u.deg, np.asarray(a["_DE"], float) * u.deg)
    lra, lde = np.asarray(lu["RAJ2000"]), np.asarray(lu["DEJ2000"])
    cl = SC(lra.astype(str), lde.astype(str), unit=(u.hourangle, u.deg)) if lra.dtype.kind in "US" else SC(lra * u.deg, lde * u.deg)
    jj, sep, _ = ca.match_to_catalog_sky(cl)
    dtype = np.where(sep < 2 * u.arcsec, dv.st(lu, "DiskType")[jj], "")
    typ = dtype.astype(str)
    lim = dv.st(a, "l_Mdust") == "<"
    md, logm = fl(a, "Mdust"), fl(a, "logM")
    lam = np.full(len(a), np.nan)
    lam[k] = np.asarray(s["lam4"], float)[idx[k]]
    prim = np.isin(typ, list(dv.DISC)) & ~np.char.startswith(np.char.lower(typ), "debris")
    ok = k & prim & np.isfinite(md) & (md > 0) & np.isfinite(logm)
    y = np.log10(md[ok])
    cens = lim[ok]
    out = {"n_catalogue": int(len(a)), "n_matched": int(k.sum()), "n_used": int(ok.sum()), "n_detected": int((~cens).sum()),
           "types": {t: int(np.sum(typ == t)) for t in np.unique(typ)}}
    X = np.column_stack([np.ones(ok.sum()), logm[ok], lam[ok]])
    b, e, s_ = tobit(y, X, cens)
    out["lambda"] = dict(slope=float(b[2]), se=float(e[2]), mstar_slope=float(b[1]), scatter=s_)
    log(f"\n== ALMA Upper Sco (Barenfeld+2016): {out['n_catalogue']} stars, {out['n_matched']} in our sample, {out['n_used']} primordial discs used "
        f"({out['n_detected']} detected); types {out['types']}. Tobit log Mdust per unit Lambda* {b[2]:+.2f} +- {e[2]:.2f} dex "
        f"(per dex M* {b[1]:+.2f})")
    return out


def mass(o):
    lab, keep = dc.quiet(dd.strata, o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    y = np.asarray(o["disc"], int)
    lam, col = fl(o, "lam4"), fl(o, "bp_rp")
    kk = dc.df.informative(lab, y, keep & np.isfinite(col))
    z = np.zeros(len(o))
    for L in np.unique(lab[kk]):
        m = kk & (lab == L)
        z[m] = col[m] - np.median(col[m])
    b, e = dc.df.logit_terms(y[kk].astype(float), [lam[kk], z[kk], lam[kk] * z[kk]], lab[kk])
    out = {"interaction_per_mag": float(np.exp(b[2])), "interaction_ci95": [float(np.exp(b[2] - 1.96 * e[2])), float(np.exp(b[2] + 1.96 * e[2]))]}
    # coarse mass ranges: BP-RP < 2 (roughly K and early M at these ages) and >= 2
    for nm, sel in (("bluer (BP-RP < 2)", col < 2.0), ("redder (BP-RP >= 2)", col >= 2.0)):
        k2 = dc.df.informative(lab, y, kk & sel)
        bb, ee = dc.orfit(lam[k2], y[k2], lab[k2])
        out[nm] = dict(n=int(k2.sum()), n_disc=int(y[k2].sum()), odds=float(np.exp(bb)), ci95=[float(np.exp(bb - 1.96 * ee)), float(np.exp(bb + 1.96 * ee))],
                       disc_fraction=float(y[k2].mean()))
    log(f"\n== mass: Lambda* x BP-RP interaction {out['interaction_per_mag']:.2f} [{out['interaction_ci95'][0]:.2f}, {out['interaction_ci95'][1]:.2f}] per mag; "
        + "; ".join(f"{nm}: {r['odds']:.2f} [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}] (n {r['n']}, {r['n_disc']} discs)" for nm, r in out.items() if isinstance(r, dict)))
    return out


def main():
    o = dc.sample()
    g = np.asarray(o["group"]).astype(str)
    o = o[np.isin(g, NAMED) & (np.asarray(o["disc12"], int) >= 0)]
    out = {"accretion": accretion(o), "alma_sigma_ori": alma_sigma_ori(), "alma_upper_sco": alma_upper_sco(), "mass": mass(o)}
    (DATA / "results_inv_diagnostics.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
