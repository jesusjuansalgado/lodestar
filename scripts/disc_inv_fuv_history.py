"""
Investigation G7a: reconstructed FUV histories (brief, section 5). Model-dependent throughout.

Sources   the FUV sources of disc_fuv_full.py (DR4 hot stars with ESP-HS Teff, and six bright O stars
          from their spectral types), restricted to those that together give 99% of the total FUV
          output. Proper motions: DR4 for the DR4 hot stars (ARI mirror, cached); the six bright O
          stars, which have no usable DR4 astrometry, are given the median motion of the named group
          nearest to them on the sky (an assumption).
Tracks    straight lines on the plane of the sky (the frame of disc_traceback.py) for sources and
          test stars alike, from now back to the test star's group age; the line-of-sight separation
          is held at its present value and averaged over the distance errors (20 draws).
Doses     per test star: present-day G0 (check against fuv_orion.ecsv), the time-integrated
          E_FUV = int G0 dt (G0 Myr), the peak G0 along the track, and the time spent above 100 and
          1000 G0. Luminosities are constant in time (no stellar evolution), and stars that have since
          exploded -- such as the likely supernova progenitor in lambda Ori -- are absent: these are
          lower limits on past irradiation where such stars existed.
Tests     within the primary strata: odds per sd of each dose, alone, with Lambda*, and with present-day
          FUV; "ever above X G0" for X = 10, 30, 100, 300, 1000 (an exploratory threshold scan); and, in
          lambda Ori, how the doses relate to Lambda* and to the distance from lambda Ori A.

    python scripts/disc_inv_fuv_history.py   -> data/results_inv_fuv_history.json
"""
import io
import json
import warnings
from pathlib import Path

import astropy.units as u
import numpy as np
import requests
from astropy.coordinates import SkyCoord
from astropy.io.votable import parse_single_table
from astropy.table import Table, join
from scipy.stats import spearmanr

from lodestar.paths import DATA, data

import disc_age_env as dae
import disc_checks as dc
import disc_density as dd
import disc_fuv_full as dff
import disc_traceback as dt
import disc_validation as dv

warnings.filterwarnings("ignore")
N_DEPTH = 20
DT = 0.25


def log(*a):
    print(*a, flush=True)


def hot_pm():
    f = Path(data("orion_hot_pm.ecsv"))
    if not f.exists():
        q = ("SELECT source_id, pmra, pmdec, pmra_error, pmdec_error, radial_velocity FROM gaiadr4.gaia_source "
             "WHERE l BETWEEN 185 AND 225 AND b BETWEEN -35 AND 5 AND parallax BETWEEN 1.6 AND 4.4 "
             "AND phot_g_mean_mag < 12 AND bp_rp < 1.0")
        r = requests.post(dff.ARI, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "MAXREC": "500000", "QUERY": q},
                          timeout=1800)
        r.raise_for_status()
        t = parse_single_table(io.BytesIO(r.content)).to_table()
        t[[c for c in t.colnames if t[c].dtype.kind != "O"]].write(f, format="ascii.ecsv", overwrite=True)
    return Table.read(f)


def basis(X):
    n0 = (X / np.linalg.norm(X, axis=1)[:, None]).mean(0)
    n0 /= np.linalg.norm(n0)
    e1 = np.cross([0.0, 0.0, 1.0], n0); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n0, e1)
    return n0, e1, e2, float(np.median(np.linalg.norm(X, axis=1)))


def project(ra, dec, dist, pmra, pmdec, rv, B):
    n0, e1, e2, dref = B
    c = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, distance=dist * u.pc, pm_ra_cosdec=pmra * u.mas / u.yr, pm_dec=pmdec * u.mas / u.yr,
                 radial_velocity=rv * u.km / u.s, frame="icrs").galactic
    X = np.column_stack([c.cartesian.x.to(u.pc).value, c.cartesian.y.to(u.pc).value, c.cartesian.z.to(u.pc).value])
    V = np.column_stack([c.velocity.d_x.to(u.km / u.s).value, c.velocity.d_y.to(u.km / u.s).value, c.velocity.d_z.to(u.km / u.s).value])
    unit = X / np.linalg.norm(X, axis=1)[:, None]
    P = np.column_stack([unit @ e1, unit @ e2]) / (unit @ n0)[:, None] * dref
    Vp = np.column_stack([V @ e1, V @ e2]) * dt.KMS_TO_PC_MYR
    return P, Vp


def main():
    rng = np.random.default_rng(55)
    s, med_rv, _ = dt.sample()
    _, _, dref, Xs, _ = dt.frame(s)
    B = basis(Xs)
    P_all, V_all, _, _, _ = dt.frame(s)
    g_all = np.asarray(s["group"]).astype(str)
    src = dff.hot_stars()
    lf = np.asarray(src["Lfuv"], float)
    order = np.argsort(-lf)
    keepn = int(np.searchsorted(np.cumsum(lf[order]) / lf.sum(), 0.99) + 1)
    src = src[order[:keepn]]
    log(f"== G7a FUV history: {keepn} sources give 99% of the FUV output ({np.sum(src['origin'] == 'literature')} from spectral types)")
    pm = hot_pm()
    pmap = {str(r["source_id"]): (float(r["pmra"]), float(r["pmdec"])) for r in pm}
    ra, de, dist = np.asarray(src["ra"], float), np.asarray(src["dec"], float), np.asarray(src["d"], float)
    pmra, pmdec = np.full(len(src), np.nan), np.full(len(src), np.nan)
    rv = np.full(len(src), float(np.nanmedian(list(med_rv.values()))))
    # group sky centres and median proper motions, for the bright O stars
    sc_all = SkyCoord(np.asarray(s["ra"], float) * u.deg, np.asarray(s["dec"], float) * u.deg)
    cen = {gg: (np.median(np.asarray(s["ra"], float)[g_all == gg]), np.median(np.asarray(s["dec"], float)[g_all == gg])) for gg in dc.NAMED}
    assumed = []
    for i, n in enumerate(np.asarray(src["name"]).astype(str)):
        if n in pmap:
            pmra[i], pmdec[i] = pmap[n]
        else:
            c = SkyCoord(ra[i] * u.deg, de[i] * u.deg)
            gg = min(cen, key=lambda x: c.separation(SkyCoord(cen[x][0] * u.deg, cen[x][1] * u.deg)).deg)
            k = g_all == gg
            pmra[i], pmdec[i] = np.median(np.asarray(s["pmra"], float)[k]), np.median(np.asarray(s["pmdec"], float)[k])
            rv[i] = med_rv.get(gg, rv[i])
            assumed.append(f"{n} -> {gg}")
    ok = np.isfinite(pmra)
    src, ra, de, dist, pmra, pmdec, rv = src[ok], ra[ok], de[ok], dist[ok], pmra[ok], pmdec[ok], rv[ok]
    Psrc, Vsrc = project(ra, de, dist, pmra, pmdec, rv, B)
    Lf = np.asarray(src["Lfuv"], float)
    sdj = np.asarray(src["sd"], float)
    # test stars
    o = dc.sample()
    gtest = np.asarray(o["group"]).astype(str)
    o = o[np.isin(gtest, dc.NAMED) & (np.asarray(o["disc12"], int) >= 0)]
    pos = {int(x): i for i, x in enumerate(np.asarray(s["dr4_source_id"], np.int64))}
    oi = np.array([pos.get(int(x), -1) for x in np.asarray(o["dr4_source_id"], np.int64)])
    o, oi = o[oi >= 0], oi[oi >= 0]
    Ps, Vs = P_all[oi], V_all[oi]
    di = 1000 / np.asarray(s["parallax"], float)[oi]
    t4 = Table.read(data("orion_dr4_match.ecsv"))["dr4_source_id", "parallax_error"]
    pe = dict(zip(np.asarray(t4["dr4_source_id"], np.int64), np.asarray(t4["parallax_error"], float)))
    sdi = di ** 2 * np.array([pe.get(int(x), 0.03) for x in np.asarray(o["dr4_source_id"], np.int64)]) / 1000
    g = np.asarray(o["group"]).astype(str)
    ages = np.array([dae.AGES[x] for x in g])
    times = np.arange(0, ages.max() + 1e-9, DT)
    # depth draws: line-of-sight separations held at present values, averaged over distance errors
    dz = (di[:, None, None] + sdi[:, None, None] * rng.standard_normal((len(o), 1, N_DEPTH))) - \
         (dist[None, :, None] + sdj[None, :, None] * rng.standard_normal((1, len(src), N_DEPTH)))
    G0t = np.zeros((len(times), len(o)))
    for it, t in enumerate(times):
        dp2 = np.sum(((Ps - Vs * t)[:, None, :] - (Psrc - Vsrc * t)[None, :, :]) ** 2, axis=2)   # (nstar, nsrc) pc^2
        # flux averaged over the depth draws: mean_k 1/(dp2 + dz_k^2)
        inv = np.mean(1.0 / np.maximum(dp2[:, :, None] + dz ** 2, 0.05 ** 2), axis=2)
        G0t[it] = (inv / dff.PC ** 2 * Lf[None, :] / (4 * np.pi)).sum(1) / dff.G0
    mask = times[:, None] <= ages[None, :] + 1e-9
    E = np.array([np.trapezoid(G0t[mask[:, i], i], times[mask[:, i]]) for i in range(len(o))])
    peak = np.array([G0t[mask[:, i], i].max() for i in range(len(o))])
    above = {thr: np.array([DT * np.sum(G0t[mask[:, i], i] > thr) for i in range(len(o))]) for thr in (100, 1000)}
    fu = Table.read(data("fuv_orion.ecsv"))["dr4_source_id", "g0_3d"]
    gm = dict(zip(np.asarray(fu["dr4_source_id"], np.int64), np.asarray(fu["g0_3d"], float)))
    g0_paper = np.array([gm.get(int(x), np.nan) for x in np.asarray(o["dr4_source_id"], np.int64)])
    chk = np.isfinite(g0_paper) & (g0_paper > 0)
    out = {"n_sources": int(len(src)), "assumed_motions": assumed, "n_stars": int(len(o)),
           "present_vs_paper": dict(spearman=float(spearmanr(np.log10(G0t[0][chk]), np.log10(g0_paper[chk])).statistic),
                                    median_offset_dex=float(np.median(np.log10(G0t[0][chk]) - np.log10(g0_paper[chk])))),
           "percentiles": {k: [float(x) for x in np.percentile(v, [5, 50, 95])] for k, v in (("present", G0t[0]), ("E_FUV", E), ("peak", peak))},
           "frac_ever_above": {str(thr): float(np.mean(peak > thr)) for thr in (10, 30, 100, 300, 1000)}}
    log(f"   present-day G0 against fuv_orion.ecsv: Spearman {out['present_vs_paper']['spearman']:+.2f}, offset {out['present_vs_paper']['median_offset_dex']:+.2f} dex")
    log(f"   G0 now (5/50/95%) {np.round(out['percentiles']['present'], 1)}; E_FUV (G0 Myr) {np.round(out['percentiles']['E_FUV'], 1)}; "
        f"peak {np.round(out['percentiles']['peak'], 1)}; fraction ever above 100 / 1000 G0: {out['frac_ever_above']['100']:.2f} / {out['frac_ever_above']['1000']:.2f}")
    o["logE_fuv"], o["logpeak_fuv"], o["lognow_fuv"] = np.log10(E + 1e-3), np.log10(peak + 1e-3), np.log10(G0t[0] + 1e-3)
    o["t100"], o["t1000"] = above[100], above[1000]
    o["dr4_source_id", "logE_fuv", "logpeak_fuv", "lognow_fuv"].write(data("inv_fuv_history_stars.ecsv"), format="ascii.ecsv", overwrite=True)
    lab, keep = dc.quiet(dd.strata, o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    y = np.asarray(o["disc"], int)
    lam = np.asarray(o["lam4"], float)
    kk = dc.df.informative(lab, y, keep)
    z = lambda v: (v[kk] - v[kk].mean()) / v[kk].std() if v[kk].std() > 0 else v[kk] * 0
    ci = lambda b, e: [float(np.exp(b)), float(np.exp(b - 1.96 * e)), float(np.exp(b + 1.96 * e))]
    out["tests"] = {}
    log("   within strata (odds per sd): alone / with Lambda* (Lambda*) / with present-day FUV")
    for name, col in (("present G0", "lognow_fuv"), ("E_FUV", "logE_fuv"), ("peak G0", "logpeak_fuv"), ("time above 100 G0", "t100"), ("time above 1000 G0", "t1000")):
        v = np.asarray(o[col], float)
        if v[kk].std() == 0:
            out["tests"][name] = dict(note="no variation")
            log(f"      {name:20s} no variation")
            continue
        b1, e1 = dc.df.logit_terms(y[kk].astype(float), [z(v)], lab[kk])
        b2, e2 = dc.df.logit_terms(y[kk].astype(float), [z(lam), z(v)], lab[kk])
        b3, e3 = dc.df.logit_terms(y[kk].astype(float), [z(np.asarray(o["lognow_fuv"], float)), z(v)], lab[kk])
        out["tests"][name] = dict(alone=ci(b1[0], e1[0]), with_lambda=ci(b2[1], e2[1]), lambda_beside=ci(b2[0], e2[0]), beyond_present=ci(b3[1], e3[1]))
        r = out["tests"][name]
        log(f"      {name:20s} {r['alone'][0]:.2f} [{r['alone'][1]:.2f}, {r['alone'][2]:.2f}] / {r['with_lambda'][0]:.2f} ({r['lambda_beside'][0]:.2f}) / {r['beyond_present'][0]:.2f}")
    out["threshold_scan"] = {}
    for thr in (10, 30, 100, 300, 1000):
        v = (peak > thr).astype(float)
        if 10 <= v[kk].sum() <= kk.sum() - 10:
            b, e = dc.df.logit_terms(y[kk].astype(float), [v[kk]], lab[kk])
            out["threshold_scan"][str(thr)] = dict(n_above=int(v[kk].sum()), odds=ci(b[0], e[0]))
    log("   ever above X G0 (exploratory): " + "; ".join(f"{k}: {v['odds'][0]:.2f} [{v['odds'][1]:.2f}, {v['odds'][2]:.2f}] (n {v['n_above']})" for k, v in out["threshold_scan"].items()))
    # lambda Ori
    kl = g == "$\\lambda$ Ori"
    sky = dv.sky(o[kl])
    dl = np.log10(sky.separation(SkyCoord(83.78449 * u.deg, 9.93416 * u.deg)).deg)
    out["lambda_ori"] = dict(rho_E_lambda=float(spearmanr(np.asarray(o["logE_fuv"])[kl], lam[kl]).statistic),
                             rho_E_distance=float(spearmanr(np.asarray(o["logE_fuv"])[kl], dl).statistic),
                             rho_lambda_distance=float(spearmanr(lam[kl], dl).statistic))
    log(f"   lambda Ori: Spearman E_FUV-Lambda* {out['lambda_ori']['rho_E_lambda']:+.2f}, E_FUV-log distance {out['lambda_ori']['rho_E_distance']:+.2f}, "
        f"Lambda*-log distance {out['lambda_ori']['rho_lambda_distance']:+.2f}")
    (DATA / "results_inv_fuv_history.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
