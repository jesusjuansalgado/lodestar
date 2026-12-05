"""
Young-star discs against local density: step 9, far-UV flux for every Orion
star, from the DR4 hot stars.

The Anania et al. (2026) fluxes cover a third of the sample (members of known
sub-clusters), so the radiation test (disc_fuv.py) had little power. Here the
FUV flux (912-2070 A, in G0 = 1.6e-3 erg s^-1 cm^-2) is computed at every
star of the Orion sample.

  sources    Hot stars in the Orion volume (l 185-225, b -35..5 deg, parallax
             1.6-4.4 mas): Gaia DR4 candidates with G < 12 and BP-RP < 1.0
             from the ARI mirror, then ESP-HS Teff and A_G from the ESA archive
             (gaiadr4.ap_hot) by source_id; Teff > 10 000 K kept. Cached in
             data/orion_hot.ecsv.
             The brightest O stars have no usable DR4 solution (no ESP-HS
             parameters, an impossible parallax, or no entry at all); they are
             added from their spectral types, with Teff and log L from the
             observational O-star scale of Martins, Schaerer & Hillier (2005,
             A&A 436, 1049) -- B0 Ia from the literature -- and the distance of
             their group. These values are approximate (about 0.1 dex).
  luminosity For DR4 stars, L_bol from the extinction-corrected absolute G and
             the fraction of a blackbody's flux in the G band (a 330-1050 nm
             top hat), zero-pointed on the Sun; L_FUV = L_bol x the blackbody
             fraction in 912-2070 A. A blackbody overestimates the FUV of hot
             stars somewhat; the scale is common to all sources, and the
             absolute level is compared with Anania et al.
  geometry   G0 at each young star = sum of L_FUV / (4 pi r^2) over the hot
             stars, optically thin, with r (a) the projected separation at the
             young star's distance (an upper limit on G0), and (b) the 3D
             separation averaged over 50 draws of both stars' distances from
             their parallax errors (the expectation of G0).

Then the radiation test of disc_fuv.py is rerun on all isolated Orion stars.

    python scripts/disc_fuv_full.py   -> data/fuv_orion.ecsv, data/results_disc_fuv_full.json
"""
import io
import json
import time
import warnings
from pathlib import Path

import numpy as np
import requests
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.io.votable import from_table, parse_single_table, writeto
from astropy.table import Table, join

from lodestar.paths import DATA, data

import disc_age as da
import disc_density as dd
import disc_fuv as df
import disc_robustness as dr
import disc_validation as dv

warnings.filterwarnings("ignore")
ARI = "https://gaia.ari.uni-heidelberg.de/tap/sync"
ESA = "https://gea.esac.esa.int/tap-server/tap/sync"
G0 = 1.6e-3                           # erg s^-1 cm^-2
LSUN = 3.828e33
PC = 3.0857e18
N_DRAW = 50

# The brightest O stars, which have no usable DR4 solution: (ra, dec) J2000 deg,
# Teff K, log L/Lsun, distance pc. Teff and log L from the spectral type on the
# observational scale of Martins et al. (2005); eps Ori from the literature.
# Approximate (about 0.1 dex); the distance is that of the host group.
LIT = {
    "theta2 Ori A O9.5V":  (83.8454, -5.4160, 31900, 4.62, 390),
    "iota Ori O9III":      (83.8583, -5.9099, 31600, 5.12, 390),
    "sigma Ori AB O9.5V":  (84.6865, -2.6000, 31900, 4.62, 400),
    "zeta Ori A O9.7Ib":   (85.1897, -1.9426, 30000, 5.41, 390),
    "delta Ori A O9.5II":  (83.0017, -0.2991, 30800, 5.25, 390),
    "eps Ori B0Ia":        (84.0534, -1.2019, 27500, 5.44, 390),
}
LIT_DIST_ERR = 15.0


def log(*a):
    print(*a, flush=True)


def bb_fraction(T, lo_nm, hi_nm, n=4000):
    """Fraction of a blackbody's bolometric flux between lo and hi (nm)."""
    lam = np.linspace(lo_nm, hi_nm, n) * 1e-7                       # cm
    h, c, k = 6.626e-27, 2.998e10, 1.381e-16
    T = np.atleast_1d(np.asarray(T, float))
    B = (2 * h * c ** 2 / lam[None] ** 5) / np.expm1(h * c / (lam[None] * k * T[:, None]))
    return np.trapezoid(B, lam, axis=1) * np.pi / (5.6704e-5 * T ** 4)


def hot_stars():
    f = Path(data("orion_hot.ecsv"))
    if not f.exists():
        q = ("SELECT source_id, ra, dec, l, b, parallax, parallax_error, phot_g_mean_mag, bp_rp FROM gaiadr4.gaia_source "
             "WHERE l BETWEEN 185 AND 225 AND b BETWEEN -35 AND 5 AND parallax BETWEEN 1.6 AND 4.4 "
             "AND phot_g_mean_mag < 12 AND bp_rp < 1.0")
        r = requests.post(ARI, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable",
                                     "MAXREC": "500000", "QUERY": q}, timeout=1800)
        r.raise_for_status()
        cand = parse_single_table(io.BytesIO(r.content)).to_table()
        buf = io.BytesIO()
        writeto(from_table(Table({"sid": np.asarray(cand["source_id"], np.int64)})), buf)
        q = ("SELECT u.sid AS source_id, h.teff_esphs, h.logg_esphs, h.ag_esphs, h.av_esphs, h.flags_esphs "
             "FROM tap_upload.ids AS u JOIN gaiadr4.ap_hot AS h ON h.source_id = u.sid")
        for k in range(6):
            r = requests.post(ESA, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable",
                                         "UPLOAD": "ids,param:ids", "QUERY": q},
                              files={"ids": ("ids.xml", buf.getvalue())}, timeout=900)
            if r.status_code == 200:
                break
            time.sleep(20 * (k + 1))
        r.raise_for_status()
        join(cand, parse_single_table(io.BytesIO(r.content)).to_table(), keys="source_id").write(
            f, format="ascii.ecsv", overwrite=True)
    h = Table.read(f)
    T = da.fl(h, "teff_esphs")
    h = h[np.isfinite(T) & (T > 10000)]
    # drop DR4 rows that are the bright O stars' neighbours mis-matched, or the stars themselves
    hc = SkyCoord(np.asarray(h["ra"], float) * u.deg, np.asarray(h["dec"], float) * u.deg)
    drop = np.zeros(len(h), bool)
    for ra, de, *_ in LIT.values():
        drop |= hc.separation(SkyCoord(ra * u.deg, de * u.deg)).arcsec < 3
    h = h[~drop]
    d = 1000 / np.asarray(h["parallax"], float)
    sd = d ** 2 * np.asarray(h["parallax_error"], float) / 1000
    G0abs = np.asarray(h["phot_g_mean_mag"], float) - np.nan_to_num(da.fl(h, "ag_esphs"), nan=0.0) - 5 * np.log10(d / 10)
    T = da.fl(h, "teff_esphs")
    fG, fGsun = bb_fraction(T, 330, 1050), bb_fraction([5772], 330, 1050)[0]
    Lbol = 10 ** (-0.4 * (G0abs - 4.67)) * fGsun / fG
    Lfuv = Lbol * LSUN * bb_fraction(T, 91.2, 207.0)
    src = Table({"name": np.asarray(h["source_id"]).astype(str), "ra": np.asarray(h["ra"], float),
                 "dec": np.asarray(h["dec"], float), "d": d, "sd": sd, "teff": T, "logL": np.log10(Lbol),
                 "Lfuv": Lfuv, "origin": np.full(len(h), "DR4")})
    for n, (ra, de, T_, lL, dist) in LIT.items():
        src.add_row(dict(name=n, ra=ra, dec=de, d=dist, sd=LIT_DIST_ERR, teff=T_, logL=lL,
                         Lfuv=10 ** lL * LSUN * bb_fraction([T_], 91.2, 207.0)[0], origin="literature"))
    return src


def fluxes(stars, src, eplx, rng):
    """G0 at each star: projected (upper limit) and 3D (mean over distance draws)."""
    sc = SkyCoord(src["ra"] * u.deg, src["dec"] * u.deg)
    pos = dv.sky(stars)
    X, Y, Z = (np.asarray(stars[c], float) for c in "XYZ")
    d = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    sd = d ** 2 * eplx / 1000
    Lf = np.asarray(src["Lfuv"], float)
    ds, sds = np.asarray(src["d"], float), np.asarray(src["sd"], float)
    proj, three = np.zeros(len(stars)), np.zeros(len(stars))
    for i in range(len(stars)):
        th = pos[i].separation(sc).radian
        rp = np.maximum(d[i] * th, 0.05) * PC                        # floor 0.05 pc
        proj[i] = np.sum(Lf / (4 * np.pi * rp ** 2)) / G0
        di = d[i] + sd[i] * rng.standard_normal(N_DRAW)
        dj = ds[None] + sds[None] * rng.standard_normal((N_DRAW, len(ds)))
        r2 = di[:, None] ** 2 + dj ** 2 - 2 * di[:, None] * dj * np.cos(th)[None]
        r2 = np.maximum(r2, 0.05 ** 2) * PC ** 2
        three[i] = np.mean(np.sum(Lf[None] / (4 * np.pi * r2), axis=1)) / G0
    return proj, three


def main():
    src = hot_stars()
    log(f"FUV sources: {np.sum(src['origin'] == 'DR4')} DR4 hot stars (Teff > 10 kK) + "
        f"{np.sum(src['origin'] == 'literature')} bright O stars from their spectral types")
    top = np.argsort(-np.asarray(src["Lfuv"]))[:10]
    for k in top:
        log(f"   {src['name'][k]:24s} {src['origin'][k]:10s} Teff {src['teff'][k]:6.0f}  log L {src['logL'][k]:.2f}"
            f"  d {src['d'][k]:5.0f} pc  share of total L_FUV {src['Lfuv'][k] / np.sum(src['Lfuv']):.3f}")

    S = dr.with_neighbours("orion")
    o = S[np.asarray(S["n_nb"]) == 0]
    w = Table.read(data("wise_discs_orion.ecsv"))["dr4_source_id", "dr3_source_id"]
    o = join(o, w, keys="dr4_source_id", join_type="left")
    o = da.add_age(o, "orion", "bp_rp")
    m4 = Table.read(data("orion_dr4_match.ecsv"))["dr4_source_id", "parallax_error"]
    o = join(o, m4, keys="dr4_source_id", join_type="left")
    rng = np.random.default_rng(11)
    proj, three = fluxes(o, src, np.asarray(o["parallax_error"], float), rng)
    o["g0_proj"], o["g0_3d"] = proj, three
    o["dr4_source_id", "dr3_source_id", "g0_proj", "g0_3d"].write(data("fuv_orion.ecsv"), format="ascii.ecsv",
                                                                     overwrite=True)
    out = {"n_sources_dr4": int(np.sum(src["origin"] == "DR4")), "literature_sources": list(LIT)}

    # agreement with Anania et al. 2026 where both exist
    f = df.fuv_table()
    an = Table({"dr3_source_id": np.asarray(f["GaiaDR3"], np.int64), "ffuv": dv.fl(f, "FFUV")})
    c = join(o["dr3_source_id", "g0_proj", "g0_3d"], an, keys="dr3_source_id")
    from scipy.stats import spearmanr
    for k in ("g0_proj", "g0_3d"):
        ok = (np.asarray(c["ffuv"]) > 0) & (np.asarray(c[k]) > 0)
        rho = spearmanr(np.log10(c[k][ok]), np.log10(c["ffuv"][ok]))
        ratio = np.median(np.log10(c[k][ok]) - np.log10(c["ffuv"][ok]))
        log(f"   {k} against Anania et al.: n={ok.sum()}  Spearman {rho.statistic:+.2f}  median offset {ratio:+.2f} dex")
        out[f"anania_{k}"] = dict(n=int(ok.sum()), spearman=float(rho.statistic), median_offset_dex=float(ratio))
    for k in ("g0_proj", "g0_3d"):
        pc = np.percentile(np.log10(o[k]), [5, 50, 95])
        out[f"{k}_log_percentiles_5_50_95"] = [float(x) for x in pc]
        out[f"{k}_frac_above_100"] = float(np.mean(np.asarray(o[k]) > 100))
        log(f"   {k} percentiles 5/50/95 (log G0): {np.round(pc, 2)}")
    lf = np.asarray(src["Lfuv"], float)
    out["literature_share_of_lfuv"] = float(lf[np.asarray(src["origin"]) == "literature"].sum() / lf.sum())

    for k in ("g0_3d", "g0_proj"):
        ok = np.asarray(o[k]) > 0
        oo = o[ok]
        oo["ffuv"] = oo[k]
        oo.remove_column("dr3_source_id")
        oo["dr3_source_id"] = np.arange(len(oo))                     # radiation() joins on it; fluxes are already in
        oo["ffuv"] = np.asarray(oo[k], float)
        out[k] = radiation_full(oo, k)
    (DATA / "results_disc_fuv_full.json").write_text(json.dumps(out, indent=2))
    log(f"\nwrote {DATA / 'results_disc_fuv_full.json'}")


def radiation_full(s, name):
    """disc_fuv.radiation's tests, with the flux already attached as s['ffuv']."""
    from scipy.stats import spearmanr
    lf = np.log10(np.asarray(s["ffuv"], float))
    s["log_fuv"] = lf
    disc = np.asarray(s["disc"], int)
    lam = np.asarray(s["lam4"], float)
    g = np.asarray(s["group"]).astype(str)
    named = ~np.isin(g, list(dd.ORI_NOT_GROUPS))
    ter = np.digitize(lf, np.percentile(lf, [33.3, 66.7]))
    rates = [float(disc[ter == i].mean()) for i in range(3)]
    rl, rv = [], []
    for gg in np.unique(g[named]):
        k = named & (g == gg)
        rl.append(lam[k] - lam[k].mean()); rv.append(lf[k] - lf[k].mean())
    rho = spearmanr(np.concatenate(rl), np.concatenate(rv))
    log(f"\n== {name}: {len(s)} stars; disc rate low / mid / high FUV: {rates[0]:.3f} / {rates[1]:.3f} / {rates[2]:.3f};"
        f"  Lambda* vs log G0 within named groups: Spearman {rho.statistic:+.3f}")
    out = dict(n=int(len(s)), disc_rate_by_fuv_tercile=rates, spearman_lambda_fuv=float(rho.statistic))
    for label, with_age in (("group x colour x G", False), ("group x colour x G x age", True)):
        lab, keep = dd.strata(s, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
        ok = keep.copy()
        if with_age:
            dM = np.asarray(s["dM"], float)
            ok &= np.isfinite(dM)
            lab = np.char.add(np.char.add(lab, "|age"), np.digitize(dM, np.nanpercentile(dM[ok], [33.3, 66.7])).astype(str))
        k = df.informative(lab, disc, ok)
        L, y = lab[k], disc[k]
        rng = np.random.default_rng(7)
        of, sf, pf = df.perm_test(lf[k], y, L, rng)
        bf, ef = df.logit_terms(y, [lf[k]], L)
        bj, ej = df.logit_terms(y, [lf[k], lam[k]], L)
        r = dict(n=int(k.sum()), n_disc=int(y.sum()), p_fuv=float(pf), fuv_diff=float(of),
                 or_per_dex_fuv=float(np.exp(bf[0])), or_fuv_ci95=[float(np.exp(bf[0] - 1.96 * ef[0])), float(np.exp(bf[0] + 1.96 * ef[0]))],
                 joint_or_fuv=float(np.exp(bj[0])), joint_or_fuv_ci95=[float(np.exp(bj[0] - 1.96 * ej[0])), float(np.exp(bj[0] + 1.96 * ej[0]))],
                 joint_or_lambda=float(np.exp(bj[1])), joint_or_lambda_ci95=[float(np.exp(bj[1] - 1.96 * ej[1])), float(np.exp(bj[1] + 1.96 * ej[1]))])
        log(f"   {label}: {r['n']} stars ({r['n_disc']} discs);  FUV alone: odds per dex {r['or_per_dex_fuv']:.2f} "
            f"[{r['or_fuv_ci95'][0]:.2f}, {r['or_fuv_ci95'][1]:.2f}], p = {pf:.4f};  both: FUV {r['joint_or_fuv']:.2f} "
            f"[{r['joint_or_fuv_ci95'][0]:.2f}, {r['joint_or_fuv_ci95'][1]:.2f}], Lambda* {r['joint_or_lambda']:.2f} "
            f"[{r['joint_or_lambda_ci95'][0]:.2f}, {r['joint_or_lambda_ci95'][1]:.2f}]")
        out["age" if with_age else "base"] = r
    return out


if __name__ == "__main__":
    main()
