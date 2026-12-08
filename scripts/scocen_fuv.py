"""
Far-UV history of Upper Sco, and its test against the discs, fixed before the disc data are looked at.

Orion (disc_inv_fuv_history.py): the FUV dose to the group's age goes with MORE discs (1.29 [0.96, 1.75] per
sd); no threshold between 10 and 300 G0 goes with fewer. Upper Sco's FUV was never computed (Table 1 of the
paper shows "--"). This reconstructs it as in Orion, with the Upper Sco disc census.

Sources (all optically thin, blackbody FUV fraction 912-2070 A, as in disc_fuv_full.py):
  catalogue   Hohle et al. (2010, AN 331, 349; VizieR J/AN/331/349): O and B stars with new Hipparcos parallaxes,
              Teff from the spectral type and Lbol; those in the Sco-Cen volume (RA 200-270, Dec -45..-5 deg,
              parallax 4.5-11 mas).
  added       the bright hot stars of the region that Hohle et al. do not list: tau Sco (HIP 81266), zeta Oph
              (HIP 81377) and rho Oph (HIP 80473). Their spectral types, V and B-V from the Hipparcos catalogue
              (ESA 1997, I/239), parallaxes from van Leeuwen (2007, I/311); Teff = the median Teff that Hohle et
              al. give to the same class (O9.5: 30 750 K; B0: 27 500 K; B2: 21 150 K); E(B-V) from intrinsic
              colours of -0.30 (O9.5-B0) and -0.24 (B2); A_V = 3.1 E(B-V); BC_V = 27.66 - 6.84 log Teff (Martins et
              al. 2005). Approximate (about 0.15 dex in L).
  motions     Hipparcos proper motions (I/311); radial velocities from the mean motion of the nearest SigMA
              group, as for the stars (zeta Oph is a runaway, so its past positions are the least certain).
  not added   Antares (M1 Ib): a red supergiant today. Its hot progenitor was a strong FUV source until roughly
              1 Myr ago; a SENSITIVITY run adds it as a 15 Msun main-sequence star (Teff 28 000 K, log L 4.5, rough)
              until 1 Myr ago. The supernova progenitors of Upper Sco are not modelled.
History      G0(t) at each Upper Sco star of the Luhman & Esplin sample along straight 3D tracks (scocen_exposure.py
             motions for the stars), 1/r^2 averaged over 20 draws of both distances from their errors (floor
             0.05 pc), to the star's group age (Ratzenboeck et al. 2023b, BHAC15): present G0, dose (G0 Myr),
             peak G0, time above 10 and 100 G0.

Disc test, fixed in advance (Luhman & Esplin discs, strata SigMA group x colour, odds per sd):
  PRIMARY     log10 FUV dose to the group's age. Readings: interval below 1, a radiative signature (more
              irradiated stars lost their discs); containing 1, none; above 1, more discs with dose (as in Orion).
  SECONDARY   (a) present-day G0; (b) peak G0; (c) dose beside Lambda*; (d) ever above 10, 30, 100 G0 (where at
              least 10 stars are above); (e) the Antares sensitivity.

    python scripts/scocen_fuv.py sources   -> data/results_scocen_fuv_sources.json (no disc data)
    python scripts/scocen_fuv.py test      -> data/fuv_upper_sco.ecsv, data/results_scocen_fuv.json
"""
import io
import json
import sys
import warnings

import astropy.units as u
import numpy as np
import requests
from astropy.coordinates import SkyCoord
from astropy.io.votable import parse_single_table
from astropy.table import Table, vstack
from pathlib import Path

from lodestar.paths import DATA, data

import disc_checks as dc
import disc_density as dd
import disc_fuv_full as dff
import disc_validation as dv
import scocen_exposure as se

warnings.filterwarnings("ignore")
ADDED = {81266: "tau Sco", 81377: "zeta Oph", 80473: "rho Oph"}
TEFF_CLASS = {"O9.5": 30750.0, "B0": 27500.0, "B2": 21150.0}
BV0 = {"O9.5": -0.30, "B0": -0.30, "B2": -0.24}
ANTARES = dict(name="Antares progenitor", ra=247.3519, dec=-26.4320, teff=28000.0, logL=4.5, until_myr=1.0)
N_DEPTH, DT, FLOOR = 20, 0.5, 0.05


def log(*a):
    print(*a, flush=True)


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c], float), np.nan) if c in t.colnames else np.full(len(t), np.nan)


def hip_main(hips):
    f = Path(data("ref_hip_main_added.ecsv"))
    if not f.exists():
        r = requests.get(dv.VIZ, params={"-source": "I/239/hip_main", "-out": "HIP,Vmag,B-V,SpType", "HIP": ",".join(map(str, hips))}, timeout=300)
        r.raise_for_status()
        parse_single_table(io.BytesIO(r.content)).to_table().write(f, format="ascii.ecsv", overwrite=True)
    return Table.read(f)


def sources(antares=False):
    tabs = [Table.read(data(f"ref_hohle2010_{n}.ecsv")) for n in ("single", "mult1")]
    for t in tabs:
        t.keep_columns(["HIP", "plx", "SpType", "Teff", "Lbol", "_RA", "_DE"])
    h = vstack(tabs)
    h = h[np.isfinite(fl(h, "Lbol")) & np.isfinite(fl(h, "Teff"))]
    h = h[np.unique(np.asarray(h["HIP"]), return_index=True)[1]]
    ra, de, plx = fl(h, "_RA"), fl(h, "_DE"), fl(h, "plx")
    h = h[(ra > 200) & (ra < 270) & (de > -45) & (de < -5) & (plx > 4.5) & (plx < 11)]
    src = Table({"name": [f"HIP {x}" for x in h["HIP"]], "hip": np.asarray(h["HIP"], int), "ra": fl(h, "_RA"), "dec": fl(h, "_DE"),
                 "teff": fl(h, "Teff"), "L": fl(h, "Lbol"), "origin": np.full(len(h), "Hohle et al. 2010")})
    hip2 = Table.read(data("ref_hip2_scocen.ecsv"))
    hm = hip_main(list(ADDED))
    for hip, name in ADDED.items():
        r = hm[np.asarray(hm["HIP"]) == hip][0]
        sp = str(r["SpType"]).strip()
        cls = "O9.5" if sp.startswith("O9.5") else ("B0" if sp.startswith("B0") else "B2")
        T = TEFF_CLASS[cls]
        k = np.asarray(hip2["HIP"]) == hip
        p = float(hip2["Plx"][k][0])
        av = 3.1 * (float(r["B-V"]) - BV0[cls])
        mbol = float(r["Vmag"]) - 5 * np.log10(1000 / p / 10) - av + (27.66 - 6.84 * np.log10(T))
        src.add_row(dict(name=f"{name} ({sp})", hip=hip, ra=float(hip2["RArad"][k][0]), dec=float(hip2["DErad"][k][0]), teff=T,
                         L=10 ** ((4.74 - mbol) / 2.5),
                         origin="added: Hipparcos photometry, Hohle et al. Teff scale"))
    if antares:
        src.add_row(dict(name=ANTARES["name"], hip=80763, ra=ANTARES["ra"], dec=ANTARES["dec"], teff=ANTARES["teff"],
                         L=10 ** ANTARES["logL"], origin="sensitivity: hot until 1 Myr ago"))
    # astrometry from the new Hipparcos reduction
    pos = {int(x): i for i, x in enumerate(np.asarray(hip2["HIP"]))}
    ii = np.array([pos.get(int(x), -1) for x in src["hip"]])
    src["plx"] = np.where(ii >= 0, fl(hip2, "Plx")[np.clip(ii, 0, None)], np.nan)
    src["e_plx"] = np.where(ii >= 0, fl(hip2, "e_Plx")[np.clip(ii, 0, None)], np.nan)
    src["pmra"] = np.where(ii >= 0, fl(hip2, "pmRA")[np.clip(ii, 0, None)], np.nan)
    src["pmdec"] = np.where(ii >= 0, fl(hip2, "pmDE")[np.clip(ii, 0, None)], np.nan)
    src["Lfuv"] = src["L"] * dff.LSUN * dff.bb_fraction(np.asarray(src["teff"], float), 91.2, 207.0)
    return src[np.isfinite(src["plx"]) & np.isfinite(src["pmra"])]


def kinematics(ra, dec, plx, pmra, pmdec):
    c = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, distance=(1000 / plx) * u.pc, pm_ra_cosdec=pmra * u.mas / u.yr,
                 pm_dec=pmdec * u.mas / u.yr, radial_velocity=np.zeros(len(ra)) * u.km / u.s, frame="icrs").galactic
    X = np.column_stack([c.cartesian.x.to(u.pc).value, c.cartesian.y.to(u.pc).value, c.cartesian.z.to(u.pc).value])
    vt = np.column_stack([c.velocity.d_x.to(u.km / u.s).value, c.velocity.d_y.to(u.km / u.s).value, c.velocity.d_z.to(u.km / u.s).value])
    return X, vt, X / np.linalg.norm(X, axis=1)[:, None]


def setup(antares=False):
    """Sco-Cen stars (scocen_exposure.py motions) and the FUV sources, with model radial velocities."""
    t = se.load()
    ages = se.group_ages()
    X, vt, n = se.tangential(t)
    Vg, s1 = se.group_motion(t, X, vt, n)
    V = se.velocities(t, X, vt, n, Vg, s1)
    g = np.asarray(t["group"]).astype(str)
    src = sources(antares)
    Xs, vts, ns = kinematics(np.asarray(src["ra"], float), np.asarray(src["dec"], float), np.asarray(src["plx"], float),
                             np.asarray(src["pmra"], float), np.asarray(src["pmdec"], float))
    cen = {gg: np.median(X[g == gg], 0) for gg in np.unique(g)}
    names = list(cen)
    C = np.array([cen[x] for x in names])
    near = [names[int(np.argmin(np.linalg.norm(C - p, axis=1)))] for p in Xs]
    Vs = vts + np.array([ns[i] @ Vg[near[i]] for i in range(len(src))])[:, None] * ns
    src["nearest_group"] = near
    return t, ages, X, V, g, src, Xs, Vs


def histories(t, ages, X, V, g, src, Xs, Vs, idx, rng):
    """G0(t) at the stars idx, averaged over distance draws; present, dose to the group age, peak, time above."""
    d = np.linalg.norm(X[idx], axis=1)
    sd = d ** 2 * fl(t, "parallax_error")[idx] / 1000
    ds = 1000 / np.asarray(src["plx"], float)
    sds = ds ** 2 * np.asarray(src["e_plx"], float) / 1000
    us = Xs / ds[:, None]
    ui = X[idx] / d[:, None]
    T = np.array([ages.get(x, np.nan) for x in g[idx]])
    times = np.arange(0.0, np.nanmax(T) + DT / 2, DT)
    until = np.array([ANTARES["until_myr"] if str(nm) == ANTARES["name"] else 0.0 for nm in src["name"]])
    Lf = np.asarray(src["Lfuv"], float)
    dd_i = d[None, :, None] + sd[None, :, None] * rng.standard_normal((N_DEPTH, len(idx), 1))   # (k, n, 1)
    dd_s = ds[None, None, :] + sds[None, None, :] * rng.standard_normal((N_DEPTH, 1, len(src)))  # (k, 1, m)
    G = np.zeros((len(times), len(idx)))
    for it, tt in enumerate(times):
        Pi = dd_i[..., None] * ui[None, :, None, :] - (V[idx] * se.KMS * tt)[None, :, None, :]          # (k, n, 1, 3)
        Ps = dd_s[..., None] * us[None, None, :, :] - (Vs * se.KMS * tt)[None, None, :, :]              # (k, 1, m, 3)
        r2 = np.maximum(np.sum((Pi - Ps) ** 2, axis=-1), FLOOR ** 2) * dff.PC ** 2                     # (k, n, m)
        on = (tt >= until)[None, None, :] if until.any() else np.ones((1, 1, len(src)), bool)
        flux = np.where(on, Lf[None, None, :] / (4 * np.pi * r2), 0.0).sum(-1)                         # (k, n)
        G[it] = flux.mean(0) / dff.G0
    mask = times[:, None] <= T[None, :] + 1e-9
    dose = np.array([np.trapezoid(G[mask[:, i], i], times[mask[:, i]]) if mask[:, i].sum() > 1 else np.nan for i in range(len(idx))])
    peak = np.array([G[mask[:, i], i].max() for i in range(len(idx))])
    above = {thr: np.array([DT * np.sum(G[mask[:, i], i] > thr) for i in range(len(idx))]) for thr in (10, 100)}
    return dict(present=G[0], dose=dose, peak=peak, t10=above[10], t100=above[100])


def summary_sources(src):
    sel = np.argsort(-np.asarray(src["Lfuv"], float))
    return [dict(name=str(src["name"][i]), teff=float(src["teff"][i]), logL=float(np.log10(src["L"][i])), d_pc=float(1000 / src["plx"][i]),
                 share_of_Lfuv=float(src["Lfuv"][i] / np.sum(src["Lfuv"])), origin=str(src["origin"][i])) for i in sel[:12]]


def sources_stage():
    t, ages, X, V, g, src, Xs, Vs = setup()
    s = dd.sample()
    pos = {int(x): i for i, x in enumerate(np.asarray(t["dr4_source_id"], np.int64))}
    idx = np.array([pos.get(int(x), -1) for x in np.asarray(s["dr4_source_id"], np.int64)])
    idx = idx[idx >= 0]
    h = histories(t, ages, X, V, g, src, Xs, Vs, idx, np.random.default_rng(71))
    out = {"n_sources": len(src), "sources_top": summary_sources(src), "n_stars": int(len(idx)),
           "percentiles": {k: [float(x) for x in np.nanpercentile(h[k], [5, 50, 95])] for k in ("present", "dose", "peak")},
           "frac_ever_above": {str(thr): float(np.mean(h["peak"] > thr)) for thr in (10, 30, 100, 300, 1000)}}
    log(f"== Upper Sco FUV sources: {len(src)} (top by FUV output):")
    for r in out["sources_top"][:8]:
        log(f"   {r['name']:28s} Teff {r['teff']:7.0f} K, log L {r['logL']:.2f}, {r['d_pc']:.0f} pc, {100 * r['share_of_Lfuv']:.0f}% of L_FUV ({r['origin']})")
    log(f"   G0 at the {len(idx)} Upper Sco census stars (5/50/95%): present {np.round(out['percentiles']['present'], 1)}, "
        f"dose (G0 Myr) {np.round(out['percentiles']['dose'], 1)}, peak {np.round(out['percentiles']['peak'], 1)}; "
        f"fraction ever above 10 / 100 / 1000 G0: {out['frac_ever_above']['10']:.2f} / {out['frac_ever_above']['100']:.2f} / {out['frac_ever_above']['1000']:.3f}")
    (DATA / "results_scocen_fuv_sources.json").write_text(json.dumps(out, indent=1))


def odds(y, v, lab, keep, lam=None):
    ok = keep & np.isfinite(v) & (np.isfinite(lam) if lam is not None else True)
    kk = dc.df.informative(lab, y, ok)
    z = (v[kk] - v[kk].mean()) / v[kk].std()
    b, e = dc.df.logit_terms(y[kk].astype(float), [z], lab[kk])
    r = dict(n=int(kk.sum()), n_disc=int(y[kk].sum()), odds=float(np.exp(b[0])), ci=[float(np.exp(b[0] - 1.96 * e[0])), float(np.exp(b[0] + 1.96 * e[0]))])
    if lam is not None:
        zl = (lam[kk] - lam[kk].mean()) / lam[kk].std()
        b2, e2 = dc.df.logit_terms(y[kk].astype(float), [zl, z], lab[kk])
        r["beside_lambda"] = dict(fuv=float(np.exp(b2[1])), fuv_ci=[float(np.exp(b2[1] - 1.96 * e2[1])), float(np.exp(b2[1] + 1.96 * e2[1]))],
                                  lambda_=float(np.exp(b2[0])))
    return r


def test():
    s = dd.sample()
    lab, keep = dd.strata(s)
    y = np.asarray(s["disc"], int)
    lam = fl(s, "lam4")
    out = {}
    for variant, antares in (("main", False), ("with the Antares progenitor", True)):
        t, ages, X, V, g, src, Xs, Vs = setup(antares)
        pos = {int(x): i for i, x in enumerate(np.asarray(t["dr4_source_id"], np.int64))}
        ii = np.array([pos.get(int(x), -1) for x in np.asarray(s["dr4_source_id"], np.int64)])
        h = histories(t, ages, X, V, g, src, Xs, Vs, np.clip(ii, 0, None), np.random.default_rng(71))
        col = {k: np.where(ii >= 0, v, np.nan) for k, v in h.items()}
        r = {"dose": odds(y, np.log10(col["dose"] + 1e-3), lab, keep, lam), "present": odds(y, np.log10(col["present"] + 1e-3), lab, keep),
             "peak": odds(y, np.log10(col["peak"] + 1e-3), lab, keep), "thresholds": {}}
        for thr in (10, 30, 100):
            v = (col["peak"] > thr).astype(float)
            v[~np.isfinite(col["peak"])] = np.nan
            kk = dc.df.informative(lab, y, keep & np.isfinite(v))
            if 10 <= np.nansum(v[kk]) <= kk.sum() - 10:
                b, e = dc.df.logit_terms(y[kk].astype(float), [v[kk]], lab[kk])
                r["thresholds"][str(thr)] = dict(n_above=int(np.nansum(v[kk])), odds=float(np.exp(b[0])),
                                                 ci=[float(np.exp(b[0] - 1.96 * e[0])), float(np.exp(b[0] + 1.96 * e[0]))])
        out[variant] = r
        if variant == "main":
            Table({"dr4_source_id": s["dr4_source_id"], "g0_now": col["present"], "fuv_dose": col["dose"], "g0_peak": col["peak"]}).write(
                data("fuv_upper_sco.ecsv"), format="ascii.ecsv", overwrite=True)
        f = lambda d: f"{d['odds']:.2f} [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}]"
        log(f"\n== Upper Sco, Luhman & Esplin ({r['dose']['n']} stars, {r['dose']['n_disc']} discs), {variant}")
        log(f"   FUV dose to the group age {f(r['dose'])} (beside Lambda* {r['dose']['beside_lambda']['fuv']:.2f}, Lambda* {r['dose']['beside_lambda']['lambda_']:.2f}); "
            f"present G0 {f(r['present'])}; peak {f(r['peak'])}")
        log("   ever above: " + "; ".join(f"{k} G0 {f(v)} (n {v['n_above']})" for k, v in r["thresholds"].items()))
    p = out["main"]["dose"]
    out["primary_reading"] = "radiative signature" if p["ci"][1] < 1 else ("more discs with dose" if p["ci"][0] > 1 else "no association")
    log(f"\n-> PRIMARY: FUV dose {p['odds']:.2f} [{p['ci'][0]:.2f}, {p['ci'][1]:.2f}]: {out['primary_reading']} (Orion 1.29 [0.96, 1.75])")
    (DATA / "results_scocen_fuv.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"sources": sources_stage, "test": test}[sys.argv[1] if len(sys.argv) > 1 else "sources"]()
