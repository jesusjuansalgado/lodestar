"""
Young-star discs against local density: step 6, robustness of the WISE tests.

The WISE strong-disc flag (wise_discs.py) gives density results that change
sign and size with the stratification (disc_density.py), so before any claim
each suspected systematic is tested here.

  blending   AllWISE's beam is ~6 arcsec; a neighbour inside it adds flux of
             another colour and can fake an infrared excess, and neighbours
             are commoner where the density is higher. Each star's Gaia
             neighbours within 10 arcsec and brighter than G + 3 are counted
             in Gaia DR3 (all sources, blended ones included; from GAVO's
             gaia.dr3lite, cached in data/neighbours_{region}.ecsv). The disc rate is compared for
             stars with and without neighbours, and the density tests are
             rerun on isolated stars only.

  background  nebular emission raises the WISE background, so the same disc
             gives a smaller excess in sigma: sensitivity falls where clouds
             are bright, which in Orion are also the dense cores. Two proxies:
             each star's W2 error relative to the median error at its W2
             magnitude (the loss of sensitivity itself), and the DR4 total
             Galactic extinction (gaiadr4.total_galactic_extinction_map_opt,
             HEALPix level 9, looked up from the DR3 source_id; cached in
             data/tge_{region}.ecsv). Tested: whether Lambda* and the
             background correlate within groups, whether the disc rate and
             the Spitzer recovery fall with background, and the density tests
             with a background stratum and on low-background stars only.

    python scripts/disc_robustness.py   -> data/results_disc_robustness.json
"""
import io
import json
import time
import warnings
from pathlib import Path

import numpy as np
import requests
from astropy.io.votable import from_table, parse_single_table, writeto
from astropy.table import Table, join, vstack

from lodestar.paths import DATA, data

import disc_density as dd
import disc_validation as dv

warnings.filterwarnings("ignore")
GAVO = "https://dc.zah.uni-heidelberg.de/tap/sync"
ESA = "https://gea.esac.esa.int/tap-server/tap/sync"
RADIUS_ARCSEC = 10.0
DMAG = 3.0


def log(*a):
    print(*a, flush=True)


def neighbours(reg, s):
    """Gaia DR3 neighbours within RADIUS_ARCSEC and brighter than G + DMAG, per star.

    The pairs come from GAVO's copy of DR3 (gaia.dr3lite, every source): the
    ESA archive refuses upload-plus-spatial joins from anonymous users (503 at
    once) and times out on them otherwise. The cuts are applied here.
    """
    f = Path(data(f"neighbours_{reg}.ecsv"))
    if f.exists():
        return Table.read(f)
    c = dv.sky(s)
    sid = np.asarray(s["dr4_source_id"], np.int64)
    gmag = dict(zip(sid, np.asarray(s["G"], float)))
    pos = dict(zip(sid, zip(c.ra.deg, c.dec.deg)))
    up = Table({"sid": sid, "ra": c.ra.deg, "dec": c.dec.deg})
    adql = (f"SELECT u.sid, g.ra, g.dec, g.phot_g_mean_mag FROM tap_upload.t AS u JOIN gaia.dr3lite AS g "
            f"ON 1 = CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', u.ra, u.dec, {RADIUS_ARCSEC / 3600:.6f}))")
    parts = []
    for i in range(0, len(up), 1000):
        buf = io.BytesIO()
        writeto(from_table(up[i:i + 1000]), buf)
        for k in range(8):
            try:
                r = requests.post(GAVO, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable",
                                              "MAXREC": "1000000", "UPLOAD": "t,param:t", "QUERY": adql},
                                  files={"t": ("t.xml", buf.getvalue())}, timeout=900)
                if r.status_code == 200:
                    parts.append(parse_single_table(io.BytesIO(r.content)).to_table())
                    break
                log(f"   http {r.status_code}, retrying")
            except Exception as e:                  # noqa: BLE001 -- network retry
                log(f"   retry: {str(e)[:80]}")
            time.sleep(20 * (k + 1))
        else:
            raise RuntimeError("GAVO TAP: gave up")
        log(f"   {reg}: {min(i + 1000, len(up))}/{len(up)}")
    pr = vstack(parts)
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    ps = np.asarray(pr["sid"], np.int64)
    me = SkyCoord([pos[x][0] for x in ps] * u.deg, [pos[x][1] for x in ps] * u.deg)
    sep = me.separation(SkyCoord(np.asarray(pr["ra"], float) * u.deg, np.asarray(pr["dec"], float) * u.deg)).arcsec
    g = np.ma.filled(np.ma.asarray(pr["phot_g_mean_mag"]).astype(float), np.inf)
    keep = (sep > 0.5) & (g < np.array([gmag[x] for x in ps]) + DMAG)
    u_, n = np.unique(ps[keep], return_counts=True)
    t = Table({"dr4_source_id": u_, "n_nb": n})
    t.write(f, format="ascii.ecsv", overwrite=True)
    return t


def with_neighbours(reg):
    s = dd.wise_sample(reg)
    nb = neighbours(reg, s)
    s = join(s, nb, keys="dr4_source_id", join_type="left")
    s["n_nb"] = np.ma.filled(np.ma.asarray(s["n_nb"]).astype(int), 0)
    return s


def blend_rates(name, s):
    nb = np.asarray(s["n_nb"]) > 0
    disc = np.asarray(s["disc"], int)
    det = np.asarray(s["det4"], bool)
    r = dict(n=int(len(s)), n_blended=int(nb.sum()),
             disc_rate_isolated=float(disc[~nb].mean()), disc_rate_blended=float(disc[nb].mean()) if nb.any() else None,
             blended_frac_in_overdensities=float(nb[det].mean()) if det.any() else None,
             blended_frac_outside=float(nb[~det].mean()) if (~det).any() else None)
    log(f"   {name}: {nb.sum()} of {len(s)} stars have a neighbour within {RADIUS_ARCSEC:.0f}\" "
        f"(in overdensities {r['blended_frac_in_overdensities']:.3f}, outside "
        f"{(r['blended_frac_outside'] or 0):.3f});  disc rate isolated {r['disc_rate_isolated']:.3f}, "
        f"with neighbour {(r['disc_rate_blended'] or 0):.3f}")
    return r


def tge(reg, dr3):
    """DR4 total Galactic extinction A0 (median) at each star's HEALPix level-9 cell."""
    f = Path(data(f"tge_{reg}.ecsv"))
    hp = np.asarray(dr3, np.int64) // (2 ** 35 * 4 ** 3)          # level 12 -> level 9 (nested)
    if not f.exists():
        ids = np.unique(hp)
        rows = []
        for i in range(0, len(ids), 400):
            q = ("SELECT healpix_id, a0_median FROM gaiadr4.total_galactic_extinction_map_opt "
                 f"WHERE healpix_id IN ({','.join(str(x) for x in ids[i:i + 400])})")
            for k in range(6):
                r = requests.post(ESA, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable",
                                             "QUERY": q}, timeout=600)
                if r.status_code == 200:
                    rows.append(parse_single_table(io.BytesIO(r.content)).to_table())
                    break
                time.sleep(15 * (k + 1))
            else:
                raise RuntimeError("ESA TAP: gave up on the extinction map")
        vstack(rows).write(f, format="ascii.ecsv", overwrite=True)
    m = Table.read(f)
    lut = dict(zip(np.asarray(m["healpix_id"], np.int64), np.ma.filled(np.ma.asarray(m["a0_median"]).astype(float), np.nan)))
    return np.array([lut.get(h, np.nan) for h in hp])


def background(S):
    """Attach the two background proxies to each region's sample."""
    W = {reg: Table.read(data(f"allwise_{reg}.ecsv"))["dr3_source_id", "w2mpro", "w2mpro_error"] for reg in S}
    for reg in S:
        w = Table.read(data(f"wise_discs_{reg}.ecsv"))["dr4_source_id", "dr3_source_id"]
        S[reg] = join(S[reg], w, keys="dr4_source_id", join_type="left")
        S[reg] = join(S[reg], W[reg], keys="dr3_source_id", join_type="left")
    x = np.concatenate([dv.fl(S[r], "w2mpro") for r in S])
    y = np.log10(np.concatenate([dv.fl(S[r], "w2mpro_error") for r in S]))
    edges = np.arange(np.nanmin(x), np.nanmax(x) + 0.25, 0.25)
    cen, med = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (x >= lo) & (x < hi) & np.isfinite(y)
        if k.sum() >= 20:
            cen.append(0.5 * (lo + hi)); med.append(np.median(y[k]))
    for reg in S:
        e = np.log10(dv.fl(S[reg], "w2mpro_error"))
        S[reg]["bg_err"] = e - np.interp(dv.fl(S[reg], "w2mpro"), cen, med)
        S[reg]["a0"] = tge(reg, S[reg]["dr3_source_id"])
    return S


def background_checks(S):
    from scipy.stats import spearmanr
    out = {}
    for reg in ("orion", "scocen"):
        s = S[reg]
        lam, disc = np.asarray(s["lam4"], float), np.asarray(s["disc"], int)
        g = np.asarray(s["group"]).astype(str)
        named = ~np.isin(g, list(dd.ORI_NOT_GROUPS)) if reg == "orion" else np.ones(len(s), bool)
        r = {}
        for px in ("bg_err", "a0"):
            v = np.asarray(s[px], float)
            ok = named & np.isfinite(v)
            # Lambda against background within groups: Spearman of group-demeaned ranks
            rl, rv = np.zeros(ok.sum()), np.zeros(ok.sum())
            gi = g[ok]
            for gg in np.unique(gi):
                k = gi == gg
                rl[k] = lam[ok][k] - lam[ok][k].mean(); rv[k] = v[ok][k] - v[ok][k].mean()
            rho = spearmanr(rl, rv)
            t = np.nanpercentile(v[ok], [33.3, 66.7])
            ter = np.digitize(v, t)
            rates = [float(disc[ok & (ter == i)].mean()) for i in range(3)]
            r[px] = dict(spearman_lambda_within_groups=float(rho.statistic), p=float(rho.pvalue),
                         tercile_edges=[float(x) for x in t], disc_rate_by_tercile=rates)
            log(f"   {reg} {px:7s}: Lambda* vs background within groups, Spearman {rho.statistic:+.3f} "
                f"(p={rho.pvalue:.2g});  disc rate low/mid/high background {rates[0]:.3f} / {rates[1]:.3f} / {rates[2]:.3f}")
        out[reg] = r
    # Spitzer recovery against background, Orion clouds
    s = S["orion"]
    me = dv.ref("J/AJ/144/192/table4", "megeath2012_ysos")
    idx = dv.match(s, me["RAJ2000"], me["DEJ2000"])
    sp = np.zeros(len(s), bool)
    sp[idx[(idx >= 0) & (dv.st(me, "Cl") == "D")]] = True
    v = np.asarray(s["bg_err"], float)
    med = np.nanmedian(v[sp])
    rec = [(int(np.sum(sp & (v <= med) & (np.asarray(s["disc"]) == 1))), int(np.sum(sp & (v <= med)))),
           (int(np.sum(sp & (v > med) & (np.asarray(s["disc"]) == 1))), int(np.sum(sp & (v > med))))]
    log(f"   Spitzer discs recovered by WISE, low background {rec[0][0]}/{rec[0][1]}, high background {rec[1][0]}/{rec[1][1]}")
    out["spitzer_recovery"] = dict(low=rec[0], high=rec[1])
    return out


def main():
    out = dict(radius_arcsec=RADIUS_ARCSEC, dmag=DMAG)
    log("== blending")
    S = {reg: with_neighbours(reg) for reg in ("scocen", "orion")}
    out["blend_rates"] = {reg: blend_rates(reg, s) for reg, s in S.items()}
    iso = {reg: s[np.asarray(s["n_nb"]) == 0] for reg, s in S.items()}
    out["isolated"] = {
        "scocen_groups": dd.test("Sco-Cen, isolated stars, group x colour x G", iso["scocen"],
                                 *dd.strata(iso["scocen"], gbins=dd.GBINS)),
        "orion_groups": dd.test("Orion, isolated stars, named group x colour x G", iso["orion"],
                                *dd.strata(iso["orion"], gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)),
        "orion_cells": dd.test("Orion, isolated stars, sky cell x colour x G", iso["orion"],
                               *dd.strata(iso["orion"], by="cell", gbins=dd.GBINS), by_group=False),
    }
    log("\n== nebular background")
    S = background(iso)
    out["background"] = background_checks(S)
    o = S["orion"]
    for px in ("bg_err", "a0"):
        v = np.asarray(o[px], float)
        ok = np.isfinite(v)
        ter = np.digitize(v, np.nanpercentile(v[ok], [33.3, 66.7])).astype(str)
        lab, keep = dd.strata(o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
        lab = np.char.add(np.char.add(lab, "|bg"), ter)
        keep2 = np.zeros(len(o), bool)
        for L in np.unique(lab[keep & ok]):
            m = keep & ok & (lab == L)
            if m.sum() >= 10 and 0 < o["disc"][m].sum() < m.sum():
                keep2 |= m
        out["background"][f"orion_groups_strat_{px}"] = dd.test(
            f"Orion, isolated, named group x colour x G x {px} tercile", o, lab, keep2)
        low = ok & (v <= np.nanmedian(v[ok]))
        ol = o[low]
        out["background"][f"orion_groups_low_{px}"] = dd.test(
            f"Orion, isolated, {px} below median only, named group x colour x G", ol,
            *dd.strata(ol, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS))
    (DATA / "results_disc_robustness.json").write_text(json.dumps(out, indent=2))
    log(f"\nwrote {DATA / 'results_disc_robustness.json'}")


if __name__ == "__main__":
    main()
