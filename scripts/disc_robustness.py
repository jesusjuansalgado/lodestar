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
    (DATA / "results_disc_robustness.json").write_text(json.dumps(out, indent=2))
    log(f"\nwrote {DATA / 'results_disc_robustness.json'}")


if __name__ == "__main__":
    main()
