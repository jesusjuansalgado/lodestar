"""
Gaia DR4 counterparts for the Sco-Cen and Orion samples (and DR3 for Orion).

DR4 (2 December 2026) is served by ARI Heidelberg's TAP mirror, which also
carries `gaiadr4_complements.all_dr_neighbourhood` -- one row per DR4 source
with its DR1/DR2/DR3 counterparts -- so both samples are linked by id, with no
positional crossmatch:

  * Sco-Cen   SigMA GaiaDR3 id -> dr4_source_id -> gaiadr4.gaia_source
  * Orion     Zari+18 DR2 id   -> dr3_source_id, dr4_source_id

On release day the ESA archive refused anonymous jobs (queue full), so the
Orion DR3 astrometry that 11_orion_dr3.py took from ESA is taken here from the
VizieR copy of Gaia DR3 (I/355/gaiadr3) with one box query, joined on
source_id. The values are the same catalogue.

Inputs (from 10_fetch_regions.py):  data/scocen_sigma.ecsv, data/orion_zari_pms.ecsv
Outputs: data/scocen_dr4_match.ecsv, data/orion_dr4_match.ecsv, data/orion_dr3_match.ecsv

    python scripts/fetch/12_fetch_dr4.py
"""
import io
import time
from pathlib import Path

import numpy as np
import requests
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.io.votable import from_table, parse_single_table, writeto
from astropy.table import Table, join, vstack

from lodestar.paths import data

ARI = "https://gaia.ari.uni-heidelberg.de/tap/sync"
VIZ = "https://vizier.cfa.harvard.edu/viz-bin/votable"

DR4_COLS = ("g.source_id AS dr4_source_id, g.l, g.b, g.ra, g.dec, g.parallax, "
            "g.parallax_error, g.pmra, g.pmra_error, g.pmdec, g.pmdec_error, "
            "g.ruwe, g.phot_g_mean_mag, g.bp_rp, g.astrometric_params, "
            "g.unreliable_astrometry, g.tentative_parallax_bias")


def tap(adql, upload=None, tries=20):
    for i in range(tries):
        try:
            payload = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable",
                       "QUERY": adql, "MAXREC": "2000000"}
            files = None
            if upload is not None:
                buf = io.BytesIO()
                writeto(from_table(upload), buf)
                payload["UPLOAD"] = "ids,param:ids"
                files = {"ids": ("ids.xml", buf.getvalue())}
            r = requests.post(ARI, data=payload, files=files, timeout=1800)
            if r.status_code == 200:
                return parse_single_table(io.BytesIO(r.content)).to_table()
            print("   http", r.status_code, flush=True)
        except Exception as e:                       # noqa: BLE001 -- network retry
            print("   retry:", e, flush=True)
        time.sleep(min(15 * (i + 1), 120))
    raise RuntimeError("ARI TAP: gave up")


def tap_chunked(adql, ids, size=500, cache=None):
    """The same upload query in chunks: short requests survive a busy server.

    With `cache` (a file prefix), finished chunks are kept on disk, so a rerun
    after the server gives up resumes where it stopped.
    """
    from pathlib import Path
    parts = []
    for i in range(0, len(ids), size):
        f = Path(f"{cache}_{i:06d}_{size}.ecsv") if cache else None
        if f is not None and f.exists():
            parts.append(Table.read(f))
        else:
            part = tap(adql, upload=ids[i:i + size])
            if f is not None:
                part.write(f, format="ascii.ecsv", overwrite=True)
            parts.append(part)
        print(f"   {min(i + size, len(ids))}/{len(ids)}", flush=True)
    return vstack(parts)


def best(t, key, rank):
    """One row per `key`: the smallest `rank`."""
    t = t[np.argsort(np.asarray(rank, float))]
    _, keep = np.unique(np.asarray(t[key]), return_index=True)
    return t[np.sort(keep)]


def scocen():
    s = Table.read(data("scocen_sigma.ecsv"))
    ids = Table({"sid": np.asarray(s["GaiaDR3"], np.int64)})
    t = tap_chunked("SELECT n.dr3_source_id, n.dr3_angular_distance, n.dr3_magnitude_difference, "
            f"{DR4_COLS} FROM tap_upload.ids AS u "
            "JOIN gaiadr4_complements.all_dr_neighbourhood AS n ON n.dr3_source_id = u.sid "
            "JOIN gaiadr4.gaia_source AS g ON g.source_id = n.dr4_source_id", ids,
            cache=data("gaia_dr4_scocen_chunk"))
    print(f"Sco-Cen: {len(s)} SigMA stars, {len(t)} DR3->DR4 rows", flush=True)
    t = best(t, "dr3_source_id", np.hypot(np.asarray(t["dr3_angular_distance"], float) / 100,
                                          np.nan_to_num(np.asarray(t["dr3_magnitude_difference"], float), nan=9)))
    print(f"  unique DR4 counterparts: {len(t)}", flush=True)
    t.write(data("scocen_dr4_match.ecsv"), format="ascii.ecsv", overwrite=True)


def orion_subset():
    """The 11_orion_dr3.py selection on the Zari+18 DR2 values."""
    o = Table.read(data("orion_zari_pms.ecsv"))
    l = np.asarray(o["GLON"], float); b = np.asarray(o["GLAT"], float)
    plx = np.asarray(o["Plx"], float); ep = np.asarray(o["e_Plx"], float)
    d = 1000 / plx
    m = (plx / ep > 20) & (l > 190) & (l < 220) & (b > -30) & (b < 0) & (d > 250) & (d < 550)
    return o[m]


def orion():
    sub = orion_subset()
    if Path(data("orion_dr4_match.ecsv")).exists():
        t = Table.read(data("orion_dr4_match.ecsv"))
        print(f"Orion: reusing {len(t)} DR4 counterparts", flush=True)
        return orion_dr3(t)
    print(f"Orion: {len(sub)} Zari+18 stars in the region", flush=True)
    ids = Table({"sid": np.asarray(sub["Source"], np.int64)})
    t = tap_chunked("SELECT n.dr2_source_id, n.dr2_angular_distance, n.dr2_magnitude_difference, "
            "n.dr3_source_id, n.dr3_angular_distance, "
            f"{DR4_COLS} FROM tap_upload.ids AS u "
            "JOIN gaiadr4_complements.all_dr_neighbourhood AS n ON n.dr2_source_id = u.sid "
            "JOIN gaiadr4.gaia_source AS g ON g.source_id = n.dr4_source_id", ids,
            cache=data("gaia_dr4_orion_chunk"))
    print(f"  DR2->DR4 rows: {len(t)}", flush=True)
    t = best(t, "dr2_source_id", np.hypot(np.asarray(t["dr2_angular_distance"], float) / 100,
                                          np.nan_to_num(np.asarray(t["dr2_magnitude_difference"], float), nan=9)))
    print(f"  unique DR4 counterparts: {len(t)}", flush=True)
    t.write(data("orion_dr4_match.ecsv"), format="ascii.ecsv", overwrite=True)
    orion_dr3(t)


def orion_dr3(t):

    # DR3 astrometry for the same DR3 ids, from VizieR I/355: 4-degree ICRS
    # tiles that contain target stars, parallax-limited, joined on source_id.
    # A single box over the whole region times out; tiles are cached.
    ra, de = np.asarray(t["ra"], float), np.asarray(t["dec"], float)
    T = 4.0
    tiles = sorted(set(zip(np.floor(de / T).astype(int),
                           np.floor(ra * np.cos(np.radians(de)) / T).astype(int))))
    parts = []
    for n, (jd, jr) in enumerate(tiles):
        f = Path(data(f"gaia_dr3_orion_tile_{jd:+03d}_{jr:+03d}.ecsv"))
        if f.exists():
            parts.append(Table.read(f)); continue
        dc = (jd + 0.5) * T
        rc = (jr + 0.5) * T / np.cos(np.radians(dc))
        w = T / np.cos(np.radians(min(abs(dc) + T / 2, 80))) + 0.2
        for attempt in range(8):
            try:
                r = requests.get(VIZ, params={
                    "-source": "I/355/gaiadr3", "-out.max": "unlimited",
                    "-out": "Source,RA_ICRS,DE_ICRS,Plx,e_Plx,pmRA,e_pmRA,pmDE,e_pmDE,RUWE,Gmag,BP-RP",
                    "-c": f"{rc % 360:.4f} {dc:+.4f}", "-c.bd": f"{w:.3f}x{T + 0.2:.3f}",
                    "Plx": "1.5..4.5", "RPlx": ">10"}, timeout=900)
                r.raise_for_status()
                part = parse_single_table(io.BytesIO(r.content)).to_table()
                break
            except Exception as e:                   # noqa: BLE001 -- network retry
                print(f"   tile retry: {e}", flush=True)
                time.sleep(20 * (attempt + 1))
        else:
            raise RuntimeError("VizieR: gave up on a tile")
        part.write(f, format="ascii.ecsv", overwrite=True)
        parts.append(part)
        print(f"   tile {n + 1}/{len(tiles)}: {len(part)} rows", flush=True)
    v = vstack(parts)
    _, keep = np.unique(np.asarray(v["Source"], np.int64), return_index=True)
    v = v[keep]
    print(f"  VizieR DR3 box: {len(v)} rows", flush=True)
    v.rename_column("Source", "dr3_source_id")
    m = join(t[["dr2_source_id", "dr3_source_id"]], v, keys="dr3_source_id")
    c = SkyCoord(np.asarray(m["RA_ICRS"], float) * u.deg, np.asarray(m["DE_ICRS"], float) * u.deg)
    m["l"] = c.galactic.l.deg; m["b"] = c.galactic.b.deg
    for a, z in [("Plx", "parallax"), ("e_Plx", "parallax_error"), ("pmRA", "pmra"),
                 ("e_pmRA", "pmra_error"), ("pmDE", "pmdec"), ("e_pmDE", "pmdec_error"),
                 ("RUWE", "ruwe"), ("Gmag", "phot_g_mean_mag")]:
        m.rename_column(a, z)
    m.rename_column("dr3_source_id", "source_id")
    print(f"  DR3 counterparts with astrometry: {len(m)}", flush=True)
    m.write(data("orion_dr3_match.ecsv"), format="ascii.ecsv", overwrite=True)


if __name__ == "__main__":
    import sys
    for step in sys.argv[1:] or ["scocen", "orion"]:
        {"scocen": scocen, "orion": orion}[step]()
