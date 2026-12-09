"""
Gaia DR4 counterparts for the Sco-Cen and Orion samples (and DR3 for Orion).

DR4 (2 December 2026) is served by ARI Heidelberg's TAP mirror, which also
carries `gaiadr4_complements.all_dr_neighbourhood` -- one row per DR4 source
with its DR1/DR2/DR3 counterparts -- so both samples are linked by id, with no
positional crossmatch:

  * Sco-Cen   SigMA GaiaDR3 id -> dr4_source_id -> gaiadr4.gaia_source
  * Orion     Zari+18 DR2 id   -> dr3_source_id, dr4_source_id

all_dr_neighbourhood has no row for many sources whose source_id did not
change between releases, so the join through it alone drops them silently.
Ids left without a row are therefore looked up in gaiadr4.gaia_source under
the same source_id (same_id below; as in taurus_discs.py), and flagged
same_id = True. For Orion the DR3 id of such a star is taken to be the DR2
id as well; orion_dr3 keeps only those that DR3 has under that id.
Sco-Cen: 2044 of the 2086 SigMA ids without a row are found this way;
Orion: 199 of 202 Zari+18 ids, all of them also in DR3 under that id. The
published samples (9 111 and 4 870 stars) predate this; the comparison is
scripts/dr4_same_id_impact.py.

On release day the ESA archive refused anonymous jobs (queue full) and the
VizieR mirrors timed out, so the Orion DR3 astrometry that 11_orion_dr3.py
took from ESA is taken here from GAVO's copy (gaia.dr3lite), by source_id.
The values are the same catalogue.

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
GAVO = "https://dc.zah.uni-heidelberg.de/tap/sync"

DR4_COLS = ("g.source_id AS dr4_source_id, g.l, g.b, g.ra, g.dec, g.parallax, "
            "g.parallax_error, g.pmra, g.pmra_error, g.pmdec, g.pmdec_error, "
            "g.ruwe, g.phot_g_mean_mag, g.bp_rp, g.astrometric_params, "
            "g.unreliable_astrometry, g.tentative_parallax_bias")


def tap(adql, upload=None, tries=20, url=ARI):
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
            r = requests.post(url, data=payload, files=files, timeout=1800)
            if r.status_code == 200:
                return parse_single_table(io.BytesIO(r.content)).to_table()
            print("   http", r.status_code, flush=True)
        except Exception as e:                       # noqa: BLE001 -- network retry
            print("   retry:", e, flush=True)
        time.sleep(min(15 * (i + 1), 120))
    raise RuntimeError(f"TAP {url}: gave up")


def tap_chunked(adql, ids, size=500, cache=None, url=ARI):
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
            part = tap(adql, upload=ids[i:i + size], url=url)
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


def same_id(t, key, ids, cache, also=()):
    """Add the ids that have no neighbourhood row but are in gaiadr4.gaia_source under the same id.

    `key` is the uploaded id's column in `t`; columns in `also` (other release
    ids) are set to the same id. The angular distance and magnitude difference
    of these rows are set to zero, as in taurus_discs.py; `same_id` marks them.
    """
    t["same_id"] = np.zeros(len(t), bool)
    miss = Table({"sid": np.setdiff1d(np.asarray(ids["sid"], np.int64), np.asarray(t[key], np.int64))})
    if not len(miss):
        return t
    t2 = tap_chunked(f"SELECT u.sid AS {key}, {DR4_COLS} FROM tap_upload.ids AS u "
                     "JOIN gaiadr4.gaia_source AS g ON g.source_id = u.sid", miss, cache=cache)
    for c in also:
        t2[c] = np.asarray(t2[key], np.int64)
    for c in set(t.colnames) - set(t2.colnames) - {"same_id"}:
        t2[c] = np.zeros(len(t2))
    t2["same_id"] = np.ones(len(t2), bool)
    print(f"  {len(miss)} ids without a neighbourhood row; {len(t2)} of them in gaiadr4.gaia_source "
          "under the same id", flush=True)
    return vstack([t, t2[t.colnames]])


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
    print(f"  unique DR4 counterparts through the neighbourhood table: {len(t)}", flush=True)
    t = same_id(t, "dr3_source_id", ids, data("gaia_dr4_scocen_same_id"))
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
    print(f"  unique DR4 counterparts through the neighbourhood table: {len(t)}", flush=True)
    t = same_id(t, "dr2_source_id", ids, data("gaia_dr4_orion_same_id"), also=("dr3_source_id",))
    print(f"  unique DR4 counterparts: {len(t)}", flush=True)
    t.write(data("orion_dr4_match.ecsv"), format="ascii.ecsv", overwrite=True)
    orion_dr3(t)


def orion_dr3(t):
    """DR3 astrometry for the same DR3 ids, from GAVO's gaia.dr3lite (joined on source_id).

    dr3lite carries the gaia_source columns used here, with the same values.
    """
    ids = Table({"sid": np.unique(np.asarray(t["dr3_source_id"], np.int64))})
    v = tap_chunked("SELECT g.source_id, g.ra, g.dec, g.parallax, g.parallax_error, g.pmra, "
                    "g.pmra_error, g.pmdec, g.pmdec_error, g.ruwe, g.phot_g_mean_mag "
                    "FROM tap_upload.ids AS u JOIN gaia.dr3lite AS g ON g.source_id = u.sid",
                    ids, size=2000, cache=data("gaia_dr3_orion_chunk"), url=GAVO)
    print(f"  GAVO DR3 rows: {len(v)}", flush=True)
    v.rename_column("source_id", "dr3_source_id")
    m = join(t[["dr2_source_id", "dr3_source_id"]], v, keys="dr3_source_id")
    c = SkyCoord(np.asarray(m["ra"], float) * u.deg, np.asarray(m["dec"], float) * u.deg)
    m["l"] = c.galactic.l.deg; m["b"] = c.galactic.b.deg
    m.rename_column("dr3_source_id", "source_id")
    print(f"  DR3 counterparts with astrometry: {len(m)}", flush=True)
    m.write(data("orion_dr3_match.ecsv"), format="ascii.ecsv", overwrite=True)


if __name__ == "__main__":
    import sys
    for step in sys.argv[1:] or ["scocen", "orion"]:
        {"scocen": scocen, "orion": orion}[step]()
