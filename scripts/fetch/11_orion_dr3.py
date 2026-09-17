"""Upgrade the Zari+2018 Orion sample from Gaia DR2 to DR3 astrometry."""
import requests, io, numpy as np, time
from astropy.table import Table, vstack
from astropy.io.votable import parse_single_table

GAIA = 'https://gea.esac.esa.int/tap-server/tap/sync'
o = Table.read('orion_zari_pms.ecsv')
l = np.asarray(o['GLON'], float); b = np.asarray(o['GLAT'], float)
plx = np.asarray(o['Plx'], float); ep = np.asarray(o['e_Plx'], float)
d = 1000/plx
m = (plx/ep > 20) & (l > 190) & (l < 220) & (b > -30) & (b < 0) & (d > 250) & (d < 550)
sub = o[m]
print(f"Orion region in Zari+2018 (DR2): {len(sub)} stars", flush=True)

ids = [int(x) for x in sub['Source']]
rows = []
CH = 400
for i in range(0, len(ids), CH):
    chunk = ids[i:i+CH]
    q = ("SELECT n.dr2_source_id, n.angular_distance, n.magnitude_difference, "
         "g.source_id, g.l, g.b, g.parallax, g.parallax_error, g.pmra, g.pmra_error, "
         "g.pmdec, g.pmdec_error, g.ruwe, g.phot_g_mean_mag, g.bp_rp "
         "FROM gaiadr3.dr2_neighbourhood AS n "
         "JOIN gaiadr3.gaia_source AS g ON g.source_id = n.dr3_source_id "
         f"WHERE n.dr2_source_id IN ({','.join(map(str, chunk))})")
    for attempt in range(3):
        try:
            r = requests.post(GAIA, data={'REQUEST':'doQuery','LANG':'ADQL',
                                          'FORMAT':'votable','QUERY':q}, timeout=600)
            r.raise_for_status()
            rows.append(parse_single_table(io.BytesIO(r.content)).to_table())
            break
        except Exception as e:
            print("   retry", e, flush=True); time.sleep(5)
    print(f"  {i+len(chunk)}/{len(ids)}", flush=True)

t = vstack(rows)
print("raw match rows:", len(t), flush=True)
# best counterpart per DR2 id: closest, then smallest magnitude difference
t['rank'] = np.hypot(np.asarray(t['angular_distance'], float)/100.0,
                     np.asarray(t['magnitude_difference'], float))
t.sort('rank')
_, keep = np.unique(np.asarray(t['dr2_source_id']), return_index=True)
t = t[keep]
print("unique DR3 counterparts:", len(t), flush=True)
t.write("orion_dr3_match.ecsv", format="ascii.ecsv", overwrite=True)
sub.write("orion_zari_sub.ecsv", format="ascii.ecsv", overwrite=True)
