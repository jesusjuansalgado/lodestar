import requests, io
from astropy.table import Table
VIZ = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"

def viz(adql, out, maxrec=200000):
    r = requests.post(VIZ, data={"REQUEST":"doQuery","LANG":"ADQL","FORMAT":"votable",
                                 "MAXREC":str(maxrec),"QUERY":adql}, timeout=1800)
    if r.status_code != 200:
        print("ERROR", r.status_code, r.text[:800]); raise SystemExit(1)
    t = Table.read(io.BytesIO(r.content), format="votable")
    t.write(out, format="ascii.ecsv", overwrite=True)
    print(f"{out}: {len(t)} rows")
    print("   cols:", t.colnames, flush=True)
    return t

viz('SELECT * FROM "J/A+A/677/A59/tablee1"', "scocen_sigma.ecsv")
viz('SELECT * FROM "J/A+A/677/A59/table3"', "scocen_clusters.ecsv")
viz('SELECT * FROM "J/A+A/620/A172/pms"', "orion_zari_pms.ecsv")
