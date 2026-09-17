import requests, time, io, sys, re
from astropy.table import Table
BASE="https://gea.esac.esa.int/tap-server/tap/async"
adql="""SELECT source_id, ra, dec, parallax, parallax_error, pmra, pmra_error,
pmdec, pmdec_error, pmra_pmdec_corr, ruwe, astrometric_params_solved,
phot_g_mean_mag, bp_rp, radial_velocity, radial_velocity_error
FROM gaiadr3.gaia_source
WHERE ra BETWEEN 160.60 AND 162.18 AND dec BETWEEN -60.22 AND -59.27"""
s=requests.Session()
r=s.post(BASE, data={"REQUEST":"doQuery","LANG":"ADQL","FORMAT":"csv","PHASE":"RUN","QUERY":adql}, timeout=120)
r.raise_for_status()
job=r.url.rstrip('/')
print("job:", job, flush=True)
t0=time.time()
while True:
    ph=s.get(job+"/phase", timeout=60).text.strip()
    print(f"  [{time.time()-t0:6.0f}s] {ph}", flush=True)
    if ph in ("COMPLETED","ERROR","ABORTED"): break
    time.sleep(15)
if ph!="COMPLETED":
    print(s.get(job, timeout=60).text[:2000]); sys.exit(1)
res=s.get(job+"/results/result", timeout=1800)
open("gaia_dr3_carina_field.csv","wb").write(res.content)
t=Table.read(io.BytesIO(res.content), format="csv")
print("N Gaia =", len(t), flush=True)
t.write("gaia_dr3_carina_field.ecsv", format="ascii.ecsv", overwrite=True)
print("done")
