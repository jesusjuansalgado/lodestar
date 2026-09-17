import requests, io, numpy as np
from astropy.table import Table

VIZ = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"
adql = """
SELECT MCPM, RAJ2000, DEJ2000, X, IR, OB, ME, "J-H", LXtc, m_MSFR
FROM "J/ApJ/787/107/table3"
WHERE MSFR LIKE 'Carina%' AND (X=1 OR IR=1 OR OB=1)
"""
r = requests.post(VIZ, data={"REQUEST":"doQuery","LANG":"ADQL","FORMAT":"votable","QUERY":adql}, timeout=600)
r.raise_for_status()
t = Table.read(io.BytesIO(r.content), format="votable")
print(t.colnames)
print("N =", len(t))
print("RA  range:", t['RAJ2000'].min(), t['RAJ2000'].max())
print("Dec range:", t['DEJ2000'].min(), t['DEJ2000'].max())
print("X/IR/OB:", t['X'].sum(), t['IR'].sum(), t['OB'].sum())
t.write("kuhn_carina_2790.ecsv", format="ascii.ecsv", overwrite=True)
