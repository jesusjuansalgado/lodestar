"""Pin down the cluster apertures Buckner et al. used, from their Table 2 totals."""
import numpy as np
from astropy.table import Table

t = Table.read("kuhn_carina_2790.ecsv")
ra, de = np.asarray(t['RAJ2000'], float), np.asarray(t['DEJ2000'], float)

# Buckner Table 2: N_above_threshold and percentage -> implied total inside aperture
targets = {  # name: (ra, dec, MWSC r1, MWSC r2, implied total)
 'Tr14':      (160.980, -59.555, 0.070, 0.130, 470/0.852),
 'Tr15':      (161.163, -59.360, 0.100, 0.160,  75/0.291),
 'Tr16':      (161.310, -59.720, 0.070, 0.110, 212/0.734),
 'Bochum 11': (161.812, -60.083, 0.125, 0.195,  10/0.058),
 'TC':        (161.475, -59.949, None,  None,   25/0.833),
}

def nin(c_ra, c_de, rdeg):
    d = np.hypot((ra - c_ra)*np.cos(np.radians(de)), de - c_de)
    return int((d <= rdeg).sum())

print(f"{'cluster':10s} {'implied N':>9s}  {'N(r1)':>6s} {'N(r2)':>6s}   best-fit radius")
for k,(cr,cd,r1,r2,tot) in targets.items():
    n1 = nin(cr,cd,r1) if r1 else -1
    n2 = nin(cr,cd,r2) if r2 else -1
    grid = np.linspace(0.005, 0.30, 600)
    counts = np.array([nin(cr,cd,r) for r in grid])
    best = grid[np.argmin(np.abs(counts - tot))]
    print(f"{k:10s} {tot:9.0f}  {n1:6d} {n2:6d}   {best:.3f} deg -> N={nin(cr,cd,best)}")
