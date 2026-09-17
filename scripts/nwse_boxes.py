"""NW = box enclosing Tr14/15/16;  SE = box enclosing the Treasure Chest and Bochum 11."""
import numpy as np, warnings
warnings.filterwarnings("ignore")
from astropy.table import Table
from scipy.spatial import cKDTree
from scipy.stats import ks_2samp
from lodestar import lodestar
from lodestar.carina import (in_box, box_bounds, NW_CLUSTERS, SE_CLUSTERS,
                             I_SIG)

from lodestar.paths import DATA
D = str(DATA) + "/"
t = Table.read(D+"kuhn_carina_Ipos.ecsv")
ra = np.asarray(t['RAJ2000'], float); de = np.asarray(t['DEJ2000'], float)
I = np.asarray(t['I_pos'], float); ISIG = I_SIG
xy = np.column_stack([t['x_pc'], t['y_pc']]).astype(float)
res = lodestar(xy, k=(4, 8, 16, 32), k_bg=800, q=0.01, qref=0.75)
det = res.any_detected

def box(names, pad):
    """Membership mask and bounds for the named clusters at this margin."""
    return in_box(ra, de, names, pad), box_bounds(names, pad)

print("pad = extra margin around each cluster's r1 disc when drawing the box\n")
print(f"  {'pad':>5s} {'N_NW':>5s} {'N_SE':>5s} {'unused':>7s} | "
      f"{'INDICATE NW':>12s} {'SE':>7s} | {'LODESTAR NW':>12s} {'SE':>7s}")
for pad in (0.00, 0.02, 0.04, 0.06, 0.08):
    nw, bn = box(NW_CLUSTERS, pad)
    se, bs = box(SE_CLUSTERS, pad)
    both = nw & se
    if both.any(): nw = nw & ~both; se = se & ~both
    print(f"  {pad:5.2f} {nw.sum():5d} {se.sum():5d} {len(t)-nw.sum()-se.sum():7d} | "
          f"{100*(I[nw]>ISIG).mean():11.1f}% {100*(I[se]>ISIG).mean():6.1f}% | "
          f"{100*det[nw].mean():11.1f}% {100*det[se].mean():6.1f}%")
print(f"\n  paper: NW 49.9%, SE 9.1%\n")

# best-matching pad, then the full comparison
best = min((abs((I[box(NW_CLUSTERS,p)[0]]>ISIG).mean()-0.499)
            + abs((I[box(SE_CLUSTERS,p)[0]]>ISIG).mean()-0.091), p)
           for p in np.arange(0, 0.12, 0.005))[1]
nw, bn = box(NW_CLUSTERS, best); se, bs = box(SE_CLUSTERS, best)
print("="*74)
print(f"BEST-MATCHING RECONSTRUCTION  (pad = {best:.3f} deg)")
print(f"  NW box RA {bn[0]:.3f}-{bn[1]:.3f}  Dec {bn[2]:.3f}-{bn[3]:.3f}   N={nw.sum()}")
print(f"  SE box RA {bs[0]:.3f}-{bs[1]:.3f}  Dec {bs[2]:.3f}-{bs[3]:.3f}   N={se.sum()}")
print(f"  stars in neither region: {len(t)-nw.sum()-se.sum()} ({100*(1-(nw.sum()+se.sum())/len(t)):.0f}%)")
print("="*74)
print(f"  INDICATE  NW {100*(I[nw]>ISIG).mean():5.1f}% / SE {100*(I[se]>ISIG).mean():5.1f}%"
      f"   (paper 49.9 / 9.1)   gap {100*((I[nw]>ISIG).mean()-(I[se]>ISIG).mean()):+6.1f} pts")
print(f"  LODESTAR  NW {100*det[nw].mean():5.1f}% / SE {100*det[se].mean():5.1f}%"
      f"                        gap {100*(det[nw].mean()-det[se].mean()):+6.1f} pts")

d10, _ = cKDTree(xy).query(xy, k=11)
dens = 10/(np.pi*d10[:, 10]**2)
print(f"\n  median local surface density: NW {np.median(dens[nw]):.2f} / SE {np.median(dens[se]):.2f}"
      f"  -> {np.median(dens[nw])/np.median(dens[se]):.1f}x")

print("\n  DENSITY-MATCHED:")
edges = np.percentile(np.log10(dens[nw | se]), [0, 25, 50, 75, 100])
gi, gl, wt = [], [], []
print(f"    {'density (pc^-2)':>20s} {'N_NW':>5s} {'N_SE':>5s} | {'IND gap':>8s} | {'LOD gap':>8s}")
for i in range(len(edges)-1):
    b = (np.log10(dens) >= edges[i]) & (np.log10(dens) <= edges[i+1])
    a, c = b & nw, b & se
    if a.sum() < 20 or c.sum() < 20: continue
    gi.append((I[a]>ISIG).mean()-(I[c]>ISIG).mean()); gl.append(det[a].mean()-det[c].mean())
    wt.append(min(a.sum(), c.sum()))
    print(f"    {10**edges[i]:8.1f}-{10**edges[i+1]:9.1f} {a.sum():5d} {c.sum():5d} | "
          f"{100*gi[-1]:+7.1f} | {100*gl[-1]:+7.1f}")
gi, gl, wt = np.array(gi), np.array(gl), np.array(wt, float)
raw_i = (I[nw]>ISIG).mean()-(I[se]>ISIG).mean(); raw_l = det[nw].mean()-det[se].mean()
print(f"\n    raw gap        INDICATE {100*raw_i:+6.1f}   LODESTAR {100*raw_l:+6.1f}")
print(f"    matched gap    INDICATE {100*np.average(gi,weights=wt):+6.1f}   "
      f"LODESTAR {100*np.average(gl,weights=wt):+6.1f}")
print(f"    surviving      INDICATE {100*np.average(gi,weights=wt)/raw_i:5.1f}%   "
      f"LODESTAR {100*np.average(gl,weights=wt)/raw_l:5.1f}%")
print(f"\n  KS NW vs SE: INDICATE p={ks_2samp(I[nw],I[se]).pvalue:.1e}   "
      f"LODESTAR p={ks_2samp(res.Lambda_star[nw],res.Lambda_star[se]).pvalue:.1e}")
