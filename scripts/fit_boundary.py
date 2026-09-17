"""Recover the NW/SE boundary of Buckner et al. (2019) Fig. 5 from their
published percentages, using our reproduction of their index values."""
import numpy as np, warnings
warnings.filterwarnings("ignore")
from astropy.table import Table

from lodestar.paths import DATA
D = str(DATA) + "/"
t = Table.read(D+"kuhn_carina_Ipos.ecsv")
x = np.asarray(t['x_pc'], float); y = np.asarray(t['y_pc'], float)
ra = np.asarray(t['RAJ2000'], float); de = np.asarray(t['DEJ2000'], float)
I = np.asarray(t['I_pos'], float); ISIG = 2.28
above = I > ISIG
P_NW, P_SE, P_ALL = 0.499, 0.091, 0.352

print(f"our reproduction: {100*above.mean():.1f}% above I_sig (paper {100*P_ALL:.1f}%)")
f_nw = (P_ALL - P_SE)/(P_NW - P_SE)
print(f"if NW and SE tile the field, NW must hold {100*f_nw:.1f}% of stars "
      f"= {f_nw*len(t):.0f} of {len(t)}\n")

# search over straight boundaries: normal angle theta, offset c;  NW = (n.x < c)
best = []
for th in np.radians(np.arange(0, 180, 2.0)):
    nx, ny = np.cos(th), np.sin(th)
    proj = nx*x + ny*y
    for c in np.percentile(proj, np.arange(5, 96, 1.0)):
        nw = proj < c; se = ~nw
        if nw.sum() < 200 or se.sum() < 200: continue
        a, b = above[nw].mean(), above[se].mean()
        cost = ((a-P_NW)/0.02)**2 + ((b-P_SE)/0.02)**2
        best.append((cost, np.degrees(th), c, nw.sum(), se.sum(), a, b))
best.sort()
print("best straight boundaries (NW = side with higher clustering):")
print(f"  {'cost':>6s} {'normal angle':>13s} {'N_NW':>6s} {'N_SE':>6s} {'NW%':>7s} {'SE%':>7s}")
for cst, th, c, n1, n2, a, b in best[:6]:
    print(f"  {cst:6.1f} {th:12.0f}° {n1:6d} {n2:6d} {100*a:6.1f}% {100*b:6.1f}%")

cst, th, c, n1, n2, a, b = best[0]
nx, ny = np.cos(np.radians(th)), np.sin(np.radians(th))
nw = (nx*x + ny*y) < c
print(f"\nbest fit: NW has {n1} stars ({100*n1/len(t):.1f}%), predicted {100*f_nw:.1f}%")
print(f"  NW {100*a:.1f}% (paper 49.9%) / SE {100*b:.1f}% (paper 9.1%)")
print(f"  RA range of NW: {ra[nw].min():.3f}-{ra[nw].max():.3f}, SE: {ra[~nw].min():.3f}-{ra[~nw].max():.3f}")
print(f"  boundary passes through roughly RA={np.median(ra[np.abs(nx*x+ny*y-c) < 1.0]):.3f}, "
      f"Dec={np.median(de[np.abs(nx*x+ny*y-c) < 1.0]):.3f}")

# do the clusters land where the paper says? NW should contain Tr14, Tr15 and 12/19 sub-clusters
for nm, cr, cd in [("Tr14",160.980,-59.555),("Tr15",161.163,-59.360),("Tr16",161.310,-59.720),
                   ("TC",161.475,-59.949),("Bochum 11",161.812,-60.083)]:
    d = np.hypot((ra-cr)*np.cos(np.radians(de)), de-cd)
    m = d < 0.03
    side = "NW" if m.sum() and nw[m].mean() > .5 else "SE"
    print(f"    {nm:10s} -> {side}")
lab = np.array([str(v).strip() for v in t['m_MSFR']])
subs = [s for s in sorted(set(lab)) if s not in ("U","X","G")]
n_nw_sub = sum(1 for s in subs if nw[lab==s].mean() > 0.5)
print(f"  sub-clusters in NW: {n_nw_sub}/{len(subs)}   (paper says 12/19)")
