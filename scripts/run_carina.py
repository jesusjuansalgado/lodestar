"""LODESTAR on the Carina catalogue of Buckner et al. (2019), testing their
published conclusions one by one."""
import numpy as np, warnings
warnings.filterwarnings("ignore")
from astropy.table import Table
from scipy.stats import ks_2samp, fisher_exact
from lodestar import lodestar
from lodestar.carina import (nw_se_masks, local_surface_density,
                             FITTED_PAD_DEG, I_SIG)

from lodestar.paths import DATA
D = str(DATA) + "/"
t = Table.read(D+"kuhn_carina_Ipos.ecsv")
xy = np.column_stack([t['x_pc'], t['y_pc']]).astype(float)
ra = np.asarray(t['RAJ2000'], float)
de = np.asarray(t['DEJ2000'], float)
I = np.asarray(t['I_pos'], float)            # INDICATE, reproduces their Table 2
lab = np.array([str(x).strip() for x in t['m_MSFR']])
ob = np.asarray(t['OB'], int) == 1
ISIG = I_SIG                                  # their threshold, reproduced

res = lodestar(xy, k=(4, 8, 16, 32), k_bg=800, q=0.01, qref=0.75)
det = res.any_detected
print("="*78)
print(f"CARINA  n={len(t)}   INDICATE: {100*(I>ISIG).mean():.1f}% above I_sig "
      f"(paper 35.2%)   LODESTAR: {100*det.mean():.1f}% detected")
print("="*78)

# ---- CLAIM 1: four sub-clusters may be field fluctuations, not real clusters
print("\nCLAIM 1  'Four sub-clusters (F, P, R, S) contain no, or very few, stars")
print("          with a degree of association above random ... may be fluctuations")
print("          in the dispersed population field rather than real clusters.'")
print(f"  {'sub':>4s} {'N':>5s} {'INDICATE %>Isig':>16s} {'LODESTAR %det':>14s} {'<Lambda*>':>10s}")
rows = []
for s in sorted(set(lab)):
    if s in ("U", "X", "G"): continue
    m = lab == s
    rows.append((100*(I[m] > ISIG).mean(), s, m.sum(), 100*det[m].mean(),
                 res.Lambda_star[m].mean()))
for pct_i, s, n, pct_l, lam in sorted(rows):
    flag = "  <- paper called this a possible fluctuation" if s in "FPRS" else ""
    print(f"  {s:>4s} {n:5d} {pct_i:15.1f}% {pct_l:13.1f}% {lam:+10.2f}{flag}")

# ---- CLAIM 2: NW and SE have significantly different clustering tendencies
print("\nCLAIM 2  'Stars in the NW and SE regions have significantly different")
print("          clustering tendencies' (paper: 49.9% vs 9.1%, KS p << 0.001)")
nw, se = nw_se_masks(ra, de)
neither = ~(nw | se)
print(f"  Fig. 5 boxes at the fitted margin ({FITTED_PAD_DEG:.3f} deg):")
print(f"    NW {nw.sum()}  SE {se.sum()}  in neither {neither.sum()} "
      f"({100*neither.mean():.0f}% of the catalogue -- the boxes do not tile the field)")
ks_i = ks_2samp(I[nw], I[se])
ks_l = ks_2samp(res.Lambda_star[nw], res.Lambda_star[se])
gi = (I[nw] > ISIG).mean() - (I[se] > ISIG).mean()
gl = det[nw].mean() - det[se].mean()
print(f"    INDICATE  NW {100*(I[nw]>ISIG).mean():5.1f}% vs SE {100*(I[se]>ISIG).mean():5.1f}%"
      f"   gap {100*gi:+5.1f}   KS p = {ks_i.pvalue:.2e}")
print(f"    LODESTAR  NW {100*det[nw].mean():5.1f}% vs SE {100*det[se].mean():5.1f}%"
      f"   gap {100*gl:+5.1f}   KS p = {ks_l.pvalue:.2e}")

dens = local_surface_density(xy, k=10)
print(f"    median local surface density: NW {np.median(dens[nw]):.2f} vs "
      f"SE {np.median(dens[se]):.2f} stars/pc^2 "
      f"-> {np.median(dens[nw])/np.median(dens[se]):.1f}x denser")

# the decisive test: compare at matched local surface density
edges = np.percentile(np.log10(dens[nw | se]), [0, 25, 50, 75, 100])
gis, gls, wts = [], [], []
print(f"    density-matched:")
print(f"      {'density (pc^-2)':>20s} {'N_NW':>5s} {'N_SE':>5s} {'IND gap':>9s} {'LOD gap':>9s}")
for i in range(len(edges) - 1):
    m = (np.log10(dens) >= edges[i]) & (np.log10(dens) <= edges[i + 1])
    x, y = m & nw, m & se
    if x.sum() < 20 or y.sum() < 20:
        continue
    gis.append((I[x] > ISIG).mean() - (I[y] > ISIG).mean())
    gls.append(det[x].mean() - det[y].mean())
    wts.append(min(x.sum(), y.sum()))
    print(f"      {10**edges[i]:8.1f}-{10**edges[i+1]:9.1f} {x.sum():5d} {y.sum():5d} "
          f"{100*gis[-1]:+8.1f} {100*gls[-1]:+8.1f}")
gis, gls, wts = np.array(gis), np.array(gls), np.array(wts, float)
mi, ml = np.average(gis, weights=wts), np.average(gls, weights=wts)
print(f"      raw gap      INDICATE {100*gi:+6.1f}   LODESTAR {100*gl:+6.1f}")
print(f"      matched gap  INDICATE {100*mi:+6.1f}   LODESTAR {100*ml:+6.1f}")
print(f"      surviving    INDICATE {100*mi/gi:5.1f}%   LODESTAR {100*ml/gl:5.1f}%")

# for reference only: the single dividing line first assumed, now superseded
cut = 161.35
lnw, lse = ra < cut, ra >= cut
print(f"    [reference] a straight RA={cut} cut instead gives "
      f"INDICATE {100*(I[lnw]>ISIG).mean():.1f}% / {100*(I[lse]>ISIG).mean():.1f}% "
      f"= gap {100*((I[lnw]>ISIG).mean()-(I[lse]>ISIG).mean()):+.1f}, "
      f"narrower than the boxes because it has nowhere to put the 15%")

# ---- CLAIM 3: OB stars are more clustered than the general population
print("\nCLAIM 3  'Stellar concentrations are more frequent around massive stars")
print("          than typical for the general population' (paper: 57.0% vs 35.2%)")
for nm, v, thr in [("INDICATE", I > ISIG, None), ("LODESTAR", det, None)]:
    a, b = v[ob].mean(), v[~ob].mean()
    odds, p = fisher_exact([[v[ob].sum(), (~v[ob]).sum()],
                            [v[~ob].sum(), (~v[~ob]).sum()]])
    print(f"    {nm}  OB {100*a:5.1f}% vs non-OB {100*b:5.1f}%   "
          f"odds ratio {odds:4.2f}  Fisher p = {p:.1e}")
print(f"    OB stars in NW: {ob[nw].sum()}, in SE: {ob[se].sum()}")
for nm, v in [("INDICATE", I > ISIG), ("LODESTAR", det)]:
    print(f"    {nm}  OB vs non-OB within NW only: "
          f"{100*v[nw & ob].mean():5.1f}% vs {100*v[nw & ~ob].mean():5.1f}%   "
          f"| within SE only: {100*v[se & ob].mean():5.1f}% vs {100*v[se & ~ob].mean():5.1f}%")
