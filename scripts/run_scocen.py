"""LODESTAR in 3D on Sco-Cen (SigMA census, Ratzenboeck et al. 2023, Gaia DR3)."""
import numpy as np
from astropy.table import Table
from lodestar import lodestar, lodestar_resampled, neighbourhood_shape
from lodestar.indicate import indicate, random_threshold, control_field

from lodestar.paths import DATA
D = str(DATA) + "/"
s = Table.read(D+"scocen_sigma.ecsv")
cl = Table.read(D+"scocen_clusters.ecsv")
XYZ = np.column_stack([s['X'], s['Y'], s['Z']]).astype(float)
dist = np.asarray(s['Dist'], float)
lab = np.asarray(s['SigMA'], int)
elo = np.asarray(s['e_Dist'], float); ehi = np.asarray(s['E_Dist'], float)

cid = np.asarray(cl['SigMA'], int)
cname = {int(a): f"{str(b).strip()}/{str(c).strip()}" for a, b, c in
         zip(cl['SigMA'], cl['Region'], cl['Group'])}
csize = {int(a): int(b) for a, b in zip(cl['SigMA'], cl['Nr'])}

print("="*78)
print(f"SCO-CEN  n={len(s)}  37 SigMA clusters  d={dist.min():.0f}-{dist.max():.0f} pc")
print(f"  richest cluster: {max(csize.values())} members -> k_bg must exceed it")
print(f"  median fractional distance error: {np.median((elo+ehi)/2/dist):.4f} "
       f"({np.median((elo+ehi)/2):.2f} pc)")
print("="*78)

K = (4, 8, 16, 32)
K_BG, QREF = 4000, 0.75
res = lodestar(XYZ, k=K, k_bg=K_BG, q=0.01, qref=QREF)
print(res.summary())

# ---- does it recover the published clusters, without being told they exist?
det = res.any_detected
print(f"\nRecovery of the 37 SigMA clusters (LODESTAR was given positions only):")
rows = []
for c in sorted(set(lab)):
    m = lab == c
    rows.append((100*det[m].mean(), c, m.sum(), res.Lambda_star[m].mean(),
                 np.median(res.r_star[m])))
rows.sort(reverse=True)
print(f"  {'cluster':22s} {'N':>5s} {'%detected':>10s} {'<Lambda*>':>10s} {'r* (pc)':>8s}")
for pct, c, n, lam, rst in rows[:10]:
    print(f"  {cname[c]:22s} {n:5d} {pct:9.1f}% {lam:+10.2f} {rst:8.2f}")
print("  ...")
for pct, c, n, lam, rst in rows[-5:]:
    print(f"  {cname[c]:22s} {n:5d} {pct:9.1f}% {lam:+10.2f} {rst:8.2f}")
nfull = sum(1 for pct, *_ in rows if pct > 50)
print(f"  -> {nfull}/37 clusters have >50% of their members detected as significant")
print(f"     overdensities relative to the Sco-Cen envelope itself.")

# ---- line-of-sight artefact check
sh = neighbourhood_shape(XYZ, k=32)
print(f"\nLine-of-sight artefact check (k=32 neighbourhoods):")
print(f"  median LOS alignment: all {np.median(sh['los_alignment']):.3f}, "
      f"detected {np.median(sh['los_alignment'][det]):.3f}  "
      f"(0.5 = randomly oriented)")
print(f"  median elongation:    all {np.median(sh['elongation']):.2f}, "
      f"detected {np.median(sh['elongation'][det]):.2f}")
susp = det & (sh['los_alignment'] > 0.9) & (sh['elongation'] > 3)
print(f"  detections flagged as possible radial artefacts: {susp.sum()} "
      f"({100*susp.sum()/max(det.sum(),1):.1f}% of detections)")

# ---- propagate the distance errors
print(f"\nAstrometric resampling ({len(s)} stars, published distance posteriors):")
unit = XYZ/np.linalg.norm(XYZ, axis=1)[:, None]
def sampler(rng):
    z = rng.normal(size=len(dist))
    d = dist + np.where(z < 0, elo, ehi)*z          # split-normal
    return unit*np.clip(d, 1.0, None)[:, None]
mc = lodestar_resampled(sampler, n_draws=30, k=K, k_bg=K_BG, q=0.01, qref=QREF,
                        seed=2, progress=True)
print(f"  median 68% credible width on Lambda*: "
      f"{np.median(mc['Lambda_hi']-mc['Lambda_lo']):.2f}")
print(f"  detections with stability >0.9: {((mc['stability']>0.9)&det).sum()} "
      f"/ {det.sum()}  ({100*((mc['stability']>0.9)&det).sum()/max(det.sum(),1):.1f}%)")
print(f"  detections with stability <0.5: {((mc['stability']<0.5)&det).sum()}"
      f"  <- would be reported by INDICATE with no caveat")

# ---- INDICATE 3D for comparison
b = np.column_stack([XYZ.min(0), XYZ.max(0)])
ctrl, _ = control_field(b, len(XYZ))
I = indicate(XYZ, N=5, control=ctrl)
Isig, _ = random_threshold(len(XYZ), b, N=5, nreal=20, control=ctrl, seed=0)
print(f"\nINDICATE in 3D (bounding box, CDB lattice, N=5): I_sig={Isig:.2f}, "
      f"{100*(I>Isig).mean():.1f}% above threshold")
agree = ((I > Isig) == det).mean()
print(f"  agreement with LODESTAR on a per-star basis: {100*agree:.1f}%")
print(f"  INDICATE flags {(I>Isig).sum()}, LODESTAR {det.sum()}")

out = s.copy()
out['Lambda_star'] = res.Lambda_star; out['p_min'] = res.p.min(1)
out['k_star'] = res.k_star; out['r_star'] = res.r_star
out['detected'] = det; out['stability'] = mc['stability']
out['Lambda_lo'] = mc['Lambda_lo']; out['Lambda_hi'] = mc['Lambda_hi']
out['los_alignment'] = sh['los_alignment']; out['elongation'] = sh['elongation']
out['I_indicate'] = I
out.write(D+"scocen_lodestar.ecsv", format="ascii.ecsv", overwrite=True)
print(f"\nwrote scocen_lodestar.ecsv")
