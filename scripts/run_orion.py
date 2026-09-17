"""LODESTAR in 3D on Orion (Zari+2018 PMS census upgraded to Gaia DR3)."""
import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from lodestar import lodestar, lodestar_resampled, neighbourhood_shape
from lodestar.indicate import indicate, random_threshold, control_field

from lodestar.paths import DATA
D = str(DATA) + "/"
t = Table.read(D+"orion_dr3_match.ecsv")
plx = np.asarray(t['parallax'], float); eplx = np.asarray(t['parallax_error'], float)
ruwe = np.asarray(t['ruwe'], float)
l = np.radians(np.asarray(t['l'], float)); b = np.radians(np.asarray(t['b'], float))
ok = np.isfinite(plx) & (plx > 1.8) & (plx < 4.0) & (ruwe < 1.4) & (plx/eplx > 20)
l, b, plx, eplx = l[ok], b[ok], plx[ok], eplx[ok]
d = 1000.0/plx
XYZ = np.column_stack([d*np.cos(b)*np.cos(l), d*np.cos(b)*np.sin(l), d*np.sin(b)])
sig_d = d**2*eplx/1000.0

print("="*78)
print(f"ORION  n={len(d)}  (Zari+2018 PMS, Gaia DR3 astrometry)")
print(f"  d = {d.min():.0f}-{d.max():.0f} pc, median {np.median(d):.0f}")
print(f"  median depth uncertainty sigma_d = {np.median(sig_d):.1f} pc")
print(f"  transverse extent {np.ptp(XYZ[:,1]):.0f} x {np.ptp(XYZ[:,2]):.0f} pc")
print("="*78)

K, K_BG, QREF = (4, 8, 16, 32), 2500, 0.75
res = lodestar(XYZ, k=K, k_bg=K_BG, q=0.01, qref=QREF)
print(res.summary())
det = res.any_detected

# --- 2D control: same stars, angular positions only (the INDICATE-style view)
l0, b0 = np.median(l), np.median(b)
xa = np.degrees((l - l0)*np.cos(b))*np.pi/180*np.median(d)
ya = np.degrees(b - b0)*np.pi/180*np.median(d)
res2 = lodestar(np.column_stack([xa, ya]), k=K, k_bg=K_BG, q=0.01, qref=QREF)
det2 = res2.any_detected
print(f"\n2D (angular) vs 3D on the same stars:")
print(f"  detected in 2D only: {(det2&~det).sum():5d}")
print(f"  detected in 3D only: {(det&~det2).sum():5d}")
print(f"  detected in both:    {(det&det2).sum():5d}   agreement {100*(det==det2).mean():.1f}%")

# --- line-of-sight artefact diagnostics
sh = neighbourhood_shape(XYZ, k=32)
print(f"\nLine-of-sight artefact check:")
print(f"  median LOS alignment: all {np.median(sh['los_alignment']):.3f}, "
      f"detected {np.median(sh['los_alignment'][det]):.3f}   (0.5 = random)")
print(f"  median elongation:    all {np.median(sh['elongation']):.2f}, "
      f"detected {np.median(sh['elongation'][det]):.2f}")
susp = det & (sh['los_alignment'] > 0.9) & (sh['elongation'] > 3)
print(f"  detections flagged as radial artefacts: {susp.sum()} "
      f"({100*susp.sum()/max(det.sum(),1):.1f}% of detections)")
print(f"  [Sco-Cen, for comparison, gave 1.2%]")

# --- resample the parallaxes
print(f"\nAstrometric resampling:")
unit = XYZ/d[:, None]
def sampler(rng):
    p = plx + rng.normal(0, eplx, len(plx))
    return unit*(1000.0/np.clip(p, 0.5, None))[:, None]
mc = lodestar_resampled(sampler, n_draws=30, k=K, k_bg=K_BG, q=0.01, qref=QREF,
                        seed=4, progress=True)
print(f"  median 68% credible width on Lambda*: {np.median(mc['Lambda_hi']-mc['Lambda_lo']):.2f}")
for lo, hi, tag in [(0.9, 1.01, "robust"), (0.5, 0.9, "marginal"), (0.0, 0.5, "unstable")]:
    m = det & (mc['stability'] >= lo) & (mc['stability'] < hi)
    print(f"  stability {lo:.1f}-{hi:.1f} ({tag:8s}): {m.sum():5d} detections")

# --- name the recovered groups: link detected stars, report centroids
sel = np.flatnonzero(det & (mc['stability'] > 0.5))
P = XYZ[sel]
link = 4.0
pairs = cKDTree(P).query_pairs(link, output_type='ndarray')
g = coo_matrix((np.ones(len(pairs)), (pairs[:,0], pairs[:,1])), shape=(len(P),)*2)
ncomp, cc = connected_components(g, directed=False)
print(f"\nGroups recovered (single-linkage at {link:.0f} pc on stable detections):")
print(f"  {'N':>5s} {'l':>7s} {'b':>7s} {'d':>6s} {'depth':>7s} {'width':>7s} {'<Lam*>':>7s}")
rows = []
for c in range(ncomp):
    m = cc == c
    if m.sum() < 25: continue
    q = P[m]
    dd = np.linalg.norm(q, axis=1)
    ll = np.degrees(np.arctan2(q[:,1], q[:,0])) % 360
    bb = np.degrees(np.arcsin(q[:,2]/dd))
    u = q.mean(0)/np.linalg.norm(q.mean(0))
    depth = np.std(q @ u)
    perp = q - np.outer(q @ u, u)
    width = np.sqrt(np.mean(np.sum((perp - perp.mean(0))**2, axis=1))/2)
    rows.append((m.sum(), np.median(ll), np.median(bb), np.median(dd), depth, width,
                 res.Lambda_star[sel][m].mean()))
for r in sorted(rows, reverse=True)[:12]:
    print(f"  {r[0]:5d} {r[1]:7.2f} {r[2]:7.2f} {r[3]:6.0f} {r[4]:6.1f}pc {r[5]:6.1f}pc {r[6]:+7.2f}")
print(f"  median depth/width ratio of recovered groups: "
      f"{np.median([r[4]/r[5] for r in rows]):.2f}"
      f"   (1.0 = round; >1 = stretched along the line of sight)")
print(f"  expected from distance errors alone: sigma_d = {np.median(sig_d):.1f} pc")

# --- INDICATE 3D
bb_ = np.column_stack([XYZ.min(0), XYZ.max(0)])
ctrl, _ = control_field(bb_, len(XYZ))
I = indicate(XYZ, N=5, control=ctrl)
Isig, _ = random_threshold(len(XYZ), bb_, N=5, nreal=20, control=ctrl, seed=0)
print(f"\nINDICATE in 3D: I_sig={Isig:.2f}, {100*(I>Isig).mean():.1f}% above threshold "
      f"({(I>Isig).sum()} stars); LODESTAR {det.sum()}")

out = Table(dict(l=np.degrees(l), b=np.degrees(b), dist=d, sigma_d=sig_d,
                 X=XYZ[:,0], Y=XYZ[:,1], Z=XYZ[:,2],
                 Lambda_star=res.Lambda_star, p_min=res.p.min(1), k_star=res.k_star,
                 r_star=res.r_star, detected=det, detected2D=det2,
                 stability=mc['stability'], Lambda_lo=mc['Lambda_lo'],
                 Lambda_hi=mc['Lambda_hi'], los_alignment=sh['los_alignment'],
                 elongation=sh['elongation'], I_indicate=I))
out.write(D+"orion_lodestar.ecsv", format="ascii.ecsv", overwrite=True)
print("\nwrote orion_lodestar.ecsv")
