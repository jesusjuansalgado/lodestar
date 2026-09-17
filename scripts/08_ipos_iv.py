"""
I_pos vs I_v : INDICATE run in position space and in tangential-velocity space
for Gaia DR3 counterparts of the Buckner et al. (2019) Carina sample.
"""
import numpy as np
from astropy.table import Table
from astropy.coordinates import SkyCoord
import astropy.units as u
from lodestar.indicate import indicate, random_threshold

N        = 5
D_KPC    = 2.35          # Goeppl & Preibisch (2022) Gaia distance to the CNC
KMS_PER  = 4.74047 * D_KPC   # km/s per mas/yr at this distance
A_DEG2   = 0.38          # survey footprint area recovered from the paper
PC_DEG   = np.radians(1.0)*D_KPC*1000
A_PC2    = A_DEG2 * PC_DEG**2

def ctrl_for(A, bounds, S):
    bounds=np.asarray(bounds,float); span=bounds[:,1]-bounds[:,0]
    spacing=np.sqrt(A/S); axes=[]
    for (lo,hi),L in zip(bounds,span):
        start=(lo-0.5*L)+0.5*spacing; stop=(hi+0.5*L)-0.5*spacing
        axes.append(start+spacing*np.arange(int((stop-start)/spacing)+1))
    gx,gy=np.meshgrid(*axes,indexing='ij')
    return np.column_stack([gx.ravel(),gy.ravel()])

def run(points, A, N=5, nreal=100, seed=3):
    """INDICATE + self-consistent 3-sigma random threshold."""
    pts=np.asarray(points,float)
    b=np.column_stack([pts.min(0), pts.max(0)])
    I = indicate(pts, N=N, control=ctrl_for(A, b, len(pts)))
    sq=np.sqrt(A); rb=np.array([[0.,sq],[0.,sq]])
    Isig,_ = random_threshold(len(pts), rb, N=N, nreal=nreal,
                              control=ctrl_for(A, rb, len(pts)), seed=seed)
    return I, Isig

# ---------------------------------------------------------------- load + match
kuhn = Table.read("kuhn_carina_Ipos.ecsv")
gaia = Table.read("gaia_dr3_carina_field.ecsv")
print(f"Kuhn: {len(kuhn)}   Gaia DR3 in field: {len(gaia)}")

g_ra = np.asarray(gaia['ra'],float); g_de = np.asarray(gaia['dec'],float)
pmra = np.ma.filled(np.ma.masked_invalid(np.asarray(gaia['pmra'],float)), 0.0)
pmde = np.ma.filled(np.ma.masked_invalid(np.asarray(gaia['pmdec'],float)), 0.0)
# back-propagate Gaia J2016.0 positions to the ~J2000 epoch of the MYStIX positions
dt = -16.0
g_ra0 = g_ra + dt*pmra/3.6e6/np.cos(np.radians(g_de))
g_de0 = g_de + dt*pmde/3.6e6

ck = SkyCoord(kuhn['RAJ2000']*u.deg, kuhn['DEJ2000']*u.deg)
cg = SkyCoord(g_ra0*u.deg, g_de0*u.deg)
idx, d2d, _ = ck.match_to_catalog_sky(cg)
sep = d2d.arcsec
for r in (0.5, 1.0, 1.5, 2.0):
    print(f"  matches within {r:.1f}\": {(sep<r).sum():5d}  ({100*(sep<r).mean():.1f}%)")
MATCH_R = 1.0
ok = sep < MATCH_R

m = kuhn[ok].copy()
for c in ['source_id','parallax','parallax_error','pmra','pmra_error','pmdec',
          'pmdec_error','pmra_pmdec_corr','ruwe','phot_g_mean_mag','bp_rp',
          'astrometric_params_solved','radial_velocity']:
    m[c] = np.asarray(gaia[c])[idx[ok]]
m['sep_arcsec'] = sep[ok]
print(f"\ncrossmatched: {len(m)} / {len(kuhn)}")

# ---------------------------------------------------------------- membership
def col(t,c): return np.ma.filled(np.ma.masked_invalid(np.asarray(t[c],float)), np.nan)
plx, eplx = col(m,'parallax'), col(m,'parallax_error')
pra, epra = col(m,'pmra'), col(m,'pmra_error')
pde, epde = col(m,'pmdec'), col(m,'pmdec_error')
ruwe = col(m,'ruwe')

astrom = np.isfinite(plx) & np.isfinite(pra) & (ruwe < 1.4)
print(f"with 5p astrometry & RUWE<1.4: {astrom.sum()}")

# data-driven cluster locus from the X-ray-selected (= almost pure PMS) stars
xray = (np.asarray(m['X'],int)==1) & astrom
p0 = np.median(plx[xray]); mu_a0 = np.median(pra[xray]); mu_d0 = np.median(pde[xray])
print(f"observed locus (X-ray stars): parallax={p0:.3f} mas  pm=({mu_a0:.3f},{mu_d0:.3f}) mas/yr")
print(f"  -> implied distance {1/p0:.2f} kpc (before zero-point correction)")

dplx = np.abs(plx - p0) / np.sqrt(eplx**2 + 0.02**2)
dpm  = np.hypot(pra - mu_a0, pde - mu_d0)          # mas/yr
PM_CUT = 15.0/KMS_PER                               # 15 km/s -- keeps the expansion signal
mem = astrom & (dplx < 3.0) & (dpm < PM_CUT)
print(f"astrometric members (|dplx|<3sig, |dpm|<{PM_CUT:.2f} mas/yr = 15 km/s): {mem.sum()}")

# velocity precision
sv = KMS_PER*np.hypot(epra, epde)
for lim in (1.0, 1.5, 2.0, 3.0):
    print(f"  members with sigma_v < {lim:.1f} km/s: {(mem & (sv<lim)).sum()}")

SV_CUT = 2.0
sel = mem & (sv < SV_CUT)
s = m[sel]
print(f"\nKINEMATIC SAMPLE: {len(s)} stars (sigma_v < {SV_CUT} km/s)")

# ---------------------------------------------------------------- spaces
ra0,de0 = np.asarray(kuhn['RAJ2000'],float).mean(), np.asarray(kuhn['DEJ2000'],float).mean()
def tangent(ra,de):
    r0,d0=np.radians(ra0),np.radians(de0); rr,dd=np.radians(ra),np.radians(de)
    c=np.sin(d0)*np.sin(dd)+np.cos(d0)*np.cos(dd)*np.cos(rr-r0)
    x=np.cos(dd)*np.sin(rr-r0)/c
    y=(np.cos(d0)*np.sin(dd)-np.sin(d0)*np.cos(dd)*np.cos(rr-r0))/c
    return np.column_stack([x,y])*(D_KPC*1000)

xy = tangent(np.asarray(s['RAJ2000'],float), np.asarray(s['DEJ2000'],float))
vx = KMS_PER*(col(s,'pmra') - mu_a0)
vy = KMS_PER*(col(s,'pmdec') - mu_d0)
vv = np.column_stack([vx,vy])
print(f"velocity spread: sigma_vx={vx.std():.2f}  sigma_vy={vy.std():.2f} km/s"
      f"  (median sigma_v={np.median(sv[sel]):.2f})")

A_v = np.ptp(vx)*np.ptp(vy)
I_pos, sig_pos = run(xy, A_PC2, N=N)
I_v,   sig_v   = run(vv, A_v,   N=N)
print(f"\nI_pos: threshold {sig_pos:.2f}, {100*(I_pos>sig_pos).mean():.1f}% above")
print(f"I_v  : threshold {sig_v:.2f}, {100*(I_v>sig_v).mean():.1f}% above")

# --------------------------------------------- Monte-Carlo error bars on I_v
rng = np.random.default_rng(11)
epra_s, epde_s, rho = col(s,'pmra_error'), col(s,'pmdec_error'), col(s,'pmra_pmdec_corr')
rho = np.nan_to_num(rho)
NMC = 60
mc = np.empty((NMC, len(s)))
for k in range(NMC):
    z1,z2 = rng.normal(size=len(s)), rng.normal(size=len(s))
    dpa = epra_s*z1
    dpd = epde_s*(rho*z1 + np.sqrt(np.clip(1-rho**2,0,1))*z2)
    p = np.column_stack([vx + KMS_PER*dpa, vy + KMS_PER*dpd])
    mc[k] = indicate(p, N=N, control=ctrl_for(A_v, np.column_stack([p.min(0),p.max(0)]), len(p)))
I_v_err = mc.std(0)
print(f"MC ({NMC} draws) median sigma(I_v) = {np.median(I_v_err):.2f}")

s['I_pos_samp']=I_pos; s['I_v']=I_v; s['I_v_err']=I_v_err
s['x_pc'],s['y_pc']=xy[:,0],xy[:,1]; s['vx'],s['vy']=vx,vy; s['sigma_v']=sv[sel]
s.meta.update(dict(sig_pos=float(sig_pos), sig_v=float(sig_v), A_v=float(A_v),
                   D_KPC=D_KPC, KMS_PER=KMS_PER, mu_a0=float(mu_a0), mu_d0=float(mu_d0),
                   plx0=float(p0), NMC=NMC, SV_CUT=SV_CUT))
s.write("carina_ipos_iv.ecsv", format="ascii.ecsv", overwrite=True)
print("\nwrote carina_ipos_iv.ecsv")
