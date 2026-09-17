"""Reproduce Buckner et al. 2019 Table 2 as an end-to-end validation."""
import numpy as np
from astropy.table import Table
from lodestar.indicate import indicate, random_threshold, control_field

D_KPC = 2.3          # distance used by MYStIX / Buckner
N = 5

t = Table.read("kuhn_carina_2790.ecsv")
ra, de = np.asarray(t['RAJ2000'], float), np.asarray(t['DEJ2000'], float)

# gnomonic projection about the field centre, scaled to parsec
ra0, de0 = ra.mean(), de.mean()
r0, d0 = np.radians(ra0), np.radians(de0)
rr, dd = np.radians(ra), np.radians(de)
cosc = np.sin(d0)*np.sin(dd) + np.cos(d0)*np.cos(dd)*np.cos(rr-r0)
x = np.cos(dd)*np.sin(rr-r0)/cosc
y = (np.cos(d0)*np.sin(dd) - np.sin(d0)*np.cos(dd)*np.cos(rr-r0))/cosc
xy = np.column_stack([x, y]) * (D_KPC*1000.0)     # parsec

bounds = np.column_stack([xy.min(0), xy.max(0)])
print(f"field: {np.ptp(xy[:,0]):.1f} x {np.ptp(xy[:,1]):.1f} pc,  S={len(xy)}")

ctrl, sp = control_field(bounds, len(xy))
I, rbar = indicate(xy, N=N, control=ctrl, return_rbar=True)
print(f"control lattice spacing = {sp:.3f} pc, |control| = {len(ctrl)},  rbar = {rbar:.3f} pc")

Isig, Iran = random_threshold(len(xy), bounds, N=N, nreal=100, control=ctrl)
print(f"I_sig (mean+3sigma of 100 random realisations) = {Isig:.2f}   [paper: 2.3]")
print(f"fraction of Carina stars above threshold = {100*(I>Isig).mean():.1f}%   [paper: 35.2%]")

t['I_pos'] = I
t['x_pc'], t['y_pc'] = xy[:,0], xy[:,1]
t.write("kuhn_carina_Ipos.ecsv", format="ascii.ecsv", overwrite=True)

clusters = {'Tr14':(160.980,-59.555,0.070), 'Tr15':(161.163,-59.360,0.100),
            'Tr16':(161.310,-59.720,0.070), 'TC':(161.475,-59.949,0.024),
            'Bochum 11':(161.812,-60.083,0.122)}
paper = {'Tr14':(470,85.2,12.4,29.6),'Tr15':(75,29.1,3.9,6.6),'Tr16':(212,73.4,3.6,5.6),
         'TC':(25,83.3,4.3,4.8),'Bochum 11':(10,5.8,2.7,3.0)}

print(f"\n{'cluster':10s} | {'N>Isig':>15s} | {'mean I5':>13s} | {'max I5':>13s}")
print(f"{'':10s} | {'this  (paper)':>15s} | {'this (paper)':>13s} | {'this (paper)':>13s}")
print('-'*62)
for k,(cr,cd,rad) in clusters.items():
    d = np.hypot((ra-cr)*np.cos(np.radians(de)), de-cd)
    m = d <= rad
    sel = I[m] > Isig
    pn, pp, pm, px = paper[k]
    print(f"{k:10s} | {sel.sum():4d}({100*sel.mean():4.1f}%) ({pn:4d},{pp:4.1f}%) |"
          f" {I[m][sel].mean():5.1f} ({pm:4.1f}) | {I[m][sel].max():5.1f} ({px:4.1f})")

# NW / SE split: the paper's dividing line (Fig. 5) runs roughly through the field
# centre; use the median x as a stand-in and report both halves
nw = xy[:,0] > 0   # +x is West in this projection? check sign: x ~ sin(ra-ra0) -> +x = larger RA = East
print(f"\nhigher-RA (SE) half above threshold: {100*(I[xy[:,0]>0]>Isig).mean():.1f}%")
print(f"lower-RA  (NW) half above threshold: {100*(I[xy[:,0]<0]>Isig).mean():.1f}%   [paper NW 49.9%, SE 9.1%]")
