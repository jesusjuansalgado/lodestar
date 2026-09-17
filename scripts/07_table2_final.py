"""Full reproduction of Buckner et al. 2019 Table 2 with A = 0.38 deg^2."""
import numpy as np
from astropy.table import Table
from lodestar.indicate import indicate, random_threshold

D_KPC, N = 2.3, 5
t = Table.read("kuhn_carina_Ipos.ecsv")
xy = np.column_stack([t['x_pc'], t['y_pc']]).astype(float)
ra, de = np.asarray(t['RAJ2000'],float), np.asarray(t['DEJ2000'],float)
bounds = np.column_stack([xy.min(0), xy.max(0)])
pc_per_deg = np.radians(1.0)*D_KPC*1000
A = 0.38 * pc_per_deg**2

def ctrl_for(A, bounds, S):
    span = bounds[:,1]-bounds[:,0]; spacing=np.sqrt(A/S); axes=[]
    for (lo,hi),L in zip(bounds,span):
        start=(lo-0.5*L)+0.5*spacing; stop=(hi+0.5*L)-0.5*spacing
        axes.append(start+spacing*np.arange(int((stop-start)/spacing)+1))
    gx,gy=np.meshgrid(*axes,indexing='ij')
    return np.column_stack([gx.ravel(),gy.ravel()]), spacing

ctrl,sp = ctrl_for(A, bounds, len(xy))
I, rbar = indicate(xy, N=N, control=ctrl, return_rbar=True)

# self-consistent random calibration: same S, same N, same A/S density
sq = np.sqrt(A); rb = np.array([[0.,sq],[0.,sq]])
rc,_ = ctrl_for(A, rb, len(xy))
Isig, Iran = random_threshold(len(xy), rb, N=N, nreal=100, control=rc, seed=7)
print(f"A = {A:.1f} pc^2 = 0.38 deg^2 ; lattice {sp:.3f} pc ; rbar = {rbar:.3f} pc")
print(f"I_sig = <I_ran> + 3sigma = {Iran.mean():.2f} + 3x{Iran.std():.2f} = {Isig:.2f}   [paper 2.3]\n")

t['I_pos'] = I
t.write("kuhn_carina_Ipos.ecsv", format="ascii.ecsv", overwrite=True)

clusters = {'Tr14':(160.980,-59.555,0.070), 'Tr15':(161.163,-59.360,0.100),
            'Tr16':(161.310,-59.720,0.070), 'TC':(161.475,-59.949,0.024),
            'Bochum 11':(161.812,-60.083,0.122)}
paper = {'Tr14':(470,85.2,12.4,29.6),'Tr15':(75,29.1,3.9,6.6),'Tr16':(212,73.4,3.6,5.6),
         'TC':(25,83.3,4.3,4.8),'Bochum 11':(10,5.8,2.7,3.0)}
print(f"{'cluster':10s} {'N>Isig':>12s} {'paper':>11s} {'meanI':>6s} {'paper':>6s} {'maxI':>6s} {'paper':>6s}")
print('-'*62)
for k,(cr,cd,rad) in clusters.items():
    m = np.hypot((ra-cr)*np.cos(np.radians(de)), de-cd) <= rad
    sel = I[m] > Isig; pn,pp,pm,px = paper[k]
    print(f"{k:10s} {sel.sum():4d}({100*sel.mean():5.1f}%) {pn:4d}({pp:4.1f}%) "
          f"{I[m][sel].mean():6.1f} {pm:6.1f} {I[m][sel].max():6.1f} {px:6.1f}")
print(f"\nall Carina above threshold: {100*(I>Isig).mean():.1f}%   [paper 35.2%]")

# OB sub-sample (paper Sect 3.2): 134 OB flagged in MYStIX  (paper used 121 from SIMBAD)
ob = np.asarray(t['OB'],float)==1
print(f"OB stars above threshold (I_pos within full population): "
      f"{100*(I[ob]>Isig).mean():.1f}%   [paper 57.0% for their 121-star SIMBAD list]")
