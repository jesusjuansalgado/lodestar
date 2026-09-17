"""Buckner et al. do not publish the area A they used ('defined by the user').
Solve for it by matching their Table 2."""
import numpy as np
from astropy.table import Table
from scipy.spatial import ConvexHull
from lodestar.indicate import indicate, control_field, random_threshold

D_KPC, N = 2.3, 5
t = Table.read("kuhn_carina_Ipos.ecsv")
xy = np.column_stack([t['x_pc'], t['y_pc']]).astype(float)
ra, de = np.asarray(t['RAJ2000'],float), np.asarray(t['DEJ2000'],float)
bounds = np.column_stack([xy.min(0), xy.max(0)])
A_box = np.prod(bounds[:,1]-bounds[:,0])
A_hull = ConvexHull(xy).volume
pc_per_deg = np.radians(1.0)*D_KPC*1000
# pixelated footprint (0.5 pc cells that contain >=1 star)
cell = 0.5
kx = np.floor((xy[:,0]-xy[:,0].min())/cell).astype(int)
ky = np.floor((xy[:,1]-xy[:,1].min())/cell).astype(int)
A_pix = len(set(zip(kx.tolist(), ky.tolist()))) * cell**2
print(f"A_boundingbox = {A_box:7.1f} pc^2 = {A_box/pc_per_deg**2:.3f} deg^2")
print(f"A_convexhull  = {A_hull:7.1f} pc^2 = {A_hull/pc_per_deg**2:.3f} deg^2")
print(f"A_footprint   = {A_pix:7.1f} pc^2 = {A_pix/pc_per_deg**2:.3f} deg^2  (0.5pc cells)")
print(f"A = 0.38 deg^2 -> {0.38*pc_per_deg**2:.1f} pc^2\n")

clusters = {'Tr14':(160.980,-59.555,0.070), 'Tr15':(161.163,-59.360,0.100),
            'Tr16':(161.310,-59.720,0.070), 'TC':(161.475,-59.949,0.024),
            'Bochum 11':(161.812,-60.083,0.122)}
paper_mean = {'Tr14':12.4,'Tr15':3.9,'Tr16':3.6,'TC':4.3,'Bochum 11':2.7}
paper_pct  = {'Tr14':85.2,'Tr15':29.1,'Tr16':73.4,'TC':83.3,'Bochum 11':5.8}
masks = {k: (np.hypot((ra-cr)*np.cos(np.radians(de)), de-cd) <= rad)
         for k,(cr,cd,rad) in clusters.items()}

def trial(A):
    span = bounds[:,1]-bounds[:,0]
    spacing = np.sqrt(A/len(xy))
    axes=[]
    for (lo,hi),L in zip(bounds, span):
        start=(lo-0.5*L)+0.5*spacing; stop=(hi+0.5*L)-0.5*spacing
        axes.append(start+spacing*np.arange(int((stop-start)/spacing)+1))
    gx,gy=np.meshgrid(*axes, indexing='ij')
    ctrl=np.column_stack([gx.ravel(),gy.ravel()])
    I = indicate(xy, N=N, control=ctrl)
    Isig,_ = random_threshold(len(xy), bounds, N=N, nreal=30, control=ctrl, seed=1)
    cost=0.0; row={}
    for k,m in masks.items():
        sel=I[m]>Isig
        mu = I[m][sel].mean() if sel.any() else 0.0
        row[k]=(100*sel.mean(), mu)
        cost += (mu-paper_mean[k])**2/paper_mean[k]**2
    return I, Isig, row, cost

print(f"{'A (pc^2)':>9s} {'A(deg^2)':>8s} {'I_sig':>5s} {'%all':>5s} | " +
      " ".join(f"{k:>11s}" for k in clusters) + "   cost")
for A in [A_box, A_hull, A_pix, 0.38*pc_per_deg**2, 700, 650, 600, 550]:
    I,Isig,row,cost = trial(A)
    s=" ".join(f"{row[k][0]:4.0f}%{row[k][1]:5.1f}  " for k in clusters)
    print(f"{A:9.1f} {A/pc_per_deg**2:8.3f} {Isig:5.2f} {100*(I>Isig).mean():4.1f}% | {s} {cost:.3f}")
print("\npaper:                          2.30 35.2% | " +
      " ".join(f"{paper_pct[k]:4.1f}%{paper_mean[k]:5.1f}  " for k in clusters))
