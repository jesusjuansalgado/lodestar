import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from scipy.stats import spearmanr

from lodestar.paths import DATA
D = str(DATA) + "/"
t = Table.read(D+"scocen_lodestar.ecsv"); cl = Table.read(D+"scocen_clusters.ecsv")
X = np.column_stack([t['X'], t['Y'], t['Z']]).astype(float)
lab = np.asarray(t['SigMA'], int); Lam = np.asarray(t['Lambda_star'], float)
det = np.asarray(t['detected'], bool); ks = np.asarray(t['k_star'], int)
stab = np.asarray(t['stability'], float); dist = np.asarray(t['Dist'], float)
name = {int(a): f"{str(b).strip()}/{str(c).strip()}" for a,b,c in zip(cl['SigMA'],cl['Region'],cl['Group'])}

print("#1  is negative Lambda just 'the group sits on the periphery'?")
cen = np.median(X, 0)
g = {}
for c in sorted(set(lab)):
    m = lab == c
    g[c] = (m.sum(), Lam[m].mean(), np.linalg.norm(np.median(X[m],0)-cen), 100*det[m].mean())
arr = np.array([[v[1], v[2], v[0]] for v in g.values()])
print(f"   Spearman( mean Lambda , distance from association centroid ) = "
      f"{spearmanr(arr[:,0], arr[:,1]).statistic:+.2f}  (n={len(arr)} groups)")
print(f"   Spearman( mean Lambda , group richness )                    = "
      f"{spearmanr(arr[:,0], arr[:,2]).statistic:+.2f}")
neg = [(v[1], k, v[0], v[2]) for k, v in g.items() if v[1] < 0]
print(f"   {len(neg)} groups have mean Lambda < 0. Their distances from the centroid:")
for lam_, c, n_, r_ in sorted(neg)[:6]:
    print(f"     {name[c]:24s} N={n_:4d}  <Lambda>={lam_:+5.2f}  r_centroid={r_:5.1f} pc")
print(f"   median r_centroid: negative-Lambda groups {np.median([x[3] for x in neg]):.0f} pc,"
      f"  positive {np.median([v[2] for v in g.values() if v[1]>=0]):.0f} pc")

print("\n#2  does LODESTAR find substructure INSIDE the SigMA groups?")
print("    (SigMA fits one component per cluster; LODESTAR is local)")
print(f"    {'group':24s} {'N':>5s} {'Ndet':>5s} {'cores':>6s} {'core sizes'}")
multi = []
for c in sorted(set(lab)):
    m = (lab == c) & det & (stab > 0.5)
    if m.sum() < 40: continue
    P = X[m]
    link = 2.0
    pr = cKDTree(P).query_pairs(link, output_type='ndarray')
    if len(pr) == 0: continue
    gg = coo_matrix((np.ones(len(pr)), (pr[:,0], pr[:,1])), shape=(len(P),)*2)
    _, cc = connected_components(gg, directed=False)
    sz = sorted([int((cc==u).sum()) for u in np.unique(cc)], reverse=True)
    sz = [s for s in sz if s >= 15]
    if len(sz) >= 2:
        multi.append((c, (lab==c).sum(), m.sum(), sz))
for c, n_, nd, sz in sorted(multi, key=lambda r: -r[1])[:10]:
    print(f"    {name[c]:24s} {n_:5d} {nd:5d} {len(sz):6d}  {sz}")
print(f"    -> {len(multi)} of 37 SigMA groups split into 2+ distinct cores "
      f"(single-linkage at 2 pc on stable detections)")
import json
(DATA / "results_followup.json").write_text(json.dumps(dict(
    n_split=len(multi), n_groups=len(set(lab)), link_pc=2.0, min_core=15,
    groups=[dict(name=name[c], n=int(n_), n_det=int(nd), cores=len(sz), sizes=sz)
            for c, n_, nd, sz in sorted(multi, key=lambda r: -r[1])]), indent=2))

print("\n#3  are the compact groups kinematically colder?")
vra = np.asarray(t['VtRA'], float); vde = np.asarray(t['VtDE'], float)
era = np.asarray(t['e_VtRA'], float); ede = np.asarray(t['e_VtDE'], float)
rows = []
for c in sorted(set(lab)):
    m = lab == c
    if m.sum() < 50: continue
    var = np.var(vra[m]) + np.var(vde[m])
    noise = np.mean(era[m]**2) + np.mean(ede[m]**2)
    sig = np.sqrt(max(var - noise, 0.0)/2)
    rows.append((Lam[m].mean(), sig, m.sum(), c))
a = np.array([[r[0], r[1]] for r in rows])
rho = spearmanr(a[:,0], a[:,1])
print(f"    Spearman( mean Lambda , internal tangential velocity dispersion ) = "
      f"{rho.statistic:+.2f}  (p={rho.pvalue:.3f}, n={len(rows)} groups)")
for lam_, s_, n_, c in sorted(rows)[:3] + sorted(rows)[-3:]:
    print(f"      {name[c]:24s} N={n_:4d}  <Lambda>={lam_:+5.2f}  sigma_vt={s_:.2f} km/s")
print("    NOTE: tangential velocities carry a projection term across a 100-pc")
print("    association, so this dispersion is an upper limit, not a virial measure.")

print("\n#4  methodological: the scale ladder is saturating")
for kk in np.unique(ks):
    print(f"    k*={kk:3d}: {100*(ks==kk).mean():5.1f}% of stars")
print(f"    {100*(ks==ks.max()).mean():.0f}% pile up at the largest k I offered (32),")
print(f"    so the ladder is truncated -- the real scales are larger.")
