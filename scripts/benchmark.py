"""
Head-to-head on real data, Sco-Cen.

The 37 SigMA groups were defined from 5D information (positions AND proper
motions).  Neither statistic sees the proper motions, so group identity is a
partly independent label.  For each group we measure two things straight from
the data, independently of either statistic:

  rho_int : the group's own internal density, from its members alone
  rho_bg  : the density of the REST of Sco-Cen at the group's centroid

A local clustering statistic is supposed to track rho_int / rho_bg -- the
contrast.  INDICATE explicitly claims to (Appendix A.2 ii: "the index is
independent of a sample's number density").  This measures whether it does,
in a region that actually has a large-scale gradient.
"""
import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from lodestar.paths import DATA
D = str(DATA) + "/"
t = Table.read(D+"scocen_lodestar.ecsv")
X = np.column_stack([t['X'], t['Y'], t['Z']]).astype(float)
lab = np.asarray(t['SigMA'], int)
I = np.asarray(t['I_indicate'], float)
Lam = np.asarray(t['Lambda_star'], float)

rows = []
for c in sorted(set(lab)):
    m = lab == c
    if m.sum() < 30:
        continue
    P = X[m]
    cen = np.median(P, 0)
    r50 = np.median(np.linalg.norm(P - cen, axis=1))            # half-number radius
    rho_int = m.sum() / (4/3*np.pi*r50**3)                      # internal density
    # background: the rest of Sco-Cen, density at this group's centroid
    rest = X[~m]
    dk, _ = cKDTree(rest).query(cen[None, :], k=100)
    rho_bg = 99 / (4/3*np.pi*dk[0, -1]**3)
    rows.append((c, m.sum(), r50, rho_int, rho_bg, I[m].mean(), Lam[m].mean()))

a = np.array([r[1:] for r in rows], float)
n, r50, rho_int, rho_bg, Ibar, Lbar = a.T
contrast = rho_int/rho_bg

print("="*76)
print(f"SCO-CEN: {len(rows)} SigMA groups, properties measured independently of both statistics")
print("="*76)
print(f"  internal density spans {rho_int.min():.4f} to {rho_int.max():.3f} stars/pc^3 "
      f"({rho_int.max()/rho_int.min():.0f}x)")
print(f"  background density at the group centroids spans "
      f"{rho_bg.max()/rho_bg.min():.0f}x  <- the large-scale gradient")
print()
print(f"  {'group-mean statistic':24s} {'vs log rho_int':>15s} {'vs log rho_bg':>14s} "
      f"{'vs log CONTRAST':>16s}")
for nm, v in [("INDICATE  <I_j,5>", Ibar), ("LODESTAR  <Lambda*>", Lbar)]:
    s1 = spearmanr(v, np.log(rho_int)).statistic
    s2 = spearmanr(v, np.log(rho_bg)).statistic
    s3 = spearmanr(v, np.log(contrast)).statistic
    print(f"  {nm:24s} {s1:15.2f} {s2:14.2f} {s3:16.2f}")
print()
print("  A statistic that measures LOCAL ASSOCIATION should correlate with the")
print("  contrast and NOT with the regional background it happens to sit in.")

# ---- ranking task: compact groups vs dispersed groups
k = 10
order = np.argsort(contrast)
disp, comp = order[:k], order[-k:]
gid = np.array([r[0] for r in rows])
mc = np.isin(lab, gid[comp]); md = np.isin(lab, gid[disp])
print(f"\n  Ranking task: separate members of the {k} highest-contrast groups "
      f"({mc.sum()} stars)")
print(f"  from the {k} lowest-contrast groups ({md.sum()} stars), per star:")
for nm, v in [("INDICATE  I_j,5", I), ("LODESTAR  Lambda*", Lam)]:
    y = np.r_[np.ones(mc.sum()), np.zeros(md.sum())]
    sc = np.r_[v[mc], v[md]]
    r = np.argsort(np.argsort(sc))
    auc = (r[y == 1].mean() - (y.sum()-1)/2) / (y == 0).sum()
    print(f"    {nm:20s} AUC = {auc:.3f}")

# ---- stability under thinning (both claim density independence)
print("\n  Stability of the per-star value under 50% random thinning")
print("  (Spearman between full-sample and thinned-sample values, 5 trials):")
from lodestar import lodestar
from lodestar.indicate import indicate, control_field
rng = np.random.default_rng(0)
si, sl = [], []
for _ in range(5):
    keep = rng.random(len(X)) < 0.5
    b = np.column_stack([X[keep].min(0), X[keep].max(0)])
    ctrl, _ = control_field(b, keep.sum())
    si.append(spearmanr(I[keep], indicate(X[keep], N=5, control=ctrl)).statistic)
    sl.append(spearmanr(Lam[keep],
                        lodestar(X[keep], k=(4, 8, 16, 32), k_bg=2000,
                                 qref=0.75).Lambda_star).statistic)
print(f"    INDICATE  I_j,5     rho = {np.mean(si):.3f} +/- {np.std(si):.3f}")
print(f"    LODESTAR  Lambda*   rho = {np.mean(sl):.3f} +/- {np.std(sl):.3f}")
