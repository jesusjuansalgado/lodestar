import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.table import Table
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix

from lodestar.paths import DATA
D = str(DATA) + "/"
sc = Table.read(D+"scocen_lodestar.ecsv")
orr = Table.read(D+"orion_lodestar.ecsv")
plt.rcParams.update({"font.size": 8, "axes.linewidth": .7, "figure.dpi": 150})

fig = plt.figure(figsize=(11, 7.2))
gs = fig.add_gridspec(3, 4, hspace=.55, wspace=.40, left=.06, right=.985, top=.90, bottom=.07)

def scat(ax, x, y, c, ttl, xl, yl, vmin=-2, vmax=6, s=1.2):
    o = np.argsort(c)
    im = ax.scatter(np.asarray(x)[o], np.asarray(y)[o], c=np.asarray(c)[o], s=s,
                    cmap="turbo", vmin=vmin, vmax=vmax, lw=0, rasterized=True)
    ax.set_title(ttl, fontsize=8); ax.set_xlabel(xl); ax.set_ylabel(yl)
    ax.set_aspect("equal"); return im

# ---- row 1: Sco-Cen
X, Y, Z = (np.asarray(sc[k], float) for k in "XYZ")
L = np.asarray(sc['Lambda_star'], float)
im = scat(fig.add_subplot(gs[0, 0]), X, Y, L, "Sco-Cen  (SigMA / Gaia DR3)", "X [pc]", "Y [pc]")
scat(fig.add_subplot(gs[0, 1]), X, Z, L, "Sco-Cen, line-of-sight view", "X [pc]", "Z [pc]")
cax = fig.add_axes([.474, .715, .0055, .155])
cb = plt.colorbar(im, cax=cax); cb.set_label(r"$\Lambda^*$", fontsize=7); cb.ax.tick_params(labelsize=6)

ax = fig.add_subplot(gs[0, 2])
CTRL = {"Sco-Cen": 0.582, "Orion": 0.627}
for nm, tb, col in [("Sco-Cen", sc, "C0"), ("Orion", orr, "C1")]:
    v = np.asarray(tb['los_alignment'], float)
    ax.hist(v, bins=40, range=(0, 1), density=True, histtype="step", lw=1.3, color=col,
            label=f"{nm}: {np.median(v):.2f} (ctrl {CTRL[nm]:.2f})")
    ax.axvline(np.median(v), color=col, lw=1.0)
    ax.axvline(CTRL[nm], color=col, ls="--", lw=1.0)
ax.set_xlabel("line-of-sight alignment"); ax.set_ylabel("density")
ax.legend(fontsize=6, frameon=False, loc="upper left")
ax.set_title("Radial-smearing diagnostic\nsolid = observed, dashed = depth-scrambled", fontsize=7.5, pad=4)

ax = fig.add_subplot(gs[0, 3])
d = np.asarray(sc['detected'], bool)
ax.hist(np.asarray(sc['stability'], float)[d], bins=25, range=(0, 1), color="0.3")
ax.set_xlabel("detection stability (30 astrometric draws)"); ax.set_ylabel("N detections")
ax.set_title("Sco-Cen: do detections survive\nthe distance errors?", fontsize=8)

# ---- row 2: Orion
l_, b_, dist = (np.asarray(orr[k], float) for k in ("l", "b", "dist"))
Lo = np.asarray(orr['Lambda_star'], float)
ax = fig.add_subplot(gs[1, 0])
im2 = scat(ax, l_, b_, Lo, "Orion  (Zari+18 / Gaia DR3), sky", "l [deg]", "b [deg]", s=2)
ax.invert_xaxis()
for nm, ll, bb, dx, dy in [("25 Ori / OB1a", 202.5, -18.5, -30, 20), ("ONC", 209.9, -19.9, 14, -16),
                           (r"$\lambda$ Ori", 195.1, -12.0, -2, 12), (r"$\sigma$ Ori", 205.3, -18.1, 30, 16)]:
    ax.annotate(nm, (ll, bb), fontsize=6.5, color="k", xytext=(dx, dy),
                textcoords="offset points", ha="center",
                arrowprops=dict(arrowstyle="-", lw=.5, color="0.35"))
ax2 = fig.add_subplot(gs[1, 1])
scat(ax2, l_, dist, Lo, "Orion, distance vs longitude", "l [deg]", "d [pc]", s=2)
ax2.invert_xaxis(); ax2.set_aspect("auto")

ax = fig.add_subplot(gs[1, 2])
det3, det2 = np.asarray(orr['detected'], bool), np.asarray(orr['detected2D'], bool)
ax.bar(range(4), [(det3 & det2).sum(), (det3 & ~det2).sum(), (~det3 & det2).sum(),
                  (~det3 & ~det2).sum()], color=["0.25", "C0", "C3", "0.8"])
ax.set_xticks(range(4)); ax.set_xticklabels(["both", "3D\nonly", "2D\nonly", "neither"], fontsize=7)
ax.set_ylabel("N stars"); ax.set_title("Orion: what the third\ndimension changes", fontsize=8)

ax = fig.add_subplot(gs[1, 3])
ax.hist(np.asarray(orr['Lambda_hi'], float)-np.asarray(orr['Lambda_lo'], float),
        bins=40, range=(0, 3), histtype="step", lw=1.2, density=True, label="Orion")
ax.hist(np.asarray(sc['Lambda_hi'], float)-np.asarray(sc['Lambda_lo'], float),
        bins=40, range=(0, 3), histtype="step", lw=1.2, density=True, label="Sco-Cen")
ax.set_xlabel(r"68% credible width on $\Lambda^*$"); ax.set_ylabel("density")
ax.legend(fontsize=6, frameon=False); ax.set_title("Error bars INDICATE\ncannot provide", fontsize=8)

# ---- row 3: LODESTAR vs INDICATE
for j, (tab, nm) in enumerate([(sc, "Sco-Cen"), (orr, "Orion")]):
    ax = fig.add_subplot(gs[2, j])
    I = np.asarray(tab['I_indicate'], float); Lam = np.asarray(tab['Lambda_star'], float)
    ax.scatter(I, Lam, s=.8, lw=0, alpha=.25, color="C0", rasterized=True)
    ax.axhline(0, color="k", lw=.6, ls=":")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("INDICATE  $I_{j,5}$ (3D)"); ax.set_ylabel(r"LODESTAR  $\Lambda^*$")
    ax.set_title(f"{nm}: the two statistics", fontsize=8)

ax = fig.add_subplot(gs[2, 2:])
labels = ["Sco-Cen", "Orion"]
ind = [100*(np.asarray(sc['I_indicate'], float) > 2.21).mean(),
       100*(np.asarray(orr['I_indicate'], float) > 2.19).mean()]
lod = [100*np.asarray(sc['detected'], bool).mean(), 100*np.asarray(orr['detected'], bool).mean()]
xp = np.arange(2)
ax.bar(xp-.18, ind, .36, label=r"INDICATE: $I>I_{\rm sig}$ (3$\sigma$)", color="C3")
ax.bar(xp+.18, lod, .36, label="LODESTAR: BH-FDR q=0.01", color="C0")
for x, v in zip(xp-.18, ind): ax.text(x, v+1.5, f"{v:.0f}%", ha="center", fontsize=7)
for x, v in zip(xp+.18, lod): ax.text(x, v+1.5, f"{v:.0f}%", ha="center", fontsize=7)
ax.set_xticks(xp); ax.set_xticklabels(labels); ax.set_ylabel("% of stars called 'clustered'")
ax.set_ylim(0, 125); ax.legend(fontsize=7, frameon=False, loc="upper center", ncol=2)
ax.set_title("A global uniform null calls almost every star clustered", fontsize=8)

fig.suptitle("LODESTAR: 3D local clustering statistic applied to Sco-Cen and Orion (Gaia DR3)",
             fontsize=10, y=.995)
fig.savefig(D+"lodestar_results.png", dpi=170, bbox_inches="tight")
print("wrote lodestar_results.png")

# ---- deconvolved depths
print("\nIntrinsic depth after removing the parallax smearing (Orion):")
sel = np.flatnonzero(np.asarray(orr['detected'], bool) & (np.asarray(orr['stability'], float) > .5))
P = np.column_stack([orr['X'], orr['Y'], orr['Z']]).astype(float)[sel]
sd = np.asarray(orr['sigma_d'], float)[sel]
pairs = cKDTree(P).query_pairs(4.0, output_type='ndarray')
g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(P),)*2)
_, cc = connected_components(g, directed=False)
print(f"  {'N':>5s} {'l':>7s} {'b':>7s} {'d':>5s} {'depth_obs':>10s} {'sigma_d':>8s} "
      f"{'depth_int':>10s} {'width':>7s} {'int/width':>9s}")
for c in np.unique(cc):
    m = cc == c
    if m.sum() < 25: continue
    q = P[m]; dd = np.linalg.norm(q, axis=1)
    u = q.mean(0)/np.linalg.norm(q.mean(0))
    dob = np.std(q @ u); s_d = np.median(sd[m])
    perp = q - np.outer(q @ u, u)
    w = np.sqrt(np.mean(np.sum((perp-perp.mean(0))**2, axis=1))/2)
    dint = np.sqrt(max(dob**2 - s_d**2, 0.0))
    ll = np.degrees(np.arctan2(q[:, 1], q[:, 0])) % 360
    bb = np.degrees(np.arcsin(q[:, 2]/dd))
    print(f"  {m.sum():5d} {np.median(ll):7.2f} {np.median(bb):7.2f} {np.median(dd):5.0f} "
          f"{dob:9.1f}pc {s_d:7.1f}pc {dint:9.1f}pc {w:6.1f}pc {dint/w:9.2f}")
