"""
Publication figures for the manuscript, from the Gaia DR3 runs.

Writes one file per figure into figures/, as PDF (for LaTeX) and PNG (to look
at). Everything is read from the result tables and from data/results_3d.json,
so no number here is transcribed by hand; run scripts/run_3d_extended.py first.

    python scripts/paper_figures.py
"""
import json
from functools import lru_cache

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.table import Table
from scipy.spatial import cKDTree

from lodestar import lodestar, readiness, REGIONS
from lodestar.indicate import indicate, random_threshold, control_field
from lodestar.carina import nw_se_masks, local_surface_density, I_SIG
from lodestar.paths import DATA, data, figure

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.linewidth": 0.7,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "legend.frameon": False, "figure.dpi": 150,
    "axes.labelsize": 8, "legend.fontsize": 7,
})

COL_LOD, COL_IND = "#1f5fa9", "#c1352b"
ONE, TWO = 3.46, 7.09          # A&A single / double column width, inches

K = (4, 8, 16, 32)

#: known Orion associations, for labelling single-linkage groups by position.
#: The last two entries are the label offset in points -- these four sit within
#: a few degrees of each other, so the offsets are chosen by hand to stop the
#: labels overlapping.
ORION_KNOWN = [("25 Ori/OB1a", 202.5, -18.5, -2, 20),
               ("ONC", 209.9, -19.9, -20, -16),
               (r"$\lambda$ Ori", 195.1, -12.0, 0, 14),
               (r"$\sigma$ Ori", 205.3, -18.1, 30, 6),
               ("Monoceros", 218.7, -1.9, 14, -14)]


def name_orion(l, b, tol=3.0):
    """Nearest known association within `tol` degrees, else None."""
    best, bd = None, tol
    for nm, kl, kb, _, _ in ORION_KNOWN:
        sep = np.hypot((l - kl) * np.cos(np.radians(b)), b - kb)
        if sep < bd:
            best, bd = nm, sep
    return best


def orion_offset(name, default=(0, 10)):
    for nm, _, _, dx, dy in ORION_KNOWN:
        if nm == name:
            return dx, dy
    return default


def save(fig, name):
    for ext in ("pdf", "png"):
        # no creation timestamp in the PDF, so re-running reproduces the file exactly
        meta = {"CreationDate": None} if ext == "pdf" else None
        fig.savefig(figure(f"{name}.{ext}"), bbox_inches="tight", dpi=200, metadata=meta)
    plt.close(fig)
    print(f"  wrote figures/{name}.pdf/.png")


def indicate_run(X, bounds=None, nreal=20, seed=0):
    b = np.column_stack([X.min(0), X.max(0)]) if bounds is None else bounds
    ctrl, _ = control_field(b, len(X))
    I = indicate(X, N=5, control=ctrl)
    Isig, _ = random_threshold(len(X), b, N=5, nreal=nreal, control=ctrl, seed=seed)
    return I, Isig


# ===================================================================== FIG 1
def fig_calibration():
    """What the local reference fixes: null, gradient, field-of-view."""
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(1, 3, figsize=(TWO, 2.15))

    # (a) Poisson null
    n = 8000
    X = rng.uniform(0, 100, (n, 2))
    res = lodestar(X, k=K, k_bg=400, q=0.01)
    I, Isig = indicate_run(X)
    ax = axes[0]
    ax.hist(res.Lambda_star, bins=50, color=COL_LOD, alpha=.75, lw=0)
    ax.axvline(0, color="k", lw=.7, ls=":")
    ax.set_xlabel(r"$\Lambda^*$"); ax.set_ylabel("stars")
    ax.margins(y=.16)
    ax.text(.03, .97, "(a) Poisson field", transform=ax.transAxes, va="top", fontsize=7.5)
    ax.text(.03, .82, f"INDICATE: {(I>Isig).sum()} flagged\nLODESTAR: "
                      f"{res.any_detected.sum()} discoveries",
            transform=ax.transAxes, va="top", fontsize=6.5)

    # (b) pure gradient, no substructure
    X = np.column_stack([100 * np.sqrt(rng.uniform(0, 1, n)), rng.uniform(0, 100, n)])
    I, Isig = indicate_run(X)
    res = lodestar(X, k=K, k_bg=400, q=0.01)
    ax = axes[1]
    xb = np.linspace(0, 100, 11)
    mid = .5 * (xb[1:] + xb[:-1])
    idx = np.digitize(X[:, 0], xb) - 1
    mI = [I[idx == i].mean() for i in range(10)]
    mL = [res.Lambda[idx == i, 1].mean() for i in range(10)]
    ax.plot(mid, mI, "o-", color=COL_IND, ms=3, lw=1.1, label=r"INDICATE $\langle I\rangle$")
    ax.plot(mid, mL, "s-", color=COL_LOD, ms=3, lw=1.1, label=r"LODESTAR $\langle\Lambda\rangle$")
    ax.axhline(0, color="k", lw=.7, ls=":")
    ax.set_xlabel("position across the ramp"); ax.set_ylabel("mean index")
    ax.legend(loc="upper left", fontsize=6.5)
    ax.text(.97, .04, "(b) $3.1\\times$ density ramp,\nno substructure",
            transform=ax.transAxes, va="bottom", ha="right", fontsize=7.5)

    # (c) field-of-view dependence
    core = rng.normal(50, 2.0, (300, 2))
    X0 = np.vstack([core, rng.uniform(0, 100, (1500, 2))])
    res = lodestar(X0, k=K, k_bg=400, q=0.01)
    labels, Is = [], []
    for lab, b in [(r"$1\times$", None),
                   (r"$3\times$", np.array([[-100., 200.], [-100., 200.]])),
                   (r"$10\times$", np.array([[-450., 550.], [-450., 550.]]))]:
        I, _ = indicate_run(X0, bounds=b, nreal=1)
        labels.append(lab); Is.append(I[:300].mean())
    ax = axes[2]
    xp = np.arange(3)
    ax.bar(xp - .19, Is, .38, color=COL_IND, label="INDICATE")
    ax.bar(xp + .19, [res.Lambda[:300, 1].mean()] * 3, .38, color=COL_LOD, label="LODESTAR")
    for x, v in zip(xp - .19, Is):
        ax.text(x, v + 4, f"{v:.0f}", ha="center", fontsize=6.5, color=COL_IND)
    ax.set_xticks(xp); ax.set_xticklabels(labels)
    ax.set_ylim(0, max(Is) * 1.16)
    ax.set_xlabel("drawn field of view"); ax.set_ylabel("mean index in the cluster")
    ax.legend(loc="upper left", fontsize=6.5)
    ax.text(.03, .62, "(c) identical data,\ndifferent drawn box",
            transform=ax.transAxes, va="top", fontsize=7.5)

    fig.tight_layout(pad=.4)
    save(fig, "fig1_calibration")


# ===================================================================== FIG 2
def fig_scocen(sc, J):
    """Sco-Cen in three dimensions."""
    X, Y, Z = (np.asarray(sc[k], float) for k in "XYZ")
    L = np.asarray(sc["Lambda_star"], float)
    det = np.asarray(sc["detected"], bool)

    fig, axes = plt.subplots(1, 3, figsize=(TWO, 2.5), layout="constrained",
                             gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    o = np.argsort(L)
    for ax, (a, b, xl, yl) in zip(axes, [(X, Y, "X [pc]", "Y [pc]"),
                                         (X, Z, "X [pc]", "Z [pc]")]):
        im = ax.scatter(a[o], b[o], c=L[o], s=.7, cmap="viridis", vmin=-1, vmax=4,
                        lw=0, rasterized=True)
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_aspect("equal")
    cb = fig.colorbar(im, ax=axes[1], fraction=.046, pad=.03)
    cb.set_label(r"$\Lambda^*$", fontsize=7); cb.ax.tick_params(labelsize=6)

    ax = axes[2]
    rows = sorted(J["scocen"]["depths"], key=lambda r: -r["n"])[:14]
    names, rates = [], []
    for r in rows:
        m = _group_mask_scocen(sc, r["group"])
        names.append(r["group"].split("/")[-1])
        rates.append(100 * det[m].mean() if m.any() else np.nan)
    yp = np.arange(len(rows))[::-1]
    ax.barh(yp, rates, .72, color=COL_LOD)
    ax.set_yticks(yp); ax.set_yticklabels(names, fontsize=6)
    ax.set_xlabel("% of members detected"); ax.set_xlim(0, 100)
    ax.set_ylim(-.7, len(rows) - .3)
    ax.axvline(50, color="k", lw=.6, ls=":")
    save(fig, "fig2_scocen")


@lru_cache(maxsize=1)
def _sigma_ids():
    """Map "Region/Group" -> SigMA id, from the published cluster table."""
    cl = Table.read(data("scocen_clusters.ecsv"))
    return {f"{str(b).strip()}/{str(c).strip()}": int(a)
            for a, b, c in zip(cl["SigMA"], cl["Region"], cl["Group"])}


def _group_mask_scocen(sc, gname):
    sid = _sigma_ids().get(gname)
    if sid is None:
        return np.zeros(len(sc), bool)
    return np.asarray(sc["SigMA"], int) == sid


# ===================================================================== FIG 3
def fig_orion(orr, J):
    """Orion in three dimensions, and what depth adds."""
    l = np.asarray(orr["l"], float); b = np.asarray(orr["b"], float)
    d = np.asarray(orr["dist"], float); L = np.asarray(orr["Lambda_star"], float)
    det = np.asarray(orr["detected"], bool)
    det2 = np.asarray(orr["detected2D"], bool)

    fig, axes = plt.subplots(1, 3, figsize=(TWO, 2.5), layout="constrained",
                             gridspec_kw=dict(width_ratios=[1, 1, .8]))
    o = np.argsort(L)

    ax = axes[0]
    im = ax.scatter(l[o], b[o], c=L[o], s=1.4, cmap="viridis", vmin=-1, vmax=4,
                    lw=0, rasterized=True)
    ax.invert_xaxis(); ax.set_xlabel(r"$\ell$ [deg]"); ax.set_ylabel(r"$b$ [deg]")
    ax.set_aspect("equal")
    for r in J["orion"]["depths"]:
        nm = name_orion(r["l"], r["b"])
        if nm:
            ax.annotate(nm, (r["l"], r["b"]), fontsize=6, ha="center",
                        xytext=orion_offset(nm), textcoords="offset points",
                        arrowprops=dict(arrowstyle="-", lw=.4, color="0.3"),
                        bbox=dict(boxstyle="round,pad=.12", fc="white",
                                  ec="none", alpha=.75))
    ax.margins(y=.10)

    ax = axes[1]
    ax.scatter(l[o], d[o], c=L[o], s=1.4, cmap="viridis", vmin=-1, vmax=4,
               lw=0, rasterized=True)
    ax.invert_xaxis(); ax.set_xlabel(r"$\ell$ [deg]"); ax.set_ylabel(r"$d$ [pc]")
    cb = fig.colorbar(im, ax=ax, fraction=.046, pad=.03)
    cb.set_label(r"$\Lambda^*$", fontsize=7); cb.ax.tick_params(labelsize=6)

    ax = axes[2]
    vals = [int((det & det2).sum()), int((det & ~det2).sum()), int((~det & det2).sum())]
    ax.bar(range(3), vals, .62, color=["0.35", COL_LOD, COL_IND])
    ax.set_xticks(range(3))
    ax.set_xticklabels(["both", "3D\nonly", "2D\nonly"], fontsize=7)
    ax.set_ylabel("stars detected")
    ax.set_ylim(0, max(vals) * 1.18)
    for x, v in zip(range(3), vals):
        ax.text(x, v + max(vals) * .02, str(v), ha="center", fontsize=6.5)
    save(fig, "fig3_orion")


# ===================================================================== FIG 4
def fig_depths(J):
    """Group depths: observed, and intrinsic with its 95% interval over member
    bootstrap and parallax systematics (scripts/depth_diagnostic.py)."""
    Dp = json.loads((DATA / "results_depth.json").read_text())["depths"]
    fig, axes = plt.subplots(1, 2, figsize=(TWO, 2.7))
    for ax, key, ttl in [(axes[0], "Sco-Cen", "Sco-Cen"), (axes[1], "Orion", "Orion")]:
        rows = sorted(Dp[key], key=lambda r: -r["n"])
        rows = rows[:14] if key == "Sco-Cen" else rows
        names = [r["name"].split("/")[-1] if key == "Sco-Cen" else r["name"] for r in rows]
        yp = np.arange(len(rows))[::-1]
        obs = np.array([r["depth_obs"] for r in rows])
        itr = np.array([r["depth_int"] for r in rows])
        lo = np.array([r["ci95"][0] for r in rows]); hi = np.array([r["ci95"][1] for r in rows])
        sd = np.array([r["sigma_d_rms"] for r in rows])
        ax.barh(yp + .18, obs, .34, color="0.75", label="observed depth")
        ax.barh(yp - .18, itr, .34, color=COL_LOD, label="intrinsic (per-star errors)")
        ax.errorbar(itr, yp - .18, xerr=[itr - lo, hi - itr], fmt="none", ecolor="k",
                    elinewidth=.7, capsize=1.5, label="95% interval")
        ax.plot(sd, yp, "x", color=COL_IND, ms=4, mew=1.1, label=r"rms $\sigma_d$")
        right = 0
        for y, r in zip(yp, rows):
            x = max(r["depth_obs"], r["ci95"][1], r["sigma_d_rms"]) + .4
            right = max(right, x)
            if not r["resolved"]:
                ax.text(x, y, "not resolved", fontsize=5.5, va="center", color="0.3")
                right = max(right, x + 2.2)
        ax.set_xlim(0, right)
        ax.set_yticks(yp); ax.set_yticklabels(names, fontsize=6)
        ax.set_xlabel("depth along the line of sight [pc]")
        ax.set_title(ttl, fontsize=8, pad=3)
    h, lab = axes[0].get_legend_handles_labels()
    fig.tight_layout(pad=.4, rect=(0, 0, 1, .93))
    fig.legend(h, lab, loc="upper center", ncol=4, fontsize=6, bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig4_depths")


# ===================================================================== FIG 5
def fig_los(sc, orr, J):
    """Line-of-sight alignment: observed and depth-scrambled distributions,
    and the excess against added parallax noise (SIMEX)."""
    L = json.loads((DATA / "results_depth.json").read_text())["los"]
    fig, axes = plt.subplots(1, 3, figsize=(TWO, 2.15))
    for ax, key in [(axes[0], "Sco-Cen"), (axes[1], "Orion")]:
        v = L[key]
        e = np.asarray(v["hist_edges"]); c = .5 * (e[1:] + e[:-1]); w = np.diff(e)
        ho = np.asarray(v["hist_observed"], float); hc = np.asarray(v["hist_control"], float)
        ax.bar(c, ho / ho.sum() / w, w, color=COL_LOD, alpha=.55, lw=0, label="observed")
        ax.step(e, np.r_[hc / hc.sum() / w, 0], where="post", color="k", lw=.9,
                label="depth-scrambled")
        ax.axvline(v["observed"], color=COL_LOD, lw=1.2)
        ax.axvline(v["control"], color="k", lw=1.2, ls="--")
        lo, hi = v["excess_ci95"]
        ax.set_title(f"{key}: excess {v['excess']:+.3f} [{lo:+.3f}, {hi:+.3f}]", fontsize=7, pad=3)
        ax.set_xlabel("line-of-sight alignment")
    axes[0].set_ylabel("density"); axes[0].legend(loc="upper left", fontsize=6)
    ax = axes[2]
    z = np.r_[0.0, 0.5, 1.0, 2.0, 3.0]
    for key, col, mk in (("Sco-Cen", COL_LOD, "o"), ("Orion", COL_IND, "s")):
        sx = L[key]["simex"]
        cur = np.asarray(sx["curve"])
        ax.plot(z, cur, mk, color=col, ms=3.5, label=key)
        cf = np.polyfit(z, cur, 2); zz = np.linspace(-1, 3, 50)
        ax.plot(zz, np.polyval(cf, zz), "-", color=col, lw=.8)
        ax.errorbar([-1], [sx["quadratic"]], yerr=[[2 * sx["quad_sd"]], [2 * sx["quad_sd"]]],
                    fmt=mk, mfc="white", color=col, ms=4, capsize=2)
        lo, hi = L[key]["excess_ci95"]
        ax.errorbar([0], [cur[0]], yerr=[[cur[0] - lo], [hi - cur[0]]], fmt="none",
                    ecolor=col, elinewidth=.6, capsize=2, alpha=.6)
    ax.axhline(0, color="0.5", lw=.6, ls=":")
    ax.axvline(-1, color="0.7", lw=.6)
    ax.set_xlabel(r"added parallax variance $\zeta$ [$\sigma_\varpi^2$]")
    ax.set_ylabel("excess over control")
    ax.set_title("SIMEX: $\\zeta=-1$ is error-free", fontsize=7, pad=3)
    ax.legend(loc="upper right", fontsize=6)
    fig.tight_layout(pad=.4)
    save(fig, "fig5_los")


# ===================================================================== FIG 9
def fig_nullcal():
    """Calibration of the complete procedure (scripts/null_calibration.py)."""
    N = json.loads((DATA / "results_nullcal.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(TWO, 2.3))
    ax = axes[0]
    al = np.array([1e-1, 1e-2, 1e-3, 1e-4, 1e-5])
    sty = {"2D n=8000 kbg=400": ("2D bench", "0.55", "-"), "2D n=2790 kbg=800": ("Carina", COL_IND, "--"),
           "3D n=5512 kbg=2500": ("Orion", "k", ":"), "3D n=13103 kbg=4000": ("Sco-Cen", COL_LOD, "-")}
    for tag, (lab, col, ls) in sty.items():
        r = N["theory"][tag]["per_k"]["32"]
        cnt = np.asarray(r["counts"], float); n = N["theory"][tag]["n_objects"]
        meas = np.asarray(r["measured"]); err = np.sqrt(np.maximum(cnt, 1)) / (al * n)
        ax.errorbar(al * (1 + .08 * list(sty).index(tag)), meas, yerr=err, fmt="o", ms=2.5,
                    color=col, elinewidth=.6, capsize=1)
        ax.plot(al, meas, ls, color=col, lw=.8, label=lab)
    ax.axhline(1, color="0.5", lw=.6)
    ax.set_xscale("log"); ax.set_ylim(0, 2.5); ax.invert_xaxis()
    ax.set_xlabel(r"$\alpha$"); ax.set_ylabel(r"$P(p \leq \alpha)/\alpha$, $k = 32$")
    ax.set_title("(a) periodic Poisson, no edges", fontsize=7, pad=3)
    ax.legend(fontsize=5.5, loc="upper left")
    ax = axes[1]
    qs = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
    for v, col, lab in (("plain", COL_IND, "no window"), ("window", COL_LOD, "border-corrected")):
        f = N["suite"][f"box_pooled_{v}"]["fwer"]
        ax.plot(qs, [f[f"{q:g}"] for q in qs], "o-", color=col, ms=3, lw=.9, label=lab)
    ax.plot([0.005, 0.6], [0.005, 0.6], color="0.5", lw=.6, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(3e-3, 1)
    ax.set_xlabel("nominal $q$"); ax.set_ylabel("fields with any discovery")
    nb = N["suite"]["box_pooled_plain"]["n_fields"]
    ax.set_title(f"(b) bounded boxes, {nb} fields", fontsize=7, pad=3)
    ax.legend(fontsize=5.5, loc="upper left")
    ax = axes[2]
    tag = "3D n=5512 kbg=2500"
    names = [k for k in N["suite"][tag]]
    yp = np.arange(len(names))[::-1]
    pl = [N["suite"][tag][k]["plain"]["fwer"]["0.05"] for k in names]
    wi = [N["suite"][tag][k]["window"]["fwer"]["0.05"] for k in names]
    ax.barh(yp + .18, pl, .34, color=COL_IND, label="no window")
    ax.barh(yp - .18, wi, .34, color=COL_LOD, label="border-corrected")
    ax.axvline(0.05, color="0.4", lw=.7, ls="--")
    ax.set_yticks(yp); ax.set_yticklabels(names, fontsize=5.5)
    ax.set_xlabel("fields with any discovery at $q = 0.05$")
    ax.set_title("(c) Orion configuration, 3D", fontsize=7, pad=3)
    ax.legend(fontsize=5.5, loc="lower right")
    fig.tight_layout(pad=.4)
    save(fig, "fig9_nullcal")


# ===================================================================== FIG 6
def fig_carina():
    """The Carina NW/SE gap, raw and at matched local surface density."""
    t = Table.read(data("kuhn_carina_Ipos.ecsv"))
    ra = np.asarray(t["RAJ2000"], float); de = np.asarray(t["DEJ2000"], float)
    I = np.asarray(t["I_pos"], float)
    xy = np.column_stack([t["x_pc"], t["y_pc"]]).astype(float)
    nw, se = nw_se_masks(ra, de)
    det = lodestar(xy, k=K, k_bg=800, q=0.01, qref=0.75).any_detected
    dens = local_surface_density(xy, k=10)

    edges = np.percentile(np.log10(dens[nw | se]), [0, 25, 50, 75, 100])
    mids, gi, gl, wt = [], [], [], []
    for i in range(len(edges) - 1):
        m = (np.log10(dens) >= edges[i]) & (np.log10(dens) <= edges[i + 1])
        a, c = m & nw, m & se
        if a.sum() < 20 or c.sum() < 20:
            continue
        mids.append(10 ** (.5 * (edges[i] + edges[i + 1])))
        gi.append(100 * ((I[a] > I_SIG).mean() - (I[c] > I_SIG).mean()))
        gl.append(100 * (det[a].mean() - det[c].mean()))
        wt.append(min(a.sum(), c.sum()))
    raw_i = 100 * ((I[nw] > I_SIG).mean() - (I[se] > I_SIG).mean())
    raw_l = 100 * (det[nw].mean() - det[se].mean())
    mi = np.average(gi, weights=wt); ml = np.average(gl, weights=wt)

    fig, axes = plt.subplots(1, 2, figsize=(TWO, 2.3))
    ax = axes[0]
    ax.semilogx(mids, gi, "o-", color=COL_IND, ms=4, lw=1.2, label="INDICATE")
    ax.semilogx(mids, gl, "s-", color=COL_LOD, ms=4, lw=1.2, label="LODESTAR")
    ax.axhline(0, color="k", lw=.7, ls=":")
    ax.set_xlabel(r"local surface density [pc$^{-2}$]")
    ax.set_ylabel("NW $-$ SE gap [points]")
    ax.legend(loc="upper left", fontsize=6.5)

    ax = axes[1]
    xp = np.arange(2)
    ax.bar(xp - .19, [raw_i, mi], .38, color=COL_IND, label="INDICATE")
    ax.bar(xp + .19, [raw_l, ml], .38, color=COL_LOD, label="LODESTAR")
    for x, v in zip(xp - .19, [raw_i, mi]):
        ax.text(x, v + (1.4 if v >= 0 else -3.4), f"{v:+.1f}", ha="center", fontsize=6.5)
    for x, v in zip(xp + .19, [raw_l, ml]):
        ax.text(x, v + (1.4 if v >= 0 else -3.4), f"{v:+.1f}", ha="center", fontsize=6.5)
    ax.axhline(0, color="k", lw=.7)
    ax.set_xticks(xp); ax.set_xticklabels(["raw", "density-\nmatched"], fontsize=7)
    ax.set_ylabel("NW $-$ SE gap [points]")
    ax.legend(loc="upper right", fontsize=6.5)
    fig.tight_layout(pad=.4)
    save(fig, "fig6_carina")
    print(f"    raw INDICATE {raw_i:+.1f} -> matched {mi:+.1f} "
          f"({100*mi/raw_i:.1f}% survives)")


# ===================================================================== FIG 7
def fig_dr4():
    """Depth and velocity precision, DR3 against DR4."""
    keys = ["scocen", "orion", "carina"]
    names = [REGIONS[k].name for k in keys]
    fig, axes = plt.subplots(1, 2, figsize=(TWO, 2.2))
    xp = np.arange(3)

    ax = axes[0]
    a3 = [readiness(k, "DR3").sigma_d for k in keys]
    a4 = [readiness(k, "DR4").sigma_d for k in keys]
    sz = [REGIONS[k].structure_scale_mid_pc for k in keys]
    ax.bar(xp - .19, a3, .38, color="0.6", label="DR3")
    ax.bar(xp + .19, a4, .38, color=COL_LOD, label="DR4 (forecast)")
    ax.plot(xp, sz, "_", color=COL_IND, ms=18, mew=1.6, label="structure size")
    # measured DR4: the DR3 value over the gain measured on identical stars
    meas = {}
    if (DATA / "results_dr4.json").exists():
        meas = json.loads((DATA / "results_dr4.json").read_text())
    for i, k in enumerate(keys):
        if k in meas:
            ax.plot(xp[i] + .19, a3[i] / meas[k]["precision"]["plx_gain"], "D", color="k", ms=3.5,
                    label="DR4 (measured)" if i == 0 else None)
    ax.set_yscale("log"); ax.set_ylabel(r"$\sigma_d$ [pc]")
    ax.set_xticks(xp); ax.set_xticklabels(names, fontsize=6.5)
    ax.legend(loc="upper left", fontsize=6)

    ax = axes[1]
    v3 = [readiness(k, "DR3").sigma_v for k in keys]
    v4 = [readiness(k, "DR4").sigma_v for k in keys]
    ax.bar(xp - .19, v3, .38, color="0.6", label="DR3")
    ax.bar(xp + .19, v4, .38, color=COL_LOD, label="DR4 (forecast)")
    for i, k in enumerate(keys):
        g = meas.get(k, {}).get("precision", {}).get("pm_gain")
        if g is not None and np.isfinite(g):
            ax.plot(xp[i] + .19, v3[i] / g, "D", color="k", ms=3.5, label="DR4 (measured)")
    ax.axhline(1.0, color=COL_IND, lw=.9, ls="--")
    ax.text(2.42, 1.06, "1 km/s", fontsize=6, color=COL_IND, ha="right")
    ax.set_yscale("log"); ax.set_ylabel(r"$\sigma_v$ [km s$^{-1}$]")
    ax.set_xticks(xp); ax.set_xticklabels(names, fontsize=6.5)
    ax.legend(loc="upper left", fontsize=6)
    fig.tight_layout(pad=.4)
    save(fig, "fig7_dr4")


# ===================================================================== FIG 8
METHOD_STYLE = [  # (key in results_compare.json, label, colour)
    ("LODESTAR", "LODESTAR", COL_LOD),
    ("INDICATE", "INDICATE", COL_IND),
    ("naive k-NN (x2)", "naive k-NN", "#8c6d31"),
    ("grid 4x4 (5sig)", "grid 4x4 (CANDiSC-style)", "#7b4173"),
    ("global (5sig)", "global 5$\\sigma$", "#969696"),
    ("HDBSCAN (40,10)", "HDBSCAN", "#31a354"),
    ("S2D2", "S2D2", "#e6550d"),
]


def fig_comparison():
    """LODESTAR against the other methods: nulls, recovery, and Carina."""
    C = json.loads((DATA / "results_compare.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(TWO, 3.4), layout="constrained",
                             gridspec_kw=dict(width_ratios=[1.05, 1.15, 1.0]))
    labels = [lab for _, lab, _ in METHOD_STYLE]
    yp = np.arange(len(METHOD_STYLE))[::-1]
    FLOOR = 3e-3

    # (a) false positives: Poisson null n=8000, and the dense quarter of the ramp
    ax = axes[0]
    for j, (key, off, hatch, lab) in enumerate([("null", .19, None, "Poisson null"),
                                               ("ramp", -.19, "////", "ramp, dense quarter")]):
        for y, (m, _, col) in zip(yp, METHOD_STYLE):
            declined = m == "S2D2"
            if key == "null":
                v = C["nulls"]["8000"]["methods"][m]["pct"]["mean"]
            else:
                v = C["ramp"]["methods"][m]["dense"]["mean"]
            if declined:     # the Q gate refused; show what forcing it gives, hollow
                vf = (C["nulls"]["8000"]["methods"].get("S2D2 (forced)", {}).get("pct", {}).get("mean")
                      if key == "null" else C["ramp"]["methods"]["S2D2 (forced)"]["dense"]["mean"])
                if vf is not None:
                    ax.barh(y + off, max(vf, FLOOR), .36, facecolor="none", edgecolor=col,
                            hatch=hatch, lw=.8)
                continue
            ax.barh(y + off, max(v, FLOOR), .36, color=col, hatch=hatch,
                    edgecolor="white" if hatch else col, lw=0)
            if v == 0:
                ax.text(FLOOR * 1.4, y + off, "0", va="center", fontsize=5.5)
    ax.set_xscale("log"); ax.set_xlim(FLOOR, 150)
    ax.set_yticks(yp); ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_xlabel("% of stars flagged (should be 0)")
    from matplotlib.patches import Patch
    y_s2d2 = yp[[m for m, _, _ in METHOD_STYLE].index("S2D2")]
    ax.text(FLOOR * 1.4, y_s2d2 + .19, "0 (declines if Q $\\geq$ 0.7, else finds none)",
            va="center", fontsize=5.2)
    ax.legend(handles=[Patch(color="0.45", label="Poisson null, $n=8000$"),
                       Patch(facecolor="0.45", hatch="////", edgecolor="white",
                             label="ramp, dense quarter"),
                       Patch(facecolor="none", edgecolor="0.45",
                             label="S2D2 forced past its gate")],
              loc="upper center", bbox_to_anchor=(.42, -.2), fontsize=5.5,
              handlelength=1.4, ncol=1)
    ax.set_title("(a) no structure present", fontsize=7.5, loc="left")

    # (b) recovery F1 on the three benchmarks
    ax = axes[1]
    benches = [("clusters_uniform", "2D, uniform", "0.75"),
               ("clusters_ramp", "2D, on ramp", "0.45"),
               ("bench3d", "3D, Sco-Cen-like", "0.15")]
    w = .26
    for b, (bk, blab, shade) in enumerate(benches):
        for y, (m, _, col) in zip(yp, METHOD_STYLE):
            mm = C[bk]["methods"]
            forced = m == "S2D2" and bk != "bench3d"
            key = "S2D2 (forced)" if forced else m
            v = 100 * mm[key]["f1"]["mean"]
            kw = dict(facecolor="none", edgecolor=col, lw=.8) if forced else dict(color=col, alpha=[1, .65, .35][b])
            ax.barh(y + (1 - b) * w, v, w, **kw)
    ax.set_yticks(yp); ax.set_yticklabels([])
    ax.set_xlim(0, 100); ax.set_xlabel("F1 [%]")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="0.25", alpha=a, label=l) for a, l in
                       ((1, "2D, uniform"), (.65, "2D, on a ramp"), (.35, "3D, Sco-Cen-like"))]
              + [Patch(facecolor="none", edgecolor="0.3", label="S2D2 forced")],
              loc="upper center", bbox_to_anchor=(.5, -.2), fontsize=5.5,
              handlelength=1.4, ncol=2)
    ax.set_title("(b) recovering known clusters", fontsize=7.5, loc="left")

    # (c) Carina NW-SE gap, raw -> density-matched
    ax = axes[2]
    for y, (m, _, col) in zip(yp, METHOD_STYLE):
        g = C["carina"]["methods"][m]
        ax.plot([g["raw"], g["matched"]], [y, y], "-", color=col, lw=1.2)
        ax.plot(g["raw"], y, "o", color=col, ms=4, mfc="white", mew=1.1)
        ax.plot(g["matched"], y, "o", color=col, ms=4)
    ax.axvline(0, color="k", lw=.7)
    ax.set_yticks(yp); ax.set_yticklabels([])
    ax.set_xlabel("NW $-$ SE gap [points]")
    ax.plot([], [], "o", color="0.3", mfc="white", label="raw")
    ax.plot([], [], "o", color="0.3", label="density-matched")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), fontsize=5.5, ncol=2)
    ax.set_title("(c) Carina, NW vs SE", fontsize=7.5, loc="left")
    save(fig, "fig8_comparison")



def fig_cube():
    """Fig. 6 of the short paper: Sco-Cen and Orion at DR4 in a 3D box.

    Reads data/scocen_3d.json and data/orion_3d.json (scripts/export_3d.py).
    Detected stars are coloured by Lambda*, the rest are a faint grey haze. The
    box fits the detected stars: for Orion those within 25 pc of the four
    central groups (ONC, 25 Ori/OB1a, lambda Ori, sigma Ori), leaving out
    Monoceros and isolated detections, which would only stretch the scale;
    for Sco-Cen, whose groups fill the volume, the central 98%. The view looks
    across the mean line of sight.
    """
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the projection)
    from matplotlib.ticker import MaxNLocator
    import matplotlib.patheffects as pe
    S = {r: json.loads((DATA / f"{r}_3d.json").read_text()) for r in ("scocen", "orion")}
    GR = {"sigma": r"$\sigma$", "delta": r"$\delta$", "beta": r"$\beta$", "nu": r"$\nu$",
          "phi": r"$\phi$", "rho": r"$\rho$", "mu": r"$\mu$", "λ": r"$\lambda$", "σ": r"$\sigma$"}
    tex = lambda n: " ".join(GR.get(w, w) for w in n.split(" "))
    fig = plt.figure(figsize=(7.2, 3.6))
    for i, (reg, title) in enumerate([("scocen", "Sco-Cen, DR4"), ("orion", "Orion, DR4")]):
        st = np.asarray(S[reg]["stars"], float)
        P, lam, det = st[:, 3:6], st[:, 7], st[:, 9] > 0
        if reg == "orion":
            names = [g for g in S[reg]["groups"] if g["name"] != "Monoceros"]   # the central groups
            cen = np.array([g["xyz4"] for g in names])
            near = np.min(np.linalg.norm(P[:, None, :] - cen[None], axis=2), axis=1) < 25
            core = P[det & near]
            lo, hi = core.min(0), core.max(0)
        else:
            names = [g for g in sorted(S[reg]["groups"], key=lambda g: -g["n"]) if g["name"] != "nu Lup"][:5]
            lo = np.percentile(P[det], 1, axis=0); hi = np.percentile(P[det], 99, axis=0)
        pad = 0.06 * (hi - lo); lo, hi = lo - pad, hi + pad
        inb = np.all((P >= lo) & (P <= hi), axis=1)
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        f = inb & ~det
        ax.scatter(P[f, 0], P[f, 1], P[f, 2], color="0.75", s=0.2, alpha=0.25, linewidths=0,
                   depthshade=False, rasterized=True)
        o = np.argsort(lam); o = o[(inb & det)[o]]
        sc = ax.scatter(P[o, 0], P[o, 1], P[o, 2], c=lam[o], cmap="viridis", vmin=0, vmax=4,
                        s=2.0, alpha=0.9, linewidths=0, depthshade=False, rasterized=True)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(hi - lo)
        c = (lo + hi) / 2
        los = c / np.linalg.norm(c)
        side = np.cross(los, [0, 0, 1]); side /= np.linalg.norm(side)
        ax.view_init(elev=18, azim=np.degrees(np.arctan2(side[1], side[0])))
        L = 0.25 * np.min(hi - lo)
        start = c - 0.5 * np.min(hi - lo) * los
        if reg == "orion":                                   # above the groups, in the empty corner
            start = start + [0, 0, 0.3 * (hi[2] - lo[2])]
        ax.quiver(*start, *(-L * los), color="#e0a21b", linewidth=1.8, arrow_length_ratio=0.35)
        ax.text(*(start - 1.4 * L * los), "to Sun", color="#9a6a00", fontsize=7)
        for g in names:
            q = np.asarray(g["xyz4"], float)
            dz = -0.12 if g["name"] == "ONC" else 0.07       # ONC under its group, clear of 25 Ori
            ax.text(*(q + [0, 0, dz * (hi[2] - lo[2])]), tex(g["name"]), fontsize=7,
                    ha="center", zorder=10,
                    path_effects=[pe.withStroke(linewidth=2, foreground="white")])
        ax.set_title(title, fontsize=10, pad=0)
        ax.set_xlabel("X [pc]", fontsize=8, labelpad=-4); ax.set_ylabel("Y [pc]", fontsize=8, labelpad=-4)
        ax.set_zlabel("Z [pc]", fontsize=8, labelpad=-4)
        ax.tick_params(labelsize=6, pad=-2)
        ax.grid(False)
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.pane.set_facecolor((1, 1, 1, 0)); a.pane.set_edgecolor("0.6")
            a.set_major_locator(MaxNLocator(4))
    fig.subplots_adjust(left=0.0, right=0.87, bottom=0.02, top=0.95, wspace=0.05)
    cax = fig.add_axes([0.955, 0.25, 0.012, 0.5])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label(r"$\Lambda^*$ (detected stars)", fontsize=8); cb.ax.tick_params(labelsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(figure(f"fig10_cube.{ext}"), bbox_inches="tight", dpi=300 if ext == "png" else None)
    plt.close(fig)
    print("  wrote figures/fig10_cube.pdf/.png")

def main():
    J = json.loads((DATA / "results_3d.json").read_text())
    sc = Table.read(data("scocen_lodestar.ecsv"))
    orr = Table.read(data("orion_lodestar.ecsv"))
    print("building figures...")
    fig_calibration()
    fig_scocen(sc, J)
    fig_orion(orr, J)
    fig_depths(J)
    fig_los(sc, orr, J)
    fig_carina()
    fig_dr4()
    fig_cube()
    fig_comparison()
    fig_nullcal()
    print("done")


if __name__ == "__main__":
    main()
