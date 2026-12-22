"""
Figure for the disc-environment paper: the density effect across the primary
tests and every robustness check, as odds ratios per unit Lambda* (a factor 2
in local density) with 95% intervals.

A second figure shows the primary samples directly: disc fraction against
Lambda* relative to the mean of each star's stratum. A third explains the
problem (25 Ori on the sky, and what else could make discs rarer where Lambda*
is high), and a fourth separates age and environment (disc_age_env.py,
disc_ges.py).

A fifth shows the DR4 traceback of the Orion groups (disc_traceback.py), a
sixth the two kinematic populations of 25 Ori (disc_generations.py, disc_populations.py),
and a seventh scores every predictor out of sample: held-out log-likelihood gains within
subgroups, for subgroups left out of the fit and carried to another region
(disc_predictors.py, disc_unified_model.py, disc_review_checks.py, taurus_discs.py).
The census and statistics checks have their own figure (disc_checks.py).

    python scripts/disc_figures.py   -> figures/disc_{forest,fraction,problem,age_env,traceback,populations,scoreboard}.pdf/.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from lodestar.paths import DATA, figure


def load(name):
    return json.loads((DATA / name).read_text())


def rows():
    D, R, A = load("results_disc_density.json"), load("results_disc_robustness.json"), load("results_disc_age.json")
    F, FF = load("results_disc_fuv.json"), load("results_disc_fuv_full.json")
    SA, SC = load("results_disc_specage.json"), load("results_disc_scale.json")
    RV = load("results_disc_review.json")
    t = lambda r: (r["odds_ratio_per_lambda"], *r["or_ci95"])
    j = lambda r: (r["joint_or_lambda"], *r["joint_or_lambda_ci95"])
    sx = SA["simex_age_logg"]["sigma_u_0.15"]
    cov = SA["age_logg"]["covariate"]
    out = [
        ("Upper Sco", None, None),
        ("primary: infrared census (Luhman & Esplin)", t(D["upper_sco_luhman"]), "US"),
        ("full discs only", t(RV["upper_sco_full"]), "U"),
        (r"median $\Lambda^*$ over parallax resamplings", t(RV["upper_sco_lam_med"]), "U"),
        ("Orion", None, None),
        ("primary: isolated stars, group x colour x G", t(R["isolated"]["orion_groups"]), "O1"),
        (r"median $\Lambda^*$ over parallax resamplings", t(RV["orion_lam_med"]), "O"),
        ("+ WISE background stratum", t(R["background"]["orion_groups_strat_bg_err"]), "O"),
        ("low WISE background only", t(R["background"]["orion_groups_low_bg_err"]), "O"),
        ("clear lines of sight (map A0 <= 1)", t(F["extinction"]["map_a0_le_1.0"]), "O"),
        ("+ photometric age stratum", t(A["orion_age_strata"]), "O"),
        ("+ GSP-Phot age stratum", t(A["orion_gspphot_age_strata"]), "O"),
        ("+ far-UV (all stars, 3D)", j(FF["g0_3d"]["base"]), "O"),
        ("+ far-UV and age", j(FF["g0_3d"]["age"]), "O"),
        ("APOGEE subsample, + log g age", (cov["or_lambda"], *cov["or_lambda_ci95"]), "O"),
        ("APOGEE, SIMEX-corrected age", (sx["extrapolated_odds"], *sx["ci95"]), "O"),
        ("within 1-deg cells", t(SC["scale"]["1.0"]), "O"),
        ("within 2-deg cells", t(SC["scale"]["2.0"]), "O"),
        ("within 4-deg cells", t(SC["scale"]["4.0"]), "O"),
        ("within 8-deg cells", t(SC["scale"]["8.0"]), "O"),
        ("Sco-Cen, WISE flag", None, None),
        ("isolated stars (affected by blending, see text)", t(R["isolated"]["scocen_groups"]), "W"),
    ]
    return out


def main():
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    from matplotlib.transforms import blended_transform_factory
    rr = rows()
    col = {"US": "#1f6fb2", "U": "#8db8dd", "O1": "#c0392b", "O": "#e08a7e", "W": "0.55"}
    fig, ax = plt.subplots(figsize=(7.2, 0.26 * len(rr) + 0.7))
    y = np.arange(len(rr))[::-1]
    labels, ticks = [], []
    for yi, (lab, v, c) in zip(y, rr):
        ticks.append(yi)
        labels.append(lab)
        if v is None:
            continue
        o, lo, hi = v
        big = c in ("US", "O1")
        ax.plot([lo, hi], [yi, yi], color=col[c], lw=1.8 if big else 1.4)
        ax.plot(o, yi, "o" if big else "s", color=col[c], ms=6 if big else 4.5)
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for yi, (lab, v, c) in zip(y, rr):
        if v is not None:
            ax.text(1.02, yi, f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]", fontsize=7, va="center", transform=tr)
    ax.axvline(1.0, color="k", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xlim(0.18, 2.0)
    ax.xaxis.set_major_locator(FixedLocator([0.25, 0.5, 1.0, 2.0]))
    ax.xaxis.set_major_formatter(plt.FixedFormatter(["0.25", "0.5", "1", "2"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7.5)
    for t, (lab, v, c) in zip(ax.get_yticklabels(), rr):
        if v is None:
            t.set_fontweight("bold"); t.set_fontsize(8.5)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, len(rr) - 0.3)
    ax.set_xlabel(r"odds of a disc per unit $\Lambda^*$ (factor 2 in local density)", fontsize=8)
    ax.tick_params(axis="x", labelsize=7.5)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figure(f"disc_forest.{ext}"), dpi=250 if ext == "png" else None, bbox_inches="tight")
    print("wrote figures/disc_forest.pdf/.png")



def fraction():
    """Disc fraction against Lambda* relative to the stratum mean, both primary samples."""
    F = load("results_disc_review.json")["figure"]
    R, D = load("results_disc_robustness.json"), load("results_disc_density.json")
    meta = {"upper_sco": ("Upper Sco: infrared census", D["upper_sco_luhman"], "#1f6fb2"),
            "orion": ("Orion: WISE strong discs, isolated stars", R["isolated"]["orion_groups"], "#c0392b")}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, key in zip(axes, ("upper_sco", "orion")):
        title, r, c = meta[key]
        rows = F[key]
        x = np.array([q["x"] for q in rows])
        f = np.array([q["frac"] for q in rows])
        lo = np.array([q["lo"] for q in rows]); hi = np.array([q["hi"] for q in rows])
        ax.errorbar(x, 100 * f, yerr=[100 * (f - lo), 100 * (hi - f)], fmt="o", color=c, ms=5, capsize=2,
                    label="observed (95% Wilson)")
        ax.plot(x, [100 * q["expected"] for q in rows], "--", color="0.45", lw=1.2,
                label="no density effect")
        ax.plot(x, [100 * q["model"] for q in rows], "-", color=c, lw=1.4, alpha=0.8,
                label="stratified model")
        ax.set_title(title, fontsize=8.5)
        ax.text(0.97, 0.95, f"odds per unit $\\Lambda^*$: {r['odds_ratio_per_lambda']:.2f}\n"
                            f"[{r['or_ci95'][0]:.2f}, {r['or_ci95'][1]:.2f}]; {r['n']} stars, {r['n_disc']} discs",
                transform=ax.transAxes, ha="right", va="top", fontsize=7)
        ax.set_xlabel(r"$\Lambda^*$ minus the mean of its stratum", fontsize=8)
        ax.set_ylim(0, 100 * max(hi.max(), max(q["expected"] for q in rows)) * 1.35)
        ax.tick_params(labelsize=7.5)
        for side in ("right", "top"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("stars with a disc (%)", fontsize=8)
    axes[1].legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figure(f"disc_fraction.{ext}"), dpi=250 if ext == "png" else None, bbox_inches="tight")
    print("wrote figures/disc_fraction.pdf/.png")

RED, BLUE, GREY = "#c0392b", "#1f6fb2", "0.45"
NAMES = {"$\\lambda$ Ori": r"$\lambda$ Ori", "$\\sigma$ Ori": r"$\sigma$ Ori", "25 Ori/OB1a": "25 Ori", "ONC": "ONC"}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(figure(f"{name}.{ext}"), dpi=250 if ext == "png" else None, bbox_inches="tight")
    print(f"wrote figures/{name}.pdf/.png")


def box(ax, x, y, text, note=None, fc="white", ec="0.3", w=0.28, h=0.16, bold=False):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                fc=fc, ec=ec, lw=1.0, transform=ax.transAxes))
    two = "\n" in text
    dy = (0.045 if two else 0.028) if note else 0.0
    ax.text(x, y + dy, text, ha="center", va="center", fontsize=7.2, transform=ax.transAxes,
            fontweight="bold" if bold else "normal", linespacing=1.05)
    if note:
        ax.text(x, y - (0.05 if two else 0.035), note, ha="center", va="center", fontsize=5.8, color="0.3",
                transform=ax.transAxes, style="italic", linespacing=1.05)


def arrow(ax, a, b, color="0.55", lw=0.9, rad=0.0):
    ax.annotate("", xy=b, xytext=a, xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=1, shrinkB=1,
                                mutation_scale=8, connectionstyle=f"arc3,rad={rad}"))


def problem():
    """The problem: 25 Ori on the sky with its discs, and what else could make discs rarer where Lambda* is high."""
    from astropy.table import Table
    t = Table.read(DATA / "disc_orion_test_stars.ecsv")
    g = np.asarray(t["group"]).astype(str)
    k = g == "25 Ori/OB1a"
    l, b = np.asarray(t["l"], float)[k], np.asarray(t["b"], float)[k]
    lam, d = np.asarray(t["lam4"], float)[k], np.asarray(t["disc"], int)[k]
    fig = plt.figure(figsize=(7.2, 3.25))
    ax = fig.add_axes([0.065, 0.14, 0.32, 0.74])
    o = np.argsort(lam)
    sc = ax.scatter(l[o], b[o], c=lam[o], cmap="viridis", vmin=-1, vmax=4, s=7, lw=0)
    ax.scatter(l[d == 1], b[d == 1], s=46, facecolors="none", edgecolors=RED, lw=1.3)
    ax.set_xlim(*sorted(ax.get_xlim(), reverse=True))
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel(r"Galactic longitude $\ell$ (deg)", fontsize=7.5)
    ax.set_ylabel(r"Galactic latitude $b$ (deg)", fontsize=7.5)
    ax.tick_params(labelsize=7)
    ax.set_title(f"(a) 25 Ori: {k.sum()} test stars, {d.sum()} with a strong disc (red rings)", fontsize=7.5, loc="left")
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label(r"$\Lambda^*$ (log$_2$ density relative to surroundings)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6.5)

    dx = fig.add_axes([0.50, 0.03, 0.49, 0.90])
    dx.set_axis_off()
    dx.set_xlim(0, 1); dx.set_ylim(0, 1)
    dx.text(0.0, 1.0, "(b) Why fewer discs at high $\\Lambda^*$ need not mean encounters", fontsize=7.5, va="top",
            transform=dx.transAxes)
    L, D = (0.19, 0.47), (0.81, 0.47)
    box(dx, *L, "high $\\Lambda^*$", "denser than the\nsurroundings", fc="#eef3fa", ec=BLUE, bold=True, w=0.25, h=0.15)
    box(dx, *D, "fewer discs", "WISE strong discs,\ninfrared census", fc="#fbeceb", ec=RED, bold=True, w=0.25, h=0.15)
    arrow(dx, (L[0] + 0.13, L[1]), (D[0] - 0.13, D[1]), color=RED, lw=1.8)
    dx.text(0.5, 0.49, "encounters?", ha="center", va="bottom", fontsize=7.2, color=RED, transform=dx.transAxes)
    dx.text(0.5, 0.445, "the question", ha="center", va="top", fontsize=6, color=RED, transform=dx.transAxes, style="italic")
    top = [((0.16, 0.80), "group, mass,\nbrightness", "compared only\nwithin strata"),
           ((0.50, 0.80), "age", "log g, lithium,\ngamma, photometry"),
           ((0.84, 0.80), "far-UV from\nO stars", "computed for\nevery star")]
    for (x, y), name, note in top:
        box(dx, x, y, name, note, w=0.27, h=0.21)
        dx.text(x, y + 0.045, "", transform=dx.transAxes)
        arrow(dx, (x - 0.03, y - 0.105), (L[0] + (x - L[0]) * 0.25, L[1] + 0.075), rad=0.0)
        arrow(dx, (x + 0.03, y - 0.105), (D[0] + (x - D[0]) * 0.25, D[1] + 0.075), rad=0.0)
    box(dx, 0.5, 0.15, "census sensitivity", "blending, nebular background, extinction:\nrestricted samples", w=0.52, h=0.15)
    arrow(dx, (0.36, 0.225), (L[0] + 0.04, L[1] - 0.075))
    arrow(dx, (0.64, 0.225), (D[0] - 0.04, D[1] - 0.075))
    save(fig, "disc_problem")


def age_env():
    """Age or environment: (a) the age gradient with Lambda* from each indicator; (b) the effect against absolute density."""
    from astropy.table import Table
    AE, GE = load("results_disc_age_env.json"), load("results_disc_ges.json")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw=dict(width_ratios=[1.05, 1]))
    C = GE["combined"]
    rows = [("APOGEE log g", AE["age_budget"]["age_logg"]["gradient"]["n"], C["estimates"]["age_logg"]),
            ("photometric age", AE["age_budget"]["dM"]["gradient"]["n"], C["estimates"]["dM"]),
            (r"Gaia-ESO $\gamma$ index", GE["age_gamma"]["gradient"]["n"], C["estimates"]["age_gamma"]),
            ("combined", None, dict(dlogt=C["mean"], err=C["err"]))]
    sens = GE["sensitivity_tau_2p5"]
    for i, (name, n, e) in enumerate(rows):
        y = len(rows) - 1 - i
        last = name == "combined"
        a1.errorbar(e["dlogt"], y, xerr=1.96 * e["err"], fmt="D" if last else "o", color="0.1" if last else RED,
                    ms=5 if last else 4.5, capsize=2, lw=1.4 if last else 1.1)
        a1.text(-0.21, y, name + (f" ({n})" if n else ""), ha="right", va="center", fontsize=7,
                fontweight="bold" if last else "normal")
        a1.text(0.43, y, f"{np.exp(e['dlogt'] * sens):.2f}", ha="left", va="center", fontsize=7)
    need = C["needed"]
    a1.axvline(0, color="0.6", lw=0.8)
    a1.axvline(need, color=GREY, lw=1.2, ls="--")
    a1.text(need + 0.006, 3.55, "needed for age\nto explain it all", fontsize=6.3, color="0.3", va="top")
    a1.text(0.43, 3.35, "odds from\nage alone", fontsize=6.3, color="0.3", va="bottom")
    a1.set_xlim(-0.2, 0.42)
    a1.set_ylim(-0.6, 4.0)
    a1.set_yticks([])
    a1.set_xlabel(r"age gradient: dex of age per unit $\Lambda^*$", fontsize=7.5)
    a1.tick_params(labelsize=7)
    a1.set_title(f"(a) Are the dense parts old enough? Observed odds {AE['age_budget']['observed_or']:.2f}",
                 fontsize=7.5, loc="left", x=-0.55)
    for side in ("left", "right", "top"):
        a1.spines[side].set_visible(False)

    t = Table.read(DATA / "disc_orion_test_stars.ecsv")
    ni = np.asarray(t["niso"], float)
    G = AE["absolute_density"]["groups"]
    a2.axvspan(AE["tidal_threshold"], 4e5, color="0.9", lw=0)
    a2.text(1.4e4, 0.62, "tidal\ntruncation\nmatters\n(Winter et\nal. 2018)", fontsize=6.2, color="0.3", va="top")
    a2.axhline(1, color="0.6", lw=0.8, ls="--")
    gt = np.asarray(t["group"]).astype(str)
    for gg, r in G.items():
        v = ni[gt == gg]
        q1, q3 = np.percentile(v, [25, 75])
        x, (lo, hi) = r["median_niso"], r["or_ci95"]
        a2.errorbar(x, r["odds_ratio_per_lambda"], yerr=[[r["odds_ratio_per_lambda"] - lo], [hi - r["odds_ratio_per_lambda"]]],
                    xerr=[[x - q1], [q3 - x]], fmt="o", color=RED, ms=4.5, capsize=2, lw=1.0)
        side = {"$\\lambda$ Ori": "left", "25 Ori/OB1a": "left", "ONC": "right", "$\\sigma$ Ori": "right"}.get(gg, "right")
        a2.text(q1 * 0.8 if side == "left" else q3 * 1.25, r["odds_ratio_per_lambda"], NAMES.get(gg, gg), fontsize=6.8,
                va="center", ha="right" if side == "left" else "left")
    a2.plot(ni, np.full(len(ni), 0.165), "|", color="0.35", ms=5, alpha=0.25)
    a2.text(0.035, 0.185, "each test star", fontsize=6.2, color="0.35", va="bottom")
    a2.set_xscale("log"); a2.set_yscale("log")
    a2.set_xlim(0.03, 4e5); a2.set_ylim(0.15, 2.0)
    from matplotlib.ticker import NullFormatter
    a2.set_yticks([0.25, 0.5, 1, 2]); a2.set_yticklabels(["0.25", "0.5", "1", "2"])
    a2.yaxis.set_minor_formatter(NullFormatter())
    a2.set_xlabel(r"stellar density, upper bound (pc$^{-3}$)", fontsize=7.5)
    a2.set_ylabel(r"odds per unit $\Lambda^*$", fontsize=7.5)
    a2.tick_params(labelsize=7)
    a2.set_title("(b) Is the density high enough for encounters?", fontsize=7.5, loc="left")
    for side in ("right", "top"):
        a2.spines[side].set_visible(False)
    fig.tight_layout(w_pad=2.5)
    save(fig, "disc_age_env")


GROUP_COLOURS = {"ONC": "#257de0", "25 Ori/OB1a": "#f47230", "$\\lambda$ Ori": "#00b894", "$\\sigma$ Ori": "#f2a600"}


def traceback():
    """The DR4 traceback: (a) group sizes against time; (b) densities now, at the group's age and at their peak."""
    from astropy.table import Table
    TB, AE = load("results_disc_traceback.json"), load("results_disc_age_env.json")
    t = np.array(TB["times"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw=dict(width_ratios=[1, 1.1]))
    ages = {"ONC": 1.5, "25 Ori/OB1a": 8.0, "$\\lambda$ Ori": 5.0, "$\\sigma$ Ori": 3.0}
    nudge = {"ONC": 0.3, "25 Ori/OB1a": -0.3}
    for gg, r in TB["group_sizes"].items():
        c = GROUP_COLOURS[gg]
        y = np.array(r["size_pc"])
        a1.plot(t, y, color=c, lw=1.8)
        a = ages[gg]
        a1.plot(a, np.interp(a, t, y), "o", ms=6, mfc="white", mec=c, mew=1.6, zorder=3)
        a1.plot(r["t_min"], r["size_min"], "v", ms=5, color=c, zorder=3)
        a1.text(t[-1] + 0.15, y[-1] + nudge.get(gg, 0), NAMES.get(gg, gg), fontsize=6.8, va="center", color="0.15")
    a1.set_xlim(0, 11.6)
    a1.set_ylim(0, None)
    a1.set_xlabel("time before the present (Myr)", fontsize=7.5)
    a1.set_ylabel("median distance from the group centre (pc)", fontsize=7.5)
    a1.tick_params(labelsize=7)
    a1.plot([], [], "o", ms=5, mfc="white", mec="0.3", label="literature age")
    a1.plot([], [], "v", ms=5, color="0.3", label="smallest size")
    a1.legend(fontsize=6.3, frameon=False, loc="upper left")
    a1.set_title("(a) Traced back, 25 Ori and $\\lambda$ Ori contract", fontsize=7.5, loc="left")
    for side in ("right", "top"):
        a1.spines[side].set_visible(False)

    st = Table.read(DATA / "disc_orion_test_stars.ecsv")
    tb = Table.read(DATA / "disc_orion_traceback.ecsv")
    rows = [("now", np.asarray(tb["n_now"], float)), ("at the group's age", np.asarray(tb["n_age"], float)),
            ("highest along the track", np.asarray(tb["n_peak"], float))]
    a2.axvspan(AE["tidal_threshold"], 3e5, color="0.9", lw=0)
    a2.text(1.3e4, 2.55, "tidal\ntruncation\nmatters", fontsize=6.2, color="0.3", va="top")
    for i, (name, v) in enumerate(rows):
        y = len(rows) - 1 - i
        q = np.percentile(v, [5, 25, 50, 75, 95])
        a2.plot([q[0], q[4]], [y, y], color=RED, lw=1.0)
        a2.add_patch(plt.Rectangle((q[1], y - 0.17), q[3] - q[1], 0.34, fc="#fbeceb", ec=RED, lw=1.0))
        a2.plot([q[2], q[2]], [y - 0.17, y + 0.17], color=RED, lw=1.8)
        a2.plot(v.max(), y, "x", color=RED, ms=5)
        a2.text(0.035, y + 0.3, name, fontsize=6.8, va="bottom", color="0.15")
    a2.set_xscale("log")
    a2.set_xlim(0.03, 3e5)
    a2.set_ylim(-0.6, 2.75)
    a2.set_yticks([])
    a2.set_xlabel(r"stellar density, upper bound (pc$^{-3}$)", fontsize=7.5)
    a2.tick_params(labelsize=7)
    a2.set_title("(b) Unblended stars: 5-25-50-75-95% and maximum (x)", fontsize=7.5, loc="left")
    for side in ("left", "right", "top"):
        a2.spines[side].set_visible(False)
    fig.tight_layout(w_pad=2.0)
    save(fig, "disc_traceback")


def checks():
    """Could the census, the choice of scale or the population split manufacture the correlation?"""
    C = load("results_disc_checks.json")
    I, S, M, P = C["injection"], C["scale"], C["models"], C["populations"]
    COLD, WARM, ALL = "#257de0", "#f47230", "0.15"
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1, 1.05, 1.25]))
    for ax in (a1, a2, a3):
        ax.tick_params(labelsize=7)
        for side in ("right", "top"):
            ax.spines[side].set_visible(False)
    # (a) detection probability of injected discs against Lambda*, and Spitzer recovery
    q = I["quintiles"]
    x = [r["lam_within"] for r in q]
    a1.plot(x, [r["p_det"] for r in q], "-o", color=ALL, ms=3.5, lw=1.2, label="injected, all", zorder=3)
    a1.plot(x, [r["p_det_cold"] for r in q], "--", color=COLD, lw=1.0, label="injected, compact cluster")
    a1.plot(x, [r["p_det_warm"] for r in q], ":", color=WARM, lw=1.3, label="injected, extended population")
    cen = C["census"]
    xm = cen["lambda_tercile_medians_within"]
    for key, mk, lab in (("strong", "s", "Spitzer, optically thick disks"), ("any", "D", "Spitzer, all disks")):
        r = cen["by_lambda_tercile"][key]
        k = np.array([v[0] for v in r]); n = np.array([v[1] for v in r])
        f = k / n
        e = np.sqrt(f * (1 - f) / n + 1e-4)
        a1.errorbar(np.array(xm) + (0.04 if key == "any" else -0.04), f, yerr=e, fmt=mk, ms=3.5, mfc="white", color="0.45",
                    lw=0.8, capsize=0, label=lab)
    a1.set_ylim(0, 1.08)
    a1.set_xlabel(r"$\Lambda^*$ relative to the group mean", fontsize=7.5)
    a1.set_ylabel("fraction found by WISE", fontsize=7.5)
    a1.set_title("(a) disk detection against density", fontsize=7.5, loc="left")
    a1.legend(fontsize=5.6, frameon=False, loc="lower left")
    # (b) odds at fixed scales and with other constructions of the density
    rows = [(f"k = {k}", S["fixed_k"][k]["odds_ratio_per_lambda"], *S["fixed_k"][k]["or_ci95"]) for k in ("4", "8", "16", "32")]
    rows += [(r"$\Lambda^*$ (primary)", S["selected"]["odds"], *S["selected"]["ci95"]),
             ("tracers without\nthe tested stars", S["tracers_without_test_stars"]["odds_ratio_per_lambda"], *S["tracers_without_test_stars"]["or_ci95"]),
             ("random slope\nper group", M["random_effects"]["odds"], *M["random_effects"]["ci95"])]
    y = np.arange(len(rows))[::-1]
    for yi, (lab, o, lo, hi) in zip(y, rows):
        c = ALL if "primary" in lab else "0.4"
        a2.plot([lo, hi], [yi, yi], color=c, lw=1.1)
        a2.plot(o, yi, "o" if "primary" in lab else "s", color=c, ms=4 if "primary" in lab else 3.2)
    a2.axvline(1, color="0.6", lw=0.8, ls="--")
    a2.set_yticks(y)
    a2.set_yticklabels([r[0] for r in rows], fontsize=6.5)
    a2.set_xscale("log")
    a2.set_xticks([0.4, 0.6, 1.0, 1.5]); a2.set_xticklabels(["0.4", "0.6", "1", "1.5"])
    a2.set_xlabel(r"odds of a disk per unit $\Lambda$", fontsize=7.5)
    a2.set_title("(b) choice of scale and of tracers", fontsize=7.5, loc="left")
    # (c) population nulls
    scen = [("neither", "neither"), ("population only", "population\nonly"), ("density only", "density\nonly"), ("both", "both\n(fitted)")]
    tests = [("group", "groups", ALL), ("components", "components", "#7a5cc4"), ("warm", "extended only", WARM)]
    for i, (key, _) in enumerate(scen):
        for j, (t, lab, c) in enumerate(tests):
            r = P[key][t]
            xx = i + (j - 1) * 0.22
            a3.plot([xx, xx], r["ci95"], color=c, lw=1.1)
            a3.plot(xx, r["median"], "o", color=c, ms=3.5, label=lab if i == 0 else None)
    for j, (t, lab, c) in enumerate(tests):
        a3.axhline(P["observed"][t], color=c, lw=0.8, ls=(0, (4, 2)), alpha=0.8)
    a3.axhline(1, color="0.6", lw=0.6)
    a3.set_yscale("log")
    a3.set_yticks([0.3, 0.4, 0.6, 1.0, 1.5]); a3.set_yticklabels(["0.3", "0.4", "0.6", "1", "1.5"])
    a3.set_xticks(range(len(scen)))
    a3.set_xticklabels([s[1] for s in scen], fontsize=6.3)
    a3.set_ylabel(r"odds per unit $\Lambda^*$ (simulated)", fontsize=7.5)
    a3.set_xlabel("simulated disks depend on", fontsize=7.5)
    a3.set_title("(c) what the population split returns", fontsize=7.5, loc="left")
    a3.plot([], [], color="0.3", lw=0.8, ls=(0, (4, 2)), label="observed")
    a3.legend(fontsize=5.6, frameon=False, loc="lower left", ncol=1, handlelength=1.2)
    a3.set_xlim(-0.5, 3.5)
    a3.set_ylim(0.28, 1.6)
    fig.tight_layout(w_pad=1.2)
    save(fig, "disc_checks")


def populations():
    """25 Ori: the cold and the warm kinematic populations, in velocity and on the sky, with the discs."""
    from astropy.table import Table
    GN = load("results_disc_generations.json")["velocity_populations"]["cold_vs_hot"]["25 Ori/OB1a"]
    t = Table.read(DATA / "disc_orion_components.ecsv")
    t = t[np.asarray(t["grp_all"]).astype(str) == "25 Ori/OB1a"]
    vc = np.asarray(t["vcomp"]).astype(str)
    cold = vc == "25 Ori/OB1a|cold"
    warm = np.isin(vc, ["25 Ori/OB1a|mid", "25 Ori/OB1a|hot"])
    disc = np.asarray(t["disc"], int) == 1
    vx, vy = np.asarray(t["vx"], float), np.asarray(t["vy"], float)
    vx, vy = vx - np.median(vx[cold | warm]), vy - np.median(vy[cold | warm])
    l, b = np.asarray(t["l"], float), np.asarray(t["b"], float)
    COLD, WARM = "#257de0", "#f47230"
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1, 1.15, 1]))
    for ax, x, y in ((a1, vx, vy), (a2, l, b)):
        ax.scatter(x[warm], y[warm], s=6, color=WARM, lw=0, alpha=0.7)
        ax.scatter(x[cold], y[cold], s=6, color=COLD, lw=0, alpha=0.8)
        ax.scatter(x[disc & (cold | warm)], y[disc & (cold | warm)], s=40, facecolors="none", edgecolors="0.1", lw=1.1)
        ax.tick_params(labelsize=7)
        for side in ("right", "top"):
            ax.spines[side].set_visible(False)
    a1.set_xlim(-4.5, 4.5); a1.set_ylim(-4.5, 4.5); a1.set_aspect("equal")
    a1.set_xlabel("tangential velocity, x (km/s)", fontsize=7.5)
    a1.set_ylabel("tangential velocity, y (km/s)", fontsize=7.5)
    a1.set_title("(a) 25 Ori in velocity", fontsize=7.5, loc="left")
    a1.text(-4.3, 4.2, f"compact cluster: {GN['cold_discs']} disks / {GN['cold_n']}", fontsize=6.3, color="0.15", va="top")
    a1.text(-4.3, 3.4, f"extended population: {GN['hot_discs']} / {GN['hot_n']}", fontsize=6.3, color="0.15", va="top")
    a2.set_xlim(*sorted(a2.get_xlim(), reverse=True))
    a2.set_aspect("equal", adjustable="datalim")
    a2.set_xlabel(r"Galactic longitude $\ell$ (deg)", fontsize=7.5)
    a2.set_ylabel(r"Galactic latitude $b$ (deg)", fontsize=7.5)
    a2.set_title("(b) the same stars on the sky", fontsize=7.5, loc="left")
    a2.scatter([], [], s=12, color=COLD, label=f"kinematically cold (median $\\Lambda^*$ {GN['cold_lam_med']:+.1f})")
    a2.scatter([], [], s=12, color=WARM, label=f"kinematically hotter ({GN['hot_lam_med']:+.1f})")
    a2.scatter([], [], s=40, facecolors="none", edgecolors="0.1", label="disk (W1$-$W2 excess)")
    a2.legend(fontsize=6.0, frameon=False, loc="upper left")
    OR = load("results_disc_origins.json")["origin"]["25 Ori/OB1a"]
    e = Table.read(DATA / "disc_25ori_expansion.ecsv")
    r_, v_ = np.asarray(e["rdist_pc"], float), np.asarray(e["vout_kms"], float)
    d_ = np.asarray(e["disc"], int) == 1
    a3.scatter(r_, v_, s=5, color=WARM, lw=0, alpha=0.6)
    a3.scatter(r_[d_], v_[d_], s=34, facecolors="none", edgecolors="0.1", lw=1.0)
    xx = np.linspace(0, np.percentile(r_, 99), 50)
    a3.plot(xx, OR["expansion_rate_per_myr"] * xx / 1.0227, color="0.2", lw=1.2)
    a3.axhline(0, color="0.6", lw=0.8, ls="--")
    a3.set_xlim(0, np.percentile(r_, 99)); a3.set_ylim(-3, 8)
    a3.set_xlabel("distance from the compact cluster (pc)", fontsize=7.5)
    a3.set_ylabel("outward velocity (km/s)", fontsize=7.5)
    a3.set_title("(c) the hotter stars move outwards", fontsize=7.5, loc="left")
    a3.text(0.03, 0.97, f"expansion age {OR['expansion_age_myr']:.1f} Myr", transform=a3.transAxes, fontsize=6.3, va="top", color="0.15")
    a3.tick_params(labelsize=7)
    for side in ("right", "top"):
        a3.spines[side].set_visible(False)
    fig.tight_layout(w_pad=1.5)
    save(fig, "disc_populations")


def scoreboard():
    """Every predictor scored out of sample: held-out log-likelihood gains (nats) within subgroups over sky
    blocks (Table 1 and the joint model), for subgroups left out of the fit, and for relations carried to
    another region. Thick bars: +-1.96 standard errors from the per-star differences; thin bars: 95% from
    resampling the sky blocks (a) or the subgroups (b, c)."""
    PR = load("results_disc_predictors.json")
    UM = load("results_disc_unified.json")
    RC = load("results_disc_review_checks.json")
    TR = load("results_taurus.json")
    SC = load("results_scocen_discs.json") if (DATA / "results_scocen_discs.json").exists() else None
    ORI, USC, TAU = RED, BLUE, "#2e8b57"
    MK = {ORI: "o", USC: "s", TAU: "D"}
    q = [("lam", r"$\Lambda^*$ (density contrast)"), ("n_now", "absolute density"),
         ("n_age", "density at the group's age"), ("n_peak", "highest density on the track"),
         ("E_rho", "density integrated on the track"), ("tau", "expected encounters (<100 au)"),
         ("fuv_now", "present FUV field"), ("fuv_dose", "FUV flux integrated to the group's age"),
         ("age", "photometric age")]
    gain = lambda c: (c["delta"], c["se"])

    def bar(ax, y, d, se, ci, col):
        ax.plot([d - 1.96 * se, d + 1.96 * se], [y, y], color=col, lw=2.6, solid_capstyle="butt", zorder=2)
        if ci is not None:
            ax.plot(ci, [y, y], color=col, lw=0.9, zorder=2)
        ax.plot(d, y, MK[col], color=col, ms=4.6, mec="white", mew=0.6, zorder=3)

    def style(ax, labels, title):
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=6.8)
        ax.set_ylim(len(labels) - 0.4, -0.6)
        ax.axvline(0, color="0.55", lw=0.8, ls="--", zorder=1)
        ax.tick_params(axis="x", labelsize=7)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, fontsize=7.5, loc="left")
        for side in ("right", "top", "left"):
            ax.spines[side].set_visible(False)

    fig = plt.figure(figsize=(7.2, 3.9 if SC else 3.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], height_ratios=[5.6, 3.6] if SC else [4.4, 2.6], wspace=0.95,
                          hspace=0.75)
    a1, a2, a3 = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])

    # (a) within known subgroups, over held-out 1-degree sky blocks
    labels = [lab for _, lab in q] + [r"encounters, FUV added to $\Lambda^*$", r"$\Lambda^*$, Kounkel subgroups"]
    for i, (k, _) in enumerate(q):
        for reg, col, dy in (("Orion", ORI, -0.17), ("Upper Sco", USC, 0.17)):
            r = PR[reg]["rows"].get(k)
            if r is None or (reg == "Upper Sco" and k == "age"):   # not usable there (Table 1, note a)
                continue
            bar(a1, i + dy, r["cv_gain"], r["cv_se"], r["cv_block_ci"], col)
    n = len(q)
    a1.axhline(n - 0.5, color="0.8", lw=0.6)
    bar(a1, n, *gain(UM["P1"]), UM["P1"]["block_ci"], ORI)
    bar(a1, n + 1, *gain(RC["kounkel_all_members"]["spatial_B_vs_A"]), None, ORI)
    style(a1, labels, "(a) within groups: cross-validation over sky cells")
    a1.text(1.0, n - 0.62, "joint model, Orion", fontsize=6.0, color="0.35", ha="right", va="bottom",
            transform=a1.get_yaxis_transform())
    a1.set_xlabel(r"$\Delta\ln\mathcal{L}$ (cross-validated)", fontsize=7.5)

    # (b) subgroups left out of the fit: their stars predicted without any of their disc labels
    AG = RC["ages"]["same_footing"]
    rows_b = [("Orion: subgroup age", UM["loso"]["Orion-K"]["age"], ORI),
              (r"Orion: $\Lambda^*$", AG["Lambda* vs none"], ORI),
              (r"Orion: $\Lambda^*$ added to age", UM["P2"]["Orion-K"], ORI),
              ("Taurus: subgroup age", TR["T2"], TAU)]
    if SC:
        rows_b += [("Sco-Cen: subgroup age", SC["S1"], USC), (r"Sco-Cen: $\Lambda^*$ added to age", SC["S3"], USC)]
    for i, (_, c, col) in enumerate(rows_b):
        bar(a2, i, *gain(c), c["boot_ci"], col)
    style(a2, [lab for lab, _, _ in rows_b], "(b) subgroups left out of the fit")

    # (c) a relation fitted in Orion, applied as a fixed term in another region
    rows_c = [(r"Orion $\Lambda^*$ slope $\to$ Upper Sco", UM["transfer"]["Orion-L -> Upper Sco"]["B"], USC, None),
              (r"Orion age slope $\to$ Taurus", TR["T3"], TAU, TR["T3"]["boot_ci"])]
    if SC:
        rows_c += [(r"Orion age slope $\to$ Sco-Cen", SC["S2"], USC, SC["S2"]["boot_ci"]),
                   (r"Orion $\Lambda^*$ slope $\to$ Sco-Cen", SC["S5"], USC, SC["S5"]["block_ci"])]
    for i, (_, c, col, ci) in enumerate(rows_c):
        bar(a3, i, *gain(c), ci, col)
    style(a3, [lab for lab, _, _, _ in rows_c], "(c) Orion's slope applied to another region")
    a3.set_xlabel(r"$\Delta\ln\mathcal{L}$ (cross-validated)", fontsize=7.5)
    if SC:                                                     # Sco-Cen's gains are ~100 nats: linear within +-10
        for ax, ticks in ((a2, (-10, 0, 10, 100)), (a3, (-50, -10, 0, 10, 100))):
            ax.set_xscale("symlog", linthresh=10, linscale=1.2)
            ax.set_xticks(ticks)
            ax.set_xticklabels([str(x) for x in ticks])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        a2.text(1.0, -0.36, "linear within $\\pm$10, logarithmic beyond", transform=a2.transAxes, fontsize=5.8,
                color="0.35", ha="right", va="top")

    hs = [plt.Line2D([], [], color=c, marker=MK[c], ls="", ms=4.6, mec="white", mew=0.6) for c in (ORI, USC, TAU)]
    hs += [plt.Line2D([], [], color="0.3", lw=2.6), plt.Line2D([], [], color="0.3", lw=0.9)]
    fig.legend(hs, ["Orion", "Upper Sco / Sco-Cen" if SC else "Upper Sco", "Taurus", r"$\pm1.96$ s.e. (per star)",
                    "95%, resampling sky cells or subgroups"],
               loc="lower center", ncol=5, fontsize=6.3, frameon=False, bbox_to_anchor=(0.5, -0.04),
               handlelength=1.6, columnspacing=1.2)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.93, bottom=0.2)
    save(fig, "disc_scoreboard")



def reversal():
    """The density-disc correlation reverses sign between regions, as their age structure predicts.
    (a) disc fraction in quintiles of Lambda*, relative to each region's mean; (b) observed odds per sd of Lambda*
    (colour strata only) against the odds that the subgroup ages alone predict (disc_synthesis.py)."""
    S = load("results_disc_synthesis.json")
    ORI, USC, TAU = RED, BLUE, "#2e8b57"
    style = {"Orion": (ORI, "o"), "Upper Sco": (USC, "s"), "Sco-Cen": (USC, "s"), "Taurus": (TAU, "D")}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1, 1.05], wspace=0.32))
    for name, off in (("Orion", -0.08), ("Taurus", 0.0), ("Sco-Cen", 0.08)):
        col, mk = style[name]
        b = S["quintiles"][name]["bins"]
        x = np.array([v["q"] for v in b]) + off
        y = np.array([v["rel"] for v in b])
        lo, hi = np.array([v["rel_lo"] for v in b]), np.array([v["rel_hi"] for v in b])
        a1.plot(x, y, "-", color=col, lw=1.2, alpha=0.8)
        a1.errorbar(x, y, yerr=[y - lo, hi - y], fmt=mk, color=col, ms=4.6, mec="white", mew=0.6, capsize=0, lw=0.9)
        a1.text(5.25, y[-1] * {"Taurus": 1.22}.get(name, 1.0), f"{name}\n({100 * S['quintiles'][name]['base']:.0f}% disks)",
                color="0.15", fontsize=6.5, va="center")
    a1.axhline(1, color="0.6", lw=0.8, ls="--")
    a1.set_yscale("log")
    a1.set_yticks([0.25, 0.5, 1, 2, 4])
    a1.set_yticklabels(["0.25", "0.5", "1", "2", "4"])
    a1.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a1.set_xlim(0.6, 6.3)
    a1.set_xticks([1, 2, 3, 4, 5])
    a1.set_xticklabels(["lowest", "2", "3", "4", "highest"])
    a1.set_xlabel(r"$\Lambda^*$ quintile (density contrast)", fontsize=7.5)
    a1.set_ylabel("disk fraction / region mean", fontsize=7.5)
    a1.set_title("(a) where the disks are", fontsize=7.5, loc="left")
    lim = (0.33, 3.0)
    a2.axhspan(lim[0], 1, xmin=0, xmax=1, color="0.96", lw=0)
    a2.plot(lim, lim, color="0.55", lw=0.9, ls=":")
    a2.axhline(1, color="0.6", lw=0.8, ls="--")
    a2.axvline(1, color="0.6", lw=0.8, ls="--")
    nudge = {"Orion": (0.97, 1.0, "right"), "Upper Sco": (1.03, 0.9, "left"), "Taurus": (1.03, 0.9, "left"),
             "Sco-Cen": (0.97, 1.0, "right")}
    for name, v in S["regions"].items():
        col, mk = style[name]
        x, y, (lo, hi) = v["predicted"], v["odds"], v["ci_block"]
        a2.plot([x, x], [lo, hi], color=col, lw=1.1)
        a2.plot(x, y, mk, color=col, ms=5.5, mec=col if v["fixed_in_advance"] else col,
                mfc=col if v["fixed_in_advance"] else "white", mew=1.2)
        a2.text(x * nudge[name][0], y * nudge[name][1], name, fontsize=6.6, color="0.15", va="center", ha=nudge[name][2])
    for ax in (a2,):
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(0.7, 1.7); ax.set_ylim(*lim)
        ax.set_xticks([0.7, 1, 1.5]); ax.set_xticklabels(["0.7", "1", "1.5"])
        ax.set_yticks([0.5, 1, 2]); ax.set_yticklabels(["0.5", "1", "2"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a2.text(0.72, 0.36, "fewer disks where dense", fontsize=6.0, color="0.4", va="bottom")
    a2.text(0.72, 2.75, "more disks where dense", fontsize=6.0, color="0.4", va="top")
    a2.set_xlabel(r"odds ratio per sd of $\Lambda^*$ predicted from subgroup ages", fontsize=7.5)
    a2.set_ylabel(r"observed odds ratio per sd of $\Lambda^*$", fontsize=7.5)
    a2.set_title("(b) what the ages predict", fontsize=7.5, loc="left")
    a2.plot([], [], "s", color="0.3", mfc="0.3", ms=5, label="prediction specified in advance")
    a2.plot([], [], "s", color="0.3", mfc="white", mew=1.2, ms=5, label="computed afterwards")
    a2.legend(fontsize=6.0, frameon=False, loc="lower right", handletextpad=0.3)
    for ax in (a1, a2):
        ax.tick_params(labelsize=7)
        for side in ("right", "top"):
            ax.spines[side].set_visible(False)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.17)
    save(fig, "disc_reversal")


SKY_HIPS = "CDS/P/DSS2/color"              # DSS2 colour (STScI/NASA; coloured and HEALPix-tiled by CDS), via CDS hips2fits


def sky_image(name, l0, b0, width, height, npx):
    """A sky image in Galactic plate carree (CAR, reference latitude 0, so pixels are linear in l and b), cached in
    data/sky_dss2_<name>.jpg. Returns the image and its extent (l_left, l_right, b_bottom, b_top), l increasing to the left."""
    import urllib.parse, urllib.request
    from matplotlib.image import imread
    f = DATA / f"sky_dss2_{name}.jpg"
    scale = width / npx
    ny = int(round(height / scale))
    if not f.exists():
        wcs = {"NAXIS": 2, "NAXIS1": npx, "NAXIS2": ny, "CTYPE1": "GLON-CAR", "CTYPE2": "GLAT-CAR",
               "CRVAL1": l0 % 360, "CRVAL2": 0.0, "CRPIX1": npx / 2 + 0.5, "CRPIX2": ny / 2 + 0.5 - b0 / scale,
               "CDELT1": -scale, "CDELT2": scale, "CUNIT1": "deg", "CUNIT2": "deg"}
        q = urllib.parse.urlencode({"hips": SKY_HIPS, "wcs": json.dumps(wcs), "format": "jpg"})
        req = urllib.request.Request("https://alasky.cds.unistra.fr/hips-image-services/hips2fits?" + q,
                                     headers={"User-Agent": "lodestar-figures"})
        f.write_bytes(urllib.request.urlopen(req, timeout=300).read())
    img = imread(str(f))
    return img, (l0 + width / 2, l0 - width / 2, b0 - ny * scale / 2, b0 + ny * scale / 2)


def lb(t):
    X, Y, Z = (np.ma.filled(np.ma.asarray(t[c], float), np.nan) for c in "XYZ")
    l = (np.degrees(np.arctan2(Y, X)) + 180) % 360 - 180
    return l, np.degrees(np.arcsin(Z / np.sqrt(X ** 2 + Y ** 2 + Z ** 2)))


def regions():
    """The three regions on the sky: members coloured by the age of their subgroup, discs circled."""
    from astropy.table import Table
    from matplotlib import patheffects as pe
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    rc = matplotlib.rcParams.copy()
    import disc_independent_groups as dig                       # these imports change the plotting style;
    import disc_unified_model as um_                            # keep the paper's
    import scocen_exposure as se_
    matplotlib.rcParams.update(rc)
    cmap =LinearSegmentedColormap.from_list("age", ["#8ee8ff", "#7fb3ff", "#c9a0ff", "#ff9ec4", "#ffb070", "#ffd84d"])
    norm = LogNorm(1.2, 15)
    halo = [pe.withStroke(linewidth=2.2, foreground="black", alpha=0.8)]

    def panel(ax, img, ext, l, b, age, disc, title, labels):
        ax.imshow(np.clip(img.astype(float) / 255 * 0.85, 0, 1), extent=ext, origin="upper", interpolation="bilinear")
        ok = np.isfinite(age)
        ax.scatter(l[~ok], b[~ok], s=0.6, color="0.65", lw=0, alpha=0.5, rasterized=True)
        sc = ax.scatter(l[ok], b[ok], s=1.6, c=age[ok], cmap=cmap, norm=norm, lw=0, alpha=0.9, rasterized=True)
        ax.scatter(l[disc], b[disc], s=9, facecolors="none", edgecolors="white", lw=0.45, alpha=0.9, rasterized=True)
        for text, x, y in labels:
            ax.text(x, y, text, color="white", fontsize=6.6, ha="center", va="center", path_effects=halo)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        ax.set_title(title, fontsize=7.5, loc="left")
        ax.set_xlabel(r"Galactic longitude $\ell$ (deg)", fontsize=7)
        ax.set_ylabel(r"$b$ (deg)", fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v % 360:.0f}"))
        return sc

    # Sco-Cen: all SigMA members with the Ratzenboeck et al. (2023b) ages; WISE strong discs
    s = Table.read(DATA / "disc_env_scocen.ecsv")
    ls, bs = lb(s)
    ages = se_.group_ages()
    ags = np.array([ages.get(x, np.nan) for x in np.asarray(s["group"]).astype(str)])
    w = Table.read(DATA / "wise_discs_scocen.ecsv")
    dset = set(np.asarray(w["dr4_source_id"], np.int64)[np.asarray(w["disc12"]) == 1])
    ds = np.array([int(i) in dset for i in np.asarray(s["dr4_source_id"], np.int64)])
    # Orion: all members; Kounkel et al. (2018) subgroup ages where a star is a member; WISE strong discs
    o = Table.read(DATA / "disc_env_orion.ecsv")
    lo_, bo_ = lb(o)
    lo_ = lo_ % 360
    k = dig.sample()
    ka = um_.kounkel_ages()
    kmap = dict(zip(np.asarray(k["dr4_source_id"], np.int64), np.asarray(k["kgroup"]).astype(str)))
    ago = np.array([10 ** ka[kmap[int(i)]] if kmap.get(int(i)) in ka else np.nan for i in np.asarray(o["dr4_source_id"], np.int64)])
    wo = Table.read(DATA / "wise_discs_orion.ecsv")
    doset = set(np.asarray(wo["dr4_source_id"], np.int64)[np.asarray(wo["disc12"]) == 1])
    do = np.array([int(i) in doset for i in np.asarray(o["dr4_source_id"], np.int64)])
    # Taurus: Krolikowski et al. (2021) members and ages; Esplin & Luhman (2019) discs
    t = Table.read(DATA / "taurus_inputs.ecsv")
    lt = np.ma.filled(np.ma.asarray(t["l"], float), np.nan)
    bt = np.ma.filled(np.ma.asarray(t["b"], float), np.nan)
    agt = np.where(np.asarray(t["in_group"], bool), np.ma.filled(np.ma.asarray(t["age_myr"], float), np.nan), np.nan)
    dt_ = np.asarray(t["disc"], int) == 1

    fig = plt.figure(figsize=(7.2, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1], width_ratios=[1.15, 1], hspace=0.28, wspace=0.22)
    a1, a2, a3 = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    img, ext = sky_image("scocen", -30.5, 5.0, 81.0, 50.0, 1800)
    sc = panel(a1, img, ext, ls, bs, ags, ds, "(a) Sco-Cen", [
        (r"$\rho$ Oph", -6.5, 18.5), ("Upper Sco", -9.0, 25.5), ("Lupus", -21.0, 12.5), ("UCL", -27.0, 23.0),
        ("LCC", -54.0, 6.5), ("CrA", 5.5, -15.5), ("Cham", -62.5, -18.5)])
    img, ext = sky_image("orion", 203.5, -15.0, 28.0, 25.0, 1200)
    panel(a2, img, ext, lo_, bo_, ago, do, "(b) Orion", [
        ("ONC", 209.0, -21.3), ("25 Ori", 201.0, -20.4), (r"$\lambda$ Ori", 195.0, -9.6), (r"$\sigma$ Ori", 206.8, -15.0)])
    img, ext = sky_image("taurus", 175.0, -15.5, 21.0, 19.0, 1000)
    panel(a3, img, ext, lt, bt, agt, dt_, "(c) Taurus", [("L1495", 169.5, -14.0), ("L1551", 178.9, -20.9)])
    cax = fig.add_axes([0.32, 0.035, 0.4, 0.012])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_ticks([1.5, 2, 3, 5, 8, 12])
    cb.set_ticklabels(["1.5", "2", "3", "5", "8", "12"])
    cb.ax.tick_params(labelsize=6.5)
    cb.ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    cb.set_label("subgroup age (Myr); grey: no subgroup age; white circles: disks", fontsize=7)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.965, bottom=0.12)
    save(fig, "disc_regions")

if __name__ == "__main__":
    main()
    fraction()
    problem()
    age_env()
    traceback()
    populations()
    scoreboard()
    reversal()
    regions()
    checks()
