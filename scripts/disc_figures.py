"""
Figure for the disc-environment paper: the density effect across the primary
tests and every robustness check, as odds ratios per unit Lambda* (a factor 2
in local density) with 95% intervals.

A second figure shows the primary samples directly: disc fraction against
Lambda* relative to the mean of each star's stratum.

    python scripts/disc_figures.py   -> figures/disc_forest.pdf/.png, figures/disc_fraction.pdf/.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

if __name__ == "__main__":
    main()
    fraction()
