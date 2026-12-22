"""
Figures of the A&A version of the disk paper that are new after the first submission:

  disc_scales     the four subgroup-level tests on every age scale (Table tab:scales)
  disc_scocen_pred observed against predicted disk fractions of the left-out Sco-Cen subgroups, without ages and
                  with Orion's age relation applied without refitting (literature ages)
  disc_agree      agreement between age methods in each region considered

    python scripts/disc_aa_figures.py   -> figures/disc_{scales,scocen_pred,agree}.{pdf,png}

If a manuscript checkout exists (LODESTAR_PAPER, or ../lodestar-paper next to this repository), the PDFs are also
copied to its disc-aa/figures/.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import shutil
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lodestar.paths import DATA, ROOT, figure

INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"xtick.top": False, "ytick.right": False, "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif", "pdf.fonttype": 42})
NAMES = []


def save(fig, name):
    for ax in fig.axes:
        ax.tick_params(top=False, right=False)
    for ext in ("pdf", "png"):
        fig.savefig(figure(f"{name}.{ext}"), dpi=250 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    NAMES.append(name)


def load(name):
    return json.loads((DATA / name).read_text())


# ------------------------------------------------------------------ the tests on every age scale

def scales():
    R = load("results_disc_age_scales.json")
    S = {"P": "PARSEC", "B": "BHAC15", "S0": "SPOTS"}
    rows = [("literature", R["literature"], False)]
    for s in ("P", "B", "S0"):
        rows += [(f"{S[s]} BP$-$RP", R[f"{s} bp_rp"], False), (f"{S[s]} G$-$RP", R[f"{s} g_rp"], False),
                 (f"{S[s]} joint", R["second_pass"][f"{s} joint"], False)]
    rows += [(f"{S[s]} HR (Orion)", R["second_pass"][f"{s} hr"], True) for s in ("P", "B", "S0")]
    rows.append(("expansion", R["expansion"], False))
    y = np.arange(len(rows))[::-1]
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 3.4), sharey=True, gridspec_kw=dict(wspace=0.08))
    titles = ["(a) Orion: ages", "(b) Sco-Cen: ages", "(c) Sco-Cen: Orion\nrelation, not refitted",
              "(d) Sco-Cen: density\nbeyond age"]
    for k, ax in enumerate(axs):
        ax.axvline(0, color=INK2, lw=0.6)
        for yi, (lab, v, hr) in zip(y, rows):
            if k == 0:
                d, p = v["orion"]["S1"]["delta"], v["orion"]["S1"]["perm"]["p"]
                ok = p < 0.05
                ax.plot(d, yi, "o", ms=4.5, mfc=BLUE if ok else "white", mec=BLUE, mew=1.0)
            elif k == 1:
                if hr:
                    continue
                d, p = v["scocen"]["S1"]["delta"], v["scocen"]["S1"]["perm"]["p"]
                ax.plot(d, yi, "o", ms=4.5, mfc=BLUE if p < 0.05 else "white", mec=BLUE, mew=1.0)
            else:
                key = "S2" if k == 2 else "S3"
                if k == 3 and hr:
                    continue
                c = v["scocen"][key]
                ok = c["boot_ci"][0] > 0
                ax.plot(c["boot_ci"], [yi, yi], color=BLUE, lw=1.2, solid_capstyle="round")
                ax.plot(c["delta"], yi, "o", ms=4.5, mfc=BLUE if ok else "white", mec=BLUE, mew=1.0, zorder=3)
        ax.set_title(titles[k], loc="left", fontsize=7.5)
        ax.set_xlabel(r"$\Delta\ln\mathcal{L}$")
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for yy in (y[0] - 0.5, y[3] - 0.5, y[6] - 0.5, y[9] - 0.5, y[12] - 0.5):
            ax.axhline(yy, color=GRID, lw=0.5)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([r[0] for r in rows])
    axs[0].set_ylim(-0.7, len(rows) - 0.3)
    save(fig, "disc_scales")


# ------------------------------------------------------------------ Sco-Cen predictions per left-out subgroup

def scocen_pred():
    import disc_unified_model as um
    import scocen_discs as scd
    beta = scd.load_json("results_scocen_discs_inputs.json")["beta_age_orion_per_dex"]
    t = scd.load()
    ds = um.DataSet(t, "Sco-Cen")
    with Pool(4) as pool:
        L = scd.loso_all(ds, beta, pool)
    y = ds.y
    prob = {k: np.where(y == 1, np.exp(v), 1 - np.exp(v)) for k, v in L.items()}
    J = len(ds.groups)
    obs = np.array([y[ds.gid == j].mean() for j in range(J)])
    n = np.array([(ds.gid == j).sum() for j in range(J)])
    k = np.array([y[ds.gid == j].sum() for j in range(J)])
    z = 1.96
    centre = (k + z ** 2 / 2) / (n + z ** 2)
    half = z * np.sqrt(k * (n - k) / n + z ** 2 / 4) / (n + z ** 2)
    lo, hi = centre - half, centre + half
    pr0 = np.array([prob["A0"][ds.gid == j].mean() for j in range(J)])
    pro = np.array([prob["A0+Orion age"][ds.gid == j].mean() for j in range(J)])
    fig, ax = plt.subplots(figsize=(3.46, 3.3))
    m = 0.9
    for a in (ax.set_xscale, ax.set_yscale):
        a("function", functions=(np.sqrt, np.square))
    ticks = [0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.plot(np.linspace(0, m, 200), np.linspace(0, m, 200), color=INK2, lw=0.8, ls=(0, (3, 2)))
    for j in range(J):
        ax.plot([pro[j], pro[j]], [lo[j], hi[j]], color=BLUE, lw=0.6, alpha=0.6)
    ax.plot(pr0, obs, "o", ms=4, mfc="white", mec=INK2, mew=0.9, label="no age (colour and subgroup scatter only)")
    ax.plot(pro, obs, "o", ms=4.5, mfc=BLUE, mec="white", mew=0.8, label="Orion age relation, not refitted")
    ax.set_xlim(0, m)
    ax.set_ylim(0, m)
    ax.set_aspect("equal")
    ax.set_xlabel("predicted disk fraction of the left-out subgroup")
    ax.set_ylabel("observed disk fraction")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), frameon=False, handletextpad=0.3, fontsize=6.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    save(fig, "disc_scocen_pred")
    rms = lambda p: float(np.sqrt(np.mean((p - obs) ** 2)))
    print(f"   Sco-Cen predictions: rms (no age) {rms(pr0):.3f}, rms (Orion relation) {rms(pro):.3f}, {J} subgroups")


# ------------------------------------------------------------------ agreement between age methods

def agree():
    from scipy.stats import spearmanr
    A = load("results_subgroup_ages.json")["ages"]
    E = load("results_subgroup_expansion.json")
    ages = lambda pre, s, d: {k.split("|", 1)[1]: v[s][d]["age_myr"] for k, v in A.items()
                              if k.startswith(pre + "|") and v.get(s, {}).get(d)}

    def rho(a, b):
        k = sorted(set(a) & set(b))
        return float(spearmanr([a[x] for x in k], [b[x] for x in k]).statistic) if len(k) >= 3 else None
    regs = [("Sco-Cen", "scocen"), ("Orion", "orion_kounkel"), ("Perseus", "perseus"), ("Vela OB2", "vela"),
            ("Cepheus Far North", "cfn")]
    expn = {"Sco-Cen": E["validation"]["E1"]["rho"], "Orion": E["validation"]["E2"]["orion_vs_P_bp_rp"]["rho"]}
    for name, file in (("Vela OB2", "results_vela_gate.json"), ("Perseus", "results_perseus_gate.json"),
                       ("Cepheus Far North", "results_cfn_gate.json")):
        expn[name] = load(file)["G3"]["rho"]
    y = np.arange(len(regs))[::-1]
    fig, ax = plt.subplots(figsize=(3.46, 2.3))
    ax.axvline(0.8, color=INK2, lw=0.7, ls=(0, (3, 2)))
    ax.axvline(0.0, color=GRID, lw=0.6)
    for yi, (name, pre) in zip(y, regs):
        rp, rb = rho(ages(pre, "P", "bp_rp"), ages(pre, "P", "g_rp")), rho(ages(pre, "B", "bp_rp"), ages(pre, "B", "g_rp"))
        ax.plot(rp, yi + 0.12, "o", ms=5, color=BLUE, mec="white", mew=0.6)
        ax.plot(rb, yi, "s", ms=4.5, color=ORANGE, mec="white", mew=0.6)
        if expn.get(name) is not None:
            ax.plot(expn[name], yi - 0.12, "D", ms=4.2, color=AQUA, mec="white", mew=0.6)
    ax.plot([], [], "o", color=BLUE, ms=5, label=r"BP$-$RP vs G$-$RP, PARSEC")
    ax.plot([], [], "s", color=ORANGE, ms=4.5, label=r"BP$-$RP vs G$-$RP, BHAC15")
    ax.plot([], [], "D", color=AQUA, ms=4.2, label="expansion vs isochrone")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in regs])
    ax.set_xlim(-0.45, 1.05)
    ax.set_ylim(-0.6, len(regs) + 0.6)
    ax.set_xlabel("Spearman correlation between age estimates of the same subgroups")
    ax.legend(loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    save(fig, "disc_agree")


def design():
    """Design curves (scripts/disc_design.py): spurious environmental signals from subgroup-age errors, and the
    power of a comparison among stars of the same subgroup."""
    R = load("results_disc_design.json")
    BLUES = {0.3: "#6aabf1", 0.5: "#257de0", 0.7: "#0f4a96"}                     # ordinal, validated
    ORANGES = {1000: "#f8a172", 3500: "#f47230", 10000: "#b44a12"}              # ordinal, validated
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.6), gridspec_kw=dict(wspace=0.32))
    ax = axs[0]
    reg = R["config"]["regions"]
    for name, x, lab in (("scocen", reg["scocen"]["sigma_age"], "Sco-Cen"), ("orion", reg["orion"]["sigma_age"], "Orion")):
        ax.axvspan(x[0], x[1], color=GRID, alpha=0.6, lw=0)
        ax.text(np.mean(x), 1.02, lab, ha="center", va="bottom", fontsize=7, color=INK2, transform=ax.get_xaxis_transform())
    for rho, c in BLUES.items():
        rows = sorted([r for r in R["spurious"] if r["J"] == 30 and r["rho"] == rho], key=lambda r: r["sigma_age"])
        x = [r["sigma_age"] for r in rows]
        y = [r["rate"] for r in rows]
        ax.plot(x, y, "-o", color=c, lw=2, ms=4, mec="white", mew=0.6)
        ax.text(x[-1] + 0.006, y[-1], rf"$|\rho| = {rho}$", va="center", fontsize=7, color=INK)
    ax.axhline(0.05, color=INK2, lw=0.7, ls=(0, (3, 2)))
    ax.set_xlim(-0.01, 0.36)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("error of the subgroup ages (dex)")
    ax.set_ylabel("fraction of studies with a false detection")
    ax.set_title("(a) density beyond age, across subgroups", loc="left", pad=14)
    ax = axs[1]
    for n, c in ORANGES.items():
        rows = sorted([r for r in R["power_within"] if r["ntot"] == n], key=lambda r: r["odds"])
        x = [r["odds"] for r in rows]
        y = [r["rate"] for r in rows]
        nd = int(round(n * R["config"]["frac"]))
        ax.plot(x, y, "-o", color=c, lw=2, ms=4, mec="white", mew=0.6)
        ax.text(x[-1] + 0.01, y[-1], f"{nd} disks", va="center", fontsize=7, color=INK)
    ax.axhline(0.9, color=INK2, lw=0.7, ls=(0, (3, 2)))
    ax.set_xlim(0.47, 1.0)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("odds ratio of a disk per standard deviation of density")
    ax.set_ylabel("fraction of studies that detect it")
    ax.set_title("(b) density among stars of the same subgroup", loc="left", pad=14)
    for ax in axs:
        ax.grid(color=GRID, lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    save(fig, "disc_design")


def main():
    scales()
    scocen_pred()
    agree()
    design()
    paper = Path(os.environ.get("LODESTAR_PAPER", ROOT.parent / "lodestar-paper")) / "disc-aa" / "figures"
    if paper.exists():
        for n in NAMES:
            shutil.copy(figure(f"{n}.pdf"), paper / f"{n}.pdf")
        print(f"copied {NAMES} to {paper}")


if __name__ == "__main__":
    main()
