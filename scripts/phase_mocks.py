"""
Mock validation of the phase-space prototype (phase_prototype.py).

Each mock is one group of about 1000 stars on the plane of the sky (pc) with 2D velocities (km/s),
built to the scale of an Orion group. Statistics, all at q = 0.01 with the prototype's settings:
  spatial      LODESTAR in 2D on the positions (k = 4..32, k_bg = 400)
  clump        velocity clump against a smooth model of the local velocities (raw / flow removed)
  coupling     the star moves with its own sky neighbours (rank-score test; raw / flow removed)
  temperature  neighbourhood colder than the group (raw / flow removed)
Scenarios (truth in brackets):
  S0  smooth null: Plummer positions (a = 8 pc), Gaussian velocities (1.3 km/s)          [no structure]
  S1  spatial clumps only: S0 + three Plummer clumps (a = 1 pc, 100 stars) with velocities
      drawn from the same Gaussian                                                        [spatial only]
  S2  non-Gaussian velocities, no link to position: two-component mixture (0.6 / 2.0 km/s) [no structure]
  S3  expansion: v = 0.1 km/s/pc x r + Gaussian (1.0 km/s)                                [flow only]
  S4  cold core: 800 warm stars (S0) + a core (Plummer a = 1 pc, 200 stars, 0.5 km/s, offset 0.5 km/s)
                                                                                          [spatial and kinematic]
  S5a diffuse co-moving group: S0 + 150 stars distributed like S0, velocity offset 2 km/s, 0.3 km/s
                                                                                          [kinematic only]
  S5b stream: S0 + 150 stars along a 20 x 3 pc band, velocity offset (1.5, -1) km/s, 0.3 km/s
                                                                                          [kinematic only]
  S6  S0 with velocity errors growing outwards (0.1 + 0.05 r km/s): errors correlated with position
                                                                                          [no structure]
  S7  S4 plus 300 field stars (60 x 60 pc, 4 km/s) in the same group                       [as S4]
Reported per statistic: detection rate among the injected structure's members (power) and among the
other stars (false positives), mean and spread over N_REAL realisations.
What each statistic is built to find (EXPECT; outlined in the figure), fixed before the runs:
  spatial      the spatial clumps (S1) and the cold core (S4, S7)
  clump        the velocity-offset groups (S5a, S5b) and the narrow velocity component of S2
  coupling     stars that move with their sky neighbours: the cold core and the stream (S4, S5b, S7);
               with the flow kept, also the expansion (S3). Not S5a: its members are spread like
               everyone else, so their sky neighbours are mostly other stars.
  temperature  cold neighbourhoods: the cold core and the stream; with the flow kept, also S3
Everything else counts as a false positive, including stars around a structure.

    python scripts/phase_mocks.py   -> data/results_phase_mocks.json, figures/phase_mocks.{pdf,png}
"""
import json
import warnings

import numpy as np

from lodestar import lodestar
from lodestar.paths import DATA, figure

import phase_prototype as pp

warnings.filterwarnings("ignore")
N_REAL = 10
STATS = ["spatial", "clump", "clump_res", "coupling", "coupling_res", "temperature", "temperature_res"]


def log(*a):
    print(*a, flush=True)


def plummer(n, a, rng, centre=(0.0, 0.0), rmax=30.0):
    out = []
    while len(out) < n:
        u = rng.random(2 * n)
        r = a / np.sqrt(u ** (-2.0 / 3.0) - 1.0)
        r = r[(r < rmax) & np.isfinite(r)]
        th = rng.uniform(0, 2 * np.pi, len(r))
        # projected radius of a 3D Plummer sphere: sample 3D then project
        ct = rng.uniform(-1, 1, len(r))
        rp = r * np.sqrt(1 - ct ** 2)
        out.extend(np.column_stack([rp * np.cos(th), rp * np.sin(th)]).tolist())
    return np.array(out[:n]) + np.asarray(centre)


def gauss(n, s, rng, mean=(0.0, 0.0)):
    return np.asarray(mean) + rng.standard_normal((n, 2)) * s


def scenario(name, rng):
    """Positions, velocities and a truth mask (members of the injected structure)."""
    P0, V0 = plummer(800, 8.0, rng), gauss(800, 1.3, rng)
    if name == "S0 smooth null":
        return P0, V0, np.zeros(800, bool)
    if name == "S1 spatial clumps only":
        Pc = np.vstack([plummer(100, 1.0, rng, c) for c in ((-10, 6), (8, -9), (12, 10))])
        return np.vstack([P0, Pc]), np.vstack([V0, gauss(300, 1.3, rng)]), np.r_[np.zeros(800, bool), np.ones(300, bool)]
    if name == "S2 non-Gaussian velocities":
        k = rng.random(800) < 0.5
        V = np.where(k[:, None], gauss(800, 0.6, rng), gauss(800, 2.0, rng))
        return P0, V, np.zeros(800, bool)
    if name == "S3 expansion":
        P = plummer(800, 8.0, rng)
        return P, 0.1 * P + gauss(800, 1.0, rng), np.zeros(800, bool)
    if name.startswith("S4") or name.startswith("S7"):
        Pc, Vc = plummer(200, 1.0, rng, (-10, 5)), gauss(200, 0.5, rng, (0.5, 0.0))
        P, V, t = np.vstack([P0, Pc]), np.vstack([V0, Vc]), np.r_[np.zeros(800, bool), np.ones(200, bool)]
        if name.startswith("S7"):
            Pf, Vf = rng.uniform(-30, 30, (300, 2)), gauss(300, 4.0, rng)
            P, V, t = np.vstack([P, Pf]), np.vstack([V, Vf]), np.r_[t, np.zeros(300, bool)]
        return P, V, t
    if name == "S5a diffuse co-moving group":
        return np.vstack([P0, plummer(150, 8.0, rng)]), np.vstack([V0, gauss(150, 0.3, rng, (2.0, 0.0))]), np.r_[np.zeros(800, bool), np.ones(150, bool)]
    if name == "S5b stream":
        L = rng.uniform(-10, 10, 150)
        w = rng.uniform(-1.5, 1.5, 150)
        ang = np.radians(30)
        Ps = np.column_stack([L * np.cos(ang) - w * np.sin(ang), L * np.sin(ang) + w * np.cos(ang)]) + np.array([2.0, -3.0])
        return np.vstack([P0, Ps]), np.vstack([V0, gauss(150, 0.3, rng, (1.5, -1.0))]), np.r_[np.zeros(800, bool), np.ones(150, bool)]
    if name == "S6 errors growing outwards":
        r = np.linalg.norm(P0, axis=1)
        return P0, V0 + rng.standard_normal((800, 2)) * (0.1 + 0.05 * r)[:, None], np.zeros(800, bool)
    raise ValueError(name)


EXPECT = {  # scenario: (statistics expected to flag the injected members, statistics expected to flag the other stars)
    "S1 spatial clumps only": (["spatial"], []),
    "S2 non-Gaussian velocities": ([], ["clump", "clump_res"]),
    "S3 expansion": ([], ["coupling", "temperature"]),
    "S4 cold core": (["spatial", "coupling", "coupling_res", "temperature", "temperature_res"], []),
    "S5a diffuse co-moving group": (["clump", "clump_res"], []),
    "S5b stream": (["clump", "clump_res", "coupling", "coupling_res", "temperature", "temperature_res"], []),
    "S7 cold core with field": (["spatial", "coupling", "coupling_res", "temperature", "temperature_res"], []),
}
SCEN = ["S0 smooth null", "S1 spatial clumps only", "S2 non-Gaussian velocities", "S3 expansion", "S4 cold core",
        "S5a diffuse co-moving group", "S5b stream", "S6 errors growing outwards", "S7 cold core with field"]


def run(P, V):
    same = np.zeros(len(P), int)
    r = {"spatial": lodestar(P, k=(4, 8, 16, 32), k_bg=400, q=0.01, qref=0.5).any_detected}
    r["clump"] = pp.velocity_contrast(P, V, same=same)[2]
    r["clump_res"] = pp.velocity_contrast(P, V, residual=True, same=same)[2]
    r["coupling"] = pp.coupling(P, V, same=same)[2]
    r["coupling_res"] = pp.coupling(P, V, residual=True, same=same)[2]
    r["temperature"] = pp.temperature(P, V, same)[2]
    r["temperature_res"] = pp.temperature(P, V, same, residual=True)[2]
    return r


def main():
    rng = np.random.default_rng(2028)
    out = {}
    for name in SCEN:
        tp = {s: [] for s in STATS}
        fp = {s: [] for s in STATS}
        for _ in range(N_REAL):
            P, V, truth = scenario(name, rng)
            r = run(P, V)
            for s in STATS:
                d = np.asarray(r[s], bool)
                if truth.any():
                    tp[s].append(float(d[truth].mean()))
                fp[s].append(float(d[~truth].mean()))
        out[name] = {s: dict(power=[float(np.mean(tp[s])), float(np.std(tp[s]))] if tp[s] else None,
                             false_pos=[float(np.mean(fp[s])), float(np.std(fp[s]))]) for s in STATS}
        log(f"{name:30s} " + "  ".join(f"{s}: " + (f"{100 * out[name][s]['power'][0]:.0f}/" if out[name][s]["power"] else "-/")
                                         + f"{100 * out[name][s]['false_pos'][0]:.1f}" for s in STATS))
    (DATA / "results_phase_mocks.json").write_text(json.dumps(out, indent=1))
    plot(out)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif"})
    lab = {"spatial": "spatial (2D)", "clump": "velocity clump", "clump_res": "clump, flow removed",
           "coupling": "coupling", "coupling_res": "coupling, flow removed", "temperature": "colder than group",
           "temperature_res": "colder, flow removed"}
    short = {"S0 smooth null": "S0 smooth null", "S1 spatial clumps only": "S1 spatial clumps only",
             "S2 non-Gaussian velocities": "S2 non-Gaussian velocities", "S3 expansion": "S3 expansion",
             "S4 cold core": "S4 cold core", "S5a diffuse co-moving group": "S5a diffuse co-moving",
             "S5b stream": "S5b stream", "S6 errors growing outwards": "S6 errors grow outwards",
             "S7 cold core with field": "S7 cold core + field"}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.9), gridspec_kw=dict(width_ratios=[1, 1]))
    for ax, key, ttl in ((axs[0], "power", "(a) detected among injected members"), (axs[1], "false_pos", "(b) detected among other stars")):
        rows = [n for n in SCEN if (key == "false_pos" or out[n]["spatial"]["power"] is not None)]
        M = np.array([[100 * (out[n][s][key][0] if out[n][s][key] else np.nan) for s in STATS] for n in rows])
        im = ax.imshow(M, cmap="Purples" if key == "power" else "Oranges", vmin=0, vmax=100 if key == "power" else 20, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.0f}" if key == "power" else f"{M[i, j]:.1f}", ha="center", va="center", fontsize=5.8,
                            color="white" if (M[i, j] > (60 if key == "power" else 12)) else "black")
        for i, nm in enumerate(rows):
            for s in EXPECT.get(nm, ([], []))[0 if key == "power" else 1]:
                j = STATS.index(s)
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#1f1f1f", lw=1.1))
        ax.set_xticks(range(len(STATS))); ax.set_xticklabels([lab[s] for s in STATS], fontsize=6, rotation=40, ha="right")
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([short[n] for n in rows], fontsize=6.3)
        ax.set_title(ttl + (" (%)" if True else ""), fontsize=7.5, loc="left")
        ax.tick_params(length=0)
    fig.text(0.01, 0.005, "Outlined: what the statistic is built to find. Unoutlined cells should be near zero.", fontsize=6.2, color="0.25")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(figure(f"phase_mocks.{ext}"), dpi=250 if ext == "png" else None, bbox_inches="tight")
    log("wrote figures/phase_mocks.pdf/.png")


if __name__ == "__main__":
    main()
