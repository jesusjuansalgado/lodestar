"""
Per-star 3D positions and contrast at DR3 and DR4, for the interactive viewer.

For the stars common to both releases (dr4_compare's samples: 9 111 in Sco-Cen,
4 870 in Orion) this runs LODESTAR once per release and writes, per star, the
heliocentric Galactic XYZ at DR3 and DR4 and Lambda* in each, plus labelled
group centroids. Coordinates are rounded to 0.1 pc and Lambda* to 0.1.

    python scripts/export_3d.py [OUTDIR]          (default data/)
    -> OUTDIR/scocen_3d.json, OUTDIR/orion_3d.json

Each file is {"cols": [...], "groups": [...], "stars": [[...], ...]}.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

from lodestar import lodestar
from lodestar.paths import DATA

import dr4_compare as dc
from paper_figures import name_orion

warnings.filterwarnings("ignore")
COLS = ["x3", "y3", "z3", "x4", "y4", "z4", "lam3", "lam4", "det3", "det4"]


def run(XYZ, kbg):
    r = lodestar(XYZ, k=dc.K, k_bg=kbg, q=0.01, qref=dc.QREF)
    return np.clip(r.Lambda_star, -1, 6), r.any_detected


def rows(X3, X4, l3, l4, d3, d4):
    out = []
    for i in range(len(X3)):
        out.append([*(round(float(v), 1) for v in X3[i]), *(round(float(v), 1) for v in X4[i]),
                    round(float(l3[i]), 1), round(float(l4[i]), 1), int(d3[i]), int(d4[i])])
    return out


def write(path, groups, stars):
    with open(path, "w") as f:
        f.write('{"cols": ' + json.dumps(COLS) + ',\n "groups": ' + json.dumps(groups) + ',\n "stars": [\n')
        f.write(",\n".join(json.dumps(r, separators=(",", ":")) for r in stars))
        f.write("\n]}\n")


def scocen(out):
    S = dc.load_scocen()
    X3, X4, g = S["XYZ3"], S["XYZ4"], S["groups"]
    l3, d3 = run(X3, dc.KBG["Sco-Cen"])
    l4, d4 = run(X4, dc.KBG["Sco-Cen"])
    names = [n for n in np.unique(g) if (g == n).sum() >= 150]
    groups = [dict(name=n.split("/", 1)[1], xyz3=[round(float(v), 1) for v in np.median(X3[g == n], 0)],
                   xyz4=[round(float(v), 1) for v in np.median(X4[g == n], 0)], n=int((g == n).sum()))
              for n in names]
    write(Path(out) / "scocen_3d.json", groups, rows(X3, X4, l3, l4, d3, d4))
    dc.log(f"Sco-Cen: {len(X3)} stars, detected DR3 {d3.sum()} DR4 {d4.sum()}, {len(groups)} labels")


def orion(out):
    t, ok3, ok4 = dc.load_orion()
    f = lambda c, r: np.asarray(t[f"{c}_{r}"], float)
    both = ok3 & ok4 & ~t.meta["moved"]
    X = {}
    for r in ("3", "4"):
        l, b = np.radians(f("l", r)[both]), np.radians(f("b", r)[both])
        X[r] = dc.unit_vec(l, b) * (1000 / f("parallax", r)[both])[:, None]
    l3, d3 = run(X["3"], dc.KBG["Orion"])
    l4, d4 = run(X["4"], dc.KBG["Orion"])
    # labels: the paper's single-linkage groups on the DR3 detections, named by position
    grp, names = dc.orion_groups(X["3"], d3, np.ones(len(d3)))
    groups = []
    for gg, nm in names.items():
        m = grp == gg
        if m.sum() < 25 or nm == gg:
            continue
        groups.append(dict(name=nm.replace("$\\lambda$", "λ").replace("$\\sigma$", "σ"),
                           xyz3=[round(float(v), 1) for v in np.median(X["3"][m], 0)],
                           xyz4=[round(float(v), 1) for v in np.median(X["4"][m], 0)], n=int(m.sum())))
    seen = {}
    for g_ in sorted(groups, key=lambda g_: -g_["n"]):
        seen.setdefault(g_["name"], g_)
    write(Path(out) / "orion_3d.json", list(seen.values()), rows(X["3"], X["4"], l3, l4, d3, d4))
    dc.log(f"Orion: {both.sum()} stars, detected DR3 {d3.sum()} DR4 {d4.sum()}, labels {list(seen)}")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else str(DATA)
    scocen(out)
    orion(out)
