"""
How much do the real-region results depend on k_bg?

k_bg sets how local the reference is (scripts/kbg_dial.py). Every number in
the manuscript that depends on the detection decision is recomputed here for
k_bg from about half to about twice the value used. Line-of-sight diagnostics
and the Sco-Cen group depths do not use the reference and are not repeated.

    python scripts/kbg_sensitivity.py      # -> data/results_kbg_real.json
"""
import json
import time
import warnings

import numpy as np
from astropy.table import Table
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import fisher_exact

from compare_methods import matched_gap
from paper_figures import name_orion
from run_3d_extended import deconvolved_depths, tangent_plane
from lodestar import lodestar
from lodestar.carina import local_surface_density, nw_se_masks
from lodestar.paths import DATA, data

warnings.filterwarnings("ignore")
K = (4, 8, 16, 32)
OUT = {"used": {"carina": 800, "scocen": 4000, "orion": 2500}}


def log(*a):
    print(*a, flush=True)


def pct(x):
    return float(100 * np.mean(x))


def carina():
    log("\nCARINA  (used: k_bg = 800 of 2790)")
    t = Table.read(data("kuhn_carina_Ipos.ecsv"))
    xy = np.column_stack([t["x_pc"], t["y_pc"]]).astype(float)
    nw, se = nw_se_masks(np.asarray(t["RAJ2000"], float), np.asarray(t["DEJ2000"], float))
    dens = local_surface_density(xy, k=10)
    lab = np.array([str(x).strip() for x in t["m_MSFR"]])
    ob = np.asarray(t["OB"], int) == 1
    res = {}
    for kb in (400, 600, 800, 1200, 1600, 2400):
        d = lodestar(xy, k=K, k_bg=kb).any_detected
        g = matched_gap(d, nw, se, dens)
        odds, p = fisher_exact([[d[ob].sum(), (~d[ob]).sum()], [d[~ob].sum(), (~d[~ob]).sum()]])
        res[str(kb)] = dict(detected=pct(d), raw=g["raw"], matched=g["matched"],
                            P=pct(d[lab == "P"]), S=pct(d[lab == "S"]),
                            R=pct(d[lab == "R"]), F=pct(d[lab == "F"]),
                            ob=pct(d[ob]), non_ob=pct(d[~ob]), odds=float(odds), fisher_p=float(p))
        v = res[str(kb)]
        log(f"  k_bg {kb:5d}: detected {v['detected']:5.1f}%   NW-SE {v['raw']:+5.1f} -> {v['matched']:+6.1f}"
            f"   P {v['P']:5.1f}  S {v['S']:5.1f}  R {v['R']:4.1f}  F {v['F']:4.1f}"
            f"   OB {v['ob']:.1f} vs {v['non_ob']:.1f} (OR {odds:.2f}, p {p:.1e})")
    OUT["carina"] = res


def scocen():
    log("\nSCO-CEN  (used: k_bg = 4000 of 13103)")
    s = Table.read(data("scocen_sigma.ecsv"))
    cl = Table.read(data("scocen_clusters.ecsv"))
    X = np.column_stack([s["X"], s["Y"], s["Z"]]).astype(float)
    xy = tangent_plane(X)
    lab = np.asarray(s["SigMA"], int)
    name = {int(a): f"{str(b).strip()}/{str(c).strip()}" for a, b, c in zip(cl["SigMA"], cl["Region"], cl["Group"])}
    named = ["US/rho Oph/L1688", "LCC/sigma Cen", "US/Scorpio-Body"]
    res = {}
    for kb in (2000, 3000, 4000, 6000, 8000):
        t0 = time.time()
        r3 = lodestar(X, k=K, k_bg=kb); d3 = r3.any_detected
        d2 = lodestar(xy, k=K, k_bg=kb).any_detected
        rates = {name[c]: pct(d3[lab == c]) for c in sorted(set(lab))}
        res[str(kb)] = dict(detected=pct(d3), groups_over_50=int(sum(v > 50 for v in rates.values())),
                            saturated=float(100 * r3.saturated),
                            only3d=int((d3 & ~d2).sum()), only2d=int((d2 & ~d3).sum()),
                            named={n: rates[n] for n in named})
        v = res[str(kb)]
        log(f"  k_bg {kb:5d}: detected {v['detected']:5.1f}%  groups>50% {v['groups_over_50']:2d}/37"
            f"  saturated {v['saturated']:4.0f}%  3D-only {v['only3d']:5d}  2D-only {v['only2d']:5d}  |  "
            + "  ".join(f"{n.split('/')[-1]} {x:.1f}" for n, x in v["named"].items()) + f"   ({time.time()-t0:.0f} s)")
    OUT["scocen"] = res


def orion():
    log("\nORION  (used: k_bg = 2500 of 5512)")
    t = Table.read(data("orion_dr3_match.ecsv"))
    plx = np.asarray(t["parallax"], float); eplx = np.asarray(t["parallax_error"], float)
    ruwe = np.asarray(t["ruwe"], float)
    l = np.radians(np.asarray(t["l"], float)); b = np.radians(np.asarray(t["b"], float))
    ok = np.isfinite(plx) & (plx > 1.8) & (plx < 4.0) & (ruwe < 1.4) & (plx / eplx > 20)
    l, b, plx, eplx = l[ok], b[ok], plx[ok], eplx[ok]
    d = 1000.0 / plx
    X = np.column_stack([d * np.cos(b) * np.cos(l), d * np.cos(b) * np.sin(l), d * np.sin(b)])
    sig_d = d ** 2 * eplx / 1000.0
    xy = tangent_plane(X)
    unit = X / d[:, None]
    res = {}
    for kb in (1000, 1500, 2500, 3500, 5000):
        t0 = time.time()
        r3 = lodestar(X, k=K, k_bg=kb); d3 = r3.any_detected
        d2 = lodestar(xy, k=K, k_bg=kb).any_detected
        rng = np.random.default_rng(4); stab = np.zeros(len(X))
        for _ in range(30):
            p = plx + rng.normal(0, eplx, len(plx))
            stab += lodestar(unit * (1000.0 / np.clip(p, 0.5, None))[:, None], k=K, k_bg=kb).any_detected
        stab /= 30
        sel = np.flatnonzero(d3 & (stab > 0.5))
        pairs = cKDTree(X[sel]).query_pairs(4.0, output_type="ndarray")
        _, cc = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                                                shape=(len(sel),) * 2), directed=False)
        groups = np.full(len(X), "field", dtype=object); groups[sel] = [f"g{c:02d}" for c in cc]
        dep = deconvolved_depths(X, sig_d, np.array([str(g) for g in groups]), r3.Lambda_star)
        named = {}
        for g in dep:
            nm = name_orion(g["l"], g["b"])
            if nm and nm not in named:
                named[nm] = dict(n=g["n"], obs=g["depth_obs"], intrinsic=g["depth_int"], sigma_d=g["sigma_d"])
        res[str(kb)] = dict(detected=pct(d3), only3d=int((d3 & ~d2).sum()), only2d=int((d2 & ~d3).sum()),
                            n_groups=len(dep), resolved=int(sum(g["resolved"] for g in dep)), groups=named)
        v = res[str(kb)]
        log(f"  k_bg {kb:5d}: detected {v['detected']:5.1f}%  3D-only {v['only3d']:4d}  2D-only {v['only2d']:4d}"
            f"  groups {v['n_groups']} ({v['resolved']} resolved)  |  "
            + "  ".join(f"{k}: {g['intrinsic']:.1f}" for k, g in named.items()) + f"   ({time.time()-t0:.0f} s)")
    OUT["orion"] = res


if __name__ == "__main__":
    t0 = time.time()
    for st in (carina, scocen, orion):
        st()
        (DATA / "results_kbg_real.json").write_text(json.dumps(OUT, indent=2))
    log(f"\nwrote data/results_kbg_real.json ({(time.time()-t0)/60:.1f} min)")
