"""
Do the real-region results depend on the edge treatment?  (Referee report 1,
comment 4.1.)

scripts/null_calibration.py shows that without a survey window the local
reference is biased near the boundary of a bounded sample -- in 3D, with
k_bg a large fraction of the sample, enough to raise the false-discovery rate
above nominal -- and that the border-corrected reference of lodestar.window
removes the bias.  This script re-runs every decision-dependent number of the
paper at the adopted k_bg with the border correction and compares.

Windows:
  Orion 3D    the parent selection itself: Zari et al. (2018) sky box
              190 < l < 220 deg, -30 < b < 0 deg, times 1.8 < parallax < 4 mas
  Sco-Cen 3D  the SigMA census has no survey window of its own (every star is
              a member); the sky rectangle and distance range the sample spans
  2D views    the same sky rectangles, projected onto the tangent plane
  Carina      the convex hull of the catalogue: the X-ray/IR field is
              contiguous and its edge is where the catalogue stops

    python scripts/window_robustness.py     # -> data/results_window.json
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
from lodestar import MaskWindow, SkyShellWindow, lodestar
from lodestar.carina import local_surface_density, nw_se_masks
from lodestar.paths import DATA, data

warnings.filterwarnings("ignore")
K = (4, 8, 16, 32)
OUT = {}


def log(*a):
    print(*a, flush=True)


def pct(x):
    return float(100 * np.mean(x))


def hull_window(xy):
    d1 = np.median(cKDTree(xy).query(xy, k=2)[0][:, 1])
    return MaskWindow.from_hull(xy, cell=d1 / 2), d1


def projected_sky_window(XYZ, xy, l_range, b_range, cells=400):
    """The sky rectangle, in the tangent-plane coordinates of tangent_plane()."""
    d = np.linalg.norm(XYZ, axis=1)
    l = np.arctan2(XYZ[:, 1], XYZ[:, 0]); b = np.arcsin(XYZ[:, 2] / d)
    l0, b0, md = np.median(l), np.median(b), np.median(d)
    l1, l2 = np.radians(l_range); b1, b2 = np.radians(b_range)
    width = (l2 - l1) % (2 * np.pi)
    def inside(P):
        bb = P[:, 1] / md + b0
        ll = l0 + P[:, 0] / (md * np.cos(np.clip(bb, -1.5, 1.5)))
        return (((ll - l1) % (2 * np.pi)) <= width) & (bb >= b1) & (bb <= b2)
    pad = 0.05 * np.ptp(xy, axis=0).max()
    cell = np.ptp(xy, axis=0).max() / cells
    return MaskWindow.from_function(inside, xy.min(0) - pad, xy.max(0) + pad, cell)


def valid_frac(r):
    v = r.meta.get("valid")
    return None if v is None else float(np.mean(v[:, -1]))


def carina():
    log("\nCARINA (k_bg = 800)")
    t = Table.read(data("kuhn_carina_Ipos.ecsv"))
    xy = np.column_stack([t["x_pc"], t["y_pc"]]).astype(float)
    nw, se = nw_se_masks(np.asarray(t["RAJ2000"], float), np.asarray(t["DEJ2000"], float))
    dens = local_surface_density(xy, k=10)
    lab = np.array([str(x).strip() for x in t["m_MSFR"]])
    ob = np.asarray(t["OB"], int) == 1
    W, d1 = hull_window(xy)
    res = {}
    for tag, w in (("plain", None), ("window", W)):
        r = lodestar(xy, k=K, k_bg=800, window=w)
        d = r.any_detected
        g = matched_gap(d, nw, se, dens)
        odds, p = fisher_exact([[d[ob].sum(), (~d[ob]).sum()], [d[~ob].sum(), (~d[~ob]).sum()]])
        res[tag] = dict(detected=pct(d), raw=g["raw"], matched=g["matched"],
                        P=pct(d[lab == "P"]), S=pct(d[lab == "S"]), R=pct(d[lab == "R"]),
                        F=pct(d[lab == "F"]), ob=pct(d[ob]), non_ob=pct(d[~ob]),
                        odds=float(odds), fisher_p=float(p), valid=valid_frac(r))
        v = res[tag]
        log(f"  {tag:6s} detected {v['detected']:5.1f}%   NW-SE {v['raw']:+5.1f} -> {v['matched']:+6.1f}"
            f"   P {v['P']:5.1f}  S {v['S']:5.1f}  R {v['R']:4.1f}  F {v['F']:4.1f}"
            f"   OB OR {odds:.2f}" + (f"   usable neighbours (k=32) {100*v['valid']:.0f}%" if v["valid"] else ""))
    agree = float(np.mean(lodestar(xy, k=K, k_bg=800).any_detected == lodestar(xy, k=K, k_bg=800, window=W).any_detected))
    res["agreement"] = agree
    res["spacing_pc"] = float(d1)
    OUT["carina"] = res


def scocen():
    log("\nSCO-CEN (k_bg = 4000)")
    s = Table.read(data("scocen_sigma.ecsv"))
    cl = Table.read(data("scocen_clusters.ecsv"))
    X = np.column_stack([s["X"], s["Y"], s["Z"]]).astype(float)
    d = np.linalg.norm(X, axis=1)
    l = np.degrees(np.arctan2(X[:, 1], X[:, 0])); b = np.degrees(np.arcsin(X[:, 2] / d))
    lr, br = (l.min() % 360, l.max() % 360), (b.min(), b.max())
    W3 = SkyShellWindow(lr, br, (d.min(), d.max()))
    xy = tangent_plane(X)
    W2 = projected_sky_window(X, xy, lr, br)
    lab = np.asarray(s["SigMA"], int)
    name = {int(a): f"{str(b_).strip()}/{str(c).strip()}" for a, b_, c in zip(cl["SigMA"], cl["Region"], cl["Group"])}
    named = ["US/rho Oph/L1688", "LCC/sigma Cen", "US/Scorpio-Body", "LCC/Acrux", "US/delta Sco"]
    res, dets = {}, {}
    for tag, w3, w2 in (("plain", None, None), ("window", W3, W2)):
        r3 = lodestar(X, k=K, k_bg=4000, window=w3); d3 = r3.any_detected
        d2 = lodestar(xy, k=K, k_bg=4000, window=w2).any_detected
        rates = {name[c]: pct(d3[lab == c]) for c in sorted(set(lab))}
        res[tag] = dict(detected=pct(d3), groups_over_50=int(sum(v > 50 for v in rates.values())),
                        only3d=int((d3 & ~d2).sum()), only2d=int((d2 & ~d3).sum()),
                        named={n: rates[n] for n in named}, valid=valid_frac(r3),
                        detected2d=pct(d2))
        dets[tag] = d3
        v = res[tag]
        log(f"  {tag:6s} detected {v['detected']:5.1f}%  groups>50% {v['groups_over_50']:2d}/37"
            f"  3D-only {v['only3d']:5d}  2D-only {v['only2d']:5d}  |  "
            + "  ".join(f"{n.split('/')[-1]} {x:.1f}" for n, x in v["named"].items())
            + (f"   usable neighbours {100*v['valid']:.0f}%" if v["valid"] else ""))
    res["agreement"] = float(np.mean(dets["plain"] == dets["window"]))
    OUT["scocen"] = res


def orion():
    log("\nORION (k_bg = 2500)")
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
    W3 = SkyShellWindow((190.0, 220.0), (-30.0, 0.0), (1000 / 4.0, 1000 / 1.8))
    W2 = projected_sky_window(X, xy, (190.0, 220.0), (-30.0, 0.0))
    res, dets = {}, {}
    for tag, w3, w2 in (("plain", None, None), ("window", W3, W2)):
        t0 = time.time()
        r3 = lodestar(X, k=K, k_bg=2500, window=w3); d3 = r3.any_detected
        d2 = lodestar(xy, k=K, k_bg=2500, window=w2).any_detected
        rng = np.random.default_rng(4); stab = np.zeros(len(X))
        for _ in range(30):
            p = plx + rng.normal(0, eplx, len(plx))
            stab += lodestar(unit * (1000.0 / np.clip(p, 0.5, None))[:, None], k=K, k_bg=2500,
                             window=w3).any_detected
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
                named[nm] = dict(n=g["n"], obs=g["depth_obs"], intrinsic=g["depth_int"])
        res[tag] = dict(detected=pct(d3), only3d=int((d3 & ~d2).sum()), only2d=int((d2 & ~d3).sum()),
                        n_groups=len(dep), groups=named, valid=valid_frac(r3), detected2d=pct(d2))
        dets[tag] = d3
        v = res[tag]
        log(f"  {tag:6s} detected {v['detected']:5.1f}%  3D-only {v['only3d']:4d}  2D-only {v['only2d']:4d}"
            f"  groups {v['n_groups']}  |  "
            + "  ".join(f"{k}: n={g['n']} {g['intrinsic']:.1f}" for k, g in named.items())
            + (f"   usable neighbours {100*v['valid']:.0f}%" if v["valid"] else "")
            + f"   ({time.time()-t0:.0f} s)")
    res["agreement"] = float(np.mean(dets["plain"] == dets["window"]))
    OUT["orion"] = res


if __name__ == "__main__":
    t0 = time.time()
    for st in (carina, scocen, orion):
        st()
    (DATA / "results_window.json").write_text(json.dumps(OUT, indent=2))
    log(f"\nwrote data/results_window.json ({(time.time()-t0)/60:.1f} min)")
