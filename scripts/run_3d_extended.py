"""
The 3D exercise, extended and made symmetric between Sco-Cen and Orion.

run_scocen.py and run_orion.py each grew their own diagnostics, so the two
regions were not directly comparable: Orion had a 2D control and Sco-Cen did
not, the line-of-sight control values were hard-coded in the figure script
rather than measured, and only Orion's group depths were deconvolved.

This script does the same four things to both regions and writes one JSON
summary that the figure script and the manuscript both read, so no number is
transcribed by hand:

  1. 2D vs 3D on identical stars -- what the third dimension actually buys
  2. line-of-sight alignment against its own depth-scrambled control
  3. per-group depths, deconvolved for the distance error
  4. Lambda* against distance -- a residual-smearing check

Groups are the published memberships where they exist (SigMA for Sco-Cen) and
single-linkage on stable detections otherwise (Orion).

    python scripts/run_3d_extended.py
"""
import json

import numpy as np
from astropy.table import Table
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from lodestar import lodestar, los_alignment_control, neighbourhood_shape
from lodestar.paths import DATA, data

K, QREF = (4, 8, 16, 32), 0.75
MIN_GROUP = 25          # smallest group worth quoting a depth for
LINK_PC = 4.0           # single-linkage length for Orion groups
#: labels that are not groups -- the unlabelled remainder of a region
NOT_A_GROUP = {"field"}


def tangent_plane(XYZ):
    """Project heliocentric XYZ onto the tangent plane at the sample centroid.

    This is the 2D view the same survey would have given with no parallaxes:
    angular positions are kept exactly, depth is discarded.
    """
    d = np.linalg.norm(XYZ, axis=1)
    l = np.arctan2(XYZ[:, 1], XYZ[:, 0])
    b = np.arcsin(np.clip(XYZ[:, 2] / d, -1, 1))
    l0, b0 = np.median(l), np.median(b)
    dl = (l - l0 + np.pi) % (2 * np.pi) - np.pi      # wrap
    return np.column_stack([dl * np.cos(b), b - b0]) * np.median(d)


def deconvolved_depths(XYZ, sigma_d, groups, lam, min_n=MIN_GROUP):
    """Observed depth, error-deconvolved depth and transverse width per group.

    Depth is the dispersion along the group's own radial direction; width is
    the dispersion perpendicular to it. The intrinsic depth removes the
    distance error in quadrature -- the MEAN of the members' sigma_d^2, not
    the square of their median, which understates the error variance when
    the errors have a tail -- and is clipped at zero, so a group whose
    observed depth is entirely explained by its errors reports 0.0.
    Uncertainties and parallax systematics: scripts/depth_diagnostic.py.
    """
    rows = []
    for g in np.unique(groups):
        if str(g) in NOT_A_GROUP:
            continue
        m = groups == g
        if m.sum() < min_n:
            continue
        q = XYZ[m]
        dd = np.linalg.norm(q, axis=1)
        u = q.mean(0) / np.linalg.norm(q.mean(0))
        depth_obs = float(np.std(q @ u))
        s_d = float(np.sqrt(np.mean(sigma_d[m] ** 2)))      # rms: the variance to remove
        perp = q - np.outer(q @ u, u)
        width = float(np.sqrt(np.mean(np.sum((perp - perp.mean(0)) ** 2, axis=1)) / 2))
        depth_int = float(np.sqrt(max(depth_obs ** 2 - s_d ** 2, 0.0)))
        rows.append(dict(
            group=str(g), n=int(m.sum()),
            l=float(np.median(np.degrees(np.arctan2(q[:, 1], q[:, 0])) % 360)),
            b=float(np.median(np.degrees(np.arcsin(q[:, 2] / dd)))),
            d=float(np.median(dd)), depth_obs=depth_obs, sigma_d=s_d,
            sigma_d_median=float(np.median(sigma_d[m])),
            depth_int=depth_int, width=width,
            resolved=bool(depth_obs > s_d),
            lam=float(np.mean(lam[m]))))
    return sorted(rows, key=lambda r: -r["n"])


def lambda_vs_distance(dist, lam, detected, nbin=6):
    """Is the contrast correlated with distance? It should not be.

    sigma_d grows as d^2, so residual smearing would show up as a trend here.
    """
    edges = np.percentile(dist, np.linspace(0, 100, nbin + 1))
    out = []
    for i in range(nbin):
        m = (dist >= edges[i]) & (dist <= edges[i + 1])
        if m.sum() < 20:
            continue
        out.append(dict(d_lo=float(edges[i]), d_hi=float(edges[i + 1]),
                        n=int(m.sum()), lam_med=float(np.median(lam[m])),
                        det_frac=float(detected[m].mean())))
    r = float(np.corrcoef(dist, lam)[0, 1])
    return dict(bins=out, pearson_r=r)


def run_region(name, XYZ, sigma_d, groups, k_bg, table, group_kind):
    print("=" * 78)
    print(f"{name}   n={len(XYZ)}   k_bg={k_bg}")
    print("=" * 78)

    lam = np.asarray(table["Lambda_star"], float)
    det = np.asarray(table["detected"], bool)
    dist = np.linalg.norm(XYZ, axis=1)

    # 1. the 2D control ------------------------------------------------------
    print("  running the 2D control (tangent plane, same stars)...")
    xy = tangent_plane(XYZ)
    det2 = lodestar(xy, k=K, k_bg=k_bg, q=0.01, qref=QREF).any_detected
    both = int((det & det2).sum())
    only3 = int((det & ~det2).sum())
    only2 = int((det2 & ~det).sum())
    print(f"    3D detects {det.sum()}, 2D detects {det2.sum()}")
    print(f"    both {both}   3D only {only3}   2D only {only2}   "
          f"agreement {100*(det==det2).mean():.1f}%")

    # 2. line-of-sight alignment against its own control ---------------------
    print("  measuring the line-of-sight control...")
    sh = neighbourhood_shape(XYZ, k=32)
    obs = float(np.median(sh["los_alignment"]))
    ctrl_draws = los_alignment_control(XYZ, k=32, n_draws=3, seed=0)
    ctrl = float(np.median(ctrl_draws))
    print(f"    observed {obs:.3f}   depth-scrambled control {ctrl:.3f}   "
          f"excess {obs-ctrl:+.3f}")
    print("    (excess > 0 means neighbourhoods are MORE radially aligned than a"
          " sample\n     with no depth structure -- the signature of parallax smearing)")

    # 3. deconvolved depths --------------------------------------------------
    depths = deconvolved_depths(XYZ, sigma_d, groups, lam)
    print(f"  group depths ({group_kind}, N >= {MIN_GROUP}): {len(depths)} groups")
    print(f"    {'group':22s} {'N':>5s} {'d':>6s} {'obs':>7s} {'sig_d':>7s} "
          f"{'intr':>7s} {'width':>7s}")
    for r in depths[:12]:
        print(f"    {r['group'][:22]:22s} {r['n']:5d} {r['d']:6.0f} "
              f"{r['depth_obs']:6.1f}p {r['sigma_d']:6.1f}p "
              f"{r['depth_int']:6.1f}p {r['width']:6.1f}p"
              f"{'' if r['resolved'] else '   <- unresolved'}")
    nres = sum(r["resolved"] for r in depths)
    print(f"    {nres}/{len(depths)} groups have an observed depth exceeding "
          f"their own distance error")

    # 4. contrast vs distance ------------------------------------------------
    lvd = lambda_vs_distance(dist, lam, det)
    print(f"  Lambda* vs distance: Pearson r = {lvd['pearson_r']:+.3f}")
    for bn in lvd["bins"]:
        print(f"    {bn['d_lo']:6.0f}-{bn['d_hi']:6.0f} pc  n={bn['n']:5d}  "
              f"median Lambda* {bn['lam_med']:+.2f}  detected {100*bn['det_frac']:.1f}%")
    print()

    return dict(
        name=name, n=int(len(XYZ)), k_bg=int(k_bg),
        n_detected_3d=int(det.sum()), n_detected_2d=int(det2.sum()),
        both=both, only_3d=only3, only_2d=only2,
        agreement=float((det == det2).mean()),
        los_observed=obs, los_control=ctrl, los_excess=obs - ctrl,
        group_kind=group_kind, depths=depths,
        n_groups_resolved=int(nres), n_groups=len(depths),
        lambda_vs_distance=lvd,
    ), det2


def main():
    summary = {}

    # ---------------- Sco-Cen ----------------
    sc = Table.read(data("scocen_lodestar.ecsv"))
    XYZ = np.column_stack([sc["X"], sc["Y"], sc["Z"]]).astype(float)
    sig_d = (np.asarray(sc["e_Dist"], float) + np.asarray(sc["E_Dist"], float)) / 2
    cl = Table.read(data("scocen_clusters.ecsv"))
    cname = {int(a): f"{str(b).strip()}/{str(c).strip()}"
             for a, b, c in zip(cl["SigMA"], cl["Region"], cl["Group"])}
    groups = np.array([cname.get(int(v), f"SigMA{int(v)}") for v in sc["SigMA"]])
    summary["scocen"], det2_sc = run_region(
        "SCO-CEN", XYZ, sig_d, groups, 4000, sc, "published SigMA groups")
    sc["detected2D"] = det2_sc
    sc.write(data("scocen_lodestar.ecsv"), format="ascii.ecsv", overwrite=True)
    print("  wrote detected2D back to scocen_lodestar.ecsv\n")

    # ---------------- Orion ----------------
    orr = Table.read(data("orion_lodestar.ecsv"))
    XYZ = np.column_stack([orr["X"], orr["Y"], orr["Z"]]).astype(float)
    sig_d = np.asarray(orr["sigma_d"], float)
    det = np.asarray(orr["detected"], bool)
    stab = np.asarray(orr["stability"], float)
    # single-linkage groups on the stable detections; everything else unlabelled
    sel = np.flatnonzero(det & (stab > 0.5))
    P = XYZ[sel]
    pairs = cKDTree(P).query_pairs(LINK_PC, output_type="ndarray")
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                   shape=(len(P),) * 2)
    _, cc = connected_components(g, directed=False)
    groups = np.full(len(XYZ), "field", dtype=object)
    groups[sel] = [f"g{c:02d}" for c in cc]
    groups = np.array([str(v) for v in groups])
    summary["orion"], _ = run_region(
        "ORION", XYZ, sig_d, groups, 2500, orr,
        f"single-linkage at {LINK_PC:.0f} pc on stable detections")

    out = DATA / "results_3d.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
