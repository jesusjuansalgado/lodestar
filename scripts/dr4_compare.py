"""
Gaia DR3 against DR4: the 3D results rerun on the new astrometry.

The forecast (lodestar.dr4, scripts/dr4_readiness.py) propagated the DR3 error
bars forward on ESA's performance model. This script replaces the forecast
with the measurement, in four parts:

  1. precision   -- per-star sigma_plx and sigma_pm ratios DR3/DR4 on the same
                    stars, against the model's x1.34 and x2.37, by magnitude
  2. detection   -- LODESTAR 3D (and the 2D tangent-plane control) on each
                    release, plus detection stability under resampling
  3. LOS         -- line-of-sight alignment excess with its permutation
                    control and sky-block bootstrap (depth_diagnostic.stage_los)
  4. depths      -- per-group intrinsic depths with member bootstrap and the
                    parallax-systematics Monte Carlo (depth_diagnostic.stage_depths)

Two samples per region:

  * Orion -- the run_orion.py selection (1.8 < plx < 4.0, RUWE < 1.4,
    plx/e > 20) applied to each release's own values, and the COMMON set that
    passes in both, which isolates the astrometry from the selection. Groups
    are single-linkage on the DR3 stable detections (as in the paper) and the
    same memberships are used for DR4, so a depth change is the astrometry.
  * Sco-Cen -- DR3 is the published SigMA XYZ and distance posteriors exactly
    as in the paper; DR4 is 1/plx along the DR4 direction for the same stars.
    Groups are the SigMA labels in both.

    python scripts/fetch/12_fetch_dr4.py     # once
    python scripts/dr4_compare.py            # -> data/results_dr4.json
"""
import json
import sys
import time
import warnings

import numpy as np
from astropy.table import Table, join
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from lodestar import lodestar, lodestar_resampled
from lodestar.dr4 import DR4_PARALLAX_GAIN, DR4_PM_GAIN
from lodestar.paths import DATA, data

import depth_diagnostic as dd
from paper_figures import name_orion
from run_3d_extended import tangent_plane

warnings.filterwarnings("ignore")
K, QREF = (4, 8, 16, 32), 0.75
KBG = {"Orion": 2500, "Sco-Cen": 4000}
N_DRAWS = 30
OUT = {}


def log(*a):
    print(*a, flush=True)


def unit_vec(l, b):
    return np.column_stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)])


def orion_ok(plx, eplx, ruwe):
    return np.isfinite(plx) & (plx > 1.8) & (plx < 4.0) & (ruwe < 1.4) & (plx / eplx > 20)


# ------------------------------------------------------------------ inputs
def load_orion():
    t3 = Table.read(data("orion_dr3_match.ecsv"))
    t4 = Table.read(data("orion_dr4_match.ecsv"))
    keep3 = ["dr2_source_id", "l", "b", "parallax", "parallax_error", "pmra_error",
             "pmdec_error", "ruwe", "phot_g_mean_mag"]
    keep4 = keep3 + ["dr4_source_id", "unreliable_astrometry", "tentative_parallax_bias"]
    t = join(t3[keep3], t4[keep4], keys="dr2_source_id", table_names=["3", "4"])
    log(f"Orion: {len(t3)} DR3 and {len(t4)} DR4 counterparts, {len(t)} in both")
    f = lambda c, r: np.asarray(t[f"{c}_{r}"], float)
    ok3 = orion_ok(f("parallax", 3), f("parallax_error", 3), f("ruwe", 3))
    ok4 = orion_ok(f("parallax", 4), f("parallax_error", 4), f("ruwe", 4))
    unrel = np.nan_to_num(np.asarray(t["unreliable_astrometry"], float), nan=1.0)
    ok4 &= unrel == 0
    p3, p4 = f("parallax", 3), f("parallax", 4)
    zz = (1000 / p4 - 1000 / p3) / np.hypot((1000 / p3) ** 2 * f("parallax_error", 3) / 1000,
                                           (1000 / p4) ** 2 * f("parallax_error", 4) / 1000)
    moved = ok3 & ok4 & (np.abs(zz) > 5)
    log(f"  distance moved >5 sigma DR3->DR4 among stars passing both: {moved.sum()}"
        f" -- excluded from the common set")
    t.meta["n_moved"] = int(moved.sum())
    t.meta["moved"] = moved
    log(f"  selection passed: DR3 {ok3.sum()}, DR4 {ok4.sum()}, both {(ok3 & ok4).sum()}"
        f"   (DR3-only {(ok3 & ~ok4).sum()}, DR4-only {(ok4 & ~ok3).sum()})")
    unrel = np.asarray(t["unreliable_astrometry"], float)
    log(f"  DR4 unreliable_astrometry set on {int(np.nansum(unrel[ok4] > 0))} of the DR4 selection")
    return t, ok3, ok4


def region_dict(name, l, b, plx, eplx, G, groups, names, cell):
    return dict(name=name, unit=unit_vec(l, b), plx=plx, eplx=eplx, G=G, l=l, b=b,
                groups=groups, names=names, cell_deg=cell)


def orion_groups(XYZ, det, stab):
    sel = np.flatnonzero(det & (stab > 0.5))
    pairs = cKDTree(XYZ[sel]).query_pairs(dd.LINK_PC, output_type="ndarray")
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(sel),) * 2)
    _, cc = connected_components(g, directed=False)
    groups = np.full(len(XYZ), "field", dtype=object)
    groups[sel] = [f"g{c:02d}" for c in cc]
    groups = np.array([str(v) for v in groups])
    names = {}
    for gg in np.unique(groups):
        m = groups == gg
        if gg in dd.NOT_A_GROUP or m.sum() < dd.MIN_GROUP:
            continue
        lm = np.degrees(np.arctan2(XYZ[m, 1], XYZ[m, 0])) % 360
        bm = np.degrees(np.arcsin(XYZ[m, 2] / np.linalg.norm(XYZ[m], axis=1)))
        names[gg] = name_orion(float(np.median(lm)), float(np.median(bm))) or gg
    return groups, names


# ------------------------------------------------------------------ pieces
def precision(e3, e4, pm3, pm4, G):
    rp, rm = e3 / e4, pm3 / pm4
    bins = []
    for lo, hi in [(8, 12), (12, 14), (14, 16), (16, 17), (17, 18), (18, 19), (19, 21)]:
        m = (G >= lo) & (G < hi) & np.isfinite(rp)
        if m.sum() < 20:
            continue
        mm = m & np.isfinite(rm)
        bins.append(dict(G=[lo, hi], n=int(m.sum()), plx_gain=float(np.median(rp[m])),
                         pm_gain=float(np.median(rm[mm])) if mm.any() else float("nan"),
                         sigma_plx_dr3=float(np.median(e3[m])), sigma_plx_dr4=float(np.median(e4[m]))))
    return dict(plx_gain=float(np.nanmedian(rp)), pm_gain=float(np.nanmedian(rm)),
                model_plx_gain=float(DR4_PARALLAX_GAIN), model_pm_gain=float(DR4_PM_GAIN),
                by_G=bins)


def detect(name, XYZ, plx, eplx, seed):
    kbg = KBG[name]
    res = lodestar(XYZ, k=K, k_bg=kbg, q=0.01, qref=QREF)
    det = res.any_detected
    det2 = lodestar(tangent_plane(XYZ), k=K, k_bg=kbg, q=0.01, qref=QREF).any_detected
    d = np.linalg.norm(XYZ, axis=1)
    unit = XYZ / d[:, None]

    def sampler(rng):
        return unit * (1000.0 / np.clip(plx + rng.normal(0, eplx, len(plx)), 0.5, None))[:, None]
    mc = lodestar_resampled(sampler, n_draws=N_DRAWS, k=K, k_bg=kbg, q=0.01, qref=QREF, seed=seed)
    stab = mc["stability"]
    out = dict(n=int(len(XYZ)), detected_3d=int(det.sum()), frac_3d=float(det.mean()),
               detected_2d=int(det2.sum()), only_3d=int((det & ~det2).sum()),
               only_2d=int((det2 & ~det).sum()),
               stable_09=int((det & (stab > 0.9)).sum()), unstable_05=int((det & (stab < 0.5)).sum()),
               lam_ci68_width=float(np.median(mc["Lambda_hi"] - mc["Lambda_lo"])),
               sigma_d_median=float(np.median(d ** 2 * eplx / 1000)))
    return out, det, stab, res.Lambda_star


def show_det(tag, r):
    log(f"    {tag:10s} n={r['n']:5d}  sigma_d {r['sigma_d_median']:5.2f} pc   3D {r['detected_3d']:5d}"
        f" ({100*r['frac_3d']:.1f}%)  2D {r['detected_2d']:5d}  3D-only {r['only_3d']:5d}"
        f"  2D-only {r['only_2d']:4d}   stable>0.9 {r['stable_09']:5d}  <0.5 {r['unstable_05']:4d}"
        f"   CI68(Lam*) {r['lam_ci68_width']:.2f}")


# ------------------------------------------------------------------ regions
def run_orion():
    log("=" * 90 + "\nORION\n" + "=" * 90)
    t, ok3, ok4 = load_orion()
    f = lambda c, r: np.asarray(t[f"{c}_{r}"], float)
    G = f("phot_g_mean_mag", 4)
    both = ok3 & ok4 & ~t.meta["moved"]
    pm = lambda r: 0.5 * (f("pmra_error", r) + f("pmdec_error", r))
    prec = precision(f("parallax_error", 3)[both], f("parallax_error", 4)[both],
                     pm(3)[both], pm(4)[both], G[both])
    dplx = (f("parallax", 4) - f("parallax", 3))[both]
    prec["dplx_median_mas"] = float(np.median(dplx))
    prec["dplx_mad_mas"] = float(1.4826 * np.median(np.abs(dplx - np.median(dplx))))
    out = dict(n_match=len(t), n_sel_dr3=int(ok3.sum()), n_sel_dr4=int(ok4.sum()),
               n_common=int(both.sum()), n_moved_5sigma=t.meta["n_moved"], precision=prec)
    log_precision(prec)

    # detection on each release's own selection, and on the common stars
    log("  detection:")
    det_common, R = {}, {}
    bias = np.nan_to_num(np.asarray(t["tentative_parallax_bias"], float))
    out["tentative_parallax_bias_median_mas"] = float(np.median(bias[both]))
    out["tentative_parallax_bias_spread_mas"] = float(np.std(bias[both]))
    for rel, sel in [("DR3", ok3), ("DR4", ok4), ("DR3 common", both), ("DR4 common", both),
                     ("DR4 common zp", both)]:
        r = "3" if rel.startswith("DR3") else "4"
        l, b = np.radians(f("l", r)[sel]), np.radians(f("b", r)[sel])
        plx, eplx = f("parallax", r)[sel], f("parallax_error", r)[sel]
        if rel.endswith("zp"):          # DR4's own zero-point estimate, DR3 sign convention
            plx = plx - bias[sel]
            r = "4c"
        XYZ = unit_vec(l, b) * (1000 / plx)[:, None]
        res, det, stab, lam = detect("Orion", XYZ, plx, eplx, seed=4)
        out[rel] = res
        show_det(rel, res)
        if "common" in rel:
            det_common[r] = (det, stab, XYZ)
            R[r] = (l, b, plx, eplx)
    d3, d4 = det_common["3"][0], det_common["4"][0]
    out["common_agreement"] = dict(both=int((d3 & d4).sum()), dr3_only=int((d3 & ~d4).sum()),
                                   dr4_only=int((d4 & ~d3).sum()), agreement=float((d3 == d4).mean()))
    log(f"    common stars: detected in both {out['common_agreement']['both']}, DR3 only "
        f"{out['common_agreement']['dr3_only']}, DR4 only {out['common_agreement']['dr4_only']}")

    # groups defined once, on DR3 (as in the paper), reused for DR4
    groups, names = orion_groups(det_common["3"][2], det_common["3"][0], det_common["3"][1])
    g4, n4 = orion_groups(det_common["4"][2], det_common["4"][0], det_common["4"][1])
    out["n_groups_dr4_defined"] = len(n4)
    lab = {"3": "DR3", "4": "DR4", "4c": "DR4zp"}
    regs = {r: region_dict(f"Orion {lab[r]}", *R[r], G[both], groups, names, 2.0) for r in R}
    return out, regs


def load_scocen():
    """The Sco-Cen common sample: SigMA members with a reliable DR4 counterpart that
    did not move by > 5 sigma, with DR3 (SigMA posteriors) and DR4 (1/plx) positions."""
    s = Table.read(data("scocen_sigma.ecsv"))
    m4 = Table.read(data("scocen_dr4_match.ecsv"))
    s["dr3_source_id"] = np.asarray(s["GaiaDR3"], np.int64)
    t = join(s, m4, keys="dr3_source_id")
    log(f"Sco-Cen: {len(s)} SigMA stars, {len(t)} with a DR4 counterpart")
    XYZ3 = np.column_stack([t["X"], t["Y"], t["Z"]]).astype(float)
    d3 = np.linalg.norm(XYZ3, axis=1)
    sd3 = (np.asarray(t["e_Dist"], float) + np.asarray(t["E_Dist"], float)) / 2
    plx3, eplx3 = 1000 / d3, sd3 * (1000 / d3) ** 2 / 1000
    plx4, eplx4 = np.asarray(t["parallax"], float), np.asarray(t["parallax_error"], float)
    ruwe4 = np.nan_to_num(np.asarray(t["ruwe"], float), nan=99.0)
    unrel = np.nan_to_num(np.asarray(t["unreliable_astrometry"], float), nan=1.0)
    has = np.isfinite(plx4) & (plx4 > 0) & np.isfinite(eplx4)
    qual = has & (ruwe4 < 1.4) & (plx4 / eplx4 > 10) & (unrel == 0)
    z = (1000 / np.where(has, plx4, np.nan) - d3) / np.hypot(sd3, (1000 / np.where(has, plx4, 1)) ** 2 * eplx4 / 1000)
    moved = qual & (np.abs(z) > 5)
    ok = qual & ~moved
    log(f"  with a DR4 parallax: {has.sum()};  DR4 quality (RUWE<1.4, plx/e>10, reliable): {qual.sum()};"
        f"  distance moved >5 sigma DR3->DR4: {moved.sum()} ({100*moved.sum()/qual.sum():.1f}%) -- excluded from both")
    moved_info = dict(n_with_plx=int(has.sum()), n_quality=int(qual.sum()), n_moved_5sigma=int(moved.sum()),
                      median_z=float(np.median(z[ok])))
    t, XYZ3, plx3, eplx3, plx4, eplx4 = t[ok], XYZ3[ok], plx3[ok], eplx3[ok], plx4[ok], eplx4[ok]
    l4, b4 = np.radians(np.asarray(t["l"], float)), np.radians(np.asarray(t["b"], float))
    XYZ4 = unit_vec(l4, b4) * (1000 / plx4)[:, None]
    G = np.asarray(t["phot_g_mean_mag"], float)
    cl = Table.read(data("scocen_clusters.ecsv"))
    cname = {int(a): f"{str(b_).strip()}/{str(c).strip()}"
             for a, b_, c in zip(cl["SigMA"], cl["Region"], cl["Group"])}
    groups = np.array([cname.get(int(v), f"SigMA{int(v)}") for v in t["SigMA"]])
    return dict(t=t, XYZ3=XYZ3, plx3=plx3, eplx3=eplx3, XYZ4=XYZ4, plx4=plx4, eplx4=eplx4,
                l4=l4, b4=b4, G=G, groups=groups, moved_info=moved_info)


def run_scocen():
    log("=" * 90 + "\nSCO-CEN\n" + "=" * 90)
    S = load_scocen()
    t, XYZ3, plx3, eplx3, XYZ4, plx4, eplx4 = (S[k] for k in ("t", "XYZ3", "plx3", "eplx3", "XYZ4", "plx4", "eplx4"))
    l4, b4, G, groups, moved_info = S["l4"], S["b4"], S["G"], S["groups"], S["moved_info"]

    # sigma_pm at DR3 is not in the SigMA table: the gain is reported for parallax only,
    # with the DR3 sigma_plx implied by the published distance posteriors
    prec = precision(eplx3, eplx4, np.full_like(eplx3, np.nan), np.full_like(eplx4, np.nan), G)
    prec["note"] = ("DR3 sigma_plx implied by SigMA's distance posteriors, not the catalogue "
                    "parallax_error; pm gain not measurable from the SigMA table")
    dd_ = np.linalg.norm(XYZ4, axis=1) - np.linalg.norm(XYZ3, axis=1)
    prec["ddist_median_pc"] = float(np.median(dd_))
    prec["ddist_mad_pc"] = float(1.4826 * np.median(np.abs(dd_ - np.median(dd_))))
    out = dict(n=len(t), precision=prec, sample=moved_info)
    log_precision(prec)

    log("  detection:")
    dets = {}
    for rel, XYZ, plx, eplx in [("DR3", XYZ3, plx3, eplx3), ("DR4", XYZ4, plx4, eplx4)]:
        res, det, _, _ = detect("Sco-Cen", XYZ, plx, eplx, seed=2)
        out[rel] = res
        dets[rel] = det
        show_det(rel, res)
    out["common_agreement"] = dict(both=int((dets["DR3"] & dets["DR4"]).sum()),
                                   dr3_only=int((dets["DR3"] & ~dets["DR4"]).sum()),
                                   dr4_only=int((dets["DR4"] & ~dets["DR3"]).sum()),
                                   agreement=float((dets["DR3"] == dets["DR4"]).mean()))

    names = {g: g for g in np.unique(groups)}
    # per-group recovery, both releases
    rec = {}
    for g in np.unique(groups):
        m = groups == g
        rec[g] = dict(n=int(m.sum()), dr3=float(dets["DR3"][m].mean()), dr4=float(dets["DR4"][m].mean()))
    out["recovery"] = rec
    out["groups_over_half"] = {r: int(sum(v[r.lower()] > 0.5 for v in rec.values())) for r in ("DR3", "DR4")}
    log(f"    SigMA groups with >50% detected: DR3 {out['groups_over_half']['DR3']}/37,"
        f" DR4 {out['groups_over_half']['DR4']}/37")

    l3 = np.arctan2(XYZ3[:, 1], XYZ3[:, 0]); b3 = np.arcsin(XYZ3[:, 2] / np.linalg.norm(XYZ3, axis=1))
    regs = {"3": region_dict("Sco-Cen DR3", l3, b3, plx3, eplx3, None, groups, names, 5.0),
            "4": region_dict("Sco-Cen DR4", l4, b4, plx4, eplx4, G, groups, names, 5.0)}
    return out, regs


def log_precision(p):
    log(f"  precision, same stars: sigma_plx DR3/DR4 = {p['plx_gain']:.3f} (model {p['model_plx_gain']:.3f})"
        + ("" if not np.isfinite(p["pm_gain"]) else
           f"   sigma_pm DR3/DR4 = {p['pm_gain']:.3f} (model {p['model_pm_gain']:.3f})"))
    for bn in p["by_G"]:
        log(f"    G {bn['G'][0]:>2d}-{bn['G'][1]:<2d} n={bn['n']:5d}  sigma_plx {1000*bn['sigma_plx_dr3']:6.1f}"
            f" -> {1000*bn['sigma_plx_dr4']:6.1f} uas  (x{bn['plx_gain']:.2f})"
            + ("" if not np.isfinite(bn["pm_gain"]) else f"   pm x{bn['pm_gain']:.2f}"))


LAB = {"3": "DR3", "4": "DR4", "4c": "DR4zp"}


def depth_and_los(regs, key):
    log(f"  line of sight:")
    los = {r: dd.stage_los(regs[r], 11) for r in regs}
    log(f"  group depths (same memberships, every release):")
    dep = {r: dd.stage_depths(regs[r], 31) for r in regs}
    return dict(los={LAB[r]: v for r, v in los.items()},
                depths={LAB[r]: v for r, v in dep.items()},
                resolved={LAB[r]: [sum(x["resolved"] for x in v), len(v)] for r, v in dep.items()})


def main(argv):
    t0 = time.time()
    which = argv[1:] or ["orion", "scocen"]
    for key in which:
        out, regs = run_orion() if key == "orion" else run_scocen()
        out.update(depth_and_los(regs, key))
        OUT[key] = out
        log(f"  [{(time.time()-t0)/60:.1f} min]\n")
    path = DATA / "results_dr4.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(OUT)
    path.write_text(json.dumps(old, indent=1))
    log(f"wrote {path}")


if __name__ == "__main__":
    main(sys.argv)
