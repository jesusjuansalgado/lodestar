"""
Disc test with the phase-space prototype: does disc loss in Orion follow spatial density or intrinsic
kinematic coldness, each at fixed values of the other?

Inputs: the Orion test stars of the disc study (isolated, named groups, WISE-classifiable; primary strata
group x colour x G) and, from phase_prototype.py, for every star:
  lam_x      Lambda* (3D spatial contrast, DR4)
  cold_res   log2(group / local velocity dispersion) with the local linear flow removed: intrinsic
             kinematic coldness of the star's neighbourhood (32 nearest sky neighbours against 800 group
             members); its detection flag at q = 0.01
  cold_raw   the same with the flow kept
  clump      velocity clump within the own group (a second kinematic population)
  coupling   the star moves with its sky neighbours within the own group (rank-score test, flow kept)
  coupling_res  the same with the local linear flow removed
Analyses (the primary one, specified before looking: lam_x and cold_res together within strata):
  1 each quantity alone and the two together (odds per standard deviation), and their correlation
  2 disc fractions in the 2x2 of dense half (lam_x above the group median) x intrinsically cold
  3 the same model within the warm populations only (where the residual association lives); coupling
    within velocity components (warm only, and all), with the components as strata
  4 cross-validated gain over strata alone (sky-block folds), and leave one group out, for Lambda*,
    intrinsic coldness, coupling (with and without the flow) and Lambda* with coupling

    python scripts/phase_discs.py   -> data/results_phase_discs.json
"""
import json
import warnings

import numpy as np
from astropy.table import Table, join
from scipy.stats import spearmanr

from lodestar.paths import DATA, data

import disc_checks as dc
import disc_density as dd
import disc_inv_environment as die
import disc_inv_populations as dip
import disc_review as drv

warnings.filterwarnings("ignore")
NAMED = dc.NAMED
COLS = {"spatial density (Lambda*)": "lam_x", "intrinsic coldness (flow removed)": "cold_res",
        "coldness with the flow": "cold_raw", "second kinematic population (clump)": "clump",
        "neighbours share velocity (coupling)": "coupling", "coupling, flow removed": "coupling_res"}


def log(*a):
    print(*a, flush=True)


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c], float), np.nan)


def odds(y, cols, lab):
    b, e, _ = die.fit(y, cols, lab)
    return [[float(np.exp(bi)), float(np.exp(bi - 1.96 * ei)), float(np.exp(bi + 1.96 * ei))] for bi, ei in zip(b, e)]


def z(v, k):
    return (v - np.nanmean(v[k])) / np.nanstd(v[k])


def main():
    o = dc.sample()
    g = np.asarray(o["group"]).astype(str)
    o = o[np.isin(g, NAMED) & (np.asarray(o["disc12"], int) >= 0)]
    ph = Table.read(data("phase_prototype_orion.ecsv"))
    ph = Table({"dr4_source_id": ph["dr4_source_id"], "cold_res": ph["lam_t_group_res"], "cold_raw": ph["lam_t_group"],
                "cold_det": ph["det_t_group_res"], "clump": ph["lam_v_group"], "coupling": ph["lam_c_group"], "coupling_res": ph["lam_c_group_res"],
                "core_ph": ph["core"]})
    o = join(o, ph, keys="dr4_source_id", join_type="left")
    o["lam_x"] = fl(o, "lam4")
    lab, keep = dc.quiet(dd.strata, o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    y = np.asarray(o["disc"], int)
    V = {k: fl(o, c) for k, c in COLS.items()}
    ok = keep & np.all(np.isfinite(np.column_stack(list(V.values()))), axis=1)
    kk = dc.df.informative(lab, y, ok)
    gg = np.asarray(o["group"]).astype(str)
    out = {"n": int(kk.sum()), "n_disc": int(y[kk].sum()), "n_missing_phase": int((keep & ~ok).sum())}
    log(f"== {kk.sum()} test stars ({y[kk].sum()} discs) with every phase-space quantity; {out['n_missing_phase']} lack one")
    # correlations within groups
    lw = np.full(len(o), np.nan)
    cw = np.full(len(o), np.nan)
    for G_ in NAMED:
        k = kk & (gg == G_)
        lw[k] = V["spatial density (Lambda*)"][k] - V["spatial density (Lambda*)"][k].mean()
        cw[k] = V["intrinsic coldness (flow removed)"][k] - V["intrinsic coldness (flow removed)"][k].mean()
    out["rho_within_groups"] = float(spearmanr(lw[kk], cw[kk]).statistic)
    log(f"   Spearman(Lambda*, intrinsic coldness) within groups: {out['rho_within_groups']:+.2f}")
    # 1 alone and together
    out["alone"] = {}
    log("\n== 1 odds per standard deviation, within strata")
    for name, v in V.items():
        r = odds(y[kk], [z(v, kk)[kk]], lab[kk])[0]
        out["alone"][name] = r
        log(f"   {name:38s} alone {r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}]")
    zl, zc = z(V["spatial density (Lambda*)"], kk), z(V["intrinsic coldness (flow removed)"], kk)
    j = odds(y[kk], [zl[kk], zc[kk]], lab[kk])
    out["joint_primary"] = dict(lambda_x=j[0], cold_res=j[1])
    log(f"   PRIMARY, together: Lambda* {j[0][0]:.2f} [{j[0][1]:.2f}, {j[0][2]:.2f}]; intrinsic coldness {j[1][0]:.2f} [{j[1][1]:.2f}, {j[1][2]:.2f}]")
    zs = [z(V[n], kk)[kk] for n in COLS]
    ja = odds(y[kk], zs, lab[kk])
    out["joint_all"] = {n: r for n, r in zip(COLS, ja)}
    log("   all together: " + "; ".join(f"{n.split(' (')[0]} {r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}]" for n, r in zip(COLS, ja)))
    # 2 the 2x2
    core = np.zeros(len(o), bool)
    for G_ in NAMED:
        k = gg == G_
        core[k] = V["spatial density (Lambda*)"][k] > np.nanmedian(V["spatial density (Lambda*)"][k])
    cold = np.asarray(o["cold_det"], bool) if "cold_det" in o.colnames else np.zeros(len(o), bool)
    cold = np.ma.filled(np.ma.asarray(o["cold_det"]), False).astype(bool)
    out["two_by_two"] = {}
    log("\n== 2 disc fractions: dense half x intrinsically cold (detected at q = 0.01, flow removed)")
    for name, m in (("dense, cold", core & cold), ("dense, not cold", core & ~cold), ("sparse, cold", ~core & cold), ("sparse, not cold", ~core & ~cold)):
        k = kk & m
        lo, hi = drv.wilson(int(y[k].sum()), int(k.sum()))
        out["two_by_two"][name] = [int(y[k].sum()), int(k.sum()), float(y[k].mean()) if k.any() else None, lo, hi]
        log(f"   {name:18s} {y[k].sum():3d}/{k.sum():4d} = {100 * y[k].mean():5.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]")
    jb = odds(y[kk], [core[kk].astype(float), cold[kk].astype(float)], lab[kk])
    out["two_by_two_odds"] = dict(dense=jb[0], cold=jb[1])
    log(f"   together within strata: dense half {jb[0][0]:.2f} [{jb[0][1]:.2f}, {jb[0][2]:.2f}]; intrinsically cold {jb[1][0]:.2f} [{jb[1][1]:.2f}, {jb[1][2]:.2f}]")
    # 3 warm populations only
    vc = np.ma.filled(np.ma.asarray(o["vcomp"]).astype(str), "")
    warm = np.array([x.endswith(("|hot", "|mid", "|single")) for x in vc])
    t = o[warm].copy()
    t["group"] = t["vcomp"]
    lab3, keep3 = dc.quiet(dd.strata, t, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    y3 = np.asarray(t["disc"], int)
    l3, c3 = fl(t, "lam_x"), fl(t, "cold_res")
    k3 = dc.df.informative(lab3, y3, keep3 & np.isfinite(l3) & np.isfinite(c3))
    a3 = odds(y3[k3], [z(l3, k3)[k3]], lab3[k3])[0]
    b3 = odds(y3[k3], [z(c3, k3)[k3]], lab3[k3])[0]
    j3 = odds(y3[k3], [z(l3, k3)[k3], z(c3, k3)[k3]], lab3[k3])
    out["warm_only"] = dict(n=int(k3.sum()), n_disc=int(y3[k3].sum()), lambda_alone=a3, cold_alone=b3, joint_lambda=j3[0], joint_cold=j3[1])
    log(f"\n== 3 warm populations only ({k3.sum()} stars, {y3[k3].sum()} discs): Lambda* alone {a3[0]:.2f} [{a3[1]:.2f}, {a3[2]:.2f}], "
        f"coldness alone {b3[0]:.2f} [{b3[1]:.2f}, {b3[2]:.2f}]; together Lambda* {j3[0][0]:.2f} [{j3[0][1]:.2f}, {j3[0][2]:.2f}], "
        f"coldness {j3[1][0]:.2f} [{j3[1][1]:.2f}, {j3[1][2]:.2f}]")
    # 3b coupling within velocity components: does it survive once the kinematic populations are strata?
    out["coupling_within_components"] = {}
    for nm, sel in (("warm components", warm), ("all components", vc != "")):
        t = o[sel].copy()
        t["group"] = t["vcomp"]
        lb, kp = dc.quiet(dd.strata, t, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
        yb = np.asarray(t["disc"], int)
        lx, cp, cr = fl(t, "lam_x"), fl(t, "coupling"), fl(t, "coupling_res")
        kb = dc.df.informative(lb, yb, kp & np.isfinite(lx) & np.isfinite(cp) & np.isfinite(cr))
        r = dict(n=int(kb.sum()), n_disc=int(yb[kb].sum()),
                 coupling_alone=odds(yb[kb], [z(cp, kb)[kb]], lb[kb])[0],
                 coupling_res_alone=odds(yb[kb], [z(cr, kb)[kb]], lb[kb])[0],
                 joint=dict(zip(("lambda_x", "coupling"), odds(yb[kb], [z(lx, kb)[kb], z(cp, kb)[kb]], lb[kb]))))
        out["coupling_within_components"][nm] = r
        log(f"   coupling within {nm} ({r['n']} stars, {r['n_disc']} discs; strata velocity component x colour x G): "
            f"alone {r['coupling_alone'][0]:.2f} [{r['coupling_alone'][1]:.2f}, {r['coupling_alone'][2]:.2f}], flow removed "
            f"{r['coupling_res_alone'][0]:.2f} [{r['coupling_res_alone'][1]:.2f}, {r['coupling_res_alone'][2]:.2f}]; with Lambda*: "
            f"Lambda* {r['joint']['lambda_x'][0]:.2f} [{r['joint']['lambda_x'][1]:.2f}, {r['joint']['lambda_x'][2]:.2f}], "
            f"coupling {r['joint']['coupling'][0]:.2f} [{r['joint']['coupling'][1]:.2f}, {r['joint']['coupling'][2]:.2f}]")
    # 4 cross-validation and leave one group out
    o2 = o[kk]
    o2["cold_res"], o2["lam_x"] = fl(o2, "cold_res"), fl(o2, "lam_x")
    o2["coupling"], o2["coupling_res"] = fl(o2, "coupling"), fl(o2, "coupling_res")
    models = {"strata only": [], "Lambda*": ["lam_x"], "intrinsic coldness": ["cold_res"], "both": ["lam_x", "cold_res"],
              "coupling": ["coupling"], "coupling, flow removed": ["coupling_res"], "Lambda* + coupling": ["lam_x", "coupling"]}
    out["cv"] = dip.cv(o2, models)
    log("\n== 4 cross-validated gain over strata alone (20 x 10-fold, sky blocks)")
    for m, r in out["cv"].items():
        log(f"   {m:22s} {r['gain_mean']:+6.2f} +- {r['gain_sd']:.2f}")
    lab2, keep2 = dc.quiet(dd.strata, o2, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    y2 = np.asarray(o2["disc"], int)
    g2 = np.array([L.split("|")[0] for L in lab2])
    out["logo"] = {}
    for name, cols in (("Lambda*", ["lam_x"]), ("intrinsic coldness", ["cold_res"]), ("both", ["lam_x", "cold_res"]),
                       ("coupling", ["coupling"]), ("coupling, flow removed", ["coupling_res"]), ("Lambda* + coupling", ["lam_x", "coupling"])):
        Vm = np.column_stack([fl(o2, c) for c in cols])
        res = {}
        for G_ in NAMED:
            tr, te = keep2 & (g2 != G_), keep2 & (g2 == G_)
            ktr, kte = dc.df.informative(lab2, y2, tr), dc.df.informative(lab2, y2, te)
            mu, sd = Vm[ktr].mean(0), Vm[ktr].std(0)
            Z = (Vm - mu) / sd
            b, _, _ = die.fit(y2[ktr], [Z[ktr, i] for i in range(Vm.shape[1])], lab2[ktr])
            res[G_] = float(die.intercepts_ll(y2[kte], Z[kte] @ b, lab2[kte]) - die.intercepts_ll(y2[kte], np.zeros(kte.sum()), lab2[kte]))
        out["logo"][name] = dict(total=float(sum(res.values())), groups=res)
        log(f"   leave one group out, {name:20s} total {sum(res.values()):+6.2f} (" + ", ".join(f"{k.replace('$', '').replace(chr(92), '')} {v:+.2f}" for k, v in res.items()) + ")")
    (DATA / "results_phase_discs.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
