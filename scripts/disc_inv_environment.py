"""
Investigation, analyses I1 and I3: which environmental quantity carries the Orion disc signal,
and does the relation generalise from one group to another?

For every Orion test star (isolated, in a named group, classifiable by WISE) we assemble the
candidate quantities, each labelled by what kind of quantity it is:

  measured        lam4 (3D density contrast, LODESTAR); sky surface density of all sample
                  stars within 0.5, 1 and 2 pc (projected at the group distance); distance from
                  the centre of the star's velocity population on the sky; local dispersion of
                  tangential velocity among the 20 nearest group members on the sky; offset of
                  the star's distance from its group's median distance (signed and absolute)
  bounds          absolute density upper bound (2D) and lower bound (3D) of disc_age_env.py
  reconstructed   density at the group's age and the peak density along the straight-line DR4
  (post-expansion) track, and the integrated encounter probability (disc_traceback.py)
  model-dependent present-day FUV flux from the DR4 hot stars in 3D (disc_fuv_full.py)
  population      cold velocity component (disc_generations.py)
  age proxy       photometric dM (disc_age.py)

Three analyses:
  within strata   one variable at a time (odds per standard deviation, gain in log-likelihood
                  over the strata alone) and jointly with Lambda* (does Lambda* keep its effect?)
  leave one group out
                  slopes fitted on three groups are carried to the fourth, where only stratum
                  intercepts are refitted; the gain in held-out log-likelihood over intercepts
                  alone measures how far each relation generalises (positive = it predicts
                  which stars have discs in a group it never saw)
  depth           is disc presence related to a star's distance offset from its group, and does
                  Lambda* keep its effect with that offset in the model? (populations at
                  different depths would make the 3D contrast differ for reasons unrelated to
                  the local environment)

Exploratory except the Lambda* leave-one-group-out test, which was specified before running.

    python scripts/disc_inv_environment.py   -> data/results_inv_environment.json
"""
import json
import warnings

import numpy as np
from astropy.table import Table, join
from scipy.optimize import brentq
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from carina_inference import logit_fit
from lodestar.paths import DATA, data

import disc_checks as dc
import disc_density as dd
import disc_origins as dor

warnings.filterwarnings("ignore")
NAMED = dc.NAMED


def log(*a):
    print(*a, flush=True)


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c], float), np.nan)


def assemble():
    o = dc.sample()
    g = np.asarray(o["group"]).astype(str)
    o = o[np.isin(g, NAMED) & (np.asarray(o["disc12"], int) >= 0)]
    ts = Table.read(data("disc_orion_test_stars.ecsv"))["dr4_source_id", "niso", "n3d"]
    tb = Table.read(data("disc_orion_traceback.ecsv"))["dr4_source_id", "n_age", "n_peak", "p_enc"]
    fu = Table.read(data("fuv_orion.ecsv"))["dr4_source_id", "g0_3d"]
    for t in (ts, tb, fu):
        o = join(o, t, keys="dr4_source_id", join_type="left")
    ft = dor.frame_table()
    o = join(o, ft["dr4_source_id", "px", "py", "vx", "vy"], keys="dr4_source_id", join_type="left")
    gall = np.asarray(ft["grp_all"]).astype(str)
    P = np.column_stack([ft["px"], ft["py"]])
    V = np.column_stack([ft["vx"], ft["vy"]])
    og = np.asarray(o["group"]).astype(str)
    Po = np.column_stack([fl(o, "px"), fl(o, "py")])
    # sky surface density of all sample stars at physical radii (projected at the group distance)
    tree = cKDTree(P)
    for r in (0.5, 1.0, 2.0):
        cnt = np.array([len(tree.query_ball_point(p, r)) - 1 if np.all(np.isfinite(p)) else -1 for p in Po])
        o[f"sig_{r}"] = np.where(cnt >= 0, np.log10((cnt + 0.5) / (np.pi * r ** 2)), np.nan)
    # distance from the centre of the star's velocity population, and local velocity dispersion
    vc = np.asarray(o["vcomp"]).astype(str)
    vall = dict(zip(np.asarray(ft["dr4_source_id"], np.int64), range(len(ft))))
    from disc_generations import assign_components
    vel, _ = assign_components()
    vcall = dict(zip(np.asarray(vel["dr4_source_id"], np.int64), np.asarray(vel["vcomp"]).astype(str)))
    comp_all = np.array([vcall.get(int(s), "") for s in np.asarray(ft["dr4_source_id"], np.int64)])
    o["d_centre"] = np.nan
    o["sig_v"] = np.nan
    for c in np.unique(vc):
        if not c or c.endswith("none"):
            continue
        m = comp_all == c
        cen = np.nanmedian(P[m], axis=0)
        k = vc == c
        o["d_centre"][k] = np.hypot(Po[k, 0] - cen[0], Po[k, 1] - cen[1])
    for gg in NAMED:
        m = (gall == gg) & np.all(np.isfinite(V), axis=1) & (np.linalg.norm(V - np.nanmedian(V[gall == gg], 0), axis=1) < 10)
        tr = cKDTree(P[m])
        k = np.flatnonzero(og == gg)
        _, idx = tr.query(Po[k], k=21)
        Vm = V[m]
        sv = []
        for row in idx:
            vv = Vm[row[1:]]
            sv.append(np.sqrt(0.5 * np.sum((1.4826 * np.median(np.abs(vv - np.median(vv, 0)), 0)) ** 2)))
        o["sig_v"][k] = sv
    # distance offset from the group's median distance
    d = np.sqrt(fl(o, "X") ** 2 + fl(o, "Y") ** 2 + fl(o, "Z") ** 2)
    o["dist"] = d
    o["d_off"] = np.nan
    for gg in NAMED:
        k = og == gg
        o["d_off"][k] = d[k] - np.median(d[k])
    o["abs_d_off"] = np.abs(fl(o, "d_off"))
    for c in ("niso", "n3d", "n_age", "n_peak", "g0_3d"):
        o[f"log_{c}"] = np.log10(np.clip(fl(o, c), 1e-6, None))
    o["log_p_enc"] = np.log10(np.clip(fl(o, "p_enc"), 1e-12, None))
    o["cold"] = np.char.endswith(vc, "|cold").astype(float)
    return o


VARS = {  # name: (column, kind)
    "Lambda* (3D contrast)": ("lam4", "measured"),
    "sky density, 0.5 pc": ("sig_0.5", "measured"),
    "sky density, 1 pc": ("sig_1.0", "measured"),
    "sky density, 2 pc": ("sig_2.0", "measured"),
    "absolute density, upper bound (2D)": ("log_niso", "bound"),
    "absolute density, lower bound (3D)": ("log_n3d", "bound"),
    "density at the group's age": ("log_n_age", "reconstructed"),
    "peak density along the track": ("log_n_peak", "reconstructed"),
    "integrated encounter probability": ("log_p_enc", "reconstructed"),
    "FUV flux (3D)": ("log_g0_3d", "model-dependent"),
    "distance from population centre": ("d_centre", "measured"),
    "local velocity dispersion": ("sig_v", "measured"),
    "cold population": ("cold", "population"),
    "photometric age proxy": ("dM", "age proxy"),
    "distance offset (signed)": ("d_off", "measured"),
    "distance offset (absolute)": ("abs_d_off", "measured"),
}


def fit(y, cols, lab, offset=None):
    S = np.unique(lab)
    X = np.column_stack(cols + [(lab == L).astype(float) for L in S]) if cols else np.column_stack([(lab == L).astype(float) for L in S])
    b, _ = logit_fit(X, y.astype(float))
    pr = np.clip(1 / (1 + np.exp(-np.clip(X @ b, -30, 30))), 1e-12, 1 - 1e-12)
    ll = float(np.sum(y * np.log(pr) + (1 - y) * np.log(1 - pr)))
    cov = np.linalg.inv(X.T @ (X * (pr * (1 - pr))[:, None]) + 1e-6 * np.eye(X.shape[1]))
    k = len(cols)
    return b[:k], np.sqrt(np.diag(cov)[:k]), ll


def intercepts_ll(y, off, lab):
    """Log-likelihood with the slopes fixed (offset) and one free intercept per stratum."""
    ll = 0.0
    for L in np.unique(lab):
        m = lab == L
        yy, oo = y[m], off[m]
        s = yy.sum()
        if s == 0 or s == len(yy):
            continue                                                        # uninformative stratum
        a = brentq(lambda a: np.sum(1 / (1 + np.exp(-(a + oo)))) - s, -40, 40)
        p = np.clip(1 / (1 + np.exp(-(a + oo))), 1e-12, 1 - 1e-12)
        ll += float(np.sum(yy * np.log(p) + (1 - yy) * np.log(1 - p)))
    return ll


def within_strata(o):
    lab, keep = dc.quiet(dd.strata, o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    y = np.asarray(o["disc"], int)
    lam = fl(o, "lam4")
    out = {}
    log("\n== within strata, one variable at a time (odds per standard deviation) and jointly with Lambda*")
    for name, (col, kind) in VARS.items():
        v = fl(o, col)
        ok = keep & np.isfinite(v) & np.isfinite(lam)
        kk = dc.df.informative(lab, y, ok)
        sd = np.nanstd(v[kk])
        z = (v[kk] - np.nanmean(v[kk])) / sd
        b, e, ll1 = fit(y[kk], [z], lab[kk])
        _, _, ll0 = fit(y[kk], [], lab[kk])
        zl = (lam[kk] - lam[kk].mean()) / lam[kk].std()
        r = dict(kind=kind, n=int(kk.sum()), n_disc=int(y[kk].sum()), sd=float(sd),
                 odds_per_sd=float(np.exp(b[0])), ci95=[float(np.exp(b[0] - 1.96 * e[0])), float(np.exp(b[0] + 1.96 * e[0]))],
                 dll=float(ll1 - ll0), rho_with_lambda=float(spearmanr(v[kk], lam[kk]).statistic))
        if col != "lam4":
            bl, el, llj = fit(y[kk], [zl, z], lab[kk])
            _, _, lll = fit(y[kk], [zl], lab[kk])
            r.update(joint_lambda_odds_per_sd=float(np.exp(bl[0])),
                     joint_lambda_ci95=[float(np.exp(bl[0] - 1.96 * el[0])), float(np.exp(bl[0] + 1.96 * el[0]))],
                     joint_var_odds_per_sd=float(np.exp(bl[1])),
                     joint_var_ci95=[float(np.exp(bl[1] - 1.96 * el[1])), float(np.exp(bl[1] + 1.96 * el[1]))],
                     dll_over_lambda=float(llj - lll), dll_lambda_over_var=float(llj - ll1))
        out[name] = r
        log(f"   {name:36s} [{kind:15s}] n={r['n']:4d}: {r['odds_per_sd']:.2f} [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}] dLL {r['dll']:5.1f}"
            + (f";  with Lambda*: Lambda* {r['joint_lambda_odds_per_sd']:.2f} [{r['joint_lambda_ci95'][0]:.2f}, {r['joint_lambda_ci95'][1]:.2f}],"
               f" variable {r['joint_var_odds_per_sd']:.2f}; rho(Lambda*) {r['rho_with_lambda']:+.2f}" if col != "lam4" else ""))
    return out


def logo(o):
    """Leave one group out: slopes from three groups predict the fourth."""
    lab, keep = dc.quiet(dd.strata, o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    y = np.asarray(o["disc"], int)
    g = np.array([L.split("|")[0] for L in lab])
    sets = {name: [col] for name, (col, _) in VARS.items()}
    sets.update({"Lambda* + cold population": ["lam4", "cold"], "Lambda* + age proxy": ["lam4", "dM"],
                 "Lambda* + FUV": ["lam4", "log_g0_3d"], "cold population + age proxy": ["cold", "dM"],
                 "Lambda* + cold + age + FUV": ["lam4", "cold", "dM", "log_g0_3d"]})
    out = {}
    log("\n== leave one group out: held-out gain in log-likelihood over stratum intercepts alone (positive = generalises)")
    for name, cols in sets.items():
        V = np.column_stack([fl(o, c) for c in cols])
        ok = keep & np.all(np.isfinite(V), axis=1)
        res = {}
        for gg in NAMED:
            tr = ok & (g != gg)
            te = ok & (g == gg)
            ktr = dc.df.informative(lab, y, tr)
            kte = dc.df.informative(lab, y, te)
            mu, sd = V[ktr].mean(0), V[ktr].std(0)
            Z = (V - mu) / sd
            b, e, _ = fit(y[ktr], [Z[ktr, i] for i in range(len(cols))], lab[ktr])
            off = Z[kte] @ b
            gain = intercepts_ll(y[kte], off, lab[kte]) - intercepts_ll(y[kte], np.zeros(kte.sum()), lab[kte])
            bo, eo, _ = fit(y[kte], [Z[kte, i] for i in range(len(cols))], lab[kte])
            res[gg] = dict(n=int(kte.sum()), n_disc=int(y[kte].sum()), gain=float(gain),
                           train_odds=[float(np.exp(x)) for x in b], own_odds=[float(np.exp(x)) for x in bo])
        tot = float(sum(r["gain"] for r in res.values()))
        out[name] = dict(columns=cols, total_gain=tot, groups=res, n_positive=int(sum(r["gain"] > 0 for r in res.values())))
        log(f"   {name:36s} total {tot:+6.2f}  (" + ", ".join(f"{gg.replace('$', '').replace(chr(92), '')} {r['gain']:+.2f}" for gg, r in res.items()) + ")")
    return out


def depth(o):
    """Is the 3D signal a depth effect: populations at different distances within a group?"""
    lab, keep = dc.quiet(dd.strata, o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    y = np.asarray(o["disc"], int)
    dof, lam = fl(o, "d_off"), fl(o, "lam4")
    ok = keep & np.isfinite(dof)
    kk = dc.df.informative(lab, y, ok)
    out = {"median_abs_offset_pc": float(np.median(np.abs(dof[kk]))),
           "spearman_lambda_absoffset": float(spearmanr(lam[kk], np.abs(dof[kk])).statistic),
           "disc_median_offset": float(np.median(dof[kk & (y == 1)])), "nodisc_median_offset": float(np.median(dof[kk & (y == 0)]))}
    for gg in NAMED:
        k = kk & (np.asarray(o["group"]).astype(str) == gg)
        out[gg] = dict(disc_median=float(np.median(dof[k & (y == 1)])) if np.any(k & (y == 1)) else None,
                       nodisc_median=float(np.median(dof[k & (y == 0)])), sd=float(np.std(dof[k])))
    # Lambda* with a flexible function of the offset (signed and absolute, quadratic)
    z1 = dof[kk] / np.std(dof[kk])
    b, e, _ = fit(y[kk], [lam[kk], z1, z1 ** 2, np.abs(z1)], lab[kk])
    out["lambda_with_offset_terms"] = dict(odds=float(np.exp(b[0])), ci95=[float(np.exp(b[0] - 1.96 * e[0])), float(np.exp(b[0] + 1.96 * e[0]))])
    log(f"\n== depth: median |offset| {out['median_abs_offset_pc']:.1f} pc; Lambda* vs |offset| Spearman {out['spearman_lambda_absoffset']:+.2f}; "
        f"median offset discs {out['disc_median_offset']:+.1f} pc, discless {out['nodisc_median_offset']:+.1f} pc; "
        f"Lambda* with offset terms {out['lambda_with_offset_terms']['odds']:.2f} [{out['lambda_with_offset_terms']['ci95'][0]:.2f}, "
        f"{out['lambda_with_offset_terms']['ci95'][1]:.2f}]")
    for gg in NAMED:
        r = out[gg]
        log(f"   {gg:14s} offset sd {r['sd']:.1f} pc; median discs {r['disc_median'] if r['disc_median'] is None else round(r['disc_median'], 1)} pc, "
            f"discless {r['nodisc_median']:+.1f} pc")
    return out


def main():
    o = assemble()
    out = {"n": int(len(o)), "within_strata": within_strata(o), "logo": logo(o), "depth": depth(o)}
    cols = ["dr4_source_id", "group", "vcomp", "disc", "lam4", "sig_0.5", "sig_1.0", "sig_2.0", "log_niso", "log_n3d", "log_n_age",
            "log_n_peak", "log_p_enc", "log_g0_3d", "d_centre", "sig_v", "cold", "dM", "d_off", "G", "bp_rp"]
    o[cols].write(data("inv_orion_environment.ecsv"), format="ascii.ecsv", overwrite=True)
    (DATA / "results_inv_environment.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
