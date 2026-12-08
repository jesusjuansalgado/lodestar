"""
Is the coupling-disc association age? A test with spectroscopic age indicators.

Hypothesis: within a population, stars that do not move with their sky neighbours (low coupling,
phase_prototype.py) are older -- they have had longer to drift away from their siblings, or belong to an
earlier generation -- and older stars have fewer discs.

Age indicators (positive = older), residuals at fixed Teff as in disc_specage.py and disc_generations.py:
  log g     APOGEE (Kounkel et al. 2018): a contracting pre-main-sequence star's log g rises with age
  Li CIDA   lithium depletion, Li I 6708 equivalent width (Briceno et al. 2019)
  Li GES    lithium depletion, Gaia-ESO EW(Li) (test stars only; few)
  dM        photometric: magnitude below the sequence at fixed intrinsic colour (test stars only; the third
            indicator for the reliability estimate)
Coupling: within the own group, flow kept (lam_c_group, the version that predicts discs) and flow
removed (lam_c_group_res).

Predictions of the age hypothesis, fixed before looking at the results:
  A0  validity     each indicator goes with fewer discs within strata (test stars, strata of the disc study:
                   group x colour x G)
  A1  marker       lower coupling goes with older indicators: (a) all members of the named groups with the
                   indicator, group intercepts, no colour-magnitude control; (b) test stars within the disc
                   strata, the comparison that matters for the disc association
  A2  mediation    adding the indicator to the disc model weakens the coupling odds ratio
  A3  bound        if age carried the whole association, the coupling log-odds would equal b_I g_I / rel_I:
                   b_I = disc log-odds per sd of the indicator, g_I = indicator change (sd) per sd of
                   coupling (both within strata, same stars), rel_I = the indicator's reliability as a
                   measure of age within strata (squared correlation with true age). Share of the coupling
                   log-odds b_c that age can carry: b_I g_I / (rel_I b_c). rel_I comes from the triad rule
                   rel_1 = r12 r13 / r23 over log g, Li CIDA and dM (within-strata correlations, test stars
                   with all three, bootstrap interval). The reliability at which age would carry everything,
                   rel* = b_I g_I / b_c, is reported whatever the triad gives.
Caveat fixed in advance: accretion veiling lowers the Li equivalent width of disc-bearing stars, which makes
them look more depleted (older); that biases the Li-disc relation towards zero, not the coupling-age one.

    python scripts/phase_age.py   -> data/results_phase_age.json
"""
import json
import warnings

import numpy as np
from astropy.table import Table, join, unique

from lodestar.paths import DATA, data

import disc_checks as dc
import disc_density as dd
import disc_generations as dgn
import disc_inv_environment as die
import disc_specage as ds
import phase_discs as pd_

warnings.filterwarnings("ignore")
NAMED = dc.NAMED
COUPLING = {"flow kept": "lam_c_group", "flow removed": "lam_c_group_res"}
INDICATORS = {"log g (APOGEE)": "age_logg", "Li (CIDA)": "age_li", "Li (Gaia-ESO)": "age_li_ges", "dM (photometric)": "dM"}
N_BOOT = 300


def log(*a):
    print(*a, flush=True)


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c], float), np.nan)


def labels(group, bp_rp, G):
    """Stratum labels of the disc study (group x colour bin x G bin), without the informative filter."""
    lab = np.char.add(np.char.add(np.asarray(group).astype(str), "|"), np.digitize(bp_rp, dd.COLOUR_BINS).astype(str))
    return np.char.add(np.char.add(lab, "|"), np.digitize(G, dd.GBINS).astype(str))


def demean(v, lab):
    out = np.full(len(v), np.nan)
    for L in np.unique(lab):
        m = lab == L
        if m.sum() >= 2:
            out[m] = v[m] - v[m].mean()
    return out


def slope(yv, xv, lab):
    """Within-strata OLS slope of yv on xv (both standardised over the stars used) and its standard error."""
    yd, xd = demean(yv, lab), demean(xv, lab)
    k = np.isfinite(yd) & np.isfinite(xd)
    if k.sum() < 10:
        return np.nan, np.nan, int(k.sum())
    b = np.sum(xd[k] * yd[k]) / np.sum(xd[k] ** 2)
    res = yd[k] - b * xd[k]
    nl = len(np.unique(lab[k]))
    se = np.sqrt(np.sum(res ** 2) / max(k.sum() - nl - 1, 1) / np.sum(xd[k] ** 2))
    return float(b), float(se), int(k.sum())


def std(v, k):
    return (v - np.nanmean(v[k])) / np.nanstd(v[k])


def members():
    """Members of every group with coupling and the log g and Li CIDA indicators."""
    ph = Table.read(data("phase_prototype_orion.ecsv"))
    env = Table.read(data("disc_env_orion.ecsv"))["dr4_source_id", "X", "Y", "Z", "G"]
    m = Table.read(data("orion_dr4_match.ecsv"))["dr4_source_id", "bp_rp"]
    m["dr4_source_id"] = np.ma.filled(np.ma.asarray(m["dr4_source_id"]).astype(np.int64), -1)
    t = join(join(ph, env, keys="dr4_source_id"), unique(m[m["dr4_source_id"] > 0], keys="dr4_source_id"), keys="dr4_source_id", join_type="left")
    t, _, _ = ds.attach(t)
    return t


def test_stars():
    o = dc.sample()
    g = np.asarray(o["group"]).astype(str)
    o = o[np.isin(g, NAMED) & (np.asarray(o["disc12"], int) >= 0)]
    w = dc.quiet(dgn.with_indicators)["dr4_source_id", "age_logg", "age_li", "age_li_ges"]
    o = join(o, w, keys="dr4_source_id", join_type="left")
    ph = Table.read(data("phase_prototype_orion.ecsv"))["dr4_source_id", "lam_c_group", "lam_c_group_res"]
    return join(o, ph, keys="dr4_source_id", join_type="left")


def a1_members(t):
    g = np.asarray(t["grp_all"]).astype(str)
    named = np.isin(g, NAMED)
    out = {}
    for iname, col in (("log g (APOGEE)", "age_logg"), ("Li (CIDA)", "age_li")):
        v = fl(t, col)
        out[iname] = {}
        for cname, ccol in COUPLING.items():
            c = fl(t, ccol)
            k = named & np.isfinite(v) & np.isfinite(c)
            b, se, n = slope(std(v, k)[k], std(c, k)[k], g[k])
            out[iname][cname] = dict(n=n, slope=b, se=se)
            log(f"   A1a members, {iname}, coupling {cname}: {n} stars; age indicator per sd of coupling {b:+.3f} +- {se:.3f} "
                f"(age hypothesis predicts < 0)")
    return out


def analyse(o, lab, y, base, iname, col, rng):
    v = fl(o, col)
    out = {}
    k0 = dc.df.informative(lab, y, base & np.isfinite(v))
    out["n"], out["n_disc"] = int(k0.sum()), int(y[k0].sum())
    if k0.sum() < 40 or y[k0].sum() < 5:
        log(f"   {iname}: {k0.sum()} test stars, {y[k0].sum()} discs -- too few for the disc tests")
        return out
    zi = std(v, k0)
    out["A0_indicator_alone"] = pd_.odds(y[k0], [zi[k0]], lab[k0])[0]
    for cname, ccol in COUPLING.items():
        c = fl(o, ccol)
        k = dc.df.informative(lab, y, k0 & np.isfinite(c))
        zi, zc = std(v, k), std(c, k)
        r = {}
        r["A1b_slope"] = slope(zi[k], zc[k], lab[k])
        bc, ec, _ = die.fit(y[k], [zc[k]], lab[k])
        bi, ei, _ = die.fit(y[k], [zi[k]], lab[k])
        bj, ej, _ = die.fit(y[k], [zc[k], zi[k]], lab[k])
        ci = lambda b, e: [float(np.exp(b)), float(np.exp(b - 1.96 * e)), float(np.exp(b + 1.96 * e))]
        r["coupling_alone"], r["indicator_alone"] = ci(bc[0], ec[0]), ci(bi[0], ei[0])
        r["A2_joint"] = dict(coupling=ci(bj[0], ej[0]), indicator=ci(bj[1], ej[1]))
        g_i = r["A1b_slope"][0]
        r["A3_rel_needed"] = float(bi[0] * g_i / bc[0])
        # bootstrap of rel* (stars resampled; strata kept)
        idx = np.flatnonzero(k)
        boots = []
        for _ in range(N_BOOT):
            s = rng.choice(idx, len(idx), replace=True)
            ys, ls, zcs, zis = y[s], lab[s], zc[s], zi[s]
            try:
                b1, _, _ = die.fit(ys, [zcs], ls)
                b2, _, _ = die.fit(ys, [zis], ls)
                gs, _, _ = slope(zis, zcs, ls)
                if np.isfinite(gs) and abs(b1[0]) > 1e-6:
                    boots.append(b2[0] * gs / b1[0])
            except Exception:                                       # noqa: BLE001 -- a degenerate resample
                continue
        r["A3_rel_needed_ci"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if len(boots) > 50 else None
        out[cname] = r
        a, s_ = r["A1b_slope"][0], r["A1b_slope"][1]
        log(f"   {iname}, coupling {cname}: {k.sum()} test stars ({y[k].sum()} discs). A0 indicator alone {r['indicator_alone'][0]:.2f} "
            f"[{r['indicator_alone'][1]:.2f}, {r['indicator_alone'][2]:.2f}] per sd (< 1 if valid); A1b indicator per sd of coupling {a:+.3f} +- {s_:.3f}; "
            f"coupling alone {r['coupling_alone'][0]:.2f} [{r['coupling_alone'][1]:.2f}, {r['coupling_alone'][2]:.2f}] -> A2 with the indicator "
            f"{r['A2_joint']['coupling'][0]:.2f} [{r['A2_joint']['coupling'][1]:.2f}, {r['A2_joint']['coupling'][2]:.2f}]; A3 reliability needed for age "
            f"to carry it all {r['A3_rel_needed']:+.3f}" + (f" [{r['A3_rel_needed_ci'][0]:+.3f}, {r['A3_rel_needed_ci'][1]:+.3f}]" if r["A3_rel_needed_ci"] else ""))
    return out


def triad(o, lab, base, rng):
    """Within-strata reliabilities of log g, Li CIDA and dM from the three pairwise correlations."""
    cols = ["age_logg", "age_li", "dM"]
    V = np.column_stack([fl(o, c) for c in cols])
    k = base & np.all(np.isfinite(V), axis=1)
    D = np.column_stack([demean(V[:, j], np.where(k, lab, "x")) for j in range(3)])
    k &= np.all(np.isfinite(D), axis=1)
    idx = np.flatnonzero(k)

    def rel(ii):
        R = np.corrcoef(D[ii].T)
        r12, r13, r23 = R[0, 1], R[0, 2], R[1, 2]
        return np.array([r12 * r13 / r23, r12 * r23 / r13, r13 * r23 / r12]), (r12, r13, r23)

    est, rr = rel(idx)
    boots = np.array([rel(rng.choice(idx, len(idx), replace=True))[0] for _ in range(N_BOOT)])
    out = dict(n=int(len(idx)), r_logg_li=float(rr[0]), r_logg_dM=float(rr[1]), r_li_dM=float(rr[2]))
    for j, c in enumerate(cols):
        out[c] = [float(est[j]), float(np.nanpercentile(boots[:, j], 2.5)), float(np.nanpercentile(boots[:, j], 97.5))]
    out["determined"] = {c: bool(0 < out[c][1] and out[c][2] <= 1) for c in cols}
    log(f"   A3 triad, {len(idx)} test stars with log g, Li CIDA and dM (within-strata correlations: log g-Li {rr[0]:+.2f}, "
        f"log g-dM {rr[1]:+.2f}, Li-dM {rr[2]:+.2f}); reliabilities: " + ", ".join(f"{c} {out[c][0]:.2f} [{out[c][1]:.2f}, {out[c][2]:.2f}]" for c in cols)
        + ("" if all(out["determined"].values()) else "  -- undetermined where the interval leaves 0-1"))
    return out


def main():
    rng = np.random.default_rng(17)
    out = {"config": dict(N_BOOT=N_BOOT, indicators=INDICATORS)}
    log("== A1a: all members of the named groups (group intercepts)")
    t = members()
    out["A1a_members"] = a1_members(t)
    o = test_stars()
    lab, keep = dc.quiet(dd.strata, o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    y = np.asarray(o["disc"], int)
    base = keep & np.isfinite(fl(o, "lam_c_group")) & np.isfinite(fl(o, "lam_c_group_res"))
    out["n_test"] = int(dc.df.informative(lab, y, base).sum())
    log(f"\n== A0-A3: test stars within the disc strata ({out['n_test']} with coupling)")
    out["tests"] = {iname: analyse(o, lab, y, base, iname, col, rng) for iname, col in INDICATORS.items()}
    out["A3_triad"] = triad(o, lab, base, rng)
    log("\n== A3: share of the coupling log-odds age can carry = rel* / rel; age carries everything if the indicator's "
        "correlation with true age within strata is below sqrt(rel*)")
    out["A3_share"] = {}
    for iname, col in INDICATORS.items():
        for cname in COUPLING:
            r = out["tests"][iname].get(cname)
            if not r:
                continue
            rs = r["A3_rel_needed"]
            thr = f"correlation with age below {np.sqrt(rs):.2f}" if rs > 0 else "no share through this indicator (wrong sign)"
            line = f"   {iname}, coupling {cname}: rel* {rs:+.3f} -> {thr}"
            if col in out["A3_triad"] and out["A3_triad"]["determined"][col]:
                sh = rs / out["A3_triad"][col][0]
                out["A3_share"][f"{iname} | {cname}"] = float(sh)
                line += f"; reliability {out['A3_triad'][col][0]:.2f} -> share {sh:+.2f}"
            elif col in out["A3_triad"]:
                line += "; reliability undetermined -> share not determined"
            log(line)
    (DATA / "results_phase_age.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
