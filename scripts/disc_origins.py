"""
Young-star discs against local density: step 18, how far do populations explain it?

disc_generations.py and disc_populations.py showed that the dense parts of
25 Ori and the ONC are older, kinematically cold populations with almost no
discs, and that separating them removes about a quarter of the density effect.
Three deeper questions:

  1 granularity  Within each named group, Gaussian mixtures with K = 1..6
                 components on (a) tangential velocity, (b) sky position, and
                 (c) both together (velocity times 3 Myr, so 1 km/s weighs as
                 ~3 pc). The disc test is repeated within the components of
                 each. If the effect records populations, it should fade
                 faster when the groups are split by motion than when they are
                 split by position into the same number of parts (which also
                 removes density contrast but not populations).

  2 ages         For the cold and warm components of 25 Ori and the ONC: the
                 age difference from APOGEE log g (dlog t = 1.5 dlog g), from
                 the Gaia-ESO gamma index (its calibration), and from
                 photometry without any extinction correction on clear lines
                 of sight (DR4 extinction map A0 <= 0.5; dlog t = 0.6 dM).
                 With the cold component at its Hunt & Reffert age, the
                 exponential disc decline then predicts the ratio of disc
                 fractions, to compare with the observed one.

  3 origin       In 25 Ori: does the warm population stream out of the cold
                 cluster? Positions and velocities relative to the cold
                 cluster: the outward velocity against distance (an expansion
                 rate and its age), and the outward velocity of warm stars
                 with and without discs. Traced back, does the warm population
                 converge on the cold cluster, and when?

  4 residual     Within the warm (or single) components: is there an age
                 gradient with Lambda* (lithium, log g, photometry, gamma), and
                 does an age covariate remove the remaining density effect?

    python scripts/disc_origins.py   -> data/results_disc_origins.json, data/disc_25ori_expansion.ecsv
"""
import json
import warnings

import numpy as np
from astropy.table import Table, join
from scipy.stats import mannwhitneyu, spearmanr

from lodestar.paths import DATA, data

import disc_age_env as dae
import disc_density as dd
import disc_generations as dgn
import disc_ges as dg
import disc_robustness as dr
import disc_traceback as dt

warnings.filterwarnings("ignore")
NAMED = ("ONC", "25 Ori/OB1a", "$\\lambda$ Ori", "$\\sigma$ Ori")
KS = (1, 2, 3, 4, 5, 6)
T_SCALE = 3.0 * dt.KMS_TO_PC_MYR       # pc per km/s
TAU = 2.5
HR_AGE_COLD = {"25 Ori/OB1a": "Briceno_1", "ONC": "NGC_1980"}


def log(*a):
    print(*a, flush=True)


def frame_table():
    s, _, _ = dt.sample()
    P0, Vp, _, _, _ = dt.frame(s)
    return Table({"dr4_source_id": np.asarray(s["dr4_source_id"], np.int64), "grp_all": s["group"],
                  "px": P0[:, 0], "py": P0[:, 1], "vx": Vp[:, 0] / dt.KMS_TO_PC_MYR, "vy": Vp[:, 1] / dt.KMS_TO_PC_MYR})


# ------------------------------------------------------------------ 1 granularity
def partitions(ft, kind, K, rng):
    g = np.asarray(ft["grp_all"]).astype(str)
    lab = np.full(len(ft), "", dtype=object)
    for gg in NAMED:
        k = np.flatnonzero(g == gg)
        V = np.column_stack([ft["vx"][k], ft["vy"][k]])
        Pp = np.column_stack([ft["px"][k], ft["py"][k]])
        good = np.linalg.norm(V - np.median(V, 0), axis=1) < 10
        X = {"velocity": V, "position": Pp, "both": np.column_stack([Pp, V * T_SCALE])}[kind]
        kk = min(K, max(1, good.sum() // 40))
        r, _, _, _, _ = dgn.gmm(X[good], kk, rng, n_init=6, n_iter=200)
        l = np.full(len(k), -1)
        l[good] = np.argmax(r, 1)
        lab[k] = [f"{gg}|{kind}{x}" for x in l]
    return lab.astype(str)


def granularity(o, ft, rng):
    out = {}
    for kind in ("velocity", "position", "both"):
        out[kind] = {}
        for K in KS:
            lab = partitions(ft, kind, K, rng)
            t = join(o, Table({"dr4_source_id": ft["dr4_source_id"], "part": lab}), keys="dr4_source_id")
            t = t[np.isin(np.asarray(t["group"]).astype(str), NAMED) & ~np.char.endswith(np.asarray(t["part"]).astype(str), "-1")]
            t["group"] = t["part"]
            labs, keep = dd.strata(t, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
            r = dd.test(f"Orion, {kind} K={K}", t, labs, keep)
            lam = np.asarray(t["lam4"], float)
            within = np.concatenate([lam[keep & (labs == L)] - lam[keep & (labs == L)].mean() for L in np.unique(labs[keep])])
            out[kind][str(K)] = dict(or_per_lambda=r["odds_ratio_per_lambda"], or_ci95=r["or_ci95"], p_perm=r["p_perm"],
                                     n=r["n"], n_disc=r["n_disc"], n_strata=r["n_strata"], lambda_sd_within=float(within.std()))
        log(f"   {kind:9s} " + "  ".join(f"K={K}: {out[kind][str(K)]['or_per_lambda']:.2f} (sd {out[kind][str(K)]['lambda_sd_within']:.2f},"
                                          f" n {out[kind][str(K)]['n']})" for K in KS))
    return out


# ------------------------------------------------------------------ 2 ages
def population_ages(o, rng):
    vel, _ = dgn.assign_components()
    oo = join(o, vel["dr4_source_id", "vcomp"], keys="dr4_source_id")
    # photometry with no extinction correction, on clear lines of sight only
    oo["a0"] = dr.tge("orion", np.ma.filled(np.ma.asarray(oo["dr3_source_id"]).astype(np.int64), 0))
    X, Y, Z = (np.asarray(oo[c], float) for c in "XYZ")
    Mraw = np.asarray(oo["G"], float) - 5 * np.log10(np.sqrt(X ** 2 + Y ** 2 + Z ** 2) / 10)
    col = np.asarray(oo["bp_rp"], float)
    clear = np.isfinite(oo["a0"]) & (np.asarray(oo["a0"], float) <= 0.5)
    ok = clear & np.isfinite(Mraw) & np.isfinite(col)
    edges = np.arange(np.nanmin(col[ok]), np.nanmax(col[ok]) + 0.1, 0.1)
    cen, med = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = ok & (col >= lo) & (col < hi)
        if k.sum() >= 15:
            cen.append(0.5 * (lo + hi)); med.append(np.median(Mraw[k]))
    oo["dM_raw"] = np.where(ok, Mraw - np.interp(col, cen, med), np.nan)
    hr_ages = {str(n): float(a) for n, a in zip(*[Table.read(data("ref_hunt2023_orion_clusters.ecsv"))[c] for c in ("Name", "logAge50")])}
    cal_gamma = json.loads((DATA / "results_disc_ges.json").read_text())["calibration"]["gamma"]["slope_per_dex"]
    vc = np.asarray(oo["vcomp"]).astype(str)
    disc = np.asarray(oo["disc"], int)
    out = {}
    for gg in ("25 Ori/OB1a", "ONC"):
        c = vc == f"{gg}|cold"
        w = np.char.startswith(vc, f"{gg}|") & ~np.isin(vc, [f"{gg}|cold", f"{gg}|none"])
        r = {}
        for ind, conv in (("age_logg", 1.5), ("age_gamma", 1 / cal_gamma), ("dM_raw", 0.6)):
            a, b = np.asarray(oo[ind], float)[c], np.asarray(oo[ind], float)[w]
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            if len(a) >= 8 and len(b) >= 8:
                d = conv * (np.median(a) - np.median(b))
                boot = [conv * (np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b)))) for _ in range(1000)]
                r[ind] = dict(n_cold=int(len(a)), n_warm=int(len(b)), dlogt=float(d), ci95=[float(x) for x in np.percentile(boot, [2.5, 97.5])],
                              p=float(mannwhitneyu(a, b).pvalue))
        # predicted disc-fraction ratio for each age difference, cold component at its Hunt & Reffert age
        t_cold = 10 ** hr_ages[HR_AGE_COLD[gg]] / 1e6
        nc, dc_, nw, dw = int(c.sum()), int(disc[c].sum()), int(w.sum()), int(disc[w].sum())
        obs = (dw / nw) / max(dc_ / nc, 1e-9)
        bo = []
        for _ in range(2000):
            fc, fw = rng.binomial(nc, max(dc_, 0.5) / nc) / nc, rng.binomial(nw, dw / nw) / nw
            bo.append(fw / max(fc, 0.5 / nc))
        r["observed"] = dict(cold=f"{dc_}/{nc}", warm=f"{dw}/{nw}", ratio=float(obs), ratio_ci95=[float(x) for x in np.percentile(bo, [2.5, 97.5])])
        r["t_cold_myr"] = t_cold
        for ind in ("age_logg", "age_gamma", "dM_raw"):
            if ind in r:
                t_w = t_cold / 10 ** r[ind]["dlogt"]
                r[ind]["t_warm_myr"] = float(t_w)
                r[ind]["predicted_ratio"] = {str(tau): float(np.exp(-(t_w - t_cold) / tau)) for tau in (2.0, 2.5, 5.0)}
        out[gg] = r
        log(f"   {gg:12s} observed disc fractions cold {dc_}/{nc}, warm {dw}/{nw}: warm/cold = {obs:.1f} "
            f"[{r['observed']['ratio_ci95'][0]:.1f}, {r['observed']['ratio_ci95'][1]:.1f}]; cold at {t_cold:.1f} Myr (Hunt & Reffert)")
        for ind in ("age_logg", "age_gamma", "dM_raw"):
            if ind in r:
                x = r[ind]
                log(f"      {ind:9s} cold older by {x['dlogt']:+.2f} dex [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}] (p={x['p']:.2g}; "
                    f"{x['n_cold']}/{x['n_warm']} stars) -> warm {x['t_warm_myr']:.1f} Myr; predicted warm/cold "
                    + ", ".join(f"tau {k}: {v:.1f}" for k, v in x["predicted_ratio"].items()))
    return out


# ------------------------------------------------------------------ 3 origin
def origin(o, ft):
    vel, _ = dgn.assign_components()
    t = join(ft, vel["dr4_source_id", "vcomp"], keys="dr4_source_id")
    vc = np.asarray(t["vcomp"]).astype(str)
    out = {}
    for gg in ("25 Ori/OB1a", "ONC"):
        c = vc == f"{gg}|cold"
        w = np.char.startswith(vc, f"{gg}|") & ~np.isin(vc, [f"{gg}|cold", f"{gg}|none"])
        P = np.column_stack([t["px"], t["py"]]).astype(float)
        V = np.column_stack([t["vx"], t["vy"]]).astype(float) * dt.KMS_TO_PC_MYR      # pc/Myr
        pc0, vc0 = np.median(P[c], 0), np.median(V[c], 0)
        dP, dV = P[w] - pc0, V[w] - vc0
        r_ = np.linalg.norm(dP, axis=1)
        vout = np.sum(dP * dV, 1) / r_                                             # pc/Myr
        slope = float(np.polyfit(r_, vout, 1)[0])                                   # 1/Myr
        rho = spearmanr(r_, vout)
        times = np.arange(0, 12.01, 0.5)
        sep = [float(np.linalg.norm(np.median(P[w] - V[w] * tt, 0) - np.median(P[c] - V[c] * tt, 0))) for tt in times]
        size_w = [float(np.median(np.linalg.norm((P[w] - V[w] * tt) - np.median(P[w] - V[w] * tt, 0), axis=1))) for tt in times]
        ids_w = np.asarray(t["dr4_source_id"], np.int64)[w]
        tw = Table({"dr4_source_id": ids_w, "vout": vout / dt.KMS_TO_PC_MYR, "rdist": r_})
        if gg == "25 Ori/OB1a":
            dsc_all = {int(a): int(b) for a, b in zip(o["dr4_source_id"], o["disc"])}
            Table({"dr4_source_id": ids_w, "rdist_pc": r_, "vout_kms": vout / dt.KMS_TO_PC_MYR,
                   "disc": [dsc_all.get(int(a), -1) for a in ids_w]}).write(DATA / "disc_25ori_expansion.ecsv",
                                                                            format="ascii.ecsv", overwrite=True)
        ow = join(o, tw, keys="dr4_source_id")
        dsc = np.asarray(ow["disc"], int)
        vo = np.asarray(ow["vout"], float)
        r = dict(n_warm=int(w.sum()), n_cold=int(c.sum()), expansion_rate_per_myr=slope,
                 expansion_age_myr=float(1 / slope) if slope > 0 else None,
                 spearman_r_vout=float(rho.statistic), p_r_vout=float(rho.pvalue),
                 median_vout_kms=float(np.median(vout) / dt.KMS_TO_PC_MYR),
                 frac_moving_out=float(np.mean(vout > 0)),
                 separation_pc=sep, warm_size_pc=size_w, times=times.tolist(),
                 t_min_separation=float(times[int(np.argmin(sep))]), t_min_size=float(times[int(np.argmin(size_w))]))
        if dsc.sum() >= 5:
            r["vout_disc_kms"], r["vout_nodisc_kms"] = float(np.median(vo[dsc == 1])), float(np.median(vo[dsc == 0]))
            r["n_disc"] = int(dsc.sum())
            r["p_vout_disc"] = float(mannwhitneyu(vo[dsc == 1], vo[dsc == 0]).pvalue)
            rd = np.asarray(ow["rdist"], float)
            r["rdist_disc_pc"], r["rdist_nodisc_pc"] = float(np.median(rd[dsc == 1])), float(np.median(rd[dsc == 0]))
            r["p_rdist_disc"] = float(mannwhitneyu(rd[dsc == 1], rd[dsc == 0]).pvalue)
        out[gg] = r
        log(f"   {gg:12s} warm stars ({w.sum()}) relative to the cold cluster: outward velocity vs distance Spearman "
            f"{rho.statistic:+.2f} (p={rho.pvalue:.1g}); expansion rate {slope:.3f}/Myr"
            + (f" (age {1 / slope:.1f} Myr)" if slope > 0 else "") + f"; {r['frac_moving_out']:.0%} moving out")
        log(f"      traced back: warm centroid closest to the cold one at {r['t_min_separation']:.1f} Myr "
            f"({min(sep):.1f} pc; now {sep[0]:.1f}); warm population smallest at {r['t_min_size']:.1f} Myr")
        if "n_disc" in r:
            log(f"      discs ({r['n_disc']}): outward velocity {r['vout_disc_kms']:+.2f} vs {r['vout_nodisc_kms']:+.2f} km/s "
                f"(p={r['p_vout_disc']:.2g}); distance from the cold cluster {r['rdist_disc_pc']:.1f} vs {r['rdist_nodisc_pc']:.1f} pc "
                f"(p={r['p_rdist_disc']:.2g})")
    return out


# ------------------------------------------------------------------ 4 residual
def residual(o):
    import disc_fuv as df
    vel, _ = dgn.assign_components()
    oo = join(o, vel["dr4_source_id", "vcomp"], keys="dr4_source_id")
    vc = np.asarray(oo["vcomp"]).astype(str)
    lam = np.asarray(oo["lam4"], float)
    out = {"gradients": {}}
    for gg in NAMED:
        w = (vc == f"{gg}|single") if gg == "$\\lambda$ Ori" else \
            (np.char.startswith(vc, f"{gg}|") & ~np.isin(vc, [f"{gg}|cold", f"{gg}|none"]))
        r = {}
        for ind in ("age_li", "age_logg", "dM", "age_gamma"):
            v = np.asarray(oo[ind], float)
            k = w & np.isfinite(v)
            if k.sum() >= 15:
                rr = spearmanr(lam[k], v[k])
                r[ind] = dict(n=int(k.sum()), spearman=float(rr.statistic), p=float(rr.pvalue))
        out["gradients"][gg] = r
        log(f"   {gg:14s} warm/single: " + "  ".join(f"{i} {x['spearman']:+.2f} (p={x['p']:.2g}, n={x['n']})" for i, x in r.items()))
    sel = np.array([x.endswith(("|hot", "|mid", "|single")) for x in vc]) & np.isin(np.asarray(oo["group"]).astype(str), NAMED)
    t = oo[sel]
    t["group"] = t["vcomp"]
    lab, keep = dd.strata(t, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    d, l, a = np.asarray(t["disc"], int), np.asarray(t["lam4"], float), np.asarray(t["dM"], float)
    kk = df.informative(lab, d, keep & np.isfinite(a))
    b0, e0 = df.logit_terms(d[kk], [l[kk]], lab[kk])
    b1, e1 = df.logit_terms(d[kk], [l[kk], a[kk]], lab[kk])
    out["warm_test"] = dict(n=int(kk.sum()), n_disc=int(d[kk].sum()), or_lambda=float(np.exp(b0[0])),
                            or_ci95=[float(np.exp(b0[0] - 1.96 * e0[0])), float(np.exp(b0[0] + 1.96 * e0[0]))],
                            or_lambda_with_age=float(np.exp(b1[0])))
    W = out["warm_test"]
    log(f"   warm and single components ({W['n']} stars, {W['n_disc']} discs): odds per unit Lambda* {W['or_lambda']:.2f} "
        f"[{W['or_ci95'][0]:.2f}, {W['or_ci95'][1]:.2f}]; with the photometric age {W['or_lambda_with_age']:.2f}")
    return out


def main():
    rng = np.random.default_rng(18)
    o = dgn.with_indicators()
    ft = frame_table()
    out = {}
    log("\n== 1: the density effect within ever finer partitions (odds per unit Lambda*; Lambda* sd within strata)")
    out["granularity"] = granularity(o, ft, rng)
    log("\n== 2: ages of the cold and warm populations, and the disc ratio they predict")
    out["ages"] = population_ages(o, rng)
    log("\n== 3: does the warm population stream out of the cold cluster?")
    out["origin"] = origin(o, ft)
    log("\n== 4: what remains within the warm populations?")
    out["residual"] = residual(o)
    (DATA / "results_disc_origins.json").write_text(json.dumps(out, indent=2))
    log(f"\nwrote {DATA / 'results_disc_origins.json'}")


if __name__ == "__main__":
    main()
