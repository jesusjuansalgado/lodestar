"""
Checks made for the final review of the disc paper, after all the analyses (not fixed in advance).

1. tau     The encounter optical depth is a statistical estimate: tau_i = int n_i(t) <sigma v>_i dt along the
           star's straight-line track to its group's age, with n_i from the 8th-neighbour separation (Orion: on
           the plane of the sky, an upper bound; Upper Sco: in 3D), sigma = pi b^2 (1 + 2 G M / (b v^2)) for
           b = 100 au and M = 1 Msun, and v = sqrt(6) x the robust 1D tangential dispersion of the star's 16
           nearest group members today (at least 0.3 km/s). No individual radial velocity enters. Variants of
           the velocity treatment: Maxwellian average of sigma v (<v> and <1/v> for an isotropic Gaussian of
           that dispersion); v x 0.5 and x 2; one v per group (the median); v = 2 km/s for every star (tau then
           ranks as the integrated density); no gravitational focusing. For each: the rank correlation with the
           nominal tau, the odds per sd within the comparison-table strata (both regions), and in Orion the
           unified model's F against B (spatial validation) and tau's odds at fixed Lambda*. Also the
           proper-motion noise in the Orion local dispersion.
2. kounkel Lambda* on the same Orion stars (members of a Kounkel et al. 2018 subgroup) with LODESTAR's groups
           and with Kounkel's subgroups as random intercepts (model B of disc_unified_model.py), so that the
           comparison of groupings uses the same stars and the same model (the fixed-effect tests of
           disc_independent_groups.py drop strata without discs, and keep fewer stars with finer strata); and the
           same model on all isolated Kounkel members, the sample of the independent-membership test.
3. ages    The leave-one-subgroup-out result for Kounkel's subgroup ages: per-subgroup contributions; the gain
           recomputed with each subgroup removed in turn; with Kounkel's HR-diagram (APOGEE) ages instead of
           the colour-magnitude ages, on the subgroups that have them; and Lambda* without the age against no
           age, so that age and Lambda* are compared on the same footing.

    python scripts/disc_review_checks.py   -> data/results_disc_review_checks.json
"""
import json
import warnings
from multiprocessing import Pool

import numpy as np
from astropy.table import Table, join
from scipy.stats import spearmanr

from lodestar.paths import DATA, data

import disc_age_env as dae
import disc_checks as dc
import disc_independent_groups as dig
import disc_inv_exposure as dix
import disc_predictors as dp
import disc_traceback as dt
import disc_unified_model as um
import scocen_exposure as se

warnings.filterwarnings("ignore")
B = dae.B_AU / 206265.0
VARIANTS = ("nominal", "maxwellian", "v x 0.5", "v x 2", "one v per group", "v = 2 km/s", "no focusing")


def log(*a):
    print(*a, flush=True)


def sigma_v(v, variant, group=None):
    """<sigma v> in pc^2 km/s for relative speed scale v (km/s, sqrt(6) x 1D dispersion)."""
    if variant == "v x 0.5":
        v = np.clip(0.5 * v, 0.3, None)
    elif variant == "v x 2":
        v = 2 * v
    elif variant == "one v per group":
        v = v.copy()
        for gg in np.unique(group):
            v[group == gg] = np.median(v[group == gg])
    elif variant == "v = 2 km/s":
        v = np.full_like(v, 2.0)
    foc = 2 * dae.G_PC * dae.M_TOT / B
    if variant == "maxwellian":
        s = v / np.sqrt(6) * np.sqrt(2)                     # 1D dispersion of the relative velocity
        return np.pi * B ** 2 * (np.sqrt(8 / np.pi) * s + foc * np.sqrt(2 / np.pi) / s)
    if variant == "no focusing":
        return np.pi * B ** 2 * v
    return np.pi * B ** 2 * (v + foc / v)


def integrate(n, rate_per_star, times, g, ends):
    out = np.full(n.shape[1], np.nan)
    for gg, T in ends.items():
        k = np.flatnonzero(g == gg)
        if not len(k) or not np.isfinite(T):
            continue
        tt = np.append(times[times < T], T)
        r = n[:, k] * rate_per_star[k][None, :]
        rk = np.vstack([r[times < T], np.array([np.interp(T, times, r[:, i]) for i in range(len(k))])[None, :]])
        out[k] = np.trapezoid(rk, tt, axis=0)
    return out


def tau_orion():
    s, _, _ = dt.sample()
    s = join(s, Table.read(data("orion_dr4_match.ecsv"))["dr4_source_id", "parallax_error"], keys="dr4_source_id", join_type="left")
    P0, Vp, _, _, _ = dt.frame(s)
    g = np.asarray(s["group"]).astype(str)
    times = dt.T_GRID
    n = np.array([dt.density(P0 - Vp * t) for t in times])
    v = dix.local_vrel(P0, Vp / dt.KMS_TO_PC_MYR, g)
    taus = {var: integrate(n, sigma_v(v, var, g) * dt.KMS_TO_PC_MYR, times, g, dae.AGES) for var in VARIANTS}
    # check against the nominal of disc_inv_exposure.py
    ref, _ = dc.quiet(dix.one_realisation, s, np.random.default_rng(0), scale_err=False)
    check = float(np.nanmax(np.abs(np.log10(taus["nominal"]) - np.log10(ref["age"][1]))))
    # proper-motion noise in the local tangential dispersion (km/s)
    d = 1000 / np.asarray(s["parallax"], float)
    e = 4.74e-3 * d * np.sqrt(0.5 * (np.asarray(s["pmra_error"], float) ** 2 + np.asarray(s["pmdec_error"], float) ** 2))
    noise = dict(median_v_kms=float(np.median(v)), median_pm_noise_1d_kms=float(np.median(e)),
                 median_noise_share_of_v=float(np.median(np.sqrt(6) * e / v)))
    return np.asarray(s["dr4_source_id"], np.int64), taus, check, noise


def tau_usco():
    t = se.load()
    ages = se.group_ages()
    X, vt, nn = se.tangential(t)
    Vg, s1 = se.group_motion(t, X, vt, nn)
    V = se.velocities(t, X, vt, nn, Vg, s1)
    g = np.asarray(t["group"]).astype(str)
    times = np.arange(0.0, np.ceil(max(ages.values()) + 1) + se.DT / 2, se.DT)
    n = np.array([se.density(X - V * se.KMS * tt, se.COMP) for tt in times])
    v = se.local_vrel(X, V, nn, g)
    taus = {var: integrate(n, sigma_v(v, var, g) * se.KMS, times, g, ages) for var in VARIANTS}
    ex, _, _ = se.exposures(X, V, nn, g, ages, se.COMP)
    check = float(np.nanmax(np.abs(np.log10(taus["nominal"]) - np.log10(ex["age"][1]))))
    return np.asarray(t["dr4_source_id"], np.int64), taus, check


def table_odds(o, lab, keep, ids, taus):
    """Odds per sd of log tau within the comparison-table strata, on the comparison table's stars."""
    y = np.asarray(o["disc"], int)
    keys = [k for k, _, _ in dp.ROWS if k in o.colnames and np.isfinite(dp.fl(o, k)).any()]
    ok = keep & np.all(np.column_stack([np.isfinite(dp.fl(o, k)) for k in keys]), axis=1)
    kk = dc.df.informative(lab, y, ok)
    out = {}
    nom = np.log10(dp.attach(o, ids, taus["nominal"]))[kk]
    for var, tv in taus.items():
        x = np.log10(dp.attach(o, ids, tv))[kk]
        z = (x - x.mean()) / x.std()
        b, e = dc.df.logit_terms(y[kk].astype(float), [z], lab[kk])
        out[var] = dict(odds=float(np.exp(b[0])), ci=[float(np.exp(b[0] - 1.96 * e[0])), float(np.exp(b[0] + 1.96 * e[0]))],
                        spearman_with_nominal=float(spearmanr(x, nom).statistic))
    return out, int(kk.sum())


def unified_p1(ids, taus, pool):
    T = Table.read(data(um.INPUTS))
    st = np.asarray(T["set"]).astype(str)
    tL = T[st == "Orion-L"]
    out = {}
    for var, tv in taus.items():
        t = tL.copy()
        t["tau"] = np.log10(dp.attach(t, ids, tv))
        ds = um.DataSet(t, f"Orion-L, tau {var}")
        L = um.spatial(ds, ("B", "F"), um.N_REP, 1, pool)
        c = um.compare(L, "B", "F")
        f = um.full_fit(ds, "F")
        out[var] = dict(F_vs_B=c, tau_odds_at_fixed_lambda=f["odds"]["tau"], lam_odds=f["odds"]["lam"])
    return out


# ---------------------------------------------------------------- ages and groupings

def loso_custom(ds, designs, pool=None):
    """Leave-one-subgroup-out pointwise log-likelihood for designs {label: (X, prior precision)}."""
    L = {m: np.zeros(ds.n) for m in designs}
    for j in range(len(ds.groups)):
        tr, te = ds.gid != j, ds.gid == j
        for m, (X, pX) in designs.items():
            f = um.fit(ds.y[tr], X[tr], pX, ds.Z[tr])
            L[m][te] = um.predict_ll(f, X[te], ds.Z[te], ds.y[te])
    return L


def designs_age_lam(ds):
    XA0, p0 = ds.design("A0")
    XA, pA = ds.design("A")
    XB, pB = ds.design("B")
    XL = np.column_stack([XA0, ds.z["lam"]])
    pL = np.concatenate([p0, [um.PRIOR_SD ** -2]])
    return {"A0": (XA0, p0), "A0+age": (XA, pA), "A0+Lambda*": (XL, pL), "A0+age+Lambda*": (XB, pB)}


def ages_checks(rng):
    T = Table.read(data(um.INPUTS))
    tK = T[np.asarray(T["set"]).astype(str) == "Orion-K"]
    ds = um.DataSet(tK, "Orion-K")
    out = {}
    L = loso_custom(ds, designs_age_lam(ds))
    out["same_footing"] = {"age vs none": um.compare(L, "A0", "A0+age", ds, rng),
                           "Lambda* vs none": um.compare(L, "A0", "A0+Lambda*", ds, rng),
                           "age beyond Lambda*": um.compare(L, "A0+Lambda*", "A0+age+Lambda*", ds, rng),
                           "Lambda* beyond age": um.compare(L, "A0+age", "A0+age+Lambda*", ds, rng)}
    # jackknife over subgroups
    gr = np.asarray(tK["group"]).astype(str)
    jk = {}
    for x in np.unique(gr):
        dsj = um.DataSet(tK[gr != x], f"Orion-K without {x}")
        Lj = loso_custom(dsj, {k: v for k, v in designs_age_lam(dsj).items() if k in ("A0", "A0+age")})
        c = um.compare(Lj, "A0", "A0+age")
        jk[x] = dict(delta=c["delta"], se=c["se"])
    out["jackknife_age"] = jk
    # HR-diagram ages (APOGEE)
    k3 = dig.kounkel("table3", "Group,RAJ2000,DEJ2000,Plx,Age-CMD,e_Age-CMD,Age-HR,e_Age-HR,Nstars,NAPOGEE", "kounkel2018_groups")
    name = np.array([str(x).rsplit("-", 1)[0] for x in k3["Group"]])
    a, w = np.log10(dp.fl(k3, "Age-HR")), dp.fl(k3, "NAPOGEE")
    hr = {nm: float(np.sum(w[m] * a[m]) / np.sum(w[m])) for nm in np.unique(name)
          for m in [(name == nm) & np.isfinite(a) & (w > 0)] if m.any()}
    th = tK[np.isin(gr, list(hr))]
    th["log_age_group"] = [hr[str(x)] for x in th["group"]]
    dh = um.DataSet(th, "Orion-K, HR ages")
    Lh = loso_custom(dh, {k: v for k, v in designs_age_lam(dh).items() if k in ("A0", "A0+age")})
    cmd = th.copy()
    cmd["log_age_group"] = tK["log_age_group"][np.isin(gr, list(hr))]
    dcmd = um.DataSet(cmd, "Orion-K, CMD ages, same subgroups")
    Lc = loso_custom(dcmd, {k: v for k, v in designs_age_lam(dcmd).items() if k in ("A0", "A0+age")})
    gages = {str(x): (float(th["log_age_group"][th["group"] == x][0]), float(cmd["log_age_group"][cmd["group"] == x][0]))
             for x in np.unique(np.asarray(th["group"]).astype(str))}
    out["hr_ages"] = dict(n_groups=len(dh.groups), n=dh.n, n_disc=int(dh.y.sum()),
                          age_vs_none_hr=um.compare(Lh, "A0", "A0+age", dh, rng), age_vs_none_cmd_same=um.compare(Lc, "A0", "A0+age", dcmd, rng),
                          spearman_hr_cmd=float(spearmanr([v[0] for v in gages.values()], [v[1] for v in gages.values()]).statistic),
                          ages_hr_cmd_log=gages)
    return out


def kounkel_matched():
    S = um.load_sets()
    sub, _ = um.kounkel_stars()
    dsL = um.DataSet(sub, "Orion-K stars, LODESTAR groups")
    out = {}
    for key, ds in (("lodestar_groups", dsL), ("kounkel_subgroups", S["Orion-K"])):
        f = um.full_fit(ds, "B")
        b, e = f["beta_per_sd"]["lam"], f["beta_se"]["lam"]
        sd = ds.sd["lam"]
        out[key] = dict(n=ds.n, n_disc=int(ds.y.sum()), n_groups=len(ds.groups), sigma=f["sigma"],
                        odds_per_sd=f["odds"]["lam"], odds_per_unit=[float(np.exp(b / sd)), float(np.exp((b - 1.96 * e) / sd)),
                                                                     float(np.exp((b + 1.96 * e) / sd))])
    return out


def kounkel_all_members(pool):
    """Model A and B (random Kounkel-subgroup intercepts, Kounkel CMD ages) on all isolated Kounkel members, the sample
    of the fixed-in-advance independent-membership test (which used fixed strata and dropped those without discs)."""
    s = dig.sample()
    kg = np.asarray(s["kgroup"]).astype(str)
    ages = um.kounkel_ages()
    keep = ~np.isin(kg, dig.NOT_MEMBER) & np.isin(kg, list(ages)) & np.isfinite(dp.fl(s, "lam4")) & np.isfinite(dp.fl(s, "bp_rp"))
    for x in np.unique(kg[keep]):
        if (keep & (kg == x)).sum() < um.MIN_GROUP:
            keep &= kg != x
    t = Table()
    t["disc"] = np.asarray(s["disc"], int)[keep]
    t["group"] = kg[keep]
    t["log_age_group"] = np.array([ages[x] for x in kg[keep]])
    t["cbin"] = np.digitize(dp.fl(s, "bp_rp"), um.dd.COLOUR_BINS)[keep]
    t["gbin"] = np.digitize(dp.fl(s, "G"), um.dd.GBINS)[keep]
    t["block"] = dp.blocks(s)[keep]
    t["lam"] = dp.fl(s, "lam4")[keep]
    for k in ("n_peak", "tau", "fuv_dose"):
        t[k] = np.random.default_rng(0).normal(size=keep.sum())          # unused placeholders (only A and B are fitted)
    ds = um.DataSet(t, "all Kounkel members")
    f = um.full_fit(ds, "B")
    b, e, sd = f["beta_per_sd"]["lam"], f["beta_se"]["lam"], ds.sd["lam"]
    L = um.spatial(ds, ("A", "B"), um.N_REP, 7, pool)
    return dict(n=ds.n, n_disc=int(ds.y.sum()), n_groups=len(ds.groups), odds_per_sd=f["odds"]["lam"],
                odds_per_unit=[float(np.exp(b / sd)), float(np.exp((b - 1.96 * e) / sd)), float(np.exp((b + 1.96 * e) / sd))],
                spatial_B_vs_A=um.compare(L, "A", "B"))


def main():
    rng = np.random.default_rng(35)
    out = {}
    log("== 1. encounter optical depth under other velocity treatments")
    ids_o, taus_o, chk_o, noise = tau_orion()
    ids_u, taus_u, chk_u = tau_usco()
    o, lab, keep = dp.orion()
    s, labu, keepu = dp.upper_sco()
    to, no_ = table_odds(o, lab, keep, ids_o, taus_o)
    tu, nu_ = table_odds(s, labu, keepu, ids_u, taus_u)
    out["tau"] = dict(check_nominal_max_dex=dict(Orion=chk_o, UpperSco=chk_u), orion_pm_noise=noise,
                      table_odds=dict(Orion=dict(n=no_, variants=to), UpperSco=dict(n=nu_, variants=tu)))
    log(f"   nominal reproduces the exposure scripts to {chk_o:.1e} dex (Orion) and {chk_u:.1e} dex (Upper Sco)")
    log(f"   Orion local v: median {noise['median_v_kms']:.2f} km/s; proper-motion noise (1D) {noise['median_pm_noise_1d_kms']:.3f} km/s, "
        f"{100 * noise['median_noise_share_of_v']:.0f}% of v")
    for var in VARIANTS:
        a, b = to[var], tu[var]
        log(f"   {var:16s} Orion {a['odds']:.2f} [{a['ci'][0]:.2f}, {a['ci'][1]:.2f}] (rho {a['spearman_with_nominal']:.3f}); "
            f"Upper Sco {b['odds']:.2f} [{b['ci'][0]:.2f}, {b['ci'][1]:.2f}] (rho {b['spearman_with_nominal']:.3f})")
    with Pool(4) as pool:
        out["tau"]["unified_P1"] = unified_p1(ids_o, taus_o, pool)
    for var, r in out["tau"]["unified_P1"].items():
        log(f"   unified, {var:16s} F - B {r['F_vs_B']['delta']:+.2f} +- {r['F_vs_B']['se']:.2f}; tau at fixed Lambda* "
            f"{r['tau_odds_at_fixed_lambda'][0]:.2f} [{r['tau_odds_at_fixed_lambda'][1]:.2f}, {r['tau_odds_at_fixed_lambda'][2]:.2f}]")
    log("\n== 2. Lambda* on the same stars, two groupings (model B, random intercepts)")
    out["kounkel_matched"] = kounkel_matched()
    for k, r in out["kounkel_matched"].items():
        log(f"   {k:18s} {r['n']} stars, {r['n_disc']} discs, {r['n_groups']} groups: per sd {r['odds_per_sd'][0]:.2f} "
            f"[{r['odds_per_sd'][1]:.2f}, {r['odds_per_sd'][2]:.2f}]; per unit {r['odds_per_unit'][0]:.2f} "
            f"[{r['odds_per_unit'][1]:.2f}, {r['odds_per_unit'][2]:.2f}]; sigma {r['sigma']:.2f}")
    with Pool(4) as pool:
        out["kounkel_all_members"] = r = kounkel_all_members(pool)
    log(f"   all Kounkel members  {r['n']} stars, {r['n_disc']} discs, {r['n_groups']} subgroups: per sd {r['odds_per_sd'][0]:.2f} "
        f"[{r['odds_per_sd'][1]:.2f}, {r['odds_per_sd'][2]:.2f}]; per unit {r['odds_per_unit'][0]:.2f} [{r['odds_per_unit'][1]:.2f}, "
        f"{r['odds_per_unit'][2]:.2f}]; spatial B - A {r['spatial_B_vs_A']['delta']:+.2f} +- {r['spatial_B_vs_A']['se']:.2f}")
    log("\n== 3. subgroup ages, leave one subgroup out")
    out["ages"] = ages_checks(rng)
    for k, c in out["ages"]["same_footing"].items():
        log(f"   {k:20s} {c['delta']:+.2f} +- {c['se']:.2f}, bootstrap [{c['boot_ci'][0]:+.1f}, {c['boot_ci'][1]:+.1f}], better in {c['groups_better']} of {c['n_groups']}")
    pg = out["ages"]["same_footing"]["age vs none"]["per_group"]
    log("   per subgroup (age vs none): " + "; ".join(f"{k} {v:+.1f}" for k, v in sorted(pg.items(), key=lambda kv: kv[1])))
    jk = out["ages"]["jackknife_age"]
    log("   without each subgroup: " + "; ".join(f"{k} {v['delta']:+.1f}" for k, v in jk.items()))
    h = out["ages"]["hr_ages"]
    log(f"   HR ages ({h['n_groups']} subgroups, {h['n']} stars): {h['age_vs_none_hr']['delta']:+.2f} +- {h['age_vs_none_hr']['se']:.2f}; "
        f"CMD ages on the same subgroups {h['age_vs_none_cmd_same']['delta']:+.2f} +- {h['age_vs_none_cmd_same']['se']:.2f}; "
        f"Spearman HR-CMD {h['spearman_hr_cmd']:+.2f}")
    (DATA / "results_disc_review_checks.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
