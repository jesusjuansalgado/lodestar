"""
Young-star discs against local density: step 13, separating age and environment.

In Orion, discs are rarer towards the dense parts of the groups (odds 0.62 per
unit Lambda*), and the dense parts are older (APOGEE log g, CIDA lithium). Two
analyses with the data in hand ask whether age can account for the signal and
whether the densities involved are ones where encounters can act.

  age budget   The within-group gradient of age with Lambda* is measured from
               APOGEE log g (Kounkel et al. 2018) and from the photometric proxy
               dM (disc_age.py), with a 1-degree sky-block bootstrap. Noise in
               the age indicator does not bias this slope (it is the dependent
               variable). The gradient is converted to log age with
               pre-main-sequence contraction on Hayashi tracks, R ~ t^(-1/3) at
               fixed Teff, so dlog t = 1.5 dlog g = 0.6 dM (range 1.3-1.8 and
               0.5-0.75), and combined with the decline of the disc fraction with
               age, f ~ exp(-t/tau), at each group's age (literature):
                   dlogit f / dlog10 t = -ln10 (t/tau) / (1 - f).
               Implied odds from age alone: exp(gradient x that), against the
               observed 0.62; and the gradient that would be needed to produce
               all of it. A data-internal version uses the observed disc-indicator
               slope (without Lambda*, so an upper bound on age's share) instead
               of tau, raw and corrected for indicator noise.

  absolute     Encounters depend on the absolute stellar density; Lambda* on the
  density      density relative to the surroundings. For every star, from the
               full Orion sample: the 3D density within the 8th neighbour
               (smeared along the line of sight: a lower bound) and the density
               from the 2D separation taken as the radius of a locally isotropic
               clump (an upper bound), both multiplied by a completeness factor
               for stars below the catalogue's limit (Kroupa IMF above ~0.3
               Msun: ~2.5; with incomplete membership, 3, range 2-5). Tests:
               how many test stars reach the densities where tidal truncation
               matters (>~1e4 pc^-3, Winter et al. 2018); the density effect
               among stars at low absolute density only; the effect per group
               against the group's density, and their interaction; and a model
               with absolute instead of relative density.

    python scripts/disc_age_env.py   -> data/results_disc_age_env.json, data/disc_orion_test_stars.ecsv
"""
import json
import warnings

import numpy as np
from astropy.table import Table, join
from scipy.spatial import cKDTree

from lodestar.paths import DATA, data

import disc_density as dd
import disc_fuv as df
import disc_review as drv
import disc_specage as ds
from carina_inference import logit_fit
from run_3d_extended import tangent_plane

warnings.filterwarnings("ignore")
N_BOOT = 1000
K_NN = 8
COMPLETENESS = 3.0
COMPLETENESS_RANGE = (2.0, 5.0)
TIDAL = 1e4                 # pc^-3, Winter et al. (2018)
# group ages in Myr: ONC (Hillenbrand 1997), 25 Ori (Briceno et al. 2019),
# lambda Ori (Dolan & Mathieu 2001), sigma Ori (Hernandez et al. 2007)
AGES = {"ONC": 1.5, "25 Ori/OB1a": 8.0, "$\\lambda$ Ori": 5.0, "$\\sigma$ Ori": 3.0}
TAUS = (2.0, 2.5, 5.0)      # Myr, e-folding of the inner-disc fraction (Mamajek 2009: 2.5)
CONV = {"age_logg": (1.5, (1.3, 1.8)), "dM": (0.6, (0.5, 0.75))}


def log(*a):
    print(*a, flush=True)


def blocks(s, size=1.0):
    l, b = drv.lb(s)
    return np.char.add(np.floor(l / size).astype(int).astype(str), np.char.add(":", np.floor(b / size).astype(int).astype(str)))


def demean(v, g):
    out = v.copy()
    for gg in np.unique(g):
        k = g == gg
        out[k] = v[k] - v[k].mean()
    return out


def gradient(o, ind, rng):
    """Within-group OLS slope of an age indicator on Lambda* (named groups), with a sky-block bootstrap."""
    g = np.asarray(o["group"]).astype(str)
    v, lam = np.asarray(o[ind], float), np.asarray(o["lam4"], float)
    k = np.isfinite(v) & np.isfinite(lam) & ~np.isin(g, list(dd.ORI_NOT_GROUPS))
    v, lam, g, blk = v[k], lam[k], g[k], blocks(o[k])

    def slope(i):
        x, y = demean(lam[i], g[i]), demean(v[i], g[i])
        return float(np.sum(x * y) / np.sum(x * x))

    ub = np.unique(blk)
    members = {u: np.flatnonzero(blk == u) for u in ub}
    boot = [slope(np.concatenate([members[u] for u in rng.choice(ub, len(ub))])) for _ in range(N_BOOT)]
    return dict(n=int(k.sum()), slope=slope(np.arange(len(v))), ci95=[float(x) for x in np.percentile(boot, [2.5, 97.5])],
                n_blocks=int(len(ub)), boot=boot)


def dlogit_dlogt(o, keep, tau):
    """Information-weighted mean of dlogit f / dlog10 t over the test stars, from group ages and disc fractions."""
    g = np.asarray(o["group"]).astype(str)
    disc = np.asarray(o["disc"], int)
    w, d = [], []
    for gg, t in AGES.items():
        k = keep & (g == gg)
        if not k.any():
            continue
        f = disc[k].mean()
        w.append(k.sum() * f * (1 - f))
        d.append(-np.log(10) * (t / tau) / (1 - f))
    return float(np.average(d, weights=w))


def age_budget(rng):
    o, _, _ = ds.attach(ds.sample())
    lab, keep = dd.strata(o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    obs = dd.test("Orion, isolated, primary (reference)", o, lab, keep)
    ln_or = np.log(obs["odds_ratio_per_lambda"])
    out = dict(observed_or=obs["odds_ratio_per_lambda"], observed_ci95=obs["or_ci95"])
    g = np.asarray(o["group"]).astype(str)
    disc = np.asarray(o["disc"], int)
    out["group_disc_fraction"] = {gg: float(disc[keep & (g == gg)].mean()) for gg in AGES}
    out["group_age_myr"] = AGES
    sens = {tau: dlogit_dlogt(o, keep, tau) for tau in TAUS}
    out["dlogit_dlogt"] = {str(t): v for t, v in sens.items()}
    log(f"\n== age budget: observed odds {obs['odds_ratio_per_lambda']:.2f}; dlogit/dlog t at tau 2 / 2.5 / 5 Myr: "
        f"{sens[2.0]:.2f} / {sens[2.5]:.2f} / {sens[5.0]:.2f}")
    for ind in ("age_logg", "dM"):
        gr = gradient(o, ind, rng)
        nodisc = gradient(o[np.asarray(o["disc"], int) == 0], ind, rng)
        gr["slope_discless_only"], gr["ci95_discless_only"] = nodisc["slope"], nodisc["ci95"]
        c0, (clo, chi) = CONV[ind]
        boot = np.asarray(gr.pop("boot"))
        r = dict(gradient=gr)
        # literature route: implied odds from age alone
        dlt = c0 * gr["slope"]
        imp = np.exp(dlt * sens[2.5])
        imp_ci = np.exp(np.percentile(c0 * boot * sens[2.5], [2.5, 97.5]))
        grid = [np.exp(c * gr["slope"] * sens[t]) for c in (clo, c0, chi) for t in TAUS]
        r["literature"] = dict(dlogt_per_lambda=float(dlt), implied_or=float(imp), implied_or_ci95=[float(min(imp_ci)), float(max(imp_ci))],
                               implied_or_range=[float(min(grid)), float(max(grid))],
                               share_of_signal=float(np.log(imp) / ln_or),
                               share_ci95=[float(x) for x in np.sort(np.log(imp_ci) / ln_or)],
                               needed_dlogt_per_lambda=float(ln_or / sens[2.5]),
                               needed_over_measured=float((ln_or / sens[2.5]) / dlt) if dlt > 0 else float("inf"))
        # internal route: observed disc-indicator slope (no Lambda* in the model), raw and noise-corrected
        v = np.asarray(o[ind], float)
        ok = keep & np.isfinite(v)
        k = df.informative(lab, disc, ok)
        b, e = df.logit_terms(disc[k], [v[k]], lab[k])
        r["internal"] = dict(n=int(k.sum()), n_disc=int(disc[k].sum()), beta=float(b[0]), beta_se=float(e[0]),
                             implied_or=float(np.exp(b[0] * gr["slope"])))
        if ind == "age_logg":
            sd = float(np.nanstd(v[ok]))
            for su in (0.10, 0.15):
                rel = max(1 - su ** 2 / sd ** 2, 0.05)
                r["internal"][f"implied_or_sigma_{su:.2f}"] = float(np.exp(b[0] / rel * gr["slope"]))
                r["internal"][f"reliability_sigma_{su:.2f}"] = float(rel)
        L, I = r["literature"], r["internal"]
        log(f"   {ind}: {gr['n']} stars in named groups; gradient {gr['slope']:+.3f} per unit Lambda* "
            f"[{gr['ci95'][0]:+.3f}, {gr['ci95'][1]:+.3f}] (discless only {gr['slope_discless_only']:+.3f}) -> {dlt:+.3f} dex in age")
        log(f"      literature (tau 2.5 Myr): implied odds from age alone {imp:.2f} [{L['implied_or_ci95'][0]:.2f}, "
            f"{L['implied_or_ci95'][1]:.2f}] (range over tau and conversion {L['implied_or_range'][0]:.2f}-"
            f"{L['implied_or_range'][1]:.2f}); share of the signal {L['share_of_signal']:.2f}; needed "
            f"{L['needed_dlogt_per_lambda']:+.3f} dex per unit ({L['needed_over_measured']:.1f} x measured)")
        log(f"      internal: disc slope {b[0]:+.2f} +- {e[0]:.2f} per unit {ind} ({I['n']} stars, {I['n_disc']} discs);"
            f" implied odds {I['implied_or']:.2f}"
            + "".join(f"; corrected for sigma {s:.2f} {I[f'implied_or_sigma_{s:.2f}']:.2f}" for s in (0.10, 0.15) if f"implied_or_sigma_{s:.2f}" in I))
        out[ind] = r
    return out


def densities():
    """Absolute stellar density (pc^-3, catalogue stars) per star of the full Orion sample: 3D and 2D-isotropic."""
    t = Table.read(data("disc_env_orion.ecsv"))["dr4_source_id", "X", "Y", "Z"]
    XYZ = np.column_stack([np.asarray(t[c], float) for c in "XYZ"])
    r3 = cKDTree(XYZ).query(XYZ, K_NN + 1)[0][:, -1]
    P = tangent_plane(XYZ)
    r2 = cKDTree(P).query(P, K_NN + 1)[0][:, -1]
    vol = lambda r: 4 / 3 * np.pi * r ** 3
    t["n3d"] = (K_NN - 1) / vol(r3)
    t["niso"] = (K_NN - 1) / vol(r2)
    return t["dr4_source_id", "n3d", "niso"]


B_AU, V_KMS, M_TOT = 100.0, 2.0, 1.0
G_PC = 4.30091e-3            # pc Msun^-1 (km/s)^2


def p_encounter(n, t_myr):
    """Probability of at least one encounter closer than B_AU in t_myr at density n (pc^-3), with focusing."""
    b = B_AU / 206265.0
    sigma = np.pi * b ** 2 * (1 + 2 * G_PC * M_TOT / (b * V_KMS ** 2))
    v_pc_myr = V_KMS * 1.0227
    return 1 - np.exp(-n * sigma * v_pc_myr * t_myr)


def absolute_density():
    out = {}
    o = join(ds.sample(), densities(), keys="dr4_source_id")
    lab, keep = dd.strata(o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    n3, ni = np.asarray(o["n3d"], float) * COMPLETENESS, np.asarray(o["niso"], float) * COMPLETENESS
    g = np.asarray(o["group"]).astype(str)
    disc = np.asarray(o["disc"], int)
    lam = np.asarray(o["lam4"], float)
    pct = lambda v: [float(x) for x in np.percentile(v[keep], [5, 50, 95, 99])]
    out["test_stars"] = dict(n=int(keep.sum()), n3d_pct_5_50_95_99=pct(n3), niso_pct_5_50_95_99=pct(ni),
                             completeness=COMPLETENESS, completeness_range=list(COMPLETENESS_RANGE),
                             frac_niso_above_1e3=float(np.mean(ni[keep] > 1e3)),
                             frac_niso_above_tidal=float(np.mean(ni[keep] > TIDAL)),
                             frac_niso_above_tidal_max_completeness=float(np.mean(ni[keep] / COMPLETENESS * COMPLETENESS_RANGE[1] > TIDAL)),
                             max_niso=float(ni[keep].max()), max_niso_max_completeness=float(ni[keep].max() / COMPLETENESS * COMPLETENESS_RANGE[1]))
    T = out["test_stars"]
    log(f"\n== absolute density (pc^-3, x{COMPLETENESS:.0f} for completeness), {T['n']} test stars")
    log(f"   3D (lower bound) 5/50/95/99%: {np.round(T['n3d_pct_5_50_95_99'], 1)}")
    log(f"   2D isotropic (upper bound) 5/50/95/99%: {np.round(T['niso_pct_5_50_95_99'], 1)};  max {T['max_niso']:.0f}"
        f" ({T['max_niso_max_completeness']:.0f} with completeness x{COMPLETENESS_RANGE[1]:.0f})")
    log(f"   above 1e3: {T['frac_niso_above_1e3']:.3f}; above the tidal threshold 1e4: {T['frac_niso_above_tidal']:.3f}"
        f" ({T['frac_niso_above_tidal_max_completeness']:.3f} with x{COMPLETENESS_RANGE[1]:.0f})")

    T["completeness_needed_for_tidal_at_max"] = float(TIDAL / (ni[keep].max() / COMPLETENESS))
    log(f"   the catalogue would have to miss {1 - 1 / T['completeness_needed_for_tidal_at_max']:.1%} of the neighbours of the"
        f" densest test star for it to reach 1e4 pc^-3")

    # expected fraction of stars with an encounter closer than B_AU during the group's age, at the upper-bound density
    t_myr = np.array([AGES.get(x, np.nan) for x in g])
    pe = {c: p_encounter(ni / COMPLETENESS * c, t_myr) for c in (COMPLETENESS, COMPLETENESS_RANGE[1])}
    centred = np.full(len(o), np.nan)
    for L in np.unique(lab[keep]):
        m = keep & (lab == L)
        centred[m] = lam[m] - lam[m].mean()
    top = keep & (centred >= np.nanpercentile(centred[keep], 80))
    l, b = drv.lb(o)
    Table({"dr4_source_id": np.asarray(o["dr4_source_id"], np.int64)[keep], "l": l[keep], "b": b[keep],
           "lam4": lam[keep], "lam_centred": centred[keep], "disc": disc[keep], "group": g[keep],
           "niso": ni[keep], "n3d": n3[keep]}).write(DATA / "disc_orion_test_stars.ecsv", format="ascii.ecsv", overwrite=True)
    rv = json.loads((DATA / "results_disc_review.json").read_text())["figure"]["orion"]
    deficit = 1 - rv[-1]["frac"] / rv[-1]["expected"]
    out["encounters"] = dict(b_au=B_AU, v_kms=V_KMS, m_tot=M_TOT,
                             p_densest_fifth=float(np.mean(pe[COMPLETENESS][top])),
                             p_densest_fifth_max_completeness=float(np.mean(pe[COMPLETENESS_RANGE[1]][top])),
                             p_max=float(pe[COMPLETENESS_RANGE[1]][keep].max()),
                             disc_deficit_densest_fifth=float(deficit))
    E = out["encounters"]
    log(f"   encounters closer than {B_AU:.0f} au within the group's age (v = {V_KMS} km/s, focusing for {M_TOT} Msun):"
        f" densest fifth {E['p_densest_fifth']:.4f} ({E['p_densest_fifth_max_completeness']:.4f} with x{COMPLETENESS_RANGE[1]:.0f});"
        f" any star at most {E['p_max']:.4f};  discs missing in the densest fifth: {deficit:.0%}")

    # per group: the effect against the group's density
    out["groups"] = {}
    gdens = {}
    for gg in AGES:
        k = keep & (g == gg)
        sub = o[g == gg]
        r = dd.test(f"Orion, {gg} only", sub, *dd.strata(sub, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS))
        r["median_n3d"], r["median_niso"] = float(np.median(n3[k])), float(np.median(ni[k]))
        gdens[gg] = np.log10(r["median_niso"])
        out["groups"][gg] = {kk: v for kk, v in r.items() if kk != "groups"}
    log("   per group: odds per unit Lambda* against median density (2D isotropic):")
    for gg, r in sorted(out["groups"].items(), key=lambda x: x[1]["median_niso"]):
        log(f"     {gg:14s} n = {r['median_niso']:7.1f} pc^-3   odds {r['odds_ratio_per_lambda']:.2f} "
            f"[{r['or_ci95'][0]:.2f}, {r['or_ci95'][1]:.2f}]  ({r['n']} stars, {r['n_disc']} discs)")

    # interaction: is the effect stronger in denser groups?
    k = df.informative(lab, disc, keep)
    gd = np.array([gdens.get(x, np.nan) for x in g])
    gd = gd - np.average(gd[k])
    b, e = df.logit_terms(disc[k], [lam[k], lam[k] * gd[k]], lab[k])
    out["interaction"] = dict(coef_lambda=float(b[0]), se_lambda=float(e[0]), coef_lambda_x_logn=float(b[1]),
                              se_lambda_x_logn=float(e[1]), or_ratio_per_dex=float(np.exp(b[1])),
                              or_ratio_per_dex_ci95=[float(np.exp(b[1] - 1.96 * e[1])), float(np.exp(b[1] + 1.96 * e[1]))])
    I = out["interaction"]
    log(f"   interaction: the odds per unit Lambda* change by x{I['or_ratio_per_dex']:.2f} "
        f"[{I['or_ratio_per_dex_ci95'][0]:.2f}, {I['or_ratio_per_dex_ci95'][1]:.2f}] per dex of group density")

    # absolute instead of relative density, same strata and stars
    la = np.log2(ni)
    out["model_compare"] = {}
    for name, x in (("relative (Lambda*)", lam), ("absolute (log2 n, 2D isotropic)", la), ("absolute (log2 n, 3D)", np.log2(n3))):
        X = np.column_stack([x[k]] + [(lab[k] == L).astype(float) for L in np.unique(lab[k])])
        bb, _ = logit_fit(X, disc[k].astype(float))
        p = 1 / (1 + np.exp(-np.clip(X @ bb, -30, 30)))
        ll = float(np.sum(disc[k] * np.log(p) + (1 - disc[k]) * np.log(1 - p)))
        bx, ex = df.logit_terms(disc[k], [x[k]], lab[k])
        out["model_compare"][name] = dict(loglike=ll, or_per_unit=float(np.exp(bx[0])),
                                          or_ci95=[float(np.exp(bx[0] - 1.96 * ex[0])), float(np.exp(bx[0] + 1.96 * ex[0]))])
        log(f"   {name:32s} odds per factor 2: {np.exp(bx[0]):.2f} [{np.exp(bx[0] - 1.96 * ex[0]):.2f}, "
            f"{np.exp(bx[0] + 1.96 * ex[0]):.2f}]   log-likelihood {ll:.2f}")
    return out


def main():
    rng = np.random.default_rng(13)
    out = dict(age_budget=age_budget(rng), absolute_density=absolute_density(), n_boot=N_BOOT, k_nn=K_NN, tidal_threshold=TIDAL)
    (DATA / "results_disc_age_env.json").write_text(json.dumps(out, indent=2))
    log(f"\nwrote {DATA / 'results_disc_age_env.json'}")


if __name__ == "__main__":
    main()
