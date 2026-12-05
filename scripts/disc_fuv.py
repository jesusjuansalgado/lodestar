"""
Young-star discs against local density: step 8, far-UV radiation, and a
tighter test of the extinction bias in Lambda*.

In Orion, discs are rarer towards the dense cores of the named groups
(odds about 0.6 per factor 2 in density), robust to blending, the WISE
background and age (disc_robustness.py, disc_age.py), but absent inside
2 x 2 deg cells: a group-scale gradient, as expected if the cause is far-UV
irradiation by the OB stars in the group cores rather than encounters.

  radiation  Anania et al. (2026, A&A 713, A57; VizieR J/A+A/713/A57) give the
             FUV flux (G0) at Gaia DR3 members of the Orion sub-clusters,
             from the OB stars and the sub-cluster geometry. Matched by DR3
             source_id. Tests, with the strata of the density test (named
             group x colour x G, plus an age tercile): does log FUV predict
             the absence of discs; with log FUV and Lambda* in one logistic
             model, which survives; and how strongly they correlate within
             groups.

  extinction GSP-Phot's per-star extinctions are implausibly high for these
             pre-main-sequence stars, so the test is instead restricted to
             lines of sight with little cloud material (DR4 total-extinction
             map below a cap), where no cloud can hide stars and bias
             Lambda* low.

    python scripts/disc_fuv.py   -> data/results_disc_fuv.json
"""
import json
import warnings

import numpy as np
from astropy.table import Table, join
from scipy.stats import spearmanr

from lodestar import lodestar
from lodestar.paths import DATA, data

import disc_age as da
import disc_density as dd
import disc_robustness as dr
import disc_validation as dv
import dr4_compare as dc
from carina_inference import logit_fit

warnings.filterwarnings("ignore")
N_PERM = 10_000


def log(*a):
    print(*a, flush=True)


def fuv_table():
    return dv.ref("J/A+A/713/A57/tableb1", "anania2026_fuv")


def logit_terms(y, cols, lab):
    """Logistic regression of y on cols with a fixed effect per stratum; coefficients and SEs."""
    X = np.column_stack(cols + [(lab == L).astype(float) for L in np.unique(lab)])
    coef, _ = logit_fit(X, y.astype(float))
    pr = 1 / (1 + np.exp(-np.clip(X @ coef, -30, 30)))
    cov = np.linalg.inv(X.T @ (X * (pr * (1 - pr))[:, None]) + 1e-6 * np.eye(X.shape[1]))
    k = len(cols)
    return coef[:k], np.sqrt(np.diag(cov)[:k])


def perm_test(v, disc, lab, rng):
    obs = dd.stat(v, disc, lab)
    null = np.array([dd.stat(dd.permute(v, lab, rng), disc, lab) for _ in range(N_PERM)])
    return obs, float(null.std()), (1 + np.sum(np.abs(null) >= abs(obs))) / (1 + N_PERM)


def informative(lab, disc, ok):
    keep = np.zeros(len(lab), bool)
    for L in np.unique(lab[ok]):
        m = ok & (lab == L)
        if m.sum() >= 10 and 0 < disc[m].sum() < m.sum():
            keep |= m
    return keep


def radiation(o):
    out = {}
    f = fuv_table()
    ft = Table({"dr3_source_id": np.asarray(f["GaiaDR3"], np.int64),
                "ffuv": dv.fl(f, "FFUV"), "ffuv_lo": dv.fl(f, "b_FFUV"), "ffuv_hi": dv.fl(f, "B_FFUV"),
                "subcluster": dv.st(f, "SbCluster")})
    s = join(o, ft, keys="dr3_source_id", join_type="left")
    ff = dv.fl(s, "ffuv")                                  # masked (no counterpart) -> nan
    has = np.isfinite(ff) & (ff > 0)
    lf = np.where(has, np.log10(np.where(has, ff, 1.0)), np.nan)
    s["log_fuv"] = np.where(has, lf, np.nan)
    disc = np.asarray(s["disc"], int)
    lam = np.asarray(s["lam4"], float)
    g = np.asarray(s["group"]).astype(str)
    named = ~np.isin(g, list(dd.ORI_NOT_GROUPS))
    log(f"Orion isolated: {len(s)} stars, {has.sum()} with an FUV flux "
        f"({np.sum(has & named)} in named groups); log G0 percentiles 5/50/95: "
        f"{np.round(np.nanpercentile(lf[has], [5, 50, 95]), 2)}")
    ter = np.digitize(lf, np.nanpercentile(lf[has], [33.3, 66.7]))
    rates = [float(disc[has & (ter == i)].mean()) for i in range(3)]
    log(f"   disc rate, low / mid / high FUV tercile: {rates[0]:.3f} / {rates[1]:.3f} / {rates[2]:.3f}")
    rl, rv = [], []
    for gg in np.unique(g[named & has]):
        k = named & has & (g == gg)
        rl.append(lam[k] - lam[k].mean()); rv.append(lf[k] - lf[k].mean())
    rho = spearmanr(np.concatenate(rl), np.concatenate(rv))
    log(f"   Lambda* vs log FUV within named groups: Spearman {rho.statistic:+.3f} (p={rho.pvalue:.2g})")
    out.update(n_fuv=int(has.sum()), disc_rate_by_fuv_tercile=rates,
               spearman_lambda_fuv_within_groups=float(rho.statistic), p_lambda_fuv=float(rho.pvalue))

    sa = s[has]
    for name, with_age in (("group x colour x G", False), ("group x colour x G x age", True)):
        lab, keep = dd.strata(sa, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
        ok = keep.copy()
        if with_age:
            dM = np.asarray(sa["dM"], float)
            ok &= np.isfinite(dM)
            lab = np.char.add(np.char.add(lab, "|age"),
                              np.digitize(dM, np.nanpercentile(dM[ok], [33.3, 66.7])).astype(str))
        dsc = np.asarray(sa["disc"], int)
        k = informative(lab, dsc, ok)
        L, y = lab[k], dsc[k]
        lfk, lamk = np.asarray(sa["log_fuv"], float)[k], np.asarray(sa["lam4"], float)[k]
        rng = np.random.default_rng(7)
        of, sf, pf = perm_test(lfk, y, L, rng)
        ol, sl, pl = perm_test(lamk, y, L, rng)
        bf, ef = logit_terms(y, [lfk], L)
        bl, el = logit_terms(y, [lamk], L)
        bj, ej = logit_terms(y, [lfk, lamk], L)
        r = dict(n=int(k.sum()), n_disc=int(y.sum()), n_strata=int(len(np.unique(L))),
                 fuv_diff=float(of), fuv_null_sd=sf, p_fuv=float(pf),
                 lambda_diff=float(ol), lambda_null_sd=sl, p_lambda=float(pl),
                 or_per_dex_fuv=float(np.exp(bf[0])), or_fuv_ci95=[float(np.exp(bf[0] - 1.96 * ef[0])), float(np.exp(bf[0] + 1.96 * ef[0]))],
                 or_per_lambda=float(np.exp(bl[0])), or_lambda_ci95=[float(np.exp(bl[0] - 1.96 * el[0])), float(np.exp(bl[0] + 1.96 * el[0]))],
                 joint_or_fuv=float(np.exp(bj[0])), joint_or_fuv_ci95=[float(np.exp(bj[0] - 1.96 * ej[0])), float(np.exp(bj[0] + 1.96 * ej[0]))],
                 joint_or_lambda=float(np.exp(bj[1])), joint_or_lambda_ci95=[float(np.exp(bj[1] - 1.96 * ej[1])), float(np.exp(bj[1] + 1.96 * ej[1]))])
        log(f"\n== FUV and density, {name}: {r['n']} stars ({r['n_disc']} discs), {r['n_strata']} strata")
        log(f"   log FUV, disc minus none: {of:+.3f} dex (null sd {sf:.3f}, p = {pf:.4f}); "
            f"odds per dex {r['or_per_dex_fuv']:.2f} [{r['or_fuv_ci95'][0]:.2f}, {r['or_fuv_ci95'][1]:.2f}]")
        log(f"   Lambda*, disc minus none: {ol:+.3f} (null sd {sl:.3f}, p = {pl:.4f}); "
            f"odds per unit {r['or_per_lambda']:.2f} [{r['or_lambda_ci95'][0]:.2f}, {r['or_lambda_ci95'][1]:.2f}]")
        log(f"   both in one model: FUV {r['joint_or_fuv']:.2f} [{r['joint_or_fuv_ci95'][0]:.2f}, "
            f"{r['joint_or_fuv_ci95'][1]:.2f}] per dex;  Lambda* {r['joint_or_lambda']:.2f} "
            f"[{r['joint_or_lambda_ci95'][0]:.2f}, {r['joint_or_lambda_ci95'][1]:.2f}] per unit")
        out["age" if with_age else "base"] = r
    return out


def extinction(o):
    """Density test restricted to sky cells with little cloud material along the line of sight.

    GSP-Phot's per-star extinctions are implausibly high for these pre-main-
    sequence stars (median A_G 2.1 mag), so they cannot define a complete
    sample. Instead the DR4 total Galactic extinction map (disc_robustness.py)
    selects lines of sight where no cloud can hide stars behind it, so Lambda*
    there is not biased low.
    """
    out = {}
    ag = da.fl(o, "ag_gspphot")
    log(f"\nGSP-Phot A_G, isolated Orion stars, percentiles 25/50/75/90: "
        f"{np.round(np.nanpercentile(ag, [25, 50, 75, 90]), 2)} -- too high to define a complete sample")
    o2 = o.copy()
    o2.remove_column("dr3_source_id")                      # background() adds it back with the WISE data
    S = dr.background({"orion": o2})
    oo = S["orion"]
    a0 = np.asarray(oo["a0"], float)
    log(f"DR4 total-extinction map A0 at the isolated stars, percentiles 10/25/50/75: "
        f"{np.round(np.nanpercentile(a0, [10, 25, 50, 75]), 2)}")
    for cap in (0.5, 1.0, 1.5):
        sub = oo[np.isfinite(a0) & (a0 <= cap)]
        lab, keep = dd.strata(sub, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
        if keep.sum() < 50 or len(np.unique(lab[keep])) < 2:
            log(f"   map A0 <= {cap}: {len(sub)} stars, {keep.sum()} in informative strata -- too few")
            out[f"map_a0_le_{cap}"] = dict(n=int(len(sub)), n_informative=int(keep.sum()))
            continue
        out[f"map_a0_le_{cap}"] = dd.test(f"Orion, isolated, map A0 <= {cap}, named group x colour x G",
                                           sub, lab, keep)
    return out


def main():
    S = {reg: dr.with_neighbours(reg) for reg in ("orion",)}
    o = S["orion"][np.asarray(S["orion"]["n_nb"]) == 0]
    w = Table.read(data("wise_discs_orion.ecsv"))["dr4_source_id", "dr3_source_id"]
    o = join(o, w, keys="dr4_source_id", join_type="left")
    o = da.add_age(o, "orion", "bp_rp")
    out = dict(radiation=radiation(o), extinction=extinction(o), n_perm=N_PERM)
    (DATA / "results_disc_fuv.json").write_text(json.dumps(out, indent=2))
    log(f"\nwrote {DATA / 'results_disc_fuv.json'}")


if __name__ == "__main__":
    main()
