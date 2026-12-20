"""
Power and permutation checks for the disc paper. Made after the tests, not fixed in advance: they ask what the
null results exclude, whether the held-out scoring detects effects of the sizes at issue, and how much the
subgroup-age result depends on having few subgroups.

inject  Synthetic disc labels on the real stars, with an effect of known size; each test rerun unchanged.
  U1  Upper Sco primary test (Luhman & Esplin 2020 census, SigMA group x colour strata, odds per unit Lambda*).
      Labels: each stratum's observed disc rate plus a Lambda* term (odds per sd of Lambda* from 0.5 to 1.5),
      centred within the stratum. Detection: the 95% interval excludes 1. The interval is the model interval
      widened by the ratio of the observed 1-degree block-bootstrap half-width to the observed model half-width
      (log scale), so it carries the clustering on the sky without a bootstrap per injection.
      Also evaluated at Orion's odds per sd of Lambda* (comparison table).
  U2  Upper Sco held-out scoring (unified model, data set "Upper Sco"). Labels: the full fit of model A (subgroup
      age, colour, random intercepts) plus the Lambda* term; model B against A over 1-degree sky blocks
      (10-fold, 3 repeats). Detection: gain above 2 standard errors (the criterion of P1 and the comparison table).
  T1  Taurus T1 (colour strata, odds per sd), as U1 with the observed 3-degree block interval; also at Orion's odds
      and at the formation-history prediction of results_taurus_inputs.json.
  T2  Taurus T2. Labels: the fixed part of model A0 (colour), fresh random subgroup intercepts with A0's sigma, and
      Orion's age coefficient per dex (Kounkel subgroups) times the subgroup log age, at 1 and 0.5 times its size.
      Leave-one-subgroup-out A against A0; detection as fixed in advance (gain above 2 s.e. and the
      subgroup-bootstrap interval above 0). Also T3 (Orion's coefficient as a fixed term): how often it comes out
      as low as observed, with Orion's coefficient true, half of it, or no age effect.
  Each grid point has its own number of injections; power is quoted with its binomial standard error, and the
  odds per sd at which the decrease is detected with 90% power is interpolated on the grid.
perm    The subgroups' ages are permuted among the subgroups and the leave-one-subgroup-out gain of model A over
  A0 recomputed (A0 does not use the ages). p = (1 + #{gain >= observed}) / (1 + N) for random permutations; for
  Upper Sco all 720 orderings of its six ages are enumerated and p is the fraction with gain >= observed.
  Orion-K (Kounkel subgroups, 10 000 permutations), Upper Sco (720), Taurus (10 000).

    python scripts/disc_power.py inject   -> data/results_disc_power.json
    python scripts/disc_power.py perm     -> data/results_disc_age_perm.json
    python scripts/disc_power.py scocen   -> data/results_disc_power_scocen.json (docs/scocen_injection_plan.md:
                                             the Sco-Cen density-beyond-age test, planned before it was run)
"""
import copy
import itertools
import json
import sys
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.special import expit, logit

from lodestar.paths import DATA

import disc_density as dd
import disc_fuv as df
import disc_unified_model as um
import taurus_discs as td

warnings.filterwarnings("ignore")
GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5)        # injected odds per sd of Lambda*
N_FIXED, N_HELD, N_T2 = 4000, 200, 2000
U2_GRID = (0.59, 0.7, 0.8, 0.9, 1.0)
N_REP_U2 = 3
N_PERM = 10_000


def log(*a):
    print(*a, flush=True)


def load(name):
    return json.loads((DATA / name).read_text())


def binom(k, n):
    p = k / n
    return dict(power=float(p), se=float(np.sqrt(max(p * (1 - p), 1e-12) / n)), n=int(n))


def power90(grid, power, side="below"):
    """Interpolated odds per sd at which detection reaches 90%, moving away from 1 on one side."""
    pts = sorted([(g, p) for g, p in zip(grid, power) if (g < 1 if side == "below" else g > 1)],
                 key=lambda x: -abs(np.log(x[0])))
    pts = pts[::-1]                                              # from closest to 1 outwards
    prev = (1.0, None)
    for g, p in pts:
        if p >= 0.9:
            if prev[1] is None:
                return float(g)
            g0, p0 = prev
            w = (0.9 - p0) / (p - p0)
            return float(np.exp(np.log(g0) + w * (np.log(g) - np.log(g0))))
        prev = (g, p)
    return None


# ---------------------------------------------------------------- fixed-effects tests (U1, T1)

def fixed_power(y, lam, lab, widen, rng, n_inj, per_unit, grid=GRID):
    """Inject a Lambda* term into stratum disc rates; refit the stratified logistic model; widened Wald interval."""
    rate = {L: y[lab == L].mean() for L in np.unique(lab)}
    base = logit(np.clip(np.array([rate[L] for L in lab]), 1e-3, 1 - 1e-3))
    sd = lam.std()
    z = lam / sd
    zc = z - np.array([z[lab == L].mean() for L in lab])
    out = {}
    for g in grid:
        det = det_lo = 0
        est = []
        for _ in range(n_inj):
            ys = (rng.random(len(y)) < expit(base + np.log(g) * zc)).astype(int)
            k = df.informative(lab, ys, np.ones(len(ys), bool))
            if k.sum() < 20:
                continue
            b, e = df.logit_terms(ys[k].astype(float), [lam[k] if per_unit else z[k]], lab[k])
            h = 1.96 * e[0] * widen
            det += (b[0] - h > 0) or (b[0] + h < 0)
            det_lo += b[0] + h < 0
            est.append(b[0])
        n = len(est)
        out[f"{g:.2f}"] = dict(injected_odds_per_sd=g, **binom(det, n), power_decrease=float(det_lo / n),
                               median_estimate_per_sd=float(np.exp(np.median(est) * (sd if per_unit else 1.0))))
    return out


def u1(rng, extra=()):
    s = dd.sample()
    lab, keep = dd.strata(s)
    s, lab = s[keep], lab[keep]
    lam, y = np.asarray(s["lam4"], float), np.asarray(s["disc"], int)
    b, e = df.logit_terms(y.astype(float), [lam], lab)
    blk = load("results_disc_review.json")["block"]["upper_sco"]["1.0"]["ci95"]
    widen = (np.log(blk[1]) - np.log(blk[0])) / 2 / (1.96 * e[0])
    log(f"== U1 Upper Sco primary: {len(y)} stars, {y.sum()} discs; observed {np.exp(b[0]):.2f} per unit, "
        f"{np.exp(b[0] * lam.std()):.2f} per sd; block/model width ratio {widen:.2f}")
    res = fixed_power(y, lam, lab, widen, rng, N_FIXED, per_unit=True, grid=GRID + tuple(extra))
    return dict(n=int(len(y)), n_disc=int(y.sum()), sd_lambda=float(lam.std()), widen=float(widen),
                observed_odds_per_sd=float(np.exp(b[0] * lam.std())),
                observed_ci_per_sd=[float(np.exp(np.log(x) * lam.std())) for x in blk], grid=res)


def t1(rng, extra=()):
    t = td.load()
    lab, keep = td.strata(t, by_group=False)
    y, lam = np.asarray(t["disc"], int)[keep], np.asarray(t["lam"], float)[keep]
    lab = lab[keep]
    T = load("results_taurus.json")["T1"]
    widen = (np.log(T["ci_block"][1]) - np.log(T["ci_block"][0])) / (np.log(T["ci_model"][1]) - np.log(T["ci_model"][0]))
    log(f"== T1 Taurus: {len(y)} stars, {y.sum()} discs; observed {T['odds']:.2f} per sd; block/model width ratio {widen:.2f}")
    res = fixed_power(y, lam, lab, widen, rng, N_FIXED, per_unit=False, grid=GRID + tuple(extra))
    return dict(n=int(len(y)), n_disc=int(y.sum()), widen=float(widen), observed_odds_per_sd=T["odds"],
                observed_ci_per_sd=T["ci_block"], grid=res)


# ---------------------------------------------------------------- held-out scoring (U2, T2)

def u2(pool, rng):
    ds = um.load_sets()["Upper Sco"]
    X, pX = ds.design("A")
    f = um.fit(ds.y, X, pX, ds.Z)
    eta = np.hstack([X, ds.Z]) @ f["th"]
    res = {}
    for g in U2_GRID:
        det, gains = 0, []
        for i in range(N_HELD):
            d2 = copy.copy(ds)
            d2.y = (rng.random(ds.n) < expit(eta + np.log(g) * ds.z["lam"])).astype(float)
            L = um.spatial(d2, ("A", "B"), N_REP_U2, 9000 + 100 * i, pool)
            c = um.compare(L, "A", "B")
            det += c["delta"] > 2 * c["se"]
            gains.append(c["delta"])
        res[f"{g:.2f}"] = dict(injected_odds_per_sd=g, **binom(det, N_HELD), median_gain=float(np.median(gains)))
        log(f"   U2 odds per sd {g:.2f}: detected {det}/{N_HELD}, median gain {np.median(gains):+.1f} nats")
    return dict(n=int(ds.n), n_disc=int(ds.y.sum()), n_groups=len(ds.groups), grid=res)


def t2(rng):
    t = td.load()
    ds = um.DataSet(t, "Taurus")
    beta = load("results_taurus_inputs.json")["beta_age_orion_per_dex"]
    X0, pX0 = ds.design("A0")
    f0 = um.fit(ds.y, X0, pX0, ds.Z)
    fixed = X0 @ f0["th"][:X0.shape[1]]
    t3_obs = load("results_taurus.json")["T3"]["delta"]
    res = {}
    for scale in (1.0, 0.5, 0.0):
        det, gains, g3 = 0, [], []
        for _ in range(N_T2):
            u = rng.normal(0, f0["sigma"], len(ds.groups))[ds.gid]
            d2 = copy.copy(ds)
            d2.y = (rng.random(ds.n) < expit(fixed + u + scale * beta * ds.age)).astype(float)
            c2, c3 = td.loso_t2_t3(d2, beta, rng)
            det += c2["held"]
            gains.append(c2["delta"])
            g3.append(c3["delta"])
        g3 = np.array(g3)
        res[f"{scale:.1f}"] = dict(age_coefficient_per_dex=float(scale * beta), **binom(det, N_T2),
                                   median_gain=float(np.median(gains)), t3_median=float(np.median(g3)),
                                   t3_frac_le_observed=float(np.mean(g3 <= t3_obs)))
        log(f"   T2 age coefficient {scale * beta:+.2f} per dex: held {det}/{N_T2}, median gain {np.median(gains):+.1f} nats; "
            f"T3 median {np.median(g3):+.1f}, as low as observed ({t3_obs:+.1f}) in {np.mean(g3 <= t3_obs):.1%}")
    return dict(n=int(ds.n), n_disc=int(ds.y.sum()), n_groups=len(ds.groups), sigma_A0=float(f0["sigma"]),
                age_span_dex=float(ds.age.max() - ds.age.min()), t3_observed=float(t3_obs), grid=res)


def inject():
    rng = np.random.default_rng(51)
    out = {}
    orion = float(load("results_disc_predictors.json")["Orion"]["rows"]["lam"]["odds"])
    pred = float(load("results_taurus_inputs.json")["predicted_odds_per_sd"])
    out["orion_odds_per_sd"], out["taurus_predicted_odds_per_sd"] = orion, pred
    out["U1"] = u1(rng, (orion,))
    out["T1"] = t1(rng, (orion, pred))
    out["U1"]["at_orion"] = out["U1"]["grid"][f"{orion:.2f}"]
    out["T1"]["at_orion"] = out["T1"]["grid"][f"{orion:.2f}"]
    out["T1"]["at_prediction"] = out["T1"]["grid"][f"{pred:.2f}"]
    for k in ("U1", "T1"):
        G = out[k]["grid"]
        pw = [G[f"{g:.2f}"]["power"] for g in GRID]
        out[k]["odds_90_below"] = power90(GRID, pw, "below")
        out[k]["odds_90_above"] = power90(GRID, pw, "above")
        log(f"   {k}: " + ", ".join(f"{g:.2f}: {G[f'{g:.2f}']['power']:.2f}" for g in GRID)
            + f"; 90% at {out[k]['odds_90_below']} (decrease), {out[k]['odds_90_above']} (increase)")
    log(f"== T2 Taurus, Orion's age coefficient injected")
    out["T2"] = t2(rng)
    log(f"== U2 Upper Sco held-out scoring (Orion's odds per sd {orion:.2f})")
    with Pool(4) as pool:
        out["U2"] = u2(pool, rng)
    (DATA / "results_disc_power.json").write_text(json.dumps(out, indent=1))
    log("wrote data/results_disc_power.json")


# ---------------------------------------------------------------- age permutations

def _loso_A(args):
    ds, ages = args
    d2 = copy.copy(ds)
    d2.age = ages[ds.gid]
    L = np.zeros(ds.n)
    for j in range(len(ds.groups)):
        tr, te = ds.gid != j, ds.gid == j
        L[te] = um.heldout(d2, "A", tr, te)
    return L


def perm_one(ds, pool, rng, n_perm, exact=False):
    J = len(ds.groups)
    ages = np.array([ds.age[ds.gid == j][0] for j in range(J)])
    L0 = np.zeros(ds.n)
    for j in range(J):
        tr, te = ds.gid != j, ds.gid == j
        L0[te] = um.heldout(ds, "A0", tr, te)
    obs = float((_loso_A((ds, ages)) - L0).sum())
    orders = list(itertools.permutations(range(J))) if exact else [rng.permutation(J) for _ in range(n_perm)]
    gains = np.array([float((L - L0).sum()) for L in pool.map(_loso_A, [(ds, ages[np.asarray(o)]) for o in orders], chunksize=8)])
    k = int(np.sum(gains >= obs - 1e-9))
    p = k / len(gains) if exact else (1 + k) / (1 + len(gains))
    return dict(observed=obs, n_perm=len(gains), exact=exact, n_ge=k, p=float(p),
                null_median=float(np.median(gains)), null_95=float(np.percentile(gains, 95)),
                null_max=float(gains.max()), n_groups=J)


def perm():
    rng = np.random.default_rng(52)
    S = um.load_sets()
    out = {}
    with Pool(4) as pool:
        for name, ds, n, exact in (("Orion-K", S["Orion-K"], N_PERM, False), ("Upper Sco", S["Upper Sco"], 0, True),
                                   ("Taurus", um.DataSet(td.load(), "Taurus"), N_PERM, False)):
            r = perm_one(ds, pool, rng, n, exact)
            out[name] = r
            log(f"== {name}: observed LOSO gain of the age {r['observed']:+.2f} nats over {r['n_groups']} subgroups; "
                f"{r['n_ge']} of {r['n_perm']} permutations as large; p = {r['p']:.4f} "
                f"(null median {r['null_median']:+.2f}, 95th percentile {r['null_95']:+.2f})")
    (DATA / "results_disc_age_perm.json").write_text(json.dumps(out, indent=1))
    log("wrote data/results_disc_age_perm.json")


SC_GRID = (0.59, 0.7, 0.8, 0.9, 1.0)
N_SC = 100


def scocen():
    """Sco-Cen injection (docs/scocen_injection_plan.md): labels from the full fit of model A plus ln R x Lambda*
    (standardised); S3 (LOSO, B vs A, 2 s.e. and subgroup bootstrap above 0) and S4 (1-degree blocks, 10-fold,
    3 repeats, B vs A, 2 s.e.)."""
    import scocen_discs as scd
    rng = np.random.default_rng(4242)
    ds = um.DataSet(scd.load(), "Sco-Cen")
    X, pX = ds.design("A")
    f = um.fit(ds.y, X, pX, ds.Z)
    eta = np.hstack([X, ds.Z]) @ f["th"]
    out = dict(n=int(ds.n), n_disc=int(ds.y.sum()), n_groups=len(ds.groups), sigma_A=f["sigma"], grid={})
    log(f"== Sco-Cen injection: {ds.n} stars, {int(ds.y.sum())} disks, {len(ds.groups)} subgroups")
    with Pool(4) as pool:
        for g in SC_GRID:
            d3 = d4 = 0
            g3, g4 = [], []
            for i in range(N_SC):
                d2 = copy.copy(ds)
                d2.y = (rng.random(ds.n) < expit(eta + np.log(g) * ds.z["lam"])).astype(float)
                L = um.loso(d2, ("A", "B"), pool)
                c3 = um.compare(L, "A", "B", d2, rng)
                d3 += c3["delta"] > 2 * c3["se"] and c3["boot_ci"][0] > 0
                g3.append(c3["delta"])
                Ls = um.spatial(d2, ("A", "B"), 3, 7000 + 100 * i, pool)
                c4 = um.compare(Ls, "A", "B")
                d4 += c4["delta"] > 2 * c4["se"]
                g4.append(c4["delta"])
            out["grid"][f"{g:.2f}"] = dict(injected_odds_per_sd=g, S3=dict(**binom(d3, N_SC), median_gain=float(np.median(g3))),
                                           S4=dict(**binom(d4, N_SC), median_gain=float(np.median(g4))))
            log(f"   odds per sd {g:.2f}: S3 {d3}/{N_SC} (median {np.median(g3):+.1f}), S4 {d4}/{N_SC} (median {np.median(g4):+.1f})")
    gr = [out["grid"][k]["injected_odds_per_sd"] for k in out["grid"]]
    out["S3_power90"] = power90(gr, [out["grid"][k]["S3"]["power"] for k in out["grid"]])
    out["S4_power90"] = power90(gr, [out["grid"][k]["S4"]["power"] for k in out["grid"]])
    log(f"   90% detection: S3 at odds per sd {out['S3_power90']}, S4 at {out['S4_power90']}")
    (DATA / "results_disc_power_scocen.json").write_text(json.dumps(out, indent=1))
    log("wrote data/results_disc_power_scocen.json")


if __name__ == "__main__":
    {"inject": inject, "perm": perm, "scocen": scocen}[sys.argv[1]]()
