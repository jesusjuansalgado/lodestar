"""
The disk tests on every model age scale (docs/disc_ages_plan.md, decision D1).

For each model set (P, B, S0, S34, S51) and diagram (BP-RP, G-RP) of scripts/subgroup_ages.py, the subgroup ages
replace the literature ages, and Orion's age coefficient is re-estimated on the same scale. The literature scale
is rerun the same way as a reference. Subgroups without an age on a scale are left out of it.

  1. Sco-Cen S2   Orion's age relation applied without refitting its slope: Delta ln L > 0 with the 95%
                  subgroup-bootstrap interval above 0 (held)
  2. Sco-Cen S1   the age relation fitted within Sco-Cen predicts left-out subgroups: age permutation p < 0.05
  3. Orion S1     Kounkel's subgroups: the ages predict left-out subgroups: age permutation p < 0.05
  4. signs        in Orion, Upper Sco, Sco-Cen and Taurus the sign of the observed odds of a disk per sd of
                  Lambda* agrees with the sign predicted from the subgroup ages, exp(slope x beta), where slope is
                  the change of log subgroup age per sd of Lambda* on the scale and beta Orion's coefficient
  reported        Sco-Cen S3 (Lambda* added to the age); the age coefficients; the number of subgroups per scale

The age permutation test is sequential (Besag & Clifford 1991): it stops when 10 permutations give a gain at least
as large as observed (p = 10 / n) or after 400 (p = (k + 1) / (n + 1), at least 0.0025). Its statistic fixes the
subgroup scatter at the full-data value of the model without ages, for the observed and every permuted assignment;
the reported gains (S1, S2, S3) use the full model as in the paper.

    python scripts/disc_age_scales.py          -> data/results_disc_age_scales.json
    python scripts/disc_age_scales.py second   second pass: Orion on the joint-colour and HR-diagram scales, Sco-Cen
                                               and Taurus on the joint-colour scale (added as "second_pass")
    python scripts/disc_age_scales.py expansion   expansion ages in every region (added as "expansion")
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):     # one BLAS thread per worker: four
    os.environ.setdefault(_v, "1")                                         # workers with four threads each spin

import copy
import json
from multiprocessing import Pool

import numpy as np
from astropy.table import Table

from lodestar.paths import DATA, data

import disc_unified_model as um
import scocen_discs as scd
import taurus_discs as td

SETS = ("P", "B", "S0", "S34", "S51")
DIAGRAMS = ("bp_rp", "g_rp")
PERM_MAX, PERM_H, PERM_BATCH = 400, 10, 40     # sequential permutation test (Besag & Clifford 1991)


def log(*a):
    print(*a, flush=True)


def _loso_fixed(args):
    """Held-out log-likelihood of every star, each subgroup predicted from the others, with the subgroup scatter
    fixed at sigma (one Newton solve per fit instead of the scatter search)."""
    ds, ages, sigma, model = args
    d2 = copy.copy(ds)
    if ages is not None:
        d2.age = ages[ds.gid]
    X, pX = d2.design(model)
    L = np.zeros(ds.n)
    for j in range(len(ds.groups)):
        tr, te = ds.gid != j, ds.gid == j
        f = um.fit(ds.y[tr], X[tr], pX, ds.Z[tr], 0.0, sigmas=[sigma])
        L[te] = um.predict_ll(f, X[te], ds.Z[te], ds.y[te], 0.0)
    return L


def perm_seq(ds, pool, rng):
    """Age permutation test of the gain of model A over A0 for left-out subgroups. The statistic uses the subgroup
    scatter of the full-data A0 fit (independent of the ages) for the observed and every permuted assignment.
    Sequential: stop at PERM_H permutations at least as large as observed (p = h / n), else at PERM_MAX
    (p = (k + 1) / (n + 1))."""
    X0, p0 = ds.design("A0")
    sigma = um.fit(ds.y, X0, p0, ds.Z)["sigma"]
    J = len(ds.groups)
    ages = np.array([ds.age[ds.gid == j][0] for j in range(J)])
    L0 = _loso_fixed((ds, None, sigma, "A0"))
    obs = float((_loso_fixed((ds, ages, sigma, "A")) - L0).sum())
    gains, k = [], 0
    while len(gains) < PERM_MAX and k < PERM_H:
        batch = [(ds, ages[rng.permutation(J)], sigma, "A") for _ in range(PERM_BATCH)]
        for L in pool.map(_loso_fixed, batch):
            gains.append(float((L - L0).sum()))
        k = int(np.sum(np.array(gains) >= obs - 1e-9))
    n = len(gains)
    p = k / n if k >= PERM_H else (k + 1) / (n + 1)
    return dict(observed=obs, n_perm=n, n_ge=k, p=float(p), sigma_fixed=float(sigma), sequential=True,
                null_median=float(np.median(gains)), null_max=float(np.max(gains)), n_groups=J)


def scale_ages(A, prefix, set_, diagram):
    out = {}
    for k, v in A.items():
        reg, grp = k.split("|", 1)
        r = v.get(set_, {}).get(diagram) if reg == prefix else None
        if r:
            out[grp] = np.log10(r["age_myr"] * 1e6)
    return out


def with_ages(t, ages, group_col="group"):
    """Table restricted to subgroups with an age on the scale, log_age_group replaced."""
    g = np.asarray(t[group_col]).astype(str)
    keep = np.isin(g, list(ages))
    t = t[keep].copy()
    t["log_age_group"] = np.array([ages[x] for x in np.asarray(t[group_col]).astype(str)])
    return t


def slope(t):
    lam = np.asarray(t["lam"], float)
    z = (lam - lam.mean()) / lam.std()
    return float(np.polyfit(z, np.asarray(t["log_age_group"], float), 1)[0])


def run_scale(name, ages_orionK, ages_scocen, ages_taurus, pool, rng, observed):
    out = {"scale": name}
    U = Table.read(data(um.INPUTS))
    tO = with_ages(U[np.asarray(U["set"]).astype(str) == "Orion-K"], ages_orionK)
    dsO = um.DataSet(tO, "Orion-K")
    fA = um.full_fit(dsO, "A")
    beta = float(np.log(fA["age_odds_per_dex"][0]))
    out["orion"] = dict(n_groups=len(dsO.groups), age_odds_per_dex=fA["age_odds_per_dex"], beta=beta)
    c1, _, _ = scd.s123(dsO, beta, pool, rng, perm=False)
    c1["perm"] = perm_seq(dsO, pool, rng)
    out["orion"]["S1"] = c1
    tS = with_ages(scd.load(), ages_scocen)
    dsS = um.DataSet(tS, "Sco-Cen")
    s1, s2, s3 = scd.s123(dsS, beta, pool, rng, perm=False)
    s1["perm"] = perm_seq(dsS, pool, rng)
    out["scocen"] = dict(n_groups=len(dsS.groups), S1=s1, S2=s2, S3=s3,
                         age_odds_per_dex=um.full_fit(dsS, "A")["age_odds_per_dex"])
    tU = with_ages(U[np.asarray(U["set"]).astype(str) == "Upper Sco"], ages_scocen)
    tT = td.load()
    tT = with_ages(tT, ages_taurus, group_col="gmm") if "gmm" in tT.colnames else with_ages(tT, ages_taurus)
    signs = {}
    for reg, t in (("Orion", tO), ("Upper Sco", tU), ("Sco-Cen", tS), ("Taurus", tT)):
        sl = slope(t) if len(t) else float("nan")
        pred = float(np.exp(sl * beta))
        obs = observed[reg]
        signs[reg] = dict(slope_logage_per_sd=sl, predicted=pred, observed=obs,
                          agree=bool(np.sign(np.log(pred)) == np.sign(np.log(obs))))
    out["signs"] = signs
    crit = {"1 Sco-Cen S2 held": bool(s2["held"]),
            "2 Sco-Cen S1 permutation p < 0.05": bool(s1["perm"]["p"] < 0.05),
            "3 Orion S1 permutation p < 0.05": bool(c1["perm"]["p"] < 0.05),
            "4 signs agree in every region": all(v["agree"] for v in signs.values())}
    out["criteria"] = crit
    out["holds"] = all(crit.values())
    log(f"== {name}: Orion {len(dsO.groups)} subgroups, age odds/dex {fA['age_odds_per_dex'][0]:.3f}, S1 "
        f"{c1['delta']:+.1f} p {c1['perm']['p']:.4f}; Sco-Cen {len(dsS.groups)} subgroups, S1 {s1['delta']:+.1f} p "
        f"{s1['perm']['p']:.4f}, S2 {s2['delta']:+.1f} [{s2['boot_ci'][0]:+.1f}, {s2['boot_ci'][1]:+.1f}] better in "
        f"{s2['groups_better']}/{s2['n_groups']}, S3 {s3['delta']:+.1f}; signs "
        + ", ".join(f"{k} {v['predicted']:.2f}/{v['observed']:.2f}" for k, v in signs.items())
        + f" -> {'HOLDS' if out['holds'] else 'does not hold: ' + ', '.join(k for k, v in crit.items() if not v)}")
    return out


def main():
    rng = np.random.default_rng(83)
    A = json.loads((DATA / "results_subgroup_ages.json").read_text())["ages"]
    SY = json.loads((DATA / "results_disc_synthesis.json").read_text())["regions"]
    observed = {k: float(v["odds"]) for k, v in SY.items()}
    lit_orion = {g: float(v) for g, v in um.kounkel_ages().items()}
    lit_scocen = {g: float(np.log10(v * 1e6)) for g, v in scd.group_ages(scd.AGE_COL).items()}
    lit_taurus = {g: float(np.log10(v * 1e6)) for g, v in td.AGES_MYR.items()}
    res = {}
    with Pool(4) as pool:
        res["literature"] = run_scale("literature", lit_orion, lit_scocen, lit_taurus, pool, rng, observed)
        for s in SETS:
            for d in DIAGRAMS:
                name = f"{s} {d}"
                res[name] = run_scale(name, scale_ages(A, "orion_kounkel", s, d), scale_ages(A, "scocen", s, d),
                                      scale_ages(A, "taurus", s, d), pool, rng, observed)
    model = [k for k in res if k != "literature"]
    res["D1"] = dict(scale_independent=all(res[k]["holds"] for k in model),
                     holds_on=[k for k in model if res[k]["holds"]],
                     fails_on={k: [c for c, v in res[k]["criteria"].items() if not v] for k in model if not res[k]["holds"]})
    (DATA / "results_disc_age_scales.json").write_text(json.dumps(res, indent=1))
    log(f"D1: {'scale-independent' if res['D1']['scale_independent'] else 'scale-dependent'}; fails on {res['D1']['fails_on']}")
    log("wrote data/results_disc_age_scales.json")


def second():
    """Second pass (plan section "Second pass: sharper Orion ages"): Orion on the joint-colour and HR-diagram
    scales of each model set; Sco-Cen and Taurus on the joint-colour scale of the same set. The plan's outcome
    per scale is criteria 1, 3 and the Orion sign; the other criteria are computed and reported as well."""
    rng = np.random.default_rng(84)
    A = json.loads((DATA / "results_subgroup_ages.json").read_text())["ages"]
    SY = json.loads((DATA / "results_disc_synthesis.json").read_text())["regions"]
    observed = {k: float(v["odds"]) for k, v in SY.items()}
    res = {}
    with Pool(4) as pool:
        for s in SETS:
            sc, ta = scale_ages(A, "scocen", s, "joint"), scale_ages(A, "taurus", s, "joint")
            for kind in ("joint", "hr"):
                oK = scale_ages(A, "orion_kounkel", s, kind)
                name = f"{s} {kind}"
                if len(oK) < 3 or len(sc) < 3:
                    res[name] = dict(scale=name, skipped=f"{len(oK)} Orion and {len(sc)} Sco-Cen subgroups with ages")
                    log(f"== {name}: skipped ({res[name]['skipped']})")
                    continue
                r = run_scale(name, oK, sc, ta, pool, rng, observed)
                r["planned"] = {"1 Sco-Cen S2 held": r["criteria"]["1 Sco-Cen S2 held"],
                                "3 Orion S1 permutation p < 0.05": r["criteria"]["3 Orion S1 permutation p < 0.05"],
                                "4 Orion sign agrees": r["signs"]["Orion"]["agree"]}
                r["planned_hold"] = all(r["planned"].values())
                res[name] = r
    out = json.loads((DATA / "results_disc_age_scales.json").read_text())
    out["second_pass"] = res
    (DATA / "results_disc_age_scales.json").write_text(json.dumps(out, indent=1))
    log("second pass: planned criteria hold on " + ", ".join(k for k, v in res.items() if v.get("planned_hold")))
    log("wrote data/results_disc_age_scales.json (second_pass added)")


def expansion():
    """Phase 1e (plan section "Phase 1e: expansion ages"): criteria 1-4 with the expansion ages of
    scripts/subgroup_expansion.py replacing the subgroup ages in every region."""
    rng = np.random.default_rng(85)
    E = json.loads((DATA / "results_subgroup_expansion.json").read_text())
    SY = json.loads((DATA / "results_disc_synthesis.json").read_text())["regions"]
    observed = {k: float(v["odds"]) for k, v in SY.items()}
    ages = {}
    for key, r in E["subgroups"].items():
        reg, grp = key.split("|", 1)
        if r and r["expanding"]:
            ages.setdefault(reg, {})[grp] = float(np.log10(r["tau_myr"] * 1e6))
    with Pool(4) as pool:
        r = run_scale("expansion", ages.get("orion_kounkel", {}), ages.get("scocen", {}), ages.get("taurus", {}),
                      pool, rng, observed)
    r["E1_usable"] = E["validation"]["E1"]["usable"]
    r["orion_informative"] = r["orion"]["n_groups"] >= 6
    r["counts_for_D1"] = bool(r["E1_usable"])
    out = json.loads((DATA / "results_disc_age_scales.json").read_text())
    out["expansion"] = r
    (DATA / "results_disc_age_scales.json").write_text(json.dumps(out, indent=1))
    log("wrote data/results_disc_age_scales.json (expansion added)")


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    {"second": second, "expansion": expansion}.get(mode, main)()
