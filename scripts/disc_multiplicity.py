"""
Correction for multiple testing over the primary tests specified in advance (made after the tests).

The family: every primary test of the analyses listed as specified in advance in the paper (Appendix A), with the
statistic its plan named. Left out: the repetitions of the same tests on other age scales (the same hypotheses on
the same stars), the gates (the age requirement of Perseus, Vela OB2 and Cepheus Far North; the validation of the
accretion flag), simulations (injections, power, design) and the secondary tests. The infall tests were not run.

p-values, two-sided: the permutation p where a permutation test was run on the primary statistic (the most
conservative available); otherwise from the normal approximation, z = Delta/SE for a gain in log-likelihood and
z = ln(odds)/SE with SE from the 95% sky-cell interval for an odds ratio.

Reported: the Holm (family-wise error) and Benjamini-Hochberg (false discovery rate) decisions at 5%, and the Holm
decisions with the normal approximation also for the tests that have a permutation p.

    python scripts/disc_multiplicity.py   -> data/results_disc_multiplicity.json
"""
import json

import numpy as np
from scipy.stats import norm

from lodestar.paths import DATA


def load(n):
    return json.loads((DATA / n).read_text())


def p_gain(d, se):
    return float(2 * norm.sf(abs(d) / se))


def p_odds(o, ci):
    se = (np.log(ci[1]) - np.log(ci[0])) / (2 * 1.96)
    return float(2 * norm.sf(abs(np.log(o)) / se))


def family():
    SX, UF = load("results_scocen_exposure.json"), load("results_scocen_fuv.json")
    KA = load("results_disc_review_checks.json")["kounkel_all_members"]
    UM, AP = load("results_disc_unified.json"), load("results_disc_age_perm.json")
    TR, SC = load("results_taurus.json"), load("results_scocen_discs.json")
    C1, C2 = load("results_positive_control.json"), load("results_positive_control_published.json")["J<=16"]
    C3 = load("results_positive_control_completeness.json")["primary"]
    FR, ON, AC = load("results_fried_test.json"), load("results_onc_core.json")["ONC"], load("results_accretion_test.json")
    e = SX["nominal"]["Upper Sco, Luhman & Esplin"]["age"]["E_rho"]
    f = UF["main"]["dose"]
    ka = KA["spatial_B_vs_A"]
    rows = [
        ("Upper Sco: density integrated along the tracks", "odds", p_odds(e["odds"], e["ci"])),
        ("Upper Sco: integrated FUV flux", "odds", p_odds(f["odds"], f["ci"])),
        ("Orion: odds per sd of Lambda* among Kounkel members", "odds", p_odds(*KA["odds_per_sd"][:1], KA["odds_per_sd"][1:])),
        ("Orion: Lambda* gain among Kounkel members", "gain", p_gain(ka["delta"], ka["se"])),
        ("Orion: subgroup ages for left-out subgroups", "permutation", AP["Orion-K"]["p"]),
        ("Joint model: P1", "gain", p_gain(UM["P1"]["delta"], UM["P1"]["se"])),
        ("Joint model: Lambda* beyond age, Orion", "gain", p_gain(UM["P2"]["Orion-K"]["delta"], UM["P2"]["Orion-K"]["se"])),
        ("Joint model: Lambda* beyond age, Upper Sco", "gain", p_gain(UM["P2"]["Upper Sco"]["delta"], UM["P2"]["Upper Sco"]["se"])),
        ("Taurus T1: correlation (sign predicted)", "permutation", TR["T1"]["p_perm"]),
        ("Taurus T2: Taurus ages", "permutation", AP["Taurus"]["p"]),
        ("Taurus T3: Orion's age relation", "gain", p_gain(TR["T3"]["delta"], TR["T3"]["se"])),
        ("Sco-Cen S1: ages for left-out subgroups", "permutation", SC["S1"]["perm"]["p"]),
        ("Sco-Cen S2: Orion's age relation", "gain", p_gain(SC["S2"]["delta"], SC["S2"]["se"])),
        ("Sco-Cen S3: Lambda* beyond age", "gain", p_gain(SC["S3"]["delta"], SC["S3"]["se"])),
        ("Sco-Cen S5: Orion's Lambda* dependence", "gain", p_gain(SC["S5"]["delta"], SC["S5"]["se"])),
        ("Sco-Cen S6: correlation (sign predicted)", "permutation", SC["S6"]["p_perm"]),
        ("Cygnus OB2 control 1: odds per dex of FUV", "odds", p_odds(C1["P1"]["odds"], C1["P1"]["ci_block"])),
        ("Cygnus OB2 control 1: gain in left-out cells", "gain",
         p_gain(C1["P2"]["gain"], (C1["P2"]["ci"][1] - C1["P2"]["ci"][0]) / (2 * 1.96))),
        ("Cygnus OB2 control 2: odds per dex of FUV", "odds", p_odds(C2["P1"]["odds"], C2["P1"]["ci_block"])),
        ("Cygnus OB2 control 2: gain in left-out cells", "gain",
         p_gain(C2["P2"]["gain"], (C2["P2"]["ci"][1] - C2["P2"]["ci"][0]) / (2 * 1.96))),
        ("Cygnus OB2: completeness-corrected odds", "odds", p_odds(C3["odds"], C3["ci_block"])),
        ("FRIED v2: Upper Sco", "gain", p_gain(FR["Upper Sco"]["P1"]["delta"], FR["Upper Sco"]["P1"]["se"])),
        ("FRIED v2: Orion", "gain", p_gain(FR["Orion-K"]["P1"]["delta"], FR["Orion-K"]["P1"]["se"])),
        ("ONC core P1: distance beyond age", "gain", p_gain(ON["P1"]["delta"], ON["P1"]["se"])),
        ("ONC core P2: age beyond distance", "gain", p_gain(ON["P2"]["delta"], ON["P2"]["se"])),
        ("Accretion A1: ages for left-out subgroups", "permutation", AC["A1"]["perm"]["p"]),
        ("Accretion A2: Lambda* beyond age", "gain", p_gain(AC["A2"]["delta"], AC["A2"]["se"])),
    ]
    normal = {"Orion: subgroup ages for left-out subgroups": p_gain(UM["loso"]["Orion-K"]["age"]["delta"], UM["loso"]["Orion-K"]["age"]["se"]),
              "Taurus T1: correlation (sign predicted)": p_odds(TR["T1"]["odds"], TR["T1"]["ci_block"]),
              "Taurus T2: Taurus ages": p_gain(TR["T2"]["delta"], TR["T2"]["se"]),
              "Sco-Cen S1: ages for left-out subgroups": p_gain(SC["S1"]["delta"], SC["S1"]["se"]),
              "Sco-Cen S6: correlation (sign predicted)": p_odds(SC["S6"]["odds"], SC["S6"]["ci_block"]),
              "Accretion A1: ages for left-out subgroups": p_gain(AC["A1"]["delta"], AC["A1"]["se"])}
    return rows, normal


def holm(p, alpha=0.05):
    o = np.argsort(p)
    k = len(p)
    rej = np.zeros(k, bool)
    for i, j in enumerate(o):
        if p[j] <= alpha / (k - i):
            rej[j] = True
        else:
            break
    return rej


def bh(p, alpha=0.05):
    o = np.argsort(p)
    k = len(p)
    ok = [i for i, j in enumerate(o) if p[j] <= alpha * (i + 1) / k]
    rej = np.zeros(k, bool)
    if ok:
        rej[o[:max(ok) + 1]] = True
    return rej


def main():
    rows, normal = family()
    p = np.array([r[2] for r in rows])
    H, B = holm(p), bh(p)
    pn = np.array([normal.get(r[0], r[2]) for r in rows])
    Hn = holm(pn)
    out = {"n_tests": len(rows), "alpha": 0.05, "tests": []}
    for (name, kind, pv), h, b, q, hn in sorted(zip(rows, H, B, pn, Hn), key=lambda x: x[0][2]):
        out["tests"].append(dict(test=name, p_from=kind, p=pv, holm=bool(h), bh=bool(b), p_normal=float(q), holm_normal=bool(hn)))
        print(f"{pv:9.2e}  {'H' if h else '-'}{'B' if b else '-'}  {kind:11s}  normal {q:9.2e} {'H' if hn else '-'}  {name}")
    out["n_holm_normal"] = int(Hn.sum())
    out["n_nominal"] = int((p < 0.05).sum())
    out["n_holm"], out["n_bh"] = int(H.sum()), int(B.sum())
    print(f"{len(rows)} tests: {out['n_nominal']} with p < 0.05, {out['n_holm']} after Holm, {out['n_bh']} after Benjamini-Hochberg")
    (DATA / "results_disc_multiplicity.json").write_text(json.dumps(out, indent=1))
    print("wrote data/results_disc_multiplicity.json")


if __name__ == "__main__":
    main()
