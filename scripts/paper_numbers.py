"""
Every pipeline-derived number in the manuscript, written as LaTeX macros.

Reads the result files the pipeline writes and generates paper/numbers.tex,
which lodestar.tex \\input's. Re-running the pipeline (for Gaia DR4, or after
any change to the method) and then this script updates the paper; no number is
transcribed by hand.

Sources, all under data/:
  results_rules.json      rule_comparison.py -- both scale-combination rules
  results_3d.json         run_3d_extended.py
  results_compare.json    compare_methods.py
  results_followup.json   scocen_followup.py
  results_crossover.json  is_3d_worth_it.py
  results_why3d.json      why_indicate_wins.py  (3D benchmark diagnosis)
  results_kbg.json        kbg_dial.py           (k_bg as a local/global dial)
  results_kbg_real.json   kbg_sensitivity.py    (real regions against k_bg)
  results_bench_indicate.json  bench_vs_indicate.py  (speed and memory)

The two independent routes to the same quantities are cross-checked, so the
paper cannot quote a number the pipeline no longer produces.

    python scripts/paper_numbers.py
"""
import json

import numpy as np

from lodestar.paths import DATA, ROOT
from paper_figures import name_orion

NEW, OLD = "bonferroni", "or"


def load(name):
    return json.loads((DATA / name).read_text())


def f1(x):  return f"{x:.1f}"
def f2(x):  return f"{x:.2f}"
def f3(x):  return f"{x:.3f}"
def sg1(x): return f"{x:+.1f}"
def sg3(x): return f"{x:+.3f}"
def i0(x):  return f"{int(round(x))}"


def pval_draws(p, ndraw=500):
    """A Monte-Carlo p-value; zero means none of ndraw draws, i.e. p < 1/ndraw."""
    return f"< {1/ndraw:.3f}" if p == 0 else f"= {p:.3f}"


def sci(p):
    e = int(np.floor(np.log10(p)))
    return f"{p / 10**e:.1f}\\times10^{{{e}}}"


def main():
    Rr = load("results_rules.json")
    J3 = load("results_3d.json")
    C = load("results_compare.json")
    Fu = load("results_followup.json")
    Xo = load("results_crossover.json")
    W3 = load("results_why3d.json")
    Kd = load("results_kbg.json")
    KR = load("results_kbg_real.json")
    BI = load("results_bench_indicate.json")
    m = {}

    # ---------------------------------------------------------- cross-checks
    for reg, a, b in (("scocen", "n3d", "n_detected_3d"), ("scocen", "n2d", "n_detected_2d"),
                      ("orion", "n3d", "n_detected_3d"), ("orion", "n2d", "n_detected_2d")):
        x, y = Rr[reg][NEW][a], J3[reg][b]
        assert x == y, f"{reg} {a}: rule_comparison {x} != run_3d_extended {y}"
    car_rules, car_cmp = Rr["carina"][NEW], C["carina"]["methods"]["LODESTAR"]
    for k in ("nw", "se", "raw", "matched"):
        assert abs(car_rules[k] - car_cmp[k]) < 1e-9, f"Carina {k} disagrees"

    # ---------------------------------------------------------- nulls
    tot = Rr["nulls"]["total"]
    m["NullFields"] = i0(tot[NEW]["n_fields"])
    m["NullFieldsAnyNew"] = i0(tot[NEW]["fields_any"])
    m["NullFieldsAnyOld"] = i0(tot[OLD]["fields_any"])
    m["NullMaxOld"] = i0(max(v[OLD]["max"] for k, v in Rr["nulls"].items() if k != "total"))

    # ---------------------------------------------------------- calibration
    cal = Rr["calibration"][NEW]
    m["CalPoissonDisc"] = i0(cal["poisson_discoveries"])
    m["CalRampPct"] = f1(cal["ramp_pct"])
    m["CalSixCompl"] = f1(100 * cal["six_completeness"])
    m["CalSixPur"] = f1(100 * cal["six_purity"])

    # ---------------------------------------------------------- Table 1
    rows = []
    for name, v in Rr["table1"].items():
        q, kmax = name.replace("qref=", "").split(", k<=")
        r = v[NEW]
        bold = name == "qref=0.75, k<=32"
        b = (lambda s: f"\\textbf{{{s}}}") if bold else (lambda s: s)
        rows.append(f"$q_{{\\mathrm{{ref}}}}={q}$, $k\\le{kmax}$ & "
                    f"{b(f'{r['fd_mean']:.1f} / {r['fd_max']}')} & {b(f1(100*r['completeness']) + '\\%')} & "
                    f"{f1(100*r['purity'])}\\% & {b(f1(100*r['f1']) + '\\%')} \\\\")
    m["TableConfigRows"] = "\n".join(rows)
    t1 = Rr["table1"]["qref=0.75, k<=32"][NEW]
    m["DefaultCompl"] = f1(100 * t1["completeness"])
    m["DefaultPur"] = f1(100 * t1["purity"])
    m["DefaultFone"] = f1(100 * t1["f1"])
    m["DefaultRich"] = f1(100 * t1["rich"])
    big = Rr["table1"]["qref=0.50, k<=128"][NEW]
    m["LongLadderFDMean"] = f1(big["fd_mean"]); m["LongLadderFDMax"] = i0(big["fd_max"])

    # ---------------------------------------------------------- Sco-Cen
    sc, j = Rr["scocen"][NEW], J3["scocen"]
    m["ScoDet"] = f1(sc["detected"])
    m["ScoGroupsOver"] = i0(sc["groups_over_50"]); m["ScoNGroups"] = i0(sc["n_groups"])
    for key, mac in (("US/rho Oph/L1688", "ScoRateLOph"), ("LCC/Acrux", "ScoRateAcrux"),
                     ("US/delta Sco", "ScoRateDeltaSco"), ("CrA/CrA-North", "ScoRateCrANorth"),
                     ("US/beta Sco", "ScoRateBetaSco"), ("US/Antares", "ScoRateAntares"),
                     ("LCC/sigma Cen", "ScoRateSigmaCen"), ("US/Scorpio-Body", "ScoRateScorpioBody")):
        m[mac] = f1(sc["named"][key])
    m["ScoNThree"] = i0(j["n_detected_3d"]); m["ScoNTwo"] = i0(j["n_detected_2d"])
    m["ScoBoth"] = i0(j["both"]); m["ScoOnlyThree"] = i0(j["only_3d"])
    m["ScoOnlyTwo"] = i0(j["only_2d"]); m["ScoAgree"] = f1(100 * j["agreement"])
    m["ScoStableNine"] = f1(sc["stab_gt09"])
    m["ScoLosObs"] = f3(j["los_observed"]); m["ScoLosCtrl"] = f3(j["los_control"])
    m["ScoLosEx"] = sg3(j["los_excess"])
    m["ScoGroupsRes"] = i0(j["n_groups_resolved"]); m["ScoGroupsDepth"] = i0(j["n_groups"])
    m["ScoLamR"] = sg3(j["lambda_vs_distance"]["pearson_r"])
    m["ScoNSplit"] = i0(Fu["n_split"])

    # two small direct computations: the saturation of the Sco-Cen ladder, and
    # whether the k <= 48 ladder -- calibrated under the per-object rule -- helps
    import warnings
    warnings.filterwarnings("ignore")
    from astropy.table import Table
    from lodestar import lodestar
    from lodestar.paths import data
    t = Table.read(data("scocen_lodestar.ecsv"))
    ks = np.asarray(t["k_star"], int)
    m["ScoSaturated"] = i0(100 * np.mean(ks == ks.max()))
    X = np.column_stack([t["X"], t["Y"], t["Z"]]).astype(float)
    r48 = lodestar(X, k=(4, 8, 16, 32, 48), k_bg=4000)
    m["ScoSaturatedFortyEight"] = i0(100 * r48.saturated)
    m["ScoDetFortyEight"] = f1(100 * r48.any_detected.mean())
    # the field-of-view test of Fig. 1c, rebuilt from the same seed-7 sequence
    rng = np.random.default_rng(7)
    rng.uniform(0, 100, (8000, 2)); rng.uniform(0, 1, 8000); rng.uniform(0, 100, 8000)
    X0 = np.vstack([rng.normal(50, 2.0, (300, 2)), rng.uniform(0, 100, (1500, 2))])
    m["CalFOVLambda"] = sg1(lodestar(X0, k=(4, 8, 16, 32), k_bg=400).Lambda[:300, 1].mean())

    # ---------------------------------------------------------- Orion
    oo, j = Rr["orion"][NEW], J3["orion"]
    m["OriDet"] = f1(oo["detected"])
    m["OriNThree"] = i0(j["n_detected_3d"]); m["OriNTwo"] = i0(j["n_detected_2d"])
    m["OriBoth"] = i0(j["both"]); m["OriOnlyThree"] = i0(j["only_3d"])
    m["OriOnlyTwo"] = i0(j["only_2d"]); m["OriAgree"] = f1(100 * j["agreement"])
    m["OriLosObs"] = f3(j["los_observed"]); m["OriLosCtrl"] = f3(j["los_control"])
    m["OriLosEx"] = sg3(j["los_excess"])
    m["OriGroupsRes"] = i0(j["n_groups_resolved"]); m["OriNGroups"] = i0(j["n_groups"])
    m["OriLamR"] = sg3(j["lambda_vs_distance"]["pearson_r"])
    tag = {"ONC": "ONC", "25 Ori/OB1a": "TwentyFive", r"$\lambda$ Ori": "Lambda",
           r"$\sigma$ Ori": "Sigma", "Monoceros": "Mon"}
    seen = set()
    for g in j["depths"]:
        nm = name_orion(g["l"], g["b"])
        if nm in tag:
            t = tag[nm]; seen.add(nm)
            m[f"Ori{t}N"] = i0(g["n"]); m[f"Ori{t}Obs"] = f1(g["depth_obs"])
            m[f"Ori{t}Sd"] = f1(g["sigma_d"]); m[f"Ori{t}Int"] = f1(g["depth_int"])
    missing = set(tag) - seen
    assert not missing, f"Orion groups no longer recovered: {missing} -- the text needs rewriting"

    # ---------------------------------------------------------- Carina
    c = Rr["carina"][NEW]
    m["CarLodAll"] = f1(c["all"]); m["CarLodNW"] = f1(c["nw"]); m["CarLodSE"] = f1(c["se"])
    m["CarLodRaw"] = sg1(c["raw"]); m["CarLodMatched"] = sg1(c["matched"])
    m["CarSubP"] = f1(c["subclusters"]["P"]); m["CarSubS"] = f1(c["subclusters"]["S"])
    m["CarOB"] = f1(c["ob"]); m["CarNonOB"] = f1(c["non_ob"])
    m["CarOdds"] = f2(c["odds"]); m["CarFisherP"] = sci(c["fisher_p"])
    m["CarOBNW"] = f1(c["ob_nw"]); m["CarNonOBNW"] = f1(c["non_ob_nw"])
    m["CarOBSE"] = f1(c["ob_se"]); m["CarNonOBSE"] = f1(c["non_ob_se"])

    # ---------------------------------------------------------- crossover
    deep, thin = Xo["300"], Xo["40"]
    m["CrossDeepMax"] = f1(max(r["sigma_d"] for r in deep if r["winner"] == "3D"))
    win3 = [r["sigma_d"] for r in thin if r["winner"] == "3D"]
    win2 = [r["sigma_d"] for r in thin if r["winner"] == "2D"]
    m["CrossThinLo"] = f1(max(win3)) if win3 else "0.0"
    m["CrossThinHi"] = f1(min(win2)) if win2 else "--"

    # ---------------------------------------------------------- method comparison
    meth = C["nulls"]["8000"]["methods"]
    key = {"LODESTAR": "Lod", "INDICATE": "Ind", "naive k-NN (x2)": "Naive",
           "grid 4x4 (5sig)": "Grid", "global (5sig)": "Glob", "HDBSCAN (40,10)": "Hdb",
           "HDBSCAN (10,10)": "HdbSmall", "S2D2": "Stwo", "S2D2 (forced)": "StwoF"}
    for mk, t in key.items():
        if mk in meth:
            m[f"Cmp{t}Null"] = f2(meth[mk]["pct"]["mean"])
        rm = C["ramp"]["methods"].get(mk)
        if rm:
            m[f"Cmp{t}Ramp"] = f2(rm["pct"]["mean"]); m[f"Cmp{t}RampDense"] = f1(rm["dense"]["mean"])
        for bk, bt in (("clusters_uniform", "Uni"), ("clusters_ramp", "OnRamp"), ("bench3d", "Three")):
            v = C[bk]["methods"].get(mk)
            if v:
                m[f"Cmp{t}{bt}Fone"] = f1(100 * v["f1"]["mean"])
                m[f"Cmp{t}{bt}Pur"] = f1(100 * v["purity"]["mean"])
                m[f"Cmp{t}{bt}Compl"] = f1(100 * v["completeness"]["mean"])
        v = C["carina"]["methods"].get(mk)
        if v:
            m[f"Cmp{t}CarRaw"] = sg1(v["raw"]); m[f"Cmp{t}CarMatched"] = sg1(v["matched"])
    hd = [C["nulls"][n]["methods"][h]["pct"]["mean"] for n in C["nulls"]
          for h in ("HDBSCAN (10,10)", "HDBSCAN (40,10)")]
    m["CmpHdbNullLo"] = i0(min(hd)); m["CmpHdbNullHi"] = i0(max(hd))
    m["CmpQRamp"] = f2(C["ramp"]["q_mean"]); m["CmpQSix"] = f2(C["clusters_uniform"]["q_mean"])
    m["CmpQCarina"] = f3(C["carina"]["q"])
    reg = C["regions"]
    for rk, t in (("whole field", "All"), ("NW box", "NW"), ("SE box", "SE"),
                  ("Tr14 (r1)", "TrFourteen"), ("Tr16 (r1)", "TrSixteen")):
        v = reg[rk]
        m[f"Reg{t}Q"] = f3(v["q"]); m[f"Reg{t}QU"] = f3(v["q_uniform"])
        m[f"Reg{t}QUsd"] = f3(v["q_uniform_sd"]); m[f"Reg{t}N"] = i0(v["n"])
        m[f"Reg{t}NOB"] = i0(v["n_ob"])
        if "msr" in v:
            m[f"Reg{t}MSR"] = f2(v["msr"]["lam"]); m[f"Reg{t}MSRlo"] = f2(v["msr"]["lo"])
            m[f"Reg{t}MSRhi"] = f2(v["msr"]["hi"]); m[f"Reg{t}MSRp"] = pval_draws(v["msr"]["p"])
            m[f"Reg{t}LDR"] = f2(v["ldr"]["ldr"]); m[f"Reg{t}LDRp"] = sci(v["ldr"]["p"])

    matched = {k: v["matched"] for k, v in C["carina"]["methods"].items() if "forced" not in k}
    m["CmpMaxMatched"] = sg1(max(matched.values()))

    # ---------------------------------------------------------- why INDICATE wins the 3D benchmark
    bias = W3["reference_bias"]
    mem = list(bias["member"].values())
    m["BiasBgPct"] = i0(100 * abs(bias["background"] - 1))
    m["BiasMemMin"] = f1(min(mem)); m["BiasMemMax"] = f1(max(mem))
    b3 = W3["bench3d"]
    m["RadialLodTwo"] = i0(100 * b3["LODESTAR"]["radial"]["2-2.5"])
    m["RadialIndTwo"] = i0(100 * b3["INDICATE"]["radial"]["2-2.5"])
    m["OracleCompl"] = f1(100 * b3["oracle reference"]["completeness"])
    m["OracleFone"] = f1(100 * b3["oracle reference"]["f1"])
    k3 = {int(k): v for k, v in Kd["3d"].items() if k != "INDICATE"}
    k2 = {int(k): v for k, v in Kd["2d"].items() if k != "INDICATE"}
    best3 = max(k3, key=lambda k: k3[k]["f1"])
    m["KbgThreeBest"] = f1(100 * k3[best3]["f1"]); m["KbgThreeBestK"] = i0(best3)
    m["KbgTwoDefault"] = f1(100 * k2[400]["f1"])
    worst2 = max(k2)
    m["KbgTwoWorst"] = f1(100 * k2[worst2]["f1"]); m["KbgTwoWorstFrac"] = f2(k2[worst2]["frac"])
    m["KbgTwoDrop"] = i0(100 * (k2[400]["f1"] - k2[worst2]["f1"]))
    rows = [r"\multicolumn{6}{l}{\textit{3D benchmark, smooth background} ($N = 11\,170$)} \\"]
    for kb, v in sorted(k3.items()):
        mark = (lambda x: f"\\textbf{{{x}}}") if kb == 4000 else (lambda x: x)
        rows.append(f"{mark(kb)} & {v['frac']:.2f} & {100*v['completeness']:.1f} & {100*v['purity']:.1f} "
                    f"& {100*v['f1']:.1f} & -- \\\\")
    iv = Kd["3d"]["INDICATE"]
    rows.append(f"\\indicate & -- & {100*iv['completeness']:.1f} & {100*iv['purity']:.1f} & {100*iv['f1']:.1f} & -- \\\\")
    rows.append(r"\hline")
    rows.append(r"\multicolumn{6}{l}{\textit{2D benchmark, clusters on a ramp} ($N = 6720$)} \\")
    for kb, v in sorted(k2.items()):
        mark = (lambda x: f"\\textbf{{{x}}}") if kb == 400 else (lambda x: x)
        rows.append(f"{mark(kb)} & {v['frac']:.2f} & {100*v['completeness']:.1f} & {100*v['purity']:.1f} "
                    f"& {100*v['f1']:.1f} & {v['ramp_fields_any']}/10 \\\\")
    iv = Kd["2d"]["INDICATE"]
    rows.append(f"\\indicate & -- & {100*iv['completeness']:.1f} & {100*iv['purity']:.1f} & {100*iv['f1']:.1f} "
                f"& {iv['ramp_pct']:.1f}\\% \\\\")
    m["TableKbgRows"] = "\n".join(rows)

    # ---------------------------------------------------------- real regions against k_bg
    def dash(x, fmt=f1):
        return "--" if x is None else fmt(x)
    kc = {int(k): v for k, v in KR["carina"].items()}
    ksc = {int(k): v for k, v in KR["scocen"].items()}
    ko = {int(k): v for k, v in KR["orion"].items()}
    used = KR["used"]
    ncar, nsco, nori = 2790, 13103, 5512
    rows = []
    for kb, v in sorted(kc.items()):
        b = (lambda x: f"\\textbf{{{x}}}") if kb == used["carina"] else (lambda x: x)
        rows.append(f"{b(kb)} & {kb/ncar:.2f} & {v['detected']:.1f} & ${v['raw']:+.1f}$ & ${v['matched']:+.1f}$ "
                    f"& {v['P']:.1f} & {v['S']:.1f} & {v['odds']:.2f} \\\\")
    m["TableKbgCarina"] = "\n".join(rows)
    rows = []
    for kb, v in sorted(ksc.items()):
        b = (lambda x: f"\\textbf{{{x}}}") if kb == used["scocen"] else (lambda x: x)
        n = v["named"]
        rows.append(f"{b(kb)} & {kb/nsco:.2f} & {v['detected']:.1f} & {v['groups_over_50']} & {v['only3d']} "
                    f"& {n['US/rho Oph/L1688']:.1f} & {n['LCC/sigma Cen']:.1f} & {n['US/Scorpio-Body']:.1f} \\\\")
    m["TableKbgScoCen"] = "\n".join(rows)
    rows = []
    onames = ["ONC", "25 Ori/OB1a", r"$\lambda$ Ori", r"$\sigma$ Ori", "Monoceros"]
    for kb, v in sorted(ko.items()):
        b = (lambda x: f"\\textbf{{{x}}}") if kb == used["orion"] else (lambda x: x)
        g = v["groups"]
        rows.append(f"{b(kb)} & {kb/nori:.2f} & {v['detected']:.1f} & {v['only3d']} & "
                    + " & ".join(dash(g[o]["intrinsic"] if o in g else None) for o in onames) + " \\\\")
    m["TableKbgOrion"] = "\n".join(rows)

    mc = [v["matched"] for v in kc.values()]; rc = [v["raw"] for v in kc.values()]
    m["CarKbgLo"] = i0(min(kc)); m["CarKbgHi"] = i0(max(kc))
    m["CarMatchedMin"] = sg1(min(mc)); m["CarMatchedMax"] = sg1(max(mc))
    m["CarRawMin"] = sg1(min(rc)); m["CarRawMax"] = sg1(max(rc))
    m["CarPMin"] = f1(min(v["P"] for v in kc.values())); m["CarPMax"] = f1(max(v["P"] for v in kc.values()))
    m["CarOddsMin"] = f2(min(v["odds"] for v in kc.values())); m["CarOddsMax"] = f2(max(v["odds"] for v in kc.values()))
    m["CarMatchedMaxAll"] = sg1(max(max(mc), max(matched.values())))
    m["ScoKbgLo"] = i0(min(ksc)); m["ScoKbgHi"] = i0(max(ksc))
    m["ScoDetMin"] = f1(min(v["detected"] for v in ksc.values())); m["ScoDetMax"] = f1(max(v["detected"] for v in ksc.values()))
    m["ScoGroupsMin"] = i0(min(v["groups_over_50"] for v in ksc.values()))
    m["ScoGroupsMax"] = i0(max(v["groups_over_50"] for v in ksc.values()))
    m["ScoOnlyThreeMin"] = i0(min(v["only3d"] for v in ksc.values()))
    m["ScoOnlyThreeMax"] = i0(max(v["only3d"] for v in ksc.values()))
    m["OriKbgLo"] = i0(min(ko)); m["OriKbgHi"] = i0(max(ko))
    m["OriOnlyThreeMin"] = i0(min(v["only3d"] for v in ko.values()))
    m["OriOnlyThreeMax"] = i0(max(v["only3d"] for v in ko.values()))
    stable = {kb: v for kb, v in ko.items() if all(o in v["groups"] for o in onames)
              and all(v["groups"][o]["intrinsic"] > 0 for o in onames[:3])}
    m["OriStableLo"] = i0(min(stable)); m["OriStableHi"] = i0(max(stable))
    m["OriStableFracLo"] = f2(min(stable) / nori); m["OriStableFracHi"] = f2(max(stable) / nori)
    sig = [v["groups"][r"$\sigma$ Ori"]["intrinsic"] for v in stable.values()]
    m["OriSigmaMin"] = f1(min(sig)); m["OriSigmaMax"] = f1(max(sig))

    # ---------------------------------------------------------- implementation and cost
    bv, bo, plat = BI["vectorised"], BI["carina_original"], BI["platform"]
    big = max(bv.values(), key=lambda d: d["n"])
    two = lambda x: f"{x:.2f}"
    m["PerfCPU"] = plat["cpu"]; m["PerfCores"] = i0(plat["cores"])
    m["PerfLodCarina"] = two(bv["Carina"]["lodestar_s"]); m["PerfLodSco"] = two(bv["Sco-Cen"]["lodestar_s"])
    m["PerfLodBig"] = f1(big["lodestar_s"]); m["PerfBigN"] = f"{big['n']:,}".replace(",", "\\,")
    m["PerfLodMemMax"] = two(max(d["lodestar_gb"] for d in bv.values()))
    m["PerfIndSco"] = f1(bv["Sco-Cen"]["indicate_s"]); m["PerfIndBig"] = i0(big["indicate_s"])
    m["PerfIndIdxSco"] = two(bv["Sco-Cen"]["indicate_index_only_s"])
    speed = [d["indicate_s"] / d["lodestar_s"] for d in bv.values()]
    m["PerfSpeedMin"] = i0(min(speed)); m["PerfSpeedMax"] = i0(max(speed))
    m["PerfOrigRun"] = i0(bo["one_index_s"]); m["PerfOrigTotalMin"] = i0(bo["total_with_threshold_s"] / 60)
    m["PerfResampSco"] = i0(BI["scocen_resampling_30_s"])
    mems = sorted(((d["n"], d["lodestar_gb"]) for d in bv.values() if d["n"] >= 50000))

    # ---------------------------------------------------------- claims the prose makes
    # If a re-run (DR4, a method change) breaks one of these, the text around
    # the macro has to be rewritten, not just re-typeset.
    claims = {
        "Sco-Cen neighbourhoods sit below their depth-scrambled control":
            J3["scocen"]["los_excess"] < 0,
        "Orion neighbourhoods sit above theirs": J3["orion"]["los_excess"] > 0,
        "the Monoceros group has no measurable intrinsic depth": float(m["OriMonInt"]) == 0.0,
        "every SigMA group is resolved in depth":
            J3["scocen"]["n_groups_resolved"] == J3["scocen"]["n_groups"],
        "no false discoveries on any null field under the per-object rule":
            tot[NEW]["fields_any"] == 0,
        "INDICATE beats LODESTAR on the 3D benchmark":
            C["bench3d"]["methods"]["INDICATE"]["f1"]["mean"] > C["bench3d"]["methods"]["LODESTAR"]["f1"]["mean"],
        "LODESTAR has the highest F1 with clusters on the ramp":
            max(C["clusters_ramp"]["methods"], key=lambda k: C["clusters_ramp"]["methods"][k]["f1"]["mean"]) == "LODESTAR",
        "the LODESTAR raw Carina gap is under half of INDICATE's":
            c["raw"] < 0.5 * C["carina"]["methods"]["INDICATE"]["raw"],
        "LODESTAR's matched Carina gap is negative": c["matched"] < 0,
        "no method finds a matched Carina gap above 3 points": max(matched.values()) < 3,
        "NW and SE sit above their uniform Q by the same amount (within 0.01)":
            abs((C["regions"]["NW box"]["q"] - C["regions"]["NW box"]["q_uniform"])
                - (C["regions"]["SE box"]["q"] - C["regions"]["SE box"]["q_uniform"])) < 0.01,
        "OB stars are segregated by both measures in every region":
            all(C["regions"][r]["msr"]["lo"] > 1 and C["regions"][r]["ldr"]["ldr"] > 1
                for r in C["regions"] if "msr" in C["regions"][r]),
        "3D wins at the largest sigma_d in the deep field": deep[-1]["winner"] == "3D",
        "the reference is inflated for every cluster's members": min(mem) > 1.3,
        "the reference is close to right for background stars": abs(bias["background"] - 1) < 0.15,
        "the oracle recovers more members than INDICATE": b3["oracle reference"]["completeness"] > b3["INDICATE"]["completeness"],
        "yet the oracle's F1 is below INDICATE's": b3["oracle reference"]["f1"] < b3["INDICATE"]["f1"],
        "LODESTAR matches INDICATE on the 3D benchmark at larger k_bg":
            k3[best3]["f1"] >= Kd["3d"]["INDICATE"]["f1"] - 0.005 and best3 > 4000,
        "the same move costs F1 on the gradient benchmark": k2[worst2]["f1"] < k2[400]["f1"] - 0.05,
        "and produces false detections on a bare ramp": k2[worst2]["ramp_fields_any"] > 0,
        "Carina: at matched density at most 15% of the published gap survives at any k_bg":
            max(mc) < 0.15 * C["carina"]["methods"]["INDICATE"]["raw"],
        "Carina: R and F are never detected at any k_bg":
            all(v["R"] == 0 and v["F"] == 0 for v in kc.values()),
        "Carina: P is detected at every k_bg": all(v["P"] > 10 for v in kc.values()),
        "Carina: S vanishes at the most global k_bg (the text calls it marginal)":
            min(v["S"] for v in kc.values()) == 0,
        "Carina: the OB result holds at every k_bg":
            all(v["odds"] > 2 and v["fisher_p"] < 1e-5 for v in kc.values()),
        "Carina: the raw LODESTAR gap grows with k_bg": rc == sorted(rc),
        "Sco-Cen: depth adds more than 2000 detections at every k_bg":
            all(v["only3d"] > 2000 for v in ksc.values()),
        "Orion: depth adds more than 500 detections at every k_bg":
            all(v["only3d"] > 500 for v in ko.values()),
        "Orion: Monoceros has no measurable depth at every k_bg":
            all(v["groups"].get("Monoceros", {}).get("intrinsic", 0.0) == 0.0 for v in ko.values()),
        "Orion: the used k_bg is inside the stable range": used["orion"] in stable,
        "LODESTAR is faster than INDICATE with its threshold on every sample": min(speed) > 1,
        "LODESTAR's memory does not grow with n (200k within 25% of 50k)":
            mems[-1][1] < 1.25 * mems[0][1],
        "INDICATE's index alone is cheaper than LODESTAR": all(
            d["indicate_index_only_s"] < d["lodestar_s"] for d in bv.values()),
        "the original INDICATE code agrees exactly with the vectorised one":
            bo["identical_to_vectorised"] == 1.0,
        "Sco-Cen: L1688 > sigma Cen > Scorpio-Body at every k_bg":
            all(v["named"]["US/rho Oph/L1688"] > v["named"]["LCC/sigma Cen"] > v["named"]["US/Scorpio-Body"]
                for v in ksc.values()),
    }
    failed = [k for k, ok in claims.items() if not ok]
    assert not failed, "claims in the text no longer hold: " + "; ".join(failed)

    # ---------------------------------------------------------- appendix: old vs new rule
    def pair(label, old, new, fmt=f1, unit=""):
        return f"{label} & {fmt(old)}{unit} & {fmt(new)}{unit} \\\\"
    a = []
    a.append(pair("Poisson fields with any discovery", tot[OLD]["fields_any"], tot[NEW]["fields_any"], i0,
                  f" / {tot[NEW]['n_fields']}"))
    a.append(pair("six clusters, completeness", 100 * Rr["calibration"][OLD]["six_completeness"],
                  100 * Rr["calibration"][NEW]["six_completeness"], unit="\\%"))
    a.append(pair("six clusters, purity", 100 * Rr["calibration"][OLD]["six_purity"],
                  100 * Rr["calibration"][NEW]["six_purity"], unit="\\%"))
    o1, n1 = Rr["table1"]["qref=0.75, k<=32"][OLD], Rr["table1"]["qref=0.75, k<=32"][NEW]
    a.append(pair("3D benchmark, $F_1$", 100 * o1["f1"], 100 * n1["f1"], unit="\\%"))
    for lab_, k_ in (("Sco-Cen detected", "detected"), ("Orion detected", "detected")):
        reg_ = "scocen" if "Sco" in lab_ else "orion"
        a.append(pair(lab_, Rr[reg_][OLD][k_], Rr[reg_][NEW][k_], unit="\\%"))
    a.append(pair("Sco-Cen found only with depth", Rr["scocen"][OLD]["only3d"], Rr["scocen"][NEW]["only3d"], i0))
    a.append(pair("Orion found only with depth", Rr["orion"][OLD]["only3d"], Rr["orion"][NEW]["only3d"], i0))
    a.append(pair("SigMA groups $>50\\%$ detected", Rr["scocen"][OLD]["groups_over_50"],
                  Rr["scocen"][NEW]["groups_over_50"], i0))
    so, sn = Rr["orion"][OLD]["groups"], Rr["orion"][NEW]["groups"]
    for g in (r"$\sigma$ Ori", "Monoceros"):
        if g in so and g in sn:
            a.append(pair(f"{g} intrinsic depth (pc)", so[g]["intrinsic"], sn[g]["intrinsic"]))
    co, cn = Rr["carina"][OLD], Rr["carina"][NEW]
    a.append(pair("Carina NW$-$SE, raw", co["raw"], cn["raw"], sg1))
    a.append(pair("Carina NW$-$SE, matched", co["matched"], cn["matched"], sg1))
    a.append(pair("Carina sub-cluster P detected", co["subclusters"]["P"], cn["subclusters"]["P"], unit="\\%"))
    a.append(pair("Carina sub-cluster S detected", co["subclusters"]["S"], cn["subclusters"]["S"], unit="\\%"))
    a.append(pair("Carina OB / non-OB odds ratio", co["odds"], cn["odds"], f2))
    m["TableRuleRows"] = "\n".join(a)

    # ---------------------------------------------------------- write
    out = ["% Generated by scripts/paper_numbers.py -- do not edit by hand.",
           "% Re-run the pipeline, then this script, to update the manuscript."]
    for k, v in sorted(m.items()):
        out.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (ROOT / "paper" / "numbers.tex").write_text("\n".join(out) + "\n")
    print(f"wrote paper/numbers.tex ({len(m)} macros); cross-checks passed")


if __name__ == "__main__":
    main()
