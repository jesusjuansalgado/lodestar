"""
Every pipeline-derived number in the manuscript, written as LaTeX macros.

Reads the result files the pipeline writes and generates
data/numbers_lodestar.tex, the macros the LODESTAR paper \\input's. Re-running the pipeline (for Gaia DR4, or after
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
  results_dr4.json        dr4_compare.py        (Gaia DR3 against DR4)

The two independent routes to the same quantities are cross-checked, so the
paper cannot quote a number the pipeline no longer produces.

    python scripts/paper_numbers.py

If a manuscript checkout exists (the directory in LODESTAR_PAPER, or
../lodestar-paper next to this repository), the macros are also copied there
as numbers.tex.
"""
import json
import os
from pathlib import Path

import numpy as np

from lodestar.paths import DATA, ROOT
from paper_figures import name_orion

NEW, OLD = "bonferroni", "or"


def load(name):
    return json.loads((DATA / name).read_text())


def f1(x):  return f"{x:.1f}"
def f2(x):  return f"{x:.2f}"
def f3(x):  return f"{x:.3f}"
def sg1(x): return "0.0" if f"{abs(x):.1f}" == "0.0" else f"{x:+.1f}"
def sg3(x): return "0.000" if f"{abs(x):.3f}" == "0.000" else f"{x:+.3f}"
def i0(x):  return f"{int(round(x))}"


def pval_draws(p, ndraw=500):
    """A Monte-Carlo p-value; zero means none of ndraw draws, i.e. p < 1/ndraw."""
    return f"< {1/ndraw:.3f}" if p == 0 else f"= {p:.3f}"


def sci(p):
    e = int(np.floor(np.log10(p)))
    return f"{p / 10**e:.1f}\\times10^{{{e}}}"



# ============================================================== revision 1
def pct1(x):
    return f"{100 * x:.1f}"


def revision(m):
    """Numbers for the analyses added in answer to referee report 1:
    null calibration, depth uncertainties, Carina inference, border
    correction and held-out validation. Returns the claims the new text makes."""
    N = load("results_nullcal.json")
    Dp = load("results_depth.json")
    Ci = load("results_carina_inference.json")
    Wn = load("results_window.json")
    Ho = load("results_heldout.json")

    # ------------------------------------------------ A. the reference estimate
    th = N["theory"]
    cfg_names = {"2D n=8000 kbg=400": "2D benchmark", "2D n=2790 kbg=800": "Carina",
                 "3D n=5512 kbg=2500": "Orion", "3D n=13103 kbg=4000": "Sco-Cen"}
    ratios, objr = [], []
    for tag, t in th.items():
        for k, r in t["per_k"].items():
            for a, cnt, v in zip((1e-2, 1e-3, 1e-4), r["counts"][1:4], r["measured"][1:4]):
                if cnt >= 20:
                    ratios.append(v)
        objr += t["per_object"][1:4]
    m["NcTailLo"] = f2(min(ratios)); m["NcTailHi"] = f2(max(ratios))
    m["NcObjLo"] = f2(min(objr)); m["NcObjHi"] = f2(max(objr))
    k32 = [t["per_k"]["32"] for t in th.values()]
    m["NcSdEpsLo"] = f3(min(r["sd_eps"] for r in k32)); m["NcSdEpsHi"] = f3(max(r["sd_eps"] for r in k32))
    kb = {tag: int(tag.split("kbg=")[1]) for tag in th}
    neff = [t["per_k"]["32"]["n_eff"] / kb[tag] for tag, t in th.items()]
    m["NcNeffLo"] = f2(min(neff)); m["NcNeffHi"] = f2(max(neff))
    m["NcCorrLo"] = f2(min(r["corr"] for r in k32)); m["NcCorrHi"] = f2(max(r["corr"] for r in k32))
    m["NcPredMax"] = f2(max(r["predicted"][3] for r in k32))
    m["NcObjects"] = f"{min(t['n_objects'] for t in th.values()) // 100_000}\\times10^{{5}}"

    # ------------------------------------------------ B+C. bounded nulls
    su = N["suite"]
    bp, bw = su["box_pooled_plain"], su["box_pooled_window"]
    m["NcBoxFields"] = i0(bp["n_fields"])
    for tag_, d_ in (("Plain", bp), ("Win", bw)):
        m[f"NcBox{tag_}One"] = pct1(d_["fwer"]["0.01"]); m[f"NcBox{tag_}Five"] = pct1(d_["fwer"]["0.05"])
        m[f"NcBox{tag_}Twenty"] = pct1(d_["fwer"]["0.2"])
    tags = [t for t in su if not t.startswith("box_pooled")]
    m["NcSuiteFields"] = i0(sum(g["plain"]["n_fields"] for t in tags for g in su[t].values()))
    fo = su["3D n=5512 kbg=2500"]["footprint 20%"]
    m["NcFpFields"] = i0(fo["plain"]["n_fields"]); m["NcFpPlainAny"] = i0(fo["plain"]["fields_any_q01"])
    m["NcFpPlainMax"] = i0(fo["plain"]["det_max"]); m["NcFpWinAny"] = i0(fo["window"]["fields_any_q01"])
    ro = su["3D n=5512 kbg=2500"]["ramp 10x"]["window"]
    m["NcRampWinAny"] = i0(ro["fields_any_q01"]); m["NcRampWinFields"] = i0(ro["n_fields"])
    m["NcRampWinFive"] = pct1(ro["fwer"]["0.05"])
    st = su["2D n=8000 kbg=400"]["step 3x"]["plain"]
    m["NcStepOffset"] = f1(st["step_offset"]["median"]) if "step_offset" in st else "--"
    # window-suite totals for the geometries that are edges rather than density
    edge = [(t, g) for t in tags for g in su[t] if g in ("box", "holes", "footprint 50%", "footprint 20%")
            or g.startswith("cone")]
    m["NcEdgeFields"] = i0(sum(su[t][g]["window"]["n_fields"] for t, g in edge))
    m["NcEdgeWinAny"] = i0(sum(su[t][g]["window"]["fields_any_q01"] for t, g in edge))
    m["NcEdgePlainAny"] = i0(sum(su[t][g]["plain"]["fields_any_q01"] for t, g in edge))
    rows = []
    short = {"2D n=8000 kbg=400": "2D, $n=8000$, $k_{\\rm bg}=400$", "2D n=2790 kbg=800": "Carina-like",
             "3D n=5512 kbg=2500": "Orion-like", "3D n=13103 kbg=4000": "Sco-Cen-like"}
    for t in tags:
        rows.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{short[t]}}}}} \\\\")
        for g, v in su[t].items():
            p_, w_ = v["plain"], v["window"]
            rows.append(f"\\quad {g.replace('%', '\\%')} & {p_['n_fields']} & {p_['fields_any_q01']} & "
                        f"{pct1(p_['fwer']['0.05'])} & {w_['fields_any_q01']} & {pct1(w_['fwer']['0.05'])} \\\\")
    m["TableNullSuite"] = "\n".join(rows)

    # ------------------------------------------------ depth
    L = Dp["los"]
    for reg, t in (("Sco-Cen", "Sco"), ("Orion", "Ori")):
        v = L[reg]
        m[f"{t}LosObs"] = f3(v["observed"]); m[f"{t}LosCtrl"] = f3(v["control"])
        m[f"{t}LosEx"] = sg3(v["excess"])
        m[f"{t}LosLo"] = sg3(v["excess_ci95"][0]); m[f"{t}LosHi"] = sg3(v["excess_ci95"][1])
        m[f"{t}LosSimex"] = sg3(v["simex"]["quadratic"]); m[f"{t}LosSimexSd"] = f3(v["simex"]["quad_sd"])
        m[f"{t}LosBlocks"] = i0(v["n_blocks"])
        sy = Dp["los_sys"][reg]
        m[f"{t}LosSysLo"] = sg3(sy["min"]); m[f"{t}LosSysHi"] = sg3(sy["max"])
    mk = Dp["mocks"]
    nonlayer = [v for reg in mk for k, v in mk[reg].items() if k != "overlapping layers"]
    m["MockShiftMax"] = f3(max(abs(v["error_shift"]) for v in nonlayer))
    m["MockSeeds"] = i0(min(v["seeds"] for reg in mk for v in mk[reg].values()))
    m["MockLayerSco"] = sg3(mk["Sco-Cen"]["overlapping layers"]["true"])
    m["MockLayerOri"] = sg3(mk["Orion"]["overlapping layers"]["true"])
    m["MockRadialOri"] = sg3(mk["Orion"]["radial filaments"]["true"])
    m["MockTransOri"] = sg3(mk["Orion"]["transverse filaments"]["true"])
    m["MockSphereOri"] = sg3(mk["Orion"]["spherical clusters"]["true"])
    m["MockSphereOriErr"] = sg3(mk["Orion"]["spherical clusters"]["observed"])
    rows = []
    for reg in ("Sco-Cen", "Orion"):
        for k, v in mk[reg].items():
            rows.append(f"{reg} & {k} & ${v['true']:+.3f}\\pm{v['true_se']:.3f}$ & "
                        f"${v['observed']:+.3f}\\pm{v['observed_se']:.3f}$ & "
                        f"${v['simex_quad']:+.3f}\\pm{v['simex_quad_se']:.3f}$ \\\\")
    m["TableMocks"] = "\n".join(rows)

    dep = Dp["depths"]
    m["ScoGroupsRes"] = i0(sum(r["resolved"] for r in dep["Sco-Cen"]))
    m["ScoGroupsDepth"] = i0(len(dep["Sco-Cen"]))
    m["OriGroupsRes"] = i0(sum(r["resolved"] for r in dep["Orion"]))
    m["OriNGroups"] = i0(len(dep["Orion"]))
    unres = [r["name"].split("/")[-1] for r in sorted(dep["Sco-Cen"], key=lambda r: -r["n"]) if not r["resolved"]]
    m["ScoUnresolved"] = ", ".join(unres[:-1]) + " and " + unres[-1] if len(unres) > 1 else "".join(unres)
    sco = {r["name"]: r for r in dep["Sco-Cen"]}
    for nm, t in (("LCC/sigma Cen", "SigmaCen"), ("UCL/phi Lup", "PhiLup")):
        r = sco[nm]
        m[f"Sco{t}Obs"] = f1(r["depth_obs"]); m[f"Sco{t}SdMed"] = f1(r["sigma_d_med"])
        m[f"Sco{t}SdRms"] = f1(r["sigma_d_rms"]); m[f"Sco{t}Int"] = f1(r["depth_int"])
    ori = {r["name"]: r for r in dep["Orion"]}
    for nm, t in (("ONC", "ONC"), ("25 Ori/OB1a", "TwentyFive"), (r"$\lambda$ Ori", "Lambda"),
                  (r"$\sigma$ Ori", "Sigma"), ("Monoceros", "Mon")):
        r = ori[nm]
        m[f"Ori{t}N"] = i0(r["n"]); m[f"Ori{t}Obs"] = f1(r["depth_obs"])
        m[f"Ori{t}Sd"] = f1(r["sigma_d_rms"]); m[f"Ori{t}SdMed"] = f1(r["sigma_d_med"])
        m[f"Ori{t}Int"] = f1(r["depth_int"]); m[f"Ori{t}Publ"] = f1(r["depth_int_published"])
        m[f"Ori{t}Lo"] = f1(r["ci95"][0]); m[f"Ori{t}Hi"] = f1(r["ci95"][1])
        m[f"Ori{t}Simex"] = f1(r["depth_int_simex"]); m[f"Ori{t}Pzero"] = f2(r["p_var_le0"])
    po = Dp["posterior"]["Orion"]
    m["OriEDSDmax"] = f2(100 * po["max_abs_rel"]); m["OriEDSDdepth"] = f2(po["depth_change_max"])
    sy = Dp["systematics"]
    m["SysGlobal"] = i0(sy["global_uas"]); m["SysMag"] = i0(sy["mag_uas"]); m["SysField"] = i0(sy["field_uas"])
    m["SysThetaLo"] = f1(min(sy["theta_deg"])); m["SysThetaHi"] = f1(max(sy["theta_deg"]))

    # ------------------------------------------------ Carina inference
    ind, lod = Ci["methods"]["INDICATE (published)"], Ci["methods"]["LODESTAR k_bg=800"]
    for t, v in (("Ind", ind), ("Lod", lod)):
        m[f"Car{t}MatchedLo"] = sg1(v["matched_ci95"][0]); m[f"Car{t}MatchedHi"] = sg1(v["matched_ci95"][1])
        m[f"Car{t}AME"] = sg1(v["ame"]); m[f"Car{t}AMELo"] = sg1(v["ame_ci95"][0])
        m[f"Car{t}AMEHi"] = sg1(v["ame_ci95"][1])
        m[f"Car{t}RawLo"] = sg1(v["raw_ci95"][0]); m[f"Car{t}RawHi"] = sg1(v["raw_ci95"][1])
        cnt = [x for k, x in v["sensitivity"].items() if "count" in k]
        wid = [x for k, x in v["sensitivity"].items() if "width" in k]
        m[f"Car{t}SensCountLo"] = sg1(min(cnt)); m[f"Car{t}SensCountHi"] = sg1(max(cnt))
        m[f"Car{t}SensWidthLo"] = sg1(min(wid)); m[f"Car{t}SensWidthHi"] = sg1(max(wid))
    m["CarBlocks"] = i0(Ci["n_blocks"]); m["CarBlockPc"] = i0(Ci["block_pc"])
    lk = {k: v for k, v in Ci["methods"].items() if k.startswith("LODESTAR")}
    m["CarLodAMEHiMax"] = sg1(max(v["ame_ci95"][1] for v in lk.values()))

    # ------------------------------------------------ border correction on the real regions
    def wrow(label, a, b, fmt=f1, unit=""):
        return f"{label} & {fmt(a)}{unit} & {fmt(b)}{unit} \\\\"
    c0, c1 = Wn["carina"]["plain"], Wn["carina"]["window"]
    s0, s1 = Wn["scocen"]["plain"], Wn["scocen"]["window"]
    o0, o1 = Wn["orion"]["plain"], Wn["orion"]["window"]
    rows = [wrow("Carina detected", c0["detected"], c1["detected"], unit="\\%"),
            wrow("Carina NW$-$SE, raw", c0["raw"], c1["raw"], sg1),
            wrow("Carina NW$-$SE, matched", c0["matched"], c1["matched"], sg1),
            wrow("Carina sub-cluster P detected", c0["P"], c1["P"], unit="\\%"),
            wrow("Carina sub-cluster S detected", c0["S"], c1["S"], unit="\\%"),
            wrow("Carina OB / non-OB odds ratio", c0["odds"], c1["odds"], f2),
            wrow("Sco-Cen detected", s0["detected"], s1["detected"], unit="\\%"),
            wrow("Sco-Cen groups $>50\\%$ detected", s0["groups_over_50"], s1["groups_over_50"], i0),
            wrow("Sco-Cen found only with depth", s0["only3d"], s1["only3d"], i0),
            wrow("Orion detected", o0["detected"], o1["detected"], unit="\\%"),
            wrow("Orion found only with depth", o0["only3d"], o1["only3d"], i0),
            wrow("Orion groups recovered", o0["n_groups"], o1["n_groups"], i0)]
    for g in ("ONC", "25 Ori/OB1a", r"$\lambda$ Ori", r"$\sigma$ Ori"):
        if g in o0["groups"] and g in o1["groups"]:
            rows.append(wrow(f"{g} intrinsic depth (pc)", o0["groups"][g]["intrinsic"],
                             o1["groups"][g]["intrinsic"]))
    m["TableWindowRows"] = "\n".join(rows)
    m["WinOriValid"] = i0(100 * o1["valid"]); m["WinCarValid"] = i0(100 * c1["valid"])
    m["WinCarMatched"] = sg1(c1["matched"]); m["WinOriDet"] = f1(o1["detected"])

    # ------------------------------------------------ held-out validation
    su_ = Ho["summary"]
    show = ["LODESTAR", "LODESTAR (border)", "INDICATE", "INDICATE (tuned)", "HDBSCAN (40,10)",
            "HDBSCAN (tuned)", "S2D2 (forced)", "naive k-NN (x2)", "global (5sig)"]
    rows = []
    for mt in show:
        cells = []
        for D in (2, 3):
            for bg in ("uniform", "ramp", "patchy"):
                cells.append(f1(100 * su_[f"{D}D {bg}"][mt]["f1"]))
        rows.append(f"{mt.replace('(5sig)', '').replace('(x2)', '').strip()} & " + " & ".join(cells) + " \\\\")
    m["TableHeldoutRows"] = "\n".join(rows)
    m["HoIndMultTwo"] = f1(Ho["tuned"]["indicate_mult"]["2"]); m["HoIndMultThree"] = f1(Ho["tuned"]["indicate_mult"]["3"])
    m["HoHdbTwo"] = ", ".join(str(x) for x in Ho["tuned"]["hdbscan"]["2"])
    m["HoHdbThree"] = ", ".join(str(x) for x in Ho["tuned"]["hdbscan"]["3"])
    m["HoFieldsTwo"] = i0(sum(1 for r in Ho["fields"] if r["D"] == 2))
    m["HoFieldsThree"] = i0(sum(1 for r in Ho["fields"] if r["D"] == 3))
    m["HoClusters"] = i0(len(Ho["clusters"]))
    for D in (2, 3):
        a = su_[f"{D}D all"]
        for mt, t in (("LODESTAR", "Lod"), ("LODESTAR (border)", "LodB"), ("INDICATE (tuned)", "IndT"),
                      ("INDICATE", "Ind"), ("HDBSCAN (tuned)", "HdbT")):
            m[f"Ho{t}{'Two' if D == 2 else 'Three'}"] = f1(100 * a[mt]["f1"])
            m[f"Ho{t}{'Two' if D == 2 else 'Three'}Pur"] = f1(100 * a[mt]["purity"])
    cur = Ho["curves_contrast"]
    for D in (2, 3):
        for mt, t in (("LODESTAR", "Lod"), ("INDICATE", "Ind"), ("INDICATE (tuned)", "IndT"),
                      ("HDBSCAN (tuned)", "HdbT")):
            for c, cw in (("3", "Three"), ("10", "Ten")):
                m[f"HoC{cw}{t}{'Two' if D == 2 else 'Three'}"] = f1(100 * cur[f"{D}D {mt}"][c])
    for D in (2, 3):
        a = su_[f"{D}D all"]
        m[f"HoHdbT{'Two' if D == 2 else 'Three'}Compl"] = f1(100 * a["HDBSCAN (tuned)"]["completeness"])

    claims = {
        "periodic tails within 0.5-1.5 of nominal": 0.5 < min(ratios) and max(ratios) < 1.5,
        "border correction brings pooled box FWER to nominal at q=0.05": bw["fwer"]["0.05"] <= 0.06,
        "without it, pooled box FWER exceeds nominal at q=0.05": bp["fwer"]["0.05"] > 0.06,
        "border correction removes every edge-geometry discovery at q=0.01 but at most 2":
            sum(su[t][g]["window"]["fields_any_q01"] for t, g in edge) <= 2,
        "the Orion 20% footprint gives discoveries in most fields without the window":
            fo["plain"]["fields_any_q01"] >= 0.5 * fo["plain"]["n_fields"],
        "Sco-Cen LOS excess 95% CI includes zero": L["Sco-Cen"]["excess_ci95"][1] > 0 > L["Sco-Cen"]["excess_ci95"][0],
        "Orion LOS excess 95% CI includes zero": L["Orion"]["excess_ci95"][1] > 0 > L["Orion"]["excess_ci95"][0],
        "no mock without superposed layers has a positive excess, with or without errors":
            all(v["true"] < 0 and v["observed"] < 0 for v in nonlayer),
        "the errors shift the mock excess by less than 0.05 outside layered mocks":
            max(abs(v["error_shift"]) for v in nonlayer) < 0.05,
        "SIMEX misses the error-free excess somewhere in the Orion mocks (the text says so)":
            max(abs(v["simex_quad"] - v["true"]) for v in mk["Orion"].values()) > 0.03,
        "layered mocks give a positive error-free excess in Sco-Cen": mk["Sco-Cen"]["overlapping layers"]["true"] > 0,
        "sigma Ori is not resolved": not ori[r"$\sigma$ Ori"]["resolved"],
        "Monoceros is not resolved": not ori["Monoceros"]["resolved"],
        "ONC and 25 Ori are resolved": ori["ONC"]["resolved"] and ori["25 Ori/OB1a"]["resolved"],
        "held-out: LODESTAR within 1 point of the best non-LODESTAR F1 in 2D":
            su_["2D all"]["LODESTAR"]["f1"] >= max(v["f1"] for k, v in su_["2D all"].items()
                                                    if not k.startswith("LODESTAR")) - 0.01,
        "held-out: LODESTAR has the highest F1 in 3D":
            su_["3D all"]["LODESTAR"]["f1"] > max(v["f1"] for k, v in su_["3D all"].items()
                                                   if not k.startswith("LODESTAR")),
        "held-out: tuning INDICATE did not help on unseen fields":
            su_["2D all"]["INDICATE (tuned)"]["f1"] <= su_["2D all"]["INDICATE"]["f1"],
        "most Sco-Cen groups are resolved": sum(r["resolved"] for r in dep["Sco-Cen"]) >= 0.8 * len(dep["Sco-Cen"]),
        "INDICATE's matched Carina gap is below 10 points at 97.5%": ind["matched_ci95"][1] < 10,
        "LODESTAR's matched gap is negative at 97.5% at k_bg=800": lod["matched_ci95"][1] < 0,
        "border correction leaves the Carina matched gap negative": c1["matched"] < 0,
        "border correction changes Orion's detected fraction by < 3 points": abs(o1["detected"] - o0["detected"]) < 3,
        "border correction leaves Sco-Cen's groups >50% unchanged": s0["groups_over_50"] == s1["groups_over_50"],
    }
    return claims

# ============================================================== Gaia DR4
PENDING = r"\DRpending"
ORI_NAMES = {"ONC": "ONC", "TwentyFive": "25 Ori/OB1a", "Lambda": r"$\lambda$ Ori",
             "Sigma": r"$\sigma$ Ori", "Mon": "Monoceros"}


def dr4(m):
    """Numbers for the DR3-against-DR4 comparison (scripts/dr4_compare.py).

    A region not yet in results_dr4.json gets the macro \\DRpending in every
    slot, so the manuscript builds and the gap is visible; its claims are
    not checked until the numbers exist."""
    path = DATA / "results_dr4.json"
    R = json.loads(path.read_text()) if path.exists() else {}
    claims = {}
    from lodestar.dr4 import DR4_PARALLAX_GAIN, DR4_PM_GAIN
    m["DRModelPlxGain"] = f2(DR4_PARALLAX_GAIN)
    m["DRModelPmGain"] = f2(DR4_PM_GAIN)

    def region(tag, r, keys):
        """Detection, LOS and depth macros for one region, both releases."""
        if r is None:
            for k in keys:
                m[f"DR{tag}{k}"] = PENDING
            return
        for rel, suf in (("DR3", "Three"), ("DR4", "Four")):
            d = r[f"{rel} common" if f"{rel} common" in r else rel]   # identical stars
            m[f"DR{tag}N"] = i0(d["n"])
            m[f"DR{tag}Sd{suf}"] = f2(d["sigma_d_median"])
            m[f"DR{tag}Det{suf}"] = i0(d["detected_3d"])
            m[f"DR{tag}DetPct{suf}"] = pct1(d["frac_3d"])
            m[f"DR{tag}OnlyThree{suf}"] = i0(d["only_3d"])
            m[f"DR{tag}Stable{suf}"] = i0(d["stable_09"])
            m[f"DR{tag}Unstable{suf}"] = i0(d["unstable_05"])
            m[f"DR{tag}LamCI{suf}"] = f2(d["lam_ci68_width"])
            lo = r["los"][rel]
            m[f"DR{tag}LosEx{suf}"] = sg3(lo["excess"])
            m[f"DR{tag}LosLo{suf}"] = sg3(lo["excess_ci95"][0])
            m[f"DR{tag}LosHi{suf}"] = sg3(lo["excess_ci95"][1])
            m[f"DR{tag}Res{suf}"] = i0(r["resolved"][rel][0])
        m[f"DR{tag}NGroups"] = i0(r["resolved"]["DR3"][1])
        ca = r["common_agreement"]
        m[f"DR{tag}Agree"] = pct1(ca["agreement"])
        m[f"DR{tag}OnlyDRThree"] = i0(ca["dr3_only"])
        m[f"DR{tag}OnlyDRFour"] = i0(ca["dr4_only"])
        m[f"DR{tag}PlxGain"] = f2(r["precision"]["plx_gain"])
        return r

    sc_keys = ["N", "SdThree", "SdFour", "DetThree", "DetFour", "DetPctThree", "DetPctFour",
               "OnlyThreeThree", "OnlyThreeFour", "StableThree", "StableFour", "UnstableThree",
               "UnstableFour", "LamCIThree", "LamCIFour", "LosExThree", "LosExFour", "LosLoThree",
               "LosLoFour", "LosHiThree", "LosHiFour", "ResThree", "ResFour", "NGroups", "Agree",
               "OnlyDRThree", "OnlyDRFour", "PlxGain", "Linked", "Moved", "MovedPct",
               "GroupsOverThree", "GroupsOverFour", "NewlyResolved", "SigmaCenThree", "SigmaCenFour"]
    sc = region("Sco", R.get("scocen"), sc_keys)
    if sc is not None:
        sa = sc["sample"]
        m["DRScoLinked"] = i0(sc["n"])
        m["DRScoMoved"] = i0(sa["n_moved_5sigma"])
        m["DRScoMovedPct"] = pct1(sa["n_moved_5sigma"] / sa["n_quality"])
        m["DRScoGroupsOverThree"] = i0(sc["groups_over_half"]["DR3"])
        m["DRScoGroupsOverFour"] = i0(sc["groups_over_half"]["DR4"])
        d3 = {x["name"]: x for x in sc["depths"]["DR3"]}
        d4 = {x["name"]: x for x in sc["depths"]["DR4"]}
        new = [k.split("/", 1)[1] for k in d3 if d4[k]["resolved"] and not d3[k]["resolved"]]
        lost = [k for k in d3 if d3[k]["resolved"] and not d4[k]["resolved"]]
        tex = {"mu Sco": r"$\mu$~Sco", "CrA-Main": "CrA-Main", "Chamaeleon-2": "Chamaeleon-2"}
        names = [tex.get(n, n) for n in new]
        m["DRScoNewlyResolved"] = (", ".join(names[:-1]) + " and " + names[-1]) if len(names) > 1 else "".join(names)
        m["DRScoSigmaCenThree"] = f1(d3["LCC/sigma Cen"]["depth_int"])
        m["DRScoSigmaCenFour"] = f1(d4["LCC/sigma Cen"]["depth_int"])
        diffs = [abs(d4[k]["depth_int"] - d3[k]["depth_int"]) /
                 np.hypot(*(0.25 * (x[k]["ci95"][1] - x[k]["ci95"][0]) for x in (d3, d4)))
                 for k in d3 if d3[k]["resolved"] and d4[k]["resolved"]]
        claims.update({
            "DR4 Sco-Cen: no group resolved at DR3 is lost at DR4": not lost,
            "DR4 Sco-Cen: detections change by under 1% of the sample":
                abs(sc["DR4"]["detected_3d"] - sc["DR3"]["detected_3d"]) < 0.01 * sc["DR3"]["n"],
            "DR4 Sco-Cen: unstable detections fall": sc["DR4"]["unstable_05"] < sc["DR3"]["unstable_05"],
            "DR4 Sco-Cen: LOS excess unchanged within its interval":
                sc["los"]["DR3"]["excess_ci95"][0] < sc["los"]["DR4"]["excess"] < sc["los"]["DR3"]["excess_ci95"][1],
            "DR4 Sco-Cen: resolved depths agree between releases (median < 1 sigma)":
                float(np.median(diffs)) < 1.0,
            "DR4 Sco-Cen: under 2% of stars moved by > 5 sigma": sa["n_moved_5sigma"] < 0.02 * sa["n_quality"],
            "DR4 Sco-Cen: the >50% group count differs by at most one group, near 50% (within 10 points in both releases)":
                sum((v["dr3"] > 0.5) != (v["dr4"] > 0.5) for v in sc["recovery"].values()) <= 1
                and all(abs(v["dr3"] - 0.5) < 0.10 and abs(v["dr4"] - 0.5) < 0.10
                        for v in sc["recovery"].values() if (v["dr3"] > 0.5) != (v["dr4"] > 0.5)),
            "DR4 Sco-Cen: newly resolved groups had DR3 intervals reaching zero":
                all(d3[k]["ci95"][0] == 0.0 for k in d3 if d4[k]["resolved"] and not d3[k]["resolved"]),
        })
        m["DRScoLinkedOf"] = "13\\,103"

    ori_keys = ["N", "SdThree", "SdFour", "DetThree", "DetFour", "DetPctThree", "DetPctFour",
                "OnlyThreeThree", "OnlyThreeFour", "StableThree", "StableFour", "UnstableThree",
                "UnstableFour", "LamCIThree", "LamCIFour", "LosExThree", "LosExFour", "LosLoThree",
                "LosLoFour", "LosHiThree", "LosHiFour", "ResThree", "ResFour", "NGroups", "Agree",
                "OnlyDRThree", "OnlyDRFour", "PlxGain", "PmGain", "Moved", "ResZp", "BiasMed",
                "BiasSpread", "NSelThree", "NSelFour"] + \
               [f"{g}{q}{s}" for g in ORI_NAMES for q in ("Int", "Hi") for s in ("Three", "Four", "Zp")]
    ori = region("Ori", R.get("orion"), ori_keys)
    if ori is not None:
        m["DROriPmGain"] = f2(ori["precision"]["pm_gain"])
        m["DROriMoved"] = i0(ori["n_moved_5sigma"])
        m["DROriResZp"] = i0(ori["resolved"]["DR4zp"][0])
        m["DROriBiasMed"] = f1(1000 * ori["tentative_parallax_bias_median_mas"])
        m["DROriBiasSpread"] = f1(1000 * ori["tentative_parallax_bias_spread_mas"])
        m["DROriNSelThree"] = i0(ori["n_sel_dr3"])
        m["DROriNSelFour"] = i0(ori["n_sel_dr4"])
        for rel, suf in (("DR3", "Three"), ("DR4", "Four"), ("DR4zp", "Zp")):
            by = {}                                  # the largest group of each name
            for x in sorted(ori["depths"][rel], key=lambda x: x["n"]):
                by[x["name"]] = x
            for g, nm in ORI_NAMES.items():
                x = by.get(nm)
                m[f"DROri{g}Int{suf}"] = f1(x["depth_int"]) if x else "--"
                m[f"DROri{g}Hi{suf}"] = f1(x["ci95"][1]) if x else "--"
        m["DROriDplx"] = f1(1000 * ori["precision"]["dplx_median_mas"])
        d3 = {}; d4 = {}; dz = {}
        for rel, D in (("DR3", d3), ("DR4", d4), ("DR4zp", dz)):
            for x in sorted(ori["depths"][rel], key=lambda x: x["n"]):
                D[x["name"]] = x
        for rel, suf, D in (("DR3", "Three", d3), ("DR4", "Four", d4)):
            m[f"DROriONCObs{suf}"] = f1(D["ONC"]["depth_obs"])
            m[f"DROriONCSdRms{suf}"] = f1(D["ONC"]["sigma_d_rms"])
            m[f"DROriONCLo{suf}"] = f1(D["ONC"]["ci95"][0])
        m["DROriLambdaN"] = i0(d3[r"$\lambda$ Ori"]["n"])
        m["DROriLambdaFragN"] = i0(min(x["n"] for x in ori["depths"]["DR3"] if x["name"] == r"$\lambda$ Ori"))
        lost = [k for k in d3 if d3[k]["resolved"] and not d4[k]["resolved"]]
        claims.update({
            "DR4 Orion: no group resolved at DR3 is lost at DR4": not lost,
            "DR4 Orion: more groups are resolved at DR4 than at DR3":
                ori["resolved"]["DR4"][0] > ori["resolved"]["DR3"][0],
            "DR4 Orion: the ONC DR4 depth lies above the DR3 95% interval (the text says so)":
                d4["ONC"]["depth_int"] > d3["ONC"]["ci95"][1],
            "DR4 Orion: the 25 Ori DR4 depth lies above the DR3 95% interval (the text says so)":
                d4["25 Ori/OB1a"]["depth_int"] > d3["25 Ori/OB1a"]["ci95"][1],
            "DR4 Orion: lambda Ori, sigma Ori and Monoceros are resolved at DR4 (the text says so)":
                all(d4[k]["resolved"] for k in (r"$\lambda$ Ori", r"$\sigma$ Ori", "Monoceros")),
            "DR4 Orion: ONC and 25 Ori are the deepest groups in both releases":
                all(min(D["ONC"]["depth_int"], D["25 Ori/OB1a"]["depth_int"]) >
                    max(D[k]["depth_int"] for k in (r"$\lambda$ Ori", r"$\sigma$ Ori", "Monoceros"))
                    for D in (d3, d4)),
            "DR4 Orion: with the tentative bias subtracted the ONC is still above the DR3 interval":
                dz["ONC"]["depth_int"] > d3["ONC"]["ci95"][1],
            "DR4 Orion: the ONC observed spread does not fall from DR3 to DR4":
                d4["ONC"]["depth_obs"] >= d3["ONC"]["depth_obs"],
            "DR4 Orion: subtracting the tentative bias leaves the resolved count unchanged":
                ori["resolved"]["DR4zp"][0] == ori["resolved"]["DR4"][0],
            "DR4 Orion: LOS excess 95% CI includes zero in both releases":
                all(ori["los"][r]["excess_ci95"][0] < 0 < ori["los"][r]["excess_ci95"][1] for r in ("DR3", "DR4")),
            "DR4 Orion: DR4 parallaxes are smaller than DR3 by 30-60 uas (median)":
                -0.060 < ori["precision"]["dplx_median_mas"] < -0.030,
            "DR4 Orion: detected fraction changes by under 3 points":
                abs(ori["DR4 common"]["frac_3d"] - ori["DR3 common"]["frac_3d"]) < 0.03,
            "DR4 Orion: unstable detections fall":
                ori["DR4 common"]["unstable_05"] < ori["DR3 common"]["unstable_05"],
            "DR4 Orion: measured parallax gain within 15% of the ESA model":
                abs(ori["precision"]["plx_gain"] / ori["precision"]["model_plx_gain"] - 1) < 0.15,
        })
    return claims



# ============================================================== Sco-Cen core splitting
TEX_GROUP = {"LCC/sigma Cen": r"$\sigma$~Cen", "UCL/nu Cen": r"$\nu$~Cen", "UCL/phi Lup": r"$\phi$~Lup",
             "US/Antares": "Antares", "US/beta Sco": r"$\beta$~Sco", "US/delta Sco": r"$\delta$~Sco",
             "US/sigma Sco": r"$\sigma$~Sco", "LCC/Acrux": "Acrux", "CrA/CrA-North": "CrA-North",
             "Cham/Chamaeleon-1": "Chamaeleon-1"}


def _and(names):
    names = [TEX_GROUP.get(n, n) for n in names]
    return ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else "".join(names)


def core_split(m):
    """Numbers for the core-splitting test (scripts/core_split_test.py)."""
    path = DATA / "results_core_split.json"
    if not path.exists():
        for k in ("CSMocks", "CSTested", "CSSigThree", "CSSigFour", "CSBoth", "CSNewFour",
                  "CSNotSig", "CSPmin", "CSNBoth", "CSSmoothLo", "CSSmoothHi"):
            m[k] = PENDING
        return {}
    C = json.loads(path.read_text())
    R, T = C["results"], C["tested"]
    sig = {r: [g for g in T if R[r][g]["significant"]] for r in ("DR3", "DR4")}
    both = [g for g in T if g in sig["DR3"] and g in sig["DR4"]]
    new4 = [g for g in sig["DR4"] if g not in sig["DR3"]]
    split_any = [g for g in T if any(R[r][g]["T_obs"] > 0 for r in R)]
    notsig = [g for g in split_any if g not in sig["DR3"] and g not in sig["DR4"]]
    m["CSMocks"] = i0(C["n_mocks"]); m["CSTested"] = i0(len(T))
    m["CSSigThree"] = i0(len(sig["DR3"])); m["CSSigFour"] = i0(len(sig["DR4"]))
    m["CSBoth"] = _and(both); m["CSNBoth"] = i0(len(both))
    m["CSNewFour"] = _and(new4); m["CSNotSig"] = _and(notsig)
    m["CSPmin"] = f2(1 / (1 + C["n_mocks"]))
    pmin = 1 / (1 + C["n_mocks"]) + 1e-9
    smooth = [R[r][g]["gauss"]["frac_split"] for g in ("US/delta Sco", "US/sigma Sco", "LCC/Acrux") for r in R]
    m["CSSmoothLo"] = i0(100 * min(smooth)); m["CSSmoothHi"] = i0(100 * max(smooth))
    return {
        "core split: no split significant at DR3 loses significance at DR4": set(sig["DR3"]) <= set(sig["DR4"]),
        "core split: the splits significant in both releases sit at the p floor under both nulls":
            all(R[r][g][k]["p"] <= pmin for g in both for r in R for k in C["nulls"]),
        "core split: the groups called smooth are not significant in either release":
            all(not R[r][g]["significant"] for g in notsig for r in R),
        "core split: the Gaussian null splits delta Sco, sigma Sco and Acrux in over a quarter of realizations":
            min(smooth) > 0.25,
        "core split: Chamaeleon-1 at DR4 passes the Gaussian null but not the uniform one (the text says so)":
            R["DR4"]["Cham/Chamaeleon-1"]["gauss"]["q_bh"] < 0.05 <= R["DR4"]["Cham/Chamaeleon-1"]["tophat"]["q_bh"],
        "core split: CrA-North splits only at DR3 (the text says so)":
            R["DR3"]["CrA/CrA-North"]["T_obs"] > 0 == R["DR4"]["CrA/CrA-North"]["T_obs"],
        "core split: delta Sco's tophat null splits in every realization (the text says so)":
            R["DR3"]["US/delta Sco"]["tophat"]["frac_split"] == 1.0,
    }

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
    claims.update(revision(m))
    claims.update(dr4(m))
    claims.update(core_split(m))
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

    m["NClaims"] = i0(len(claims))        # quoted in the paper's acknowledgements

    # ---------------------------------------------------------- write
    out = ["% Generated by scripts/paper_numbers.py -- do not edit by hand.",
           "% Re-run the pipeline, then this script, to update the manuscript."]
    for k, v in sorted(m.items()):
        out.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    text = "\n".join(out) + "\n"
    (DATA / "numbers_lodestar.tex").write_text(text)
    print(f"wrote {DATA / 'numbers_lodestar.tex'} ({len(m)} macros); cross-checks passed; "
          f"{len(claims)} claims in the text hold")
    paper = Path(os.environ.get("LODESTAR_PAPER", ROOT.parent / "lodestar-paper"))
    if paper.is_dir():
        (paper / "numbers.tex").write_text(text)
        print(f"   copied to {paper / 'numbers.tex'}")


if __name__ == "__main__":
    main()
