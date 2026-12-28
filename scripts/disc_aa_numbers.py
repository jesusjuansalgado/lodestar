"""
Numbers for the A&A version of the disk paper that come from the work after the first submission: the age scales,
expansion ages, the disk classes of the census, the regions considered and their age requirement, the positive
controls and the Sco-Cen injection. Writes data/numbers_disc_aa.tex (macros) and data/tab_disc_scales.tex,
data/tab_disc_regions.tex (tables), after checking the claims the text makes. The macros of
scripts/disc_paper_numbers.py are not repeated; a name used there is refused here.

    python scripts/disc_aa_numbers.py

If a manuscript checkout exists (LODESTAR_PAPER, or ../lodestar-paper next to this repository), the three files are
also copied to its disc-aa/ directory (numbers_ext.tex, tab_scales.tex, tab_regions.tex).
"""
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from lodestar.paths import DATA, ROOT

SETS = ("P", "B", "S0")
SET_NAME = {"P": "PARSEC", "B": "BHAC15", "S0": "SPOTS"}
DIAG_NAME = {"bp_rp": r"BP$-$RP", "g_rp": r"G$-$RP", "joint": "joint", "hr": "HR"}


def load(name):
    return json.loads((DATA / name).read_text())


def f1(x): return f"{x:.1f}"
def f2(x): return f"{x:.2f}"
def s1(x): return f"{x:+.1f}"
def pc0(x): return f"{100 * x:.0f}"


def p_str(p):
    return f"{p:.4f}".rstrip("0") if p < 0.01 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def rho(a, b):
    k = sorted(set(a) & set(b))
    if len(k) < 3:
        return None, len(k)
    return float(spearmanr([a[x] for x in k], [b[x] for x in k]).statistic), len(k)


def ages(A, prefix, s, d):
    return {k.split("|", 1)[1]: v[s][d]["age_myr"] for k, v in A.items() if k.startswith(prefix + "|") and v.get(s, {}).get(d)}


def main():
    m, claims = {}, []

    def claim(ok, text):
        claims.append((bool(ok), text))

    # ------------------------------------------------------------------ disk classes of the census
    C = load("results_disc_classes.json")["disc12"]["classes"]
    W = load("results_wise_discs.json")
    m["DcMatched"] = str(load("results_disc_classes.json")["matched"])
    m["DcFlagged"] = str(load("results_disc_classes.json")["disc12"]["flagged_with_class"])
    m["DcFullShare"] = pc0(C["full"]["share_of_flagged"])
    m["DcFullRecall"] = pc0(C["full"]["recall"])
    evk = ("evolved", "transitional", "evolved or transitional")
    ev = sum(C[k]["flagged"] for k in evk) / sum(C[k]["classifiable"] for k in evk)
    m["DcEvTrRecall"] = pc0(ev)
    m["DcDebrisRecall"] = pc0(C["debris/evolved transitional"]["recall"])
    m["DcIII"] = str(C["class III"]["flagged"])
    m["DcIIIn"] = str(C["class III"]["classifiable"])
    m["DcOriWThree"] = str(W["orion"]["classifiable13"])
    claim(C["full"]["share_of_flagged"] > 0.8, "most W1-W2 flags are full disks")

    # ------------------------------------------------------------------ ages: validation and agreement between methods
    A = load("results_subgroup_ages.json")["ages"]
    V = load("results_subgroup_ages.json").get("validation", {})
    import disc_unified_model as um
    import scocen_discs as scd
    rz = {g: v for g, v in scd.group_ages(scd.AGE_COL).items()}
    rzP = {g: v for g, v in scd.group_ages("AgeP-BpRp").items()}
    r, n = rho(ages(A, "scocen", "P", "bp_rp"), rzP)
    m["AvScP"], m["AvScN"] = f2(r), str(n)
    m["AvScB"] = f2(rho(ages(A, "scocen", "B", "bp_rp"), rz)[0])
    kou = {g: 10 ** v for g, v in um.kounkel_ages().items()}
    r, n = rho(ages(A, "orion_kounkel", "P", "bp_rp"), kou)
    m["AvOriP"], m["AvOriN"] = f2(r), str(n)
    agree = {}
    for reg, pre in (("Sco-Cen", "scocen"), ("Orion", "orion_kounkel"), ("Perseus", "perseus"), ("Vela OB2", "vela"),
                     ("Cepheus Far North", "cfn")):
        agree[reg] = {s: rho(ages(A, pre, s, "bp_rp"), ages(A, pre, s, "g_rp")) for s in SETS}
    for reg, tag in (("Sco-Cen", "Sc"), ("Orion", "Ori"), ("Perseus", "Per"), ("Vela OB2", "Vel"), ("Cepheus Far North", "Cfn")):
        for s in ("P", "B", "S0"):
            v = agree[reg][s][0]
            m[f"Am{tag}{s.replace('0', 'z')}"] = f2(v) if v is not None else "--"
    jo = {s: ages(A, "orion_kounkel", s, "joint") for s in SETS}
    hr = {s: ages(A, "orion_kounkel", s, "hr") for s in SETS}
    for s in SETS:
        t = s.replace("0", "z")
        m[f"HrJoint{t}"] = f2(rho(hr[s], jo[s])[0])
        m[f"HrKou{t}"] = f2(rho(hr[s], kou)[0])
        m[f"HrN{t}"] = str(len(hr[s]))
        m[f"JoKou{t}"] = f2(rho(jo[s], kou)[0])
    lo = min(min(rho(hr[s], jo[s])[0], rho(hr[s], kou)[0], rho(jo[s], kou)[0]) for s in ("B", "S0"))
    hi = max(max(rho(hr[s], jo[s])[0], rho(hr[s], kou)[0], rho(jo[s], kou)[0]) for s in ("B", "S0"))
    m["OriAgreeLo"], m["OriAgreeHi"] = f2(min(lo, agree["Orion"]["P"][0], agree["Orion"]["B"][0])), f2(max(hi, agree["Orion"]["S0"][0]))
    from astropy.table import Table as _T
    U = _T.read(DATA / "unified_inputs.ecsv")
    og = sorted(set(np.asarray(U["group"][np.asarray(U["set"]).astype(str) == "Orion-K"]).astype(str)))
    oa = np.array([10 ** um.kounkel_ages()[x] for x in og])
    m["OriAgeMin"], m["OriAgeMax"] = f1(oa.min()), f1(oa.max())
    m["OriAgeSpan"] = f2(np.log10(oa.max() / oa.min()))
    claim(np.log10(oa.max() / oa.min()) < 0.65, "Orion's tested subgroups span less log age than Sco-Cen's")
    claim(max(agree["Orion"][s][0] for s in SETS) < min(agree["Sco-Cen"][s][0] for s in SETS),
          "Orion's colours agree less than Sco-Cen's on every model set")

    # ------------------------------------------------------------------ expansion ages
    E = load("results_subgroup_expansion.json")
    EV = E["validation"]
    cnt = {}
    for k, v in E["subgroups"].items():
        reg = k.split("|", 1)[0]
        c = cnt.setdefault(reg, [0, 0])
        c[1] += 1
        c[0] += bool(v and v["expanding"])
    for reg, tag in (("orion_kounkel", "Ori"), ("scocen", "Sc"), ("taurus", "Ta")):
        m[f"Ea{tag}Exp"], m[f"Ea{tag}N"] = str(cnt[reg][0]), str(cnt[reg][1])
    m["EaScRho"], m["EaScRhoN"] = f2(EV["E1"]["rho"]), str(EV["E1"]["n"])
    m["EaScRhoP"] = r"2\times10^{-5}" if EV["E1"]["p"] < 5e-5 else f"{EV['E1']['p']:.1g}"
    m["EaScRatio"] = f1(EV["E1"]["median_ratio"])
    m["EaOriKou"] = f2(EV["E2"]["orion_vs_kounkel"]["rho"])
    m["EaOriP"] = f2(EV["E2"]["orion_vs_P_bp_rp"]["rho"])
    claim(EV["E1"]["usable"], "expansion ages pass E1")

    # ------------------------------------------------------------------ the tests on every age scale
    R = load("results_disc_age_scales.json")
    scales = [("literature", "literature", R["literature"])]
    for s in SETS:
        for d in ("bp_rp", "g_rp"):
            scales.append((f"{SET_NAME[s]} {DIAG_NAME[d]}", f"{s} {d}", R[f"{s} {d}"]))
        scales.append((f"{SET_NAME[s]} joint", f"{s} joint", R["second_pass"][f"{s} joint"]))
    for s in SETS:
        scales.append((f"{SET_NAME[s]} HR (Orion)", f"{s} hr", R["second_pass"][f"{s} hr"]))
    scales.append(("expansion", "expansion", R["expansion"]))
    rows = []
    sc1, sc2, sc3 = [], [], []
    for label, key, v in scales:
        o, c = v["orion"], v["scocen"]
        hr_row = key.endswith(" hr")
        rows.append((label, o["n_groups"], o["S1"]["delta"], o["S1"]["perm"]["p"], None if hr_row else c["n_groups"],
                     None if hr_row else c["S1"]["delta"], None if hr_row else c["S1"]["perm"]["p"],
                     c["S2"]["delta"], c["S2"]["boot_ci"], c["S2"]["groups_better"], c["S2"]["n_groups"],
                     None if hr_row else c["S3"]["delta"], None if hr_row else c["S3"]["boot_ci"]))
        if not hr_row:
            sc1.append(c["S1"]["delta"])
            sc3.append((c["S3"]["delta"], c["S3"]["boot_ci"]))
        sc2.append((c["S2"]["delta"], c["S2"]["boot_ci"]))
    m["AsN"] = str(len(scales))
    m["AsScOneMin"], m["AsScOneMax"] = f1(min(sc1)), f1(max(sc1))
    m["AsScTwoMin"], m["AsScTwoMax"] = f1(min(d for d, _ in sc2)), f1(max(d for d, _ in sc2))
    m["AsScThreeMin"], m["AsScThreeMax"] = s1(min(d for d, _ in sc3)), s1(max(d for d, _ in sc3))
    claim(all(ci[0] > 0 for _, ci in sc2), "Orion's relation improves Sco-Cen on every scale")
    claim(all(ci[0] < 0 < ci[1] for _, ci in sc3), "every S3 interval contains 0")
    ex = R["expansion"]
    m["ExOriN"] = str(ex["orion"]["n_groups"])
    m["ExOriOne"], m["ExOriP"] = s1(ex["orion"]["S1"]["delta"]), p_str(ex["orion"]["S1"]["perm"]["p"])
    m["ExOriPermN"], m["ExOriPermGe"] = str(ex["orion"]["S1"]["perm"]["n_perm"]), str(ex["orion"]["S1"]["perm"]["n_ge"])
    m["ExScN"] = str(ex["scocen"]["n_groups"])
    m["ExScOne"] = s1(ex["scocen"]["S1"]["delta"])
    m["ExScTwo"], m["ExScTwoLo"], m["ExScTwoHi"] = s1(ex["scocen"]["S2"]["delta"]), s1(ex["scocen"]["S2"]["boot_ci"][0]), s1(ex["scocen"]["S2"]["boot_ci"][1])
    m["ExScTwoBetter"] = str(ex["scocen"]["S2"]["groups_better"])
    m["ExScThree"], m["ExScThreeLo"], m["ExScThreeHi"] = s1(ex["scocen"]["S3"]["delta"]), s1(ex["scocen"]["S3"]["boot_ci"][0]), s1(ex["scocen"]["S3"]["boot_ci"][1])
    m["ExOriSlope"] = f"{ex['signs']['Orion']['slope_logage_per_sd']:+.4f}"
    m["ExOriOddsDex"] = f2(ex["orion"]["age_odds_per_dex"][0])
    claim(ex["orion"]["S1"]["perm"]["p"] > 0.05, "Orion S1 on expansion ages misses 0.05")
    # Orion on the scales that use G-RP and PARSEC HR
    for key, tag in (("P g_rp", "Pg"), ("B g_rp", "Bg"), ("S0 g_rp", "Sg")):
        m[f"Ori{tag}P"] = p_str(R[key]["orion"]["S1"]["perm"]["p"])
    m["OriPhrOne"], m["OriPhrP"] = s1(R["second_pass"]["P hr"]["orion"]["S1"]["delta"]), p_str(R["second_pass"]["P hr"]["orion"]["S1"]["perm"]["p"])
    m["OriBhrP"], m["OriShrP"] = p_str(R["second_pass"]["B hr"]["orion"]["S1"]["perm"]["p"]), p_str(R["second_pass"]["S0 hr"]["orion"]["S1"]["perm"]["p"])
    m["HrStars"] = "228"
    claim(all(R[k]["orion"]["S1"]["perm"]["p"] > 0.05 for k in ("P g_rp", "B g_rp", "S0 g_rp")), "Orion fails on every G-RP scale")

    # table of the scales
    def cell_p(d, p):
        return f"${d:+.1f}$ ({p_str(p)})"

    def cell_ci(d, ci):
        return f"${d:+.1f}$ [${ci[0]:+.1f}$, ${ci[1]:+.1f}$]"
    lines = [r"\begin{table*}", r"\caption{The tests on every age scale.}", r"\label{tab:scales}", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lrlrlllc}", r"\hline\hline",
             r"Age scale & \multicolumn{2}{c}{Orion} & \multicolumn{5}{c}{Sco-Cen} \\",
             r" & $N_{\rm sg}$ & ages predict ($p$) & $N_{\rm sg}$ & ages predict ($p$) & Orion relation & density beyond age & better \\",
             r"\hline"]
    for (label, no, o1, op, ns, s1_, sp, s2, s2ci, b, nb, s3, s3ci) in rows:
        lines.append(f"{label} & {no} & {cell_p(o1, op)} & {ns if ns is not None else ''} & "
                     f"{cell_p(s1_, sp) if s1_ is not None else 'as joint'} & {cell_ci(s2, s2ci)} & "
                     f"{cell_ci(s3, s3ci) if s3 is not None else 'as joint'} & {b}/{nb} \\\\")
    lines += [r"\hline", r"\end{tabular}",
              r"\tablefoot{Each entry is the difference in log-likelihood $\Delta\ln\mathcal{L}$ for subgroups left "
              r"out of the fit (Sect.~\ref{sec:methods}). ``Ages predict'': the subgroup age against no age, with the "
              r"permutation $p$-value of the ages among the subgroups (sequential test, at least 0.0025). "
              r"``Orion relation'': Orion's age coefficient on the same scale applied to Sco-Cen without refitting, "
              r"with the 95\% interval from resampling the subgroups; ``better'': Sco-Cen subgroups better predicted. "
              r"``Density beyond age'': $\Lambda^*$ added to the age. On the HR scales only Orion's ages differ; "
              r"Sco-Cen uses the joint ages of the same model set. $N_{\rm sg}$: subgroups with an age on the scale. "
              r"The spotted SPOTS scales leave 3--9 subgroups per region and are not listed. The literature row repeats the "
              r"tests of Sects.~\ref{sec:regions} and \ref{sec:orionscales} with this sequential permutation test and a new "
              r"bootstrap, so its intervals differ slightly from those quoted there.}",
              r"\end{table*}"]
    (DATA / "tab_disc_scales.tex").write_text("\n".join(lines) + "\n")

    # ------------------------------------------------------------------ regions and their age requirement
    reg_rows = []
    for reg, tag, gate, inp in (("Perseus", "Per", "results_perseus_gate.json", "results_perseus_inputs.json"),
                                ("Vela OB2", "Vel", "results_vela_gate.json", "results_vela_inputs.json"),
                                ("Cepheus Far North", "Cfn", "results_cfn_gate.json", "results_cfn_inputs.json")):
        G, I = load(gate), load(inp)
        m[f"Gt{tag}Members"], m[f"Gt{tag}Groups"] = str(I["n_members"]), str(len(I["n_per_group"]))
        m[f"Gt{tag}Disks"], m[f"Gt{tag}Class"] = str(I["wise12_counts"]["flagged"]), str(I["wise12_counts"]["classifiable"])
        m[f"Gt{tag}P"], m[f"Gt{tag}B"] = f2(G["G1"]["P"]["rho"]), f2(G["G1"]["B"]["rho"])
        m[f"Gt{tag}Range"] = f2(G["G2"]["range_dex"])
        m[f"Gt{tag}Exp"] = f2(G["G3"]["rho"]) if G["G3"]["rho"] is not None else "--"
        m[f"Gt{tag}ExpN"] = str(G["G3"]["n"])
        reg_rows.append((reg, I["n_members"], len(I["n_per_group"]), G["G1"]["P"]["rho"], G["G1"]["B"]["rho"],
                         G["G3"]["rho"], G["G3"]["n"], I["wise12_counts"]["flagged"], I["wise12_counts"]["classifiable"],
                         G["gate_passes"]))
        claim(not G["gate_passes"], f"{reg} fails the requirement")
    m["GtThreshold"] = "0.8"
    lines = [r"\begin{table*}", r"\caption{Regions considered for the test, and whether their subgroups can be ranked by age.}",
             r"\label{tab:regions}", r"\centering", r"\small", r"\begin{tabular}{lrrcccrc}", r"\hline\hline",
             r"Region & Members & Subgroups & \multicolumn{2}{c}{BP$-$RP vs G$-$RP ages} & Expansion vs & W1$-$W2 & Requirement \\",
             r" & & & PARSEC & BHAC15 & isochrone ages & excesses & met \\", r"\hline"]
    sa = agree["Sco-Cen"]
    import subgroup_ages as sga
    nsc = sga.members("scocen")["scocen"]
    nor = sga.members("orion")["orion_kounkel"]
    lines.append(f"Sco-Cen & {len(nsc)} & {len(set(np.asarray(nsc['group']).astype(str)))} & {sa['P'][0]:.2f} & {sa['B'][0]:.2f} & "
                 f"{EV['E1']['rho']:.2f} ({EV['E1']['n']}) & {W['scocen']['discs12']} of {W['scocen']['classifiable12']} & yes \\\\")
    oa = agree["Orion"]
    lines.append(f"Orion & {len(nor)} & {len(set(np.asarray(nor['group']).astype(str)))} & {oa['P'][0]:.2f} & {oa['B'][0]:.2f} & "
                 f"{EV['E2']['orion_vs_P_bp_rp']['rho']:.2f} ({EV['E2']['orion_vs_P_bp_rp']['n']}) & {W['orion']['discs12']} of {W['orion']['classifiable12']} & no \\\\")
    for (reg, nm, ng, gp, gb, ge, gen, fd, fc, ok) in reg_rows:
        ge_s = f"${ge:.2f}$ ({gen})" if ge is not None else f"-- ({gen})"
        lines.append(f"{reg} & {nm} & {ng} & ${gp:.2f}$ & ${gb:.2f}$ & {ge_s} & {fd} of {fc} & {'yes' if ok else 'no'} \\\\")
    lines += [r"\hline", r"\end{tabular}",
              r"\tablefoot{Spearman correlation between the ages of the same subgroups from the two colours, and between "
              r"expansion and PARSEC BP$-$RP ages (in brackets, the number of subgroups with both; for Sco-Cen against "
              r"the ages of \citet{ratzenbock2023b}). The requirement, set before the ages of Perseus, Vela OB2 and "
              r"Cepheus Far North were computed: both colour correlations at least 0.8, at least six subgroups with an "
              r"age spanning 0.3~dex, and an expansion correlation of at least 0.5 where five subgroups have both. "
              r"Orion is listed for comparison; it was not subject to the requirement. Members: for Orion, the members of the "
              r"subgroups of \citet{kounkel2018}; W1$-$W2 excesses: totals among the classifiable members (for Orion, of the "
              r"whole sample).}",
              r"\end{table*}"]
    (DATA / "tab_disc_regions.tex").write_text("\n".join(lines) + "\n")

    # ------------------------------------------------------------------ positive controls
    P1, P2, P3 = load("results_positive_control.json"), load("results_positive_control_published.json"), load("results_positive_control_inject.json")
    m["CyMembers"], m["CyTagged"] = str(P1["counts"]["members"]), str(P1["counts"]["disk_tagged"])
    m["CyMassive"] = str(P1["counts"]["massive_stars"])
    m["CyN"], m["CyNd"] = str(P1["counts"]["sample"]), str(P1["counts"]["sample_disks"])
    m["CyOdds"], m["CyOddsLo"], m["CyOddsHi"] = f2(P1["P1"]["odds"]), f2(P1["P1"]["ci_block"][0]), f2(P1["P1"]["ci_block"][1])
    m["CyGain"], m["CyGainLo"], m["CyGainHi"] = s1(P1["P2"]["gain"]), s1(P1["P2"]["ci"][0]), s1(P1["P2"]["ci"][1])
    m["CyLam"], m["CyLamLo"], m["CyLamHi"] = f2(P1["lambda_alone"]["odds"]), f2(P1["lambda_alone"]["ci_block"][0]), f2(P1["lambda_alone"]["ci_block"][1])
    m["CyAge"] = f2(P1["age_alone"]["odds"])
    m["CyDryOne"] = f"{100 * P1['dry_run']['P1']:.1f}"
    p = P2["J<=16"]
    m["CyPubN"], m["CyPubNd"] = str(p["n"]), str(p["n_disk"])
    m["CyPubFracLo"], m["CyPubFracHi"] = pc0(p["frac_by_g0_quintile"][0]), pc0(p["frac_by_g0_quintile"][-1])
    m["CyPubOdds"], m["CyPubOddsLo"], m["CyPubOddsHi"] = f2(p["P1"]["odds"]), f2(p["P1"]["ci_block"][0]), f2(p["P1"]["ci_block"][1])
    m["CyPubGain"], m["CyPubGainLo"], m["CyPubGainHi"] = s1(p["P2"]["gain"]), s1(p["P2"]["ci"][0]), s1(p["P2"]["ci"][1])
    s1q = P2["S1"]["frac_by_g0_quintile"]
    m["CyXdetLo"], m["CyXdetHi"] = pc0(s1q[0]), pc0(s1q[-1])
    m["CyXdetOdds"], m["CyXdetLoCI"], m["CyXdetHiCI"] = f1(P2["S1"]["odds"]["odds"]), f1(P2["S1"]["odds"]["ci_block"][0]), f1(P2["S1"]["odds"]["ci_block"][1])
    m["CyXonly"], m["CyXonlyLo"], m["CyXonlyHi"] = f2(P2["S2"]["odds"]), f2(P2["S2"]["ci_block"][0]), f2(P2["S2"]["ci_block"][1])
    m["CyGIRdisks"], m["CyGXinG"] = str(P2["counts"]["g13_disks"]), str(P2["counts"]["g13_in_xray"])
    claim(P2["S2"]["ci_block"][0] < 1 < P2["S2"]["ci_block"][1], "no decline within the X-ray selection")
    CC = load("results_positive_control_completeness.json")
    m["CcOdds"], m["CcLo"], m["CcHi"] = f2(CC["primary"]["odds"]), f2(CC["primary"]["ci_block"][0]), f2(CC["primary"]["ci_block"][1])
    m["CcIrOdds"], m["CcIrLo"], m["CcIrHi"] = f2(CC["with_ir"]["odds"]), f2(CC["with_ir"]["ci_block"][0]), f2(CC["with_ir"]["ci_block"][1])
    fp = CC["posthoc_inside_footprint"]["corrected"]
    m["CcFootOdds"], m["CcFootLo"], m["CcFootHi"] = f2(fp["odds"]), f2(fp["ci_block"][0]), f2(fp["ci_block"][1])
    fl_ = CC["flux_limited"]
    m["CcFluxOdds"], m["CcFluxLo"], m["CcFluxHi"] = f2(fl_["odds"]), f2(fl_["ci_block"][0]), f2(fl_["ci_block"][1])
    m["CcFluxN"], m["CcFluxNd"] = str(fl_["n"]), str(fl_["n_disk"])
    ex = CC["exposure_by_g0_quintile"]
    m["CcExpRatio"] = f1(ex[-1] / ex[0])
    m["CcWeightNinety"], m["CcWeightMax"] = f2(CC["primary"]["weight_pct_50_90_max"][1]), f2(CC["primary"]["weight_pct_50_90_max"][2])
    claim(CC["primary"]["ci_block"][1] < 1, "the decline survives the completeness correction")
    claim(fl_["ci_block"][0] < 1 < fl_["ci_block"][1], "no decline in the flux-limited X-ray sample")
    m["OiN"], m["OiNd"] = str(P3["samples"]["Orion-L"]["n"]), str(P3["samples"]["Orion-L"]["disks"])
    for R_, tag in (("0.57", "A"), ("0.3", "B"), ("0.15", "C")):
        d = P3[f"R={R_}"]["detection_rate"]
        m[f"Oi{tag}One"], m[f"Oi{tag}Two"] = pc0(d["D1"]), pc0(d["D2"])
    m["OiGLo"], m["OiGHi"] = f"{10 ** P3['samples']['Orion-L']['log_g0_pct_5_50_95'][0]:.0f}", f"{10 ** P3['samples']['Orion-L']['log_g0_pct_5_50_95'][2]:.0f}"
    import positive_control as pcn
    for name, tag in (("Orion-L", "L"), ("Orion-K", "K")):
        t = pcn.orion_sets()[name]
        x, g = np.asarray(t["fuv_dose"], float), np.asarray(t["group"]).astype(str)
        within = sum(((x[g == u] - x[g == u].mean()) ** 2).sum() for u in np.unique(g)) / ((x - x.mean()) ** 2).sum()
        m[f"OiBetween{tag}"] = pc0(1 - within)

    # ------------------------------------------------------------------ Sco-Cen injection
    S = load("results_disc_power_scocen.json")
    m["SiN"], m["SiNd"], m["SiNg"] = str(S["n"]), str(S["n_disc"]), str(S["n_groups"])
    for g, tag in (("0.59", "A"), ("0.70", "B"), ("0.80", "C"), ("1.00", "Z")):
        m[f"Si{tag}Three"], m[f"Si{tag}Four"] = pc0(S["grid"][g]["S3"]["power"]), pc0(S["grid"][g]["S4"]["power"])
    m["SiNinety"] = f2(S["S3_power90"])
    claim(S["grid"]["0.59"]["S3"]["power"] >= 0.8, "Sco-Cen detects an Orion-size effect")

    # ------------------------------------------------------------------ range of the density contrast in the samples
    from astropy.table import Table
    import scocen_discs as scd
    from lodestar.paths import data as data_path
    for tag, lam in (("Ori", Table.read(data_path("disc_orion_test_stars.ecsv"))["lam4"]), ("Sc", scd.load()["lam"])):
        lam = np.asarray(lam, float); lam = lam[np.isfinite(lam)]
        lo, med, hi = np.percentile(lam, [5, 50, 95])
        m[f"Lam{tag}Lo"], m[f"Lam{tag}Med"], m[f"Lam{tag}Hi"], m[f"Lam{tag}Sd"] = f1(lo), f1(med), f1(hi), f1(lam.std())
    claim(float(m["LamScSd"]) > 1.5 * float(m["LamOriSd"]), "one sd of Lambda* is about two units in Sco-Cen and one in Orion")

    # ------------------------------------------------------------------ the ONC group against the scale of core-halo gradients
    # (made after inspecting the data, for the comparison with Getman et al. 2014b, 2018)
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from scipy.spatial import cKDTree
    env = Table.read(data_path("disc_env_orion.ecsv"))
    X, Y, Z = (np.asarray(env[c], float) for c in "XYZ")
    dd = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    gl, gb = np.degrees(np.arctan2(Y, X)) % 360, np.degrees(np.arcsin(Z / dd))
    grp = np.asarray(env["group"]).astype(str)
    onc = grp == "ONC"
    dist = float(np.median(dd[onc]))
    theta1c = SkyCoord(ra=83.81858 * u.deg, dec=-5.38968 * u.deg)          # theta1 Ori C
    pos = SkyCoord(l=gl * u.deg, b=gb * u.deg, frame="galactic")
    sep = pos.separation(theta1c).deg
    Rpc = np.radians(sep) * dist
    knn, _ = cKDTree(np.column_stack([X, Y, Z])).query(np.column_stack([X, Y, Z])[onc], k=33)
    ts_ = Table.read(data_path("disc_orion_test_stars.ecsv"))
    in_onc_test = np.isin(np.asarray(env["dr4_source_id"]), np.asarray(ts_["dr4_source_id"])[np.asarray(ts_["group"]).astype(str) == "ONC"])
    m["OrAllN"], m["OncN"], m["OncTestN"] = str(len(env)), str(int(onc.sum())), str(int(in_onc_test.sum()))
    m["OncDist"] = f"{dist:.0f}"
    m["OrWithinOne"] = str(int((Rpc < 1).sum()))
    m["OncWithinThree"], m["OncTestWithinThree"] = str(int((onc & (Rpc < 3)).sum())), str(int((in_onc_test & (Rpc < 3)).sum()))
    m["OncSepMed"], m["OncRMed"] = f1(np.median(sep[onc])), f1(np.median(Rpc[onc]))
    m["OncDecOff"] = f1(theta1c.dec.deg - np.median(pos[onc].icrs.dec.deg))
    m["OncKfour"], m["OncKthirtytwo"] = f1(np.median(knn[:, 4])), f1(np.median(knn[:, 32]))
    claim((Rpc < 1).sum() == 0, "no Orion star of the Gaia sample lies within 1 pc of theta1 Ori C")
    claim(np.median(knn[:, 4]) > 10 * 0.15, "Lambda* in the ONC group is measured on scales far above Getman's 0.15 pc core")

    # ------------------------------------------------------------------ disks a density-dependent process could remove undetected
    # (disc_removal_limit.py, made after the tests)
    RL = load("results_disc_removal_limit.json")
    two = lambda x: f"{x:.2g}" if x < 1 else f"{x:.1f}"
    for reg, tag in (("Sco-Cen", "Sc"), ("Upper Sco", "Us")):
        o = RL[reg]
        r = o["rows"][f"{o['R90']:.2f}"]
        m[f"Rl{tag}Rem"] = pc0(r["p5"]["removed"])
        m[f"Rl{tag}RemTop"] = pc0(r["p5"]["removed_densest_tenth"])
        m[f"Rl{tag}RemMin"] = pc0(r["min"]["removed"])
        m[f"Abs{tag}Med"], m[f"Abs{tag}Hi"] = two(o["abs_density"]["median"]), two(o["abs_density"]["p95"])
    claim(0.4 < RL["Sco-Cen"]["rows"][f"{RL['Sco-Cen']['R90']:.2f}"]["p5"]["removed"] < 0.65,
          "at the Sco-Cen limit a density-dependent process could remove about half of the inner disks")
    claim(RL["Sco-Cen"]["abs_density"]["p95"] < 10 and RL["Upper Sco"]["abs_density"]["p95"] < 10,
          "95% of the Sco-Cen and Upper Sco stars lie below 10 Gaia members per pc^3")

    # ------------------------------------------------------------------ limits in physical units (disc_physical_limits.py)
    PL = load("results_disc_physical_limits.json")
    for reg, rt in (("Sco-Cen", "Sc"), ("Upper Sco", "Us"), ("Orion-K", "Ok")):
        for q, qt in (("n_abs", "N"), ("g0_now", "G"), ("fuv_dose", "D")):
            if q not in PL[reg]:
                continue
            r = PL[reg][q]
            o = r["odds_per_dex"]
            m[f"Pl{rt}{qt}"], m[f"Pl{rt}{qt}lo"], m[f"Pl{rt}{qt}hi"] = f"{o[0]:.2f}", f"{o[1]:.2f}", f"{o[2]:.2f}"
            m[f"Pl{rt}{qt}Drop"] = pc0(max(0.0, r["max_drop_per_dex"]))
            lo, hi = 10 ** r["log_x_p5_p50_p95"][0], 10 ** r["log_x_p5_p50_p95"][2]
            fmt = (lambda v: f"{v:.2g}" if v < 10 else f"{v:.0f}")
            m[f"Pl{rt}{qt}Xlo"], m[f"Pl{rt}{qt}Xhi"] = fmt(lo), fmt(hi)
    m["PlUsNn"], m["PlUsNd"] = str(PL["Upper Sco"]["n_abs"]["n"]), str(PL["Upper Sco"]["n_abs"]["n_disk"])
    m["PlOkNn"], m["PlOkNd"] = str(PL["Orion-K"]["n_abs"]["n"]), str(PL["Orion-K"]["n_abs"]["n_disk"])
    claim(PL["Upper Sco"]["g0_now"]["odds_per_dex"][1] > 0.57,
          "in Upper Sco a decline as steep as Cygnus OB2's (0.57 per dex of FUV) is excluded at 95%")
    claim(PL["Sco-Cen"]["n_abs"]["odds_per_dex"][1] > 1.0, "in Sco-Cen no decline with absolute density beyond age is allowed at 95%")

    # ------------------------------------------------------------------ FRIED v2 test (fried_test.py)
    FR = load("results_fried_test.json")
    us, ok = FR["Upper Sco"], FR["Orion-K"]
    pm = lambda v: f"{v:+.1f}".replace("+-", "-") if abs(v) < 10 else f"{v:+.0f}"
    m["FrUsN"], m["FrUsNd"] = str(us["n"]), str(us["n_disk"])
    m["FrUsLoss"] = pc0(us["loss_f1"])
    m["FrUsPone"], m["FrUsPoneSe"] = pm(us["P1"]["delta"]), f"{us['P1']['se']:.0f}"
    m["FrUsPoneFl"], m["FrUsPoneFlSe"] = pm(us["diagnostics"]["P1_floor_001"]["delta"]), f"{us['diagnostics']['P1_floor_001']['se']:.0f}"
    m["FrUsGlo"], m["FrUsGhi"] = f"{us['g0_eff_5_50_95'][0]:.1f}", f"{us['g0_eff_5_50_95'][2]:.0f}"
    lowb = us["diagnostics"]["by_mass"][0]
    m["FrUsLowN"], m["FrUsLowFrac"], m["FrUsLowSurv"] = str(lowb["n"]), pc0(lowb["disk_fraction"]), pc0(lowb["survival_f1"])
    m["FrUsHighFrac"] = pc0(us["diagnostics"]["by_mass"][-1]["disk_fraction"])
    m["FrUsExclMin"] = f"{min(float(f) for f in us['P2']['excluded']):g}"
    m["FrUsLossTenth"] = pc0(us["P2"]["loss_by_f"]["0.1"])
    a4 = us["secondary"]["alpha 1e-4"]
    m["FrUsAlphaLoss"] = f"{100 * a4['loss_f1']:.1f}"
    m["FrUsAlphaP"], m["FrUsAlphaPSe"] = f"{a4['P1']['delta']:+.1f}".replace("+-", "-"), f"{a4['P1']['se']:.1f}"
    m["FrUsPahLoss"] = pc0(us["secondary"]["fPAH0.1 growth"]["loss_f1"])
    m["FrUsIsmLoss"] = pc0(us["secondary"]["fPAH1 ISM dust"]["loss_f1"])
    m["FrOkN"], m["FrOkNd"] = str(ok["n"]), str(ok["n_disk"])
    m["FrOkLoss"] = pc0(ok["loss_f1"])
    m["FrOkPone"], m["FrOkPoneSe"] = f"{ok['P1']['delta']:+.1f}".replace("+-", "-"), f"{ok['P1']['se']:.1f}"
    m["FrOkGlo"], m["FrOkGhi"] = f"{ok['g0_eff_5_50_95'][0]:.1f}", f"{ok['g0_eff_5_50_95'][2]:.0f}"
    m["FrOkExclMin"] = f"{min(float(f) for f in ok['P2']['excluded']):g}"
    claim(us["P1"]["delta"] < -2 * us["P1"]["se"] and us["diagnostics"]["P1_floor_001"]["delta"] < -2 * us["diagnostics"]["P1_floor_001"]["se"],
          "in Upper Sco the FRIED v2 prediction at face value (alpha 1e-3) makes the predictions for left-out subgroups worse")
    claim("0.1" in us["P2"]["excluded"] and us["P2"]["f_best"] == "0", "in Upper Sco even FRIED rates scaled by 0.1 are excluded")
    claim(a4["loss_f1"] < 0.02, "with alpha 1e-4 the predicted loss in Upper Sco is below 2%")
    claim(abs(ok["P1"]["delta"]) < 2 * ok["P1"]["se"] and "1" not in ok["P2"]["excluded"], "in Orion the FRIED rates at face value are allowed")

    # ------------------------------------------------------------------ FRIED v2: (alpha, R_c) grid (fried_test.py grid, post hoc)
    FG = load("results_fried_grid.json")["configs"]
    cg = {(c["alpha"], c["rc"]): c for c in FG}
    m["FgOneLossC"], m["FgOneLossM"] = f"{100 * cg[(1e-4, '5-20 au')]['loss']:.1f}", f"{100 * cg[(1e-4, '10-100 au')]['loss']:.1f}"
    m["FgThreeLoss"] = pc0(np.mean([cg[(3e-4, r)]["loss"] for r in ("5-20 au", "10-100 au", "30-200 au")]))
    m["FgThreeLowLoss"] = pc0(np.mean([cg[(3e-4, r)]["loss_low_mass"] for r in ("5-20 au", "10-100 au", "30-200 au")]))
    m["FgOneWideDl"] = f"{cg[(1e-4, '30-200 au')]['delta_lml']:.1f}".replace("-", "$-$")
    claim(cg[(1e-4, "5-20 au")]["allowed"] and cg[(1e-4, "10-100 au")]["allowed"]
          and not any(c["allowed"] for c in FG if c["alpha"] >= 3e-4),
          "Upper Sco allows the FRIED v2 rates only with alpha = 1e-4 and initial radii up to about 100 au")

    # ------------------------------------------------------------------ ONC core (onc_core_test.py)
    OC = load("results_onc_core.json")
    oc, ng = OC["ONC"], OC["secondary"]["NGC 2024"]
    PW = load("results_onc_core_power.json")["rates"]
    m["OcN"], m["OcNd"] = str(oc["n"]), str(oc["n_disk"])
    m["OcOR"], m["OcORlo"], m["OcORhi"] = (f"{v:.2f}" for v in oc["odds_per_dex"])
    m["OcPone"], m["OcPoneSe"] = f"{oc['P1']['delta']:+.1f}", f"{oc['P1']['se']:.1f}"
    m["OcPtwo"], m["OcPtwoSe"] = f"{oc['P2']['delta']:+.1f}", f"{oc['P2']['se']:.1f}"
    m["OcAgeOR"], m["OcAgeORlo"], m["OcAgeORhi"] = (f"{v:.1f}" for v in oc["age_odds_per_dex"])
    m["OcRho"] = f"{oc['rho_age_R']:+.2f}"
    m["OcPowFive"] = pc0(PW["5.0"])
    m["OcPowThree"] = pc0(PW["3.0"])
    m["NgN"], m["NgNd"] = str(ng["n"]), str(ng["n_disk"])
    m["NgOR"], m["NgORlo"], m["NgORhi"] = (f"{v:.2f}" for v in ng["odds_per_dex"])
    m["NgPone"], m["NgPoneSe"] = f"{ng['P1']['delta']:+.1f}".replace("+-", "-"), f"{ng['P1']['se']:.1f}"
    m["OcSigOR"] = f"{OC['secondary']['ONC, surface density']['odds_per_dex'][0]:.1f}"
    claim(oc["odds_per_dex"][2] < 1 and oc["P1"]["delta"] > 2 * oc["P1"]["se"],
          "in the ONC core there are more K-band-excess disks towards the centre than the X-ray ages predict")

    # ------------------------------------------------------------------ ONC core with HR-diagram ages (onc_core_test.py dario)
    OD = load("results_onc_core_dario.json")
    od = OD["B98"]
    m["OdRho"], m["OdN"], m["OdNd"] = f"{OD['rho_ageJX_B98']:+.2f}".replace("+-", "-"), str(od["n"]), str(od["n_disk"])
    m["OdPone"], m["OdPoneSe"] = f"{od['P1']['delta']:+.1f}", f"{od['P1']['se']:.1f}"
    m["OdOR"], m["OdORlo"], m["OdORhi"] = (f"{v:.2f}" for v in od["odds_per_dex"])
    m["OdAgeOR"], m["OdAgeORlo"], m["OdAgeORhi"] = (f"{v:.1f}" for v in od["age_odds_per_dex"])
    m["OdJxPone"], m["OdJxPoneSe"] = f"{OD['AgeJX, same stars']['P1']['delta']:+.1f}", f"{OD['AgeJX, same stars']['P1']['se']:.1f}"
    claim(abs(OD["rho_ageJX_B98"]) < 0.2 and od["odds_per_dex"][1] < 1 < od["odds_per_dex"][2] and od["age_odds_per_dex"][0] > 1
          and OD["DM98"]["age_odds_per_dex"][0] > 1,
          "in the ONC core the X-ray and HR-diagram ages do not agree, neither predicts more disks at younger ages, and with "
          "the HR ages the distance from the centre adds nothing detectable")

    # ------------------------------------------------------------------ standard density measures (disc_standard_density.py)
    SD = load("results_disc_standard_density.json")
    for reg, tag in (("Orion", "Ori"), ("Upper Sco", "Us"), ("Taurus", "Ta"), ("Sco-Cen", "Sc")):
        for q, qt in (("sigma10", "Sig"), ("n_abs", "Abs")):
            v = SD[reg][q]
            m[f"Sd{tag}{qt}"], m[f"Sd{tag}{qt}Lo"], m[f"Sd{tag}{qt}Hi"] = f2(v["odds"]), f2(v["ci"][0]), f2(v["ci"][1])
    claim(all(SD["Sco-Cen"][q]["ci"][0] > 1 for q in ("sigma10", "n_abs"))
          and all(SD["Orion"][q]["odds"] < 1 for q in ("sigma10", "n_abs"))
          and not any(SD["Orion"][q]["ci"][1] < 1 for q in ("sigma10", "n_abs")),
          "with the standard density measures the Sco-Cen trend stays positive and significant, and Orion's stays below 1 "
          "but its interval includes 1")

    # ------------------------------------------------------------------ absolute density for left-out subgroups (disc_abs_density_gain.py)
    AG = load("results_disc_abs_density_gain.json")
    ag = AG["n_abs_per_dex"]
    m["AgAbsGain"], m["AgAbsGainSe"] = f"{ag['delta']:+.1f}".replace("+-", "-"), f"{ag['se']:.1f}"
    m["AgAbsGainLo"], m["AgAbsGainHi"] = f"{ag['boot_ci'][0]:+.1f}", f"{ag['boot_ci'][1]:+.1f}"
    m["AgAbsBetter"], m["AgAbsNg"] = str(ag["groups_better"]), str(ag["n_groups"])
    claim(ag["boot_ci"][0] < 0 < ag["boot_ci"][1] and abs(ag["delta"]) < 2 * ag["se"]
          and abs(ag["odds_per_unit_full_fit"][0] - PL["Sco-Cen"]["n_abs"]["odds_per_dex"][0]) < 0.01
          and abs(AG["lambda_same_stars"]["delta"] - load("results_scocen_discs.json")["S3"]["delta"]) < 0.01,
          "in Sco-Cen the absolute density, like Lambda*, does not improve the predictions for subgroups left out of the fit, "
          "although its coefficient fitted to all subgroups is positive")

    # ------------------------------------------------------------------ multiple testing (disc_multiplicity.py)
    MT = load("results_disc_multiplicity.json")
    tt = {t["test"]: t for t in MT["tests"]}
    m["MtN"], m["MtNom"], m["MtHolm"], m["MtBh"] = (str(MT[k]) for k in ("n_tests", "n_nominal", "n_holm", "n_bh"))
    m["MtHolmNormal"] = str(MT["n_holm_normal"])
    claim(all(tt[k]["holm"] for k in ("Sco-Cen S1: ages for left-out subgroups", "Sco-Cen S6: correlation (sign predicted)",
                                      "Sco-Cen S5: Orion's Lambda* dependence", "FRIED v2: Upper Sco"))
          and not tt["Orion: subgroup ages for left-out subgroups"]["holm"] and tt["Orion: subgroup ages for left-out subgroups"]["bh"]
          and not tt["Accretion A1: ages for left-out subgroups"]["holm"] and tt["Accretion A1: ages for left-out subgroups"]["bh"]
          and tt["Orion: subgroup ages for left-out subgroups"]["holm_normal"] and tt["Accretion A1: ages for left-out subgroups"]["holm_normal"],
          "after a Holm correction the Sco-Cen age and sign tests, the failure of Orion's Lambda* dependence in Sco-Cen and the "
          "FRIED rejection remain; the Orion and accretion age tests remain with Benjamini-Hochberg and with the normal approximation")

    # ------------------------------------------------------------------ accretion as a second tracer (accretion_test.py)
    AC = load("results_accretion_test.json")
    v1, v2 = AC["V1"], AC["V2"]
    m["AcN"], m["AcNa"] = str(v1["n"]), str(v1["n_acc"])
    m["AcWith"], m["AcWithout"], m["AcVOR"] = pc0(v1["acc_frac_with_w12"]), pc0(v1["acc_frac_without_w12"]), f"{v1['odds_ratio']:.0f}"
    m["AcUsWith"], m["AcUsWithout"] = pc0(v2["accretor_frac_with_disk"]), pc0(v2["accretor_frac_without_disk"])
    a1, a2 = AC["A1"], AC["A2"]
    m["AcOne"], m["AcOneSe"] = f"{a1['delta']:+.1f}", f"{a1['se']:.1f}"
    m["AcOneLo"], m["AcOneHi"] = f"{a1['boot_ci'][0]:+.1f}", f"{a1['boot_ci'][1]:+.1f}"
    m["AcOneBetter"], m["AcOneP"] = str(a1["groups_better"]), f"{a1['perm']['p']:.3f}"
    m["AcOnePermN"] = str(a1["perm"]["n_perm"])
    m["AcThree"], m["AcThreeSe"] = f"{a2['delta']:+.1f}".replace("+-", "-"), f"{a2['se']:.1f}"
    m["AcThreeOR"], m["AcThreeORlo"], m["AcThreeORhi"] = (f"{v:.2f}" for v in a2["odds_per_sd"])
    m["AcOriTwo"], m["AcOriTwoSe"] = f"{AC['A2_orion_w12_relation']['delta']:+.1f}".replace("+-", "-"), f"{AC['A2_orion_w12_relation']['se']:.1f}"
    s3 = AC["A3"]
    m["AcSix"], m["AcSixLo"], m["AcSixHi"] = f"{s3['accretion']['odds']:.2f}", f"{s3['accretion']['ci_block'][0]:.2f}", f"{s3['accretion']['ci_block'][1]:.2f}"
    m["AcSixW"] = f"{s3['w12_same_stars']['odds']:.2f}"
    ws = AC["within_subgroups"]
    m["AcWithin"], m["AcWithinLo"], m["AcWithinHi"] = f"{ws['accretion']['odds']:.2f}", f"{ws['accretion']['ci_block'][0]:.2f}", f"{ws['accretion']['ci_block'][1]:.2f}"
    o = AC["Orion"]
    m["AcOriN"], m["AcOriNa"] = str(o["n"]), str(o["n_acc"])
    m["AcOri"], m["AcOriLo"], m["AcOriHi"] = (f"{x:.2f}" for x in [o["within_groups"]["accretion"]["odds"]] + o["within_groups"]["accretion"]["ci_block"])
    m["AcOriW"] = f"{o['within_groups']['w12_same_stars']['odds']:.2f}"
    k = o["kounkel_ages"]
    m["AcKou"], m["AcKouSe"] = f"{k['delta']:+.1f}", f"{k['se']:.1f}"
    claim(v1["passed"], "the accretion flag traces disks (odds ratio of at least 5 against the W1-W2 flag)")
    claim(a1["held"] and not a2["held"], "with accretion, Sco-Cen's subgroup ages predict left-out subgroups and Lambda* adds nothing beyond age")

    # ------------------------------------------------------------------ design curves (disc_design.py)
    DS = load("results_disc_design.json")
    sp = {(r["J"], r["rho"], r["sigma_age"]): r for r in DS["spurious"]}
    m["DsNull"] = pc0(sp[(30, 0.5, 0.0)]["rate"])
    m["DsScLo"], m["DsScHi"] = pc0(sp[(30, 0.5, 0.05)]["rate"]), pc0(sp[(30, 0.5, 0.1)]["rate"])
    m["DsOriLo"], m["DsOriHi"] = pc0(sp[(30, 0.5, 0.15)]["rate"]), pc0(sp[(30, 0.5, 0.2)]["rate"])
    m["DsOrTwo"] = f"{sp[(30, 0.5, 0.2)]['or_median']:.2f}"
    m["DsOrTwoInv"] = f"{1 / sp[(30, 0.5, 0.2)]['or_median']:.2f}"
    m["DsHundredTwo"] = pc0(sp[(100, 0.5, 0.2)]["rate"])
    m["DsTenTwo"] = pc0(sp[(10, 0.5, 0.2)]["rate"])
    reg = DS["config"]["regions"]
    m["DsScSigLo"], m["DsScSigHi"] = f"{reg['scocen']['sigma_age'][0]:.2f}", f"{reg['scocen']['sigma_age'][1]:.2f}"
    m["DsOriSigLo"], m["DsOriSigHi"] = f"{reg['orion']['sigma_age'][0]:.2f}", f"{reg['orion']['sigma_age'][1]:.2f}"
    m["DsSAge"] = f"{DS['config']['s_age_dex']:.2f}"

    def or90(n):
        rows = sorted([r for r in DS["power_within"] if r["ntot"] == n], key=lambda r: r["odds"])
        for lo, hi in zip(rows[:-1], rows[1:]):
            if lo["rate"] >= 0.9 > hi["rate"]:
                return lo["odds"] + (hi["odds"] - lo["odds"]) * (lo["rate"] - 0.9) / (lo["rate"] - hi["rate"])
        return float("nan")
    for n, tag in ((1000, "A"), (3500, "B"), (10000, "C")):
        m[f"DsMin{tag}"] = f"{or90(n):.2f}"
        m[f"DsDisks{tag}"] = str(int(round(n * DS["config"]["frac"])))
    claim(sp[(30, 0.5, 0.0)]["rate"] < 0.1, "without age errors the across-subgroup test keeps its false-detection rate near 5%")
    claim(sp[(30, 0.5, 0.2)]["rate"] > 0.5 > sp[(30, 0.5, 0.05)]["rate"],
          "age errors of 0.2 dex produce false environmental detections in most studies, 0.05 dex in few")

    # ------------------------------------------------------------------ colour range of the tested stars (5th-95th percentiles)
    import disc_robustness as drb
    S_ = drb.with_neighbours("orion")
    tid = set(np.asarray(Table.read(data_path("disc_orion_test_stars.ecsv"))["dr4_source_id"]).astype(np.int64).tolist())
    mo = np.array([int(x) in tid for x in np.asarray(S_["dr4_source_id"]).astype(np.int64)])
    for tag, col in (("Ori", np.asarray(S_["bp_rp"], float)[mo]), ("Sc", np.asarray(scd.load()["bp_rp"], float))):
        lo_, hi_ = np.nanpercentile(col, [5, 95])
        m[f"Col{tag}Lo"], m[f"Col{tag}Hi"] = f1(lo_), f1(hi_)
    claim(float(m["ColScLo"]) >= 0.8 and float(m["ColOriLo"]) >= 0.8, "the tested stars are mostly K and M types (BP-RP above 0.8)")

    # ------------------------------------------------------------------ write
    m["NClaimsAA"] = str(len(claims))
    old = (Path(os.environ.get("LODESTAR_PAPER", ROOT.parent / "lodestar-paper")) / "disc-aa" / "numbers.tex")
    base = old if old.exists() else DATA / "numbers_disc.tex"
    existing = set(re.findall(r"\\newcommand\{\\(\w+)\}", base.read_text())) if base.exists() else set()
    clash = sorted(set(m) & existing)
    if clash:
        raise SystemExit(f"macro names already used in numbers.tex: {clash}")
    bad = [t for ok, t in claims if not ok]
    if bad:
        raise SystemExit("claims that do not hold: " + "; ".join(bad))
    for k in m:
        if not re.fullmatch(r"[A-Za-z]+", k):
            raise SystemExit(f"bad macro name {k}")
    text = "% written by scripts/disc_aa_numbers.py; do not edit\n" + "".join(
        f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(m.items()))
    (DATA / "numbers_disc_aa.tex").write_text(text)
    print(f"{len(m)} macros, {len(claims)} claims checked; wrote data/numbers_disc_aa.tex, tab_disc_scales.tex, tab_disc_regions.tex")
    paper = old.parent
    if paper.exists():
        shutil.copy(DATA / "numbers_disc_aa.tex", paper / "numbers_ext.tex")
        shutil.copy(DATA / "tab_disc_scales.tex", paper / "tab_scales.tex")
        shutil.copy(DATA / "tab_disc_regions.tex", paper / "tab_regions.tex")
        print(f"copied to {paper}")


if __name__ == "__main__":
    main()
