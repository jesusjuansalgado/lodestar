"""
Numbers for the disc-environment paper (lodestar-paper/disc-environment).

Reads the result files of the disc-environment analysis -- disc_validation,
wise_discs, disc_density, disc_robustness, disc_age, disc_fuv, disc_fuv_full,
disc_specage, disc_scale -- and writes disc-environment/numbers.tex in the
manuscript repository, after checking the claims the text makes. No number
in that paper is typed by hand.

    python scripts/disc_paper_numbers.py

The manuscript checkout is ../lodestar-paper next to this repository, or the
directory in LODESTAR_PAPER (`make sync` in disc-environment/ sets it).
"""
import json
import os
from pathlib import Path

import numpy as np

from lodestar.paths import DATA, ROOT

import disc_review as drv
import dr4_compare as dc


def load(name):
    return json.loads((DATA / name).read_text())


def f1(x): return f"{x:.1f}"
def f2(x): return f"{x:.2f}"
def f3(x): return f"{x:.3f}"
def i0(x): return f"{int(round(x))}"
def pct(x): return f"{100 * x:.1f}"
def pct0(x): return f"{100 * x:.0f}"


def pval(p):
    if p < 0.001:
        return "0.001"
    return f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def odds(m, tag, r, key="odds_ratio_per_lambda", ci="or_ci95"):
    m[f"{tag}OR"] = f2(r[key])
    m[f"{tag}ORlo"] = f2(r[ci][0])
    m[f"{tag}ORhi"] = f2(r[ci][1])


def test(m, tag, r):
    m[f"{tag}N"] = i0(r["n"])
    m[f"{tag}Nd"] = i0(r["n_disc"])
    if "n_strata" in r:
        m[f"{tag}Ns"] = i0(r["n_strata"])
    if "p_perm" in r:
        m[f"{tag}P"] = pval(r["p_perm"])
        m[f"{tag}DL"] = f"{r['delta_lambda']:+.2f}"
        m[f"{tag}Sd"] = f2(r["null_sd"])
    odds(m, tag, r)


def main():
    V, W = load("results_disc_validation.json"), load("results_wise_discs.json")
    D, R, A = load("results_disc_density.json"), load("results_disc_robustness.json"), load("results_disc_age.json")
    F, FF = load("results_disc_fuv.json"), load("results_disc_fuv_full.json")
    SA, SC = load("results_disc_specage.json"), load("results_disc_scale.json")
    RV = load("results_disc_review.json")
    m, claims = {}, {}

    # ---- DR4 indicators against Luhman & Esplin (Upper Sco)
    u = V["upper_sco_any"]
    m["ValPos"], m["ValNeg"] = i0(u["FA variability"]["pos"]), i0(u["FA variability"]["neg"])
    for k, t in (("FA variability", "FA"), ("ESP-ELS T Tauri", "TT"), ("in vari_yso", "VY"), ("prob_yso > 0.5", "PY")):
        m[f"Val{t}Prec"], m[f"Val{t}Rec"] = f2(u[k]["precision"]), f2(u[k]["recall"])
    for k, t in (("ESP-CS log Mdot", "Mdot"), ("Ca II activity index", "CaII"), ("G amplitude", "Amp")):
        m[f"Val{t}AUC"] = f2(u[k]["auc"])
    m["ValBase"] = f2(u["FA variability"]["pos"] / (u["FA variability"]["pos"] + u["FA variability"]["neg"]))
    L = V["lupus"]
    m["LupN"], m["LupNe"], m["LupRho"] = i0(L["n"]), i0(L["n_espcs"]), f"{L['spearman']:+.2f}"
    claims.update({
        "T Tauri class is pure (precision > 0.9) but incomplete (recall < 0.25)":
            u["ESP-ELS T Tauri"]["precision"] > 0.9 and u["ESP-ELS T Tauri"]["recall"] < 0.25,
        "FA variability is barely above the base rate (precision < 0.4)": u["FA variability"]["precision"] < 0.4,
        "membership flags carry no information (precision within 0.02 of the base rate)":
            abs(u["in vari_yso"]["precision"] - u["FA variability"]["pos"] / (u["FA variability"]["pos"] + u["FA variability"]["neg"])) < 0.02,
        "Ca II activity is uninformative (AUC within 0.05 of 0.5)": abs(u["Ca II activity index"]["auc"] - 0.5) < 0.05,
        "G amplitude is the best DR4 indicator (AUC > 0.75)": u["G amplitude"]["auc"] > 0.75,
        "no ONC overlap with Manara 2012": V["onc_2cd"]["n"] == 0 and V["onc_dario"]["n"] == 0,
    })

    # ---- the WISE classifier
    for reg, t in (("scocen", "Sco"), ("orion", "Ori")):
        w = W[reg]
        m[f"W{t}N"], m[f"W{t}Wise"] = i0(w["n"]), i0(w["with_allwise"])
        m[f"W{t}Cl"], m[f"W{t}Disc"] = i0(w["classifiable12"]), i0(w["discs12"])
        m[f"W{t}ClThree"], m[f"W{t}DiscThree"] = i0(w["classifiable13"]), i0(w["discs13"])
        m[f"W{t}Frac"] = pct(w["discs12"] / w["classifiable12"])
    m["WCut"], m["WThreeLim"] = f1(W["cut_sigma"]), f1(W["w3_limit"])
    v = W["validation"]["upper_sco"]
    for k, t in (("disc12_any_disc", "TwoAny"), ("disc12_full_disc", "TwoFull"), ("disc13_any_disc", "ThreeAny")):
        m[f"WV{t}Rec"], m[f"WV{t}Prec"] = f2(v[k]["recall"]), f2(v[k]["precision"])
        m[f"WV{t}Cl"], m[f"WV{t}Fp"] = i0(v[k]["classifiable"]), i0(v[k]["fp"])
    m["WVMatched"] = i0(v["disc12_any_disc"]["matched"])
    s = W["validation"]["orion_spitzer"]["disc12"]
    m["WSpRec"], m["WSpTot"], m["WSpOnly"] = i0(s["recovered"]), i0(s["spitzer_discs"]), i0(s["wise_only"])
    m["WSpFrac"] = pct0(s["recovered"] / s["spitzer_discs"])
    claims["WISE W1-W2 flag is pure in Upper Sco (precision > 0.98)"] = v["disc12_any_disc"]["precision"] > 0.98
    claims["W1-W3 classifies few Orion stars (< 200)"] = W["orion"]["classifiable13"] < 200

    # ---- primary tests
    us = D["upper_sco_luhman"]
    test(m, "US", us)
    ori = R["isolated"]["orion_groups"]
    test(m, "Ori", ori)
    test(m, "OriAll", D["orion_wise_groups"])
    m["KbgSco"], m["KbgOri"] = i0(dc.KBG["Sco-Cen"]), i0(dc.KBG["Orion"])
    m["Kmin"], m["Kmax"] = i0(min(dc.K)), i0(max(dc.K))
    m["LinkPc"], m["MinGroup"] = i0(dc.dd.LINK_PC), i0(dc.dd.MIN_GROUP)
    claims["Orion primary survives Bonferroni for three primary variants (3p < 0.01)"] = 3 * ori["p_perm"] < 0.01
    claims["Orion: all stars give the isolated-star result (odds within 0.05)"] = \
        abs(D["orion_wise_groups"]["odds_ratio_per_lambda"] - ori["odds_ratio_per_lambda"]) < 0.05 and D["orion_wise_groups"]["or_ci95"][1] < 1
    test(m, "ScoW", R["isolated"]["scocen_groups"])
    test(m, "ScoWall", D["scocen_wise"])
    gL = us["groups"]["US/delta Sco"]
    gW = R["isolated"]["scocen_groups"]["groups"]["US/delta Sco"]
    m["DSLin"], m["DSLout"] = pct0(gL["frac_det"]), pct0(gL["frac_undet"])
    m["DSWin"], m["DSWout"] = pct0(gW["frac_det"]), pct0(gW["frac_undet"])
    claims.update({
        "Upper Sco: no density effect (CI includes 1, p > 0.5)": us["or_ci95"][0] < 1 < us["or_ci95"][1] and us["p_perm"] > 0.5,
        "Upper Sco: the CI is within 0.85-1.15": us["or_ci95"][0] > 0.85 and us["or_ci95"][1] < 1.15,
        "Orion: discs rarer at higher Lambda (CI below 1, p < 0.01)": ori["or_ci95"][1] < 1 and ori["p_perm"] < 0.01,
        "Sco-Cen WISE, isolated: permutation not significant (p > 0.05)": R["isolated"]["scocen_groups"]["p_perm"] > 0.05,
        "delta Sco: WISE shows a gap Luhman does not": (gW["frac_det"] - gW["frac_undet"]) > 0.05 > abs(gL["frac_det"] - gL["frac_undet"]),
    })

    # ---- robustness
    b = R["blend_rates"]
    m["BlScoN"], m["BlScoB"] = i0(b["scocen"]["n"]), i0(b["scocen"]["n_blended"])
    m["BlScoIso"], m["BlScoBl"] = pct(b["scocen"]["disc_rate_isolated"]), pct(b["scocen"]["disc_rate_blended"])
    m["BlScoIn"], m["BlScoOut"] = pct(b["scocen"]["blended_frac_in_overdensities"]), pct(b["scocen"]["blended_frac_outside"])
    m["BlOriIn"], m["BlOriOut"] = pct(b["orion"]["blended_frac_in_overdensities"]), pct(b["orion"]["blended_frac_outside"])
    m["BlRad"], m["BlDmag"] = i0(R["radius_arcsec"]), i0(R["dmag"])
    claims["blending inflates the WISE disc flag in Sco-Cen"] = b["scocen"]["disc_rate_blended"] > b["scocen"]["disc_rate_isolated"]
    claims["blended stars are not commoner in overdensities"] = all(
        b[r]["blended_frac_in_overdensities"] <= b[r]["blended_frac_outside"] for r in ("scocen", "orion"))
    bg = R["background"]
    rr = bg["orion"]["bg_err"]["disc_rate_by_tercile"]
    m["BgLo"], m["BgMid"], m["BgHi"] = pct(rr[0]), pct(rr[1]), pct(rr[2])
    m["SpLo"], m["SpLoN"] = i0(bg["spitzer_recovery"]["low"][0]), i0(bg["spitzer_recovery"]["low"][1])
    m["SpHi"], m["SpHiN"] = i0(bg["spitzer_recovery"]["high"][0]), i0(bg["spitzer_recovery"]["high"][1])
    test(m, "Bg", bg["orion_groups_strat_bg_err"])
    test(m, "BgLow", bg["orion_groups_low_bg_err"])
    ra = bg["orion"]["a0"]
    m["AzLo"], m["AzMid"], m["AzHi"] = (pct(x) for x in ra["disc_rate_by_tercile"])
    m["AzRho"] = f"{ra['spearman_lambda_within_groups']:+.2f}"
    test(m, "Ext", F["extinction"]["map_a0_le_1.0"])
    claims["WISE sensitivity does not fall with background (high-bg recovery >= low-bg)"] = (
        bg["spitzer_recovery"]["high"][0] / bg["spitzer_recovery"]["high"][1] >= bg["spitzer_recovery"]["low"][0] / bg["spitzer_recovery"]["low"][1])
    claims["signal survives low extinction (CI below 1)"] = F["extinction"]["map_a0_le_1.0"]["or_ci95"][1] < 1

    ap = A["age_proxy"]
    m["AgY"], m["AgM"], m["AgO"] = (pct(x) for x in ap["disc_rate_by_age_tercile"])
    m["AgRho"], m["AgRhoP"] = f"{ap['spearman_lambda_dM_within_groups']:+.2f}", f2(ap["p"])
    test(m, "AgS", A["orion_age_strata"])
    test(m, "AgG", A["orion_gspphot_age_strata"])
    for nm, t in (("youngest", "Y"), ("middle", "M"), ("oldest", "O")):
        odds(m, f"AgT{t}", A[f"orion_{nm}_tercile"])
    claims["photometric age proxy: disc rate falls with age"] = (
        ap["disc_rate_by_age_tercile"][0] > ap["disc_rate_by_age_tercile"][1] > ap["disc_rate_by_age_tercile"][2])
    sl = SA["age_logg"]
    m["LgN"], m["LgNd"] = i0(sl["check"]["n"]), i0(sl["check"]["n_disc"])
    m["LgY"], m["LgM"], m["LgO"] = (pct(x) for x in sl["check"]["disc_rate_young_mid_old"])
    m["LgDm"] = f"{sl['check']['spearman_with_photometric_dM']:+.2f}"
    m["LgRho"], m["LgRhoP"] = f"{sl['check']['spearman_lambda_within_groups']:+.2f}", pval(sl["check"]["p_lambda"])
    sli = SA["age_li"]
    m["LiN"], m["LiRho"], m["LiRhoP"] = i0(sli["check"]["n"]), f"{sli['check']['spearman_lambda_within_groups']:+.2f}", pval(sli["check"]["p_lambda"])
    c = sl["covariate"]
    m["LgCovN"], m["LgCovNd"] = i0(c["n"]), i0(c["n_disc"])
    m["LgAlone"], m["LgWith"] = f2(c["or_lambda_alone"]), f2(c["or_lambda"])
    m["LgWithLo"], m["LgWithHi"] = f2(c["or_lambda_ci95"][0]), f2(c["or_lambda_ci95"][1])
    sx = SA["simex_age_logg"]
    m["SxSd"] = f3(sx["indicator_sd"])
    m["SxOR"], m["SxLo"], m["SxHi"] = (f2(sx["sigma_u_0.15"]["extrapolated_odds"]), f2(sx["sigma_u_0.15"]["ci95"][0]),
                                       f2(sx["sigma_u_0.15"]["ci95"][1]))
    m["SxRel"] = f2(sx["sigma_u_0.15"]["reliability"])
    claims.update({
        "log g age: disc rate falls with age": sl["check"]["disc_rate_young_mid_old"][0] > sl["check"]["disc_rate_young_mid_old"][2],
        "dense parts older (log g and Li, p < 0.01)": sl["check"]["spearman_lambda_within_groups"] > 0 and sl["check"]["p_lambda"] < 0.01
                                                      and sli["check"]["spearman_lambda_within_groups"] > 0 and sli["check"]["p_lambda"] < 0.01,
        "SIMEX leaves the density effect below 1": sx["sigma_u_0.15"]["ci95"][1] < 1 and sx["sigma_u_0.10"]["ci95"][1] < 1,
        "SIMEX path flat (within 0.02)": max(sx["sigma_u_0.15"]["path_odds"]) - min(sx["sigma_u_0.15"]["path_odds"]) < 0.02,
    })

    m["FuvN"] = i0(F["radiation"]["n_fuv"])
    m["FuvAnRho"], m["FuvAnOff"] = f2(FF["anania_g0_3d"]["spearman"]), f"{FF['anania_g0_3d']['median_offset_dex']:+.2f}"
    m["FuvProjOff"] = f"{FF['anania_g0_proj']['median_offset_dex']:+.2f}"
    m["FuvHot"] = i0(FF["n_sources_dr4"])
    m["FuvLit"] = i0(len(FF["literature_sources"]))
    m["FuvLitShare"] = pct0(FF["literature_share_of_lfuv"])
    m["FuvMed"] = i0(10 ** FF["g0_3d_log_percentiles_5_50_95"][1])
    m["FuvAbove"] = pct0(FF["g0_3d_frac_above_100"])
    jb = FF["g0_3d"]["base"]
    m["FuvJL"], m["FuvJLlo"], m["FuvJLhi"] = f2(jb["joint_or_lambda"]), f2(jb["joint_or_lambda_ci95"][0]), f2(jb["joint_or_lambda_ci95"][1])
    m["FuvJF"], m["FuvJFlo"], m["FuvJFhi"] = f2(jb["joint_or_fuv"]), f2(jb["joint_or_fuv_ci95"][0]), f2(jb["joint_or_fuv_ci95"][1])
    ja = FF["g0_3d"]["age"]
    m["FuvAJL"], m["FuvAJF"] = f2(ja["joint_or_lambda"]), f2(ja["joint_or_fuv"])
    m["FuvAJFlo"], m["FuvAJFhi"] = f2(ja["joint_or_fuv_ci95"][0]), f2(ja["joint_or_fuv_ci95"][1])
    claims.update({
        "our FUV agrees with Anania (Spearman > 0.7)": FF["anania_g0_3d"]["spearman"] > 0.7,
        "Lambda keeps its effect with FUV in the model": jb["joint_or_lambda_ci95"][1] < 1 and ja["joint_or_lambda_ci95"][1] < 1,
        "FUV goes with more discs, not fewer": jb["joint_or_fuv"] > 1,
        "most stars weakly irradiated (median < 20 G0)": 10 ** FF["g0_3d_log_percentiles_5_50_95"][1] < 20,
    })

    test(m, "CellAll", SC["all_cells_2deg"])
    test(m, "CellNamed", SC["named_cells_2deg"])
    for k, t in (("1.0", "One"), ("2.0", "Two"), ("4.0", "Four"), ("8.0", "Eight")):
        odds(m, f"Sc{t}", SC["scale"][k])
        m[f"Sc{t}N"] = i0(SC["scale"][k]["n"])
        m[f"Var{t}"] = pct0(SC["variance"][k]["frac_within_cell"])
    claims.update({
        "the cell null came from the field stars (named-only cells point below 1)":
            SC["named_cells_2deg"]["odds_ratio_per_lambda"] < 1 and SC["all_cells_2deg"]["or_ci95"][0] < 1 < SC["all_cells_2deg"]["or_ci95"][1],
        "Lambda varies within cells (> 50% of variance within 1-deg cells)": SC["variance"]["1.0"]["frac_within_cell"] > 0.5,
        "trend at every scale (all point estimates below 0.9)": all(SC["scale"][k]["odds_ratio_per_lambda"] < 0.9 for k in SC["scale"]),
    })

    # ---- review: sky-block bootstrap, disc type, noise in Lambda*
    for reg, t in (("upper_sco", "US"), ("orion", "Ori")):
        for size, st_ in (("1.0", "One"), ("2.0", "Two")):
            r = RV["block"][reg][size]
            m[f"Blk{t}{st_}lo"], m[f"Blk{t}{st_}hi"] = f2(r["ci95"][0]), f2(r["ci95"][1])
            m[f"Blk{t}{st_}Nb"] = i0(r["n_blocks"])
    m["BlkOriOneAbove"] = f"{RV['block']['orion']['1.0']['frac_above_1']:.3f}"
    m["NBoot"] = i0(RV["block"]["orion"]["1.0"]["n_boot"])
    m["MedRho"] = f"{RV['orion_lam_med']['corr_single_vs_median']:.2f}"
    m["NDraws"] = i0(drv.N_DRAWS)
    test(m, "USFull", RV["upper_sco_full"])
    test(m, "USMed", RV["upper_sco_lam_med"])
    test(m, "OriMed", RV["orion_lam_med"])
    fig = RV["figure"]["orion"]
    m["FigOriLo"], m["FigOriHi"] = pct(fig[0]["frac"]), pct(fig[-1]["frac"])
    m["FigOriExp"] = pct(np.mean([q["expected"] for q in fig]))
    claims.update({
        "sky-block bootstrap: Orion interval below 1 at 1 and 2 deg":
            all(RV["block"]["orion"][k]["ci95"][1] < 1 for k in ("1.0", "2.0")),
        "sky-block bootstrap: Upper Sco interval includes 1 at 1 and 2 deg":
            all(RV["block"]["upper_sco"][k]["ci95"][0] < 1 < RV["block"]["upper_sco"][k]["ci95"][1] for k in ("1.0", "2.0")),
        "sky-block bootstrap: Orion interval within 0.05 of the model interval":
            abs(RV["block"]["orion"]["1.0"]["ci95"][0] - ori["or_ci95"][0]) < 0.05 and abs(RV["block"]["orion"]["1.0"]["ci95"][1] - ori["or_ci95"][1]) < 0.05,
        "Upper Sco full discs only: no effect": RV["upper_sco_full"]["or_ci95"][0] < 1 < RV["upper_sco_full"]["or_ci95"][1],
        "resampled Lambda*: Orion below 1, Upper Sco includes 1":
            RV["orion_lam_med"]["or_ci95"][1] < 1 and RV["upper_sco_lam_med"]["or_ci95"][0] < 1 < RV["upper_sco_lam_med"]["or_ci95"][1],
        "Orion figure: densest bin below the expected fraction, sparsest above":
            fig[-1]["frac"] < np.mean([q["expected"] for q in fig]) < fig[0]["frac"],
    })

    bad = [k for k, v in claims.items() if not v]
    if bad:
        raise SystemExit("claims that no longer hold:\n  " + "\n  ".join(bad))
    m["NClaims"] = i0(len(claims))
    paper = Path(os.environ.get("LODESTAR_PAPER", ROOT.parent / "lodestar-paper")) / "disc-environment"
    if not paper.is_dir():
        raise SystemExit(f"no manuscript directory at {paper}")
    out = ["% Generated by scripts/disc_paper_numbers.py in the lodestar repository -- do not edit by hand."]
    out += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(m.items())]
    (paper / "numbers.tex").write_text("\n".join(out) + "\n")
    print(f"wrote {paper / 'numbers.tex'} ({len(m)} macros); {len(claims)} claims hold")


if __name__ == "__main__":
    main()
