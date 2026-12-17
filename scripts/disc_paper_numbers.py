"""
Numbers for the disc-environment paper: data/numbers_disc.tex.

Reads the result files of the disc-environment analysis -- disc_validation,
wise_discs, disc_density, disc_robustness, disc_age, disc_fuv, disc_fuv_full,
disc_specage, disc_scale -- and writes disc-aa/numbers.tex in the
manuscript repository, after checking the claims the text makes. No number
in that paper is typed by hand.

    python scripts/disc_paper_numbers.py

If a manuscript checkout exists (the directory in LODESTAR_PAPER, or
../lodestar-paper next to this repository), the macros are also copied to its
disc-aa/numbers.tex, the rewrite for A&A.
"""
import json
import os
from pathlib import Path

import numpy as np

from lodestar.paths import DATA, ROOT

import disc_age_env as dae
import disc_review as drv
import disc_traceback as dtb
import dr4_compare as dc


def load(name):
    return json.loads((DATA / name).read_text())


def f1(x): return f"{x:.1f}"
def f2(x): return f"{x:.2f}"
def f3(x): return f"{x:.3f}"
def i0(x): return f"{int(round(x))}"
def pct(x): return f"{100 * x:.1f}"
def pct0(x): return f"{100 * x:.0f}"


def sci(p):
    """A p-value for math mode: 0.011, or 4\\times10^{-5} below 0.001."""
    if p >= 0.001:
        return f"{p:.2g}"
    e = int(np.floor(np.log10(p)))
    return f"{p / 10 ** e:.1f}\\times10^{{{e}}}"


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


def ck(m, tag, r):
    """N, discs, permutation p and odds of a compact test record (disc_checks.py)."""
    m[f"{tag}N"], m[f"{tag}Nd"] = i0(r["n"]), i0(r["n_disc"])
    if "p_perm" in r:
        m[f"{tag}P"] = pval(r["p_perm"])
    odds(m, tag, r)


class Macros(dict):
    """The paper's macros; a name may be set twice only to the same value, so two quantities cannot share one."""
    def __setitem__(self, k, v):
        if k in self and self[k] != v:
            raise SystemExit(f"macro \\{k} defined twice: {self[k]!r} and {v!r}")
        super().__setitem__(k, v)


def main():
    V, W = load("results_disc_validation.json"), load("results_wise_discs.json")
    D, R, A = load("results_disc_density.json"), load("results_disc_robustness.json"), load("results_disc_age.json")
    F, FF = load("results_disc_fuv.json"), load("results_disc_fuv_full.json")
    SA, SC = load("results_disc_specage.json"), load("results_disc_scale.json")
    RV = load("results_disc_review.json")
    AE, GE = load("results_disc_age_env.json"), load("results_disc_ges.json")
    TB = load("results_disc_traceback.json")
    GN, PO = load("results_disc_generations.json"), load("results_disc_populations.json")
    OG = load("results_disc_origins.json")
    SP = load("results_disc_spectra.json")
    CK = load("results_disc_checks.json")
    IE, IP, IF = load("results_inv_environment.json"), load("results_inv_populations.json"), load("results_inv_followups.json")
    m, claims = Macros(), {}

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
        "delta Sco: WISE shows a larger gap than Luhman & Esplin (at least 1.5 times, and > 5 points)":
            (gW["frac_det"] - gW["frac_undet"]) > max(0.05, 1.5 * abs(gL["frac_det"] - gL["frac_undet"])),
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
    # the proxy without GSP-Phot reddening (disc_dm_recheck.py)
    DMR = load("results_disc_dm_recheck.json")
    rd, vv = DMR["reddening"], DMR["versions"]
    gsp, raw = vv["GSP-Phot (paper)"], vv["uncorrected"]
    m["AgEgsp"], m["AgEiso"] = f2(rd["median_ebprp_gspphot"]), f2(rd["median_ebprp_isochrone"])
    m["AgRhoRaw"] = f"{raw['Q4_lambda_dM']['rho']:+.2f}"
    m["AgLgRho"] = f"{DMR['validation']['GSP-Phot (paper)']['age_logg']['rho']:+.2f}"
    m["AgLgRhoRaw"] = f"{DMR['validation']['uncorrected']['age_logg']['rho']:+.2f}"
    m["AgIsoSlopeLo"], m["AgIsoSlopeHi"] = f1(DMR["isochrone_slopes"]["2.0"]["median"]), f1(DMR["isochrone_slopes"]["8.0"]["median"])
    m["AgRext"] = f1(DMR["R"])
    m["AgSORRaw"], m["AgSORRawlo"], m["AgSORRawhi"] = f2(raw["Q2_age_stratum"]["or_"]), f2(raw["Q2_age_stratum"]["ci"][0]), f2(raw["Q2_age_stratum"]["ci"][1])
    claims.update({
        "dM recheck: GSP-Phot reddening exceeds the isochrone fit by more than 0.5 mag (median E(BP-RP))":
            rd["median_ebprp_gspphot"] - rd["median_ebprp_isochrone"] > 0.5,
        "dM recheck: the paper's proxy is reproduced (age-stratified odds and Spearman within 0.01)":
            abs(gsp["Q2_age_stratum"]["or_"] - A["orion_age_strata"]["odds_ratio_per_lambda"]) < 0.01
            and abs(gsp["Q4_lambda_dM"]["rho"] - ap["spearman_lambda_dM_within_groups"]) < 0.01,
        "dM recheck: without extinction correction the proxy tracks log g about as well (rho > 0.25, within 0.1)":
            DMR["validation"]["uncorrected"]["age_logg"]["rho"] > 0.25
            and abs(DMR["validation"]["uncorrected"]["age_logg"]["rho"] - DMR["validation"]["GSP-Phot (paper)"]["age_logg"]["rho"]) < 0.1,
        "dM recheck: without correction the age-stratified odds stay below 1 (upper limit < 1)": raw["Q2_age_stratum"]["ci"][1] < 1,
        "dM recheck: without correction the gradient with density stays weak (|rho| < 0.2)": abs(raw["Q4_lambda_dM"]["rho"]) < 0.2,
    })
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

    # ---- age or environment: the age budget (disc_age_env.py) and Gaia-ESO ages (disc_ges.py)
    AB = AE["age_budget"]
    m["AbTau"], m["AbTauLo"], m["AbTauHi"] = f1(dae.TAUS[1]), f1(dae.TAUS[0]), f1(dae.TAUS[2])
    m["AbConvG"], m["AbConvM"] = f1(dae.CONV["age_logg"][0]), f1(dae.CONV["dM"][0])
    m["AbConvGLo"], m["AbConvGHi"] = f1(dae.CONV["age_logg"][1][0]), f1(dae.CONV["age_logg"][1][1])
    m["EncM"] = f"{dae.M_TOT:g}"
    for ind, t in (("age_logg", "Lg"), ("dM", "Ph")):
        r = AB[ind]
        gr, L = r["gradient"], r["literature"]
        m[f"Ab{t}N"] = i0(gr["n"])
        m[f"Ab{t}Slope"], m[f"Ab{t}SlopeLo"], m[f"Ab{t}SlopeHi"] = f"{gr['slope']:+.3f}", f"{gr['ci95'][0]:+.3f}", f"{gr['ci95'][1]:+.3f}"
        m[f"Ab{t}SlopeNd"] = f"{gr['slope_discless_only']:+.3f}"
        m[f"Ab{t}Dt"] = f"{L['dlogt_per_lambda']:.3f}"
        m[f"Ab{t}Pct"] = pct0(10 ** L["dlogt_per_lambda"] - 1)
        m[f"Ab{t}Imp"], m[f"Ab{t}ImpLo"], m[f"Ab{t}ImpHi"] = f2(L["implied_or"]), f2(L["implied_or_ci95"][0]), f2(L["implied_or_ci95"][1])
        m[f"Ab{t}ImpMin"], m[f"Ab{t}ImpMax"] = f2(L["implied_or_range"][0]), f2(L["implied_or_range"][1])
        m[f"Ab{t}Share"], m[f"Ab{t}ShareHi"] = pct0(L["share_of_signal"]), pct0(L["share_ci95"][1])
        m[f"Ab{t}NeedX"] = f1(L["needed_over_measured"])
    m["AbNeed"] = f"{AB['age_logg']['literature']['needed_dlogt_per_lambda']:.2f}"
    m["AbNeedPct"] = pct0(10 ** AB["age_logg"]["literature"]["needed_dlogt_per_lambda"] - 1)
    m["AbSens"] = f1(AB["dlogit_dlogt"]["2.5"])
    gam, li = GE["calibration"]["gamma"], GE["calibration"]["li"]
    m["GesCalGam"], m["GesCalGamErr"] = f"{gam['slope_per_dex']:.3f}", f"{gam['slope_err']:.3f}"
    m["GesNCal"] = i0(len(gam["clusters"]))
    m["GesN"], m["GesNTest"], m["GesNd"] = i0(GE["matched"]["n"]), i0(GE["matched"]["n_test"]), i0(GE["matched"]["n_disc"])
    for ind, t in (("age_gamma", "Gam"), ("age_li_ges", "Li")):
        r = GE[ind]
        m[f"Ges{t}Y"], m[f"Ges{t}M"], m[f"Ges{t}O"] = (pct(x) for x in r["disc_rate_young_mid_old"])
        m[f"Ges{t}N"] = i0(r["gradient"]["n"])
        m[f"Ges{t}Dt"], m[f"Ges{t}DtLo"], m[f"Ges{t}DtHi"] = (f"{x:+.2f}" for x in (r["dlogt_per_lambda"], *r["dlogt_ci95"]))
        m[f"Ges{t}Imp"], m[f"Ges{t}ImpLo"], m[f"Ges{t}ImpHi"] = f2(r["implied_or"]), f2(r["implied_or_ci95"][0]), f2(r["implied_or_ci95"][1])
        m[f"Ges{t}RhoLg"], m[f"Ges{t}RhoPh"] = f"{r['spearman_with_age_logg']:+.2f}", f"{r['spearman_with_dM']:+.2f}"
    test(m, "GesT", GE["age_gamma"]["density_test"])
    C = GE["combined"]
    m["CombDt"], m["CombErr"] = f"{C['mean']:.3f}", f"{C['err']:.3f}"
    m["CombImp"], m["CombImpLo"], m["CombImpHi"] = f2(C["implied_or"]), f2(C["implied_or_ci95"][0]), f2(C["implied_or_ci95"][1])
    m["CombShare"], m["CombShareLo"], m["CombShareHi"] = pct0(C["share"]), pct0(C["share_ci95"][0]), pct0(C["share_ci95"][1])
    m["CombChi"], m["CombDof"] = f1(C["chi2"]), i0(C["dof"])
    AD = AE["absolute_density"]
    T = AD["test_stars"]
    m["AdMed"], m["AdPNine"], m["AdMax"] = f1(T["niso_pct_5_50_95_99"][1]), f"{T['niso_pct_5_50_95_99'][3]:.0f}", f"{T['max_niso']:.0f}"
    m["AdMaxHi"] = f"{T['max_niso_max_completeness']:.0f}"
    m["AdThreeMed"] = f1(T["n3d_pct_5_50_95_99"][1])
    m["AdComp"], m["AdCompLo"], m["AdCompHi"] = i0(dae.COMPLETENESS), i0(dae.COMPLETENESS_RANGE[0]), i0(dae.COMPLETENESS_RANGE[1])
    m["AdMiss"] = f"{100 * (1 - 1 / T['completeness_needed_for_tidal_at_max']):.1f}"
    m["AdK"] = i0(dae.K_NN)
    E = AD["encounters"]
    m["EncB"], m["EncV"] = i0(E["b_au"]), f1(E["v_kms"])
    m["EncP"], m["EncPHi"], m["EncMax"] = f"{100 * E['p_densest_fifth']:.2f}", f"{100 * E['p_densest_fifth_max_completeness']:.2f}", f"{100 * E['p_max']:.1f}"
    m["EncDef"] = pct0(E["disc_deficit_densest_fifth"])
    for gg, t in (("$\\lambda$ Ori", "GLam"), ("25 Ori/OB1a", "GTwf"), ("ONC", "GOnc"), ("$\\sigma$ Ori", "GSig")):
        r = AD["groups"][gg]
        odds(m, t, r)
        m[f"{t}N"], m[f"{t}Nd"], m[f"{t}Dens"] = i0(r["n"]), i0(r["n_disc"]), f1(r["median_niso"])
    I = AD["interaction"]
    m["IntX"], m["IntXlo"], m["IntXhi"] = f1(I["or_ratio_per_dex"]), f1(I["or_ratio_per_dex_ci95"][0]), f1(I["or_ratio_per_dex_ci95"][1])
    MC = AD["model_compare"]
    rel, a2, a3 = MC["relative (Lambda*)"], MC["absolute (log2 n, 2D isotropic)"], MC["absolute (log2 n, 3D)"]
    m["LLRel"], m["LLAbsTwo"], m["LLAbsThree"] = f1(rel["loglike"]), f1(a2["loglike"]), f1(a3["loglike"])
    m["dLLTwo"], m["dLLThree"] = f1(rel["loglike"] - a2["loglike"]), f1(rel["loglike"] - a3["loglike"])
    for t, r in (("AbsTwo", a2), ("AbsThree", a3)):
        m[f"{t}OR"], m[f"{t}ORlo"], m[f"{t}ORhi"] = f2(r["or_per_unit"]), f2(r["or_ci95"][0]), f2(r["or_ci95"][1])
    import disc_ges as dg
    calname = {"Rho_Oph": ("$\\rho$~Oph", "wilking2008"), "Cha_I": ("Cha~I", "luhman2007"),
               "NGC6530": ("NGC~6530", "prisinzano2019"), "NGC2264": ("NGC~2264", "dahm2008"),
               "lam_Ori": ("$\\lambda$~Ori", "dolan2001"), "25_Ori": ("25~Ori", "briceno2019"),
               "gamma2_Vel": ("$\\gamma^2$~Vel", "jeffries2017")}
    m["GesCalList"] = ", ".join(f"{calname[c][0]} ({a:g}~Myr; \\citealt{{{calname[c][1]}}})" for c, a in dg.CAL.items())
    m["GesTeffLo"], m["GesTeffHi"], m["GesPThreeD"] = i0(dg.TEFF[0]), i0(dg.TEFF[1]), f1(dg.P3D)
    grpname = {"ONC": ("ONC", "hillenbrand1997"), "25 Ori/OB1a": ("25~Ori", "briceno2019"),
               "$\\lambda$ Ori": ("$\\lambda$~Ori", "dolan2001"), "$\\sigma$ Ori": ("$\\sigma$~Ori", "hernandez2007")}
    m["GroupAgeList"] = ", ".join(f"{grpname[g][0]} {a:g}~Myr \\citep{{{grpname[g][1]}}}" for g, a in dae.AGES.items())
    claims.update({
        "age: dense parts older by APOGEE log g and photometry (gradient intervals above 0)":
            AB["age_logg"]["gradient"]["ci95"][0] > 0 and AB["dM"]["gradient"]["ci95"][0] > 0,
        "age: log g and photometric gradients fall short of what is needed (by > 2x)":
            AB["age_logg"]["literature"]["needed_over_measured"] > 2 and AB["dM"]["literature"]["needed_over_measured"] > 2,
        "age: combined share of the signal below one half (upper 95% bound)": C["share_ci95"][1] < 0.5,
        "Gaia-ESO: both indicators track disc loss (disc rate falls young -> old)":
            all(GE[i]["disc_rate_young_mid_old"][0] > GE[i]["disc_rate_young_mid_old"][2] for i in ("age_gamma", "age_li_ges")),
        "Gaia-ESO: the gamma interval allows age to explain everything (implied interval spans the observed odds)":
            GE["age_gamma"]["implied_or_ci95"][0] < AB["observed_or"] < GE["age_gamma"]["implied_or_ci95"][1],
        "Gaia-ESO subsample: density effect below 1": GE["age_gamma"]["density_test"]["or_ci95"][1] < 1,
        "absolute density: every test star below 1e3 pc^-3 even at the largest completeness factor": T["max_niso_max_completeness"] < 1e3,
        "encounters: < 1% expected in the densest fifth, where > 50% of discs are missing":
            E["p_densest_fifth_max_completeness"] < 0.01 and E["disc_deficit_densest_fifth"] > 0.5,
        "groups: the effect is below 1 in the two sparsest groups (lambda Ori, 25 Ori)":
            AD["groups"]["$\\lambda$ Ori"]["or_ci95"][1] < 1 and AD["groups"]["25 Ori/OB1a"]["or_ci95"][1] < 1,
        "groups: the effect does not grow with group density (interaction interval includes 1, point above 1)":
            I["or_ratio_per_dex_ci95"][0] < 1 < I["or_ratio_per_dex_ci95"][1] and I["or_ratio_per_dex"] > 1,
        "relative density fits better than absolute density (2D and 3D)": rel["loglike"] > max(a2["loglike"], a3["loglike"]),
    })

    # ---- the DR4 traceback (disc_traceback.py) and the projection check
    m["TbN"], m["TbNrv"] = i0(TB["n"]), i0(TB["n_rv"])
    m["TbDref"] = i0(TB["reference_distance"])
    tags = {"ONC": "Onc", "25 Ori/OB1a": "Twf", "$\\lambda$ Ori": "Lam", "$\\sigma$ Ori": "Sig"}
    for gg, t in tags.items():
        r, mc = TB["group_sizes"][gg], TB["mc_t_min"][gg]
        m[f"Tb{t}Now"], m[f"Tb{t}Min"], m[f"Tb{t}Tmin"] = f1(r["size_now"]), f1(r["size_min"]), f1(r["t_min"])
        m[f"Tb{t}TminLo"], m[f"Tb{t}TminHi"] = f1(mc["range"][0]), f1(mc["range"][1])
    T = TB["test_stars"]
    m["TbNowMed"], m["TbAgeMed"], m["TbPeakMed"] = f1(T["n_now"][0]), f1(T["n_age"][0]), f1(T["n_peak"][0])
    m["TbAgeMax"], m["TbPeakMax"] = f"{T['n_age'][3]:.0f}", f"{T['n_peak'][3]:.0f}"
    m["TbPEncMax"], m["TbPEncTop"] = f"{100 * T['p_enc'][3]:.1f}", f"{100 * T['p_enc_densest_fifth']:.2f}"
    m["NMc"] = i0(dtb.N_MC)
    for name, t in (("Lambda*_2D now", "LamTwoNow"), ("Lambda*_2D at the group's age", "LamTwoAge"),
                    ("Lambda*_3D at the group's age", "LamThreeAge"), ("log2 density at the group's age", "DensAge"),
                    ("log2 largest density along the track", "DensPeak")):
        r = TB["disc_tests"][name]
        m[f"Tb{t}"], m[f"Tb{t}lo"], m[f"Tb{t}hi"] = f2(r["or_per_unit"]), f2(r["or_ci95"][0]), f2(r["or_ci95"][1])
        if name in TB["mc"]:
            m[f"Tb{t}McLo"], m[f"Tb{t}McHi"] = f2(TB["mc"][name]["or_range"][0]), f2(TB["mc"][name]["or_range"][1])
    PR = TB["projection"]
    m["PrErrD"], m["PrErrN"] = f"{PR['rel_plx_err_disc']:.3f}", f"{PR['rel_plx_err_none']:.3f}"
    m["PrRuweD"], m["PrRuweN"] = f"{PR['ruwe_disc']:.3f}", f"{PR['ruwe_none']:.3f}"
    m["PrRho"], m["PrRhoErr"] = f2(PR["rho_3d_2d"]), f"{PR['rho_3d_relerr']:+.2f}"
    J = PR["with_lambda2d"]
    m["PrJointOR"], m["PrJointORlo"], m["PrJointORhi"] = f2(J["or_lambda3d"]), f2(J["or_ci95"][0]), f2(J["or_ci95"][1])
    m["PrJointCoef"], m["PrJointSe"] = f"{J['coef_second']:+.2f}", f2(J["se_second"])
    E2 = PR["with_rel_plx_err"]
    m["PrErrOR"] = f2(E2["or_lambda3d"])
    test(m, "PrPrec", PR["precise_parallaxes"])
    lit = {"25 Ori/OB1a": 8.0, "$\\lambda$ Ori": 5.0}
    claims.update({
        "traceback: 25 Ori and lambda Ori contract (smallest size < 60% of today's)":
            all(TB["group_sizes"][g]["size_min"] < 0.6 * TB["group_sizes"][g]["size_now"] for g in lit),
        "traceback: 25 Ori and lambda Ori are smallest within 1.5 Myr of their literature ages":
            all(abs(TB["group_sizes"][g]["t_min"] - a) <= 1.5 for g, a in lit.items()),
        "traceback: sigma Ori does not contract": TB["group_sizes"]["$\\sigma$ Ori"]["t_min"] == 0.0,
        "traceback: no test star exceeds 1e3 pc^-3 at any time": T["frac_peak_above_1e3"] == 0.0,
        "traceback: encounters < 100 au below 1% for every test star": T["p_enc"][3] < 0.01,
        "traceback: no past density measure reproduces the effect (all point estimates >= 1)":
            all(TB["disc_tests"][n]["or_per_unit"] >= 1.0 for n in ("Lambda*_2D at the group's age", "Lambda*_3D at the group's age",
                                                                   "log2 density at the group's age", "log2 largest density along the track")),
        "projection: disc and discless stars have the same parallax errors and RUWE (within 2%)":
            abs(PR["rel_plx_err_disc"] - PR["rel_plx_err_none"]) < 0.02 and abs(PR["ruwe_disc"] - PR["ruwe_none"]) < 0.02,
        "projection: the effect holds for the more precise parallaxes": PR["precise_parallaxes"]["or_ci95"][1] < 1,
        "projection: Lambda*_2D adds nothing next to Lambda*_3D (coefficient within 2 sigma of 0)":
            abs(J["coef_second"]) < 2 * J["se_second"] and J["or_ci95"][1] < 1,
    })

    # ---- one generation or two? (disc_generations.py, disc_populations.py)
    Y = GN["young_tail"]
    for ind, t in (("age_li", "Li"), ("dM", "Ph")):
        r = Y[ind]
        m[f"Yt{t}N"] = i0(r["n"])
        m[f"Yt{t}OR"], m[f"Yt{t}ORlo"], m[f"Yt{t}ORhi"] = f2(r["young_fifth"]["or_per_lambda"]), f2(r["young_fifth"]["or_ci95"][0]), f2(r["young_fifth"]["or_ci95"][1])
        m[f"Yt{t}P"] = pval(r["young_fifth"]["p_perm"])
        m[f"Yt{t}Qten"], m[f"Yt{t}Qmed"] = f"{r['quantile_shift']['in_sd'][0]:+.2f}", f"{r['quantile_shift']['in_sd'][2]:+.2f}"
        m[f"Yt{t}Link"] = f2(GN["tail_link"][ind]["or_lambda_with_young"])
    VP = GN["velocity_populations"]
    G25, GON = VP["groups"]["25 Ori/OB1a"]["components"], VP["groups"]["ONC"]["components"]
    m["VcTwfColdW"], m["VcTwfColdS"], m["VcTwfHotS"] = pct0(G25["cold"]["weight"]), f2(G25["cold"]["sigma_kms"]), f2(G25["hot"]["sigma_kms"])
    m["VcOncColdS"], m["VcOncMidS"] = f2(GON["cold"]["sigma_kms"]), f2(GON["mid"]["sigma_kms"])
    for gg, t in (("25 Ori/OB1a", "Twf"), ("ONC", "Onc"), ("$\\sigma$ Ori", "Sig")):
        r = VP["cold_vs_hot"][gg]
        m[f"Vc{t}ColdN"], m[f"Vc{t}ColdD"], m[f"Vc{t}WarmN"], m[f"Vc{t}WarmD"] = i0(r["cold_n"]), i0(r["cold_discs"]), i0(r["hot_n"]), i0(r["hot_discs"])
        m[f"Vc{t}ColdF"], m[f"Vc{t}WarmF"] = pct(r["cold_discs"] / r["cold_n"]), pct(r["hot_discs"] / r["hot_n"])
        m[f"Vc{t}P"] = sci(r["fisher_p"])
        m[f"Vc{t}ColdLam"], m[f"Vc{t}WarmLam"] = f"{r['cold_lam_med']:+.1f}", f"{r['hot_lam_med']:+.1f}"
        for ind, ti in (("age_li", "Li"), ("age_logg", "Lg")):
            if ind in r:
                m[f"Vc{t}{ti}P"] = sci(r[ind]["mannwhitney_p"])
    for name, t in (("velocity components", "Strata"), ("hot and single components", "Warm"), ("cold components", "Cold")):
        r = VP["tests"][name]
        m[f"Vc{t}OR"], m[f"Vc{t}ORlo"], m[f"Vc{t}ORhi"] = f2(r["odds_ratio_per_lambda"]), f2(r["or_ci95"][0]), f2(r["or_ci95"][1])
        m[f"Vc{t}P"], m[f"Vc{t}N"] = pval(r["p_perm"]), i0(r["n"])
    m["VcRemoved"] = pct0(1 - np.log(VP["tests"]["velocity components"]["odds_ratio_per_lambda"]) / np.log(ori["odds_ratio_per_lambda"]))
    RV = PO["radial"]
    m["RvTwfColdSd"], m["RvTwfWarmSd"] = f2(RV["by_group"]["25 Ori/OB1a"]["cold"]["rv_sd"]), f2(RV["by_group"]["25 Ori/OB1a"]["hot"]["rv_sd"])
    m["RvTwfColdN"], m["RvTwfWarmN"] = i0(RV["by_group"]["25 Ori/OB1a"]["cold"]["n"]), i0(RV["by_group"]["25 Ori/OB1a"]["hot"]["n"])
    m["RvOncColdSd"], m["RvOncMidSd"] = f2(RV["by_group"]["ONC"]["cold"]["rv_sd"]), f2(RV["by_group"]["ONC"]["mid"]["rv_sd"])
    M3 = RV["mixtures"]["25 Ori/OB1a"]
    c3 = min(M3["components"], key=lambda c: c["sigma_kms"])
    m["ThreeTwfAgree"], m["ThreeTwfColdS"] = pct0(M3["agreement_cold"]), f2(c3["sigma_kms"])
    m["ThreeTwfColdN"], m["ThreeTwfColdD"] = i0(c3["n_test"]), i0(c3["discs"])
    m["ThreeOncAgree"] = pct0(RV["mixtures"]["ONC"]["agreement_cold"])
    L = PO["literature"]
    core = [r for r in L["table"] if r["group"] == "25 Ori/OB1a" and r["cluster"] in ("Briceno_1", "ASCC_20", "ASCC_21")]
    m["HrCoreN"], m["HrCoreD"] = i0(sum(r["n"] for r in core)), i0(sum(r["discs"] for r in core))
    dif = [r for r in L["table"] if r["group"] == "25 Ori/OB1a" and r["cluster"] == "diffuse"][0]
    m["HrTwfDifN"], m["HrTwfDifD"] = i0(dif["n"]), i0(dif["discs"])
    br = [r for r in L["table"] if r["cluster"] == "Briceno_1"][0]
    m["HrBriAge"] = f1(10 ** br["log_age"] / 1e6)
    n80 = [r for r in L["table"] if r["cluster"] == "NGC_1980"][0]
    m["HrNgcN"], m["HrNgcD"], m["HrNgcAge"] = i0(n80["n"]), i0(n80["discs"]), f1(10 ** n80["log_age"] / 1e6)
    od = L["clustered_vs_diffuse"]["ONC"]
    m["HrOncDifN"], m["HrOncDifD"], m["HrOncP"] = i0(od["diffuse_n"]), i0(od["diffuse_discs"]), f2(od["fisher_p"])
    A = L["across_clusters"]
    m["HrAcrossN"], m["HrAcrossRho"], m["HrAcrossP"] = i0(A["n"]), f"{A['spearman_disc_age']:+.2f}", f2(A["p_disc_age"])
    for name, t in (("named group x cluster label", "HrStrata"), ("diffuse stars only", "HrDif")):
        r = L["tests"][name]
        m[f"{t}OR"], m[f"{t}ORlo"], m[f"{t}ORhi"], m[f"{t}P"] = f2(r["odds_ratio_per_lambda"]), f2(r["or_ci95"][0]), f2(r["or_ci95"][1]), pval(r["p_perm"])
        m[f"{t}N"] = i0(r["n"])
    claims.update({
        "young tail: the youngest fifth by CIDA lithium avoids the dense parts (interval below 1)": Y["age_li"]["young_fifth"]["or_ci95"][1] < 1,
        "young tail: the lithium difference is larger at the young end than at the median":
            Y["age_li"]["quantile_shift"]["in_sd"][0] > Y["age_li"]["quantile_shift"]["in_sd"][2],
        "populations: the cold 25 Ori component is disc-poor (Fisher p < 0.01) and older by lithium and log g (p < 0.01)":
            VP["cold_vs_hot"]["25 Ori/OB1a"]["fisher_p"] < 0.01 and VP["cold_vs_hot"]["25 Ori/OB1a"]["age_li"]["mannwhitney_p"] < 0.01
            and VP["cold_vs_hot"]["25 Ori/OB1a"]["age_logg"]["mannwhitney_p"] < 0.01,
        "populations: the cold ONC component is disc-poorer (p < 0.05) and older by log g":
            VP["cold_vs_hot"]["ONC"]["fisher_p"] < 0.05 and VP["cold_vs_hot"]["ONC"]["age_logg"]["cold_median"] > VP["cold_vs_hot"]["ONC"]["age_logg"]["hot_median"],
        "populations: the cold components are cold in radial velocity too (sd below half the warm one)":
            RV["by_group"]["25 Ori/OB1a"]["cold"]["rv_sd"] < 0.5 * RV["by_group"]["25 Ori/OB1a"]["hot"]["rv_sd"]
            and RV["by_group"]["ONC"]["cold"]["rv_sd"] < 0.5 * RV["by_group"]["ONC"]["mid"]["rv_sd"],
        "populations: the 3D mixture of 25 Ori agrees with the sky-plane split for > 90% of stars": M3["agreement_cold"] > 0.9,
        "literature: the compact 25 Ori clusters (Briceno 1, ASCC 20, ASCC 21) have no discs": sum(r["discs"] for r in core) == 0,
        "literature: across Hunt & Reffert clusters, older ones have fewer discs (rho < 0, p < 0.05)": A["spearman_disc_age"] < 0 and A["p_disc_age"] < 0.05,
        "velocity-component strata weaken the effect (odds nearer 1, permutation p > 0.05)":
            VP["tests"]["velocity components"]["odds_ratio_per_lambda"] > ori["odds_ratio_per_lambda"] and VP["tests"]["velocity components"]["p_perm"] > 0.05,
        "the effect persists among the stars in no Hunt & Reffert cluster (interval below 1)": L["tests"]["diffuse stars only"]["or_ci95"][1] < 1,
    })

    # ---- how far populations explain it (disc_origins.py)
    GR = OG["granularity"]
    for kind, t in (("velocity", "Vel"), ("position", "Pos"), ("both", "Both")):
        for K, tk in (("2", "Two"), ("4", "Four"), ("6", "Six")):
            m[f"Gr{t}{tk}"], m[f"Gr{t}{tk}Sd"] = f2(GR[kind][K]["or_per_lambda"]), f2(GR[kind][K]["lambda_sd_within"])
    AG = OG["ages"]
    for gg, t in (("25 Ori/OB1a", "Twf"), ("ONC", "Onc")):
        a = AG[gg]
        m[f"Ag{t}TCold"] = f1(a["t_cold_myr"])
        x = a["age_logg"]
        m[f"Ag{t}Dt"], m[f"Ag{t}DtLo"], m[f"Ag{t}DtHi"] = f"{x['dlogt']:+.2f}", f"{x['ci95'][0]:+.2f}", f"{x['ci95'][1]:+.2f}"
        m[f"Ag{t}TWarm"] = f1(x["t_warm_myr"])
        m[f"Ag{t}PredLo"], m[f"Ag{t}PredHi"] = f1(x["predicted_ratio"]["2.5"]), f1(x["predicted_ratio"]["2.0"])
        m[f"Ag{t}Obs"], m[f"Ag{t}ObsLo"], m[f"Ag{t}ObsHi"] = f1(a["observed"]["ratio"]), f1(a["observed"]["ratio_ci95"][0]), f1(a["observed"]["ratio_ci95"][1])
    pr = AG["25 Ori/OB1a"]["dM_raw"]
    m["AgTwfPhDt"], m["AgTwfPhLo"], m["AgTwfPhHi"], m["AgTwfPhP"] = f"{pr['dlogt']:+.2f}", f"{pr['ci95'][0]:+.2f}", f"{pr['ci95'][1]:+.2f}", sci(pr["p"])
    O25 = OG["origin"]["25 Ori/OB1a"]
    m["ExRho"], m["ExP"] = f"{O25['spearman_r_vout']:+.2f}", sci(O25["p_r_vout"])
    m["ExAge"], m["ExOut"] = f1(O25["expansion_age_myr"]), pct0(O25["frac_moving_out"])
    m["ExTmin"], m["ExSepMin"], m["ExSepNow"] = f1(O25["t_min_separation"]), f1(min(O25["separation_pc"])), f1(O25["separation_pc"][0])
    m["ExWarmTmin"] = f1(O25["t_min_size"])
    m["ExVoutD"], m["ExVoutN"], m["ExVoutP"] = f2(O25["vout_disc_kms"]), f2(O25["vout_nodisc_kms"]), f2(O25["p_vout_disc"])
    m["ExOncRho"], m["ExOncP"] = f"{OG['origin']['ONC']['spearman_r_vout']:+.2f}", f2(OG["origin"]["ONC"]["p_r_vout"])
    RS = OG["residual"]
    W = RS["warm_test"]
    m["ResOR"], m["ResORlo"], m["ResORhi"], m["ResORage"] = f2(W["or_lambda"]), f2(W["or_ci95"][0]), f2(W["or_ci95"][1]), f2(W["or_lambda_with_age"])
    m["ResN"], m["ResNd"] = i0(W["n"]), i0(W["n_disc"])
    # the same residual test under four uncertainty assessments (disc_residual_check.py, made afterwards)
    RC = load("results_disc_residual_check.json")["hot, mid and single components"]
    m["RcBlkLo"], m["RcBlkHi"] = f2(RC["block_ci"][0]), f2(RC["block_ci"][1])
    m["RcPSlope"], m["RcPMean"] = f2(RC["p_perm_slope"]), f2(RC["p_perm_mean"])
    st_ = RC["strata"]
    dm_n = sum(x["n"] * x["dmean"] for x in st_) / sum(x["n"] for x in st_)
    dm_d = sum(x["discs"] * x["dmean"] for x in st_) / sum(x["discs"] for x in st_)
    m["RcDmStars"], m["RcDmDiscs"] = f"{dm_n:+.2f}", f"{dm_d:+.2f}"
    claims.update({
        "residual check: reproduces the residual odds and model interval": abs(RC["odds"] - W["or_lambda"]) < 0.005
            and abs(RC["model_ci"][0] - W["or_ci95"][0]) < 0.005 and abs(RC["model_ci"][1] - W["or_ci95"][1]) < 0.005,
        "residual check: odds-based permutation p < 0.05, mean-difference permutation p > 0.3":
            RC["p_perm_slope"] < 0.05 and RC["p_perm_mean"] > 0.3,
        "residual check: the block interval is wider than the model interval and reaches about one (upper end >= 0.995)":
            RC["block_ci"][1] >= 0.995 and RC["block_ci"][0] < RC["model_ci"][0],
        "residual check: weighted by discs the mean difference is over twice that weighted by stars": abs(dm_d) > 2 * abs(dm_n),
    })

    # ---- checks made for the referee report (disc_referee.py)
    RF = load("results_disc_referee.json")
    RR = RF["residual"]
    a_, w_, l_ = RR["all"], RR["without lambda Ori"], RR["lambda Ori only"]
    m["RfResOR"], m["RfResBlkLo"], m["RfResBlkHi"] = f2(a_["odds"]), f2(a_["block_ci"][0]), f2(a_["block_ci"][1])
    m["RfResBlkP"] = f"{a_['block_p']:.3f}"
    m["RfResNboot"] = f"{a_['n_boot']:,}".replace(",", "\\,")
    m["RfNoLamOR"], m["RfNoLamLo"], m["RfNoLamHi"], m["RfNoLamP"] = f2(w_["odds"]), f2(w_["block_ci"][0]), f2(w_["block_ci"][1]), f2(w_["block_p"])
    m["RfNoLamN"], m["RfNoLamNd"] = i0(w_["n"]), i0(w_["n_disc"])
    m["RfLamOnlyOR"], m["RfLamOnlyLo"], m["RfLamOnlyHi"] = f2(l_["odds"]), f2(l_["model_ci"][0]), f2(l_["model_ci"][1])
    m["RfLamOnlyN"], m["RfLamOnlyNd"] = i0(l_["n"]), i0(l_["n_disc"])
    AS = RR["age_structure"]
    m["RfAgeShare"], m["RfAgeShareLo"], m["RfAgeShareHi"] = pct0(AS["share"]), pct0(AS["share_ci95"][0]), pct0(AS["share_ci95"][1])
    m["RfAgeDt"], m["RfAgeDtErr"], m["RfAgeNeed"] = f"{AS['mean_dlogt']:+.3f}", f"{AS['err_dlogt']:.3f}", f"{AS['needed_dlogt']:+.3f}"
    m["RfAgeNeedX"] = f"{AS['needed_dlogt'] / AS['mean_dlogt']:.0f}"
    for ind, tg in (("age_logg", "Lg"), ("dM", "Ph"), ("age_gamma", "Gam")):
        e_ = AS["estimates"][ind]
        m[f"RfAge{tg}Dt"], m[f"RfAge{tg}Err"], m[f"RfAge{tg}N"] = f"{e_['dlogt']:+.3f}", f"{e_['err']:.3f}", i0(e_["n"])
    RJ = RF["joint"]
    m["RfJN"], m["RfJNg"] = f"{RJ['n']:,}".replace(",", "\\,"), i0(RJ["n_groups"])
    for key, tg in (("L1 vs M0", "Lone"), ("T1 vs M0", "Tone"), ("T1 vs L1", "TvL"), ("L3 vs L1", "LthreeL"), ("T3 vs T1", "TthreeT")):
        for reg, rt in (("all", ""), ("Taurus", "Tau"), ("Orion", "Ori"), ("Sco-Cen", "Sc")):
            c_ = RJ["compare"][key][reg]
            m[f"RfJ{tg}{rt}"] = f"{c_['delta']:+.1f}"
            m[f"RfJ{tg}{rt}Lo"], m[f"RfJ{tg}{rt}Hi"] = f"{c_['boot_ci'][0]:+.1f}", f"{c_['boot_ci'][1]:+.1f}"
    m["RfTauMyr"], m["RfTauLo"], m["RfTauHi"] = f1(RJ["tau_myr"]["tau"]), f1(RJ["tau_myr"]["ci95"][0]), f1(RJ["tau_myr"]["ci95"][1])
    TF = RJ["taurus_fraction_of_orion"]
    m["RfTauFrac"], m["RfTauFracLo"], m["RfTauFracHi"] = f"{TF['frac']:+.2f}", f"{TF['ci95'][0]:+.2f}", f2(TF["ci95"][1])
    LD = RF["lambda"]["group x colour x G"]
    G_ = LD["gains"]
    for k_, tg in (("lam", "Lam"), ("dist", "Dist"), ("cold", "Cold"), ("lam+dist", "LamDist"), ("dist+cold", "DistCold"), ("lam+dist+cold", "All")):
        m[f"RfDc{tg}"] = f"{G_[k_]:+.1f}"
    m["RfDcLamSe"] = f1(LD["se"]["lam"])
    m["RfDcLamUnique"] = f"{LD['lam_unique']:+.1f}"
    m["RfDcDistShare"] = pct0(1 - LD["lam_unique"] / G_["lam"])
    m["RfDcOddsAlone"], m["RfDcOddsDist"] = f2(LD["odds_lam_alone"]), f2(LD["odds_lam_with_dist"])
    LC = RF["lambda"]["velocity component x colour x G"]
    m["RfDcCompLam"], m["RfDcCompUnique"] = f"{LC['gains']['lam']:+.1f}", f"{LC['lam_unique']:+.1f}"
    CE = RF["minor"]["census"]
    m["RfCenAny"], m["RfCenFull"], m["RfCenOther"], m["RfCenNOther"] = pct0(CE["any_recall"]), pct0(CE["full_recall"]), pct0(CE["other_recall"]), i0(CE["n_other"])
    SA = RF["minor"]["scocen_ages"]
    meds = [v["median"] for v in SA.values()]
    m["RfAgeRatLo"], m["RfAgeRatHi"] = f2(min(meds)), f2(max(meds))
    m["RfAgeRatMax"] = f1(max(v["hi"] for v in SA.values()))
    UMr = load("results_disc_unified.json")
    UL = UMr["loso"]["Upper Sco"]["age"]
    m["RfUsAge"], m["RfUsAgeSe"] = f"{UL['delta']:+.1f}", f1(UL["se"])
    m["RfUsAgeLo"], m["RfUsAgeHi"] = f"{UL['boot_ci'][0]:+.1f}", f"{UL['boot_ci'][1]:+.1f}"
    ua = UMr["fits"]["Upper Sco"]["A"]["age_odds_per_dex"]
    m["RfUsAgeTwo"], m["RfUsAgeTwoLo"], m["RfUsAgeTwoHi"] = (f2(x ** np.log10(2)) for x in ua)
    claims.update({
        "referee: preferred residual statistic, block p between 0.01 and 0.1 (marginal)": 0.01 < a_["block_p"] < 0.1,
        "referee: without lambda Ori the residual vanishes (block interval contains 1, p > 0.1); lambda Ori alone excludes 1":
            w_["block_ci"][0] < 1 < w_["block_ci"][1] and w_["block_p"] > 0.1 and l_["model_ci"][1] < 1,
        "referee: age structure within the warm components could produce under half of the residual (95% upper bound)":
            AS["share_ci95"][1] < 0.5,
        "referee: joint model, one e-folding time predicts better than no age and as well as separate rates":
            RJ["compare"]["T1 vs M0"]["all"]["boot_ci"][0] > 0 and RJ["compare"]["T3 vs T1"]["all"]["boot_ci"][0] < 0 < RJ["compare"]["T3 vs T1"]["all"]["boot_ci"][1],
        "referee: joint model, separate log-age slopes add nothing significant over one":
            RJ["compare"]["L3 vs L1"]["all"]["boot_ci"][0] < 0,
        "referee: the exponential form improves Taurus over a shared log-age slope (interval above 0)":
            RJ["compare"]["T1 vs L1"]["Taurus"]["boot_ci"][0] > 0,
        "referee: a shared log-age slope makes Taurus worse (interval below 0)": RJ["compare"]["L1 vs M0"]["Taurus"]["boot_ci"][1] < 0,
        "referee: the shared e-folding time includes Mamajek's 2.5 Myr": RJ["tau_myr"]["ci95"][0] < 2.5 < RJ["tau_myr"]["ci95"][1],
        "referee: Taurus's own slope excludes Orion's at full strength (upper bound of the fraction < 1)": TF["ci95"][1] < 1,
        "referee: distance from the centre and the cold flag carry at least Lambda*'s held-out gain": G_["dist+cold"] >= G_["lam"],
        "referee: Lambda* beyond distance keeps under half of its gain": LD["lam_unique"] < 0.5 * G_["lam"],
        "referee: WISE recall of full discs above that of all discs": CE["full_recall"] > CE["any_recall"],
        "referee: Upper Sco deep census, age does not predict unseen subgroups (subgroup interval contains 0)":
            UL["boot_ci"][0] < 0 < UL["boot_ci"][1],
    })
    grads = [x for g in RS["gradients"].values() for x in g.values()]
    m["ResRhoMax"] = f2(max(abs(x["spearman"]) for x in grads))
    obs_in = lambda a, lo, hi: a["observed"]["ratio_ci95"][0] <= lo and hi <= a["observed"]["ratio_ci95"][1] * 1.0001
    claims.update({
        "ages: the cold components of 25 Ori and the ONC are older by log g (interval above 0)":
            all(AG[g]["age_logg"]["ci95"][0] > 0 for g in ("25 Ori/OB1a", "ONC")),
        "ages: the predicted warm/cold disc ratio (tau 2-2.5 Myr) lies within the observed interval for 25 Ori and the ONC":
            all(AG[g]["observed"]["ratio_ci95"][0] <= AG[g]["age_logg"]["predicted_ratio"]["2.5"] and
                AG[g]["age_logg"]["predicted_ratio"]["2.0"] <= AG[g]["observed"]["ratio_ci95"][1] for g in ("25 Ori/OB1a", "ONC")),
        "ages: photometry on clear sightlines also finds the cold 25 Ori component older (p < 0.05)": pr["p"] < 0.05 and pr["dlogt"] > 0,
        "origin: the warm 25 Ori stars stream out of the cold cluster (Spearman > 0.5, > 90% moving out)":
            O25["spearman_r_vout"] > 0.5 and O25["p_r_vout"] < 1e-10 and O25["frac_moving_out"] > 0.9,
        "origin: traced back, the warm population sat on the cold cluster (within 5 pc) 7-10 Myr ago":
            min(O25["separation_pc"]) < 5 and 7 <= O25["t_min_separation"] <= 10,
        "origin: the warm population left the cluster earlier than its log g age (born on the move)":
            O25["expansion_age_myr"] > AG["25 Ori/OB1a"]["age_logg"]["t_warm_myr"] and O25["t_min_separation"] > AG["25 Ori/OB1a"]["age_logg"]["t_warm_myr"],
        "origin: warm stars with discs do not move out faster (p > 0.1)": O25["p_vout_disc"] > 0.1,
        "granularity: the first velocity split weakens the effect more than the first position split":
            GR["velocity"]["2"]["or_per_lambda"] > GR["position"]["2"]["or_per_lambda"],
        "granularity: finer velocity splits do not remove the effect (odds 0.65-0.85 for K = 2-6)":
            all(0.65 <= GR["velocity"][str(K)]["or_per_lambda"] <= 0.85 for K in range(2, 7)),
        "residual: within the warm populations the effect remains (interval below 1) and an age covariate barely moves it":
            W["or_ci95"][1] < 1 and abs(W["or_lambda_with_age"] - W["or_lambda"]) < 0.05,
        "residual: no age gradient with Lambda* within the warm populations (all p > 0.05)": all(x["p"] > 0.05 for x in grads),
    })

    # ---- more spectra (disc_spectra.py)
    V = SP["validation"]
    for ind, t in (("dr4_logg_res", "Dr"), ("galah_logg", "Gal"), ("lamost_m_logg", "Lm"), ("apogee17_logg", "Ap")):
        r = V[ind]
        m[f"Sp{t}N"] = i0(r["n"])
        m[f"Sp{t}Y"], m[f"Sp{t}O"] = pct(r["disc_rate_young_mid_old"][0]), pct(r["disc_rate_young_mid_old"][2])
        m[f"Sp{t}Rho"] = f"{r['rho_age_logg']:+.2f}"
    m["SpGalLiRho"] = f"{V['galah_li']['rho_age_logg']:+.2f}"
    CW = SP["cold_vs_warm"]["25 Ori/OB1a"]
    for ind, t in (("galah_logg", "Gal"), ("apogee17_logg", "Ap"), ("dr4_logg_res", "Dr")):
        m[f"SpCw{t}P"] = sci(CW[ind]["p"])
    WW = SP["within_warm"]
    for ind, t in (("dr4_logg_res", "Dr"), ("age_comb", "Comb"), ("age_logg", "Ap"), ("apogee17_logg", "ApSev"), ("galah_logg", "Gal")):
        r = WW[ind]
        m[f"SpWw{t}N"], m[f"SpWw{t}Nd"] = i0(r["n_test"]), i0(r["n_test_disc"])
        m[f"SpWw{t}OR"], m[f"SpWw{t}ORage"] = f2(r["or_lambda"]), f2(r["or_lambda_with_age"])
        m[f"SpWw{t}ORagelo"], m[f"SpWw{t}ORagehi"] = f2(r["or_lambda_with_age_ci95"][0]), f2(r["or_lambda_with_age_ci95"][1])
        m[f"SpWw{t}Rho"] = f"{r['rho_lambda']:+.2f}"
    m["SpRvAp"], m["SpRvDr"], m["SpRvLm"] = i0(SP["rv_sources"]["APOGEE"]), i0(SP["rv_sources"]["DR4"]), i0(SP["rv_sources"]["LAMOST MRS"])
    m["SpRvDrErr"], m["SpRvDrAll"] = f1(SP["dr4_rv_err_median"]), i0(SP["dr4_rv_n"])
    RC = SP["rv_components"]["25 Ori/OB1a"]
    m["SpRvTwfCold"], m["SpRvTwfWarm"] = f1(RC["cold"]["mean"]), f1(RC["warm"]["mean"])
    RW = SP["rv_warm_discs"]
    m["SpRvDiscP"], m["SpRvRho"], m["SpRvP"] = f2(RW["p"]), f"{RW['rho_lambda_rv']:+.2f}", f"{RW['p_lambda_rv']:.3f}"
    claims.update({
        "spectra: the DR4 log g tracks disc loss and agrees with APOGEE (rho > 0.3)":
            V["dr4_logg_res"]["valid"] and V["dr4_logg_res"]["rho_age_logg"] > 0.3,
        "spectra: GALAH lithium fails the validation and is not used": not V["galah_li"]["valid"],
        "spectra: the cold 25 Ori population is older by GALAH, APOGEE DR17 and DR4 gravities (p < 0.01)":
            all(CW[i]["p"] < 0.01 and CW[i]["diff_sd"] > 0 for i in ("galah_logg", "apogee17_logg", "dr4_logg_res")),
        "spectra: within the warm populations, age moves the density odds by < 0.05 (DR4, combined, both APOGEE)":
            all(abs(WW[i]["or_lambda_with_age"] - WW[i]["or_lambda"]) < 0.05 for i in ("dr4_logg_res", "age_comb", "age_logg", "apogee17_logg")),
        "spectra: the age gradient with Lambda* within the warm populations is weak (|rho| < 0.1, DR4 and combined)":
            abs(WW["dr4_logg_res"]["rho_lambda"]) < 0.1 and abs(WW["age_comb"]["rho_lambda"]) < 0.1,
        "spectra: the cold and warm 25 Ori populations differ in mean radial velocity by > 0.5 km/s":
            abs(RC["cold"]["mean"] - RC["warm"]["mean"]) > 0.5,
        "spectra: within the warm populations, stars with discs do not differ in radial velocity (p > 0.1)": RW["p"] > 0.1,
        "spectra: the DR4 gravity gives nearly six times as many warm stars with a spectroscopic age as APOGEE (5-6x)":
            5 < WW["dr4_logg_res"]["n_test"] / WW["age_logg"]["n_test"] < 6,
    })

    # ---- step 20: checks of the census and the statistics (disc_checks.py)
    CE, IJ, TH, SC_, MO, PN, SPA, EM = (CK[k] for k in ("census", "injection", "thresholds", "scale", "models", "populations", "spatial", "embedded"))
    m["CkSpzN"], m["CkSpzNamed"] = i0(CE["n_classified"]), i0(CE["n_named"])
    W = CE["wise_given_spitzer"]
    m["CkSpzNd"] = i0(W["any"][1])
    for tag, key in (("Strong", "strong"), ("Weak", "weak"), ("False", "none")):
        m[f"CkRec{tag}K"], m[f"CkRec{tag}N"], m[f"CkRec{tag}"] = i0(W[key][0]), i0(W[key][1]), pct0(W[key][2])
    DM = CE["detection_model"]["any"]
    m["CkDetOR"], m["CkDetORlo"], m["CkDetORhi"] = f2(DM["or_lambda"]), f2(DM["or_lambda_ci95"][0]), f2(DM["or_lambda_ci95"][1])
    BP = CE["by_population"]["strong"]
    m["CkRecColdK"], m["CkRecColdN"], m["CkRecWarmK"], m["CkRecWarmN"] = (i0(BP["cold"][0]), i0(BP["cold"][1]), i0(BP["warm"][0]), i0(BP["warm"][1]))
    for tag, key in (("SpzAny", "spitzer_any"), ("SpzStr", "spitzer_strong"), ("SpzWise", "wise_same_stars")):
        ck(m, f"Ck{tag}", CE["tests"][key])
    m["CkInjPool"], m["CkInjMed"] = i0(IJ["pool_n"]), f2(IJ["pool_median_mag"])
    m["CkInjP"] = f2(IJ["p_det_mean"])
    m["CkInjTa"], m["CkInjTb"], m["CkInjTc"] = (f2(x) for x in IJ["p_det_by_tercile"])
    m["CkInjOR"] = f2(IJ["detection_or_per_lambda"])
    m["CkInjCold"], m["CkInjWarm"] = f2(IJ["p_det_by_population"]["cold"]), f2(IJ["p_det_by_population"]["warm"])
    m["CkInjOne"] = pct0(max(IJ["fixed_excess_by_tercile"]["0.1"]))
    m["CkInjTwo"] = pct0(min(IJ["fixed_excess_by_tercile"]["0.2"]))
    thr = [v["odds_ratio_per_lambda"] for v in TH.values()]
    m["CkThrLo"], m["CkThrHi"] = f2(min(thr)), f2(max(thr))
    ck(m, "CkThrEight", TH["8sigma"])
    ck(m, "CkThrAmp", TH["4sigma_0.3mag"])
    m["CkKstar"] = pct0(SC_["k_star_fraction"]["32"])
    for tag, k in (("Four", "4"), ("Eight", "8"), ("Sixteen", "16"), ("Tt", "32")):
        ck(m, f"CkK{tag}", SC_["fixed_k"][k])
    ck(m, "CkOos", SC_["tracers_without_test_stars"])
    m["CkOosNtr"], m["CkOosRho"] = i0(SC_["tracers_without_test_stars"]["n_tracers"]), f2(SC_["tracers_without_test_stars"]["corr_with_lam4"])
    RE = MO["random_effects"]
    m["CkReOR"], m["CkReORlo"], m["CkReORhi"] = f2(RE["odds"]), f2(RE["ci95"][0]), f2(RE["ci95"][1])
    m["CkReTau"], m["CkReP"] = f2(RE["tau"]), f2(RE["p_heterogeneity"])
    for tag, gg in (("Onc", "ONC"), ("Twf", "25 Ori/OB1a"), ("Lam", "$\\lambda$ Ori"), ("Sig", "$\\sigma$ Ori")):
        r = MO["per_group"][gg]
        m[f"CkGr{tag}"], m[f"CkGr{tag}lo"], m[f"CkGr{tag}hi"] = f2(r["odds"]), f2(r["ci95"][0]), f2(r["ci95"][1])
    QQ = MO["quartiles"]
    m["CkQb"], m["CkQc"], m["CkQd"] = (f2(x) for x in QQ["odds_vs_lowest"][1:])
    m["CkQra"], m["CkQrd"] = pct(QQ["disc_rate"][0]), pct(QQ["disc_rate"][3])
    m["CkQp"], m["CkSplP"] = f2(QQ["p_vs_linear"]), f2(MO["spline"]["p_nonlinear"])
    for tag, key in (("None", "neither"), ("Pop", "population only"), ("Lam", "density only"), ("Both", "both")):
        r = PN[key]
        m[f"CkPn{tag}G"], m[f"CkPn{tag}C"], m[f"CkPn{tag}W"] = f2(r["group"]["median"]), f2(r["components"]["median"]), f2(r["warm"]["median"])
        m[f"CkPn{tag}Glo"], m[f"CkPn{tag}Ghi"] = f2(r["group"]["ci95"][0]), f2(r["group"]["ci95"][1])
        m[f"CkPn{tag}Wlo"], m[f"CkPn{tag}Whi"] = f2(r["warm"]["ci95"][0]), f2(r["warm"]["ci95"][1])
        m[f"CkPn{tag}Fp"] = pct0(r["warm_significant_fraction"])
    m["CkPnPopShare"] = pct0(np.log(PN["population only"]["group"]["median"]) / np.log(PN["observed"]["group"]))
    m["CkPnBothRem"] = pct0(PN["both"]["share_removed_by_components"])
    for tag, amp in (("A", "0.5"), ("B", "1.0")):
        for t_ in ("perm", "wald", "block"):
            m[f"CkSpa{t_.capitalize()}{tag}"] = pct0(SPA[amp][t_])
    p3 = [EM[g]["rows"]["0.3"]["p_enc"]["1.0"] for g in EM]
    p1 = [EM[g]["rows"]["0.1"]["p_enc"]["1.0"] for g in EM]
    pbig = [EM[g]["rows"]["1.0"]["p_enc"]["1.0"] for g in EM]
    d3 = [EM[g]["rows"]["0.3"]["density"] for g in EM]
    m["CkEmbThreeLo"], m["CkEmbThreeHi"] = pct0(min(p3)), pct0(max(p3))
    m["CkEmbOneLo"], m["CkEmbOneHi"] = pct0(min(p1)), pct0(max(p1))
    m["CkEmbBig"] = pct(max(pbig))
    m["CkEmbRhoLo"], m["CkEmbRhoHi"] = sci(min(d3)), sci(max(d3))
    claims.update({
        "checks: injected discs are found equally at all Lambda* (detection odds per unit within 0.95-1.05; terciles within 0.03)":
            0.95 < IJ["detection_or_per_lambda"] < 1.05 and np.ptp(IJ["p_det_by_tercile"]) < 0.03,
        "checks: injected discs are found equally in the cold and warm populations (within 0.03)":
            abs(IJ["p_det_by_population"]["cold"] - IJ["p_det_by_population"]["warm"]) < 0.03,
        "checks: a 0.2 mag excess is found in > 90% and a 0.1 mag excess in < 10% of stars":
            min(IJ["fixed_excess_by_tercile"]["0.2"]) > 0.9 and max(IJ["fixed_excess_by_tercile"]["0.1"]) < 0.1,
        "checks: every WISE threshold variant gives odds < 0.7 with the interval below 1":
            all(v["odds_ratio_per_lambda"] < 0.7 and v["or_ci95"][1] < 1 for v in TH.values()),
        "checks: WISE finds most Spitzer strong discs (> 70%) and few weak ones (< 40%)": W["strong"][2] > 0.7 and W["weak"][2] < 0.4,
        "checks: the Spitzer-classified subsample is inconclusive (all three intervals include 1)":
            all(CE["tests"][k]["or_ci95"][0] < 1 < CE["tests"][k]["or_ci95"][1] for k in ("spitzer_any", "spitzer_strong", "wise_same_stars")),
        "checks: the detection gradient among Spitzer discs is unconstrained (interval includes 1)": DM["or_lambda_ci95"][0] < 1 < DM["or_lambda_ci95"][1],
        "checks: the largest scale is selected for > 90% of test stars, and fixing it changes the odds by < 0.05":
            SC_["k_star_fraction"]["32"] > 0.9 and abs(SC_["fixed_k"]["32"]["odds_ratio_per_lambda"] - SC_["selected"]["odds"]) < 0.05,
        "checks: every fixed scale gives odds < 1, growing weaker towards small scales":
            all(SC_["fixed_k"][k]["odds_ratio_per_lambda"] < 1 for k in ("4", "8", "16", "32"))
            and SC_["fixed_k"]["4"]["odds_ratio_per_lambda"] > SC_["fixed_k"]["32"]["odds_ratio_per_lambda"],
        "checks: Lambda* from tracers without the test stars keeps the effect (odds < 0.7, p < 0.01)":
            SC_["tracers_without_test_stars"]["odds_ratio_per_lambda"] < 0.7 and SC_["tracers_without_test_stars"]["p_perm"] < 0.01,
        "checks: random group slopes keep the effect (interval below 1) with no significant heterogeneity (p > 0.1)":
            RE["ci95"][1] < 1 and RE["p_heterogeneity"] > 0.1,
        "checks: every group's odds are below 1": all(r["odds"] < 1 for r in MO["per_group"].values()),
        "checks: disc odds fall monotonically over Lambda* quartiles, with no significant non-linearity":
            all(np.diff(QQ["odds_vs_lowest"]) < 0) and QQ["p_vs_linear"] > 0.1 and MO["spline"]["p_nonlinear"] > 0.1,
        "checks: with no effect, the population tests return ~1 (0.9-1.1) and the warm test is significant at the nominal rate (< 8%)":
            all(0.9 < PN["neither"][k]["median"] < 1.1 for k in ("group", "components", "warm")) and PN["neither"]["warm_significant_fraction"] < 0.08,
        "checks: with discs following population only, the component and warm tests return ~1 (0.9-1.1), significant in < 8%":
            all(0.9 < PN["population only"][k]["median"] < 1.1 for k in ("components", "warm")) and PN["population only"]["warm_significant_fraction"] < 0.08,
        "checks: with discs following density only, splitting by population removes nothing (components within 0.03 of groups)":
            abs(PN["density only"]["components"]["median"] - PN["density only"]["group"]["median"]) < 0.03,
        "checks: population membership alone produces a weaker group-level effect than observed (median > observed)":
            PN["population only"]["group"]["median"] > PN["observed"]["group"],
        "checks: a compact embedded phase (r_h 0.3 pc) gives encounter probabilities of 1-20%, a 1 pc one < 1%":
            0.01 < min(p3) and max(p3) < 0.2 and max(pbig) < 0.01,
    })

    # ---- investigation results used in the paper (disc_inv_environment.py, disc_inv_populations.py, disc_inv_followups.py)
    WS = IE["within_strata"]
    def sd_odds(tag, key):
        r = WS[key]
        m[f"{tag}"], m[f"{tag}lo"], m[f"{tag}hi"] = f2(r["odds_per_sd"]), f2(r["ci95"][0]), f2(r["ci95"][1])
    sd_odds("InvPeak", "peak density along the track")
    sd_odds("InvEnc", "integrated encounter probability")
    sd_odds("InvAge", "density at the group's age")
    sd_odds("InvSkyHalf", "sky density, 0.5 pc")
    sd_odds("InvSkyTwo", "sky density, 2 pc")
    sd_odds("InvCentre", "distance from population centre")
    sd_odds("InvLamSd", "Lambda* (3D contrast)")
    claims["Orion: sky densities within 0.5 and 2 pc carry no significant signal; distance from the population centre does"] = (
        all(WS[k]["ci95"][0] < 1 < WS[k]["ci95"][1] for k in ("sky density, 0.5 pc", "sky density, 2 pc"))
        and WS["distance from population centre"]["ci95"][0] > 1 and WS["Lambda* (3D contrast)"]["ci95"][1] < 1)
    # Upper Sco replication of the exposure result, fixed in advance (scocen_exposure.py)
    SX = load("results_scocen_exposure.json")
    ux = SX["nominal"]["Upper Sco, Luhman & Esplin"]["age"]["E_rho"]
    m["ScoExpOR"], m["ScoExpORlo"], m["ScoExpORhi"] = f2(ux["odds"]), f2(ux["ci"][0]), f2(ux["ci"][1])
    m["ScoExpN"], m["ScoExpNd"] = i0(ux["n"]), i0(ux["n_disc"])
    claims.update({
        "Upper Sco: density integrated along the tracks does not predict discs either way (interval contains 1)":
            ux["ci"][0] < 1 < ux["ci"][1] and SX["primary_verdict"] == "no association",
        "Upper Sco: a depletion stronger than 0.8 per sd of past density is excluded (lower limit > 0.8)": ux["ci"][0] > 0.8,
    })
    # Orion with independent membership, fixed in advance (disc_independent_groups.py, Kounkel et al. 2018 groups)
    IG = load("results_disc_independent_groups.json")
    for key, t in (("primary", "K"), ("a", "A"), ("b", "B"), ("c", "C"), ("d", "D")):
        r = IG[key]
        m[f"Ig{t}OR"], m[f"Ig{t}ORlo"], m[f"Ig{t}ORhi"] = f2(r["odds"]), f2(r["ci"][0]), f2(r["ci"][1])
        m[f"Ig{t}N"], m[f"Ig{t}Nd"], m[f"Ig{t}Ng"] = i0(r["n"]), i0(r["n_disc"]), i0(r["n_groups"])
    m["IgMembers"] = i0(IG["n_kounkel_members"])
    # Upper Sco FUV history, fixed in advance (scocen_fuv.py)
    UF, US_ = load("results_scocen_fuv.json"), load("results_scocen_fuv_sources.json")
    m["UfDoseOR"], m["UfDoseORlo"], m["UfDoseORhi"] = f2(UF["main"]["dose"]["odds"]), f2(UF["main"]["dose"]["ci"][0]), f2(UF["main"]["dose"]["ci"][1])
    m["UfNsrc"] = i0(US_["n_sources"])
    m["UfMedNow"] = f"{US_['percentiles']['present'][1]:.0f}"
    m["UfAboveTen"], m["UfAboveHundred"] = pct0(US_["frac_ever_above"]["10"]), pct0(US_["frac_ever_above"]["100"])
    claims.update({
        "Upper Sco FUV: the dose to the group age does not predict discs (interval contains 1), nor with the Antares progenitor":
            UF["main"]["dose"]["ci"][0] < 1 < UF["main"]["dose"]["ci"][1] and UF["with the Antares progenitor"]["dose"]["ci"][0] < 1 < UF["with the Antares progenitor"]["dose"]["ci"][1],
        "Upper Sco FUV: weaker than Orion (fewer stars ever above 10 and 100 G0 than in Orion's FUV history)":
            US_["frac_ever_above"]["10"] < load("results_inv_fuv_history.json")["frac_ever_above"]["10"]
            and US_["frac_ever_above"]["100"] < load("results_inv_fuv_history.json")["frac_ever_above"]["100"],
    })
    claims.update({
        "independent membership: the paper's primary test is reproduced (within 0.01)":
            abs(IG["paper"]["odds"] - R["isolated"]["orion_groups"]["odds_ratio_per_lambda"]) < 0.01 and IG["paper"]["n"] == R["isolated"]["orion_groups"]["n"],
        "independent membership: with our groups as strata the association holds (upper limits < 1, both samples)":
            IG["b"]["ci"][1] < 1 and IG["d"]["ci"][1] < 1,
        "independent membership: within Kounkel's subgroups it fades (interval contains 1; odds above our-strata value)":
            IG["primary"]["ci"][0] < 1 < IG["primary"]["ci"][1] and IG["primary"]["odds"] > IG["d"]["odds"],
    })

    # level 2 of the reconstruction: orbits in a Galactic potential (dynamics_level2.py)
    L2 = load("results_dynamics_level2.json")
    m["LtRelOri"], m["LtRelUsc"] = f1(L2["Orion"]["displacement"]["median_relative_pc"]), f1(L2["Upper Sco"]["displacement"]["median_relative_pc"])
    m["LtHiOri"], m["LtHiUsc"] = f1(L2["Orion"]["displacement"]["p95_relative_pc"]), f1(L2["Upper Sco"]["displacement"]["p95_relative_pc"])
    qs = [(reg, k, L2[reg]["quantities"][k]) for reg in ("Orion", "Upper Sco") for k in ("n_age", "n_peak", "E_rho", "tau")]
    maxchg = max(abs(v["L2"]["odds"] - v["L1"]["odds"]) for _, _, v in qs)
    m["LtMaxChange"] = f2(maxchg)
    m["LtMinRho"] = f2(min(v["spearman_L1_L2"] for _, _, v in qs))
    claims.update({
        "level 2: free orbits reproduce the straight lines (< 0.01 pc)":
            max(L2[r]["free_orbit_check_pc"] for r in ("Orion", "Upper Sco")) < 0.01,
        "level 2: a Galactic potential changes the odds per sd by at most 0.15, with rank correlations above 0.7 between levels":
            maxchg <= 0.15 and min(v["spearman_L1_L2"] for _, _, v in qs) > 0.7,
        "level 2: the encounter probability stays below 2% for every star, and no peak density reaches 10^3 pc^-3":
            L2["Orion"]["quantities"]["budget"]["max_p_enc_L2"] < 0.02 and L2["Orion"]["quantities"]["budget"]["max_peak_density_L2"] < 1e3,
    })

    # which quantity predicts the discs? (disc_predictors.py, the comparison table)
    PR = load("results_disc_predictors.json")
    tags = {"lam": "Lam", "n_now": "Now", "n_age": "Age", "n_peak": "Peak", "E_rho": "Int", "tau": "Tau",
            "fuv_now": "FuvNow", "fuv_dose": "FuvDose", "age": "PhAge"}
    for reg, rt in (("Orion", "Ori"), ("Upper Sco", "Usc")):
        R = PR[reg]
        m[f"Pr{rt}N"], m[f"Pr{rt}Nd"] = i0(R["n"]), i0(R["n_disc"])
        m[f"Pr{rt}Offset"] = f"{R['age_offset_disc_minus_nodisc']:+.2f}"
        for k, t in tags.items():
            r = R["rows"].get(k)
            if r:
                m[f"Pr{rt}{t}OR"], m[f"Pr{rt}{t}ORlo"], m[f"Pr{rt}{t}ORhi"] = f2(r["odds"]), f2(r["ci"][0]), f2(r["ci"][1])
                m[f"Pr{rt}{t}Cv"] = f"{r['cv_gain']:+.1f}"
                m[f"Pr{rt}{t}CvSe"] = f1(r["cv_se"])
                m[f"Pr{rt}{t}CvBlo"], m[f"Pr{rt}{t}CvBhi"] = f"{r['cv_block_ci'][0]:+.1f}", f"{r['cv_block_ci'][1]:+.1f}"
    PO, PU = PR["Orion"]["rows"], PR["Upper Sco"]["rows"]
    env = ("n_now", "n_age", "n_peak", "E_rho", "tau")
    envall = ("lam",) + env + ("fuv_now", "fuv_dose")
    m["PrUscEnvMin"], m["PrUscEnvMax"] = f2(min(PU[k]["odds"] for k in envall)), f2(max(PU[k]["odds"] for k in envall))
    claims.update({
        "comparison table: resampling the sky blocks, the 95% interval of Lambda*'s Orion gain includes 0":
            PO["lam"]["cv_block_ci"][0] < 0 < PO["lam"]["cv_block_ci"][1],
        "unified model: resampling the sky blocks, P1's interval stays above 0":
            load("results_disc_unified.json")["P1"]["block_ci"][0] > 0,
        "comparison table: in Orion Lambda* has the largest cross-validated gain of all quantities":
            all(PO["lam"]["cv_gain"] >= r["cv_gain"] for r in PO.values() if r),
        "comparison table: in Orion every past and cumulative quantity points to more discs (odds > 1)":
            all(PO[k]["odds"] > 1 for k in ("n_age", "n_peak", "E_rho", "tau")),
        "comparison table: in Orion no past, cumulative or radiation quantity beats Lambda* out of sample by any margin (gain < half of Lambda*'s)":
            all(PO[k]["cv_gain"] < 0.5 * PO["lam"]["cv_gain"] for k in ("n_age", "n_peak", "E_rho", "tau", "fuv_now", "fuv_dose")),
        "comparison table: in Upper Sco no density or exposure quantity excludes 1, and none gains out of sample":
            all(PU[k]["ci"][0] < 1 < PU[k]["ci"][1] and PU[k]["cv_gain"] < 0 for k in ("lam",) + env),
        "comparison table: in Upper Sco every environmental quantity (density, past, cumulative, FUV) lies within 0.9-1.1 per sd, all intervals containing 1":
            all(0.9 < PU[k]["odds"] < 1.1 and PU[k]["ci"][0] < 1 < PU[k]["ci"][1] for k in envall),
        "comparison table: in Upper Sco neither the present nor the integrated FUV excludes 1":
            all(PU[k]["ci"][0] < 1 < PU[k]["ci"][1] for k in ("fuv_now", "fuv_dose")),
        "comparison table: in Upper Sco disc-bearing stars sit > 0.1 mag below discless ones (photometric age not usable there); not in Orion (< 0.1)":
            PR["Upper Sco"]["age_offset_disc_minus_nodisc"] > 0.1 and abs(PR["Orion"]["age_offset_disc_minus_nodisc"]) < 0.1,
    })
    # the unified hierarchical model, fixed in advance (disc_unified_model.py), and its post hoc checks
    UM, UP = load("results_disc_unified.json"), load("results_disc_unified_posthoc.json")
    UD, UI = load("results_disc_unified_dryrun.json"), load("results_disc_unified_inputs.json")
    def nats(tag, c, boot=False):
        m[tag], m[f"{tag}Se"] = f"{c['delta']:+.1f}", f1(c["se"])
        if boot:
            m[f"{tag}Lo"], m[f"{tag}Hi"] = f"{c['boot_ci'][0]:+.1f}", f"{c['boot_ci'][1]:+.1f}"
    def ors(tag, v):
        m[tag], m[f"{tag}lo"], m[f"{tag}hi"] = f2(v[0]), f2(v[1]), f2(v[2])
    nats("UmPOne", UM["P1"])
    m["UmPOneBlo"], m["UmPOneBhi"] = f"{UM['P1']['block_ci'][0]:+.1f}", f"{UM['P1']['block_ci'][1]:+.1f}"
    FL = UM["fits"]["Orion-L"]["F"]["odds"]
    ors("UmFLam", FL["lam"]); ors("UmFTau", FL["tau"]); ors("UmFFuv", FL["fuv_dose"])
    nats("UmLTauGain", UP["orion_L_terms"]["BT_vs_B"]); nats("UmFuvExtra", UP["orion_L_terms"]["F_vs_BT"])
    nats("UmKsLTauGain", UP["kstars_lodestar_groups"]["BT_vs_B"])
    nats("UmKageTauGain", UP["kstars_lodestar_groups_kage"]["BT_vs_B"])
    nats("UmKTauGain", UP["orion_K"]["BT_vs_B"]); ors("UmKTau", UP["orion_K"]["BT_fit"]["odds"]["tau"])
    nats("UmAgeLoso", UM["loso"]["Orion-K"]["age"], boot=True)
    claims["Orion: the age gain for unseen subgroups stays above 0 when the subgroups are resampled"] = \
        UM["loso"]["Orion-K"]["age"]["boot_ci"][0] > 0
    a2 = [x ** np.log10(2) for x in UM["fits"]["Orion-K"]["A"]["age_odds_per_dex"]]
    ors("UmAgeTwo", a2)
    nats("UmKLamLoso", UM["P2"]["Orion-K"], boot=True)
    nats("UmUscLoso", UM["P2"]["Upper Sco"], boot=True)
    m["UmUscBestSp"] = f"{max(c['delta'] for c in UM['spatial']['Upper Sco'].values()):+.1f}"
    nats("UmTrLam", UM["transfer"]["Orion-L -> Upper Sco"]["B"])
    m["UmCalOne"], m["UmCalTwoUsc"] = pct0(UD["summary"]["P1_gain_rate"]), pct0(UD["summary"]["P2_gain_rate"]["Upper Sco"])
    m["UmNK"], m["UmNKd"], m["UmNKg"] = i0(UI["Orion-K"]["n"]), i0(UI["Orion-K"]["n_disc"]), i0(UI["Orion-K"]["n_groups"])
    m["UmNU"], m["UmNUd"], m["UmNUg"] = i0(UI["Upper Sco"]["n"]), i0(UI["Upper Sco"]["n_disc"]), i0(UI["Upper Sco"]["n_groups"])
    rc = UM["regression_calibration"]
    claims.update({
        "unified model: in Orion (our groups) tau and FUV add to Lambda* out of sample by the rule fixed in advance, and the gain is tau's (FUV adds < 2 se)":
            UM["P1"]["gain"] and UP["orion_L_terms"]["BT_vs_B"]["delta"] > 0
            and UP["orion_L_terms"]["F_vs_BT"]["delta"] < 2 * UP["orion_L_terms"]["F_vs_BT"]["se"],
        "unified model: at fixed Lambda*, more encounter exposure goes with more discs (tau interval above 1), Lambda* below 1":
            FL["tau"][1] > 1 and FL["lam"][2] < 1,
        "unified model: the tau gain persists on the Kounkel stars with our groups (> 0) and vanishes with Kounkel's subgroups (< 2 se, tau interval contains 1)":
            UP["kstars_lodestar_groups"]["BT_vs_B"]["delta"] > 0
            and UP["orion_K"]["BT_vs_B"]["delta"] < 2 * UP["orion_K"]["BT_vs_B"]["se"]
            and UP["orion_K"]["BT_fit"]["odds"]["tau"][1] < 1 < UP["orion_K"]["BT_fit"]["odds"]["tau"][2],
        "unified model: Kounkel's subgroup ages predict unseen subgroups' disc fractions (> 2 se, bootstrap above 0)":
            UM["loso"]["Orion-K"]["age"]["delta"] > 2 * UM["loso"]["Orion-K"]["age"]["se"] and UM["loso"]["Orion-K"]["age"]["boot_ci"][0] > 0,
        "unified model: no environmental model predicts unseen subgroups (P2 not held in Orion-K or Upper Sco)":
            not UM["P2"]["Orion-K"]["gain"] and not UM["P2"]["Upper Sco"]["gain"],
        "unified model: in Upper Sco every environmental model does worse than colour and subgroup age out of sample":
            all(c["delta"] < 0 for c in UM["spatial"]["Upper Sco"].values()),
        "unified model: Orion's Lambda* slope applied to Upper Sco worsens its predictions (by > 2 se)":
            UM["transfer"]["Orion-L -> Upper Sco"]["B"]["delta"] < -2 * UM["transfer"]["Orion-L -> Upper Sco"]["B"]["se"],
        "unified model: regression calibration changes the tau odds by < 0.1; random Lambda* slopes are not supported (log ML gain < 1)":
            all(abs(rc[k]["fits"]["D"]["odds"]["tau"][0] - UM["fits"][k]["D"]["odds"]["tau"][0]) < 0.1 for k in rc)
            and all(v["delta_lml_vs_fixed_slope"] < 1 for v in UM["random_slope"].values()),
        "unified model: on shuffled labels P1 never declares a gain, P2 in at most 15% (Upper Sco's six subgroups make its bootstrap narrow)":
            UD["summary"]["P1_gain_rate"] == 0 and max(UD["summary"]["P2_gain_rate"].values()) <= 0.15,
    })
    # checks for the final review (disc_review_checks.py; after the analyses, not fixed in advance)
    RC = load("results_disc_review_checks.json")
    TV = RC["tau"]["table_odds"]
    foc = [k for k in TV["Orion"]["variants"] if k != "no focusing"]
    m["TauOriLo"], m["TauOriHi"] = f2(min(v["odds"] for v in TV["Orion"]["variants"].values())), f2(max(v["odds"] for v in TV["Orion"]["variants"].values()))
    m["TauUscLo"], m["TauUscHi"] = f2(min(v["odds"] for v in TV["UpperSco"]["variants"].values())), f2(max(v["odds"] for v in TV["UpperSco"]["variants"].values()))
    m["TauRhoMin"] = f2(min(min(TV[r]["variants"][k]["spearman_with_nominal"] for k in foc) for r in ("Orion", "UpperSco")))
    TP = RC["tau"]["unified_P1"]
    m["TauPOneLo"], m["TauPOneHi"] = f"{min(TP[k]['F_vs_B']['delta'] for k in foc):+.1f}", f"{max(TP[k]['F_vs_B']['delta'] for k in foc):+.1f}"
    nats("TauConst", TP["v = 2 km/s"]["F_vs_B"]); nats("TauNoFoc", TP["no focusing"]["F_vs_B"])
    ors("TauNoFocOdds", TP["no focusing"]["tau_odds_at_fixed_lambda"])
    m["TauPmNoise"] = pct0(RC["tau"]["orion_pm_noise"]["median_noise_share_of_v"])
    m["TauVmed"] = f1(RC["tau"]["orion_pm_noise"]["median_v_kms"])
    KM = RC["kounkel_matched"]
    ors("KmLodOR", KM["lodestar_groups"]["odds_per_sd"]); ors("KmKouOR", KM["kounkel_subgroups"]["odds_per_sd"])
    m["KmN"], m["KmNd"], m["KmNg"] = i0(KM["kounkel_subgroups"]["n"]), i0(KM["kounkel_subgroups"]["n_disc"]), i0(KM["kounkel_subgroups"]["n_groups"])
    KA = RC["kounkel_all_members"]
    ors("KmAllOR", KA["odds_per_sd"])
    m["KmAllN"], m["KmAllNd"], m["KmAllNg"] = i0(KA["n"]), i0(KA["n_disc"]), i0(KA["n_groups"])
    nats("KmAllGain", KA["spatial_B_vs_A"])
    AG = RC["ages"]
    nats("AgLamLoso", AG["same_footing"]["Lambda* vs none"], boot=True)
    nats("AgBeyondLam", AG["same_footing"]["age beyond Lambda*"])
    m["AgBetter"], m["AgNg"] = i0(AG["same_footing"]["age vs none"]["groups_better"]), i0(AG["same_footing"]["age vs none"]["n_groups"])
    jk = AG["jackknife_age"]
    m["AgJkMin"] = f"{min(v['delta'] for v in jk.values()):+.1f}"
    m["AgJkMax"] = f"{max(v['delta'] for v in jk.values()):+.1f}"
    nats("AgHr", AG["hr_ages"]["age_vs_none_hr"])
    m["AgHrNg"], m["AgHrRho"] = i0(AG["hr_ages"]["n_groups"]), f2(AG["hr_ages"]["spearman_hr_cmd"])
    JC = IE["within_strata"]["distance from population centre"]
    m["InvJointLam"], m["InvJointLamlo"], m["InvJointLamhi"] = f2(JC["joint_lambda_odds_per_sd"]), f2(JC["joint_lambda_ci95"][0]), f2(JC["joint_lambda_ci95"][1])
    m["InvJointCen"], m["InvJointCenlo"], m["InvJointCenhi"] = f2(JC["joint_var_odds_per_sd"]), f2(JC["joint_var_ci95"][0]), f2(JC["joint_var_ci95"][1])
    PO_ = PR["Orion"]["rows"]
    claims.update({
        "review: across velocity treatments of tau the Orion odds per sd stay within 1.3-1.5 and the Upper Sco ones within 0.9-1.1":
            all(1.3 < v["odds"] < 1.5 for v in TV["Orion"]["variants"].values()) and all(0.9 < v["odds"] < 1.1 for v in TV["UpperSco"]["variants"].values()),
        "review: with gravitational focusing, every velocity treatment keeps P1 above 2 se and ranks tau like the nominal (rho > 0.95)":
            all(TP[k]["F_vs_B"]["delta"] > 2 * TP[k]["F_vs_B"]["se"] for k in foc)
            and min(min(TV[r]["variants"][k]["spearman_with_nominal"] for k in foc) for r in ("Orion", "UpperSco")) > 0.95,
        "review: without focusing the P1 gain falls below 2 se, but tau's odds at fixed Lambda* stay above 1":
            TP["no focusing"]["F_vs_B"]["delta"] < 2 * TP["no focusing"]["F_vs_B"]["se"] and TP["no focusing"]["tau_odds_at_fixed_lambda"][1] > 1,
        "review: on the same stars Kounkel's subgroups weaken Lambda* (odds per sd higher than with our groups; interval reaching 1)":
            KM["kounkel_subgroups"]["odds_per_sd"][0] > KM["lodestar_groups"]["odds_per_sd"][0] and KM["kounkel_subgroups"]["odds_per_sd"][2] >= 0.995
            and KM["lodestar_groups"]["odds_per_sd"][2] < 1,
        "review: on all Kounkel members with their subgroups Lambda* shows no association (interval contains 1) and no out-of-sample gain":
            KA["odds_per_sd"][1] < 1 < KA["odds_per_sd"][2] and KA["spatial_B_vs_A"]["delta"] < 0,
        "review: the subgroup-age gain stays positive without any single subgroup (> 5 nats) and with the HR ages (> 2 se)":
            min(v["delta"] for v in jk.values()) > 5 and AG["hr_ages"]["age_vs_none_hr"]["delta"] > 2 * AG["hr_ages"]["age_vs_none_hr"]["se"],
        "review: the subgroup-age gain comes mostly from 25Ori, etaOri and psi2Ori (the three largest per-subgroup contributions)":
            set(sorted(AG["same_footing"]["age vs none"]["per_group"], key=lambda k: -AG["same_footing"]["age vs none"]["per_group"][k])[:3])
            == {"25Ori", "etaOri", "psi2Ori"},
        "review: for unseen subgroups Lambda* alone gains less than age, its bootstrap interval includes 0, and it adds < 2 se beyond age":
            AG["same_footing"]["Lambda* vs none"]["delta"] < AG["same_footing"]["age vs none"]["delta"] and AG["same_footing"]["Lambda* vs none"]["boot_ci"][0] < 0
            and AG["same_footing"]["Lambda* beyond age"]["delta"] < 2 * AG["same_footing"]["Lambda* beyond age"]["se"],
        "review: in the comparison table only Lambda* gains in Orion by more than 1.5 se, and by less than 2.5 se":
            1.5 < PO_["lam"]["cv_gain"] / PO_["lam"]["cv_se"] < 2.5 and all(r["cv_gain"] < 1.5 * r["cv_se"] for k, r in PO_.items() if r and k != "lam"),
        "review: Lambda* and the distance from the population centre both keep an effect when fitted together (intervals exclude 1)":
            JC["joint_lambda_ci95"][1] < 1 and JC["joint_var_ci95"][0] > 1,
    })
    # the DR4 neighbourhood gap (dr4_gap.py): Sco-Cen recomputed with the corrected match; Orion's effect measured
    GP = load("results_dr4_gap.json")
    m["GapScoPct"] = pct0(GP["scocen"]["n_without_neighbourhood_row"] / GP["scocen"]["n_sigma"])
    m["GapScoN"] = i0(GP["scocen"]["n_common_sample"])
    m["GapOriPct"] = f1(100 * GP["orion"]["n_without_neighbourhood_row"] / GP["orion"]["n_region"])
    go, gn = GP["orion"]["tests"]["published"], GP["orion"]["tests"]["corrected"]
    m["GapOriOld"] = f2(go["odds"])
    m["GapOriNew"], m["GapOriNewlo"], m["GapOriNewhi"] = f2(gn["odds"]), f2(gn["ci"][0]), f2(gn["ci"][1])
    claims.update({
        "DR4 gap: the published Orion primary test is reproduced by the measurement (within 0.01)":
            abs(go["odds"] - load("results_disc_robustness.json")["isolated"]["orion_groups"]["odds_ratio_per_lambda"]) < 0.01,
        "DR4 gap: including the omitted Orion stars changes the primary odds by < 0.05, interval still below 1":
            abs(gn["odds"] - go["odds"]) < 0.05 and gn["ci"][1] < 1,
        "DR4 gap: the Sco-Cen common sample used here is the corrected one (matches disc_env_scocen.ecsv)":
            GP["scocen"]["n_common_sample"] > 10000,
    })
    # Taurus as a third region, fixed in advance (taurus_discs.py), and its post hoc check
    import taurus_discs as tdm
    TI, TR = load("results_taurus_inputs.json"), load("results_taurus.json")
    TD, TP = load("results_taurus_dryrun.json"), load("results_taurus_posthoc.json")
    TQ = TP["inputs"]
    from astropy.table import Table as _T
    tin = _T.read(DATA / "taurus_inputs.ecsv")
    gq = np.asarray(tin["gmm"]).astype(str)
    ingrp = np.isin(gq, list(tdm.AGES_MYR))
    plx = np.ma.filled(np.ma.asarray(tin["parallax"], float), np.nan)
    ruwe = np.ma.filled(np.ma.asarray(tin["ruwe"], float), np.nan)
    hasp = ingrp & np.isfinite(plx)
    t1s = np.asarray(tin["in_group"], bool) & (np.asarray(tin["disc"], int) >= 0)
    tested = sorted({tdm.AGES_MYR[x] for x in gq[t1s]})
    m["TaKbg"] = i0(TI["kbg"])
    m["TaMembers"], m["TaGood"], m["TaInGroups"] = i0(TI["n_members"]), i0(TI["n_good"]), i0(TI["n_in_groups"])
    m["TaRho"] = f"{TI['rho_lambda_age']:+.2f}"
    m["TaPred"], m["TaRPred"] = f2(TI["predicted_odds_per_sd"]), f2(TQ["predicted_odds_per_sd"])
    m["TaBetaAge"] = f1(TI["beta_age_orion_per_dex"])
    m["TaDensHi"] = f1(TI["n3d_pct_5_50_95_99"][3])
    m["TaPEncMax"] = f"{100 * TI['p_encounter_100au_max']:.2f}"
    lbg = TI["lambda_by_group"]
    cl, dl = [v for k, v in lbg.items() if k.startswith("C")], [v for k, v in lbg.items() if k.startswith("D")]
    m["TaLamClo"], m["TaLamChi"] = f"{min(cl):+.1f}", f"{max(cl):+.1f}"
    m["TaLamDlo"], m["TaLamDhi"] = f"{min(dl):+.1f}", f"{max(dl):+.1f}"
    m["TaAgeLo"], m["TaAgeHi"] = f1(min(tdm.AGES_MYR.values())), f1(max(tdm.AGES_MYR.values()))
    m["TaAgeTestHi"] = f1(max(tested))
    m["TaDthreeN"] = i0(int(np.sum((gq == "D3") & (np.asarray(tin["disc"], int) >= 0))))
    m["TaRuwe"] = pct0(float(np.mean(~(ruwe[hasp] < 1.4))))
    T1 = TR["T1"]
    m["TaOR"], m["TaORlo"], m["TaORhi"] = f2(T1["odds"]), f2(T1["ci_block"][0]), f2(T1["ci_block"][1])
    m["TaN"], m["TaNd"], m["TaP"] = i0(T1["n"]), i0(T1["n_disc"]), f2(T1["p_perm"])
    nats("TaAgeGain", TR["T2"], boot=True); nats("TaTr", TR["T3"], boot=True)
    T4 = TR["T4"]
    m["TaWOR"], m["TaWORlo"], m["TaWORhi"] = f2(T4["odds"]), f2(T4["ci_block"][0]), f2(T4["ci_block"][1])
    TS = TR["secondary"]
    w = TS["T1 WISE strong discs"]
    m["TaWiseOR"], m["TaWiseORlo"], m["TaWiseORhi"] = f2(w["odds"]), f2(w["ci_block"][0]), f2(w["ci_block"][1])
    m["TaCalOne"] = f"{100 * TD['rates']['T1']:.0f}"
    R1 = TP["T1"]
    m["TaROR"], m["TaRORlo"], m["TaRORhi"] = f2(R1["odds"]), f2(R1["ci_block"][0]), f2(R1["ci_block"][1])
    m["TaRN"], m["TaRNd"] = i0(R1["n"]), i0(R1["n_disc"])
    nats("TaRTr", TP["T3"]); nats("TaRAge", TP["T2"])
    rw = TP["T1 WISE strong discs"]
    m["TaRWiseOR"], m["TaRWiseORlo"], m["TaRWiseORhi"] = f2(rw["odds"]), f2(rw["ci_block"][0]), f2(rw["ci_block"][1])
    claims.update({
        "Taurus: Lambda* tracks the subgroup age the other way from Orion (rho < -0.1: dense = young), so the sign test is diagnostic":
            TI["rho_lambda_age"] < -0.1 and TI["t1_mode"].startswith("diagnostic"),
        "Taurus: encounter-free (99th-percentile density < 10 pc^-3; encounter within 100 au < 0.1%)":
            TI["n3d_pct_5_50_95_99"][3] < 10 and TI["p_encounter_100au_max"] < 1e-3,
        "Taurus: T1 shows no association (block interval contains 1), with and without the RUWE cut; without it the interval excludes the prediction":
            T1["ci_block"][0] < 1 < T1["ci_block"][1] and R1["ci_block"][0] < 1 < R1["ci_block"][1]
            and not (R1["ci_block"][0] <= TQ["predicted_odds_per_sd"] <= R1["ci_block"][1]),
        "Taurus: subgroup ages do not predict unseen subgroups (T2 not held, both samples)": not TR["T2"]["held"] and not TP["T2"]["held"],
        "Taurus: Orion's age slope makes predictions worse (T3 below -2 se, both samples)":
            TR["T3"]["delta"] < -2 * TR["T3"]["se"] and TP["T3"]["delta"] < -2 * TP["T3"]["se"],
        "Taurus: nothing within subgroups (T4 block interval contains 1)": T4["ci_block"][0] < 1 < T4["ci_block"][1],
        "Taurus: the WISE strong-disc secondary excludes 1 only with the RUWE cut": w["ci_block"][0] > 1 and rw["ci_block"][0] < 1,
        "Taurus: on shuffled labels T2 and T3 never declare a result; T1's interval excludes 1 in about 10%":
            TD["rates"]["T2"] == 0 and TD["rates"]["T3"] == 0 and 0.05 < TD["rates"]["T1"] < 0.15,
        "Taurus: the census reaches few members of the oldest subgroup (D3 < 10 with a class) and the tested ages stop below 4 Myr":
            int(np.sum((gq == "D3") & (np.asarray(tin["disc"], int) >= 0))) < 10 and max(tested) < 4,
    })
    LG = IE["logo"]["Lambda* (3D contrast)"]
    m["InvLogoN"] = i0(LG["n_positive"])
    PP = IP["per_population"]
    for tag, key in (("InvCompLam", "$\\lambda$ Ori|single"), ("InvCompTwf", "25 Ori/OB1a|hot"), ("InvCompOncC", "ONC|cold"), ("InvCompOncM", "ONC|mid")):
        r = PP[key]
        m[tag], m[f"{tag}lo"], m[f"{tag}hi"] = f2(r["odds"]), f2(r["ci95"][0]), f2(r["ci95"][1])
    m["InvWarmCv"], m["InvWarmCvSd"] = f1(IP["finer"]["1"]["cv_gain_lambda"]), f1(IP["finer"]["1"]["cv_gain_sd"])
    m["InvMiWarm"], m["InvMiWarmlo"], m["InvMiWarmhi"] = (f2(IP["membership"]["warm"]["odds"]), f2(IP["membership"]["warm"]["ci95"][0]),
                                                          f2(IP["membership"]["warm"]["ci95"][1]))
    LM = IF["massive"]["$\\lambda$ Ori"]
    m["InvLamRho"] = f"{LM['rho_lambda_logd']:+.2f}"
    claims.update({
        "investigation: stars with higher past density and encounter exposure have more discs, not fewer (odds per sd > 1; peak density interval above 1)":
            all(WS[k]["odds_per_sd"] > 1 for k in ("density at the group's age", "peak density along the track", "integrated encounter probability"))
            and WS["peak density along the track"]["ci95"][0] > 1,
        "investigation: sky densities within 0.5-2 pc carry no significant signal (all intervals include 1)":
            all(WS[k]["ci95"][0] < 1 < WS[k]["ci95"][1] for k in ("sky density, 0.5 pc", "sky density, 1 pc", "sky density, 2 pc")),
        "investigation: distance from the population centre predicts discs (interval above 1)": WS["distance from population centre"]["ci95"][0] > 1,
        "investigation: Lambda* fitted on three groups improves the prediction in at least three held-out groups": LG["n_positive"] >= 3,
        "investigation: the per-component odds are all below 1, and only lambda Ori's interval excludes 1":
            all(PP[k]["odds"] < 1 for k in ("$\\lambda$ Ori|single", "25 Ori/OB1a|hot", "ONC|cold", "ONC|mid"))
            and PP["$\\lambda$ Ori|single"]["ci95"][1] < 1 and all(PP[k]["ci95"][1] > 1 for k in ("25 Ori/OB1a|hot", "ONC|cold", "ONC|mid")),
        "investigation: in lambda Ori Lambda* and the distance from lambda Ori A are strongly correlated (|rho| > 0.7)": abs(LM["rho_lambda_logd"]) > 0.7,
        "investigation: within the warm components Lambda* adds little out of sample (cross-validated gain < 2)": IP["finer"]["1"]["cv_gain_lambda"] < 2,
        "checks: moderate smooth sky patterns barely inflate the tests (< 10% at sd 0.5); strong ones inflate all, the block bootstrap least":
            max(SPA["0.5"].get(k, 1) for k in ("perm", "wald", "block")) < 0.10
            and SPA["1.0"]["block"] <= min(SPA["1.0"]["perm"], SPA["1.0"]["wald"]),
    })

    # power and permutation checks (disc_power.py; made after the tests)
    PW, PM = load("results_disc_power.json"), load("results_disc_age_perm.json")
    thin = lambda n: f"{int(n):,}".replace(",", "\\,")
    OK_ = PM["Orion-K"]
    m["AgPermP"], m["AgPermNge"], m["AgPermN"] = f"{OK_['p']:.3f}", i0(OK_["n_ge"]), thin(OK_["n_perm"])
    m["AgPermMed"], m["AgPermNinefive"] = f"{OK_['null_median']:+.1f}", f"{OK_['null_95']:+.1f}"
    m["UscPermP"], m["UscPermN"], m["TaPermP"] = f2(PM["Upper Sco"]["p"]), i0(PM["Upper Sco"]["n_perm"]), f2(PM["Taurus"]["p"])
    U1, U2, T1_, T2_ = PW["U1"], PW["U2"], PW["T1"], PW["T2"]
    key = lambda g: f"{g:.2f}"
    m["PwUsOri"], m["PwUsFp"] = pct0(U1["at_orion"]["power"]), pct0(U1["grid"]["1.00"]["power"])
    m["PwUsNinety"], m["PwUsWiden"] = f2(U1["odds_90_below"]), f2(U1["widen"])
    m["PwUsHeldOri"] = pct0(U2["grid"][key(PW["orion_odds_per_sd"])]["power"])
    m["PwUsHeldSev"], m["PwUsHeldFp"] = pct0(U2["grid"]["0.70"]["power"]), pct0(U2["grid"]["1.00"]["power"])
    m["PwTaOri"], m["PwTaPred"] = pct0(T1_["at_orion"]["power"]), pct0(T1_["at_prediction"]["power"])
    m["PwTaWiden"] = f2(T1_["widen"])
    m["PwTaTwo"], m["PwTaTwoFp"] = pct0(T2_["grid"]["1.0"]["power"]), pct(T2_["grid"]["0.0"]["power"])
    m["PwTaThree"] = pct(T2_["grid"]["1.0"]["t3_frac_le_observed"])
    m["PwTaThreeHalf"], m["PwTaThreeNull"] = pct0(T2_["grid"]["0.5"]["t3_frac_le_observed"]), pct0(T2_["grid"]["0.0"]["t3_frac_le_observed"])
    m["PwTaThreeMed"] = f"{T2_['grid']['1.0']['t3_median']:+.1f}"
    m["PwNFixed"], m["PwNHeld"], m["PwNTt"] = thin(U1["grid"]["1.00"]["n"]), i0(U2["grid"]["1.00"]["n"]), thin(T2_["grid"]["1.0"]["n"])
    claims.update({
        "power: shuffled subgroup ages rarely match Orion's age gain (p < 0.01); in Upper Sco and Taurus they do (p > 0.05)":
            OK_["p"] < 0.01 and PM["Upper Sco"]["p"] > 0.05 and PM["Taurus"]["p"] > 0.05,
        "power: an Orion-sized Lambda* effect would be detected in Upper Sco by the primary test (>= 95%) and the held-out score (>= 90%)":
            U1["at_orion"]["power"] >= 0.95 and U2["grid"][key(PW["orion_odds_per_sd"])]["power"] >= 0.9,
        "power: without an effect the Upper Sco tests declare one in at most 5% of simulations":
            U1["grid"]["1.00"]["power"] <= 0.05 and U2["grid"]["1.00"]["power"] <= 0.05,
        "power: Taurus T1 detects an Orion-sized decrease more often than the predicted increase, which it detects in under 80%":
            T1_["at_orion"]["power"] > T1_["at_prediction"]["power"] and T1_["at_prediction"]["power"] < 0.8,
        "power: Taurus T2 would detect Orion's age coefficient in under half of simulations":
            T2_["grid"]["1.0"]["power"] < 0.5,
        "power: with Orion's age coefficient true, T3 is as low as observed in < 5% of simulations; with half of it, in > 5%":
            T2_["grid"]["1.0"]["t3_frac_le_observed"] < 0.05 and T2_["grid"]["0.5"]["t3_frac_le_observed"] > 0.05
            and T2_["grid"]["1.0"]["t3_median"] > 0,
    })

    # Sco-Cen as a fourth test (scocen_discs.py, fixed in advance)
    SC, SPW, SDR = load("results_scocen_discs.json"), load("results_scocen_discs_power.json"), load("results_scocen_discs_dryrun.json")
    SI = SC["inputs"]
    import scocen_discs as scd
    st_ = scd.load()
    sa_, sy_ = 10 ** np.asarray(st_["log_age_group"], float), np.asarray(st_["disc"], int)
    m["ScN"], m["ScNd"], m["ScNg"] = thin(SC["n"]), i0(SC["n_disc"]), i0(SC["n_groups"])
    ag_ = [v["age_myr"] for v in SI["groups"].values()]
    m["ScAgeMin"], m["ScAgeMax"], m["ScSpan"] = f1(min(ag_)), f1(max(ag_)), f2(SI["age_span_dex"])
    m["ScRho"], m["ScPred"] = f"{SI['rho_lambda_age_sample']:+.2f}", f2(SI["predicted_odds_per_sd"])
    m["ScFracYoung"], m["ScFracMid"], m["ScFracOld"] = (pct0(sy_[(sa_ >= lo) & (sa_ < hi)].mean()) for lo, hi in ((0, 5), (5, 8), (8, 99)))
    for tag, key in (("ScOne", "S1"), ("ScTwo", "S2"), ("ScThree", "S3")):
        nats(tag, SC[key], boot=True)
    m["ScOneBetter"] = i0(SC["S1"]["groups_better"])
    m["ScOneP"], m["ScOnePermN"], m["ScOnePermGe"] = f"{SC['S1']['perm']['p']:.4f}", thin(SC["S1"]["perm"]["n_perm"]), i0(SC["S1"]["perm"]["n_ge"])
    # the subgroups, not the stars, are the independent units of S1 and S2
    m["ScTwoBetter"] = i0(SC["S2"]["groups_better"])
    pg_out = {k_: v for k_, v in SC["S2"]["per_group"].items() if not k_.startswith("US/")}
    m["ScTwoBetterNoUs"], m["ScTwoNgNoUs"] = i0(sum(v > 0 for v in pg_out.values())), i0(len(pg_out))
    m["ScTwoMaxG"] = f1(max(SC["S2"]["per_group"].values()))
    m["ScOnePermMax"] = f"{SC['S1']['perm']['null_max']:+.1f}"
    claims.update({
        "Sco-Cen S1, S2: the per-subgroup gains add up to the total and no subgroup gives more than a quarter of it":
            all(abs(sum(SC[k]["per_group"].values()) - SC[k]["delta"]) < 0.1
                and max(SC[k]["per_group"].values()) < 0.25 * SC[k]["delta"] for k in ("S1", "S2")),
        "Sco-Cen S2: better in more than two thirds of the subgroups, subgroup bootstrap above 0":
            SC["S2"]["groups_better"] > 2 * SC["S2"]["n_groups"] / 3 and SC["S2"]["boot_ci"][0] > 0,
        "Sco-Cen S1 exceeds the largest gain from any of the age permutations":
            SC["S1"]["delta"] > SC["S1"]["perm"]["null_max"] and SC["S1"]["perm"]["n_ge"] == 0,
    })
    ad_ = SC["fit_A"]["age_odds_per_dex"]
    m["ScAgeDex"], m["ScAgeDexlo"], m["ScAgeDexhi"] = f3(ad_[0]), f3(ad_[1]), f3(ad_[2])
    m["ScAgeTwo"], m["ScAgeTwolo"], m["ScAgeTwohi"] = (f2(x ** np.log10(2)) for x in ad_)
    m["OriAgeDex"] = f3(np.exp(SI["beta_age_orion_per_dex"]))
    S4_, S5_, S6_ = SC["S4"], SC["S5"], SC["S6"]
    m["ScWithinOR"], m["ScWithinORlo"], m["ScWithinORhi"] = f2(S4_["odds"]), f2(S4_["ci_block"][0]), f2(S4_["ci_block"][1])
    nats("ScWithinCv", S4_["B_vs_A_spatial"])
    nats("ScFive", S5_)
    m["ScFiveBlo"], m["ScFiveBhi"] = f"{S5_['block_ci'][0]:+.1f}", f"{S5_['block_ci'][1]:+.1f}"
    m["ScSixOR"], m["ScSixORlo"], m["ScSixORhi"] = f2(S6_["odds"]), f2(S6_["ci_block"][0]), f2(S6_["ci_block"][1])
    m["ScSixN"], m["ScSixNd"], m["ScSixP"] = thin(S6_["n"]), i0(S6_["n_disc"]), f"{S6_['p_perm']:.4f}"
    G_ = SPW["grid"]
    m["ScPwFullOri"], m["ScPwFullTau"] = pct0(G_["Orion (Kounkel) | 1.0"]["S1"]), pct0(G_["Taurus | 1.0"]["S1"])
    m["ScPwHalfOri"], m["ScPwHalfTau"] = pct0(G_["Orion (Kounkel) | 0.5"]["S1"]), pct0(G_["Taurus | 0.5"]["S1"])
    m["ScPwNull"] = pct0(max(G_["Orion (Kounkel) | 0.0"]["S1"], G_["Taurus | 0.0"]["S1"]))
    m["ScDryMax"] = pct0(max(SDR["rates"][k] for k in ("S1", "S2", "S3", "S5", "S6")))
    SEC = SC["secondary"]
    nats("ScEmbOne", SEC["without embedded subgroups"]["S1"], boot=True)
    sec_one = [SEC[k]["S1"]["delta"] for k in SEC if "S1" in SEC[k]]
    m["ScSecMin"], m["ScSecMax"] = f"{min(sec_one):+.0f}", f"{max(sec_one):+.0f}"
    claims.update({
        "Sco-Cen S1 held: gain > 2 se, subgroup bootstrap above 0, permutation p < 0.05":
            SC["S1"]["held"] and SC["S1"]["delta"] > 2 * SC["S1"]["se"] and SC["S1"]["boot_ci"][0] > 0 and SC["S1"]["perm"]["p"] < 0.05,
        "Sco-Cen S2 held (Orion's age coefficient improves the predictions) and Orion's coefficient lies in Sco-Cen's interval":
            SC["S2"]["held"] and SC["orion_inside_age_ci"],
        "Sco-Cen S3 not held: Lambda* adds nothing beyond age for unseen subgroups (gain < 0)": not SC["S3"]["held"] and SC["S3"]["delta"] < 0,
        "Sco-Cen S5: Orion's Lambda* slope makes predictions worse (block interval below 0)": not S5_["held"] and S5_["block_ci"][1] < 0,
        "Sco-Cen S6: more discs at high Lambda* between subgroups (block interval above 1, above the age prediction)":
            S6_["ci_block"][0] > 1 and S6_["odds"] > SI["predicted_odds_per_sd"],
        "Sco-Cen S4 (reported): within subgroups the odds exceed 1 but the held-out gain is below 2 se":
            S4_["ci_block"][0] > 1 and S4_["B_vs_A_spatial"]["delta"] < 2 * S4_["B_vs_A_spatial"]["se"],
        "Sco-Cen: S1 and S2 held in every secondary":
            all(SEC[k][s_]["held"] for k in SEC for s_ in ("S1", "S2") if s_ in SEC[k]),
        "Sco-Cen dry run: S1-S3, S5 and S6 declared in at most 5% of shuffles": max(SDR["rates"][k] for k in ("S1", "S2", "S3", "S5", "S6")) <= 0.05,
        "Sco-Cen power: S1 detects Orion's coefficient in >= 70% of simulations, half of it in <= 30%, none in <= 5%":
            min(G_["Orion (Kounkel) | 1.0"]["S1"], G_["Taurus | 1.0"]["S1"]) >= 0.7
            and max(G_["Orion (Kounkel) | 0.5"]["S1"], G_["Taurus | 0.5"]["S1"]) <= 0.3
            and max(G_["Orion (Kounkel) | 0.0"]["S1"], G_["Taurus | 0.0"]["S1"]) <= 0.05,
        "Sco-Cen: disc fractions fall with subgroup age (young > middle > old)":
            sy_[sa_ < 5].mean() > sy_[(sa_ >= 5) & (sa_ < 8)].mean() > sy_[sa_ >= 8].mean(),
    })
    # alternative ages and the embedded subgroups, from the fixed secondaries
    s2_ages = [SC["S2"]["delta"]] + [SEC[f"ages {c}"]["S2"]["delta"] for c in scd.AGE_COLS[1:]]
    m["ScAgeAltMin"], m["ScAgeAltMax"] = f"{min(s2_ages):+.0f}", f"{max(s2_ages):+.0f}"
    nats("ScEmbTwo", SEC["without embedded subgroups"]["S2"], boot=True)
    m["ScEmbNg"] = i0(SEC["without embedded subgroups"]["S2"]["n_groups"])

    # checks made after the Sco-Cen tests (scocen_posthoc.py): overlap with Upper Sco, Sco-Cen without it, and
    # Orion's coefficient uncertainty carried into the transfer
    PH = load("results_scocen_posthoc.json")
    ov, wo, uo, un = PH["overlap"], PH["without_us"], PH["us_only"], PH["orion_uncertainty"]
    m["OvUsNg"], m["OvUsN"], m["OvUsNd"] = i0(len(ov["us_groups_in_scocen"])), thin(ov["us_n_in_scocen"]), i0(ov["us_n_disc_in_scocen"])
    m["OvUsPct"], m["OvUsDiscPct"] = pct0(ov["us_n_in_scocen"] / ov["scocen_n"]), pct0(ov["us_n_disc_in_scocen"] / ov["scocen_n_disc"])
    m["OvShared"], m["OvPrimN"] = i0(ov["primary_shared"]), thin(ov["primary_n"])
    m["OvSharedPct"] = pct0(ov["primary_shared"] / ov["primary_n"])
    m["PhWoN"], m["PhWoNd"], m["PhWoNg"] = thin(wo["n"]), i0(wo["n_disc"]), i0(wo["n_groups"])
    nats("PhWoOne", wo["S1"], boot=True)
    nats("PhWoTwo", wo["S2"], boot=True)
    nats("PhWoThree", wo["S3"])
    nats("PhWoFive", wo["S5"])
    m["PhWoOneP"], m["PhWoPermN"] = f"{wo['S1']['perm']['p']:.4f}", thin(wo["S1"]["perm"]["n_perm"])
    m["PhWoTwoBetter"] = i0(wo["S2"]["groups_better"])
    m["PhWoSixOR"], m["PhWoSixORlo"], m["PhWoSixORhi"] = f2(wo["S6"]["odds"]), f2(wo["S6"]["ci_block"][0]), f2(wo["S6"]["ci_block"][1])
    wo_ages = [wo["S2"]["delta"]] + [v["S2"]["delta"] for v in wo["other_ages"].values()]
    m["PhWoAgeMin"], m["PhWoAgeMax"] = f"{min(wo_ages):+.0f}", f"{max(wo_ages):+.0f}"
    nats("PhUsTwo", uo["S2"], boot=True); nats("PhUsOne", uo["S1"], boot=True)
    us_ages = [v["age_myr"] for k_, v in SI["groups"].items() if k_.startswith("US/")]
    m["PhUsAgeMin"], m["PhUsAgeMax"] = f1(min(us_ages)), f1(max(us_ages))
    m["PhUsTwoBetter"], m["PhUsNg"] = i0(uo["S2"]["groups_better"]), i0(uo["S2"]["n_groups"])
    for tg, k in (("PhUn", "full"), ("PhWoUn", "without_us")):
        r_ = un[k]
        m[f"{tg}Steep"], m[f"{tg}Shallow"] = f"{r_['orion_lo']['delta']:+.0f}", f"{r_['orion_hi']['delta']:+.0f}"
        nats(f"{tg}Avg", r_["averaged"], boot=True)
        m[f"{tg}Pos"] = pct0(r_["averaged"]["draw_frac_positive"])
    m["PhUnNdraw"] = i0(un["full"]["averaged"]["n_draw"])
    oa = PH["orion_age_odds_per_dex"]
    m["PhOriTwoLo"], m["PhOriTwoHi"] = f2(oa[1] ** np.log10(2)), f2(oa[2] ** np.log10(2))
    held_ = lambda c: c["delta"] > 2 * c["se"] and c["boot_ci"][0] > 0
    claims.update({
        "posthoc: the Sco-Cen sample contains all nine Upper Sco subgroups, and about half of the Upper Sco stars":
            len(ov["us_groups_in_scocen"]) == 9 and 0.4 < ov["primary_shared"] / ov["primary_n"] < 0.65,
        "posthoc: without Upper Sco, S1 (with permutation p < 0.05) and S2 hold, S3 does not":
            held_(wo["S1"]) and wo["S1"]["perm"]["p"] < 0.05 and held_(wo["S2"]) and not held_(wo["S3"]),
        "posthoc: without Upper Sco, Orion's density relation makes predictions worse and the sign test stays above 1":
            wo["S5"]["block_ci"][1] < 0 and wo["S6"]["ci_block"][0] > 1,
        "posthoc: without Upper Sco, S2 holds with every age column":
            all(held_(v["S2"]) for v in wo["other_ages"].values()),
        "posthoc: the transfer gains at both ends of Orion's interval and when averaged over its uncertainty":
            all(un[k]["orion_lo"]["delta"] > 0 and un[k]["orion_hi"]["delta"] > 0 and held_(un[k]["averaged"]) for k in un),
        "posthoc: Upper Sco alone, the subgroup bootstrap of S2 includes 0 (only nine subgroups)":
            uo["S2"]["boot_ci"][0] < 0,
        "posthoc: most of the full-sample S2 gain comes from outside Upper Sco":
            sum(v for k_, v in SC["S2"]["per_group"].items() if not k_.startswith("US/")) > 0.6 * SC["S2"]["delta"],
    })

    # the four regions against the age prediction (disc_synthesis.py, made afterwards)
    SY = load("results_disc_synthesis.json")
    for reg, tg in (("Orion", "Ori"), ("Upper Sco", "Usc"), ("Taurus", "Ta"), ("Sco-Cen", "Sc")):
        r_ = SY["regions"][reg]
        m[f"Sy{tg}OR"], m[f"Sy{tg}ORlo"], m[f"Sy{tg}ORhi"] = f2(r_["odds"]), f2(r_["ci_block"][0]), f2(r_["ci_block"][1])
        m[f"Sy{tg}Pred"] = f2(r_["predicted"])
    for reg, tg in (("Orion", "Ori"), ("Taurus", "Ta"), ("Sco-Cen", "Sc")):
        Q = SY["quintiles"][reg]
        m[f"Sy{tg}Qlo"], m[f"Sy{tg}Qhi"] = f2(Q["bins"][0]["rel"]), f2(Q["bins"][-1]["rel"])
        m[f"Sy{tg}Base"] = pct0(Q["base"])
    side = lambda r_: (r_["ci_block"][0] > 1 and r_["predicted"] > 1) or (r_["ci_block"][1] < 1 and r_["predicted"] < 1) \
        or (r_["ci_block"][0] <= r_["predicted"] <= r_["ci_block"][1])
    RS = SY["regions"]
    claims.update({
        "synthesis: in every region the age prediction lies on the observed side of 1 or inside the observed interval":
            all(side(r_) for r_ in RS.values()),
        "synthesis: discs are rarer at high Lambda* in Orion and commoner in Sco-Cen (intervals exclude 1, opposite sides)":
            RS["Orion"]["ci_block"][1] < 1 < RS["Sco-Cen"]["ci_block"][0],
        "synthesis: in Orion and Sco-Cen the observed relation is steeper than the subgroup ages predict":
            all(abs(np.log(RS[k]["odds"])) > abs(np.log(RS[k]["predicted"])) for k in ("Orion", "Sco-Cen")),
        "synthesis: the predictions lie inside the observed intervals in Upper Sco and Taurus":
            all(RS[k]["ci_block"][0] <= RS[k]["predicted"] <= RS[k]["ci_block"][1] for k in ("Upper Sco", "Taurus")),
        "synthesis: disc fraction falls across Lambda* quintiles in Orion and rises in Sco-Cen (last over first)":
            SY["quintiles"]["Orion"]["bins"][-1]["rel"] < SY["quintiles"]["Orion"]["bins"][0]["rel"]
            and SY["quintiles"]["Sco-Cen"]["bins"][-1]["rel"] > SY["quintiles"]["Sco-Cen"]["bins"][0]["rel"],
    })

    bad = [k for k, v in claims.items() if not v]
    if bad:
        raise SystemExit("claims that no longer hold:\n  " + "\n  ".join(bad))
    m["NClaims"] = i0(len(claims))
    out = ["% Generated by scripts/disc_paper_numbers.py in the lodestar repository -- do not edit by hand."]
    out += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(m.items())]
    text = "\n".join(out) + "\n"
    (DATA / "numbers_disc.tex").write_text(text)
    print(f"wrote {DATA / 'numbers_disc.tex'} ({len(m)} macros); {len(claims)} claims hold")
    # the A&A rewrite; the version submitted to The Open Journal of Astrophysics (disc-environment/) keeps its own copy
    paper = Path(os.environ.get("LODESTAR_PAPER", ROOT.parent / "lodestar-paper")) / "disc-aa"
    if paper.is_dir():
        (paper / "numbers.tex").write_text(text)
        print(f"   copied to {paper / 'numbers.tex'}")


if __name__ == "__main__":
    main()
