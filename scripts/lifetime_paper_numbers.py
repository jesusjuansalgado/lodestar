"""
Numbers for the disc-lifetime paper: data/numbers_lifetime.tex.

Reads the result files of the disc-lifetime study -- so far disc_polnitzky
(the comparison with Polnitzky et al. 2026 in Sco-Cen), disc_polnitzky_fit (their
fit reproduced, and the path from their value to ours) and the joint model of
disc_referee -- and writes the macros after checking the claims the text
makes. No number in that paper is typed by hand. The disc-environment paper
keeps its own numbers (disc_paper_numbers.py); nothing here changes them.

    python scripts/lifetime_paper_numbers.py

If a manuscript checkout exists (the directory in LODESTAR_PAPER, or
../lodestar-paper next to this repository), the macros are also copied to its
disc-lifetime/numbers.tex.
"""
import json
import os
from pathlib import Path

from lodestar.paths import DATA, ROOT

POLNITZKY_TAU, POLNITZKY_TAU_SE = 5.8, 0.3   # their published e-folding time (Myr), PARSEC BP-RP ages


def load(name):
    return json.loads((DATA / name).read_text())


def f1(x): return f"{x:.1f}"
def f2(x): return f"{x:.2f}"
def i0(x): return f"{int(round(x))}"
def pct0(x): return f"{100 * x:.0f}"
def thin(n): return f"{n:,}".replace(",", "\\,")


def polnitzky(m, claims):
    """Sco-Cen e-folding times on two age scales and two disc censuses (disc_polnitzky.py)."""
    PZ = load("results_disc_polnitzky.json")
    th, ou = PZ["fits"]["theirs (CCD, all members)"], PZ["fits"]["ours (W1-W2 strong discs, isolated)"]
    m["PzTau"], m["PzTauSe"] = f1(POLNITZKY_TAU), f1(POLNITZKY_TAU_SE)
    m["PzNg"], m["PzNtheirs"] = i0(PZ["n_shared"]), i0(PZ["n_clusters_theirs"])
    for src, tg in ((th, "Th"), (ou, "Ou")):
        for sc, st in (("BHAC15 BP-RP", "B"), ("PARSEC BP-RP", "P")):
            r = src[sc]
            m[f"Pz{tg}{st}"], m[f"Pz{tg}{st}Lo"], m[f"Pz{tg}{st}Hi"] = f1(r["tau"]), f1(r["ci95"][0]), f1(r["ci95"][1])
    al = PZ["theirs_all_own_ages"]
    m["PzThAll"], m["PzThAllLo"], m["PzThAllHi"] = f1(al["tau"]), f1(al["ci95"][0]), f1(al["ci95"][1])
    ST = PZ["stars"]
    m["PzTheyFind"], m["PzWeFind"], m["PzNstars"] = (pct0(ST["their_recall_of_ours"]), pct0(ST["our_recall_of_theirs"]),
                                                     thin(ST["n_both"]))
    m["PzScale"] = f1(ou["PARSEC BP-RP"]["tau"] / ou["BHAC15 BP-RP"]["tau"])
    m["PzCensus"] = pct0(th["PARSEC BP-RP"]["tau"] / ou["PARSEC BP-RP"]["tau"] - 1)
    claims.update({
        "Polnitzky: PARSEC ages lengthen tau over BHAC15 for both censuses":
            all(s["PARSEC BP-RP"]["tau"] > s["BHAC15 BP-RP"]["tau"] for s in (th, ou)),
        "Polnitzky: their broader census gives a longer tau than ours on both age scales":
            all(th[sc]["tau"] > ou[sc]["tau"] for sc in ("BHAC15 BP-RP", "PARSEC BP-RP")),
        "Polnitzky: their census contains nearly all our discs (> 95%), ours misses a third of theirs":
            ST["their_recall_of_ours"] > 0.95 and ST["our_recall_of_theirs"] < 0.75,
        "Polnitzky: clusters matched by name agree in age (median ratio within 1%)":
            abs(PZ["their_age_over_parsec_bprp"] - 1) < 0.01,
        "Polnitzky: refitted on all their clusters, their census gives a tau longer than their published 5.8 Myr":
            al["tau"] > POLNITZKY_TAU,
    })


def reproduction(m, claims):
    """Their fit reproduced, the path from their value to ours, and the fit x age x census grid
    (disc_polnitzky_fit.py)."""
    R = load("results_disc_polnitzky_fit.json")
    rp, pub = R["reproduce"], R["published"]
    m["RpTau"], m["RpTauM"], m["RpTauP"] = f2(rp["fiducial CCD"]["tau"]["median"]), f2(rp["fiducial CCD"]["tau"]["minus"]), \
        f2(rp["fiducial CCD"]["tau"]["plus"])
    m["RpPub"], m["RpPubM"], m["RpPubP"] = (f2(pub["fiducial CCD"][x]) for x in ("median", "minus", "plus"))
    m["RpFz"], m["RpTz"] = f2(rp["fiducial CCD"]["f0"]["median"]), f2(rp["fiducial CCD"]["t0"]["median"])
    m["RpNoOut"], m["RpNoOutPub"] = f2(rp["fiducial CCD, no outlier component"]["tau"]["median"]), \
        f2(pub["fiducial CCD, no outlier component"]["median"])
    diff = {k: abs(rp[k]["tau"]["median"] - pub[k]["median"]) for k in pub}
    close = [k for k, d in diff.items() if d < 0.1]
    m["RpNpub"], m["RpNclose"] = i0(len(pub)), i0(len(close))
    m["RpMaxDiff"] = f2(max(diff[k] for k in close))
    m["RpRuwe"], m["RpRuwePub"] = f2(rp["fiducial CCD, RUWE<1.4"]["tau"]["median"]), f2(pub["fiducial CCD, RUWE<1.4"]["median"])
    m["RpNcl"] = i0(rp["fiducial CCD"]["n_clusters"])
    P = {p["step"].split(",")[0].split(" (")[0]: p["tau"] for p in R["path"]}
    keys = ["their fit", "without the outlier component", "binomial maximum likelihood", "without the embedded subgroups",
            "only the clusters both studies classify", "PARSEC BP-RP ages from the SigMA catalogue", "BHAC15 BP-RP ages",
            "our census"]
    assert all(k in P for k in keys), sorted(P)
    for k, tg in zip(keys, ("Fit", "NoOut", "Bin", "NoEmb", "Shared", "Sigma", "Bhac", "Ours")):
        m[f"Pa{tg}"] = f1(P[k])
    CL = R["clusters"]
    m["PaNemb"], m["PaNother"] = i0(len(CL["embedded"])), i0(len(CL["not_shared"]))
    G, GD = R["grid"], R["grid_detail"]
    for fit, ft in (("their fit", "Y"), ("binomial", "M")):
        for scale, st in (("PARSEC", "P"), ("BHAC15", "H")):
            for census, ct in (("theirs", "T"), ("ours", "O")):
                key, tg = f"{fit}|{scale}|{census}", f"Gr{ft}{st}{ct}"
                m[tg] = f1(G[key])
                d = GD[key]
                if fit == "their fit":
                    m[f"{tg}Lo"], m[f"{tg}Hi"] = f1(d["tau"]["hdi68"][0]), f1(d["tau"]["hdi68"][1])
                else:
                    m[f"{tg}Lo"], m[f"{tg}Hi"] = f1(d["ci95"][0]), f1(d["ci95"][1])
    F = R["factors"]
    m["FcFit"], m["FcAge"], m["FcCensus"] = (f1(F[k]) if k != "fit (their Bayesian fit over binomial ML)" else f2(F[k])
                                             for k in ("fit (their Bayesian fit over binomial ML)",
                                                       "age scale (PARSEC over BHAC15)", "census (theirs over ours)"))
    ratios = lambda a, b, pos: [G[k] / G["|".join(b if i == pos else x for i, x in enumerate(k.split("|")))]
                                for k in G if k.split("|")[pos] == a]
    age_r, cen_r = ratios("PARSEC", "BHAC15", 1), ratios("theirs", "ours", 2)
    m["FcAgeLo"], m["FcAgeHi"] = f1(min(age_r)), f1(max(age_r))
    m["FcCensusLo"], m["FcCensusHi"] = f1(min(cen_r)), f1(max(cen_r))
    RJ = load("results_disc_referee.json")["joint"]["tau_myr"]["tau"]
    yho = GD["their fit|BHAC15|ours"]["tau"]["hdi68"]
    claims.update({
        "reproduction: their fiducial value reproduced within 0.1 Myr": diff["fiducial CCD"] < 0.1,
        "reproduction: all published values but RUWE<1.4 within 0.1 Myr":
            set(pub) - set(close) == {"fiducial CCD, RUWE<1.4"},
        "reproduction: RUWE<1.4 is the exception, off by more than 0.3 Myr": diff["fiducial CCD, RUWE<1.4"] > 0.3,
        "path: the outlier component shortens tau": P["their fit"] < P["without the outlier component"],
        "path: the clusters not shared shorten tau (binomial on 33 shorter than on the shared ones)":
            P["binomial maximum likelihood"] < P["only the clusters both studies classify"],
        "grid: on the shared clusters their own fit and census give a tau longer than their published value":
            G["their fit|PARSEC|theirs"] > pub["fiducial CCD"]["median"],
        "grid: PARSEC ages lengthen tau in every combination, by more than 1.5": min(age_r) > 1.5,
        "grid: their census lengthens tau in every combination": min(cen_r) > 1,
        "grid: the age scale is the largest of the three factors":
            F["age scale (PARSEC over BHAC15)"] > max(F["census (theirs over ours)"], 1 / F["fit (their Bayesian fit over binomial ML)"]),
        "grid: their fit gives a shorter tau than the binomial one in every combination":
            all(G[f"their fit|{s}|{c}"] < G[f"binomial|{s}|{c}"] for s in ("PARSEC", "BHAC15") for c in ("theirs", "ours")),
        "grid: their fit on our setup (BHAC15, our census) contains the joint model's tau in its 68% interval":
            yho[0] <= RJ <= yho[1],
    })


def joint(m, claims):
    """The disc-environment study's joint three-region model (disc_referee.py joint): one e-folding time in Myr."""
    RJ = load("results_disc_referee.json")["joint"]
    t = RJ["tau_myr"]
    m["JtTau"], m["JtTauLo"], m["JtTauHi"] = f1(t["tau"]), f1(t["ci95"][0]), f1(t["ci95"][1])
    claims["joint: its interval lies below the published Polnitzky e-folding time"] = t["ci95"][1] < POLNITZKY_TAU


def main():
    m, claims = {}, {}
    joint(m, claims)
    polnitzky(m, claims)
    reproduction(m, claims)

    bad = [k for k, v in claims.items() if not v]
    if bad:
        raise SystemExit("claims that no longer hold:\n  " + "\n  ".join(bad))
    m["NClaims"] = i0(len(claims))
    out = ["% Generated by scripts/lifetime_paper_numbers.py in the lodestar repository -- do not edit by hand."]
    out += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(m.items())]
    text = "\n".join(out) + "\n"
    (DATA / "numbers_lifetime.tex").write_text(text)
    print(f"wrote {DATA / 'numbers_lifetime.tex'} ({len(m)} macros); {len(claims)} claims hold")
    paper = Path(os.environ.get("LODESTAR_PAPER", ROOT.parent / "lodestar-paper")) / "disc-lifetime"
    if paper.is_dir():
        (paper / "numbers.tex").write_text(text)
        print(f"   copied to {paper / 'numbers.tex'}")


if __name__ == "__main__":
    main()
