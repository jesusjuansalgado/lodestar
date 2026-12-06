"""
Young-star discs against local density: step 17, are the Orion populations real?

disc_generations.py found that in 25 Ori and the ONC a kinematically cold
component (from tangential velocities) is denser, older and almost free of
discs, and that separating it weakens the density effect. Two checks that do
not rely on our own decomposition:

  1 literature  Hunt & Reffert (2023, A&A 673, A114; J/A+A/673/A114) cluster
    clusters    the Gaia DR3 sky independently and give each cluster an age.
                Within each of our named groups, stars are labelled by their
                Hunt & Reffert cluster (Briceno 1 is the 25 Ori cluster) or as
                diffuse (in no cluster). The disc test is repeated with named
                group x cluster label x colour x G strata, and within the
                diffuse and the clustered stars separately; disc fractions,
                Lambda* and the Hunt & Reffert ages are compared per cluster.

  2 radial      Stars with precise radial velocities (APOGEE, Kounkel et al.
    velocities  2018; Gaia-ESO, Jackson et al. 2022) test whether the cold and
                warm components found on the sky are also distinct along the
                line of sight (robust dispersion and median of the radial
                velocity), and three-dimensional Gaussian mixtures are fitted
                where there are enough stars.

    python scripts/disc_populations.py   -> data/results_disc_populations.json, data/disc_orion_components.ecsv
"""
import io
import json
import warnings
from pathlib import Path

import numpy as np
import requests
from astropy.io.votable import parse_single_table
from astropy.table import Table, join, unique
from scipy.stats import fisher_exact, spearmanr

from lodestar.paths import DATA, data

import disc_density as dd
import disc_generations as dgn
import disc_traceback as dt
import disc_validation as dv

warnings.filterwarnings("ignore")
BOX = {"RA_ICRS": "75..92", "DE_ICRS": "-14..16", "Plx": "1.9..3.6"}
NAMED = ("ONC", "25 Ori/OB1a", "$\\lambda$ Ori", "$\\sigma$ Ori")


def log(*a):
    print(*a, flush=True)


def hunt2023():
    """Hunt & Reffert (2023) members and clusters in the Orion box (cached)."""
    out = {}
    for tab, cols, name in (("members", "Name,ID,GaiaDR3,Prob,RV", "ref_hunt2023_orion_members"),
                            ("clusters", "Name,ID,N,RA_ICRS,DE_ICRS,Plx,logAge16,logAge50,logAge84,r50", "ref_hunt2023_orion_clusters")):
        f = Path(data(f"{name}.ecsv"))
        if not f.exists():
            r = requests.get(dv.VIZ, params={"-source": f"J/A+A/673/A114/{tab}", "-out.max": "unlimited", "-out": cols, **BOX},
                             timeout=900)
            r.raise_for_status()
            parse_single_table(io.BytesIO(r.content)).to_table().write(f, format="ascii.ecsv", overwrite=True)
        out[tab] = Table.read(f)
    m = out["members"]
    mt = Table({"dr3_source_id": np.asarray(m["GaiaDR3"], np.int64), "hr_cluster": dv.st(m, "Name"), "hr_prob": dv.fl(m, "Prob")})
    mt = unique(mt[np.argsort(-mt["hr_prob"])], keys="dr3_source_id", keep="first")
    c = out["clusters"]
    ages = {str(n): (float(a), float(lo), float(hi)) for n, a, lo, hi in zip(c["Name"], c["logAge50"], c["logAge16"], c["logAge84"])}
    return mt, ages


# ------------------------------------------------------------------ test 1
def literature_clusters(o):
    mt, ages = hunt2023()
    oo = join(o, mt, keys="dr3_source_id", join_type="left")
    g = np.asarray(oo["group"]).astype(str)
    lab_hr = dv.st(oo, "hr_cluster")
    lab_hr = np.where(lab_hr == "", "diffuse", lab_hr)
    oo["hr"] = lab_hr
    disc = np.asarray(oo["disc"], int)
    lam = np.asarray(oo["lam4"], float)
    named = np.isin(g, NAMED)
    out = {"n_named": int(named.sum()), "n_in_cluster": int((named & (lab_hr != "diffuse")).sum())}
    rows = []
    for gg in NAMED:
        for c in np.unique(lab_hr[named & (g == gg)]):
            k = named & (g == gg) & (lab_hr == c)
            if k.sum() < 10:
                continue
            a = ages.get(c)
            rows.append(dict(group=gg, cluster=c, n=int(k.sum()), discs=int(disc[k].sum()), disc_frac=float(disc[k].mean()),
                             lam_med=float(np.median(lam[k])), log_age=a[0] if a else None,
                             log_age_range=[a[1], a[2]] if a else None))
    out["table"] = rows
    log("   named group / Hunt & Reffert cluster: stars, discs, median Lambda*, log age")
    for r in rows:
        log(f"     {r['group']:14s} {r['cluster']:14s} {r['n']:4d}  {r['discs']:3d} ({r['disc_frac']:.3f})  {r['lam_med']:+.2f}  "
            + (f"{r['log_age']:.2f}" if r["log_age"] else "  --"))
    out["clustered_vs_diffuse"] = {}
    for gg in NAMED:
        c = named & (g == gg) & (lab_hr != "diffuse")
        d = named & (g == gg) & (lab_hr == "diffuse")
        if c.sum() >= 20 and d.sum() >= 20:
            tab = [[int(disc[c].sum()), int(c.sum() - disc[c].sum())], [int(disc[d].sum()), int(d.sum() - disc[d].sum())]]
            out["clustered_vs_diffuse"][gg] = dict(clustered_n=int(c.sum()), clustered_discs=tab[0][0], diffuse_n=int(d.sum()),
                                                   diffuse_discs=tab[1][0], fisher_p=float(fisher_exact(tab)[1]),
                                                   clustered_lam_med=float(np.median(lam[c])), diffuse_lam_med=float(np.median(lam[d])))
            r = out["clustered_vs_diffuse"][gg]
            log(f"   {gg:14s} in a cluster {r['clustered_discs']}/{r['clustered_n']} (Lambda* {r['clustered_lam_med']:+.2f}),"
                f" diffuse {r['diffuse_discs']}/{r['diffuse_n']} ({r['diffuse_lam_med']:+.2f}); Fisher p = {r['fisher_p']:.2g}")
    clus = [r for r in rows if r["cluster"] != "diffuse" and r["log_age"]]
    if len(clus) >= 5:
        out["across_clusters"] = dict(n=len(clus),
                                      spearman_disc_age=float(spearmanr([r["disc_frac"] for r in clus], [r["log_age"] for r in clus]).statistic),
                                      p_disc_age=float(spearmanr([r["disc_frac"] for r in clus], [r["log_age"] for r in clus]).pvalue),
                                      spearman_disc_lambda=float(spearmanr([r["disc_frac"] for r in clus], [r["lam_med"] for r in clus]).statistic),
                                      p_disc_lambda=float(spearmanr([r["disc_frac"] for r in clus], [r["lam_med"] for r in clus]).pvalue))
        A = out["across_clusters"]
        log(f"   across {A['n']} clusters: disc fraction vs log age Spearman {A['spearman_disc_age']:+.2f} (p={A['p_disc_age']:.2f}),"
            f" vs median Lambda* {A['spearman_disc_lambda']:+.2f} (p={A['p_disc_lambda']:.2f})")
    sub = oo[named]
    res = {}
    for name, rows_mask, col in (("named groups", np.ones(len(sub), bool), "group"),
                                 ("named group x cluster label", np.ones(len(sub), bool), "both"),
                                 ("diffuse stars only", np.asarray(sub["hr"]) == "diffuse", "group"),
                                 ("clustered stars only", np.asarray(sub["hr"]) != "diffuse", "both")):
        t = sub[rows_mask].copy()
        t["group"] = np.char.add(np.char.add(np.asarray(t["group"]).astype(str), "|"), np.asarray(t["hr"]).astype(str)) \
            if col == "both" else t["group"]
        r = dd.test(f"Orion, isolated, {name}", t, *dd.strata(t, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS))
        res[name] = {k: v for k, v in r.items() if k != "groups"}
    out["tests"] = res
    return out, oo


# ------------------------------------------------------------------ test 2
def radial_velocities():
    """APOGEE and Gaia-ESO radial velocities for the full Orion sample (APOGEE preferred)."""
    s, _, _ = dt.sample()
    t4 = Table.read(data("orion_dr4_match.ecsv"))["dr4_source_id", "dr3_source_id"]
    s = join(s, t4, keys="dr4_source_id", join_type="left")
    j = dv.ref("J/MNRAS/509/1664/table3", "jackson2022_members")
    jt = Table({"dr3_source_id": np.ma.filled(np.ma.asarray(j["GaiaEDR3"]).astype(np.int64), -1), "rv_ges": dv.fl(j, "RV")})
    jt = unique(jt[np.isfinite(jt["rv_ges"]) & (jt["dr3_source_id"] > 0)], keys="dr3_source_id")
    s = join(s, jt, keys="dr3_source_id", join_type="left")
    ra, rg = dv.fl(s, "rv_apogee"), dv.fl(s, "rv_ges")
    s["rv_obs"] = np.where(np.isfinite(ra), ra, rg)
    return s


def robust_sd(x):
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def three_d(o):
    s = radial_velocities()
    vel, _ = dgn.assign_components()
    s = join(s, vel["dr4_source_id", "vx", "vy", "vcomp"], keys="dr4_source_id")
    g = np.asarray(s["group"]).astype(str)
    vc = np.asarray(s["vcomp"]).astype(str)
    rv = np.asarray(s["rv_obs"], float)
    out = {"by_group": {}, "mixtures": {}}
    log("   radial velocities of the components found on the sky (robust sd, median; km/s)")
    for gg in NAMED:
        k = (g == gg) & np.isfinite(rv)
        med = np.median(rv[k]) if k.sum() else np.nan
        ok = k & (np.abs(rv - med) < 15)
        rows = {}
        for comp in ("cold", "mid", "hot", "single"):
            m = ok & (vc == f"{gg}|{comp}")
            if m.sum() >= 8:
                rows[comp] = dict(n=int(m.sum()), rv_median=float(np.median(rv[m])), rv_sd=robust_sd(rv[m]))
        out["by_group"][gg] = rows
        log(f"     {gg:14s} " + "; ".join(f"{c} {r['n']} stars: sd {r['rv_sd']:.2f}, median {r['rv_median']:.2f}" for c, r in rows.items()))
        # three-dimensional mixture where there are enough stars
        if ok.sum() >= 60:
            X = np.column_stack([np.asarray(s["vx"], float)[ok], np.asarray(s["vy"], float)[ok], rv[ok] - med])
            rng = np.random.default_rng(200)
            fits = {kk: dgn.gmm(X, kk, rng, n_init=20) for kk in (1, 2, 3)}
            kb = min(fits, key=lambda kk: fits[kk][1])
            r, _, w, mu, cov = fits[kb]
            lab3 = np.argmax(r, 1)
            disp = [float(np.sqrt(np.trace(c) / 3)) for c in cov]
            ids = np.asarray(s["dr4_source_id"], np.int64)[ok]
            t3 = Table({"dr4_source_id": ids, "c3": lab3})
            oo = join(o, t3, keys="dr4_source_id")
            comps = []
            for j in range(kb):
                m = np.asarray(oo["c3"]) == j
                comps.append(dict(weight=float(w[j]), sigma_kms=disp[j], n_test=int(m.sum()),
                                  discs=int(np.asarray(oo["disc"], int)[m].sum()),
                                  lam_med=float(np.median(np.asarray(oo["lam4"], float)[m])) if m.any() else None))
            # agreement with the sky-plane components
            cold2 = vc[ok] == f"{gg}|cold"
            coldest = int(np.argmin(disp))
            agree = float(np.mean((lab3 == coldest) == cold2)) if kb > 1 and cold2.any() else None
            out["mixtures"][gg] = dict(n=int(ok.sum()), k_best=int(kb), components=comps, agreement_cold=agree)
            log(f"     {gg:14s} 3D mixture on {ok.sum()} stars: {kb} component(s), dispersions "
                + ", ".join(f"{d:.2f}" for d in disp) + " km/s; test stars (discs) "
                + ", ".join(f"{c['n_test']} ({c['discs']})" for c in comps)
                + (f"; same cold/warm call as on the sky for {agree:.0%}" if agree is not None else ""))
    return out


def main():
    o = dgn.with_indicators()
    out = {}
    log("\n== test 1: Hunt & Reffert (2023) clusters within our groups")
    out["literature"], _ = literature_clusters(o)
    for name, r in out["literature"]["tests"].items():
        log(f"   {name:28s} odds {r['odds_ratio_per_lambda']:.2f} [{r['or_ci95'][0]:.2f}, {r['or_ci95'][1]:.2f}] p={r['p_perm']:.3f}"
            f"  ({r['n']} stars, {r['n_disc']} discs, {r['n_strata']} strata)")
    log("\n== test 2: radial velocities")
    out["radial"] = three_d(o)
    # per-star table for the figure: every member of the named groups, its velocity component, sky position, disc
    import disc_review as drv
    vel, _ = dgn.assign_components()
    env = Table.read(data("disc_env_orion.ecsv"))["dr4_source_id", "X", "Y", "Z", "lam4"]
    t = join(vel["dr4_source_id", "vx", "vy", "grp_all", "vcomp"], env, keys="dr4_source_id")
    t = t[np.isin(np.asarray(t["grp_all"]).astype(str), NAMED)]
    l, b = drv.lb(t)
    t["l"], t["b"] = l, b
    dsc = {int(a): int(x) for a, x in zip(o["dr4_source_id"], o["disc"])}
    t["disc"] = [dsc.get(int(a), -1) for a in t["dr4_source_id"]]
    t["dr4_source_id", "grp_all", "vcomp", "vx", "vy", "l", "b", "lam4", "disc"].write(
        DATA / "disc_orion_components.ecsv", format="ascii.ecsv", overwrite=True)
    (DATA / "results_disc_populations.json").write_text(json.dumps(out, indent=2))
    log(f"\nwrote {DATA / 'results_disc_populations.json'}")


if __name__ == "__main__":
    main()
