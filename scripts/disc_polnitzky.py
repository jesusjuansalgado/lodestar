"""
Disc lifetime in Sco-Cen: comparison with Polnitzky et al. (2026, A&A 707, A216), who find an e-folding time of
5.8 +- 0.3 Myr, against 2.6 Myr from the joint three-region model of the disc study (disc_referee.py joint). First
step of the disc-lifetime study; the submitted disc-environment results are not changed by it. Clusters are matched
by name (their SigMAlabel numbering differs from the SigMA catalogue's) and kept only if their age agrees with the
PARSEC BP-RP age of Ratzenboeck et al. for that cluster to 5%; the embedded subgroups are left out, as they leave
out embedded populations.

  clusters  Per-cluster disc counts: theirs (colour-colour selection over four WISE/2MASS diagrams, all members) and
            ours (the disc study's WISE W1-W2 strong-disc flag on isolated stars, Sco-Cen sample of scocen_discs.py), with
            each of the four age estimates of Ratzenboeck et al. (2023b): BHAC15 or PARSEC models, BP-RP or G-RP
            colours. One fit for all: f(t) = f0 exp(-t / tau), maximum binomial likelihood over the clusters both
            samples share, intervals from resampling clusters. Their default is PARSEC BP-RP, ours BHAC15 BP-RP.
  stars     Their disc flag (DiskCCD) against our W1-W2 flag for the stars both classify, matched by Gaia DR3 source_id
            through the DR3-DR4 match of the Sco-Cen sample.

    python scripts/disc_polnitzky.py   -> data/results_disc_polnitzky.json
"""
import json

import numpy as np
from astropy.table import Table
from scipy.optimize import minimize

from lodestar.paths import DATA, data

import disc_validation as dv
import scocen_discs as scd

N_BOOT = 2000
ALIAS = {"Lupus-1-4": "Lupus 1-4", "sig Cen": "sigma Cen", "eps Cham": "epsilon Cham", "tet Oph": "theta Oph"}
AGE_NAMES = {"AgeB-BpRp": "BHAC15 BP-RP", "AgeB-GRp": "BHAC15 G-RP", "AgeP-BpRp": "PARSEC BP-RP", "AgeP-GRp": "PARSEC G-RP"}


def log(*a):
    print(*a, flush=True)


def fit_exp(t, k, n):
    """Maximum binomial likelihood for f = f0 exp(-t/tau); returns (tau, f0)."""
    def nll(p):
        f0, tau = np.exp(p)
        f = np.clip(f0 * np.exp(-t / tau), 1e-9, 1 - 1e-9)
        return -np.sum(k * np.log(f) + (n - k) * np.log(1 - f))
    best = None
    for tau0 in (2.0, 4.0, 8.0):
        r = minimize(nll, [np.log(max(k.sum() / n.sum(), 1e-3) * 2), np.log(tau0)], method="Nelder-Mead",
                     options=dict(xatol=1e-6, fatol=1e-8, maxiter=5000))
        if best is None or r.fun < best.fun:
            best = r
    f0, tau = np.exp(best.x)
    return float(tau), float(f0)


def fit_with_ci(t, k, n, rng):
    tau, f0 = fit_exp(t, k, n)
    J = len(t)
    bs = []
    for _ in range(N_BOOT):
        i = rng.integers(0, J, J)
        if k[i].sum() == 0:
            continue
        bs.append(fit_exp(t[i], k[i], n[i])[0])
    return dict(tau=tau, f0=f0, ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n_clusters=int(J))


def matched():
    """Their clusters matched to the SigMA subgroups, both disc censuses, and the shared clusters.

    Returns their cluster table, {subgroup: (discs, members, their age)} for theirs, the unmatched names,
    {subgroup: (discs, members)} for ours, the shared subgroups with and without the embedded ones, the four age
    estimates per subgroup, and our Sco-Cen star table."""
    C = dv.ref("J/A+A/707/A216/clusters", "polnitzky2026_clusters")
    cl = Table.read(data("scocen_clusters.ecsv"))
    full = {str(g).strip(): f"{str(r).strip()}/{str(g).strip()}" for r, g in zip(cl["Region"], cl["Group"])}
    aP = scd.group_ages("AgeP-BpRp")
    theirs, unmatched = {}, []
    for row in C:
        nm = ALIAS.get(str(row["Cluster"]).strip(), str(row["Cluster"]).strip())
        ours_name = full.get(nm)
        # their SigMAlabel numbering differs from the SigMA catalogue's: match by name, and accept only if their age
        # (PARSEC BP-RP, Ratzenboeck et al.) agrees with ours for that cluster
        if ours_name is None or ours_name not in aP or abs(float(row["Age"]) / aP[ours_name] - 1) > 0.05:
            unmatched.append(str(row["Cluster"]).strip())
            continue
        theirs[ours_name] = (int(row["nD-CCD"]), int(row["nD-CCD"]) + int(row["nND-CCD"]), float(row["Age"]))
    t = scd.load()
    g = np.asarray(t["group"]).astype(str)
    ours = {x: (int(t["disc"][g == x].sum()), int((g == x).sum())) for x in np.unique(g)}
    shared_all = sorted(set(theirs) & set(ours))
    shared = [x for x in shared_all if x not in scd.EMBEDDED]
    ages = {c: scd.group_ages(c) for c in AGE_NAMES}
    return C, theirs, unmatched, ours, shared_all, shared, ages, t


def main():
    rng = np.random.default_rng(111)
    C, theirs, unmatched, ours, shared_all, shared, ages, t = matched()
    S = dv.ref("J/A+A/707/A216/sources", "polnitzky2026_sources")
    age_check = float(np.median([theirs[x][2] / ages["AgeP-BpRp"][x] for x in shared]))
    out = {"n_clusters_theirs": len(theirs), "unmatched": unmatched, "n_clusters_ours": len(ours), "n_shared": len(shared),
           "shared": shared, "embedded_left_out": sorted(set(shared_all) - set(shared)),
           "their_age_over_parsec_bprp": age_check, "fits": {}}
    log(f"== clusters: theirs {len(theirs)} matched (unmatched: {unmatched}), ours {len(ours)}, shared without the "
        f"embedded subgroups {len(shared)}; their Age / AgePARSEC-BP-RP median {age_check:.3f}")
    for census, src in (("theirs (CCD, all members)", theirs), ("ours (W1-W2 strong discs, isolated)", ours)):
        k = np.array([src[x][0] for x in shared], float)
        n = np.array([src[x][1] for x in shared], float)
        out["fits"][census] = {"n": int(n.sum()), "n_disc": int(k.sum())}
        for col, lab in AGE_NAMES.items():
            tt = np.array([ages[col][x] for x in shared])
            r = fit_with_ci(tt, k, n, rng)
            out["fits"][census][lab] = r
            log(f"   {census:38s} {lab:13s} tau {r['tau']:.2f} [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}] Myr, f0 {r['f0']:.2f}")
    # their own fit on all their clusters with their ages, as a check on the fitting
    k = np.array([v[0] for v in theirs.values()], float)
    n = np.array([v[1] for v in theirs.values()], float)
    tt = np.array([v[2] for v in theirs.values()])
    out["theirs_all_own_ages"] = fit_with_ci(tt, k, n, rng)
    r = out["theirs_all_own_ages"]
    log(f"   theirs, all {r['n_clusters']} clusters, their ages: tau {r['tau']:.2f} [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]")
    # star by star
    M = Table.read(data("scocen_dr4_match.ecsv"))["dr3_source_id", "dr4_source_id"]
    d3to4 = dict(zip(np.asarray(M["dr3_source_id"], np.int64), np.asarray(M["dr4_source_id"], np.int64)))
    flag = {d3to4[int(s)]: str(f).strip() for s, f in zip(S["GaiaDR3"], S["DiskCCD"]) if int(s) in d3to4}
    ids = np.asarray(t["dr4_source_id"], np.int64)
    both = np.array([int(i) in flag and flag[int(i)] in ("D", "ND") for i in ids])
    their_d = np.array([flag.get(int(i), "") == "D" for i in ids])
    our_d = np.asarray(t["disc"], int) == 1
    b = both
    tab = dict(n_both=int(b.sum()), both_disc=int((b & their_d & our_d).sum()), only_theirs=int((b & their_d & ~our_d).sum()),
               only_ours=int((b & ~their_d & our_d).sum()), neither=int((b & ~their_d & ~our_d).sum()))
    tab["our_recall_of_theirs"] = tab["both_disc"] / max(tab["both_disc"] + tab["only_theirs"], 1)
    tab["their_recall_of_ours"] = tab["both_disc"] / max(tab["both_disc"] + tab["only_ours"], 1)
    tab["their_disc_fraction"] = (tab["both_disc"] + tab["only_theirs"]) / max(tab["n_both"], 1)
    tab["our_disc_fraction"] = (tab["both_disc"] + tab["only_ours"]) / max(tab["n_both"], 1)
    out["stars"] = tab
    log(f"== stars classified by both: {tab['n_both']}; their discs {tab['both_disc'] + tab['only_theirs']}, ours "
        f"{tab['both_disc'] + tab['only_ours']}; we find {tab['our_recall_of_theirs']:.2f} of theirs, they find "
        f"{tab['their_recall_of_ours']:.2f} of ours")
    (DATA / "results_disc_polnitzky.json").write_text(json.dumps(out, indent=1))
    log("wrote data/results_disc_polnitzky.json")


if __name__ == "__main__":
    main()
