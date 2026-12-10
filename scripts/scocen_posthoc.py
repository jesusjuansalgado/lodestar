"""
Checks made after the Sco-Cen tests (scocen_discs.py), in response to a pre-submission review. Nothing here was fixed
in advance; the paper labels these results as checks made afterwards.

1. Overlap with Upper Sco. The Sco-Cen sample (29 SigMA subgroups) contains the nine SigMA subgroups of Upper Sco,
   which the paper also tests separately with the deeper census of Luhman & Esplin (2020). Counts of shared stars and
   subgroups between the Sco-Cen sample and the two Upper Sco samples (the primary stratified test and the unified
   model's six subgroups).
2. Sco-Cen without Upper Sco. S1 (with permutations of the ages among subgroups), S2, S3, S5 and S6 of scocen_discs.py,
   unchanged, on the subgroups outside Upper Sco; S1 and S2 on the Upper Sco subgroups alone; S2 without Upper Sco
   with the other three age columns of Ratzenboeck et al. (2023b).
3. Orion's coefficient uncertainty. S2 fixes Orion's age coefficient at its estimate. Here the transfer is repeated
   with the coefficient at the ends of Orion's 95% interval, and with the prediction for each held-out star averaged
   over draws from Orion's posterior (normal in the log-odds slope, matched to the interval), so that the uncertainty
   of the Orion relation is carried into the Sco-Cen predictions. Everything else in S2 is unchanged: for each held-out
   subgroup the intercept, colour and G terms and the spread of subgroup intercepts are fitted on the other Sco-Cen
   subgroups with the Orion term as a fixed offset; log age is centred on the mean over the Sco-Cen subgroups, so a
   constant factor between the Orion and Sco-Cen age scales is absorbed by the intercept.

    python scripts/scocen_posthoc.py   -> data/results_scocen_posthoc.json
"""
import json
from multiprocessing import Pool

import numpy as np

from lodestar.paths import DATA

import disc_density as dd
import disc_power as dpw
import disc_unified_model as um
import scocen_discs as scd

N_PERM = 4000
N_DRAW = 400
US_PREFIX = "US/"


def log(*a):
    print(*a, flush=True)


def us_groups(t):
    return sorted({x for x in np.asarray(t["group"]).astype(str) if x.startswith(US_PREFIX)})


def overlap():
    t = scd.load()
    ids = set(np.asarray(t["dr4_source_id"], np.int64).tolist())
    g = np.asarray(t["group"]).astype(str)
    us = np.char.startswith(g, US_PREFIX)
    s = dd.sample()
    prim = set(np.asarray(s["dr4_source_id"], np.int64).tolist())
    from astropy.table import Table
    from lodestar.paths import data
    U = Table.read(data(um.INPUTS))
    U = U[np.asarray(U["set"]).astype(str) == "Upper Sco"]
    uni = set(np.asarray(U["dr4_source_id"], np.int64).tolist())
    out = dict(scocen_n=len(t), scocen_n_disc=int(t["disc"].sum()), scocen_groups=len(np.unique(g)),
               us_groups_in_scocen=us_groups(t), us_n_in_scocen=int(us.sum()), us_n_disc_in_scocen=int(t["disc"][us].sum()),
               primary_n=len(prim), primary_shared=len(ids & prim), unified_n=len(uni), unified_shared=len(ids & uni),
               unified_groups=sorted(set(np.asarray(U["group"]).astype(str))))
    log(f"== overlap: Sco-Cen {out['scocen_n']} stars ({out['scocen_n_disc']} discs) in {out['scocen_groups']} subgroups; "
        f"{len(out['us_groups_in_scocen'])} Upper Sco subgroups with {out['us_n_in_scocen']} stars, {out['us_n_disc_in_scocen']} discs")
    log(f"   shared with the Upper Sco primary sample: {out['primary_shared']} of {out['primary_n']}; with the unified "
        f"Upper Sco sample: {out['unified_shared']} of {out['unified_n']}")
    return out


def _loso_off(args):
    ds, j, off = args
    tr, te = ds.gid != j, ds.gid == j
    return j, um.heldout(ds, "A0", tr, te, off)


def loso_offset(ds, off, pool):
    L = np.zeros(ds.n)
    for j, v in pool.map(_loso_off, [(ds, j, off) for j in range(len(ds.groups))]):
        L[ds.gid == j] = v
    return L


def prob(L, y):
    """Predicted probability of a disc from the pointwise log-likelihood."""
    return np.where(y == 1, np.exp(L), 1 - np.exp(L))


def transfer_uncertainty(ds, beta, beta_lo, beta_hi, pool, rng, L0):
    out = {}
    for nm, b in (("orion_lo", beta_lo), ("orion_est", beta), ("orion_hi", beta_hi)):
        L = loso_offset(ds, b * ds.age, pool)
        out[nm] = dict(beta=float(b), odds_per_two=float(np.exp(b * np.log10(2))), delta=float((L - L0).sum()))
    sd = (beta_hi - beta_lo) / (2 * 1.959964)
    draws = rng.normal(beta, sd, N_DRAW)
    P = np.zeros(ds.n)
    gains = []
    for b in draws:
        L = loso_offset(ds, b * ds.age, pool)
        P += prob(L, ds.y)
        gains.append(float((L - L0).sum()))
    P /= N_DRAW
    Lavg = ds.y * np.log(np.clip(P, 1e-12, 1)) + (1 - ds.y) * np.log(np.clip(1 - P, 1e-12, 1))
    d = Lavg - L0
    J = len(ds.groups)
    dg = np.array([d[ds.gid == j].sum() for j in range(J)])
    bs = np.array([dg[rng.integers(0, J, J)].sum() for _ in range(4000)])
    out["averaged"] = dict(n_draw=N_DRAW, beta_sd=float(sd), delta=float(d.sum()), se=float(np.sqrt(len(d) * d.var())),
                           boot_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                           groups_better=int((dg > 0).sum()), n_groups=J,
                           draw_gain_pct=[float(np.percentile(gains, q)) for q in (2.5, 50, 97.5)],
                           draw_frac_positive=float(np.mean(np.array(gains) > 0)))
    return out


def summarise(nm, c):
    extra = f", permutation p {c['perm']['p']:.4f} (max {c['perm']['null_max']:+.1f})" if "perm" in c else ""
    return (f"{nm}: {c['delta']:+.2f} +- {c['se']:.2f} nats, subgroups [{c['boot_ci'][0]:+.1f}, {c['boot_ci'][1]:+.1f}], "
            f"better in {c['groups_better']} of {c['n_groups']}{extra}")


def main():
    rng = np.random.default_rng(71)
    inp = json.loads((DATA / "results_scocen_discs_inputs.json").read_text())
    beta = inp["beta_age_orion_per_dex"]
    UM = json.loads((DATA / "results_disc_unified.json").read_text())
    est, lo, hi = UM["fits"]["Orion-K"]["A"]["age_odds_per_dex"]
    out = {"overlap": overlap(), "orion_age_odds_per_dex": [est, lo, hi]}
    full = scd.load()
    usg = us_groups(full)
    with Pool(4) as pool:
        # 2. without Upper Sco, and Upper Sco alone
        t = scd.load(exclude=usg)
        ds = um.DataSet(t, "Sco-Cen without Upper Sco")
        c1, c2, c3 = scd.s123(ds, beta, pool, rng, perm=False)
        c1["perm"] = dpw.perm_one(ds, pool, rng, N_PERM)
        c1["held"] = bool(c1["held"] and c1["perm"]["p"] < 0.05)
        fA = um.full_fit(ds, "A")
        c5 = scd.s5(ds, pool, um.N_REP, 6)
        r6 = scd.fixed_odds(t, False, rng, scd.N_BOOT)
        out["without_us"] = dict(n=ds.n, n_disc=int(ds.y.sum()), n_groups=len(ds.groups), S1=c1, S2=c2, S3=c3, S5=c5,
                                 S6=r6, age_odds_per_dex=fA["age_odds_per_dex"],
                                 orion_inside_age_ci=bool(fA["age_odds_per_dex"][1] <= np.exp(beta) <= fA["age_odds_per_dex"][2]))
        log(f"== without Upper Sco: {ds.n} stars, {int(ds.y.sum())} discs, {len(ds.groups)} subgroups")
        for nm, c in (("S1", c1), ("S2", c2), ("S3", c3)):
            log("   " + summarise(nm, c))
        log(f"   S5 {c5['delta']:+.2f} +- {c5['se']:.2f}, blocks [{c5['block_ci'][0]:+.1f}, {c5['block_ci'][1]:+.1f}]; "
            f"S6 {r6['odds']:.2f} [{r6['ci_block'][0]:.2f}, {r6['ci_block'][1]:.2f}]; age odds per dex "
            f"{fA['age_odds_per_dex'][0]:.4f} [{fA['age_odds_per_dex'][1]:.4f}, {fA['age_odds_per_dex'][2]:.4f}]")
        sec = {}
        for col in scd.AGE_COLS[1:]:
            d_ = um.DataSet(scd.load(age_col=col, exclude=usg), f"without Upper Sco, {col}")
            a1, a2, _ = scd.s123(d_, beta, pool, rng, perm=False)
            sec[col] = dict(S1=a1, S2=a2)
            log("   " + summarise(f"S2 ages {col}", a2))
        out["without_us"]["other_ages"] = sec
        tu = full[np.isin(np.asarray(full["group"]).astype(str), usg)]
        du = um.DataSet(tu, "Upper Sco subgroups of the Sco-Cen sample")
        u1, u2, _ = scd.s123(du, beta, pool, rng, perm=False)
        out["us_only"] = dict(n=du.n, n_disc=int(du.y.sum()), n_groups=len(du.groups), S1=u1, S2=u2)
        log(f"== Upper Sco subgroups alone: {du.n} stars, {len(du.groups)} subgroups")
        log("   " + summarise("S1", u1)); log("   " + summarise("S2", u2))
        # 3. Orion's coefficient uncertainty, full sample and without Upper Sco
        bl, bh = np.log(lo), np.log(hi)
        for nm, d_ in (("full", um.DataSet(full, "Sco-Cen")), ("without_us", ds)):
            L0 = loso_offset(d_, np.zeros(d_.n), pool)
            r = transfer_uncertainty(d_, beta, bl, bh, pool, rng, L0)
            out.setdefault("orion_uncertainty", {})[nm] = r
            a = r["averaged"]
            log(f"== S2 with Orion's uncertainty ({nm}): at the interval ends {r['orion_lo']['delta']:+.1f} (odds "
                f"{r['orion_lo']['odds_per_two']:.2f} per factor two) and {r['orion_hi']['delta']:+.1f} "
                f"({r['orion_hi']['odds_per_two']:.2f}); averaged over {N_DRAW} draws {a['delta']:+.2f} +- {a['se']:.2f}, "
                f"subgroups [{a['boot_ci'][0]:+.1f}, {a['boot_ci'][1]:+.1f}], better in {a['groups_better']} of {a['n_groups']}; "
                f"gain positive in {100 * a['draw_frac_positive']:.0f}% of draws")
    (DATA / "results_scocen_posthoc.json").write_text(json.dumps(out, indent=1))
    log("wrote data/results_scocen_posthoc.json")


if __name__ == "__main__":
    main()
