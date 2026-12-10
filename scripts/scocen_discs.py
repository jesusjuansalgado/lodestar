"""
Sco-Cen as a fourth test of the disc paper, fixed before any disc fraction by subgroup is computed.

Why. Orion's subgroup ages predict the disc fractions of subgroups left out of the fit (Kounkel subgroups, +16.2 nats;
permuted ages p = 0.003), but over 15 subgroups. Taurus (11 subgroups, tested ages 1.3-3.4 Myr) excludes Orion's age
coefficient at full strength (T3; 0.9% of simulations with it true) but not at half (10%), and its own T2 has little
power (32%). Open question: is Orion's age relation specific to Orion, or is there a general, perhaps weaker relation
between subgroup ages and disc fractions? Sco-Cen has many subgroups (SigMA: 37; 29 with at least 10 usable stars),
ages where disc fractions fall fastest (2.8-12.5 Myr; 0.65 dex, not wider than Taurus's 0.67), one uniform census (the
paper's WISE classifier) and one age catalogue (Ratzenboeck et al. 2023b), already used for Upper Sco. Lambda* tracks
youth there (Spearman -0.29 between Lambda* and the subgroup's log age, all 10 837 members), so the age reading
predicts more discs where Lambda* is high (odds 1.29 per sd with Orion's coefficient, colour strata only).

Already seen (these tests are not blind): Upper Sco with the Luhman & Esplin census (every test in the paper,
including the unified model over six subgroups, where age did not predict); Sco-Cen-wide WISE strong discs on isolated
stars within SigMA group x colour x G strata (Lambda* 1.12 [0.92, 1.37], past density 1.37 [1.10, 1.71]; all stars,
Lambda* 1.15 [1.08, 1.23], not interpreted in the paper); the total WISE disc count. Not seen: disc fractions by
subgroup across Sco-Cen, their relation to age, any held-out score across subgroups. S4 is therefore reported, not
tested.

Definitions.
  members    SigMA (Ratzenboeck et al. 2023), the paper's DR4 sample (data/disc_env_scocen.ecsv), Lambda* (lam4,
             k_bg = 4000) unchanged.
  discs      the paper's WISE W1-W2 strong-disc flag (wise_discs.py), isolated stars only: no Gaia neighbour within
             10 arcsec brighter than G + 3 (disc_robustness.with_neighbours), as the Orion primary.
  ages       Ratzenboeck et al. (2023b; J/A+A/678/A71) column AgeB-BpRp, as for Upper Sco; log10 Myr.
  subgroups  SigMA groups with at least 10 isolated WISE-classifiable stars with finite Lambda*, BP-RP and G (29).
  model      the hierarchical logistic model of disc_unified_model.py, unchanged (random subgroup intercepts, log10
             subgroup age, colour bins and G bins as in Orion's WISE census).
  blocks     1-degree Galactic sky blocks (as the paper's Upper Sco analyses); 3 degrees as a secondary.

Tests fixed in advance.
  S1 (primary) ages predict unseen subgroups: leave one subgroup out, model A against A0. Held if the gain exceeds
     2 standard errors, the subgroup-bootstrap interval (4000 resamples) is above 0, and the permutation p (10 000
     permutations of the ages among the subgroups, disc_power.perm_one) is below 0.05.
     Held -> the age relation generalises over 29 subgroups with a uniform census; Taurus's null most likely reflects
     its narrow, young tested ages. Not held -> published subgroup ages do not predict Sco-Cen's disc fractions at
     this precision; the Orion result is region-specific or fragile.
  S2 Orion's age coefficient transfers: leave one subgroup out, A0 plus a fixed term (Orion's coefficient per dex,
     unified model, Kounkel subgroups) against A0. Held if the gain exceeds 2 s.e. and the bootstrap interval is above
     0. Also reported: Sco-Cen's own age coefficient (model A, full fit) and whether Orion's lies inside its interval.
  S3 Lambda* beyond age for unseen subgroups: leave one subgroup out, model B against A; held as S2.
  S4 (reported, not blind) within subgroups: Lambda* odds per sd with subgroup x colour x G strata (1-degree block
     bootstrap, 2000 resamples; model interval), and the held-out gain of B over A over 1-degree blocks (10-fold,
     20 repeats).
  S5 Orion's Lambda* relation transfers: A plus Orion's Lambda* slope per sd (Orion-L, model B) as a fixed term,
     against A, over held-out 1-degree blocks; held if the gain exceeds 2 s.e.
  S6 the sign test between subgroups (as Taurus T1): colour x G strata only; odds per sd of Lambda*, 1-degree block
     bootstrap; reported against the prediction from age (inputs), with a within-strata permutation p.
Secondaries: S1 and S2 with the other three age columns (AgeP-BpRp, AgeP-GRp, AgeB-GRp); S1, S2 and S6 excluding the
embedded subgroups (US/rho Oph/L1688, Cham/Chamaeleon-1 and -2, CrA/CrA-Main, UCL/Lupus 1-4); S1 and S2 with at least
20 stars per subgroup; S1, S2 and S6 on all classifiable stars, not only isolated ones; S4 and S6 with 3-degree blocks.
The secondaries use the S2 criterion (no permutation).

Prospective power (mode power; before any disc label by subgroup is used). Labels simulated on the real stars and
subgroups from the region's total disc rate, random subgroup intercepts with the spread fitted in Orion (Kounkel
subgroups, model A) and in Taurus (model A), and Orion's age coefficient at full strength, half and zero; 200
simulations each. How often S1 (2 s.e. and bootstrap; the permutation criterion can only make it stricter) and S2
would be held. If S1 detects Orion's relation in under 80% of simulations, a null S1 is read as weak evidence.
Calibration (mode dryrun): 200 shuffles of the disc labels: S1-S3 and S5 within colour x G bins across the region
(removing subgroup differences), S4 within subgroup x colour x G, S6 within colour x G; spatial validation with 2
repeats and block intervals with 200 resamples in the dry run; S1 without the permutation criterion.
Caveats: prior knowledge (disc fractions fall from Upper Sco to UCL and LCC, so S1 is close to a positive control;
the informative tests are S2 and S3); isochrone ages that include disc-bearing stars, four columns that differ
systematically; WISE flags inflated by blending in Sco-Cen (isolated stars only; embedded subgroups as a secondary);
SigMA subgroups defined with velocities; an age span no wider than Taurus's.

    python scripts/scocen_discs.py inputs   -> data/scocen_discs_inputs.ecsv, data/results_scocen_discs_inputs.json
    python scripts/scocen_discs.py power    -> data/results_scocen_discs_power.json
    python scripts/scocen_discs.py dryrun   -> data/results_scocen_discs_dryrun.json
    python scripts/scocen_discs.py test     -> data/results_scocen_discs.json
"""
import copy
import json
import sys
import warnings
from multiprocessing import Pool

import numpy as np
from astropy.table import Table
from scipy.special import expit, logit
from scipy.stats import spearmanr

from lodestar.paths import DATA, data

import disc_density as dd
import disc_power as dpw
import disc_robustness as dr
import disc_unified_model as um
import disc_validation as dv
import taurus_discs as td

warnings.filterwarnings("ignore")
AGE_COLS = ("AgeB-BpRp", "AgeP-BpRp", "AgeP-GRp", "AgeB-GRp")
AGE_COL = AGE_COLS[0]
MIN_N, MIN_N_SEC = 10, 20
EMBEDDED = ("US/rho Oph/L1688", "Cham/Chamaeleon-1", "Cham/Chamaeleon-2", "CrA/CrA-Main", "UCL/Lupus 1-4")
BLOCK_DEG, BLOCK_SEC = 1.0, 3.0
N_BOOT, N_PERM_AGE, N_PERM = 2000, 10_000, 10_000
N_SHUF, N_BOOT_DRY, N_REP_DRY = 200, 200, 2
N_POWER = 200
INPUTS = "scocen_discs_inputs.ecsv"


def log(*a):
    print(*a, flush=True)


def load_json(name):
    return json.loads((DATA / name).read_text())


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c], float), np.nan)


def group_ages(col):
    a = dv.ref("J/A+A/678/A71/table1", "ratzenboeck2023_ages")
    cl = Table.read(data("scocen_clusters.ecsv"))
    name = {int(s): f"{str(r).strip()}/{str(g_).strip()}" for s, r, g_ in zip(cl["SigMA"], cl["Region"], cl["Group"])}
    return {name[int(s)]: float(v) for s, v in zip(a["SigMA"], fl(a, col)) if int(s) in name and np.isfinite(v)}


def blocks(l, b, deg):
    return np.char.add(np.floor(l / deg).astype(int).astype(str), np.char.add(":", np.floor(b / deg).astype(int).astype(str)))


def orion_beta_lam():
    return float(load_json("results_disc_unified.json")["fits"]["Orion-L"]["B"]["beta_per_sd"]["lam"])


# ---------------------------------------------------------------- inputs (no disc label by subgroup)

def inputs():
    W = dr.with_neighbours("scocen")
    X, Y, Z = (fl(W, c) for c in "XYZ")
    l = np.degrees(np.arctan2(Y, X)) % 360
    b = np.degrees(np.arcsin(Z / np.sqrt(X ** 2 + Y ** 2 + Z ** 2)))
    g = np.asarray(W["group"]).astype(str)
    t = Table({"dr4_source_id": np.asarray(W["dr4_source_id"], np.int64), "group": g, "lam": fl(W, "lam4"),
               "bp_rp": fl(W, "bp_rp"), "G": fl(W, "G"), "disc": np.asarray(W["disc"], int),
               "isolated": np.asarray(W["n_nb"]) == 0, "l": l, "b": b})
    for col in AGE_COLS:
        ages = group_ages(col)
        t[f"log_age_{col}"] = np.log10([ages.get(x, np.nan) for x in g])
    t["block"] = blocks(l, b, BLOCK_DEG)
    t["block3"] = blocks(l, b, BLOCK_SEC)
    t["cbin"] = np.digitize(t["bp_rp"], dd.COLOUR_BINS)
    t["gbin"] = np.digitize(t["G"], dd.GBINS)
    t["finite"] = np.isfinite(t["lam"]) & np.isfinite(t["bp_rp"]) & np.isfinite(t["G"])
    t.write(data(INPUTS), format="ascii.ecsv", overwrite=True)

    ok = t["finite"] & t["isolated"]
    counts = {x: int(np.sum(ok & (g == x))) for x in np.unique(g)}
    used = sorted([x for x, n in counts.items() if n >= MIN_N])
    env = Table.read(data("disc_env_scocen.ecsv"))
    ge, le = np.asarray(env["group"]).astype(str), fl(env, "lam4")
    ages = group_ages(AGE_COL)
    la = np.log10([ages.get(x, np.nan) for x in ge])
    m = np.isfinite(la) & np.isfinite(le)
    rho = spearmanr(le[m], la[m])
    slope = float(np.polyfit((le[m] - le[m].mean()) / le[m].std(), la[m], 1)[0])
    beta = td.orion_beta_age()
    sel = ok & np.isin(g, used)
    rho_s = spearmanr(t["lam"][sel], t[f"log_age_{AGE_COL}"][sel])
    out = dict(n_classifiable=int(t["finite"].sum()), n_isolated=int(ok.sum()), n_sample=int(sel.sum()),
               n_disc_sample_total=int(t["disc"][sel].sum()), n_groups_used=len(used),
               groups={x: dict(n=counts[x], age_myr=ages[x], median_lambda=float(np.median(t["lam"][ok & (g == x)])))
                       for x in used},
               groups_below_limit={x: counts[x] for x in counts if x not in used},
               age_span_dex=float(np.log10(max(ages[x] for x in used)) - np.log10(min(ages[x] for x in used))),
               rho_lambda_age_members=float(rho.statistic), p_rho_members=float(rho.pvalue),
               rho_lambda_age_sample=float(rho_s.statistic), slope_logage_per_sd=slope,
               beta_age_orion_per_dex=beta, beta_lam_orion_per_sd=orion_beta_lam(),
               predicted_odds_per_sd=float(np.exp(slope * beta)))
    log(f"== Sco-Cen: {out['n_classifiable']} WISE-classifiable stars, {out['n_isolated']} isolated; sample "
        f"{out['n_sample']} stars in {len(used)} subgroups, {out['n_disc_sample_total']} discs in total")
    log(f"   ages {min(ages[x] for x in used):.1f}-{max(ages[x] for x in used):.1f} Myr ({out['age_span_dex']:.2f} dex); "
        f"Lambda* against log age: rho {rho.statistic:+.2f} (members), {rho_s.statistic:+.2f} (sample); slope "
        f"{slope:+.3f} dex per sd -> predicted odds per sd {out['predicted_odds_per_sd']:.2f}")
    (DATA / "results_scocen_discs_inputs.json").write_text(json.dumps(out, indent=1))
    return out


def load(age_col=AGE_COL, min_n=MIN_N, isolated=True, exclude=(), block_col="block"):
    t = Table.read(data(INPUTS))
    ok = np.asarray(t["finite"], bool) & (np.asarray(t["isolated"], bool) if isolated else True)
    g = np.asarray(t["group"]).astype(str)
    ok &= ~np.isin(g, list(exclude)) & np.isfinite(np.asarray(t[f"log_age_{age_col}"], float))
    for x in np.unique(g[ok]):
        if np.sum(ok & (g == x)) < min_n:
            ok &= g != x
    t = t[ok]
    t["log_age_group"] = np.asarray(t[f"log_age_{age_col}"], float)
    t["block"] = np.asarray(t[block_col]).astype(str)
    rng = np.random.default_rng(0)
    for k in ("n_peak", "tau", "fuv_dose"):
        t[k] = rng.normal(size=len(t))                          # unused placeholders for the unified model
    return t


# ---------------------------------------------------------------- the tests

def _loso_group(args):
    ds, j, off = args
    tr, te = ds.gid != j, ds.gid == j
    return j, {"A0": um.heldout(ds, "A0", tr, te), "A": um.heldout(ds, "A", tr, te), "B": um.heldout(ds, "B", tr, te),
               "A0+Orion age": um.heldout(ds, "A0", tr, te, off)}


def loso_all(ds, beta, pool):
    off = beta * ds.age
    L = {k: np.zeros(ds.n) for k in ("A0", "A", "B", "A0+Orion age")}
    for j, r in pool.map(_loso_group, [(ds, j, off) for j in range(len(ds.groups))]):
        for k, v in r.items():
            L[k][ds.gid == j] = v
    return L


def held(c):
    return bool(c["delta"] > 2 * c["se"] and c["boot_ci"][0] > 0)


def s123(ds, beta, pool, rng, perm=True):
    L = loso_all(ds, beta, pool)
    c1, c2, c3 = um.compare(L, "A0", "A", ds, rng), um.compare(L, "A0", "A0+Orion age", ds, rng), um.compare(L, "A", "B", ds, rng)
    for c in (c1, c2, c3):
        c["held"] = held(c)
    if perm:
        pr = dpw.perm_one(ds, pool, rng, N_PERM_AGE)
        c1["perm"] = pr
        c1["held"] = bool(c1["held"] and pr["p"] < 0.05)
    return c1, c2, c3


def strata_cg(t, by_group):
    s = Table({"group": np.asarray(t["group"]).astype(str) if by_group else np.full(len(t), "Sco-Cen"),
               "bp_rp": np.asarray(t["bp_rp"], float), "G": np.asarray(t["G"], float), "disc": np.asarray(t["disc"], int)})
    return dd.strata(s, gbins=dd.GBINS)


def fixed_odds(t, by_group, rng, n_boot, block_col="block"):
    lab, keep = strata_cg(t, by_group)
    return td.odds_sd(np.asarray(t["disc"], int), np.asarray(t["lam"], float), lab, keep,
                      np.asarray(t[block_col]).astype(str), rng, n_boot)


def s5(ds, pool, n_rep, seed):
    off = orion_beta_lam() * ds.z["lam"]
    L = um.spatial(ds, None, n_rep, seed, pool, specs={"A": ("A", None), "A+Orion Lambda*": ("A", off)})
    c = um.compare(L, "A", "A+Orion Lambda*", blocks=ds.block)
    c["held"] = bool(c["delta"] > 2 * c["se"])
    return c


def test():
    rng = np.random.default_rng(61)
    inp = load_json("results_scocen_discs_inputs.json")
    beta = inp["beta_age_orion_per_dex"]
    t = load()
    ds = um.DataSet(t, "Sco-Cen")
    out = {"inputs": inp, "n": ds.n, "n_disc": int(ds.y.sum()), "n_groups": len(ds.groups)}
    with Pool(4) as pool:
        c1, c2, c3 = s123(ds, beta, pool, rng)
        out["S1"], out["S2"], out["S3"] = c1, c2, c3
        log(f"== Sco-Cen sample: {ds.n} stars, {int(ds.y.sum())} discs, {len(ds.groups)} subgroups")
        for nm, c in (("S1 age (A vs A0)", c1), ("S2 Orion age coefficient", c2), ("S3 Lambda* beyond age (B vs A)", c3)):
            extra = f"; permutation p {c['perm']['p']:.4f}" if "perm" in c else ""
            log(f"== {nm}: {c['delta']:+.2f} +- {c['se']:.2f} nats, bootstrap [{c['boot_ci'][0]:+.1f}, {c['boot_ci'][1]:+.1f}], "
                f"better in {c['groups_better']} of {c['n_groups']}{extra}: {'HELD' if c['held'] else 'not held'}")
        fA = um.full_fit(ds, "A")
        a = fA["age_odds_per_dex"]
        out["fit_A"] = fA
        out["orion_inside_age_ci"] = bool(a[1] <= np.exp(beta) <= a[2])
        log(f"   model A: age odds per dex {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}] (Orion {np.exp(beta):.3f}, "
            f"{'inside' if out['orion_inside_age_ci'] else 'outside'}); sigma {fA['sigma']:.2f}")
        # S4 (reported)
        r4 = fixed_odds(t, True, rng, N_BOOT)
        fB = um.full_fit(ds, "B")
        L = um.spatial(ds, ("A", "B"), um.N_REP, 5, pool)
        r4.update(B_odds_per_sd=fB["odds"]["lam"], B_vs_A_spatial=um.compare(L, "A", "B", blocks=ds.block))
        out["S4"] = r4
        log(f"== S4 (reported): subgroup x colour x G, {r4['n']} stars: {r4['odds']:.2f} block [{r4['ci_block'][0]:.2f}, "
            f"{r4['ci_block'][1]:.2f}]; model B {fB['odds']['lam'][0]:.2f} [{fB['odds']['lam'][1]:.2f}, {fB['odds']['lam'][2]:.2f}]; "
            f"spatial B - A {r4['B_vs_A_spatial']['delta']:+.2f} +- {r4['B_vs_A_spatial']['se']:.2f}")
        c5 = s5(ds, pool, um.N_REP, 6)
        out["S5"] = c5
        log(f"== S5 Orion Lambda* slope: {c5['delta']:+.2f} +- {c5['se']:.2f}, blocks [{c5['block_ci'][0]:+.1f}, "
            f"{c5['block_ci'][1]:+.1f}]: {'HELD' if c5['held'] else 'not held'}")
        r6 = fixed_odds(t, False, rng, N_BOOT)
        lab, keep = strata_cg(t, False)
        r6["p_perm"] = td.perm_p(np.asarray(t["disc"], int), np.asarray(t["lam"], float), lab, keep, rng)
        r6["predicted_odds_per_sd"] = inp["predicted_odds_per_sd"]
        r6["predicted_inside"] = bool(r6["ci_block"][0] <= inp["predicted_odds_per_sd"] <= r6["ci_block"][1])
        out["S6"] = r6
        log(f"== S6 sign test (colour x G): {r6['n']} stars, {r6['n_disc']} discs: {r6['odds']:.2f} block "
            f"[{r6['ci_block'][0]:.2f}, {r6['ci_block'][1]:.2f}], p_perm {r6['p_perm']:.3g}; predicted "
            f"{inp['predicted_odds_per_sd']:.2f} ({'inside' if r6['predicted_inside'] else 'outside'})")
        sec = {}
        for col in AGE_COLS[1:]:
            d_ = um.DataSet(load(age_col=col), f"Sco-Cen {col}")
            a1, a2, _ = s123(d_, beta, pool, rng, perm=False)
            sec[f"ages {col}"] = dict(S1=a1, S2=a2, age_odds_per_dex=um.full_fit(d_, "A")["age_odds_per_dex"])
        for nm, kw in (("without embedded subgroups", dict(exclude=EMBEDDED)), ("at least 20 stars", dict(min_n=MIN_N_SEC)),
                       ("all classifiable stars", dict(isolated=False))):
            tt = load(**kw)
            a1, a2, _ = s123(um.DataSet(tt, nm), beta, pool, rng, perm=False)
            sec[nm] = dict(S1=a1, S2=a2)
            if nm != "at least 20 stars":
                sec[nm]["S6"] = fixed_odds(tt, False, rng, N_BOOT)
        t3 = load(block_col="block3")
        sec["3-degree blocks"] = dict(S4=fixed_odds(t3, True, rng, N_BOOT), S6=fixed_odds(t3, False, rng, N_BOOT))
        out["secondary"] = sec
        for k, v in sec.items():
            parts = []
            for s_ in ("S1", "S2"):
                if s_ in v:
                    parts.append(f"{s_} {v[s_]['delta']:+.1f} +- {v[s_]['se']:.1f} [{v[s_]['boot_ci'][0]:+.1f}, {v[s_]['boot_ci'][1]:+.1f}]"
                                 f"{' held' if v[s_]['held'] else ''}")
            for s_ in ("S4", "S6"):
                if s_ in v:
                    parts.append(f"{s_} {v[s_]['odds']:.2f} [{v[s_]['ci_block'][0]:.2f}, {v[s_]['ci_block'][1]:.2f}]")
            if "age_odds_per_dex" in v:
                parts.append(f"age odds per dex {v['age_odds_per_dex'][0]:.3f}")
            log(f"   {k:28s} " + "; ".join(parts))
    (DATA / "results_scocen_discs.json").write_text(json.dumps(out, indent=1))
    log("wrote data/results_scocen_discs.json")


# ---------------------------------------------------------------- prospective power and calibration

def _power_one(args):
    ds, base, sigma, scale, beta, seed = args
    rng = np.random.default_rng(seed)
    d2 = copy.copy(ds)
    u = rng.normal(0, sigma, len(ds.groups))[ds.gid]
    d2.y = (rng.random(ds.n) < expit(base + u + scale * beta * ds.age)).astype(float)
    off = beta * ds.age
    L = {k: np.zeros(ds.n) for k in ("A0", "A", "A0+Orion age")}
    for j in range(len(ds.groups)):
        tr, te = ds.gid != j, ds.gid == j
        L["A0"][te] = um.heldout(d2, "A0", tr, te)
        L["A"][te] = um.heldout(d2, "A", tr, te)
        L["A0+Orion age"][te] = um.heldout(d2, "A0", tr, te, off)
    c1, c2 = um.compare(L, "A0", "A", d2, rng), um.compare(L, "A0", "A0+Orion age", d2, rng)
    return held(c1), held(c2), c1["delta"]


def power():
    inp = load_json("results_scocen_discs_inputs.json")
    beta = inp["beta_age_orion_per_dex"]
    t = load()
    ds = um.DataSet(t, "Sco-Cen")
    base = float(logit(ds.y.mean()))                            # the total disc rate only
    sig = {"Orion (Kounkel)": float(load_json("results_disc_unified.json")["fits"]["Orion-K"]["A"]["sigma"]),
           "Taurus": float(load_json("results_taurus.json")["fit_A"]["sigma"])}
    out = dict(n=ds.n, n_groups=len(ds.groups), total_rate=float(ds.y.mean()), beta_age=beta, sigmas=sig, grid={})
    with Pool(4) as pool:
        for sn, sigma in sig.items():
            for scale in (1.0, 0.5, 0.0):
                r = pool.map(_power_one, [(ds, base, sigma, scale, beta, 7000 + 1000 * int(10 * scale) + i + (0 if sn == "Taurus" else 500))
                                         for i in range(N_POWER)])
                h1, h2, g = (np.array(x) for x in zip(*r))
                key = f"{sn} | {scale:.1f}"
                out["grid"][key] = dict(sigma=sigma, scale=scale, S1=float(h1.mean()), S2=float(h2.mean()),
                                        median_gain=float(np.median(g)), n=N_POWER)
                log(f"   sigma {sigma:.2f} ({sn}), Orion's age coefficient x {scale:.1f}: S1 held {h1.mean():.0%}, "
                    f"S2 held {h2.mean():.0%}; median S1 gain {np.median(g):+.1f} nats")
    full = [v["S1"] for v in out["grid"].values() if v["scale"] == 1.0]
    out["s1_power_full_min"] = float(min(full))
    out["null_s1_weak_evidence"] = bool(min(full) < 0.8)
    log(f"-> S1 power with Orion's coefficient: {min(full):.0%} at least; a null S1 is "
        + ("weak evidence" if out["null_s1_weak_evidence"] else "informative"))
    (DATA / "results_scocen_discs_power.json").write_text(json.dumps(out, indent=1))


def _shuffle(y, key, rng):
    out = y.copy()
    for k in np.unique(key):
        i = np.flatnonzero(key == k)
        out[i] = y[rng.permutation(i)]
    return out


def dryrun():
    rng = np.random.default_rng(62)
    beta = load_json("results_scocen_discs_inputs.json")["beta_age_orion_per_dex"]
    base = load()
    y0 = np.asarray(base["disc"], int)
    cg = np.char.add(np.asarray(base["cbin"]).astype(str), np.asarray(base["gbin"]).astype(str))
    gcg = np.char.add(np.asarray(base["group"]).astype(str), cg)
    res = []
    with Pool(4) as pool:
        for i in range(N_SHUF):
            o = {}
            t = base.copy()
            t["disc"] = _shuffle(y0, cg, rng)
            ds = um.DataSet(t, "shuffled")
            c1, c2, c3 = s123(ds, beta, pool, rng, perm=False)
            o["S1"], o["S2"], o["S3"] = c1["held"], c2["held"], c3["held"]
            o["S5"] = s5(ds, pool, N_REP_DRY, 300 + i)["held"]
            r6 = fixed_odds(t, False, rng, N_BOOT_DRY)
            o["S6"] = bool(r6["ci_block"][0] > 1 or r6["ci_block"][1] < 1)
            t4 = base.copy()
            t4["disc"] = _shuffle(y0, gcg, rng)
            r4 = fixed_odds(t4, True, rng, N_BOOT_DRY)
            o["S4"] = bool(r4["ci_block"][0] > 1 or r4["ci_block"][1] < 1)
            res.append(o)
            if (i + 1) % 20 == 0:
                log(f"   {i + 1} shuffles: " + ", ".join(f"{k} {np.mean([r_[k] for r_ in res]):.1%}" for k in sorted(res[0])))
    summ = {k: float(np.mean([r_[k] for r_ in res])) for k in sorted(res[0])}
    log("-> declared on shuffled labels: " + ", ".join(f"{k} {v:.1%}" for k, v in summ.items()))
    (DATA / "results_scocen_discs_dryrun.json").write_text(json.dumps(dict(n=N_SHUF, rates=summ), indent=1))


if __name__ == "__main__":
    {"inputs": inputs, "power": power, "dryrun": dryrun, "test": test}[sys.argv[1]]()
