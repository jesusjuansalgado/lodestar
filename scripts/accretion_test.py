"""
The Sco-Cen and Orion tests with accretion in place of the W1-W2 excess (plan: docs/accretion_test_plan.md).

    python scripts/accretion_test.py inputs     Gaia DR3 H-alpha pseudo-EW coverage and the accretor flags of
                                                Delfini et al. (2025) for the test stars -> data/accretion_inputs.ecsv
    python scripts/accretion_test.py test       V1, V2, A1-A3 and the Orion tests -> data/results_accretion_test.json
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import requests  # noqa: E402
from astropy.table import Table  # noqa: E402

from lodestar.paths import DATA, data  # noqa: E402

sys.path.insert(0, str(DATA.parent / "scripts"))
VIZ = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
N_BOOT = 2000
N_PERM_AGE = 1000


def log(*a):
    print(*a, flush=True)


def ids(t, c="dr4_source_id"):
    return np.asarray(t[c]).astype(np.int64)


def inputs():
    import subgroup_ages as sa
    cat = Table.read(data("catalogue_disc_stars.ecsv"))
    U = Table.read(data("unified_inputs.ecsv"))
    test = cat[np.asarray(cat["in_test"], bool) & np.isin(np.asarray(cat["region"]).astype(str), ["Sco-Cen", "Orion"])]
    allid = np.unique(np.concatenate([ids(test), ids(U)]))
    q = ("SELECT g.source_id, a.ew_espels_halpha FROM gaiadr3.gaia_source AS g JOIN TAP_UPLOAD.ids AS u "
         "ON g.source_id = u.sid LEFT OUTER JOIN gaiadr3.astrophysical_parameters AS a ON a.source_id = g.source_id")
    T = sa._tap(q, allid, "DR3 H-alpha pseudo-EW")
    sid = np.asarray(T["source_id" if "source_id" in T.colnames else "SOURCE_ID"]).astype(np.int64)
    ew = np.ma.filled(np.ma.asarray(T["ew_espels_halpha"], float), np.nan)
    pew = dict(zip(sid.tolist(), ew.tolist()))
    r = requests.get(VIZ, params={"-source": "J/A+A/699/A145/table2", "-out": "GaiaDR3,Flgabove", "-out.max": "500000"},
                     timeout=600)
    r.raise_for_status()
    rows = [l.split("\t") for l in r.text.splitlines() if l and not l.startswith("#")]
    flagged = {int(x[0]) for x in rows[3:] if len(x) >= 2 and x[0].strip().isdigit() and x[1].strip().lower() == "true"}
    out = Table({"dr4_source_id": allid})
    out["has_pew"] = np.array([np.isfinite(pew.get(int(s), np.nan)) for s in allid])
    out["accretor"] = np.where(out["has_pew"], np.array([int(int(s) in flagged) for s in allid]), -1)
    out.meta["source"] = "Gaia DR3 astrophysical_parameters; Delfini et al. 2025, A&A 699, A145 (Flgabove)"
    out.write(data("accretion_inputs.ecsv"), format="ascii.ecsv", overwrite=True)
    log(f"{len(allid)} stars; {int(out['has_pew'].sum())} with a DR3 H-alpha pseudo-EW; wrote data/accretion_inputs.ecsv")


def labels():
    A = Table.read(data("accretion_inputs.ecsv"))
    return dict(zip(ids(A).tolist(), np.asarray(A["accretor"], int).tolist()))


def with_acc(t, lab):
    a = np.array([lab.get(int(s), -1) for s in ids(t)])
    t = t[a >= 0]
    t["w12"] = np.asarray(t["disc"], int)
    t["disc"] = a[a >= 0]
    return t


def odds_ratio(a, b):
    """Odds ratio of accretion with and without a W1-W2 disk (with 0.5 added to every cell)."""
    n11, n10 = np.sum((a == 1) & (b == 1)) + 0.5, np.sum((a == 0) & (b == 1)) + 0.5
    n01, n00 = np.sum((a == 1) & (b == 0)) + 0.5, np.sum((a == 0) & (b == 0)) + 0.5
    return float((n11 / n10) / (n01 / n00)), float(n11 / (n11 + n10)), float(n01 / (n01 + n00))


def test():
    import disc_density as dd
    import disc_robustness as dr
    import disc_unified_model as um
    import scocen_discs as scd
    import taurus_discs as td
    rng = np.random.default_rng(83)
    scd.N_PERM_AGE = N_PERM_AGE                     # 1000 permutations instead of 10 000: enough for p < 0.05, and the
    lab = labels()                                  # full run would take hours (set before any result was seen)
    out = {}
    # ------------------------------------------------------------------ Sco-Cen
    t = with_acc(scd.load(), lab)
    orr, f1, f0 = odds_ratio(np.asarray(t["disc"]), np.asarray(t["w12"]))
    out["V1"] = dict(n=int(len(t)), n_acc=int(t["disc"].sum()), n_w12=int(t["w12"].sum()), odds_ratio=orr,
                     acc_frac_with_w12=f1, acc_frac_without_w12=f0, passed=bool(orr >= 5))
    log(f"V1 Sco-Cen: {len(t)} stars, {int(t['disc'].sum())} accretors, {int(t['w12'].sum())} W1-W2 disks; accretor fraction "
        f"{f1:.2f} with and {f0:.2f} without a W1-W2 excess (odds ratio {orr:.1f}): {'passed' if orr >= 5 else 'FAILED'}")
    U0 = Table.read(data(um.INPUTS))
    us = with_acc(U0[np.asarray(U0["set"]).astype(str) == "Upper Sco"], lab)    # disc: accretor; w12: Luhman & Esplin
    orr_us, g1, g0 = odds_ratio(np.asarray(us["disc"]), np.asarray(us["w12"]))
    out["V2"] = dict(n=int(len(us)), accretor_frac_with_disk=g1, accretor_frac_without_disk=g0, odds_ratio=orr_us)
    log(f"   V2 Upper Sco (Luhman & Esplin census, {len(us)} stars): accretor fraction {g1:.2f} with a disk of any kind, "
        f"{g0:.2f} without (odds ratio {orr_us:.1f})")
    inp = json.loads((DATA / "results_scocen_discs_inputs.json").read_text())
    ds = um.DataSet(t, "Sco-Cen accretion")
    with Pool(4) as pool:
        c1, c2, c3 = scd.s123(ds, inp["beta_age_orion_per_dex"], pool, rng)
    fB = um.full_fit(ds, "B")
    c3["odds_per_sd"] = fB["odds"]["lam"]
    c3["environmental"] = bool(c3["held"] and fB["odds"]["lam"][2] < 1)
    out["A1"], out["A2_orion_w12_relation"], out["A2"] = c1, c2, c3
    out["age_odds_per_dex"] = um.full_fit(ds, "A")["age_odds_per_dex"]
    a3 = scd.fixed_odds(t, False, rng, N_BOOT)
    t_w = t.copy()
    t_w["disc"] = t_w["w12"]
    a3w = scd.fixed_odds(t_w, False, rng, N_BOOT)
    out["A3"] = dict(accretion=a3, w12_same_stars=a3w)
    out["within_subgroups"] = dict(accretion=scd.fixed_odds(t, True, rng, N_BOOT), w12_same_stars=scd.fixed_odds(t_w, True, rng, N_BOOT))
    log(f"A1 ages predict left-out subgroups: {c1['delta']:+.1f} +- {c1['se']:.1f} [{c1['boot_ci'][0]:+.1f}, {c1['boot_ci'][1]:+.1f}], "
        f"perm p {c1['perm']['p']:.4f}, better in {c1['groups_better']} of {c1['n_groups']}: {'HELD' if c1['held'] else 'not held'}")
    log(f"   Orion's W1-W2 age relation applied: {c2['delta']:+.1f} +- {c2['se']:.1f} [{c2['boot_ci'][0]:+.1f}, {c2['boot_ci'][1]:+.1f}]")
    log(f"A2 Lambda* beyond age: {c3['delta']:+.1f} +- {c3['se']:.1f} [{c3['boot_ci'][0]:+.1f}, {c3['boot_ci'][1]:+.1f}]; odds per sd "
        f"{fB['odds']['lam'][0]:.2f} [{fB['odds']['lam'][1]:.2f}, {fB['odds']['lam'][2]:.2f}]: "
        f"{'environmental' if c3['environmental'] else 'no detectable effect beyond age' if not c3['held'] else 'more accretors beyond age'}")
    log(f"A3 sign test: accretion {a3['odds']:.2f} [{a3['ci_block'][0]:.2f}, {a3['ci_block'][1]:.2f}]; W1-W2 on the same stars "
        f"{a3w['odds']:.2f} [{a3w['ci_block'][0]:.2f}, {a3w['ci_block'][1]:.2f}]")
    w = out["within_subgroups"]
    log(f"   within subgroups: accretion {w['accretion']['odds']:.2f} [{w['accretion']['ci_block'][0]:.2f}, {w['accretion']['ci_block'][1]:.2f}]; "
        f"W1-W2 {w['w12_same_stars']['odds']:.2f}")
    # ------------------------------------------------------------------ Orion
    W = dr.with_neighbours("orion")
    O = Table.read(data("disc_orion_test_stars.ecsv"))
    pos = {int(s): i for i, s in enumerate(ids(W))}
    k = np.array([pos[int(s)] for s in ids(O)])
    o = Table({"dr4_source_id": ids(O), "group": np.asarray(O["group"]).astype(str), "lam": np.asarray(O["lam4"], float),
               "bp_rp": np.asarray(W["bp_rp"], float)[k], "G": np.asarray(W["G"], float)[k], "disc": np.asarray(O["disc"], int)})
    o["block"] = np.char.add(np.floor(np.asarray(O["l"], float)).astype(int).astype(str),
                             np.char.add(":", np.floor(np.asarray(O["b"], float)).astype(int).astype(str)))
    o = with_acc(o, lab)
    res = {}
    for name, col in (("accretion", "disc"), ("w12_same_stars", "w12")):
        s = Table({"group": o["group"], "bp_rp": o["bp_rp"], "G": o["G"], "disc": np.asarray(o[col], int)})
        lb, keep = dd.strata(s, gbins=dd.GBINS)
        try:
            res[name] = td.odds_sd(np.asarray(o[col], int), np.asarray(o["lam"], float), lb, keep, np.asarray(o["block"]).astype(str), rng, N_BOOT)
        except ValueError as e:
            res[name] = dict(error=str(e))
    orr, f1, f0 = odds_ratio(np.asarray(o["disc"]), np.asarray(o["w12"]))
    out["Orion"] = dict(n=int(len(o)), n_acc=int(o["disc"].sum()), V1_odds_ratio=orr, within_groups=res)
    log(f"Orion: {len(o)} stars, {int(o['disc'].sum())} accretors; V1 odds ratio {orr:.1f}")
    for nm, r in res.items():
        if "odds" in r:
            log(f"   within groups, {nm}: {r['odds']:.2f} [{r['ci_block'][0]:.2f}, {r['ci_block'][1]:.2f}] per sd ({r['n_disc']} positives)")
    U = Table.read(data(um.INPUTS))
    uk = with_acc(U[np.asarray(U["set"]).astype(str) == "Orion-K"], lab)
    if uk["disc"].sum() >= 20:
        dk = um.DataSet(uk, "Orion-K accretion")
        with Pool(4) as pool:
            L = um.loso(dk, ("A0", "A"), pool)
        ck = um.compare(L, "A0", "A", dk, rng)
        out["Orion"]["kounkel_ages"] = ck
        log(f"   Kounkel subgroups ({dk.n} stars, {int(dk.y.sum())} accretors): ages {ck['delta']:+.1f} +- {ck['se']:.1f} "
            f"[{ck['boot_ci'][0]:+.1f}, {ck['boot_ci'][1]:+.1f}]")
    else:
        out["Orion"]["kounkel_ages"] = dict(skipped=f"{int(uk['disc'].sum())} accretors")
    (DATA / "results_accretion_test.json").write_text(json.dumps(out, indent=1, default=float))
    log("wrote data/results_accretion_test.json")


if __name__ == "__main__":
    {"inputs": inputs, "test": test}[sys.argv[1]]()
