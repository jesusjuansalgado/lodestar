"""
Perseus as a fourth region for the disk tests (docs/perseus_plan.md). Step 1: inputs, ages and the age-precision
gate, before any Perseus disk label is used beyond total counts.

Data.
  members     Olivares et al. 2023 (A&A 671, A1; J/A+A/671/A1 table C1): 1052 Gaia DR3 candidate members in eight
              groups (IC 348 core and halo, NGC 1333, Heleus, Alcaeus, Gorgophone core and halo, Autochthe); their
              isochrone-based masses and extinctions are not used
  astrometry  Gaia DR4 via the ESA archive's gaiadr4.dr3_neighbourhood (DR3 id -> DR4), best match by angular distance
              and magnitude difference; sources without a neighbourhood row looked up by their DR3 id
  disks       AllWISE through the DR3 best-neighbour table, the study's classifier (locus fitted on Orion and
              Sco-Cen): wise12 = W1-W2 excess > 4 sigma, wise13 = W1-W3 excess where W3 decides; in step 1 only to
              remove stars with an excess from the isochrone fits, and as total counts
  Lambda*     LODESTAR 3D on the stars passing unreliable_astrometry = 0, RUWE < 1.4, parallax/error > 20;
              k = 4, 8, 16, 32; q = 0.01; qref = 0.75; k_bg = half of those stars rounded to 50 (sensitivity x0.6, x1.6)
  blocks      1.5-degree Galactic sky blocks; colour bins with the study's BP-RP edges; 3D densities (8th neighbour,
              completeness 1.5) and the encounter probability within 100 au over each group's age

Gate (fixed in the plan): G1 Spearman(BP-RP ages, G-RP ages) >= 0.8 for PARSEC and BHAC15; G2 at least 6 subgroups
with a PARSEC BP-RP age spanning >= 0.3 dex; G3 Spearman(expansion, PARSEC BP-RP) >= 0.5 if >= 5 subgroups have both.

    python scripts/perseus_discs.py fetch    -> catalogues, DR4 and AllWISE (cached)
    python scripts/perseus_discs.py inputs   -> data/perseus_inputs.ecsv, data/results_perseus_inputs.json
    python scripts/subgroup_ages.py fit perseus; python scripts/subgroup_ages.py second perseus
    python scripts/subgroup_expansion.py perseus
    python scripts/perseus_discs.py gate     -> data/results_perseus_gate.json
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from astropy.table import Table, join, vstack
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from lodestar.paths import DATA, data

import disc_age_env as dae
import disc_density as dd
import taurus_discs as td
import wise_discs as wd

warnings.filterwarnings("ignore")
f12 = td.f12
GROUPS = ("IC348_core", "IC348_halo", "NGC1333", "Heleus", "Alcaeus", "Gorgophone_core", "Gorgophone_halo", "Autochthe")
BLOCK_DEG = 1.5
COMP = 1.5
INPUTS = "perseus_inputs.ecsv"
ESA = "https://gea.esac.esa.int/tap-server/tap/sync"


def log(*a):
    print(*a, flush=True)


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c]).astype(float), np.nan)


def members():
    t = td.viz("J/A+A/671/A1/tablec1", "Group,GaiaDR3,RA_ICRS,DE_ICRS,meanX,meanY,meanZ,meanU,meanV,meanW,mapmass,mapAv",
               "olivares2023_perseus")
    return Table({"dr3_source_id": np.asarray(t["GaiaDR3"], np.int64),
                  "group": np.ma.filled(np.ma.asarray(t["Group"]).astype(str), "").astype(str)})


def dr4(m):
    f = Path(data("perseus_dr4_match.ecsv"))
    if f.exists():
        return Table.read(f)
    ids = Table({"sid": np.unique(np.asarray(m["dr3_source_id"], np.int64))})
    # the ESA archive's gaiadr4.dr3_neighbourhood (the ARI mirror's all_dr_neighbourhood did not answer)
    t = f12.tap_chunked("SELECT n.dr3_source_id, n.angular_distance AS dr3_angular_distance, "
                        "n.magnitude_difference AS dr3_magnitude_difference, "
                        f"{f12.DR4_COLS} FROM tap_upload.ids AS u "
                        "JOIN gaiadr4.dr3_neighbourhood AS n ON n.dr3_source_id = u.sid "
                        "JOIN gaiadr4.gaia_source AS g ON g.source_id = n.source_id", ids,
                        cache=data("gaia_dr4_perseus_chunk"), url=ESA)
    t = f12.best(t, "dr3_source_id", np.hypot(np.asarray(t["dr3_angular_distance"], float) / 100,
                                              np.nan_to_num(np.asarray(t["dr3_magnitude_difference"], float), nan=9)))
    miss = Table({"sid": np.setdiff1d(np.asarray(ids["sid"], np.int64), np.asarray(t["dr3_source_id"], np.int64))})
    if len(miss):
        t2 = f12.tap_chunked(f"SELECT u.sid AS dr3_source_id, {f12.DR4_COLS} FROM tap_upload.ids AS u "
                             "JOIN gaiadr4.gaia_source AS g ON g.source_id = u.sid", miss,
                             cache=data("gaia_dr4_perseus_same_id"), url=ESA)
        t2["dr3_angular_distance"] = np.zeros(len(t2))
        t2["dr3_magnitude_difference"] = np.zeros(len(t2))
        log(f"   {len(miss)} without a neighbourhood row; {len(t2)} found in gaiadr4.gaia_source under the same id")
        t = vstack([t, t2[t.colnames]])
    t.write(f, format="ascii.ecsv", overwrite=True)
    return t


def fetch():
    m = members()
    t4 = dr4(m)
    aw = wd.allwise("perseus", np.unique(np.asarray(m["dr3_source_id"], np.int64)))
    log(f"Olivares {len(m)}; DR4 matches {len(t4)}; AllWISE {len(aw)}")


def wise_flags(t):
    R = wd.regions()
    allp = [wd.phot(x) for x in R.values()]
    L12 = wd.locus(np.concatenate([p["bprp"] for p in allp]), np.concatenate([p["w1"] - p["w2"] for p in allp]),
                   np.concatenate([p["ok12"] for p in allp]))
    L13 = wd.locus(np.concatenate([p["bprp"] for p in allp]), np.concatenate([p["w1"] - p["w3"] for p in allp]),
                   np.concatenate([p["ok12"] & p["ok3"] for p in allp]))
    aw = wd.allwise("perseus", np.unique(np.asarray(t["dr3_source_id"], np.int64)))
    w = join(t["dr3_source_id", "bp_rp"], aw, keys="dr3_source_id", join_type="left")
    w = wd.classify(w, L12, L13)
    out = []
    for c in ("disc12", "disc13"):
        m = dict(zip(np.asarray(w["dr3_source_id"], np.int64), np.asarray(w[c], int)))
        out.append(np.array([m.get(int(x), -1) for x in np.asarray(t["dr3_source_id"], np.int64)]))
    return out


def inputs():
    m = members()
    t = join(m, dr4(m), keys="dr3_source_id", join_type="left")
    unrel = np.nan_to_num(fl(t, "unreliable_astrometry"), nan=1.0)
    t["good"] = np.isfinite(fl(t, "parallax")) & (fl(t, "parallax") / fl(t, "parallax_error") > 20) & \
        (fl(t, "ruwe") < 1.4) & (unrel == 0)
    n_good = int(np.sum(t["good"]))
    kbg = int(round(n_good / 2 / 50) * 50)
    kbg_sens = (int(round(0.6 * kbg / 50) * 50), int(round(1.6 * kbg / 50) * 50))
    lam, X = td.lambda_star(t, kbg)
    t["lam"] = lam
    for k in kbg_sens:
        t[f"lam_{k}"] = td.lambda_star(t, k)[0]
    t["X"], t["Y"], t["Z"] = X[:, 0], X[:, 1], X[:, 2]
    t["in_group"] = np.isin(t["group"], GROUPS) & np.asarray(t["good"], bool)
    l, b = fl(t, "l") % 360, fl(t, "b")
    t["block"] = np.char.add(np.floor(l / BLOCK_DEG).astype(int).astype(str),
                             np.char.add(":", np.floor(b / BLOCK_DEG).astype(int).astype(str)))
    t["cbin"] = np.digitize(fl(t, "bp_rp"), dd.COLOUR_BINS)
    t["wise12"], t["wise13"] = wise_flags(t)
    g = np.asarray(t["good"], bool)
    n3 = np.full(len(t), np.nan)
    r8 = cKDTree(X[g]).query(X[g], dae.K_NN + 1)[0][:, -1]
    n3[g] = (dae.K_NN - 1) / (4 / 3 * np.pi * r8 ** 3) * COMP
    t["n3d"] = n3
    t["dr4_source_id"] = np.ma.filled(np.ma.asarray(t["dr4_source_id"]).astype(np.int64), -1)
    t.write(data(INPUTS), format="ascii.ecsv", overwrite=True)
    w12, w13 = np.asarray(t["wise12"]), np.asarray(t["wise13"])
    out = dict(n_members=len(t), n_dr4=int(np.isfinite(fl(t, "parallax")).sum()), n_good=n_good, kbg=kbg,
               kbg_sens=list(kbg_sens),
               n_per_group={x: dict(members=int(np.sum(t["group"] == x)), good=int(np.sum((t["group"] == x) & g)))
                            for x in GROUPS},
               distance_pc_median={x: float(np.median(1000 / fl(t, "parallax")[(t["group"] == x) & g])) for x in GROUPS},
               wise12_counts=dict(classifiable=int(np.sum(w12 >= 0)), flagged=int(np.sum(w12 == 1))),
               wise13_counts=dict(classifiable=int(np.sum(w13 >= 0)), flagged=int(np.sum(w13 == 1))),
               n3d_pct_5_50_95_99=[float(x) for x in np.percentile(n3[g], [5, 50, 95, 99])])
    (DATA / "results_perseus_inputs.json").write_text(json.dumps(out, indent=1))
    log(json.dumps(out, indent=1))


def gate():
    A = json.loads((DATA / "results_subgroup_ages.json").read_text())["ages"]
    E = json.loads((DATA / "results_subgroup_expansion.json").read_text())["subgroups"]
    ages = lambda s, d: {k.split("|", 1)[1]: v[s][d]["age_myr"] for k, v in A.items()
                         if k.startswith("perseus|") and v.get(s, {}).get(d)}

    def rho(a, b):
        k = sorted(set(a) & set(b))
        if len(k) < 3:
            return dict(n=len(k), rho=None, p=None)
        r = spearmanr([a[x] for x in k], [b[x] for x in k])
        return dict(n=len(k), rho=float(r.statistic), p=float(r.pvalue))
    G1 = {s: rho(ages(s, "bp_rp"), ages(s, "g_rp")) for s in ("P", "B")}
    pb = ages("P", "bp_rp")
    rng_dex = float(np.log10(max(pb.values()) / min(pb.values()))) if pb else 0.0
    G2 = dict(n=len(pb), range_dex=rng_dex)
    ex = {k.split("|", 1)[1]: v["tau_myr"] for k, v in E.items() if k.startswith("perseus|") and v and v["expanding"]}
    G3 = rho(ex, pb)
    G3["applied"] = G3["n"] >= 5
    passes = dict(G1=all(r["rho"] is not None and r["rho"] >= 0.8 for r in G1.values()),
                  G2=G2["n"] >= 6 and rng_dex >= 0.3,
                  G3=(G3["rho"] is not None and G3["rho"] >= 0.5) if G3["applied"] else None)
    out = dict(G1=G1, G2=G2, G3=G3, passes=passes,
               gate_passes=bool(passes["G1"] and passes["G2"] and passes["G3"] is not False),
               ages={s: {d: ages(s, d) for d in ("bp_rp", "g_rp", "joint")} for s in ("P", "B", "S0", "S34", "S51")},
               expansion={k.split("|", 1)[1]: v for k, v in E.items() if k.startswith("perseus|")})
    (DATA / "results_perseus_gate.json").write_text(json.dumps(out, indent=1))
    log(json.dumps({k: out[k] for k in ("G1", "G2", "G3", "passes", "gate_passes")}, indent=1))


if __name__ == "__main__":
    {"fetch": fetch, "inputs": inputs, "gate": gate}[sys.argv[1]]()
