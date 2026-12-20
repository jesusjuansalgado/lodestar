"""
New regions for the disk tests, step 1: inputs, ages and the age-precision gate, before any disk label of the
region is used beyond total counts (docs/perseus_plan.md, docs/vela_cfn_plan.md).

Regions and members.
  perseus  Olivares et al. 2023 (J/A+A/671/A1 table C1): eight groups; 1.5-degree sky blocks
  vela     Vela OB2: the clusters of Hunt & Reffert 2023 (J/A+A/673/A114) with 250 < l < 275, -16 < b < -2,
           250 < dist50 < 550 pc, N >= 20 and logAge50 < 7.7; members inside the tidal radius with Prob >= 0.5;
           1-degree blocks
  cfn      Cepheus Far North: Kerr et al. 2022 (J/ApJ/941/49 table 2), subgroups SG1-SG7 (their disk column is not
           read); 2.5-degree blocks

Common to all.
  astrometry  Gaia DR4 via the ESA archive's gaiadr4.dr3_neighbourhood (DR3 id -> DR4), best match by angular
              distance and magnitude difference; sources without a neighbourhood row looked up by their DR3 id
  disks       AllWISE through the DR3 best-neighbour table, the study's classifier (locus fitted on Orion and
              Sco-Cen): wise12 = W1-W2 excess > 4 sigma, wise13 = W1-W3 excess where W3 decides; in step 1 only to
              remove stars with an excess from the isochrone fits, and as totals
  Lambda*     LODESTAR 3D on the stars passing unreliable_astrometry = 0, RUWE < 1.4, parallax/error > 20;
              k = 4, 8, 16, 32; q = 0.01; qref = 0.75; k_bg = half of those stars rounded to 50 (sensitivity x0.6, x1.6)
  other       colour bins with the study's BP-RP edges; 3D densities (8th neighbour, completeness 1.5)
  gate        G1 Spearman(BP-RP ages, G-RP ages) >= 0.8 for PARSEC and BHAC15; G2 >= 6 subgroups with a PARSEC
              BP-RP age spanning >= 0.3 dex; G3 Spearman(expansion, PARSEC BP-RP) >= 0.5 if >= 5 subgroups have both

    python scripts/region_discs.py fetch  REGION   -> catalogues, DR4 and AllWISE (cached)
    python scripts/region_discs.py inputs REGION   -> data/REGION_inputs.ecsv, data/results_REGION_inputs.json
    python scripts/subgroup_ages.py fit REGION; python scripts/subgroup_ages.py second REGION
    python scripts/subgroup_expansion.py REGION
    python scripts/region_discs.py gate   REGION   -> data/results_REGION_gate.json
"""
import io
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import requests
from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.io.votable import parse_single_table
from astropy.table import Table, join, vstack
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from lodestar.paths import DATA, data

import disc_age_env as dae
import disc_density as dd
import disc_validation as dv
import taurus_discs as td
import wise_discs as wd

warnings.filterwarnings("ignore")
f12 = td.f12
COMP = 1.5
ESA = "https://gea.esac.esa.int/tap-server/tap/sync"
VELA_BOX = dict(l=(250.0, 275.0), b=(-16.0, -2.0), dist=(250.0, 550.0), n_min=20, log_age_max=7.7)


def log(*a):
    print(*a, flush=True)


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c]).astype(float), np.nan)


def members_perseus():
    t = td.viz("J/A+A/671/A1/tablec1", "Group,GaiaDR3,RA_ICRS,DE_ICRS,meanX,meanY,meanZ,meanU,meanV,meanW,mapmass,mapAv",
               "olivares2023_perseus")
    return Table({"dr3_source_id": np.asarray(t["GaiaDR3"], np.int64),
                  "group": np.ma.filled(np.ma.asarray(t["Group"]).astype(str), "").astype(str)})


def vela_clusters():
    c = td.viz("J/A+A/673/A114/clusters", "Name,Type,N,RA_ICRS,DE_ICRS,dist50,logAge50,logAge16,logAge84,AV50,r50",
               "hunt2023_clusters")
    g = SkyCoord(fl(c, "RA_ICRS") * u.deg, fl(c, "DE_ICRS") * u.deg).galactic
    l, b, d, a = g.l.deg, g.b.deg, fl(c, "dist50"), fl(c, "logAge50")
    B = VELA_BOX
    m = (l > B["l"][0]) & (l < B["l"][1]) & (b > B["b"][0]) & (b < B["b"][1]) & (d > B["dist"][0]) & (d < B["dist"][1]) \
        & (np.asarray(c["N"]) >= B["n_min"]) & (a < B["log_age_max"])
    return c[m]


def members_vela():
    f = Path(data("ref_hunt2023_vela_members.ecsv"))
    if not f.exists():
        parts = []
        for name in np.asarray(vela_clusters()["Name"]).astype(str):
            r = requests.get(dv.VIZ, params={"-source": "J/A+A/673/A114/members", "Name": f"={name}",
                                             "-out": "Name,GaiaDR3,inrt,Prob", "-out.max": "unlimited"}, timeout=600)
            r.raise_for_status()
            parts.append(parse_single_table(io.BytesIO(r.content)).to_table())
        vstack(parts).write(f, format="ascii.ecsv", overwrite=True)
    t = Table.read(f)
    inrt = np.asarray(np.ma.filled(np.ma.asarray(t["inrt"]), False)).astype(str)
    keep = np.isin(np.char.lower(inrt), ("true", "1", "t")) & (fl(t, "Prob") >= 0.5)
    t = t[keep]
    return Table({"dr3_source_id": np.asarray(t["GaiaDR3"], np.int64), "group": np.asarray(t["Name"]).astype(str)})


def members_cfn():
    t = td.viz("J/ApJ/941/49/table2", "GaiaEDR3,SG,RA_ICRS,DE_ICRS,Gmag,BP-RP,Plx", "kerr2022_cfn")
    sg = np.ma.filled(np.ma.asarray(t["SG"]).astype(float), np.nan)
    return Table({"dr3_source_id": np.asarray(t["GaiaEDR3"], np.int64),
                  "group": np.array([f"SG{int(x)}" if np.isfinite(x) else "" for x in sg])})


REGIONS = {"perseus": dict(members=members_perseus, block=1.5),
           "vela": dict(members=members_vela, block=1.0),
           "cfn": dict(members=members_cfn, block=2.5)}


def dr4(reg, m):
    f = Path(data(f"{reg}_dr4_match.ecsv"))
    if f.exists():
        return Table.read(f)
    ids = Table({"sid": np.unique(np.asarray(m["dr3_source_id"], np.int64))})
    # the ESA archive's gaiadr4.dr3_neighbourhood (the ARI mirror's all_dr_neighbourhood did not answer for Perseus)
    t = f12.tap_chunked("SELECT n.dr3_source_id, n.angular_distance AS dr3_angular_distance, "
                        "n.magnitude_difference AS dr3_magnitude_difference, "
                        f"{f12.DR4_COLS} FROM tap_upload.ids AS u "
                        "JOIN gaiadr4.dr3_neighbourhood AS n ON n.dr3_source_id = u.sid "
                        "JOIN gaiadr4.gaia_source AS g ON g.source_id = n.source_id", ids,
                        cache=data(f"gaia_dr4_{reg}_chunk"), url=ESA)
    t = f12.best(t, "dr3_source_id", np.hypot(np.asarray(t["dr3_angular_distance"], float) / 100,
                                              np.nan_to_num(np.asarray(t["dr3_magnitude_difference"], float), nan=9)))
    miss = Table({"sid": np.setdiff1d(np.asarray(ids["sid"], np.int64), np.asarray(t["dr3_source_id"], np.int64))})
    if len(miss):
        t2 = f12.tap_chunked(f"SELECT u.sid AS dr3_source_id, {f12.DR4_COLS} FROM tap_upload.ids AS u "
                             "JOIN gaiadr4.gaia_source AS g ON g.source_id = u.sid", miss,
                             cache=data(f"gaia_dr4_{reg}_same_id"), url=ESA)
        t2["dr3_angular_distance"] = np.zeros(len(t2))
        t2["dr3_magnitude_difference"] = np.zeros(len(t2))
        log(f"   {len(miss)} without a neighbourhood row; {len(t2)} found in gaiadr4.gaia_source under the same id")
        t = vstack([t, t2[t.colnames]]) if len(t2) else t
    t.write(f, format="ascii.ecsv", overwrite=True)
    return t


def fetch(reg):
    m = REGIONS[reg]["members"]()
    t4 = dr4(reg, m)
    aw = wd.allwise(reg, np.unique(np.asarray(m["dr3_source_id"], np.int64)))
    u_, c_ = np.unique(np.asarray(m["group"]), return_counts=True)
    log(f"{reg}: {len(m)} members in {len(u_)} groups {dict(zip(u_.tolist(), c_.tolist()))}; DR4 matches {len(t4)}; "
        f"AllWISE {len(aw)}")


def wise_flags(reg, t):
    R = wd.regions()
    allp = [wd.phot(x) for x in R.values()]
    L12 = wd.locus(np.concatenate([p["bprp"] for p in allp]), np.concatenate([p["w1"] - p["w2"] for p in allp]),
                   np.concatenate([p["ok12"] for p in allp]))
    L13 = wd.locus(np.concatenate([p["bprp"] for p in allp]), np.concatenate([p["w1"] - p["w3"] for p in allp]),
                   np.concatenate([p["ok12"] & p["ok3"] for p in allp]))
    aw = wd.allwise(reg, np.unique(np.asarray(t["dr3_source_id"], np.int64)))
    w = join(t["dr3_source_id", "bp_rp"], aw, keys="dr3_source_id", join_type="left")
    w = wd.classify(w, L12, L13)
    out = []
    for c in ("disc12", "disc13"):
        m = dict(zip(np.asarray(w["dr3_source_id"], np.int64), np.asarray(w[c], int)))
        out.append(np.array([m.get(int(x), -1) for x in np.asarray(t["dr3_source_id"], np.int64)]))
    return out


def inputs(reg):
    m = REGIONS[reg]["members"]()
    m = m[np.asarray(m["group"]) != ""]
    t = join(m, dr4(reg, m), keys="dr3_source_id", join_type="left")
    groups = sorted(set(np.asarray(t["group"]).astype(str)))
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
    t["in_group"] = np.asarray(t["good"], bool)
    blk = REGIONS[reg]["block"]
    l, b = fl(t, "l") % 360, fl(t, "b")
    t["block"] = np.char.add(np.floor(l / blk).astype(int).astype(str), np.char.add(":", np.floor(b / blk).astype(int).astype(str)))
    t["cbin"] = np.digitize(fl(t, "bp_rp"), dd.COLOUR_BINS)
    t["wise12"], t["wise13"] = wise_flags(reg, t)
    g = np.asarray(t["good"], bool)
    n3 = np.full(len(t), np.nan)
    r8 = cKDTree(X[g]).query(X[g], dae.K_NN + 1)[0][:, -1]
    n3[g] = (dae.K_NN - 1) / (4 / 3 * np.pi * r8 ** 3) * COMP
    t["n3d"] = n3
    t["dr4_source_id"] = np.ma.filled(np.ma.asarray(t["dr4_source_id"]).astype(np.int64), -1)
    t.write(data(f"{reg}_inputs.ecsv"), format="ascii.ecsv", overwrite=True)
    w12, w13 = np.asarray(t["wise12"]), np.asarray(t["wise13"])
    gg = np.asarray(t["group"]).astype(str)
    out = dict(n_members=len(t), n_dr4=int(np.isfinite(fl(t, "parallax")).sum()), n_good=n_good, kbg=kbg,
               kbg_sens=list(kbg_sens),
               n_per_group={x: dict(members=int(np.sum(gg == x)), good=int(np.sum((gg == x) & g))) for x in groups},
               distance_pc_median={x: float(np.median(1000 / fl(t, "parallax")[(gg == x) & g])) if np.any((gg == x) & g)
                                   else None for x in groups},
               wise12_counts=dict(classifiable=int(np.sum(w12 >= 0)), flagged=int(np.sum(w12 == 1))),
               wise13_counts=dict(classifiable=int(np.sum(w13 >= 0)), flagged=int(np.sum(w13 == 1))),
               n3d_pct_5_50_95_99=[float(x) for x in np.percentile(n3[g], [5, 50, 95, 99])])
    (DATA / f"results_{reg}_inputs.json").write_text(json.dumps(out, indent=1))
    log(json.dumps({k: out[k] for k in ("n_members", "n_dr4", "n_good", "kbg", "wise12_counts", "wise13_counts")}))
    log(json.dumps(out["n_per_group"]))


def gate(reg):
    A = json.loads((DATA / "results_subgroup_ages.json").read_text())["ages"]
    E = json.loads((DATA / "results_subgroup_expansion.json").read_text())["subgroups"]
    pre = f"{reg}|"
    ages = lambda s, d: {k.split("|", 1)[1]: v[s][d]["age_myr"] for k, v in A.items()
                         if k.startswith(pre) and v.get(s, {}).get(d)}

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
    ex = {k.split("|", 1)[1]: v["tau_myr"] for k, v in E.items() if k.startswith(pre) and v and v["expanding"]}
    G3 = rho(ex, pb)
    G3["applied"] = G3["n"] >= 5
    passes = dict(G1=all(r["rho"] is not None and r["rho"] >= 0.8 for r in G1.values()),
                  G2=G2["n"] >= 6 and rng_dex >= 0.3,
                  G3=(G3["rho"] is not None and G3["rho"] >= 0.5) if G3["applied"] else None)
    out = dict(G1=G1, G2=G2, G3=G3, passes=passes,
               gate_passes=bool(passes["G1"] and passes["G2"] and passes["G3"] is not False),
               ages={s: {d: ages(s, d) for d in ("bp_rp", "g_rp", "joint")} for s in ("P", "B", "S0", "S34", "S51")},
               expansion={k.split("|", 1)[1]: v for k, v in E.items() if k.startswith(pre)})
    (DATA / f"results_{reg}_gate.json").write_text(json.dumps(out, indent=1))
    log(json.dumps({k: out[k] for k in ("G1", "G2", "G3", "passes", "gate_passes")}, indent=1))


if __name__ == "__main__":
    {"fetch": fetch, "inputs": inputs, "gate": gate}[sys.argv[1]](sys.argv[2])
