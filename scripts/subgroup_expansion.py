"""
Expansion ages of the subgroups from DR4 astrometry (docs/disc_ages_plan.md, "Phase 1e: expansion ages").

An age that uses no isochrones, photometry or extinction. Per subgroup (Kounkel et al. 2018 in Orion, SigMA in
Sco-Cen, the Taurus groups), with every member that has parallax/error > 10 and RUWE < 1.4 (disk labels are not
used; at least 20 stars):

  velocities  tangential velocities from DR4 proper motions and parallaxes; the subgroup's mean 3D velocity fitted
              from them and the DR4 radial velocities with errors < 5 km/s (phase_scocen.group_velocity,
              regularised towards the region's mean); each star's velocity relative to the subgroup is its
              tangential velocity minus the projection of the mean velocity on its tangent plane, which removes
              the perspective expansion of a group moving along the line of sight
  plane       the tangent plane at the subgroup's centre, axes along Galactic longitude and latitude; positions
              are angular offsets times the subgroup's median distance
  rate        per axis, relative velocity = a + kappa x position (least squares, iterative 3 sigma rejection on
              MAD-scaled residuals, 5 iterations); kappa = (kappa_l + kappa_b) / 2 in km/s/pc;
              tau = 1 / (1.0227 kappa) Myr
  errors      1000 bootstrap resamples of the stars with proper motions, parallaxes and radial velocities drawn
              within their errors and the mean velocity refitted; an expansion age only if the 2.5th percentile
              of kappa is above 0

Validation: E1 (Sco-Cen, against the Ratzenboeck et al. 2023b ages used in the tests; the clock counts if
Spearman rho >= 0.5 with p < 0.05) and E2 (Orion and Taurus, reported).

    python scripts/subgroup_expansion.py           -> data/results_subgroup_expansion.json
    python scripts/subgroup_expansion.py perseus   another region, added to the same file
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table, join, unique
from scipy.stats import spearmanr

from lodestar.paths import DATA, data

import subgroup_ages as sa
from phase_scocen import group_velocity

N_MIN = 20
N_BOOT = 1000
KMS_TO_PC_MYR = 1.0227
K_AU = 4.740470                       # km/s per (mas/yr) / mas
RV_ERR_MAX = 5.0
SEED = 1201


def log(*a):
    print(*a, flush=True)


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c]).astype(float), np.nan) if c in t.colnames else np.full(len(t), np.nan)


# ICRS -> Galactic rotation (rows: Galactic axes in ICRS components)
_g = SkyCoord(x=[1.0, 0.0, 0.0], y=[0.0, 1.0, 0.0], z=[0.0, 0.0, 1.0], representation_type="cartesian",
              frame="icrs").galactic.cartesian.xyz.value
R_GAL = np.asarray(_g)                 # column j = ICRS unit vector j in Galactic components


def rv_table(reg, ids):
    """DR4 radial velocities of a region's members (cached)."""
    if reg == "orion":
        t = Table.read(data("orion_dr4_rv.ecsv"))
        return t["dr4_source_id", "radial_velocity", "radial_velocity_error"]
    f = Path(data(f"rv_dr4_{reg}.ecsv"))
    if f.exists():
        return Table.read(f)
    adql = ("SELECT u.sid AS dr4_source_id, g.radial_velocity, g.radial_velocity_error "
            "FROM tap_upload.ids AS u JOIN gaiadr4.gaia_source AS g ON g.source_id = u.sid")
    t = sa._tap(adql, np.unique(np.asarray(ids, np.int64)), f"radial velocities {reg}")
    t.write(f, format="ascii.ecsv", overwrite=True)
    return t


def astrometry(reg):
    """Members with group, DR4 astrometry and radial velocity, after the quality cuts."""
    if reg in ("perseus", "vela", "cfn"):                # scripts/region_discs.py inputs
        t = Table.read(data(f"{reg}_inputs.ecsv"))
        t = t[np.asarray(t["dr4_source_id"], np.int64) > 0]
        t = t["dr4_source_id", "group", "ra", "dec", "parallax", "parallax_error", "pmra", "pmra_error", "pmdec",
              "pmdec_error", "ruwe"]
    elif reg == "taurus":
        t = Table.read(data("taurus_inputs.ecsv"))
        t = t[np.asarray(t["in_group"], bool)]
        t["group"] = np.asarray(t["gmm"]).astype(str)
        t = t["dr4_source_id", "group", "ra", "dec", "parallax", "parallax_error", "pmra", "pmra_error", "pmdec",
              "pmdec_error", "ruwe"]
    else:
        key = "orion_kounkel" if reg == "orion" else reg
        m = sa.members(reg)[key]["dr4_source_id", "group"]
        a = unique(Table.read(data(f"{reg}_dr4_match.ecsv"))["dr4_source_id", "ra", "dec", "parallax", "parallax_error",
                                                                 "pmra", "pmra_error", "pmdec", "pmdec_error", "ruwe"],
                   keys="dr4_source_id")
        t = join(m, a, keys="dr4_source_id")
    t["dr4_source_id"] = np.asarray(t["dr4_source_id"], np.int64)
    rv = unique(rv_table(reg, t["dr4_source_id"]), keys="dr4_source_id")
    rv["dr4_source_id"] = np.asarray(rv["dr4_source_id"], np.int64)
    t = join(t, rv, keys="dr4_source_id", join_type="left")
    g = np.asarray(t["group"]).astype(str)
    ok = (fl(t, "parallax") / fl(t, "parallax_error") > 10) & (fl(t, "ruwe") < 1.4) & ~np.isin(g, ("", "nan"))
    for c in ("ra", "dec", "pmra", "pmdec", "pmra_error", "pmdec_error"):
        ok &= np.isfinite(fl(t, c))
    return t[ok]


def arrays(t):
    out = {c: fl(t, c) for c in ("ra", "dec", "parallax", "parallax_error", "pmra", "pmra_error", "pmdec",
                                 "pmdec_error", "radial_velocity", "radial_velocity_error")}
    rv_ok = np.isfinite(out["radial_velocity"]) & (out["radial_velocity_error"] < RV_ERR_MAX)
    out["rv_ok"] = rv_ok
    return out


def kinematics(a, idx=None, rng=None):
    """Unit vectors n (Galactic), tangential velocities vt (km/s), distances (pc), radial velocities."""
    s = slice(None) if idx is None else idx
    ra, dec = np.radians(a["ra"][s]), np.radians(a["dec"][s])
    plx, pmra, pmdec = a["parallax"][s].copy(), a["pmra"][s].copy(), a["pmdec"][s].copy()
    rv = a["radial_velocity"][s].copy()
    if rng is not None:
        plx = np.clip(plx + rng.normal(0, a["parallax_error"][s]), 0.05, None)
        pmra = pmra + rng.normal(0, a["pmra_error"][s])
        pmdec = pmdec + rng.normal(0, a["pmdec_error"][s])
        e = np.nan_to_num(a["radial_velocity_error"][s])
        rv = rv + rng.normal(0, 1, len(rv)) * e
    n = np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    p = np.column_stack([-np.sin(ra), np.cos(ra), np.zeros_like(ra)])
    q = np.column_stack([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)])
    vt = (K_AU / plx)[:, None] * (pmra[:, None] * p + pmdec[:, None] * q)
    return n @ R_GAL.T, vt @ R_GAL.T, 1000.0 / plx, rv, a["rv_ok"][s]


def fit_axis(x, v):
    keep = np.ones(len(x), bool)
    k = np.nan
    for _ in range(5):
        if keep.sum() < 5:
            break
        A = np.column_stack([np.ones(keep.sum()), x[keep]])
        c = np.linalg.lstsq(A, v[keep], rcond=None)[0]
        k = float(c[1])
        r = v - (c[0] + c[1] * x)
        med = np.median(r[keep])
        sc = 1.4826 * np.median(np.abs(r[keep] - med))
        new = np.abs(r - med) < 3 * max(sc, 1e-6)
        if np.array_equal(new, keep):
            break
        keep = new
    return k, int(keep.sum())


def rate(n, vt, d, rv, rv_ok, prior):
    V = group_velocity(n, vt, rv, rv_ok, prior)
    P = np.eye(3)[None] - n[:, :, None] * n[:, None, :]
    urel = vt - P @ V
    n0 = n.mean(0)
    n0 /= np.linalg.norm(n0)
    e1 = np.cross([0.0, 0.0, 1.0], n0)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n0, e1)
    dm = float(np.median(d))
    x = np.column_stack([n @ e1, n @ e2]) / (n @ n0)[:, None] * dm
    kl, nl = fit_axis(x[:, 0], urel @ e1)
    kb, nb = fit_axis(x[:, 1], urel @ e2)
    return kl, kb, dm, (nl, nb)


def one(args):
    key, a, prior, seed = args
    rng = np.random.default_rng(seed)
    n, vt, d, rv, rv_ok = kinematics(a)
    kl, kb, dm, nk = rate(n, vt, d, rv, rv_ok, prior)
    N = len(n)
    boot = np.empty((N_BOOT, 2))
    for b in range(N_BOOT):
        idx = rng.integers(0, N, N)
        bn, bvt, bd, brv, bok = kinematics(a, idx, rng)
        boot[b] = rate(bn, bvt, bd, brv, bok, prior)[:2]
    kap = boot.mean(1)
    pc = np.percentile(kap, [2.5, 16, 50, 84, 97.5])
    kappa = 0.5 * (kl + kb)
    sig = bool(pc[0] > 0)
    tau = lambda k: float(1.0 / (KMS_TO_PC_MYR * k)) if k > 0 else None
    return key, dict(n=int(N), n_rv=int(rv_ok.sum()), d_med_pc=dm, n_kept=list(nk),
                     kappa_l=float(kl), kappa_b=float(kb), kappa=float(kappa),
                     kappa_l_68=[float(x) for x in np.percentile(boot[:, 0], [16, 84])],
                     kappa_b_68=[float(x) for x in np.percentile(boot[:, 1], [16, 84])],
                     kappa_pct=[float(x) for x in pc], expanding=sig,
                     tau_myr=tau(kappa) if sig else None,
                     tau_95=[tau(pc[4]), tau(pc[0])] if sig else None,
                     tau_68=[tau(pc[3]), tau(pc[1]) if pc[1] > 0 else None] if sig else None)


def rho(a, b):
    k = sorted(set(a) & set(b))
    if len(k) < 3:
        return dict(n=len(k), rho=None, p=None)
    r = spearmanr([a[x] for x in k], [b[x] for x in k])
    return dict(n=len(k), rho=float(r.statistic), p=float(r.pvalue),
                median_ratio=float(np.median([a[x] / b[x] for x in k])))


def validation(S):
    import disc_unified_model as um
    import scocen_discs as scd
    import taurus_discs as td
    tau = {}
    for key, r in S.items():
        reg, grp = key.split("|", 1)
        if r and r["expanding"]:
            tau.setdefault(reg, {})[grp] = r["tau_myr"]
    A = json.loads((DATA / "results_subgroup_ages.json").read_text())["ages"]
    ours = lambda reg, s, k: {key.split("|", 1)[1]: v[s][k]["age_myr"] for key, v in A.items()
                             if key.startswith(reg + "|") and v.get(s, {}).get(k)}
    E1 = rho(tau.get("scocen", {}), scd.group_ages(scd.AGE_COL))
    E1["usable"] = bool(E1["rho"] is not None and E1["rho"] >= 0.5 and E1["p"] < 0.05)
    o = tau.get("orion_kounkel", {})
    E2 = {"orion_vs_kounkel": rho(o, {g: 10 ** v for g, v in um.kounkel_ages().items()}),
          "orion_vs_P_bp_rp": rho(o, ours("orion_kounkel", "P", "bp_rp")),
          "orion_vs_P_joint": rho(o, ours("orion_kounkel", "P", "joint")),
          "taurus_vs_test_ages": rho(tau.get("taurus", {}), dict(td.AGES_MYR))}
    return dict(E1=E1, E2=E2, n_expanding={k: len(v) for k, v in tau.items()})


REGIONS = ("orion", "scocen", "taurus")


def main(regions=REGIONS):
    jobs = []
    seed = SEED + (1000 if tuple(regions) != REGIONS else 0)
    for reg in regions:
        t = astrometry(reg)
        a = arrays(t)
        n, vt, d, rv, rv_ok = kinematics(a)
        prior = group_velocity(n, vt, rv, rv_ok, np.zeros(3), lam=1e-3)
        g = np.asarray(t["group"]).astype(str)
        prefix = "orion_kounkel" if reg == "orion" else reg
        u_, c_ = np.unique(g, return_counts=True)
        log(f"{reg}: {len(t)} stars, {int(rv_ok.sum())} with DR4 RVs; {int((c_ >= N_MIN).sum())} of {len(u_)} "
            f"subgroups with >= {N_MIN} stars; region velocity {np.round(prior, 2)} km/s")
        for x, c in zip(u_, c_):
            if c < N_MIN:
                continue
            k = g == x
            jobs.append((f"{prefix}|{x}", {kk: v[k] for kk, v in a.items()}, prior, seed))
            seed += 1
    with Pool(4) as pool:
        res = dict(pool.map(one, jobs, chunksize=1))
    for key in sorted(res):
        r = res[key]
        log(f"  {key:28s} n {r['n']:4d} (RV {r['n_rv']:3d})  kappa_l {r['kappa_l']:+.4f} kappa_b {r['kappa_b']:+.4f}  "
            f"kappa {r['kappa']:+.4f} [{r['kappa_pct'][0]:+.4f}, {r['kappa_pct'][4]:+.4f}]"
            + (f"  tau {r['tau_myr']:.1f} Myr" if r["expanding"] else ""))
    if tuple(regions) != REGIONS:                  # another region: added to the existing file, validation unchanged
        out = json.loads((DATA / "results_subgroup_expansion.json").read_text())
        out["subgroups"].update(res)
        (DATA / "results_subgroup_expansion.json").write_text(json.dumps(out, indent=1))
        log("added to data/results_subgroup_expansion.json")
        return
    V = validation(res)
    out = dict(config=dict(N_MIN=N_MIN, N_BOOT=N_BOOT, RV_ERR_MAX=RV_ERR_MAX, SEED=SEED), subgroups=res,
               validation=V)
    (DATA / "results_subgroup_expansion.json").write_text(json.dumps(out, indent=1))
    log(f"expanding subgroups: {V['n_expanding']}")
    log(f"E1 Sco-Cen: {V['E1']}")
    for k, v in V["E2"].items():
        log(f"E2 {k}: {v}")
    log("wrote data/results_subgroup_expansion.json")


if __name__ == "__main__":
    import sys
    main(tuple(sys.argv[1:]) or REGIONS)
