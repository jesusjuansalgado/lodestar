"""
Investigation, second pass: G1 (physical-scale 3D densities and distance to dense substructure)
and G3 (leave one group out: predicted against observed disc fractions).

G1  For every Orion test star:
      dens3d_r   3D number density of all sample stars within r = 2, 4, 8 pc (log). The median
                 distance error is ~4 pc (90th percentile ~8 pc), so spheres below ~8 pc are smeared
                 along the line of sight: they are lower bounds on contrast, not true local densities.
      d_cluster  projected distance (pc, at the cluster's parallax) to the nearest compact Hunt &
                 Reffert (2023) cluster centre (r50 < 3 pc), and the same in units of that r50
      d_peak     3D distance to the nearest local density peak: a star whose 8th-neighbour density is
                 in the top tenth of the sample and highest among its 16 nearest neighbours (the star
                 itself excluded)
    Within the primary strata (odds per sd; jointly with Lambda*) and leaving one group out, as in
    disc_inv_environment.py.

G3  Models without group terms (colour x G bins only, plus predictors) are fitted on three groups and
    used to predict the disc fraction of the fourth: overall, and by thirds of Lambda* within the
    group. Predictors: none; Lambda*; cold population; the group's literature age; all three.
    Observed fractions carry Wilson intervals.

Exploratory.
    python scripts/disc_inv_environment2.py   -> data/results_inv_environment2.json
"""
import json
import warnings

import numpy as np
from astropy.table import Table, join
from scipy.spatial import cKDTree

from carina_inference import logit_fit
from lodestar.paths import DATA, data

import disc_age_env as dae
import disc_checks as dc
import disc_density as dd
import disc_inv_environment as die
import disc_review as drv
import disc_validation as dv

warnings.filterwarnings("ignore")
NAMED = dc.NAMED


def log(*a):
    print(*a, flush=True)


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c], float), np.nan)


def g1_variables(o):
    allp = Table.read(data("disc_env_orion.ecsv"))["dr4_source_id", "X", "Y", "Z"]
    XA = np.column_stack([fl(allp, c) for c in "XYZ"])
    ids = np.asarray(allp["dr4_source_id"], np.int64)
    pos = {int(s): i for i, s in enumerate(ids)}
    oi = np.array([pos.get(int(s), -1) for s in np.asarray(o["dr4_source_id"], np.int64)])
    Xo = XA[oi]
    tree = cKDTree(XA)
    for r in (2.0, 4.0, 8.0):
        cnt = np.array([len(x) - 1 for x in tree.query_ball_point(Xo, r)])
        o[f"dens3d_{int(r)}"] = np.log10((cnt + 0.5) / (4 / 3 * np.pi * r ** 3))
    # local density peaks
    d8 = tree.query(XA, k=9)[0][:, 8]
    rho8 = 8 / (4 / 3 * np.pi * d8 ** 3)
    nb = tree.query(XA, k=17)[1][:, 1:]
    peak = (rho8 >= np.percentile(rho8, 90)) & (rho8 > rho8[nb].max(1))
    pk = np.flatnonzero(peak)
    tp = cKDTree(XA[pk])
    dd_, jj = tp.query(Xo, k=2)
    self_is_peak = pk[jj[:, 0]] == oi
    o["d_peak"] = np.log10(np.where(self_is_peak, dd_[:, 1], dd_[:, 0]) + 0.1)
    # compact Hunt & Reffert clusters
    c = Table.read(data("ref_hunt2023_orion_clusters.ecsv"))
    dist = 1000 / np.asarray(c["Plx"], float)
    r50 = np.radians(np.asarray(c["r50"], float)) * dist
    compact = r50 < 3.0
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    cc = SkyCoord(np.asarray(c["RA_ICRS"], float)[compact] * u.deg, np.asarray(c["DE_ICRS"], float)[compact] * u.deg)
    so = dv.sky(o)
    sep = np.array([so.separation(x).radian for x in cc])                 # (n_cluster, n_star)
    dpc = sep * dist[compact][:, None]
    j = np.argmin(dpc, 0)
    o["d_cluster"] = np.log10(dpc[j, np.arange(len(o))] + 0.1)
    o["d_cluster_r50"] = np.log10(dpc[j, np.arange(len(o))] / r50[compact][j] + 0.05)
    o["peak_self"] = self_is_peak.astype(float)
    return o, dict(n_peaks=int(peak.sum()), n_compact_clusters=int(compact.sum()),
                   compact_clusters=[str(x) for x in np.asarray(c["Name"]).astype(str)[compact]])


G1VARS = {"3D density within 2 pc": ("dens3d_2", "measured, smeared"), "3D density within 4 pc": ("dens3d_4", "measured, smeared"),
          "3D density within 8 pc": ("dens3d_8", "measured"), "distance to nearest density peak": ("d_peak", "measured"),
          "distance to nearest compact cluster": ("d_cluster", "measured"),
          "distance to nearest compact cluster (in r50)": ("d_cluster_r50", "measured")}


def g3_fractions(o):
    g = np.asarray(o["group"]).astype(str)
    y = np.asarray(o["disc"], int)
    t2 = o.copy()
    t2["group"] = "all"
    labs, keep = dc.quiet(dd.strata, t2, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    age = np.array([np.log10(dae.AGES[x]) for x in g])
    o["log_group_age"] = age
    models = {"bins only": [], "Lambda*": ["lam4"], "cold population": ["cold"], "group age": ["log_group_age"],
              "Lambda* + cold + group age": ["lam4", "cold", "log_group_age"]}
    lam = fl(o, "lam4")
    out = {}
    log("\n== G3 leave one group out: predicted against observed disc fractions (bins of colour and G, no group terms)")
    for gg in NAMED:
        te = keep & (g == gg)
        tr = keep & (g != gg)
        k_obs, n_obs = int(y[te].sum()), int(te.sum())
        lo, hi = drv.wilson(k_obs, n_obs)
        lw = lam - np.nanmean(lam[te])
        ter = np.digitize(lw, np.nanpercentile(lw[te], [33.3, 66.7]))
        obs_ter = [[int(y[te & (ter == i)].sum()), int((te & (ter == i)).sum())] for i in range(3)]
        r = {"observed": [k_obs, n_obs, k_obs / n_obs, lo, hi], "observed_by_lambda_third": obs_ter, "models": {}}
        for name, cols in models.items():
            S = np.unique(labs[tr])
            Z = np.column_stack([fl(o, c) for c in cols]) if cols else np.zeros((len(o), 0))
            X = np.column_stack([Z] + [(labs == L).astype(float) for L in S])
            b, _ = logit_fit(X[tr], y[tr].astype(float))
            seen = te & np.isin(labs, S)
            p = 1 / (1 + np.exp(-np.clip(X[seen] @ b, -30, 30)))
            pt = [float(p[ter[seen] == i].mean()) for i in range(3)]
            r["models"][name] = dict(predicted=float(p.mean()), predicted_by_lambda_third=pt, n=int(seen.sum()))
        out[gg] = r
        log(f"   {gg:14s} observed {k_obs}/{n_obs} = {k_obs / n_obs:.3f} [{lo:.3f}, {hi:.3f}]; by Lambda* third "
            + "/".join(f"{a / max(b, 1):.3f}" for a, b in obs_ter))
        for name, m in r["models"].items():
            log(f"      {name:28s} predicted {m['predicted']:.3f}; by third " + "/".join(f"{x:.3f}" for x in m["predicted_by_lambda_third"]))
    return out


def main():
    o = die.assemble()
    o, meta = g1_variables(o)
    log(f"G1: {meta['n_peaks']} density peaks; {meta['n_compact_clusters']} compact Hunt & Reffert clusters")
    die.VARS.clear()
    die.VARS.update(G1VARS)
    die.VARS["Lambda* (3D contrast)"] = ("lam4", "measured")
    out = {"g1_meta": meta, "g1_within_strata": die.within_strata(o)}
    lo = die.logo(o)
    out["g1_logo"] = {k: v for k, v in lo.items() if k in G1VARS or k.startswith("Lambda*")}
    out["g3"] = g3_fractions(o)
    (DATA / "results_inv_environment2.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
