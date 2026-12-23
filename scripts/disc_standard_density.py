"""
The opposite density trends with standard density measures in place of Lambda* (made after the tests).

For the four samples of the region-wide comparison (disc_synthesis.py: Orion, Kounkel members; Upper Sco, the
census of Luhman & Esplin 2020; Taurus, the T1 sample; Sco-Cen, the S6 sample), the odds of a disk per standard
deviation of:
  sigma10  log10 of the projected surface density of members within the distance to the 10th nearest member on the
           sky (the estimator of Casertano & Hut 1985 in two dimensions, as in Gutermuth et al. 2009), from all the
           members of the region in data/catalogue_disc_stars.ecsv
  n_abs    log10 of the 3D density of Gaia members within the 8th nearest member (data/catalogue_disc_stars.ecsv)
  lam      Lambda*, as in the paper, for comparison
with the same strata and sky-cell bootstrap as the paper.

    python scripts/disc_standard_density.py   -> data/results_disc_standard_density.json
"""
import json
import sys

import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree

from lodestar.paths import DATA, data

sys.path.insert(0, str(DATA.parent / "scripts"))
import disc_synthesis as dsy  # noqa: E402
import disc_unified_model as um  # noqa: E402
import scocen_discs as scd  # noqa: E402
import taurus_discs as td  # noqa: E402

N_BOOT = 2000


def log(*a):
    print(*a, flush=True)


def sigma10(cat, region):
    m = np.asarray(cat["region"]).astype(str) == region
    X, Y, Z = (np.asarray(cat[c], float)[m] for c in "XYZ")
    ok = np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z)
    l = np.arctan2(Y[ok], X[ok])
    b = np.arcsin(Z[ok] / np.sqrt(X[ok] ** 2 + Y[ok] ** 2 + Z[ok] ** 2))
    v = np.column_stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)])     # unit vectors
    d, _ = cKDTree(v).query(v, k=11)
    theta = 2 * np.arcsin(np.clip(d[:, 10] / 2, 0, 1))                                    # radians
    s = 10 / (np.pi * theta ** 2)
    ids = np.asarray(cat["dr4_source_id"]).astype(np.int64)[m][ok]
    return dict(zip(ids.tolist(), np.log10(s).tolist()))


def col(t, mp):
    return np.array([mp.get(int(s), np.nan) for s in np.asarray(t["dr4_source_id"]).astype(np.int64)])


def main():
    rng = np.random.default_rng(91)
    cat = Table.read(data("catalogue_disc_stars.ecsv"))
    nabs = dict(zip(np.asarray(cat["dr4_source_id"]).astype(np.int64).tolist(), np.log10(np.asarray(cat["n_abs"], float)).tolist()))
    sig = {r: sigma10(cat, r) for r in ("Orion", "Sco-Cen", "Taurus")}
    T = Table.read(data(um.INPUTS))
    out = {}
    for name, set_, reg in (("Orion", "Orion-K", "Orion"), ("Upper Sco", "Upper Sco", "Sco-Cen")):
        t = T[np.asarray(T["set"]).astype(str) == set_]
        res = {}
        for q, mp in (("lam", None), ("sigma10", sig[reg]), ("n_abs", nabs)):
            tt = t.copy()
            if mp is not None:
                tt["lam"] = col(tt, mp)
                tt = tt[np.isfinite(np.asarray(tt["lam"], float))]
            r, _ = dsy.region(tt, rng)
            res[q] = dict(odds=r["odds"], ci=r["ci_block"], n=r["n"])
        out[name] = res
    # Taurus T1 and Sco-Cen S6 samples
    ta = td.load()
    res = {}
    for q, mp in (("lam", None), ("sigma10", sig["Taurus"]), ("n_abs", nabs)):
        tt = ta.copy()
        if mp is not None:
            tt["lam"] = col(tt, mp)
            tt = tt[np.isfinite(np.asarray(tt["lam"], float))]
        r = td.t1(tt, rng, n_boot=N_BOOT)
        res[q] = dict(odds=r["odds"], ci=r["ci_block"], n=r["n"])
    out["Taurus"] = res
    s = scd.load()
    res = {}
    for q, mp in (("lam", None), ("sigma10", sig["Sco-Cen"]), ("n_abs", nabs)):
        tt = s.copy()
        if mp is not None:
            tt["lam"] = col(tt, mp)
            tt = tt[np.isfinite(np.asarray(tt["lam"], float))]
        r = scd.fixed_odds(tt, False, rng, N_BOOT)
        res[q] = dict(odds=r["odds"], ci=r["ci_block"], n=r["n"])
    out["Sco-Cen"] = res
    for reg, res in out.items():
        log(f"{reg:9s} " + "; ".join(f"{q} {v['odds']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]" for q, v in res.items()))
    (DATA / "results_disc_standard_density.json").write_text(json.dumps(out, indent=1))
    log("wrote data/results_disc_standard_density.json")


if __name__ == "__main__":
    main()
