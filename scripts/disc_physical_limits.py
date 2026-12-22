"""
Limits on an environmental dependence of disk occurrence in physical units (made after the tests).

The paper states its limits per standard deviation of the density contrast Lambda*, a scale that other studies do
not use. Here the same model as the tests (scripts/disc_unified_model.py: colour and brightness bins, the subgroup
age, random subgroup intercepts) is fitted with a physical quantity x in place of Lambda*, and its coefficient is
converted to an odds ratio per dex of x, with a 95% interval:

  x = n_abs     Gaia members per pc^3 within the 8th nearest member (3D; docs/disc_catalogue.md); a lower bound
                on the stellar density, but a constant incompleteness does not change a slope per dex
  x = g0_now    present FUV flux (G0), optically thin from the region's hot stars
  x = fuv_dose  FUV flux integrated along the star's track over its group's age (G0 Myr)

Samples: Sco-Cen (W1-W2 disks, the 3547 stars of the Sco-Cen test), Upper Scorpius (the census of Luhman & Esplin
2020, disks of every kind, the unified-model sample), Orion (W1-W2 disks, Kounkel's subgroups, the unified-model
sample). The lower end of each interval is the steepest decline of the odds of a disk per dex that the data allow.

    python scripts/disc_physical_limits.py   -> data/results_disc_physical_limits.json
"""
import json
import sys

import numpy as np
from astropy.table import Table

from lodestar.paths import DATA, data

sys.path.insert(0, str(DATA.parent / "scripts"))
import disc_unified_model as um  # noqa: E402
import scocen_discs as scd  # noqa: E402


def log(*a):
    print(*a, flush=True)


def ids(t):
    return np.asarray(t["dr4_source_id"]).astype(np.int64)


def column(keys, t, col):
    m = dict(zip(ids(t).tolist(), np.asarray(t[col], float).tolist()))
    return np.array([m.get(int(k), np.nan) for k in keys])


def fit_x(t, x, name, label):
    ok = np.isfinite(x) & (x > 0)
    t = t[ok].copy()
    lx = np.log10(x[ok])
    t["lam"] = lx
    ds = um.DataSet(t, name)
    r = um.full_fit(ds, "B")
    b, e, sd = r["beta_per_sd"]["lam"], r["beta_se"]["lam"], float(np.std(lx))
    per_dex = [float(np.exp(b / sd)), float(np.exp((b - 1.96 * e) / sd)), float(np.exp((b + 1.96 * e) / sd))]
    out = dict(n=int(len(t)), n_disk=int(np.sum(t["disc"])), n_groups=int(len(ds.groups)),
               log_x_p5_p50_p95=[float(v) for v in np.percentile(lx, [5, 50, 95])], sd_log_x=sd,
               odds_per_sd=r["odds"]["lam"], odds_per_dex=per_dex,
               max_drop_per_dex=float(1 - per_dex[1]))
    log(f"{name:10s} {label:9s} n={out['n']:5d} ({out['n_disk']} disks)  log x 5-95% "
        f"{out['log_x_p5_p50_p95'][0]:+.2f}..{out['log_x_p5_p50_p95'][2]:+.2f}  per dex {per_dex[0]:.2f} "
        f"[{per_dex[1]:.2f}, {per_dex[2]:.2f}]")
    return out


def main():
    cat = Table.read(data("catalogue_disc_stars.ecsv"))
    out = {}
    # Sco-Cen, W1-W2
    s = scd.load()
    s["log_age_group"] = np.asarray(s["log_age_AgeB-BpRp"], float)
    k = ids(s)
    out["Sco-Cen"] = {"n_abs": fit_x(s, column(k, cat, "n_abs"), "Sco-Cen", "n_abs")}
    # Upper Sco and Orion (Kounkel's subgroups): the unified-model samples
    U = Table.read(data(um.INPUTS))
    for name in ("Upper Sco", "Orion-K"):
        t = U[np.asarray(U["set"]).astype(str) == name]
        k = ids(t)
        res = {"n_abs": fit_x(t, column(k, cat, "n_abs"), name, "n_abs"),
               "g0_now": fit_x(t, column(k, cat, "g0_now"), name, "g0_now"),
               "fuv_dose": fit_x(t, column(k, cat, "fuv_dose"), name, "fuv_dose")}
        out[name] = res
    (DATA / "results_disc_physical_limits.json").write_text(json.dumps(out, indent=1))
    log("wrote data/results_disc_physical_limits.json")


if __name__ == "__main__":
    main()
