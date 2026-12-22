"""
Physical upper limits from the density nulls (made after the tests, from the injection-recovery results).

Question: how many disks could a process that removes disks increasingly with the local density contrast have
removed in Sco-Cen and Upper Scorpius without our tests detecting it?

Removal model: relative to the disks a star would have without the process, the odds of keeping a disk are
multiplied by R^(z - z_ref), with z the standardised Lambda* of the data set and z_ref its 5th percentile, so that
the sparsest stars lose none. R is the odds ratio per standard deviation that the density test detects with 90%
probability in the injection-recovery simulations:
  Sco-Cen   W1-W2 inner disks, 29 subgroups, S3 (left-out subgroups): results_disc_power_scocen.json
  Upper Sco all disks of Luhman & Esplin (2020), the primary density test U1: results_disc_power.json
The disks without the process follow from model A's full fit (eta) by removing the factor:
  p0 = expit(eta - ln R (z - z_ref));  fraction removed = 1 - sum(expit(eta)) / sum(p0).
Reported for R at the 90% limit and at 0.7, 0.8, 0.9, overall and in the densest tenth of the stars; also with
z_ref = min(z). This is a limit on detection (90% power), not a confidence bound.

Absolute densities: 3D number density of Gaia members from the distance to the 8th nearest member,
n = 7 / (4/3 pi r8^3), for the sample stars (a lower bound: faint and missing members are not counted).

    python scripts/disc_removal_limit.py   -> data/results_disc_removal_limit.json
"""
import json

import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree
from scipy.special import expit

from lodestar.paths import DATA, data

import disc_unified_model as um
import scocen_discs as scd

K_ABS = 8


def load(name):
    return json.loads((DATA / name).read_text())


def removal(ds, R_list):
    X, pX = ds.design("A")
    f = um.fit(ds.y, X, pX, ds.Z)
    eta = np.hstack([X, ds.Z]) @ f["th"]
    p = expit(eta)
    z = ds.z["lam"]
    top = z >= np.percentile(z, 90)
    out = dict(n=int(ds.n), n_disc=int(ds.y.sum()), sd_lambda=float(ds.sd["lam"]), rows={})
    for R in R_list:
        r = {}
        for ref_name, zr in (("p5", np.percentile(z, 5)), ("min", z.min())):
            p0 = expit(eta - np.log(R) * (z - zr))
            r[ref_name] = dict(removed=float(1 - p.sum() / p0.sum()),
                               removed_densest_tenth=float(1 - p[top].sum() / p0[top].sum()),
                               disks_without=float(p0.sum()), disks_with=float(p.sum()))
        r["per_unit_lambda"] = float(R ** (1 / ds.sd["lam"]))
        out["rows"][f"{R:.2f}"] = r
    return out


def abs_density(ids, env):
    XYZ = np.column_stack([np.asarray(env[c], float) for c in "XYZ"])
    d, _ = cKDTree(XYZ).query(XYZ, k=K_ABS + 1)
    n = (K_ABS - 1) / (4 / 3 * np.pi * d[:, K_ABS] ** 3)
    pos = {int(s): v for s, v in zip(np.asarray(env["dr4_source_id"]), n)}
    v = np.array([pos[int(s)] for s in ids if int(s) in pos])
    return dict(n=int(len(v)), p5=float(np.percentile(v, 5)), median=float(np.median(v)),
                p95=float(np.percentile(v, 95)), max=float(v.max()))


def main():
    env = Table.read(data("disc_env_scocen.ecsv"))
    S = load("results_disc_power_scocen.json")
    P = load("results_disc_power.json")
    out = {}
    t = scd.load()
    ds = um.DataSet(t, "Sco-Cen")
    r90 = S["S3_power90"]
    out["Sco-Cen"] = dict(R90=r90, test="S3, left-out subgroups", **removal(ds, (r90, 0.7, 0.8, 0.9)),
                          abs_density=abs_density(np.asarray(t["dr4_source_id"]), env))
    U = um.load_sets()["Upper Sco"]
    tu = Table.read(data(um.INPUTS)) if hasattr(um, "INPUTS") else Table.read(data("unified_inputs.ecsv"))
    tu = tu[np.asarray(tu["set"]).astype(str) == "Upper Sco"]
    r90u = P["U1"]["odds_90_below"]
    out["Upper Sco"] = dict(R90=r90u, test="U1, primary density test", **removal(U, (r90u, 0.7, 0.8, 0.9)),
                            abs_density=abs_density(np.asarray(tu["dr4_source_id"]), env))
    (DATA / "results_disc_removal_limit.json").write_text(json.dumps(out, indent=1))
    for reg, o in out.items():
        a = o["abs_density"]
        print(f"== {reg}: {o['n']} stars, {o['n_disc']} disks; sd(Lambda*) {o['sd_lambda']:.2f}; 90% limit R = {o['R90']:.2f}"
              f" per sd ({o['test']}); Gaia-member density (8th neighbour) {a['p5']:.2f}-{a['p95']:.2f} pc^-3, "
              f"median {a['median']:.2f}, max {a['max']:.1f}")
        for R, r in o["rows"].items():
            print(f"   R={R} per sd ({r['per_unit_lambda']:.2f} per unit): removed {100 * r['p5']['removed']:.1f}% "
                  f"(densest tenth {100 * r['p5']['removed_densest_tenth']:.1f}%); with z_ref=min "
                  f"{100 * r['min']['removed']:.1f}%")


if __name__ == "__main__":
    main()
