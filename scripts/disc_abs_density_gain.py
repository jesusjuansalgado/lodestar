"""
Does the absolute density improve the predictions for Sco-Cen subgroups left out of the fit? (made after the tests)

The paper's physical-unit limits (disc_physical_limits.py) fit the Sco-Cen model with the absolute density in place
of Lambda* to all subgroups and find more disks at higher density (1.45 per dex). That coefficient is fitted to the
stars it describes. Here the same quantity is judged as Lambda* was in test S3 of scocen_discs.py: each subgroup in
turn is left out, models A (age) and B (age + the quantity) are fitted to the others, and the summed log-likelihood
of the left-out stars is compared (B against A), with the subgroup bootstrap of disc_unified_model.compare.

Sample: the Sco-Cen test stars (scocen_discs.load, literature ages AgeB-BpRp), restricted to stars with a finite,
positive absolute density in data/catalogue_disc_stars.ecsv. Quantities: log10 n_abs (Gaia members per pc^3 within
the 8th nearest member) and, on the same stars, Lambda* (to reproduce S3).

    python scripts/disc_abs_density_gain.py   -> data/results_disc_abs_density_gain.json
"""
import json
import sys
from multiprocessing import Pool

import numpy as np
from astropy.table import Table

from lodestar.paths import DATA, data

sys.path.insert(0, str(DATA.parent / "scripts"))
import disc_unified_model as um  # noqa: E402
import scocen_discs as scd  # noqa: E402


def log(*a):
    print(*a, flush=True)


def _one(args):
    ds, j = args
    tr, te = ds.gid != j, ds.gid == j
    return j, um.heldout(ds, "A", tr, te), um.heldout(ds, "B", tr, te)


def gain(t, x, name, pool, rng):
    t = t.copy()
    t["lam"] = x
    ds = um.DataSet(t, "Sco-Cen")
    L = {"A": np.zeros(ds.n), "B": np.zeros(ds.n)}
    for j, a, b in pool.map(_one, [(ds, j) for j in range(len(ds.groups))]):
        L["A"][ds.gid == j] = a[ds.gid == j] if len(a) == ds.n else a
        L["B"][ds.gid == j] = b[ds.gid == j] if len(b) == ds.n else b
    c = um.compare(L, "A", "B", ds, rng)
    fit = um.full_fit(ds, "B")
    sd = float(np.std(x))
    b, e = fit["beta_per_sd"]["lam"], fit["beta_se"]["lam"]
    c["odds_per_sd_full_fit"] = fit["odds"]["lam"]
    c["odds_per_unit_full_fit"] = [float(np.exp(b / sd)), float(np.exp((b - 1.96 * e) / sd)), float(np.exp((b + 1.96 * e) / sd))]
    log(f"{name:8s} B vs A for left-out subgroups: {c['delta']:+.2f} +- {c['se']:.2f}, bootstrap "
        f"[{c['boot_ci'][0]:+.1f}, {c['boot_ci'][1]:+.1f}], better in {c['groups_better']} of {c['n_groups']}; "
        f"full fit {c['odds_per_unit_full_fit'][0]:.2f} [{c['odds_per_unit_full_fit'][1]:.2f}, {c['odds_per_unit_full_fit'][2]:.2f}] per unit")
    return c


def main():
    rng = np.random.default_rng(83)
    s = scd.load()
    s["log_age_group"] = np.asarray(s["log_age_AgeB-BpRp"], float)
    cat = Table.read(data("catalogue_disc_stars.ecsv"))
    m = dict(zip(np.asarray(cat["dr4_source_id"]).astype(np.int64).tolist(), np.asarray(cat["n_abs"], float).tolist()))
    n_abs = np.array([m.get(int(k), np.nan) for k in np.asarray(s["dr4_source_id"]).astype(np.int64)])
    ok = np.isfinite(n_abs) & (n_abs > 0)
    s = s[ok]
    out = {"n": int(len(s)), "n_disk": int(np.sum(s["disc"])), "n_dropped_no_density": int((~ok).sum())}
    log(f"Sco-Cen: {out['n']} stars ({out['n_disk']} disks); {out['n_dropped_no_density']} without an absolute density")
    with Pool(4) as pool:
        out["n_abs_per_dex"] = gain(s, np.log10(n_abs[ok]), "n_abs", pool, rng)
        out["lambda_same_stars"] = gain(s, np.asarray(s["lam"], float), "Lambda*", pool, rng)
    (DATA / "results_disc_abs_density_gain.json").write_text(json.dumps(out, indent=1, default=float))
    log("wrote data/results_disc_abs_density_gain.json")


if __name__ == "__main__":
    main()
