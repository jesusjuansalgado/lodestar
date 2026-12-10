"""
The density-disc correlation across the four regions, against what the subgroup ages alone predict.
Made after the tests (a synthesis); the Taurus and Sco-Cen predictions are the ones fixed in advance.

For each region: the odds of a disc per sd of Lambda* with colour (and, for WISE censuses, G) strata only, so
that subgroup differences are kept; and the odds that age alone would produce, exp(slope x beta_age), where slope is
the change of the subgroup's log10 age per sd of Lambda* (star level) and beta_age is Orion's age coefficient per
dex (unified model, Kounkel subgroups).
  Orion      Kounkel members among the isolated test stars (data set Orion-K of disc_unified_model), WISE strong
             discs, colour x G strata; slope on the same stars (Kounkel's ages). Not independent of beta_age.
  Upper Sco  Luhman & Esplin (2020) census (data set Upper Sco of disc_unified_model), colour strata; slope on the
             same stars (Ratzenboeck et al. 2023b ages).
  Taurus     T1 of taurus_discs.py and its prediction, fixed in advance.
  Sco-Cen    S6 of scocen_discs.py and its prediction, fixed in advance.
Strata: the model's colour and G bins (unified inputs), informative strata only.
Intervals: 1-degree sky blocks (Orion, Upper Sco; 2000 resamples), as in the tests for Taurus and Sco-Cen.
Also the disc fraction in quintiles of Lambda* (no strata), relative to the region's mean, for the paper's Orion
test sample, the Sco-Cen sample and the Taurus T1 sample.

    python scripts/disc_synthesis.py   -> data/results_disc_synthesis.json
"""
import json

import numpy as np
from astropy.table import Table

from lodestar.paths import DATA, data

import disc_fuv as df
import disc_unified_model as um
import scocen_discs as scd
import taurus_discs as td

N_BOOT = 2000


def load(name):
    return json.loads((DATA / name).read_text())


def region(t, rng):
    """Odds per sd of Lambda* with colour x G-bin strata only (the model's bins), informative strata kept."""
    lab = np.char.add(np.asarray(t["cbin"]).astype(str), np.char.add("|", np.asarray(t["gbin"]).astype(str)))
    lam, y = np.asarray(t["lam"], float), np.asarray(t["disc"], int)
    keep = df.informative(lab, y, np.isfinite(lam))
    r = td.odds_sd(y, lam, lab, keep, np.asarray(t["block"]).astype(str), rng, N_BOOT)
    z = (lam - lam.mean()) / lam.std()
    slope = float(np.polyfit(z, np.asarray(t["log_age_group"], float), 1)[0])
    return r, slope


def quintiles(lam, y):
    q = np.quantile(lam, np.linspace(0, 1, 6))
    b = np.clip(np.searchsorted(q, lam, side="right") - 1, 0, 4)
    base = y.mean()
    out = []
    for i in range(5):
        m = b == i
        k, n = int(y[m].sum()), int(m.sum())
        p = k / n
        z = 1.96
        c = (p + z * z / (2 * n)) / (1 + z * z / n)
        h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        out.append(dict(q=i + 1, n=n, k=k, frac=p, rel=p / base, rel_lo=(c - h) / base, rel_hi=(c + h) / base))
    return dict(base=float(base), n=int(len(y)), bins=out)


def main():
    rng = np.random.default_rng(71)
    beta = td.orion_beta_age()
    T = Table.read(data(um.INPUTS))
    out = {"beta_age_orion_per_dex": beta, "regions": {}}
    for name, set_ in (("Orion", "Orion-K"), ("Upper Sco", "Upper Sco")):
        t = T[np.asarray(T["set"]).astype(str) == set_]
        tt = t
        r, slope = region(tt, rng)
        out["regions"][name] = dict(odds=r["odds"], ci_block=r["ci_block"], n=r["n"], n_disc=r["n_disc"],
                                    slope_logage_per_sd=slope, predicted=float(np.exp(slope * beta)), fixed_in_advance=False)
    TA, TI = load("results_taurus.json"), load("results_taurus_inputs.json")
    out["regions"]["Taurus"] = dict(odds=TA["T1"]["odds"], ci_block=TA["T1"]["ci_block"], n=TA["T1"]["n"], n_disc=TA["T1"]["n_disc"],
                                    slope_logage_per_sd=TI["slope_logage_per_sd"], predicted=TI["predicted_odds_per_sd"],
                                    fixed_in_advance=True)
    SC = load("results_scocen_discs.json")
    out["regions"]["Sco-Cen"] = dict(odds=SC["S6"]["odds"], ci_block=SC["S6"]["ci_block"], n=SC["S6"]["n"], n_disc=SC["S6"]["n_disc"],
                                     slope_logage_per_sd=SC["inputs"]["slope_logage_per_sd"],
                                     predicted=SC["inputs"]["predicted_odds_per_sd"], fixed_in_advance=True)
    # disc fraction in quintiles of Lambda*
    o = Table.read(data("disc_orion_test_stars.ecsv"))
    s = scd.load()
    ta = td.load()
    lab, keep = td.strata(ta, by_group=False)
    out["quintiles"] = {
        "Orion": quintiles(np.asarray(o["lam4"], float), np.asarray(o["disc"], int)),
        "Sco-Cen": quintiles(np.asarray(s["lam"], float), np.asarray(s["disc"], int)),
        "Taurus": quintiles(np.asarray(ta["lam"], float)[keep], np.asarray(ta["disc"], int)[keep])}
    for k, v in out["regions"].items():
        print(f"{k:10s} observed {v['odds']:.2f} [{v['ci_block'][0]:.2f}, {v['ci_block'][1]:.2f}] ({v['n']} stars, {v['n_disc']} discs); "
              f"age slope {v['slope_logage_per_sd']:+.3f} dex/sd -> predicted {v['predicted']:.2f}"
              f"{' (fixed in advance)' if v['fixed_in_advance'] else ''}")
    for k, v in out["quintiles"].items():
        print(f"{k:10s} disc fraction by Lambda* quintile, relative to the mean {v['base']:.3f}: "
              + ", ".join(f"{b['rel']:.2f}" for b in v["bins"]))
    (DATA / "results_disc_synthesis.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
