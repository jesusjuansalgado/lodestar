"""
Young-star discs against local density: step 12, review of the primary tests.

Three weaknesses of the primary tests (disc_density.py, disc_robustness.py)
are addressed here, and the data for the paper's second figure are prepared.

  clustering  Discs and density are both clustered on the sky, so stars are
              not independent and the permutation test and the logistic
              intervals are too narrow. The odds ratio is bootstrapped over
              sky blocks (1 and 2 deg in l, b): blocks are resampled with
              replacement and the stratified logistic model refitted (1000
              resamples), as the LODESTAR paper does for its line-of-sight
              diagnostic.
  disc type   Upper Sco counts full, transitional and evolved discs; the Orion
              WISE flag sees strong discs only. Upper Sco is retested with full
              discs only.
  noise in    Lambda* comes from one realisation of each star's parallax; its
  Lambda*     noise attenuates the odds ratio towards 1. The tests are rerun
              with the median Lambda* over 30 parallax resamplings
              (lodestar_resampled).
  figure      For each primary sample: stars binned in Lambda* relative to the
              mean of their stratum, with the observed disc fraction (Wilson
              interval), the fraction expected with no density effect (the
              stratum disc fractions), and the stratified model's prediction.

    python scripts/disc_review.py   -> data/results_disc_review.json
"""
import json
import warnings

import numpy as np
from astropy.table import Table, join

from lodestar import lodestar_resampled
from lodestar.paths import DATA, data

import disc_density as dd
import disc_robustness as dr
import disc_validation as dv
import dr4_compare as dc
from carina_inference import logit_fit

warnings.filterwarnings("ignore")
N_BOOT = 1000
N_DRAWS = 30
FULL = ["full", "full?", "full or class I"]


def log(*a):
    print(*a, flush=True)


def lb(s):
    X, Y, Z = (np.asarray(s[c], float) for c in "XYZ")
    return (np.degrees(np.arctan2(Y, X)) % 360,
            np.degrees(np.arcsin(Z / np.sqrt(X ** 2 + Y ** 2 + Z ** 2))))


def fit(lam, y, lab):
    """Lambda* coefficient of the logistic model with a fixed effect per stratum, and the fitted p."""
    S = np.unique(lab)
    X = np.column_stack([lam] + [(lab == L).astype(float) for L in S])
    b, _ = logit_fit(X, y.astype(float))
    return b[0], 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))


def block_bootstrap(s, lab, keep, size, rng, col="lam4"):
    s, lab = s[keep], lab[keep]
    lam, y = np.asarray(s[col], float), np.asarray(s["disc"], int)
    l, b = lb(s)
    blk = np.char.add(np.floor(l / size).astype(int).astype(str), np.char.add(":", np.floor(b / size).astype(int).astype(str)))
    ub = np.unique(blk)
    members = {u: np.flatnonzero(blk == u) for u in ub}
    out = []
    for _ in range(N_BOOT):
        idx = np.concatenate([members[u] for u in rng.choice(ub, len(ub), replace=True)])
        if y[idx].sum() < 5:
            continue
        out.append(fit(lam[idx], y[idx], lab[idx])[0])
    out = np.exp(np.array(out))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return dict(block_deg=size, n_blocks=int(len(ub)), n_boot=int(len(out)), ci95=[float(lo), float(hi)],
                frac_above_1=float(np.mean(out >= 1)))


def resampled_lambda():
    """Median Lambda* over parallax resamplings, keyed by DR4 source_id, for both regions."""
    out = {}
    S = dc.load_scocen()
    XYZ, plx, eplx = S["XYZ4"], S["plx4"], S["eplx4"]
    unit = XYZ / np.linalg.norm(XYZ, axis=1)[:, None]
    mc = lodestar_resampled(lambda g: unit * (1000 / np.clip(plx + g.normal(0, eplx), 0.5, None))[:, None],
                            n_draws=N_DRAWS, k=dc.K, k_bg=dc.KBG["Sco-Cen"], q=0.01, qref=dc.QREF, seed=5)
    out["scocen"] = Table({"dr4_source_id": np.asarray(S["t"]["dr4_source_id"], np.int64), "lam_med": mc["Lambda_med"]})
    t, ok3, ok4 = dc.load_orion()
    both = ok3 & ok4 & ~t.meta["moved"]
    f = lambda c: np.asarray(t[f"{c}_4"], float)[both]
    unit = dc.unit_vec(np.radians(f("l")), np.radians(f("b")))
    plx, eplx = f("parallax"), f("parallax_error")
    mc = lodestar_resampled(lambda g: unit * (1000 / np.clip(plx + g.normal(0, eplx), 0.5, None))[:, None],
                            n_draws=N_DRAWS, k=dc.K, k_bg=dc.KBG["Orion"], q=0.01, qref=dc.QREF, seed=5)
    out["orion"] = Table({"dr4_source_id": np.asarray(t["dr4_source_id"], np.int64)[both], "lam_med": mc["Lambda_med"]})
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def figure_data(s, lab, keep, nbin=5):
    s, lab = s[keep], lab[keep]
    lam, y = np.asarray(s["lam4"], float), np.asarray(s["disc"], int)
    centred, expected = np.zeros(len(s)), np.zeros(len(s))
    for L in np.unique(lab):
        m = lab == L
        centred[m] = lam[m] - lam[m].mean()
        expected[m] = y[m].mean()
    _, pred = fit(lam, y, lab)
    edges = np.percentile(centred, np.linspace(0, 100, nbin + 1))
    edges[-1] += 1e-9
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (centred >= lo) & (centred < hi)
        a, b = wilson(int(y[k].sum()), int(k.sum()))
        rows.append(dict(x=float(np.median(centred[k])), n=int(k.sum()), discs=int(y[k].sum()),
                         frac=float(y[k].mean()), lo=float(a), hi=float(b),
                         expected=float(expected[k].mean()), model=float(pred[k].mean())))
    return rows


def main():
    rng = np.random.default_rng(2027)
    out = {}
    lm = resampled_lambda()

    us = dd.sample()
    lab_us, keep_us = dd.strata(us)
    S = dr.with_neighbours("orion")
    ori = S[np.asarray(S["n_nb"]) == 0]
    lab_o, keep_o = dd.strata(ori, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)

    log("== sky-block bootstrap of the primary odds ratios")
    out["block"] = {}
    for name, s, lab, keep in (("upper_sco", us, lab_us, keep_us), ("orion", ori, lab_o, keep_o)):
        out["block"][name] = {}
        for size in (1.0, 2.0):
            r = block_bootstrap(s, lab, keep, size, rng)
            out["block"][name][str(size)] = r
            log(f"   {name:9s} {size:.0f}-deg blocks ({r['n_blocks']}): 95% interval [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]"
                f"  (fraction of resamples with odds >= 1: {r['frac_above_1']:.3f})")

    log("\n== Upper Sco with full discs only (like the Orion strong-disc flag)")
    sc = Table.read(data("disc_env_scocen.ecsv"))
    lu = dv.ref("J/AJ/160/44/table5", "luhman2020_disks")
    dt = dv.st(lu, "DiskType")
    idx = dv.match(sc, lu["RAJ2000"], lu["DEJ2000"])
    pos, neg = np.isin(dt, FULL), np.isin(dt, list(dv.NODISC))
    k = (idx >= 0) & (pos | neg)
    full = sc[idx[k]]
    full["disc"] = pos[k].astype(int)
    out["upper_sco_full"] = dd.test("Upper Sco, full discs vs none, group x colour", full, *dd.strata(full))

    log("\n== median Lambda* over parallax resamplings")
    us2 = join(us, lm["scocen"], keys="dr4_source_id")
    us2["lam4"] = us2["lam_med"]
    out["upper_sco_lam_med"] = dd.test("Upper Sco, resampled Lambda*", us2, *dd.strata(us2))
    o2 = join(ori, lm["orion"], keys="dr4_source_id")
    o2["lam4"] = o2["lam_med"]
    out["orion_lam_med"] = dd.test("Orion, resampled Lambda*", o2, *dd.strata(o2, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS))
    rho = np.corrcoef(np.asarray(o2["lam_med"], float), np.asarray(join(ori, lm["orion"], keys="dr4_source_id")["lam4"], float))[0, 1]
    out["orion_lam_med"]["corr_single_vs_median"] = float(rho)

    out["figure"] = {"upper_sco": figure_data(us, lab_us, keep_us), "orion": figure_data(ori, lab_o, keep_o)}
    (DATA / "results_disc_review.json").write_text(json.dumps(out, indent=2))
    log(f"\nwrote {DATA / 'results_disc_review.json'}")


if __name__ == "__main__":
    main()
