"""
Young-star discs against local density: step 3, the Upper Sco test.

Truth: the infrared-excess disc classes of Luhman & Esplin (2020; see
disc_validation.py) -- disc (full / transitional / evolved) against no disc
(class III) -- matched to the Sco-Cen sample, which carries each star's DR4
local contrast Lambda* (disc_environment.py).

Disc fractions depend on age and on stellar mass, and both vary with
position, so density is tested at fixed group and fixed colour:

  strata   SigMA group x BP-RP bin (a mass proxy); strata with fewer than
           10 stars, or with only discs or only none, carry no information
           and are dropped
  test     the mean Lambda* of disc-bearing stars minus that of discless
           stars, averaged over strata (weights = stratum size), against
           the same quantity with Lambda* permuted within each stratum
           (10 000 permutations) -- a test that assumes no model
  size     logistic regression of disc on Lambda* with a fixed effect per
           stratum (conditional on the strata): the odds ratio per unit of
           Lambda*, i.e. per factor 2 in local density
  also     disc fraction for detected (significant overdensity) against
           undetected stars, by stratum, combined Mantel-Haenszel

    python scripts/disc_density.py           -> data/results_disc_density.json
"""
import json
import warnings

import numpy as np
from astropy.table import Table

from lodestar.paths import DATA, data

import disc_validation as dv
from carina_inference import logit_fit

warnings.filterwarnings("ignore")
N_PERM = 10_000
COLOUR_BINS = (-1, 1.0, 1.5, 2.0, 2.5, 3.0, 10)


def log(*a):
    print(*a, flush=True)


def sample():
    sc = Table.read(data("disc_env_scocen.ecsv"))
    lu = dv.ref("J/AJ/160/44/table5", "luhman2020_disks")
    dt = dv.st(lu, "DiskType")
    idx = dv.match(sc, lu["RAJ2000"], lu["DEJ2000"])
    pos, neg = np.isin(dt, list(dv.DISC)), np.isin(dt, list(dv.NODISC))
    k = (idx >= 0) & (pos | neg)
    s = sc[idx[k]]
    s["disc"] = pos[k].astype(int)
    s["disc_type"] = dt[k]
    return s


def strata(s):
    col = np.asarray(s["bp_rp"], float)
    cb = np.digitize(col, COLOUR_BINS)
    g = np.asarray(s["group"]).astype(str)
    lab = np.array([f"{a}|{b}" for a, b in zip(g, cb)])
    keep = np.zeros(len(s), bool)
    for L in np.unique(lab):
        m = lab == L
        if m.sum() >= 10 and 0 < s["disc"][m].sum() < m.sum():
            keep |= m
    return lab, keep & np.isfinite(col)


def stat(lam, disc, lab):
    """Stratum-size-weighted mean of (mean Lambda | disc) - (mean Lambda | no disc)."""
    tot, w = 0.0, 0
    for L in np.unique(lab):
        m = lab == L
        d = disc[m] == 1
        tot += m.sum() * (lam[m][d].mean() - lam[m][~d].mean())
        w += m.sum()
    return tot / w


def permute(lam, lab, rng):
    out = lam.copy()
    for L in np.unique(lab):
        i = np.flatnonzero(lab == L)
        out[i] = lam[rng.permutation(i)]
    return out


def mantel_haenszel(det, disc, lab):
    num = den = 0.0
    for L in np.unique(lab):
        m = lab == L
        a = np.sum(det[m] & (disc[m] == 1)); b = np.sum(det[m] & (disc[m] == 0))
        c = np.sum(~det[m] & (disc[m] == 1)); d = np.sum(~det[m] & (disc[m] == 0))
        n = m.sum()
        num += a * d / n; den += b * c / n
    return num / den if den else np.nan


def main():
    s = sample()
    lab, keep = strata(s)
    log(f"Upper Sco ground truth matched to Sco-Cen: {len(s)} stars "
        f"({int(s['disc'].sum())} with discs); in informative strata: {keep.sum()} "
        f"({int(s['disc'][keep].sum())} with discs), {len(np.unique(lab[keep]))} strata")
    s, lab = s[keep], lab[keep]
    lam = np.asarray(s["lam4"], float)
    disc = np.asarray(s["disc"], int)
    det = np.asarray(s["det4"], bool)

    obs = stat(lam, disc, lab)
    rng = np.random.default_rng(2026)
    null = np.array([stat(permute(lam, lab, rng), disc, lab) for _ in range(N_PERM)])
    p = (1 + np.sum(np.abs(null) >= abs(obs))) / (1 + N_PERM)
    log(f"\nLambda* of disc-bearing minus discless stars, within strata: {obs:+.3f} "
        f"(permutation null {null.mean():+.3f} +- {null.std():.3f}; two-sided p = {p:.4f})")

    X = np.column_stack([lam] + [(lab == L).astype(float) for L in np.unique(lab)])
    coef, _ = logit_fit(X, disc.astype(float))
    pr = 1 / (1 + np.exp(-np.clip(X @ coef, -30, 30)))
    cov = np.linalg.inv(X.T @ (X * (pr * (1 - pr))[:, None]) + 1e-6 * np.eye(X.shape[1]))
    b, se = coef[0], float(np.sqrt(cov[0, 0]))
    log(f"logistic, stratum fixed effects: odds ratio per unit Lambda* (x2 density) "
        f"{np.exp(b):.2f} [{np.exp(b - 1.96 * se):.2f}, {np.exp(b + 1.96 * se):.2f}]")

    mh = mantel_haenszel(det, disc, lab)
    fd, fu = disc[det].mean(), disc[~det].mean()
    log(f"disc fraction, detected {fd:.3f} (n={det.sum()}) vs undetected {fu:.3f} (n={(~det).sum()});"
        f" Mantel-Haenszel odds ratio within strata {mh:.2f}")

    log("\nby group (disc fraction: in overdensity / outside; mean Lambda* disc / none):")
    g = np.array([L.split("|")[0] for L in lab])
    rows = {}
    for gg in np.unique(g):
        m = g == gg
        dd, nn = m & det, m & ~det
        r = dict(n=int(m.sum()), discs=int(disc[m].sum()),
                 frac_det=float(disc[dd].mean()) if dd.any() else None,
                 frac_undet=float(disc[nn].mean()) if nn.any() else None,
                 lam_disc=float(lam[m & (disc == 1)].mean()), lam_none=float(lam[m & (disc == 0)].mean()))
        rows[gg] = r
        fdd = f"{r['frac_det']:.2f}" if r["frac_det"] is not None else "  --"
        fuu = f"{r['frac_undet']:.2f}" if r["frac_undet"] is not None else "  --"
        log(f"  {gg:24s} n={r['n']:4d} discs={r['discs']:3d}   {fdd} / {fuu}"
            f"   Lambda* {r['lam_disc']:+.2f} / {r['lam_none']:+.2f}")

    out = dict(n=int(len(s)), n_disc=int(disc.sum()), n_strata=int(len(np.unique(lab))),
               delta_lambda=float(obs), null_mean=float(null.mean()), null_sd=float(null.std()), p_perm=float(p),
               odds_ratio_per_lambda=float(np.exp(b)), or_ci95=[float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))],
               frac_disc_detected=float(fd), frac_disc_undetected=float(fu), mantel_haenszel_or=float(mh),
               groups=rows, colour_bins=list(COLOUR_BINS), n_perm=N_PERM)
    (DATA / "results_disc_density.json").write_text(json.dumps(out, indent=2))
    log(f"\nwrote {DATA / 'results_disc_density.json'}")


if __name__ == "__main__":
    main()
