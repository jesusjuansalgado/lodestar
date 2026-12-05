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
    """Upper Sco with the Luhman & Esplin 2020 disc classes as truth."""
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


def wise_sample(reg):
    """A region with the WISE W1-W2 strong-disc flag (wise_discs.py) as truth."""
    t = Table.read(data(f"disc_env_{reg}.ecsv"))
    w = Table.read(data(f"wise_discs_{reg}.ecsv"))["dr4_source_id", "disc12", "bp_rp"]
    if "bp_rp" in t.colnames:
        t.remove_column("bp_rp")
    from astropy.table import join
    t = join(t, w, keys="dr4_source_id")
    t = t[np.asarray(t["disc12"]) >= 0]
    t["disc"] = np.asarray(t["disc12"], int)
    return t


def strata(s, by="group", gbins=None, drop=()):
    """Stratum labels: group (or 2x2 deg sky cell) x BP-RP bin (x G bin); keep informative ones."""
    col = np.asarray(s["bp_rp"], float)
    parts = [np.digitize(col, COLOUR_BINS).astype(str)]
    if by == "group":
        parts.insert(0, np.asarray(s["group"]).astype(str))
    else:
        X, Y, Z = (np.asarray(s[c], float) for c in "XYZ")
        l = np.degrees(np.arctan2(Y, X)) % 360
        b = np.degrees(np.arcsin(Z / np.sqrt(X ** 2 + Y ** 2 + Z ** 2)))
        parts.insert(0, np.char.add(np.floor(l / 2).astype(int).astype(str),
                                    np.char.add(":", np.floor(b / 2).astype(int).astype(str))))
    if gbins is not None:
        parts.append(np.digitize(np.asarray(s["G"], float), gbins).astype(str))
    lab = parts[0]
    for p_ in parts[1:]:
        lab = np.char.add(np.char.add(lab, "|"), p_)
    keep = np.isfinite(col) & ~np.isin(np.asarray(s["group"]).astype(str), list(drop))
    ok = np.zeros(len(s), bool)
    for L in np.unique(lab[keep]):
        m = keep & (lab == L)
        if m.sum() >= 10 and 0 < s["disc"][m].sum() < m.sum():
            ok |= m
    return lab, ok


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


def test(name, s, lab, keep, by_group=True):
    log(f"\n== {name}: {len(s)} stars ({int(s['disc'].sum())} discs); in informative strata "
        f"{keep.sum()} ({int(s['disc'][keep].sum())} discs), {len(np.unique(lab[keep]))} strata")
    s, lab = s[keep], lab[keep]
    lam = np.asarray(s["lam4"], float)
    disc = np.asarray(s["disc"], int)
    det = np.asarray(s["det4"], bool)
    obs = stat(lam, disc, lab)
    rng = np.random.default_rng(2026)
    null = np.array([stat(permute(lam, lab, rng), disc, lab) for _ in range(N_PERM)])
    p = (1 + np.sum(np.abs(null) >= abs(obs))) / (1 + N_PERM)
    log(f"   Lambda* of disc-bearing minus discless stars: {obs:+.3f} "
        f"(permutation null {null.mean():+.3f} +- {null.std():.3f}; two-sided p = {p:.4f})")
    X = np.column_stack([lam] + [(lab == L).astype(float) for L in np.unique(lab)])
    coef, _ = logit_fit(X, disc.astype(float))
    pr = 1 / (1 + np.exp(-np.clip(X @ coef, -30, 30)))
    cov = np.linalg.inv(X.T @ (X * (pr * (1 - pr))[:, None]) + 1e-6 * np.eye(X.shape[1]))
    b, se = coef[0], float(np.sqrt(cov[0, 0]))
    log(f"   odds ratio per unit Lambda* (x2 density): {np.exp(b):.2f} "
        f"[{np.exp(b - 1.96 * se):.2f}, {np.exp(b + 1.96 * se):.2f}]")
    mh = mantel_haenszel(det, disc, lab)
    fd = disc[det].mean() if det.any() else np.nan
    fu = disc[~det].mean() if (~det).any() else np.nan
    log(f"   disc fraction in overdensities {fd:.3f} (n={det.sum()}), outside {fu:.3f} (n={(~det).sum()});"
        f" Mantel-Haenszel odds ratio {mh:.2f}")
    rows = {}
    if by_group:
        g = np.array([L.split("|")[0] for L in lab])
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
            log(f"     {gg:24s} n={r['n']:4d} discs={r['discs']:3d}   {fdd} / {fuu}"
                f"   Lambda* {r['lam_disc']:+.2f} / {r['lam_none']:+.2f}")
    return dict(n=int(len(s)), n_disc=int(disc.sum()), n_strata=int(len(np.unique(lab))),
                delta_lambda=float(obs), null_mean=float(null.mean()), null_sd=float(null.std()),
                p_perm=float(p), odds_ratio_per_lambda=float(np.exp(b)),
                or_ci95=[float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))],
                frac_disc_detected=float(fd), frac_disc_undetected=float(fu),
                mantel_haenszel_or=float(mh), groups=rows)


GBINS = (15.0, 16.5)
ORI_NOT_GROUPS = ("field", "other")


def main():
    out = dict(colour_bins=list(COLOUR_BINS), g_bins=list(GBINS), n_perm=N_PERM)
    s = sample()
    out["upper_sco_luhman"] = test("Upper Sco, Luhman & Esplin discs, group x colour", s, *strata(s))
    s = wise_sample("scocen")
    out["scocen_wise"] = test("Sco-Cen, WISE strong discs, group x colour x G", s, *strata(s, gbins=GBINS))
    s = wise_sample("orion")
    out["orion_wise_groups"] = test("Orion, WISE strong discs, named group x colour x G", s,
                                    *strata(s, gbins=GBINS, drop=ORI_NOT_GROUPS))
    out["orion_wise_cells"] = test("Orion, WISE strong discs, 2x2 deg sky cell x colour x G", s,
                                   *strata(s, by="cell", gbins=GBINS), by_group=False)
    (DATA / "results_disc_density.json").write_text(json.dumps(out, indent=2))
    log(f"\nwrote {DATA / 'results_disc_density.json'}")


if __name__ == "__main__":
    main()
