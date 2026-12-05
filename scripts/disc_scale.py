"""
Young-star discs against local density: step 11, why the Orion signal
vanishes inside sky cells.

Within named groups, discs are rarer where Lambda* is higher (odds ~0.6 per
factor 2), but stratifying by 2 x 2 deg sky cells instead of groups gave
odds 1.00 [0.87, 1.16] (disc_density.py, disc_robustness.py). Two readings:

  sample     the cell test also contained the field stars outside the named
             groups; the group test did not. Rerun on named-group stars only,
             and with group x cell strata.
  leverage   if Lambda* hardly varies inside a cell, a within-cell test has
             no power. Lambda*'s variance within groups is split into its
             between-cell and within-cell parts.
  scale      cells of 1, 2, 4 and 8 deg (on named-group stars, group x cell x
             colour x G strata): the scale at which the trend appears.

    python scripts/disc_scale.py   -> data/results_disc_scale.json
"""
import json
import warnings

import numpy as np

from lodestar.paths import DATA

import disc_density as dd
import disc_robustness as dr

warnings.filterwarnings("ignore")
CELLS = (1.0, 2.0, 4.0, 8.0)


def log(*a):
    print(*a, flush=True)


def lb(s):
    X, Y, Z = (np.asarray(s[c], float) for c in "XYZ")
    return (np.degrees(np.arctan2(Y, X)) % 360,
            np.degrees(np.arcsin(Z / np.sqrt(X ** 2 + Y ** 2 + Z ** 2))))


def cell_label(s, size):
    l, b = lb(s)
    return np.char.add(np.floor(l / size).astype(int).astype(str),
                       np.char.add(":", np.floor(b / size).astype(int).astype(str)))


def labels(s, parts):
    lab = parts[0]
    for p in parts[1:]:
        lab = np.char.add(np.char.add(lab, "|"), p)
    disc = np.asarray(s["disc"], int)
    keep = np.isfinite(np.asarray(s["bp_rp"], float))
    ok = np.zeros(len(s), bool)
    for L in np.unique(lab[keep]):
        m = keep & (lab == L)
        if m.sum() >= 10 and 0 < disc[m].sum() < m.sum():
            ok |= m
    return lab, ok


def base_parts(s):
    return [np.digitize(np.asarray(s["bp_rp"], float), dd.COLOUR_BINS).astype(str),
            np.digitize(np.asarray(s["G"], float), dd.GBINS).astype(str)]


def variance_split(s, size):
    """Lambda* variance within named groups: between cells and within cells (star-weighted)."""
    lam = np.asarray(s["lam4"], float)
    g = np.asarray(s["group"]).astype(str)
    c = cell_label(s, size)
    tot = bet = wit = 0.0
    for gg in np.unique(g):
        k = g == gg
        lg = lam[k]
        tot += np.sum((lg - lg.mean()) ** 2)
        for cc in np.unique(c[k]):
            m = k & (c == cc)
            bet += m.sum() * (lam[m].mean() - lg.mean()) ** 2
            wit += np.sum((lam[m] - lam[m].mean()) ** 2)
    n = len(lam)
    return dict(sd_within_group=float(np.sqrt(tot / n)), sd_between_cells=float(np.sqrt(bet / n)),
                sd_within_cell=float(np.sqrt(wit / n)), frac_within_cell=float(wit / tot))


def main():
    S = dr.with_neighbours("orion")
    o = S[np.asarray(S["n_nb"]) == 0]
    g = np.asarray(o["group"]).astype(str)
    named = o[~np.isin(g, list(dd.ORI_NOT_GROUPS))]
    log(f"Orion isolated, WISE-classified: {len(o)} stars; in named groups {len(named)} "
        f"({int(np.sum(named['disc']))} discs); field/other {len(o) - len(named)}")
    out = {}

    log("\n== the earlier tests, side by side")
    gname = np.asarray(named["group"]).astype(str)
    out["named_groups"] = dd.test("named-group stars, group x colour x G", named,
                                  *labels(named, [gname] + base_parts(named)))
    out["all_cells_2deg"] = dd.test("all stars (field included), 2-deg cell x colour x G", o,
                                    *labels(o, [cell_label(o, 2.0)] + base_parts(o)), by_group=False)
    out["named_cells_2deg"] = dd.test("named-group stars only, 2-deg cell x colour x G", named,
                                      *labels(named, [cell_label(named, 2.0)] + base_parts(named)), by_group=False)

    log("\n== leverage: Lambda* variance within named groups, split by cell")
    out["variance"] = {}
    for size in CELLS:
        v = variance_split(named, size)
        out["variance"][str(size)] = v
        log(f"   {size:.0f}-deg cells: sd within groups {v['sd_within_group']:.2f}, between cells "
            f"{v['sd_between_cells']:.2f}, within cells {v['sd_within_cell']:.2f} "
            f"({100 * v['frac_within_cell']:.0f}% of the variance is within cells)")

    log("\n== scale: named-group stars, group x cell x colour x G")
    out["scale"] = {}
    for size in CELLS:
        r = dd.test(f"{size:.0f}-deg cells within groups", named,
                    *labels(named, [gname, cell_label(named, size)] + base_parts(named)), by_group=False)
        out["scale"][str(size)] = r
    (DATA / "results_disc_scale.json").write_text(json.dumps(out, indent=2))
    log(f"\nwrote {DATA / 'results_disc_scale.json'}")


if __name__ == "__main__":
    main()
