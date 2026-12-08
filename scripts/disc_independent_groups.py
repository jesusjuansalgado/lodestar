"""
The Orion disc test with group membership independent of LODESTAR, fixed before the disc data are looked at.

Concern: the paper's Orion groups are connected sets of stars that LODESTAR itself detected as overdense
(dr4_compare.orion_groups); undetected stars are "field". The test of Lambda* against discs is therefore run
only on stars the same statistic selected, and with strata it defined.

Independent membership: Kounkel et al. (2018, AJ 156, 84; VizieR J/AJ/156/84 table2), HDBSCAN on Gaia DR2
astrometry (and APOGEE), matched by DR2 source_id. Groups: the top-level name of each Kounkel group (the label
before the last "-", e.g. onc, 25Ori, lambdaOri, sigmaOri, etaOri, oriCC, ...); "field", "spurious" and stars
without a label are not members. Kounkel's groups are finer than ours (our 25 Ori/OB1a spans 25Ori, etaOri,
psi2Ori, 22Ori and deltaOri), so a change of membership and a change of stratification are separated by a 2 x 2
design: sample (stars in our named groups / Kounkel members) x strata (our groups / Kounkel groups), each
crossed with colour and G as in the paper.

Lambda*: unchanged (computed from all 4 870 Orion stars, whatever their group). Discs: WISE strong discs,
isolated stars, as in the paper's primary test (disc_density.test: odds per unit Lambda* and a permutation test
within strata).

PRIMARY      Kounkel members, Kounkel strata. Prediction from the paper (0.62 [0.48, 0.80]): odds < 1;
             held if the upper 95% limit is below 1.
SECONDARY    (a) our named-group stars that are Kounkel members, Kounkel strata
             (b) the same stars, our strata
             (c) Kounkel members that LODESTAR leaves outside its named groups, Kounkel strata
             (d) all Kounkel members with our strata where they have one
Readings fixed in advance: if (b) shows the effect and (a) does not, the effect lies between Kounkel's
subgroups (structural position at the subgroup scale, as the paper argues), not in LODESTAR's membership; if
(b) loses it too, membership selection matters; if the primary holds, the effect survives independent
membership and grouping.

    python scripts/disc_independent_groups.py   -> data/results_disc_independent_groups.json
"""
import io
import json
import warnings
from pathlib import Path

import numpy as np
import requests
from astropy.io.votable import parse_single_table
from astropy.table import Table

from lodestar.paths import DATA, data

import disc_checks as dc
import disc_density as dd
import disc_robustness as dr
import disc_validation as dv

warnings.filterwarnings("ignore")
NAMED = dc.NAMED
NOT_MEMBER = ("", "field", "spurious", "(not in Kounkel)")


def log(*a):
    print(*a, flush=True)


def kounkel(table, cols, name):
    """Kounkel et al. (2018) VizieR table, cached (an explicit column list: -out.all drops Group)."""
    f = Path(data(f"ref_{name}.ecsv"))
    if not f.exists():
        r = requests.get(dv.VIZ, params={"-source": f"J/AJ/156/84/{table}", "-out.max": "unlimited", "-out": cols}, timeout=600)
        r.raise_for_status()
        parse_single_table(io.BytesIO(r.content)).to_table().write(f, format="ascii.ecsv", overwrite=True)
    return Table.read(f)


def sample():
    k = kounkel("table2", "RAJ2000,DEJ2000,Gaia,Plx,pmRA,pmDE,Group", "kounkel2018_gaia")
    kg = np.ma.filled(np.ma.asarray(k["Group"]).astype(str), "")
    kmap = dict(zip(np.asarray(k["Gaia"], np.int64), [x.rsplit("-", 1)[0] if x else "" for x in kg]))
    m = Table.read(data("orion_dr4_match.ecsv"))["dr4_source_id", "dr2_source_id"]
    d2 = dict(zip(np.ma.filled(np.ma.asarray(m["dr4_source_id"]).astype(np.int64), -1),
                  np.ma.filled(np.ma.asarray(m["dr2_source_id"]).astype(np.int64), -1)))
    s = dr.with_neighbours("orion")
    s = s[(np.asarray(s["n_nb"]) == 0) & (np.asarray(s["disc12"], int) >= 0)]
    s["kgroup"] = np.array([kmap.get(d2.get(int(x), -1), "(not in Kounkel)") for x in np.asarray(s["dr4_source_id"], np.int64)])
    s["ours"] = np.asarray(s["group"]).astype(str)
    return s


def run(name, s, strata_col):
    t = s.copy()
    t["group"] = t[strata_col]
    lab, keep = dc.quiet(dd.strata, t, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS + ("(not in Kounkel)", "", "spurious"))
    r = dc.quiet(dd.test, name, t, lab, keep)
    out = dict(n=r["n"], n_disc=r["n_disc"], n_strata=r.get("n_strata"), odds=r["odds_ratio_per_lambda"], ci=r["or_ci95"], p_perm=r["p_perm"],
               n_groups=int(len(np.unique(np.asarray(t["group"]).astype(str)[keep]))))
    log(f"   {name:62s} {out['odds']:.2f} [{out['ci'][0]:.2f}, {out['ci'][1]:.2f}] (p {out['p_perm']:.4f}; {out['n']} stars, "
        f"{out['n_disc']} discs, {out['n_groups']} groups)")
    return out


def main():
    s = sample()
    kmem = ~np.isin(np.asarray(s["kgroup"]).astype(str), NOT_MEMBER)
    ours = np.isin(np.asarray(s["ours"]).astype(str), NAMED)
    out = {"n_isolated": len(s), "n_kounkel_members": int(kmem.sum()), "n_ours": int(ours.sum()), "n_both": int((kmem & ours).sum())}
    log(f"== {len(s)} isolated WISE-classifiable stars; Kounkel members {kmem.sum()}, in our named groups {ours.sum()}, both {(kmem & ours).sum()}")
    out["paper"] = run("paper: our named groups, our strata", s[ours], "ours")
    out["primary"] = run("PRIMARY: Kounkel members, Kounkel strata", s[kmem], "kgroup")
    out["a"] = run("(a) both, Kounkel strata", s[kmem & ours], "kgroup")
    out["b"] = run("(b) both, our strata", s[kmem & ours], "ours")
    out["c"] = run("(c) Kounkel members outside our named groups, Kounkel strata", s[kmem & ~ours], "kgroup")
    t = s[kmem]
    t["mixed"] = np.where(np.isin(np.asarray(t["ours"]).astype(str), NAMED), np.asarray(t["ours"]).astype(str), np.asarray(t["kgroup"]).astype(str))
    out["d"] = run("(d) Kounkel members, our strata where they have one", t, "mixed")
    p = out["primary"]
    out["primary_held"] = bool(p["ci"][1] < 1)
    log(f"\n-> PRIMARY {'HELD' if out['primary_held'] else 'NOT held'}: {p['odds']:.2f} [{p['ci'][0]:.2f}, {p['ci'][1]:.2f}] (paper 0.62 [0.48, 0.80])")
    (DATA / "results_disc_independent_groups.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
