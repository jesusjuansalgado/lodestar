"""
The DR4 neighbourhood gap: its size in both regions, and its effect on the Orion primary test.

gaiadr4_complements.all_dr_neighbourhood has no row for many sources that kept their earlier source_id in DR4, so
the first cross-match (fetch/12_fetch_dr4.py before 2026-12-09) dropped them. The fetch now takes them from
gaiadr4.gaia_source by the same id. Sco-Cen was recomputed with the corrected match throughout; for Orion this script
measures what the correction would change, without replacing the published Orion files:
  - the corrected DR4 (and DR3) matches are written to data/orion_dr4_match_samefix.ecsv and
    data/orion_dr3_match_samefix.ecsv;
  - the Orion common sample, Lambda* and the named groups are recomputed as in disc_environment.py;
  - the paper's primary test (isolated WISE-classifiable stars, strata group x colour x G) is repeated with the
    recomputed Lambda* and groups, on the stars that have a WISE classification (stars added by the correction have
    none, so they enter only through the contrasts of their neighbours).

    python scripts/dr4_gap.py   -> data/results_dr4_gap.json
"""
import glob
import importlib.util
import json
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table, join, vstack

from lodestar import lodestar
from lodestar.paths import DATA, data

import disc_checks as dc
import disc_density as dd
import disc_robustness as dr
import dr4_compare as dco

_spec = importlib.util.spec_from_file_location("f12", str(Path(__file__).parent / "fetch" / "12_fetch_dr4.py"))
f12 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(f12)


def log(*a):
    print(*a, flush=True)


def scocen_counts():
    s = Table.read(data("scocen_sigma.ecsv"))
    nb = vstack([Table.read(f) for f in sorted(glob.glob(str(data("gaia_dr4_scocen_chunk")) + "_*.ecsv"))])
    same = vstack([Table.read(f) for f in sorted(glob.glob(str(data("gaia_dr4_scocen_same_id")) + "_*.ecsv"))])
    ids = np.asarray(s["GaiaDR3"], np.int64)
    miss = np.setdiff1d(ids, np.asarray(nb["dr3_source_id"], np.int64))
    env = Table.read(data("disc_env_scocen.ecsv"))
    return dict(n_sigma=len(ids), n_without_neighbourhood_row=len(miss), n_recovered=len(np.unique(np.asarray(same["dr3_source_id"], np.int64))),
                n_common_sample=len(env))


def orion():
    sub = f12.orion_subset()
    ids = Table({"sid": np.asarray(sub["Source"], np.int64)})
    m_old = Table.read(data("orion_dr4_match.ecsv"))
    m_new = f12.same_id(m_old, ids, "dr2_source_id", data("gaia_dr4_orion_same_id"), also=("dr3_source_id",))
    new3 = np.setdiff1d(np.asarray(m_new["dr3_source_id"], np.int64), np.asarray(m_old["dr3_source_id"], np.int64))
    v = f12.tap_chunked("SELECT g.source_id, g.ra, g.dec, g.parallax, g.parallax_error, g.pmra, g.pmra_error, g.pmdec, "
                        "g.pmdec_error, g.ruwe, g.phot_g_mean_mag FROM tap_upload.ids AS u JOIN gaia.dr3lite AS g ON g.source_id = u.sid",
                        Table({"sid": new3}), size=2000, cache=data("gaia_dr3_orion_same_id"), url=f12.GAVO)
    v.rename_column("source_id", "dr3_source_id")
    mm = join(m_new[["dr2_source_id", "dr3_source_id"]][np.isin(np.asarray(m_new["dr3_source_id"], np.int64), new3)], v, keys="dr3_source_id")
    c = SkyCoord(np.asarray(mm["ra"], float) * u.deg, np.asarray(mm["dec"], float) * u.deg)
    mm["l"], mm["b"] = c.galactic.l.deg, c.galactic.b.deg
    mm.rename_column("dr3_source_id", "source_id")
    d3_old = Table.read(data("orion_dr3_match.ecsv"))
    d3_new = vstack([d3_old, mm[d3_old.colnames]])
    m_new.write(data("orion_dr4_match_samefix.ecsv"), format="ascii.ecsv", overwrite=True)
    d3_new.write(data("orion_dr3_match_samefix.ecsv"), format="ascii.ecsv", overwrite=True)
    orig = dco.data
    fix = {"orion_dr4_match.ecsv": "orion_dr4_match_samefix.ecsv", "orion_dr3_match.ecsv": "orion_dr3_match_samefix.ecsv"}
    dco.data = lambda name: orig(fix.get(name, name))
    try:
        t, ok3, ok4 = dco.load_orion()
    finally:
        dco.data = orig
    both = ok3 & ok4 & ~t.meta["moved"]
    f = lambda cc: np.asarray(t[f"{cc}_4"], float)[both]
    X = dco.unit_vec(np.radians(f("l")), np.radians(f("b"))) * (1000 / f("parallax"))[:, None]
    r = lodestar(X, k=dco.K, k_bg=dco.KBG["Orion"], q=0.01, qref=dco.QREF)
    grp, names = dco.orion_groups(X, r.any_detected, np.ones(len(X)))
    new = Table({"dr4_source_id": np.asarray(t["dr4_source_id"], np.int64)[both], "lam_new": r.Lambda_star,
                 "group_new": np.array([names.get(g, "field" if g == "field" else "other") for g in grp])})
    s = dr.with_neighbours("orion")
    s = s[(np.asarray(s["n_nb"]) == 0) & (np.asarray(s["disc12"], int) >= 0)]
    s = join(s, new, keys="dr4_source_id", join_type="left")
    out = dict(n_region=len(ids), n_without_neighbourhood_row=int(len(np.setdiff1d(np.asarray(ids["sid"], np.int64), np.asarray(m_old["dr2_source_id"], np.int64)))),
               n_recovered=int(len(m_new) - len(m_old)), n_common_sample_corrected=int(both.sum()), tests={})
    for key, lamc, grpc in (("published", "lam4", "group"), ("corrected", "lam_new", "group_new")):
        x = s.copy()
        x["lam4"] = np.ma.filled(np.ma.asarray(x[lamc], float), np.nan)
        x["group"] = np.ma.filled(np.ma.asarray(x[grpc]).astype(str), "field")
        x = x[np.isfinite(np.asarray(x["lam4"], float))]
        lab, keep = dc.quiet(dd.strata, x, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
        res = dc.quiet(dd.test, key, x, lab, keep)
        out["tests"][key] = dict(n=res["n"], n_disc=res["n_disc"], odds=res["odds_ratio_per_lambda"], ci=res["or_ci95"], p_perm=res["p_perm"])
        log(f"   Orion primary, {key:9s} Lambda* and groups: {res['n']} stars, {res['n_disc']} discs, odds {res['odds_ratio_per_lambda']:.3f} "
            f"[{res['or_ci95'][0]:.3f}, {res['or_ci95'][1]:.3f}], p {res['p_perm']:.4f}")
    lam_a = np.ma.filled(np.ma.asarray(s["lam4"], float), np.nan)
    lam_b = np.ma.filled(np.ma.asarray(s["lam_new"], float), np.nan)
    ok = np.isfinite(lam_a) & np.isfinite(lam_b)
    out["corr_lambda_test_stars"] = float(np.corrcoef(lam_a[ok], lam_b[ok])[0, 1])
    return out


def main():
    out = {"scocen": scocen_counts(), "orion": orion()}
    sc, o = out["scocen"], out["orion"]
    log(f"Sco-Cen: {sc['n_without_neighbourhood_row']} of {sc['n_sigma']} SigMA stars had no neighbourhood row, {sc['n_recovered']} recovered; "
        f"common sample {sc['n_common_sample']}")
    log(f"Orion: {o['n_without_neighbourhood_row']} of {o['n_region']} had no row, {o['n_recovered']} recovered; corrected common sample "
        f"{o['n_common_sample_corrected']}; Lambda* on the test stars correlates at {o['corr_lambda_test_stars']:.3f}")
    (DATA / "results_dr4_gap.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
