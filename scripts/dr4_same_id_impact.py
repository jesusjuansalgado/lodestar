"""
What the same-id fallback in 12_fetch_dr4.py changes downstream.

gaiadr4_complements.all_dr_neighbourhood has no row for many sources whose
source_id did not change between releases; 12_fetch_dr4.py now looks those up
in gaiadr4.gaia_source under the same id. This compares two complete runs of
the chain, each in its own LODESTAR_DATA directory:

  BASE   12_fetch_dr4.py without the fallback (the published samples)
  NEW    12_fetch_dr4.py with it

each followed by dr4_compare.py, disc_environment.py, wise_discs.py,
disc_density.py and disc_robustness.py, and reports

  recovery   stars linked through the table and by the same id, by DR4 G,
             and how many of the recovered stars pass the paper's cuts
  identity   for the recovered stars: DR3 against DR4 G magnitude and
             position (DR3 values from GAVO's gaia.dr3lite), and whether the
             official gaiadr4.dr3_neighbourhood links them to the same id
  samples    the DR3/DR4 common samples (dr4_compare.load_*)
  Lambda*    shift of every star in both runs (Lambda* depends on the whole
             sample), and detection changes
  WISE       disc12 changes for the stars in both runs (the photospheric
             locus is fitted on both regions together)
  tests      the primary disc tests and their variants, BASE against NEW, and
             the primary tests taken from BASE to NEW in steps (decompose)

    python scripts/dr4_same_id_impact.py BASE NEW   -> NEW/results_dr4_same_id_impact.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.table import Table, join

import dr4_compare as dc

GBINS = [(0, 8), (8, 12), (12, 14), (14, 16), (16, 17), (17, 18), (18, 19), (19, 21)]
GAVO = "https://dc.zah.uni-heidelberg.de/tap/sync"


def log(*a):
    print(*a, flush=True)


def at(d):
    """Point dr4_compare's file lookups at data directory d."""
    dc.data = lambda name: str(Path(d) / name)


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c]).astype(float), np.nan)


def by_g(G, *masks):
    rows = []
    for lo, hi in GBINS:
        k = (G >= lo) & (G < hi)
        rows.append(dict(G=[lo, hi], **{name: int((k & m).sum()) for name, m in masks}))
    k = ~np.isfinite(G)
    if k.any():
        rows.append(dict(G=None, **{name: int((k & m).sum()) for name, m in masks}))
    return rows


def show(rows, names):
    log("     G       " + "".join(f"{n:>12s}" for n in names))
    for r in rows:
        g = "no G   " if r["G"] is None else f"{r['G'][0]:>2d}-{r['G'][1]:<2d}  "
        log(f"     {g}" + "".join(f"{r[n]:12d}" for n in names))


# ---------------------------------------------------------------- recovery
def scocen_recovery(base, new):
    s = Table.read(Path(new) / "scocen_sigma.ecsv")
    m0 = Table.read(Path(base) / "scocen_dr4_match.ecsv")
    m1 = Table.read(Path(new) / "scocen_dr4_match.ecsv")
    at(base); S0 = dc.load_scocen()
    at(new); S1 = dc.load_scocen()
    same = np.asarray(m1["same_id"], bool)
    in_common = np.isin(np.asarray(m1["dr4_source_id"], np.int64), np.asarray(S1["t"]["dr4_source_id"], np.int64))

    def cuts(t):
        """dr4_compare.load_scocen's cuts, read the same way (np.asarray: a missing RUWE or
        unreliable_astrometry reads as 0 and passes), plus the strict reading (both present)."""
        plx, eplx = np.asarray(t["parallax"], float), np.asarray(t["parallax_error"], float)
        has = ~np.ma.getmaskarray(t["parallax"]) & np.isfinite(plx) & (plx > 0) & np.isfinite(eplx)
        qual = has & (np.nan_to_num(np.asarray(t["ruwe"], float), nan=99.0) < 1.4) & (plx / np.where(has, eplx, 1) > 10) \
            & (np.nan_to_num(np.asarray(t["unreliable_astrometry"], float), nan=1.0) == 0)
        no_ruwe = np.ma.getmaskarray(t["ruwe"]) | np.ma.getmaskarray(t["unreliable_astrometry"])
        return has, qual, qual & ~no_ruwe

    rec = m1[same]
    G = np.asarray(rec["phot_g_mean_mag"], float)
    has, qual, strict = cuts(rec)
    common = in_common[same]
    ids_all = np.asarray(s["GaiaDR3"], np.int64)
    out = dict(sigma=len(s), linked_table=int((~same).sum()), linked_same_id=int(same.sum()),
               unmatched=int(len(s) - len(m1)), base_matches=len(m0),
               recovered=dict(with_plx=int(has.sum()), quality=int(qual.sum()), common=int(common.sum()),
                              moved_5sigma=int((qual & ~common).sum()), quality_ruwe_present=int(strict.sum()),
                              common_ruwe_missing=int((common & ~strict).sum())),
               by_G=by_g(G, ("recovered", np.ones(len(rec), bool)), ("with_plx", has), ("quality", qual),
                         ("common", common)),
               common_base=len(S0["t"]), common_new=len(S1["t"]),
               sample_base=S0["moved_info"], sample_new=S1["moved_info"])
    # pass rates of the table-linked stars, for comparison
    lk = m1[~same]
    has_l, qual_l, strict_l = cuts(lk)
    out["table_linked"] = dict(n=len(lk), with_plx=int(has_l.sum()), quality=int(qual_l.sum()),
                               quality_ruwe_present=int(strict_l.sum()), common=int(in_common[~same].sum()),
                               G_median=float(np.nanmedian(np.asarray(lk["phot_g_mean_mag"], float))))
    out["recovered"]["G_median"] = float(np.nanmedian(G))
    log(f"Sco-Cen: {len(s)} SigMA stars; through the table {out['linked_table']}, same id {out['linked_same_id']},"
        f" still unmatched {out['unmatched']}")
    log(f"   recovered: with a DR4 parallax {has.sum()}, DR4 quality {qual.sum()} ({strict.sum()} with RUWE present),"
        f" in the common sample {common.sum()} ({(qual & ~common).sum()} moved > 5 sigma)")
    log(f"   pass rates, table-linked: parallax {has_l.mean():.3f}, quality {qual_l.mean():.3f}, common "
        f"{in_common[~same].mean():.3f};  recovered: {has.mean():.3f}, {qual.mean():.3f}, {common.mean():.3f}")
    log(f"   median G: table-linked {out['table_linked']['G_median']:.2f}, recovered {out['recovered']['G_median']:.2f}")
    log(f"   common sample {out['common_base']} -> {out['common_new']}")
    show(out["by_G"], ["recovered", "with_plx", "quality", "common"])
    still = np.setdiff1d(ids_all, np.asarray(m1["dr3_source_id"], np.int64))
    return out, np.asarray(rec["dr3_source_id"], np.int64), still


def orion_recovery(base, new):
    m0 = Table.read(Path(base) / "orion_dr4_match.ecsv")
    m1 = Table.read(Path(new) / "orion_dr4_match.ecsv")
    d1 = Table.read(Path(new) / "orion_dr3_match.ecsv")
    import importlib.util
    spec = importlib.util.spec_from_file_location("f12", Path(__file__).parent / "fetch" / "12_fetch_dr4.py")
    f12 = importlib.util.module_from_spec(spec); spec.loader.exec_module(f12)
    f12.data = lambda name: str(Path(new) / name)
    sub = f12.orion_subset()
    at(base); t0, a3, a4 = dc.load_orion(); c0 = a3 & a4 & ~t0.meta["moved"]
    at(new); t1, b3, b4 = dc.load_orion(); c1 = b3 & b4 & ~t1.meta["moved"]
    same = np.asarray(m1["same_id"], bool)
    rec_ids = np.asarray(m1["dr2_source_id"], np.int64)[same]
    in_dr3 = np.isin(rec_ids, np.asarray(d1["dr2_source_id"], np.int64))
    tid = np.asarray(t1["dr2_source_id"], np.int64)
    r = np.isin(tid, rec_ids)
    G = np.asarray(m1["phot_g_mean_mag"], float)[same]
    gid = dict(zip(tid, np.arange(len(tid))))
    pos = np.array([gid.get(int(x), -1) for x in rec_ids])
    def at_rec(mask):
        o = np.zeros(len(rec_ids), bool)
        o[pos >= 0] = mask[pos[pos >= 0]]
        return o
    out = dict(region=len(sub), linked_table=int((~same).sum()), linked_same_id=int(same.sum()),
               unmatched=int(len(sub) - len(m1)), base_matches=len(m0),
               recovered=dict(in_dr3_same_id=int(in_dr3.sum()), sel_dr3=int((r & b3).sum()),
                              sel_dr4=int((r & b4).sum()), common=int((r & c1).sum()),
                              moved_5sigma=int((r & b3 & b4 & t1.meta["moved"]).sum()),
                              G_median=float(np.nanmedian(G))),
               by_G=by_g(G, ("recovered", np.ones(len(rec_ids), bool)), ("in_dr3", in_dr3),
                         ("sel_dr4", at_rec(b4)), ("common", at_rec(c1))),
               match_base=len(t0), match_new=len(t1),
               sel_dr3=[int(a3.sum()), int(b3.sum())], sel_dr4=[int(a4.sum()), int(b4.sum())],
               common_base=int(c0.sum()), common_new=int(c1.sum()),
               moved_base=t0.meta["n_moved"], moved_new=t1.meta["n_moved"])
    tl = ~np.isin(tid, rec_ids)
    no_ruwe = np.ma.getmaskarray(t1["ruwe_4"]) | np.ma.getmaskarray(t1["unreliable_astrometry"])
    out["recovered"]["common_ruwe_missing"] = int((r & c1 & no_ruwe).sum())
    out["table_linked"] = dict(n=int(tl.sum()), sel_dr3=int((tl & b3).sum()), sel_dr4=int((tl & b4).sum()),
                               common=int((tl & c1).sum()), common_ruwe_missing=int((tl & c1 & no_ruwe).sum()),
                               G_median=float(np.nanmedian(np.asarray(m1["phot_g_mean_mag"], float)[~same])))
    log(f"Orion: {len(sub)} Zari+18 stars; through the table {out['linked_table']}, same id {out['linked_same_id']},"
        f" still unmatched {out['unmatched']}")
    log(f"   recovered: in DR3 under the same id {in_dr3.sum()}, DR3 selection {(r & b3).sum()}, DR4 selection"
        f" {(r & b4).sum()}, common {(r & c1).sum()}")
    log(f"   pass rates, table-linked: DR3 sel {(tl & b3).sum() / tl.sum():.3f}, DR4 sel {(tl & b4).sum() / tl.sum():.3f},"
        f" common {(tl & c1).sum() / tl.sum():.3f};  recovered: {(r & b3).sum() / r.sum():.3f},"
        f" {(r & b4).sum() / r.sum():.3f}, {(r & c1).sum() / r.sum():.3f}")
    log(f"   median G: table-linked {out['table_linked']['G_median']:.2f}, recovered {out['recovered']['G_median']:.2f}")
    log(f"   DR3 and DR4 counterparts {len(t0)} -> {len(t1)}; selection DR3 {a3.sum()} -> {b3.sum()}, "
        f"DR4 {a4.sum()} -> {b4.sum()}; common {c0.sum()} -> {c1.sum()}")
    show(out["by_G"], ["recovered", "in_dr3", "sel_dr4", "common"])
    still = np.setdiff1d(np.asarray(sub["Source"], np.int64), np.asarray(m1["dr2_source_id"], np.int64))
    return out, rec_ids, still


# ---------------------------------------------------------------- identity
def identity(new, reg, rec_ids, still, key):
    """DR3 against DR4 for the recovered stars, and the official dr3_neighbourhood for all unmatched ids."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("f12", Path(__file__).parent / "fetch" / "12_fetch_dr4.py")
    f12 = importlib.util.module_from_spec(spec); spec.loader.exec_module(f12)
    m = Table.read(Path(new) / f"{reg}_dr4_match.ecsv")
    m = m[np.asarray(m["same_id"], bool)]
    ids = Table({"sid": rec_ids})
    f3 = Path(new) / f"gaia_same_id_dr3_{reg}.ecsv"
    if not f3.exists():
        f12.tap_chunked("SELECT g.source_id, g.ra, g.dec, g.pmra, g.pmdec, g.parallax, g.phot_g_mean_mag "
                        "FROM tap_upload.ids AS u JOIN gaia.dr3lite AS g ON g.source_id = u.sid",
                        ids, size=2000, url=GAVO).write(f3, format="ascii.ecsv", overwrite=True)
    d3 = Table.read(f3)
    d3.rename_column("source_id", key)
    for c in ("ra", "dec", "pmra", "pmdec", "parallax", "phot_g_mean_mag"):
        d3.rename_column(c, c + "_dr3")
    j = join(m[[key, "ra", "dec", "parallax", "phot_g_mean_mag"]], d3, keys=key)
    dt = 1.5                                         # DR3 epoch J2016.0 -> DR4 J2017.5
    cosd = np.cos(np.radians(fl(j, "dec_dr3")))
    ra3 = fl(j, "ra_dr3") + np.nan_to_num(fl(j, "pmra_dr3")) * dt / 3.6e6 / cosd
    de3 = fl(j, "dec_dr3") + np.nan_to_num(fl(j, "pmdec_dr3")) * dt / 3.6e6
    sep = SkyCoord(ra3 * u.deg, de3 * u.deg).separation(SkyCoord(fl(j, "ra") * u.deg, fl(j, "dec") * u.deg)).arcsec
    dG = fl(j, "phot_g_mean_mag") - fl(j, "phot_g_mean_mag_dr3")
    # the official DR3 -> DR4 link table, for the recovered ids and the ids still unmatched
    fn = Path(new) / f"gaia_same_id_dr3nb_{reg}.ecsv"
    allids = np.concatenate([rec_ids, still]) if key == "dr3_source_id" else np.asarray(j[key], np.int64)
    if not fn.exists():
        f12.tap_chunked("SELECT n.dr3_source_id, n.source_id, n.angular_distance, n.magnitude_difference, "
                        "n.probable_match FROM tap_upload.ids AS u JOIN gaiadr4.dr3_neighbourhood AS n "
                        "ON n.dr3_source_id = u.sid", Table({"sid": allids}), size=2000
                        ).write(fn, format="ascii.ecsv", overwrite=True)
    nb = Table.read(fn)
    ndr3 = np.asarray(nb["dr3_source_id"], np.int64)
    nsrc = np.asarray(nb["source_id"], np.int64)
    recd3 = np.asarray(j[key], np.int64)              # recovered ids that DR3 has under the same id
    has_row = np.isin(recd3, ndr3)
    self_row = np.isin(recd3, ndr3[ndr3 == nsrc])
    other = np.array([np.any((ndr3 == x) & (nsrc != x)) for x in recd3])
    out = dict(n_recovered=int(len(rec_ids)), n_in_dr3=int(len(j)),
               sep_arcsec_median=float(np.nanmedian(sep)), sep_arcsec_p99=float(np.nanpercentile(sep, 99)),
               n_sep_over_0p1=int(np.sum(sep > 0.1)),
               dG_median=float(np.nanmedian(dG)), dG_mad=float(1.4826 * np.nanmedian(np.abs(dG - np.nanmedian(dG)))),
               n_abs_dG_over_0p2=int(np.sum(np.abs(dG) > 0.2)),
               dr3_neighbourhood=dict(with_row=int(has_row.sum()), to_same_id=int(self_row.sum()),
                                      also_other_dr4_source=int(other.sum())))
    if key == "dr3_source_id" and len(still):
        st_row = np.isin(still, ndr3)
        out["still_unmatched"] = dict(n=int(len(still)), in_dr3_neighbourhood=int(st_row.sum()))
    log(f"   identity ({reg}, {len(j)} recovered stars with DR3 under the same id): separation median "
        f"{out['sep_arcsec_median']*1000:.1f} mas, 99% {out['sep_arcsec_p99']*1000:.1f} mas, > 0.1\" "
        f"{out['n_sep_over_0p1']};  G DR4-DR3 median {out['dG_median']:+.3f}, |dG| > 0.2: {out['n_abs_dG_over_0p2']}")
    log(f"   official gaiadr4.dr3_neighbourhood: row for {has_row.sum()}, linking to the same id {self_row.sum()},"
        f" also to another DR4 source {other.sum()}"
        + (f";  still-unmatched ids with a row: {out['still_unmatched']['in_dr3_neighbourhood']}"
           f" of {out['still_unmatched']['n']}" if "still_unmatched" in out else ""))
    return out


# ---------------------------------------------------------------- Lambda*, WISE, tests
def lam_shift(base, new, reg):
    e0 = Table.read(Path(base) / f"disc_env_{reg}.ecsv")["dr4_source_id", "lam4", "det4", "group"]
    e1 = Table.read(Path(new) / f"disc_env_{reg}.ecsv")["dr4_source_id", "lam4", "det4", "group"]
    j = join(e0, e1, keys="dr4_source_id", table_names=["0", "1"])
    d = fl(j, "lam4_1") - fl(j, "lam4_0")
    det0, det1 = np.asarray(j["det4_0"], bool), np.asarray(j["det4_1"], bool)
    new_only = ~np.isin(np.asarray(e1["dr4_source_id"], np.int64), np.asarray(e0["dr4_source_id"], np.int64))
    lam_new = fl(e1, "lam4")
    out = dict(n_base=len(e0), n_new=len(e1), n_shared=len(j), n_added=int(new_only.sum()),
               n_dropped=int(len(e0) - len(j)),
               dlam_median=float(np.median(d)), dlam_mad=float(1.4826 * np.median(np.abs(d - np.median(d)))),
               dlam_p05_p95=[float(np.percentile(d, 5)), float(np.percentile(d, 95))],
               dlam_max_abs=float(np.max(np.abs(d))),
               frac_abs_over_0p05=float(np.mean(np.abs(d) > 0.05)), frac_abs_over_0p1=float(np.mean(np.abs(d) > 0.1)),
               detected_base=int(det0.sum()), detected_new_shared=int(det1.sum()),
               det_gained=int((det1 & ~det0).sum()), det_lost=int((det0 & ~det1).sum()),
               lam_added_median=float(np.median(lam_new[new_only])) if new_only.any() else None,
               lam_rest_median=float(np.median(lam_new[~new_only])),
               det_frac_added=float(np.mean(np.asarray(e1["det4"], bool)[new_only])) if new_only.any() else None,
               det_frac_rest=float(np.mean(np.asarray(e1["det4"], bool)[~new_only])))
    log(f"   Lambda* ({reg}): {len(e0)} -> {len(e1)} stars ({out['n_added']} added, {out['n_dropped']} dropped);"
        f" shift on the {len(j)} shared: median {out['dlam_median']:+.4f}, MAD {out['dlam_mad']:.4f},"
        f" 5-95% [{out['dlam_p05_p95'][0]:+.3f}, {out['dlam_p05_p95'][1]:+.3f}], max |d| {out['dlam_max_abs']:.3f},"
        f" |d| > 0.1: {100*out['frac_abs_over_0p1']:.1f}%")
    log(f"     detection among shared: {out['detected_base']} -> {out['detected_new_shared']}"
        f" (+{out['det_gained']} / -{out['det_lost']});  added stars: median Lambda* {out['lam_added_median']:.3f},"
        f" detected {out['det_frac_added']:.3f}  (others {out['lam_rest_median']:.3f}, {out['det_frac_rest']:.3f})")
    return out


def wise_shift(base, new, reg):
    w0 = Table.read(Path(base) / f"wise_discs_{reg}.ecsv")["dr4_source_id", "disc12", "ex12"]
    w1 = Table.read(Path(new) / f"wise_discs_{reg}.ecsv")["dr4_source_id", "disc12", "ex12"]
    j = join(w0, w1, keys="dr4_source_id", table_names=["0", "1"])
    a, b = np.asarray(j["disc12_0"], int), np.asarray(j["disc12_1"], int)
    added = w1[~np.isin(np.asarray(w1["dr4_source_id"], np.int64), np.asarray(w0["dr4_source_id"], np.int64))]
    ad = np.asarray(added["disc12"], int)
    out = dict(n_shared=len(j), flips_to_disc=int(((a == 0) & (b == 1)).sum()), flips_to_none=int(((a == 1) & (b == 0)).sum()),
               class_changed=int(((a >= 0) != (b >= 0)).sum()),
               added=dict(n=len(added), classifiable=int((ad >= 0).sum()), discs=int((ad == 1).sum())))
    log(f"   WISE ({reg}): on {len(j)} shared stars, disc12 0->1 {out['flips_to_disc']}, 1->0 {out['flips_to_none']},"
        f" classifiable changed {out['class_changed']};  added stars: {len(added)}, classifiable {out['added']['classifiable']},"
        f" strong discs {out['added']['discs']}")
    return out


KEYS = ("n", "n_disc", "n_strata", "delta_lambda", "p_perm", "odds_ratio_per_lambda", "or_ci95", "mantel_haenszel_or")


def tests(base, new):
    out = {}
    for fname, path in (("results_disc_density.json", []), ("results_disc_robustness.json", ["isolated"])):
        r0 = json.loads((Path(base) / fname).read_text())
        r1 = json.loads((Path(new) / fname).read_text())
        for k in path:
            r0, r1 = r0[k], r1[k]
        for name in r0:
            if not isinstance(r0[name], dict) or "odds_ratio_per_lambda" not in r0[name]:
                continue
            tag = ("isolated/" if path else "") + name
            out[tag] = {"base": {k: r0[name][k] for k in KEYS}, "new": {k: r1[name][k] for k in KEYS}}
            a, b = out[tag]["base"], out[tag]["new"]
            log(f"   {tag:28s} n {a['n']:5d} -> {b['n']:5d}  discs {a['n_disc']:4d} -> {b['n_disc']:4d}   OR "
                f"{a['odds_ratio_per_lambda']:.3f} [{a['or_ci95'][0]:.3f}, {a['or_ci95'][1]:.3f}] -> "
                f"{b['odds_ratio_per_lambda']:.3f} [{b['or_ci95'][0]:.3f}, {b['or_ci95'][1]:.3f}]   "
                f"p {a['p_perm']:.4f} -> {b['p_perm']:.4f}")
    return out


def decompose(base, new):
    """The primary tests (Upper Sco, Luhman & Esplin; Orion isolated stars) taken from BASE to NEW in steps:

      A  BASE stars, flags and groups; Lambda* and detection from NEW (Lambda* recomputed on the whole sample)
      B  the NEW run restricted to the BASE stars (adds the refitted WISE locus and Orion group labels)
      C  the NEW run in full (adds the recovered stars)
    """
    import disc_density as dd
    import disc_robustness as dr
    import disc_validation as dv

    def at_(d):
        dd.data = dr.data = dv.data = lambda name: str(Path(d) / name)

    def isolated():
        s = dr.with_neighbours("orion")
        return s[np.asarray(s["n_nb"]) == 0]

    out = {}
    for tag, reg, get, strat in (
            ("upper_sco_luhman", "scocen", dd.sample, lambda s: dd.strata(s)),
            ("isolated/orion_groups", "orion", isolated,
             lambda s: dd.strata(s, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS))):
        at_(base); s0 = get()
        at_(new); s1 = get()
        e1 = Table.read(Path(new) / f"disc_env_{reg}.ecsv")["dr4_source_id", "lam4", "det4"]
        a = s0.copy(); a.remove_columns(["lam4", "det4"])
        a = join(a, e1, keys="dr4_source_id")
        k = np.isin(np.asarray(s1["dr4_source_id"], np.int64), np.asarray(s0["dr4_source_id"], np.int64))
        r = {"A_base_stars_new_lambda": dd.test(f"{tag} | A: BASE stars and flags, NEW Lambda*", a, *strat(a), by_group=False),
             "B_new_run_base_stars": dd.test(f"{tag} | B: NEW run, BASE stars", s1[k], *strat(s1[k]), by_group=False),
             "C_new_run": dd.test(f"{tag} | C: NEW run, all stars", s1, *strat(s1), by_group=False)}
        lab, keep = strat(s1[~k])
        r["recovered_only"] = (dd.test(f"{tag} | recovered stars only", s1[~k], lab, keep, by_group=False) if keep.any()
                               else dict(n=int((~k).sum()), n_disc=int(np.sum(s1["disc"][~k])), note="no informative strata"))
        out[tag] = r
    return out


def main(base, new):
    log("== recovery")
    sco, sco_rec, sco_still = scocen_recovery(base, new)
    ori, ori_rec, ori_still = orion_recovery(base, new)
    log("== identity of the recovered stars")
    sco["identity"] = identity(new, "scocen", sco_rec, sco_still, "dr3_source_id")
    ori["identity"] = identity(new, "orion", ori_rec, ori_still, "dr2_source_id")
    log("== Lambda* (disc_environment.py)")
    lam = {reg: lam_shift(base, new, reg) for reg in ("scocen", "orion")}
    log("== WISE strong-disc flags (wise_discs.py)")
    wise = {reg: wise_shift(base, new, reg) for reg in ("scocen", "orion")}
    log("== disc tests (disc_density.py, disc_robustness.py isolated)")
    out = dict(scocen=sco, orion=ori, lambda_star=lam, wise=wise, tests=tests(base, new))
    log("== decomposition of the primary tests")
    out["decomposition"] = decompose(base, new)
    f = Path(new) / "results_dr4_same_id_impact.json"
    f.write_text(json.dumps(out, indent=1))
    log(f"wrote {f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
