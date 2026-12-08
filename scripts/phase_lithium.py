"""
A larger lithium sample for Orion, and the reliability of the age indicators within the disc strata.

phase_age.py could not tell how well its indicators measure age within the strata of the disc study (only
70 stars had log g, lithium and dM together). Here every lithium measurement available on VizieR for these
Orion stars is gathered, and the reliability of lithium as an age indicator is measured.

Lithium sources, matched within 1.5 arcsec to the isolated Orion stars of the disc study:
  CIDA, Orion OB1       Briceno et al. 2019 (AJ 157, 85)            EW(Li)
  Gaia-ESO DR5.1        Hourihane et al. 2023 (A&A 676, A129)        EW(Li)
  GALAH DR4             Buder et al. 2025 (PASA 42, e051)            [Li/Fe]
  LAMOST MRS DR9        Ding et al. 2024 (ApJS 271, 58)              A(Li)
  lambda Ori            Dolan & Mathieu 2001 (AJ 121, 2124)          EW(Li)
  sigma Ori             Sacco et al. 2008 (A&A 488, 167)             EW(Li)
  sigma Ori             Hernandez et al. 2014 (ApJ 794, 36)          EW(Li)
  ONC                   Sicilia-Aguilar et al. 2005 (AJ 129, 363)    EW(Li)
  L1641                 Fang et al. 2009 (A&A 504, 461)              EW(Li)
  L1641                 Hsu et al. 2012 (ApJ 752, 59)                EW(Li)
For each source separately: lithium minus its running median at the star's Gaia BP-RP colour (bins of
0.25 mag; 1.2 <= BP-RP <= 3.4, roughly 4500-3100 K with the modest reddening of these groups, where lithium
burns in a few Myr), sign flipped (positive = more depleted = older), divided by its robust spread (1.4826
MAD). The observed colour is used because GSP-Phot reddening is unreliable for these pre-main-sequence stars
(it puts their median intrinsic BP-RP at 0.9); the strata of the disc study use the observed colour too.
Upper limits are kept at their limit. The combined indicator is the mean over the sources a star has.
A source needs at least two colour bins with 8 stars for its baseline; Sacco et al., Hernandez et al.,
Sicilia-Aguilar et al. and Fang et al. match too few of these members (2-19 stars each) and drop out.
Briceno et al. 2007 (25 Ori, J/ApJ/661/1119) is left out: the CIDA catalogue repeats its values (33 of the
44 stars in common are identical), so it is not an independent measurement.
Stars: every member of the named groups in the phase-space frame (not only the isolated test stars), so
that the reliability is measured on as many stars as possible; dM exists only for the isolated stars.

Reliability = squared correlation with true age within the strata (group x colour x G, named groups);
every correlation is computed after removing stratum means, over the stars of the sample of the disc
study (isolated, named groups), with a star bootstrap for intervals. Fixed before looking:
  R1 test-retest  correlation between lithium measurements of the same star from two independent sources
                  (every pair of sources with at least 10 stars in common; Fisher-z mean weighted by n): the
                  reliability of a single lithium measurement, an upper bound on its reliability for age.
                  Added after seeing the pairs: the same restricted to equivalent widths (abundances from
                  GALAH and LAMOST rest on pipeline temperatures that are poor for cool young stars)
  R2 lower bound  if lithium and log g share only age, r(Li, log g)^2 <= rel_Li rel_logg, and rel_logg is at
                  most the log g test-retest (APOGEE, Kounkel et al. 2018, against independent spectra:
                  LAMOST and GALAH), so rel_Li >= r(Li, log g)^2 / test-retest(log g); likewise
                  rel_Li >= r(Li, dM)^2
  R3 triad        rel_Li = r(Li, log g) r(Li, dM) / r(log g, dM)
Then A0-A3 of phase_age.py are rerun with the combined lithium indicator. The share of the coupling
association that age can carry is rel* / rel_Li; its upper limit uses the upper end of rel* and the lower
end of the R2 bound.

    python scripts/phase_lithium.py   -> data/results_phase_lithium.json
"""
import io
import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import requests
from astropy.io.votable import parse_single_table
from astropy.table import Table, join, unique

from lodestar.paths import DATA, data

import disc_checks as dc
import disc_density as dd
import disc_ges as dg
import disc_specage as ds
import disc_spectra as dsp
import disc_validation as dv
import phase_age as pa

warnings.filterwarnings("ignore")
NAMED = dc.NAMED
COL_RANGE = (1.2, 3.4)
COL_BIN = 0.25
N_BOOT = 500
# name: (VizieR table, columns to fetch, lithium column, kind, constraints)
SOURCES = {
    "Dolan & Mathieu 2001": ("J/AJ/121/2124/table2", "RAJ2000,DEJ2000,EqWidLi,f_EqWidLi", "EqWidLi", "ew", {}),
    "Sacco et al. 2008": ("J/A+A/488/167/obs", "RAJ2000,DEJ2000,EW(Li),n_EW(Li)", "EW(Li)", "ew", {}),
    "Hernandez et al. 2014": ("J/ApJ/794/36/table4", "2MASS,EWLiI,f_EWLiI", "EWLiI", "ew", {}),
    "Sicilia-Aguilar et al. 2005": ("J/AJ/129/363/table1", "_RA,_DE,EW(Li),u_EW(Li)", "EW(Li)", "ew", {}),
    "Fang et al. 2009": ("J/A+A/504/461/YSOs", "RAJ2000,DEJ2000,EWLi", "EWLi", "ew", {}),
    "Hsu et al. 2012": ("J/ApJ/752/59/members", "RAJ2000,DEJ2000,EWLi", "EWLi", "ew", {}),
    "LAMOST MRS DR9": ("J/ApJS/271/58/table1", "Gaia,RAJ2000,DEJ2000,A(Li),Lim", "A(Li)", "abundance", {"RAJ2000": "75..92", "DEJ2000": "-14..16"}),
}


def log(*a):
    print(*a, flush=True)


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c], float), np.nan) if c in t.colnames else np.full(len(t), np.nan)


def fetch(name):
    src, cols, _, _, cons = SOURCES[name]
    f = Path(data("ref_li_" + "".join(ch for ch in name.lower() if ch.isalnum()) + ".ecsv"))
    if not f.exists():
        r = requests.get(dv.VIZ, params={"-source": src, "-out.max": "unlimited", "-out": cols, **cons}, timeout=900)
        r.raise_for_status()
        parse_single_table(io.BytesIO(r.content)).to_table().write(f, format="ascii.ecsv", overwrite=True)
    return Table.read(f)


def coords(t):
    """RA and Dec in degrees from whichever columns the table has (2MASS designation as a last resort)."""
    for a, b in (("_RA", "_DE"), ("RAJ2000", "DEJ2000")):
        if a in t.colnames:
            return np.asarray(t[a]), np.asarray(t[b])
    import re
    ra, de = [], []
    for x in np.asarray(t["_2MASS"]).astype(str):
        m = re.fullmatch(r"(\d{2})(\d{2})(\d{2})\.?(\d*)([+-])(\d{2})(\d{2})(\d{2})\.?(\d*)", x.strip())
        if not m:
            ra.append(np.nan); de.append(np.nan)
            continue
        h, mi, s, sf, sg, d, dm, dsec, dsf = m.groups()
        ra.append(15 * (int(h) + int(mi) / 60 + float(f"{s}.{sf or 0}") / 3600))
        de.append((-1 if sg == "-" else 1) * (int(d) + int(dm) / 60 + float(f"{dsec}.{dsf or 0}") / 3600))
    return np.array(ra), np.array(de)


def lithium_value(t, col):
    for c in (col, col.replace("(", "_").replace(")", "_")):
        if c in t.colnames:
            return fl(t, c)
    raise KeyError(col)


def residual_col(col, y):
    """Lithium depletion indicator of one source: minus the residual from its running median at BP-RP, scaled."""
    ok = np.isfinite(col) & np.isfinite(y) & (col >= COL_RANGE[0]) & (col <= COL_RANGE[1])
    if ok.sum() < 10:
        return np.full(len(y), np.nan)
    r = -ds.residual(col, y, ok, COL_BIN)
    if np.isfinite(r).sum() < 10:
        return np.full(len(y), np.nan)
    return r / (1.4826 * np.nanmedian(np.abs(r - np.nanmedian(r))))


def assemble():
    """Every member of the phase-space frame with every lithium source, the log g sources and (isolated stars) dM."""
    o = Table.read(data("phase_prototype_orion.ecsv"))["dr4_source_id", "grp_all"]
    o["group"] = np.asarray(o["grp_all"]).astype(str)
    o = join(o, Table.read(data("disc_env_orion.ecsv"))["dr4_source_id", "X", "Y", "Z", "G"], keys="dr4_source_id")
    m = Table.read(data("orion_dr4_match.ecsv"))["dr4_source_id", "dr3_source_id", "bp_rp"]
    m["dr4_source_id"] = np.ma.filled(np.ma.asarray(m["dr4_source_id"]).astype(np.int64), -1)
    m["dr3_source_id"] = np.ma.filled(np.ma.asarray(m["dr3_source_id"]).astype(np.int64), -1)
    o = join(o, unique(m[m["dr4_source_id"] > 0], keys="dr4_source_id"), keys="dr4_source_id", join_type="left")
    o = join(o, ds.sample()["dr4_source_id", "dM"], keys="dr4_source_id", join_type="left")
    o, _, _ = ds.attach(o)                                   # APOGEE log g (Kounkel et al. 2018) and CIDA lithium
    o, _ = dc.quiet(dsp.attach, o)                           # LAMOST and GALAH log g, GALAH [Li/Fe]
    G = dc.quiet(dg.ges)
    go = G[np.isin(G["cluster"], dg.ORION)]
    go = unique(go[np.argsort(-np.asarray(go["p3d"]))], keys="dr3_source_id", keep="first")
    o = join(o, go["dr3_source_id", "ewli"], keys="dr3_source_id", join_type="left")
    col = fl(o, "bp_rp")
    li = {"CIDA (Briceno et al. 2019)": residual_col(col, fl(o, "cv_li")),
          "Gaia-ESO DR5.1": residual_col(col, fl(o, "ewli")),
          "GALAH DR4": residual_col(col, fl(o, "galah_dr4_LiFe"))}
    for name, (_, _, licol, _, _) in SOURCES.items():
        t = fetch(name)
        ra, de = coords(t)
        i = dv.match(o, ra, de)
        v = np.full(len(o), np.nan)
        val = lithium_value(t, licol)
        k = (i >= 0) & np.isfinite(val)
        v[i[k]] = val[k]
        li[name] = residual_col(col, v)
    L = np.column_stack(list(li.values()))
    o["li_n"] = np.isfinite(L).sum(1)
    o["age_li_all"] = np.where(o["li_n"] > 0, np.nanmean(np.where(np.isfinite(L), L, np.nan), axis=1), np.nan)
    for j, name in enumerate(li):
        o[f"li|{name}"] = L[:, j]
    return o, list(li)


def within(v, lab):
    return pa.demean(v, lab)


def corr(a, b, lab, idx=None):
    """Correlation of a and b after removing stratum means, over the stars that have both."""
    k = np.isfinite(a) & np.isfinite(b)
    if idx is not None:
        sel = np.zeros(len(a), bool); sel[idx] = True
        k &= sel
    ii = np.flatnonzero(k) if idx is None else np.array([j for j in idx if k[j]])
    if len(ii) < 10:
        return np.nan, len(ii)
    da_, db_ = within(a[ii], lab[ii]), within(b[ii], lab[ii])
    kk = np.isfinite(da_) & np.isfinite(db_)
    if kk.sum() < 10 or np.std(da_[kk]) == 0 or np.std(db_[kk]) == 0:
        return np.nan, int(kk.sum())
    return float(np.corrcoef(da_[kk], db_[kk])[0, 1]), int(kk.sum())


def boot(fun, n, rng):
    vals = []
    for _ in range(N_BOOT):
        v = fun(rng.choice(n, n, replace=True))
        if np.isfinite(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if len(vals) > 50 else [np.nan, np.nan]


def reliability(o, lab, base, li_cols, rng):
    out = {}
    n = len(o)
    # R1: lithium test-retest over every pair of independent sources
    ew = ["CIDA (Briceno et al. 2019)", "Gaia-ESO DR5.1"] + [c for c in li_cols if c in SOURCES and SOURCES[c][3] == "ew"]
    X = {c: np.where(base, fl(o, f"li|{c}"), np.nan) for c in li_cols}

    def pooled(s, cols_):
        zs, ws = [], []
        for c1, c2 in itertools.combinations(cols_, 2):
            r, nn = corr(X[c1][s], X[c2][s], lab[s])
            if np.isfinite(r) and nn >= 10:
                zs.append(np.arctanh(np.clip(r, -0.999, 0.999)) * (nn - 3)); ws.append(nn - 3)
        return float(np.tanh(np.sum(zs) / np.sum(ws))) if ws else np.nan
    allidx = np.arange(n)
    out["R1_pairs"] = {}
    for c1, c2 in itertools.combinations(li_cols, 2):
        r, nn = corr(X[c1], X[c2], lab)
        if nn >= 10:
            out["R1_pairs"][f"{c1} | {c2}"] = dict(r=r, n=nn)
    out["R1_li_test_retest"] = dict(r=pooled(allidx, li_cols), n=int(sum(v["n"] for v in out["R1_pairs"].values())),
                                    ci=boot(lambda s: pooled(s, li_cols), n, rng))
    out["R1_li_test_retest_ew_only"] = dict(r=pooled(allidx, ew), n=int(sum(v["n"] for k_, v in out["R1_pairs"].items() if all(p in ew for p in k_.split(" | ")))),
                                            ci=boot(lambda s: pooled(s, ew), n, rng))
    # log g test-retest: APOGEE (Kounkel) against LAMOST and GALAH (independent spectra)
    other = np.nanmean(np.column_stack([fl(o, c) for c in ("lamost_m_logg", "lamost_k_logg", "galah_logg")]), axis=1)
    lg = np.where(base, fl(o, "age_logg"), np.nan)
    rg, ng = corr(lg, other, lab)
    out["logg_test_retest"] = dict(r=rg, n=ng, ci=boot(lambda s: corr(lg[s], other[s], lab[s])[0], n, rng))
    li = np.where(base, fl(o, "age_li_all"), np.nan)
    dm = np.where(base, fl(o, "dM"), np.nan)
    for nm, (x, y) in {"li_logg": (li, lg), "li_dM": (li, dm), "logg_dM": (lg, dm)}.items():
        r, nn = corr(x, y, lab)
        out[f"r_{nm}"] = dict(r=r, n=nn, ci=boot(lambda s, x=x, y=y: corr(x[s], y[s], lab[s])[0], n, rng))

    # R2: lower bounds on rel_Li
    def lb_logg(s):
        rl, _ = corr(li[s], lg[s], lab[s])
        tr, _ = corr(lg[s], other[s], lab[s])
        return max(rl, 0) ** 2 / tr if np.isfinite(rl) and np.isfinite(tr) and tr > 0 else np.nan

    def lb_dm(s):
        rl, _ = corr(li[s], dm[s], lab[s])
        return max(rl, 0) ** 2 if np.isfinite(rl) else np.nan
    out["R2_lower_bound_logg"] = dict(value=lb_logg(allidx), ci=boot(lb_logg, n, rng))
    out["R2_lower_bound_dM"] = dict(value=lb_dm(allidx), ci=boot(lb_dm, n, rng))

    # R3: triad on the stars with all three
    def tri(s):
        k = np.isfinite(li[s]) & np.isfinite(lg[s]) & np.isfinite(dm[s])
        ss = s[k]
        r12, _ = corr(li[ss], lg[ss], lab[ss])
        r13, _ = corr(li[ss], dm[ss], lab[ss])
        r23, _ = corr(lg[ss], dm[ss], lab[ss])
        return r12 * r13 / r23 if np.isfinite(r23) and abs(r23) > 1e-3 else np.nan
    k3 = np.isfinite(li) & np.isfinite(lg) & np.isfinite(dm)
    out["R3_triad"] = dict(value=tri(allidx), n=int(k3.sum()), ci=boot(tri, n, rng))
    return out


def main():
    rng = np.random.default_rng(23)
    o, li_cols = assemble()
    g = np.asarray(o["group"]).astype(str)
    lab = pa.labels(g, fl(o, "bp_rp"), fl(o, "G"))
    base = np.isin(g, NAMED)
    out = {"config": dict(COL_RANGE=COL_RANGE, COL_BIN=COL_BIN, N_BOOT=N_BOOT, sources=list(li_cols))}
    out["coverage"] = {c: int((base & np.isfinite(fl(o, f"li|{c}"))).sum()) for c in li_cols}
    out["coverage"]["any lithium"] = int((base & np.isfinite(fl(o, "age_li_all"))).sum())
    out["coverage"]["two or more sources"] = int((base & (np.asarray(o["li_n"]) >= 2)).sum())
    out["coverage"]["lithium and APOGEE log g"] = int((base & np.isfinite(fl(o, "age_li_all")) & np.isfinite(fl(o, "age_logg"))).sum())
    out["coverage"]["CIDA only, before"] = int((base & np.isfinite(fl(o, "age_li"))).sum())
    log("== lithium coverage among the members of the named groups (lithium-burning colours)")
    for c, v in out["coverage"].items():
        log(f"   {c:32s} {v:5d}")
    log("\n== reliability within the disc strata")
    rel = reliability(o, lab, base, li_cols, rng)
    out["reliability"] = rel
    f = lambda d: f"{d['r']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}] (n {d['n']})"
    for k_, v in rel["R1_pairs"].items():
        log(f"      pair {k_:58s} r {v['r']:+.2f} (n {v['n']})")
    log(f"   R1 lithium test-retest, all independent pairs     {f(rel['R1_li_test_retest'])}   upper bound on rel_Li")
    log(f"   R1 equivalent widths only (added after looking)   {f(rel['R1_li_test_retest_ew_only'])}")
    log(f"   log g test-retest (APOGEE vs LAMOST/GALAH)       {f(rel['logg_test_retest'])}")
    log(f"   r(Li, log g) {f(rel['r_li_logg'])}; r(Li, dM) {f(rel['r_li_dM'])}; r(log g, dM) {f(rel['r_logg_dM'])}")
    log(f"   R2 lower bound on rel_Li from log g: {rel['R2_lower_bound_logg']['value']:.3f} [{rel['R2_lower_bound_logg']['ci'][0]:.3f}, {rel['R2_lower_bound_logg']['ci'][1]:.3f}]; "
        f"from dM: {rel['R2_lower_bound_dM']['value']:.3f} [{rel['R2_lower_bound_dM']['ci'][0]:.3f}, {rel['R2_lower_bound_dM']['ci'][1]:.3f}]")
    log(f"   R3 triad rel_Li: {rel['R3_triad']['value']:.3f} [{rel['R3_triad']['ci'][0]:.3f}, {rel['R3_triad']['ci'][1]:.3f}] (n {rel['R3_triad']['n']})")
    # A0-A3 with the combined lithium indicator, on the test stars of the disc study
    log("\n== A0-A3 of phase_age.py with the combined lithium indicator")
    t = pa.test_stars()
    t = join(t, o["dr4_source_id", "age_li_all", "li_n"], keys="dr4_source_id", join_type="left")
    labt, keep = dc.quiet(dd.strata, t, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    y = np.asarray(t["disc"], int)
    baset = keep & np.isfinite(fl(t, "lam_c_group")) & np.isfinite(fl(t, "lam_c_group_res"))
    res = pa.analyse(t, labt, y, baset, "Li (all sources)", "age_li_all", rng)
    out["tests"] = res
    out["share"] = {}
    lo = max(rel["R2_lower_bound_logg"]["ci"][0], rel["R2_lower_bound_dM"]["ci"][0])
    for cname in pa.COUPLING:
        r = res.get(cname)
        if not r:
            continue
        rs, rci = r["A3_rel_needed"], r["A3_rel_needed_ci"]
        tri = rel["R3_triad"]["value"]
        d = dict(rel_needed=rs, rel_needed_ci=rci, rel_li_lower=lo, rel_li_triad=tri,
                 share_triad=float(rs / tri) if np.isfinite(tri) and tri > 0 else None,
                 share_upper=float(rci[1] / lo) if rci and lo > 0 else None)
        out["share"][cname] = d
        log(f"   coupling {cname}: rel* {rs:+.3f} [{rci[0]:+.3f}, {rci[1]:+.3f}]; rel_Li lower bound {lo:.3f}, triad {tri:.3f} -> share "
            + (f"{d['share_triad']:+.2f}" if d["share_triad"] is not None else "n/a") + " (triad), at most "
            + (f"{d['share_upper']:.2f}" if d["share_upper"] is not None else "unbounded (no lower bound above 0)"))
    (DATA / "results_phase_lithium.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
