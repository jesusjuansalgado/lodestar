"""
Positive control in Cygnus OB2 (docs/positive_control_plan.md): do the disk study's statistics recover the published
fall of the disk fraction with FUV flux (Guarcello et al. 2016, 2023)?

Data
  members  Guarcello et al. 2023 (J/ApJS/269/9 table A1), Class = member (Kashyap et al. 2023); per-star Mass, logAge
  disks    their Disk tag (Guarcello et al. 2013 classes): disk = any tag; no disk = no tag with IRAC 3.6 and 4.5 um
           magnitudes; otherwise undecided
  O/B      Wright et al. 2015 (J/MNRAS/449/741 census): logL, logT of 167 massive stars
Quantities
  G0       sum over massive stars of L_FUV / (4 pi r^2) / 1.6e-3 erg/s/cm^2, r projected at 1.4 kpc (floor 0.01 pc),
           L_FUV = L x blackbody fraction between 6 and 13.6 eV
  Lambda*  LODESTAR 2D on projected positions of all members; k = 4, 8, 16, 32; q = 0.01; qref = 0.75;
           k_bg = half the members rounded to 50
  sample   decided members with 0.5 <= M < 3 Msun; strata = mass bins [0.5, 0.8, 1.2, 2.0, 3.0); 0.25-degree sky blocks
Tests
  P1  odds of a disk per dex of G0 (stratified logistic), 95% interval from 2000 block resamples; detected if < 1
  P2  leave-one-block-out gain of log G0 over strata only; 95% interval from 2000 resamples of block contributions;
      detected if the gain and the lower limit are > 0
  P3  P1 with log age added (members with an age)
  reported: Lambda* alone, Lambda* with log G0, log age alone, Spearman correlations; dry run of P1 and P2 on 200
  shuffles of the disk labels within strata (300 resamples each)

    python scripts/positive_control.py             -> data/results_positive_control.json
    python scripts/positive_control.py published   second control, on the sample of Guarcello et al. (2016):
                                                   the 2013 infrared-selected disks plus the X-ray members
                                                   -> data/results_positive_control_published.json
    python scripts/positive_control.py completeness  the published sample corrected for the spatial completeness
                                                   of the X-ray and infrared censuses
                                                   -> data/results_positive_control_completeness.json
    python scripts/positive_control.py inject      third control: a known FUV effect injected into Orion's real
                                                   stars -> data/results_positive_control_inject.json
"""
import json
import warnings

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from scipy.integrate import quad
from scipy.stats import spearmanr

from lodestar import lodestar
from lodestar.paths import DATA

import taurus_discs as td

warnings.filterwarnings("ignore")
D_PC = 1400.0
R_FLOOR_PC = 0.01
HABING = 1.6e-3
LSUN = 3.828e33
PC_CM = 3.0857e18
MASS_EDGES = (0.5, 0.8, 1.2, 2.0, 3.0)
BLOCK_DEG = 0.25
K, Q, QREF = (4, 8, 16, 32), 0.01, 0.75
N_BOOT, N_SHUF, N_BOOT_DRY = 2000, 200, 300
SEED = 2026


def log(*a):
    print(*a, flush=True)


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c]).astype(float), np.nan)


def fuv_fraction(T):
    """Fraction of a blackbody's bolometric flux emitted between 6 and 13.6 eV."""
    kT = 8.617333e-5 * T
    f = lambda x: x ** 3 / np.expm1(x)
    return 15 / np.pi ** 4 * quad(f, 6.0 / kT, 13.6 / kT)[0]


def load():
    t = td.viz("J/ApJS/269/9/tablea1", "ID,RAJ2000,DEJ2000,Class,Av,Mass,logAge,Disk,3.6mag,4.5mag",
               "guarcello2023_cygob2_members")
    t = t[np.asarray(t["Class"]).astype(str) == "member"]
    w = td.viz("J/MNRAS/449/741/census", "RAJ2000,DEJ2000,SpType,Schulte,AV,logL,logT,M1,Age1", "wright2015_cygob2_massive")
    return t, w


def positions(ra, dec, ra0, dec0):
    c = SkyCoord(ra * u.deg, dec * u.deg)
    off = c.transform_to(SkyCoord(ra0 * u.deg, dec0 * u.deg).skyoffset_frame())
    return np.column_stack([off.lon.rad, off.lat.rad]) * D_PC


def g0(P, Pm, lfuv):
    r = np.hypot(P[:, None, 0] - Pm[None, :, 0], P[:, None, 1] - Pm[None, :, 1])
    r = np.maximum(r, R_FLOOR_PC) * PC_CM
    return (lfuv[None, :] / (4 * np.pi * r ** 2)).sum(1) / HABING


def design(cols, lab):
    return np.column_stack(cols + [(lab == L).astype(float) for L in np.unique(lab)])


def fit(X, y, n_iter=50):
    b = np.zeros(X.shape[1])
    for _ in range(n_iter):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p) - 1e-6 * b)
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
    cov = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(X.shape[1]))
    return b, np.sqrt(np.diag(cov))


def informative(lab, y):
    keep = np.zeros(len(lab), bool)
    for L in np.unique(lab):
        m = lab == L
        if m.sum() >= 10 and 0 < y[m].sum() < m.sum():
            keep |= m
    return keep


def odds(y, cols, lab, blk, rng, n_boot, scale=None):
    """Coefficient of the first column (per unit, or per sd if scale='sd'), model and block-bootstrap intervals."""
    keep = informative(lab, y)
    y, lab, blk = y[keep], lab[keep], blk[keep]
    cols = [c[keep] for c in cols]
    if scale == "sd":
        cols = [(c - c.mean()) / c.std() for c in cols]
    b, e = fit(design(cols, lab), y)
    out = dict(n=int(keep.sum()), n_disk=int(y.sum()), n_blocks=int(len(np.unique(blk))), odds=float(np.exp(b[0])),
               ci_model=[float(np.exp(b[0] - 1.96 * e[0])), float(np.exp(b[0] + 1.96 * e[0]))])
    if len(cols) > 1:
        out["odds_other"] = [float(np.exp(x)) for x in b[1:len(cols)]]
    ub = np.unique(blk)
    by = {x: np.flatnonzero(blk == x) for x in ub}
    bs = []
    for _ in range(n_boot):
        ii = np.concatenate([by[x] for x in rng.choice(ub, len(ub), replace=True)])
        k = informative(lab[ii], y[ii])
        if k.sum() < 20:
            continue
        bb, _ = fit(design([c[ii][k] for c in cols], lab[ii][k]), y[ii][k])
        bs.append(bb[0])
    out["ci_block"] = [float(np.exp(np.percentile(bs, 2.5))), float(np.exp(np.percentile(bs, 97.5)))]
    return out


def loglik(X, y, b):
    p = np.clip(1 / (1 + np.exp(-np.clip(X @ b, -30, 30))), 1e-12, 1 - 1e-12)
    return y * np.log(p) + (1 - y) * np.log(1 - p)


def lobo(y, x, lab, blk, rng, n_boot):
    """Leave-one-block-out gain of x over strata only."""
    keep = informative(lab, y)
    y, x, lab, blk = y[keep], x[keep], lab[keep], blk[keep]
    levels = np.unique(lab)
    D = lambda m, with_x: np.column_stack(([x[m]] if with_x else []) + [(lab[m] == L).astype(float) for L in levels])
    contrib = {}
    for bk in np.unique(blk):
        te, tr = blk == bk, blk != bk
        b1, _ = fit(D(tr, True), y[tr])
        b0, _ = fit(D(tr, False), y[tr])
        contrib[bk] = float(np.sum(loglik(D(te, True), y[te], b1)) - np.sum(loglik(D(te, False), y[te], b0)))
    c = np.array(list(contrib.values()))
    bs = [c[rng.integers(0, len(c), len(c))].sum() for _ in range(n_boot)]
    return dict(gain=float(c.sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n_blocks=len(c))


def main():
    rng = np.random.default_rng(SEED)
    t, w = load()
    ra, dec = fl(t, "RAJ2000"), fl(t, "DEJ2000")
    ra0, dec0 = float(np.median(ra)), float(np.median(dec))
    P = positions(ra, dec, ra0, dec0)
    ok_m = np.isfinite(fl(w, "logL")) & np.isfinite(fl(w, "logT"))
    cm = SkyCoord(np.asarray(w["RAJ2000"]).astype(str), np.asarray(w["DEJ2000"]).astype(str), unit=(u.hourangle, u.deg))
    Pm = positions(cm.ra.deg[ok_m], cm.dec.deg[ok_m], ra0, dec0)
    lfuv = np.array([10 ** l * LSUN * fuv_fraction(10 ** T) for l, T in zip(fl(w, "logL")[ok_m], fl(w, "logT")[ok_m])])
    G0 = g0(P, Pm, lfuv)
    kbg = int(round(len(t) / 2 / 50) * 50)
    lam = lodestar(P, k=K, k_bg=kbg, q=Q, qref=QREF).Lambda_star
    tag = np.ma.filled(np.ma.asarray(t["Disk"]).astype(str), "").astype(str)
    irac = np.isfinite(fl(t, "_3.6mag")) & np.isfinite(fl(t, "_4.5mag"))
    disk = tag != ""
    decided = disk | irac
    mass = fl(t, "Mass")
    sample = decided & (mass >= MASS_EDGES[0]) & (mass < MASS_EDGES[-1])
    lab = np.digitize(mass, MASS_EDGES).astype(str)
    gal = SkyCoord(ra * u.deg, dec * u.deg).galactic
    blk = np.char.add(np.floor(gal.l.deg / BLOCK_DEG).astype(int).astype(str),
                      np.char.add(":", np.floor(gal.b.deg / BLOCK_DEG).astype(int).astype(str)))
    la = fl(t, "logAge")
    s = sample
    y = disk[s].astype(float)
    lg = np.log10(G0[s])
    out = dict(config=dict(D_PC=D_PC, R_FLOOR_PC=R_FLOOR_PC, MASS_EDGES=MASS_EDGES, BLOCK_DEG=BLOCK_DEG, kbg=kbg,
                           N_BOOT=N_BOOT, SEED=SEED),
               counts=dict(members=len(t), massive_stars=int(ok_m.sum()), disk_tagged=int(disk.sum()),
                           decided=int(decided.sum()), sample=int(s.sum()), sample_disks=int(y.sum()),
                           sample_with_age=int(np.sum(s & np.isfinite(la)))),
               log_g0_pct_5_50_95=[float(x) for x in np.percentile(lg, [5, 50, 95])])
    log(f"Cygnus OB2: {len(t)} members, {int(ok_m.sum())} massive stars; sample {int(s.sum())} with {int(y.sum())} disks; "
        f"log G0 5/50/95%: {out['log_g0_pct_5_50_95']}")
    out["P1"] = odds(y, [lg], lab[s], blk[s], rng, N_BOOT)
    out["P2"] = lobo(y, lg, lab[s], blk[s], rng, N_BOOT)
    a = s & np.isfinite(la)
    out["P3"] = odds(disk[a].astype(float), [np.log10(G0[a]), la[a]], lab[a], blk[a], rng, N_BOOT)
    out["lambda_alone"] = odds(y, [lam[s]], lab[s], blk[s], rng, N_BOOT, scale="sd")
    z = (lam[s] - lam[s].mean()) / lam[s].std()
    out["lambda_with_g0"] = odds(y, [z, lg], lab[s], blk[s], rng, N_BOOT)
    out["age_alone"] = odds(disk[a].astype(float), [la[a]], lab[a], blk[a], rng, N_BOOT)
    out["spearman"] = dict(g0_lambda=float(spearmanr(lg, lam[s]).statistic),
                           g0_age=float(spearmanr(np.log10(G0[a]), la[a]).statistic))
    out["detected"] = dict(P1=out["P1"]["ci_block"][1] < 1, P2=out["P2"]["gain"] > 0 and out["P2"]["ci"][0] > 0,
                           P3=out["P3"]["ci_block"][1] < 1)
    for k in ("P1", "P3", "lambda_alone", "lambda_with_g0", "age_alone"):
        r = out[k]
        log(f"  {k:15s} n {r['n']} ({r['n_disk']} disks, {r['n_blocks']} blocks): odds {r['odds']:.3f} model "
            f"[{r['ci_model'][0]:.3f}, {r['ci_model'][1]:.3f}] block [{r['ci_block'][0]:.3f}, {r['ci_block'][1]:.3f}]"
            + (f"  other terms {np.round(r['odds_other'], 3).tolist()}" if "odds_other" in r else ""))
    log(f"  P2 held-out gain {out['P2']['gain']:+.2f} [{out['P2']['ci'][0]:+.2f}, {out['P2']['ci'][1]:+.2f}] over "
        f"{out['P2']['n_blocks']} blocks; Spearman log G0 vs Lambda* {out['spearman']['g0_lambda']:+.2f}, vs log age "
        f"{out['spearman']['g0_age']:+.2f}; detected {out['detected']}")
    # dry run
    hits = {"P1": 0, "P2": 0}
    rs = np.random.default_rng(SEED + 1)
    labs = lab[s]
    for _ in range(N_SHUF):
        ysh = y.copy()
        for L in np.unique(labs):
            m = np.flatnonzero(labs == L)
            ysh[m] = rs.permutation(ysh[m])
        r1 = odds(ysh, [lg], labs, blk[s], rs, N_BOOT_DRY)
        r2 = lobo(ysh, lg, labs, blk[s], rs, N_BOOT_DRY)
        hits["P1"] += r1["ci_block"][1] < 1
        hits["P2"] += r2["gain"] > 0 and r2["ci"][0] > 0
    out["dry_run"] = {k: v / N_SHUF for k, v in hits.items()}
    log(f"  dry run ({N_SHUF} shuffles): detection rate P1 {out['dry_run']['P1']:.3f}, P2 {out['dry_run']['P2']:.3f}")
    (DATA / "results_positive_control.json").write_text(json.dumps(out, indent=1))
    log("wrote data/results_positive_control.json")


def massive_fuv(w, ra0, dec0):
    ok = np.isfinite(fl(w, "logL")) & np.isfinite(fl(w, "logT"))
    cm = SkyCoord(np.asarray(w["RAJ2000"]).astype(str), np.asarray(w["DEJ2000"]).astype(str), unit=(u.hourangle, u.deg))
    Pm = positions(cm.ra.deg[ok], cm.dec.deg[ok], ra0, dec0)
    lfuv = np.array([10 ** l * LSUN * fuv_fraction(10 ** T) for l, T in zip(fl(w, "logL")[ok], fl(w, "logT")[ok])])
    return Pm, lfuv, cm


def blocks(ra, dec):
    gal = SkyCoord(ra * u.deg, dec * u.deg).galactic
    return np.char.add(np.floor(gal.l.deg / BLOCK_DEG).astype(int).astype(str),
                       np.char.add(":", np.floor(gal.b.deg / BLOCK_DEG).astype(int).astype(str)))


J_EDGES = (-99.0, 13.0, 14.0, 15.0, 16.0, 17.0)


def published():
    """Second control (plan section "Second control: the published sample")."""
    rng = np.random.default_rng(SEED + 10)
    x = td.viz("J/ApJS/269/9/tablea1", "ID,RAJ2000,DEJ2000,Class,Mass,logAge,Disk,Jmag,3.6mag,4.5mag",
               "guarcello2023_cygob2_full")
    x = x[np.asarray(x["Class"]).astype(str) == "member"]
    g13 = td.viz("J/ApJ/773/135/catalog", "ID,RAJ2000,DEJ2000,JmagU,HmagU,KmagU,[3.6],[4.5],nS,alpha,Class",
                 "guarcello2013_cygob2_disks")
    _, w = load()
    xra, xdec = fl(x, "RAJ2000"), fl(x, "DEJ2000")
    ra0, dec0 = float(np.median(xra)), float(np.median(xdec))
    Pm, lfuv, cm = massive_fuv(w, ra0, dec0)
    cx, cg = SkyCoord(xra * u.deg, xdec * u.deg), SkyCoord(fl(g13, "RAJ2000") * u.deg, fl(g13, "DEJ2000") * u.deg)
    # X-ray member <-> 2013 disk counterparts within 1 arcsec
    i_g, d_g, _ = cx.match_to_catalog_sky(cg)
    x_has_g13 = d_g.arcsec < 1.0
    i_x, d_x, _ = cg.match_to_catalog_sky(cx)
    g13_in_x = d_x.arcsec < 1.0
    _, d_m, _ = cx.match_to_catalog_sky(cm)
    massive = d_m.arcsec < 1.0
    tag = np.ma.filled(np.ma.asarray(x["Disk"]).astype(str), "").astype(str) != ""
    mass = fl(x, "Mass")
    # rows: all 2013 disks, plus X-ray members not matched to a 2013 disk
    xr = ~x_has_g13
    keep_x = xr & ~(massive | (mass >= 3.0))
    Jx = fl(x, "Jmag")
    Jg = fl(g13, "JmagU")
    Jg = np.where(g13_in_x & np.isfinite(Jx[i_x]), Jx[i_x], Jg)
    ra = np.concatenate([fl(g13, "RAJ2000"), xra[keep_x]])
    dec = np.concatenate([fl(g13, "DEJ2000"), xdec[keep_x]])
    J = np.concatenate([Jg, Jx[keep_x]])
    y = np.concatenate([np.ones(len(g13)), tag[keep_x].astype(float)])
    src = np.concatenate([np.where(g13_in_x, "IR+X", "IR"), np.full(keep_x.sum(), "X")])
    G0 = g0(positions(ra, dec, ra0, dec0), Pm, lfuv)
    lg = np.log10(G0)
    blk = blocks(ra, dec)
    lab = np.digitize(J, J_EDGES).astype(str)
    out = dict(config=dict(J_EDGES=J_EDGES, match_arcsec=1.0, SEED=SEED + 10),
               counts=dict(g13_disks=len(g13), g13_in_xray=int(g13_in_x.sum()), xray_members=len(x),
                           xray_tagged=int(tag.sum()), xray_not_in_g13=int(xr.sum()),
                           xray_removed_massive_or_ge3=int(np.sum(xr & (massive | (mass >= 3.0)))),
                           xray_diskless_used=int(np.sum(keep_x & ~tag)), xray_tagged_not_in_g13=int(np.sum(keep_x & tag))))
    log(f"published sample: {out['counts']}")
    for name, jmax in (("J<=16", 16.0), ("J<=17", 17.0), ("J<=15", 15.0)):
        s = np.isfinite(J) & (J <= jmax)
        q = np.percentile(lg[s], [0, 20, 40, 60, 80, 100])
        frac = [float(y[s & (lg >= q[i]) & (lg <= q[i + 1])].mean()) for i in range(5)]
        r = dict(n=int(s.sum()), n_disk=int(y[s].sum()), frac_by_g0_quintile=frac,
                 P1=odds(y[s], [lg[s]], lab[s], blk[s], rng, N_BOOT),
                 P2=lobo(y[s], lg[s], lab[s], blk[s], rng, N_BOOT))
        r["detected"] = dict(P1=r["P1"]["ci_block"][1] < 1, P2=r["P2"]["gain"] > 0 and r["P2"]["ci"][0] > 0)
        out[name] = r
        log(f"  {name}: n {r['n']} ({r['n_disk']} disks); disk fraction by G0 quintile {np.round(frac, 3).tolist()}; "
            f"P1 {r['P1']['odds']:.3f} block [{r['P1']['ci_block'][0]:.3f}, {r['P1']['ci_block'][1]:.3f}]; "
            f"P2 {r['P2']['gain']:+.1f} [{r['P2']['ci'][0]:+.1f}, {r['P2']['ci'][1]:+.1f}]; detected {r['detected']}")
    # S1: X-ray detection of the 2013 disks (J <= 16) against G0
    sg = np.isfinite(Jg) & (Jg <= 16.0)
    lgg = lg[:len(g13)]
    det = g13_in_x.astype(float)
    labg = np.digitize(Jg, J_EDGES).astype(str)
    q = np.percentile(lgg[sg], [0, 20, 40, 60, 80, 100])
    out["S1"] = dict(odds=odds(det[sg], [lgg[sg]], labg[sg], blk[:len(g13)][sg], rng, N_BOOT),
                     frac_by_g0_quintile=[float(det[sg & (lgg >= q[i]) & (lgg <= q[i + 1])].mean()) for i in range(5)])
    # S2: X-ray members only (tagged or not), J <= 16, J strata
    xs = keep_x | (x_has_g13 & ~massive & ~(mass >= 3.0))
    yx = tag.astype(float)
    lgx = np.log10(g0(positions(xra, xdec, ra0, dec0), Pm, lfuv))
    s2 = xs & np.isfinite(Jx) & (Jx <= 16.0)
    labx = np.digitize(Jx, J_EDGES).astype(str)
    out["S2"] = odds(yx[s2], [lgx[s2]], labx[s2], blocks(xra, xdec)[s2], rng, N_BOOT)
    log(f"  S1 X-ray detection of 2013 disks per dex of G0: {out['S1']['odds']['odds']:.3f} block "
        f"[{out['S1']['odds']['ci_block'][0]:.3f}, {out['S1']['odds']['ci_block'][1]:.3f}]; by quintile "
        f"{np.round(out['S1']['frac_by_g0_quintile'], 3).tolist()}")
    log(f"  S2 X-ray members only, J <= 16: odds per dex {out['S2']['odds']:.3f} block "
        f"[{out['S2']['ci_block'][0]:.3f}, {out['S2']['ci_block'][1]:.3f}] ({out['S2']['n']} stars, {out['S2']['n_disk']} disks)")
    # dry run on the primary sample
    s = np.isfinite(J) & (J <= 16.0)
    hits = {"P1": 0, "P2": 0}
    rs = np.random.default_rng(SEED + 11)
    for _ in range(N_SHUF):
        ysh = y[s].copy()
        for L in np.unique(lab[s]):
            m = np.flatnonzero(lab[s] == L)
            ysh[m] = rs.permutation(ysh[m])
        r1 = odds(ysh, [lg[s]], lab[s], blk[s], rs, N_BOOT_DRY)
        r2 = lobo(ysh, lg[s], lab[s], blk[s], rs, N_BOOT_DRY)
        hits["P1"] += r1["ci_block"][1] < 1
        hits["P2"] += r2["gain"] > 0 and r2["ci"][0] > 0
    out["dry_run"] = {k: v / N_SHUF for k, v in hits.items()}
    log(f"  dry run: P1 {out['dry_run']['P1']:.3f}, P2 {out['dry_run']['P2']:.3f}")
    (DATA / "results_positive_control_published.json").write_text(json.dumps(out, indent=1))
    log("wrote data/results_positive_control_published.json")


INJ_R = (0.57, 0.3, 0.15)
N_INJ = 20
N_REP_INJ = 5


def orion_sets():
    """Orion-L and Orion-K of the unified model, restricted to stars with an Anania et al. (2026) FUV flux;
    log10 G0 is carried in the fuv_dose column (the unified model standardises it)."""
    import disc_fuv as dfu
    from astropy.table import Table, join, unique
    from lodestar.paths import data
    U = Table.read(data("unified_inputs.ecsv"))
    m = Table.read(data("orion_dr4_match.ecsv"))["dr3_source_id", "dr4_source_id"]
    m = m[~np.ma.getmaskarray(np.ma.asarray(m["dr3_source_id"]))]
    m = unique(Table({"dr3_source_id": np.asarray(m["dr3_source_id"], np.int64),
                      "dr4_source_id": np.asarray(m["dr4_source_id"], np.int64)}), keys="dr4_source_id")
    f = dfu.fuv_table()
    ff = unique(Table({"dr3_source_id": np.asarray(f["GaiaDR3"], np.int64), "ffuv": fl(f, "FFUV")}), keys="dr3_source_id")
    out = {}
    for name in ("Orion-L", "Orion-K"):
        t = U[np.asarray(U["set"]).astype(str) == name]
        t = join(join(t, m, keys="dr4_source_id"), ff, keys="dr3_source_id")
        g = fl(t, "ffuv")
        t = t[np.isfinite(g) & (g > 0)]
        t["fuv_dose"] = np.log10(fl(t, "ffuv"))
        out[name] = t
    return out


def thin(t, R, rng):
    """Remove disks so that the odds of a disk fall by R per dex of G0 above the sample minimum."""
    y = np.asarray(t["disc"], int).copy()
    x = np.asarray(t["fuv_dose"], float)
    key = np.char.add(np.asarray(t["group"]).astype(str), np.asarray(t["cbin"]).astype(str))
    p = np.zeros(len(t))
    for k in np.unique(key):
        i = key == k
        p[i] = y[i].mean()
    p = np.clip(p, 1e-6, 0.99)
    lp = np.log(p / (1 - p)) + np.log(R) * (x - x.min())
    keep = rng.random(len(t)) < (1 / (1 + np.exp(-lp))) / p
    y[(y == 1) & ~keep] = 0
    return y


def _model_g():
    """Model G = model A + log10 G0 (carried in fuv_dose); set before the worker pool is started."""
    import disc_unified_model as um
    um.TERMS["G"] = ("fuv_dose",)
    return um


def detect(TL, TK, pool, seed, rng):
    um = _model_g()
    dl, dk = um.DataSet(TL, "Orion-L"), um.DataSet(TK, "Orion-K")
    sp = um.spatial(dl, ("A", "G", "B"), N_REP_INJ, seed, pool)
    c1, c2 = um.compare(sp, "A", "G"), um.compare(sp, "A", "B")
    L = um.loso(dk, ("A", "G"), pool)
    c3 = um.compare(L, "A", "G", dk, rng)
    ff = um.full_fit(dl, "G")
    sd = float(dl.sd["fuv_dose"])
    b, e = ff["beta_per_sd"]["fuv_dose"], ff["beta_se"]["fuv_dose"]
    odds = [float(np.exp(b / sd)), float(np.exp((b - 1.96 * e) / sd)), float(np.exp((b + 1.96 * e) / sd))]
    return dict(n_disk_L=int(dl.y.sum()), n_disk_K=int(dk.y.sum()),
                D1=dict(delta=c1["delta"], se=c1["se"], hit=bool(c1["delta"] > 2 * c1["se"])),
                D2=dict(delta=c2["delta"], se=c2["se"], hit=bool(c2["delta"] > 2 * c2["se"])),
                D3=dict(delta=c3["delta"], se=c3["se"], boot_ci=c3["boot_ci"],
                        hit=bool(c3["delta"] > 2 * c3["se"] and c3["boot_ci"][0] > 0)),
                D4=dict(odds_per_dex=odds, hit=bool(odds[2] < 1)))


def inject():
    from multiprocessing import Pool
    rng = np.random.default_rng(SEED + 20)
    S = orion_sets()
    TL, TK = S["Orion-L"], S["Orion-K"]
    out = dict(config=dict(R=INJ_R, N_INJ=N_INJ, N_REP=N_REP_INJ, SEED=SEED + 20),
               samples={k: dict(n=len(v), disks=int(np.sum(v["disc"])),
                                log_g0_pct_5_50_95=[float(x) for x in np.percentile(np.asarray(v["fuv_dose"]), [5, 50, 95])])
                        for k, v in S.items()})
    log(f"samples: {out['samples']}")
    _model_g()
    with Pool(4) as pool:
        out["observed"] = detect(TL, TK, pool, 1, rng)
        log(f"  observed: {out['observed']}")
        for R in INJ_R:
            runs = []
            for i in range(N_INJ):
                a, b = TL.copy(), TK.copy()
                a["disc"], b["disc"] = thin(a, R, rng), thin(b, R, rng)
                runs.append(detect(a, b, pool, 100 + i, rng))
            summ = {d: float(np.mean([r[d]["hit"] for r in runs])) for d in ("D1", "D2", "D3", "D4")}
            out[f"R={R}"] = dict(runs=runs, detection_rate=summ,
                                 median_odds_per_dex=float(np.median([r["D4"]["odds_per_dex"][0] for r in runs])),
                                 median_disks_L=float(np.median([r["n_disk_L"] for r in runs])),
                                 median_gain_D1=float(np.median([r["D1"]["delta"] for r in runs])),
                                 median_gain_D2=float(np.median([r["D2"]["delta"] for r in runs])))
            log(f"  R = {R}: detection {summ}; median recovered odds/dex {out[f'R={R}']['median_odds_per_dex']:.2f}; "
                f"median disks left (Orion-L) {out[f'R={R}']['median_disks_L']:.0f}; median gains D1 "
                f"{out[f'R={R}']['median_gain_D1']:+.2f}, D2 {out[f'R={R}']['median_gain_D2']:+.2f}")
    (DATA / "results_positive_control_inject.json").write_text(json.dumps(out, indent=1))
    log("wrote data/results_positive_control_inject.json")


# ------------------------------------------------------------------ fourth step: completeness-corrected test

def fit_w(X, y, w, n_iter=60):
    b = np.zeros(X.shape[1])
    for _ in range(n_iter):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        H = X.T @ (X * (w * p * (1 - p))[:, None]) + 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (w * (y - p)) - 1e-6 * b)
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b


def sky_deg(ra, dec):
    try:
        return np.asarray(ra, float), np.asarray(dec, float)
    except (TypeError, ValueError):
        c = SkyCoord(np.asarray(ra).astype(str), np.asarray(dec).astype(str), unit=(u.hourangle, u.deg))
        return c.ra.deg, c.dec.deg


def completeness():
    """Plan section "Fourth step: the Cygnus OB2 decline corrected for completeness"."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(SEED + 30)
    x = td.viz("J/ApJS/269/9/tablea1", "ID,[WDG2023],RAJ2000,DEJ2000,Class,Mass,Disk,Jmag,3.6mag,4.5mag,FXfull",
               "guarcello2023_cygob2_fx")
    x = x[np.asarray(x["Class"]).astype(str) == "member"]
    g13 = td.viz("J/ApJ/773/135/catalog", "ID,RAJ2000,DEJ2000,JmagU,HmagU,KmagU,[3.6],[4.5],nS,alpha,Class",
                 "guarcello2013_cygob2_disks")
    xs = td.viz("J/ApJS/269/7/table2", "Number,RAJ2000,DEJ2000,NCntFull,FluxFull", "wright2023_cygob2_xray")
    _, w = load()
    xra, xdec = fl(x, "RAJ2000"), fl(x, "DEJ2000")
    ra0, dec0 = float(np.median(xra)), float(np.median(xdec))
    Pm, lfuv, cm = massive_fuv(w, ra0, dec0)
    # X-ray exposure map from the source catalogue
    sra, sdec = sky_deg(xs["RAJ2000"], xs["DEJ2000"])
    Ps = positions(sra, sdec, ra0, dec0)
    cnt, flux = fl(xs, "NCntFull"), fl(xs, "FluxFull")
    okx = np.isfinite(cnt) & np.isfinite(flux) & (cnt > 0) & (flux > 0)
    ratio = cnt[okx] / flux[okx]
    tree = cKDTree(Ps[okx])
    C = float(np.percentile(cnt[okx], 5))

    def exposure(P):
        return np.median(ratio[tree.query(P, 30)[1]], axis=1)
    # sample as in the second control
    cx, cg = SkyCoord(xra * u.deg, xdec * u.deg), SkyCoord(fl(g13, "RAJ2000") * u.deg, fl(g13, "DEJ2000") * u.deg)
    _, d_g, _ = cx.match_to_catalog_sky(cg)
    x_has_g13 = d_g.arcsec < 1.0
    i_x, d_x, _ = cg.match_to_catalog_sky(cx)
    g13_in_x = d_x.arcsec < 1.0
    massive = cx.match_to_catalog_sky(cm)[1].arcsec < 1.0
    tag = np.ma.filled(np.ma.asarray(x["Disk"]).astype(str), "").astype(str) != ""
    mass, Jx, FX = fl(x, "Mass"), fl(x, "Jmag"), fl(x, "FXfull")
    irac = np.isfinite(fl(x, "_3.6mag")) & np.isfinite(fl(x, "_4.5mag"))
    keep_x = ~x_has_g13 & ~(massive | (mass >= 3.0))
    Jg = fl(g13, "JmagU")
    Jg = np.where(g13_in_x & np.isfinite(Jx[i_x]), Jx[i_x], Jg)
    ra = np.concatenate([fl(g13, "RAJ2000"), xra[keep_x]])
    dec = np.concatenate([fl(g13, "DEJ2000"), xdec[keep_x]])
    J = np.concatenate([Jg, Jx[keep_x]])
    y = np.concatenate([np.ones(len(g13)), tag[keep_x].astype(float)])
    fx = np.concatenate([np.full(len(g13), np.nan), FX[keep_x]])
    P = positions(ra, dec, ra0, dec0)
    lg = np.log10(g0(P, Pm, lfuv))
    blk = blocks(ra, dec)
    lab = np.digitize(J, J_EDGES).astype(str)
    E = exposure(P)
    Flim = C / E
    s = np.isfinite(J) & (J <= 16.0)
    deep = E >= np.percentile(exposure(positions(xra, xdec, ra0, dec0)), 75)
    # infrared completeness from the X-ray members (any disk status), 50 nearest in the same J bin
    Px = positions(xra, xdec, ra0, dec0)
    labx = np.digitize(Jx, J_EDGES).astype(str)
    p_ir = np.ones(len(ra))
    for L in np.unique(lab[s]):
        mx = (labx == L) & ~massive
        if mx.sum() < 50:
            continue
        tr = cKDTree(Px[mx])
        k = np.flatnonzero(s & (lab == L))
        p_ir[k] = np.maximum(irac[mx][tr.query(P[k], 50)[1]].mean(1), 0.1)

    def weights(idx, ir_for_disks=False):
        """Inverse detection probability for the diskless X-ray members among idx (reference fluxes from idx)."""
        wt = np.ones(len(idx))
        for L in np.unique(lab[idx]):
            ref = np.sort(fx[idx][(lab[idx] == L) & (y[idx] == 0) & deep[idx] & np.isfinite(fx[idx])])
            m_ = (lab[idx] == L) & (y[idx] == 0)
            if len(ref) < 10:
                continue
            p_det = 1 - np.searchsorted(ref, Flim[idx][m_]) / len(ref)
            wt[m_] = 1 / np.maximum(p_det, 0.1)
        if ir_for_disks:
            wt[y[idx] == 1] = 1 / p_ir[idx][y[idx] == 1]
        return wt

    def corrected(idx, ir_for_disks=False, n_boot=N_BOOT):
        idx = np.asarray(idx)
        keep = informative(lab[idx], y[idx])
        idx = idx[keep]
        wt = weights(idx, ir_for_disks)
        b = fit_w(design([lg[idx]], lab[idx]), y[idx], wt)
        q = np.percentile(lg[idx], [0, 20, 40, 60, 80, 100])
        frac = []
        for a_ in range(5):
            m_ = (lg[idx] >= q[a_]) & (lg[idx] <= q[a_ + 1])
            nd = wt[m_][y[idx][m_] == 1].sum()
            frac.append(float(nd / (nd + wt[m_][y[idx][m_] == 0].sum())))
        ub = np.unique(blk[idx])
        by = {v: idx[blk[idx] == v] for v in ub}
        bs = []
        for _ in range(n_boot):
            ii = np.concatenate([by[v] for v in rng.choice(ub, len(ub), replace=True)])
            k = informative(lab[ii], y[ii])
            if k.sum() < 20:
                continue
            ii = ii[k]
            bs.append(fit_w(design([lg[ii]], lab[ii]), y[ii], weights(ii, ir_for_disks))[0])
        return dict(n=int(len(idx)), n_disk=int(y[idx].sum()), weighted_diskless=float(wt[y[idx] == 0].sum()),
                    odds=float(np.exp(b[0])), ci_block=[float(np.exp(np.percentile(bs, 2.5))), float(np.exp(np.percentile(bs, 97.5)))],
                    frac_by_g0_quintile=frac, weight_pct_50_90_max=[float(np.percentile(wt[y[idx] == 0], 50)),
                                                                    float(np.percentile(wt[y[idx] == 0], 90)),
                                                                    float(wt[y[idx] == 0].max())])
    out = dict(config=dict(C_counts=C, n_sources=int(okx.sum()), knn_exposure=30, knn_ir=50, p_floor=0.1, SEED=SEED + 30))
    sidx = np.flatnonzero(s)
    out["uncorrected"] = odds(y[s], [lg[s]], lab[s], blk[s], rng, N_BOOT)
    q = np.percentile(lg[s], [0, 20, 40, 60, 80, 100])
    out["uncorrected"]["frac_by_g0_quintile"] = [float(y[s][(lg[s] >= q[a_]) & (lg[s] <= q[a_ + 1])].mean()) for a_ in range(5)]
    out["exposure_by_g0_quintile"] = [float(np.median(E[s][(lg[s] >= q[a_]) & (lg[s] <= q[a_ + 1])])) for a_ in range(5)]
    out["primary"] = corrected(sidx)
    out["with_ir"] = corrected(sidx, ir_for_disks=True)
    # flux-limited X-ray sample, complete over the field
    Ex = exposure(Px)
    Fcut = C / np.percentile(Ex, 5)
    fl_s = (~massive) & ~(mass >= 3.0) & np.isfinite(Jx) & (Jx <= 16.0) & (FX > Fcut)
    yx = tag.astype(float)
    lgx = np.log10(g0(Px, Pm, lfuv))
    out["flux_limited"] = odds(yx[fl_s], [lgx[fl_s]], labx[fl_s], blocks(xra, xdec)[fl_s], rng, N_BOOT)
    out["flux_limited"]["F_cut"] = float(Fcut)
    out["corrected_interval_below_1"] = out["primary"]["ci_block"][1] < 1
    # after the run (not in the plan): the same inside the X-ray footprint, where diskless stars can be detected
    from scipy.spatial import Delaunay
    inside = Delaunay(Ps).find_simplex(P) >= 0
    si = s & inside
    out["posthoc_inside_footprint"] = dict(n_outside=int(np.sum(s & ~inside)), n_disk_outside=int(y[s & ~inside].sum()),
                                           uncorrected=odds(y[si], [lg[si]], lab[si], blk[si], rng, N_BOOT),
                                           corrected=corrected(np.flatnonzero(si)))
    q2 = np.percentile(lg[si], [0, 20, 40, 60, 80, 100])
    out["posthoc_inside_footprint"]["uncorrected"]["frac_by_g0_quintile"] = [
        float(y[si][(lg[si] >= q2[a_]) & (lg[si] <= q2[a_ + 1])].mean()) for a_ in range(5)]
    log(f"exposure map from {okx.sum()} sources; C = {C:.1f} counts; median exposure by G0 quintile "
        f"{np.round(np.array(out['exposure_by_g0_quintile']) / np.median(out['exposure_by_g0_quintile']), 2).tolist()} (relative)")
    for k in ("uncorrected", "primary", "with_ir"):
        r = out[k]
        log(f"  {k:12s} n {r['n']} ({r['n_disk']} disks): odds/dex {r['odds']:.2f} [{r['ci_block'][0]:.2f}, {r['ci_block'][1]:.2f}]; "
            f"disk fraction by G0 quintile {np.round(r['frac_by_g0_quintile'], 3).tolist()}"
            + (f"; weights median/90%/max {np.round(r['weight_pct_50_90_max'], 2).tolist()}" if "weight_pct_50_90_max" in r else ""))
    r = out["posthoc_inside_footprint"]
    log(f"  post hoc, inside the X-ray footprint ({r['n_outside']} stars, {r['n_disk_outside']} disks outside): "
        f"uncorrected {r['uncorrected']['odds']:.2f} [{r['uncorrected']['ci_block'][0]:.2f}, {r['uncorrected']['ci_block'][1]:.2f}] "
        f"{np.round(r['uncorrected']['frac_by_g0_quintile'], 3).tolist()}; corrected {r['corrected']['odds']:.2f} "
        f"[{r['corrected']['ci_block'][0]:.2f}, {r['corrected']['ci_block'][1]:.2f}]")
    r = out["flux_limited"]
    log(f"  flux-limited X-ray sample: n {r['n']} ({r['n_disk']} disks): odds/dex {r['odds']:.2f} [{r['ci_block'][0]:.2f}, {r['ci_block'][1]:.2f}]")
    (DATA / "results_positive_control_completeness.json").write_text(json.dumps(out, indent=1))
    log("wrote data/results_positive_control_completeness.json")


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    {"published": published, "inject": inject, "completeness": completeness}.get(mode, main)()
