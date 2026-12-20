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

    python scripts/positive_control.py   -> data/results_positive_control.json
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


if __name__ == "__main__":
    main()
