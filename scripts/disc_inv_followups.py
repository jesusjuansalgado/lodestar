"""
Investigation follow-ups.

  massive stars  Within each named group: disc presence against Lambda* and against the projected
                 distance from the group's central massive star (lambda Ori A, sigma Ori AB,
                 theta1 Ori C, 25 Ori), alone and together. Where the two coincide, the data cannot
                 tell density from proximity to the O star -- and so from that star's present or past
                 radiation (lambda Ori: a supernova about 1 Myr ago, Dolan & Mathieu 2001).
  binaries       The 25 Ori age-velocity relation (faster outward movers look younger) with good
                 astrometry only (DR4 RUWE < 1.2), since unresolved binaries look younger and have
                 perturbed motions.

Exploratory.
    python scripts/disc_inv_followups.py   -> data/results_inv_followups.json
"""
import json
import warnings

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table, join
from scipy.stats import spearmanr

from lodestar.paths import DATA, data

import disc_checks as dc
import disc_density as dd
import disc_validation as dv

warnings.filterwarnings("ignore")
CENTRES = {"$\\lambda$ Ori": ("lambda Ori A", 83.78449, 9.93416), "$\\sigma$ Ori": ("sigma Ori AB", 84.68652, -2.60006),
           "ONC": ("theta1 Ori C", 83.81860, -5.38968), "25 Ori/OB1a": ("25 Ori", 81.18629, 1.84638)}


def log(*a):
    print(*a, flush=True)


def massive(o):
    sky = dv.sky(o)
    g = np.asarray(o["group"]).astype(str)
    d = np.sqrt(np.asarray(o["X"], float) ** 2 + np.asarray(o["Y"], float) ** 2 + np.asarray(o["Z"], float) ** 2)
    out = {}
    log("== disc presence against Lambda* and the projected distance from the central massive star, per group")
    for gg, (name, ra, de) in CENTRES.items():
        k = g == gg
        t = o[k].copy()
        sep = sky[k].separation(SkyCoord(ra * u.deg, de * u.deg)).radian * np.median(d[k])
        t["logd"] = np.log10(np.clip(sep, 0.05, None))
        lab, keep = dc.quiet(dd.strata, t, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
        y = np.asarray(t["disc"], int)
        lam, ld = np.asarray(t["lam4"], float), np.asarray(t["logd"], float)
        kk = dc.df.informative(lab, y, keep)
        b1, e1 = dc.df.logit_terms(y[kk].astype(float), [lam[kk]], lab[kk])
        b2, e2 = dc.df.logit_terms(y[kk].astype(float), [ld[kk]], lab[kk])
        b3, e3 = dc.df.logit_terms(y[kk].astype(float), [lam[kk], ld[kk]], lab[kk])
        ci = lambda b, e: [float(np.exp(b - 1.96 * e)), float(np.exp(b + 1.96 * e))]
        r = dict(star=name, n=int(kk.sum()), n_disc=int(y[kk].sum()), rho_lambda_logd=float(spearmanr(lam[kk], ld[kk]).statistic),
                 median_distance_pc=float(np.median(10 ** ld[kk])),
                 lambda_alone=[float(np.exp(b1[0])), *ci(b1[0], e1[0])], logd_alone=[float(np.exp(b2[0])), *ci(b2[0], e2[0])],
                 joint_lambda=[float(np.exp(b3[0])), *ci(b3[0], e3[0])], joint_logd=[float(np.exp(b3[1])), *ci(b3[1], e3[1])])
        out[gg] = r
        log(f"   {gg:14s} ({name}; n={r['n']}, {r['n_disc']} discs; rho(Lambda*, log d) {r['rho_lambda_logd']:+.2f}): Lambda* {r['lambda_alone'][0]:.2f} "
            f"[{r['lambda_alone'][1]:.2f}, {r['lambda_alone'][2]:.2f}]; per dex distance {r['logd_alone'][0]:.2f} [{r['logd_alone'][1]:.2f}, "
            f"{r['logd_alone'][2]:.2f}]; together {r['joint_lambda'][0]:.2f} and {r['joint_logd'][0]:.2f}")
    return out


def binaries():
    import dr4_compare as dc4
    t, ok3, ok4 = dc4.load_orion()
    ru = Table({"dr4_source_id": np.asarray(t["dr4_source_id"], np.int64), "ruwe4": np.asarray(t["ruwe_4"], float)})
    r = json.loads((DATA / "results_inv_25ori.json").read_text())
    import disc_inv_25ori as d25
    import disc_origins as dor
    import disc_generations as dgn
    import disc_spectra as dsp
    ft = dor.frame_table()
    vel, _ = dgn.assign_components()
    ft = join(ft, vel["dr4_source_id", "vcomp"], keys="dr4_source_id")
    g = np.asarray(ft["grp_all"]).astype(str)
    vc = np.asarray(ft["vcomp"]).astype(str)
    P = np.column_stack([ft["px"], ft["py"]])
    V = np.column_stack([ft["vx"], ft["vy"]])
    cold = (g == d25.G25) & (vc == f"{d25.G25}|cold")
    warm = (g == d25.G25) & np.isin(vc, [f"{d25.G25}|mid", f"{d25.G25}|hot"])
    rr_, vv_ = P - np.median(P[cold], 0), V - np.median(V[cold], 0)
    o = dc.sample()
    o, _ = dsp.attach(o)
    o = join(o, ru, keys="dr4_source_id", join_type="left")
    pos = {int(s): i for i, s in enumerate(np.asarray(ft["dr4_source_id"], np.int64))}
    oi = np.array([pos.get(int(s), -1) for s in np.asarray(o["dr4_source_id"], np.int64)])
    inw = np.array([i >= 0 and warm[i] for i in oi])
    k = np.flatnonzero(inw)
    vo = np.full(len(o), np.nan)
    rad = np.linalg.norm(rr_[oi[k]], axis=1)
    vo[k] = np.sum(rr_[oi[k]] * vv_[oi[k]], axis=1) / np.maximum(rad, 1e-6)
    ruwe = np.ma.filled(np.ma.asarray(o["ruwe4"], float), np.nan)
    out = {}
    log("== 25 Ori warm population: age against outward velocity, all and RUWE < 1.2")
    for ind in ("dr4_logg_res", "dM"):
        a = np.asarray(o[ind], float)
        for nm, sel in (("all", np.ones(len(o), bool)), ("ruwe<1.2", ruwe < 1.2), ("ruwe<1.0", ruwe < 1.0)):
            ok = inw & sel & np.isfinite(a) & np.isfinite(vo)
            s = spearmanr(a[ok], vo[ok])
            out[f"{ind}|{nm}"] = dict(n=int(ok.sum()), rho=float(s.statistic), p=float(s.pvalue))
            log(f"   {ind:13s} {nm:9s} n={ok.sum():4d}: rho {s.statistic:+.2f} (p={s.pvalue:.2g})")
    return out


def main():
    o = dc.sample()
    g = np.asarray(o["group"]).astype(str)
    o = o[np.isin(g, dc.NAMED) & (np.asarray(o["disc12"], int) >= 0)]
    out = {"massive": massive(o), "binaries": binaries()}
    (DATA / "results_inv_followups.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
