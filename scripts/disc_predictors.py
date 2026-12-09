"""
Which quantity predicts the discs? Every environmental and age quantity side by side, in Orion and Upper Sco,
on the same stars and with the same models (the comparison table of the disc paper).

Orion: the isolated test stars of the named groups (WISE strong discs), primary strata (group x colour x G).
Upper Sco: the Luhman & Esplin census (discs of any kind), strata SigMA group x colour.
Quantities (all as log10, except Lambda* and the photometric age):
  present      Lambda* (relative density, the paper's statistic); absolute density in 3D (Orion: from DR4
               distances, a lower bound smeared along the line of sight; Upper Sco: 3D, 8th neighbour)
  past         density at the group's age and the highest density along the track (Orion: the paper's
               traceback on the sky, disc_traceback.py; Upper Sco: 3D tracks, scocen_exposure.py)
  cumulative   density integrated along the track to the group's age, and the encounter optical depth for
               passes within 100 au with gravitational focusing and local relative velocities
               (disc_inv_exposure.py; scocen_exposure.py)
  radiation    present-day FUV and the FUV dose to the group's age (Orion: disc_fuv_full.py,
               disc_inv_fuv_history.py; Upper Sco: scocen_fuv.py)
  age          photometric: absolute G relative to the median sequence at the observed BP-RP, with no
               extinction correction (disc_dm_recheck.py; positive = older)
Also: how far below the sequence the disc-bearing stars sit compared with the discless ones (in Upper Sco
they are fainter, so there the photometric position measures the disc as well as the age).
For each: odds of a disc per standard deviation within strata (logistic, stratum intercepts, 95% interval),
and the cross-validated gain in held-out log-likelihood over the strata alone (20 x 10-fold, 1-degree sky
blocks), with its standard error from the per-star differences and a 95% interval from resampling the sky blocks,
on the stars with every quantity of their region.

    python scripts/disc_predictors.py   -> data/results_disc_predictors.json
"""
import json
import warnings

import numpy as np
from astropy.table import Table, join

from carina_inference import logit_fit
from lodestar.paths import DATA, data

import disc_checks as dc
import disc_density as dd
import disc_dm_recheck as dmr
import disc_inv_environment as die
import disc_inv_exposure as dix
import disc_specage as ds
import disc_traceback as dt
import scocen_exposure as se

warnings.filterwarnings("ignore")
N_REP, N_FOLD = 20, 10
N_BLOCK_BOOT = 4000
ROWS = [  # key, label, kind
    ("lam", "Lambda* (relative density)", "present"),
    ("n_now", "absolute density, 3D", "present"),
    ("n_age", "density at the group's age", "past"),
    ("n_peak", "highest density along the track", "past"),
    ("E_rho", "density integrated along the track", "cumulative"),
    ("tau", "encounter optical depth (100 au)", "cumulative"),
    ("fuv_now", "present-day FUV", "radiation"),
    ("fuv_dose", "FUV dose to the group's age", "radiation"),
    ("age", "photometric age", "age"),
]


def log(*a):
    print(*a, flush=True)


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c], float), np.nan) if c in t.colnames else np.full(len(t), np.nan)


def attach(o, ids, values):
    pos = {int(x): i for i, x in enumerate(np.asarray(ids, np.int64))}
    ii = np.array([pos.get(int(x), -1) for x in np.asarray(o["dr4_source_id"], np.int64)])
    return np.where(ii >= 0, np.asarray(values, float)[np.clip(ii, 0, None)], np.nan)


def raw_age(t):
    return dmr.uncorrected(t, np.ones(len(t), bool))


def orion():
    o = dc.quiet(die.assemble)
    o["lam"] = fl(o, "lam4")
    o["n_now"], o["n_age"], o["n_peak"] = fl(o, "log_n3d"), fl(o, "log_n_age"), fl(o, "log_n_peak")
    s, _, _ = dt.sample()
    t4 = Table.read(data("orion_dr4_match.ecsv"))["dr4_source_id", "parallax_error"]
    s = join(s, t4, keys="dr4_source_id", join_type="left")
    nominal, _ = dc.quiet(dix.one_realisation, s, np.random.default_rng(0), scale_err=False)
    E, G = nominal["age"]
    o["E_rho"] = np.log10(attach(o, s["dr4_source_id"], E))
    o["tau"] = np.log10(attach(o, s["dr4_source_id"], G))
    o["fuv_now"] = fl(o, "log_g0_3d")
    fh = Table.read(data("inv_fuv_history_stars.ecsv"))
    o["fuv_dose"] = attach(o, fh["dr4_source_id"], fl(fh, "logE_fuv"))
    base = ds.sample()
    o["age"] = attach(o, base["dr4_source_id"], raw_age(base))
    lab, keep = dc.quiet(dd.strata, o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    return o, lab, keep


def upper_sco():
    s = dd.sample()
    t = se.load()
    ages = se.group_ages()
    X, vt, n = se.tangential(t)
    Vg, s1 = se.group_motion(t, X, vt, n)
    V = se.velocities(t, X, vt, n, Vg, s1)
    g = np.asarray(t["group"]).astype(str)
    times = np.arange(0.0, np.ceil(max(ages.values()) + 1) + se.DT / 2, se.DT)
    dens = np.array([se.density(X - V * se.KMS * tt, se.COMP) for tt in times])
    T = np.array([ages.get(x, np.nan) for x in g])
    n_age = np.array([np.interp(T[i], times, dens[:, i]) for i in range(len(t))])
    n_peak = np.array([dens[times <= T[i] + 1e-9, i].max() for i in range(len(t))])
    ex, _, _ = se.exposures(X, V, n, g, ages, se.COMP)
    E, G = ex["age"]
    ids = t["dr4_source_id"]
    s["lam"] = fl(s, "lam4")
    s["n_now"] = np.log10(attach(s, ids, dens[0]))
    s["n_age"], s["n_peak"] = np.log10(attach(s, ids, n_age)), np.log10(attach(s, ids, n_peak))
    s["E_rho"], s["tau"] = np.log10(attach(s, ids, E)), np.log10(attach(s, ids, G))
    fu = Table.read(data("fuv_upper_sco.ecsv"))
    s["fuv_now"] = np.log10(attach(s, fu["dr4_source_id"], fl(fu, "g0_now")) + 1e-3)
    s["fuv_dose"] = np.log10(attach(s, fu["dr4_source_id"], fl(fu, "fuv_dose")) + 1e-3)
    env = Table.read(data("disc_env_scocen.ecsv"))["dr4_source_id", "X", "Y", "Z", "G", "bp_rp"]
    s["age"] = attach(s, env["dr4_source_id"], raw_age(env))
    lab, keep = dd.strata(s)
    return s, lab, keep


def blocks(o):
    X, Y, Z = (fl(o, c) for c in "XYZ")
    l = np.degrees(np.arctan2(Y, X)) % 360
    b = np.degrees(np.arcsin(Z / np.sqrt(X ** 2 + Y ** 2 + Z ** 2)))
    return np.char.add(np.floor(l).astype(int).astype(str), np.char.add(":", np.floor(b).astype(int).astype(str)))


def cv_gain(y, v, lab, blk, rng):
    """Held-out log-likelihood of strata + v minus strata alone, summed over folds: mean and sd over repeats, and the
    standard error from the per-star differences (averaged over repeats), as for LOO comparisons."""
    ub = np.unique(blk)
    gains = []
    D = np.full((N_REP, len(y)), np.nan)
    for r_ in range(N_REP):
        fold_of = dict(zip(ub, rng.permutation(len(ub)) % N_FOLD))
        f = np.array([fold_of[x] for x in blk])
        tot = 0.0
        for fo in range(N_FOLD):
            tr, te = f != fo, f == fo
            S = np.unique(lab[tr])
            seen = te & np.isin(lab, S)
            ll = []
            for cols in ([], [v]):
                mu, sd = (v[tr].mean(), v[tr].std()) if cols else (0, 1)
                Z = [(v - mu) / sd] if cols else []
                Xm = np.column_stack(Z + [(lab == L).astype(float) for L in S])
                bb, _ = logit_fit(Xm[tr], y[tr].astype(float))
                p = np.clip(1 / (1 + np.exp(-np.clip(Xm[seen] @ bb, -30, 30))), 1e-9, 1 - 1e-9)
                ll.append(y[seen] * np.log(p) + (1 - y[seen]) * np.log(1 - p))
            D[r_, seen] = ll[1] - ll[0]
            tot += float(ll[1].sum() - ll[0].sum())
        gains.append(tot)
    d = np.nanmean(D, axis=0)
    ok = np.isfinite(d)
    se = float(np.sqrt(ok.sum() * d[ok].var()))
    # resampling 1-degree sky blocks: the spread of the summed gain when whole blocks are drawn with replacement
    bl = blk[ok]
    ub = np.unique(bl)
    tot = np.array([d[ok][bl == u].sum() for u in ub])
    brng = np.random.default_rng(7)
    bs = np.array([tot[brng.integers(0, len(ub), len(ub))].sum() for _ in range(N_BLOCK_BOOT)])
    return float(np.mean(gains)), float(np.std(gains)), se, [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def region(name, o, lab, keep, rng):
    y = np.asarray(o["disc"], int)
    keys = [k for k, _, _ in ROWS if k in o.colnames and np.isfinite(fl(o, k)).any()]
    ok = keep & np.all(np.column_stack([np.isfinite(fl(o, k)) for k in keys]), axis=1)
    kk = dc.df.informative(lab, y, ok)
    blk = blocks(o)
    out = dict(n=int(kk.sum()), n_disc=int(y[kk].sum()), rows={})
    # position below the sequence of disc-bearing against discless stars (photometric age, within strata)
    a_ = fl(o, "age")
    rel = np.full(len(o), np.nan)
    for L in np.unique(lab[kk]):
        m = kk & (lab == L)
        rel[m] = a_[m] - np.median(a_[m])
    out["age_offset_disc_minus_nodisc"] = float(np.nanmedian(rel[kk & (y == 1)]) - np.nanmedian(rel[kk & (y == 0)]))
    log(f"   discs against no discs, photometric position within strata: {out['age_offset_disc_minus_nodisc']:+.2f} mag (positive = discs fainter)")
    log(f"\n== {name}: {kk.sum()} stars, {y[kk].sum()} discs (stars with every quantity)")
    for k, label, kind in ROWS:
        if k not in keys:
            out["rows"][k] = None
            continue
        v = fl(o, k)[kk]
        z = (v - v.mean()) / v.std()
        b, e = dc.df.logit_terms(y[kk].astype(float), [z], lab[kk])
        gm, gs, ge, gb = cv_gain(y[kk], v, lab[kk], blk[kk], rng)
        out["rows"][k] = dict(label=label, kind=kind, odds=float(np.exp(b[0])),
                              ci=[float(np.exp(b[0] - 1.96 * e[0])), float(np.exp(b[0] + 1.96 * e[0]))], cv_gain=gm, cv_sd=gs, cv_se=ge,
                              cv_block_ci=gb)
        r = out["rows"][k]
        log(f"   {label:38s} {r['odds']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]   cross-validated {gm:+6.2f} +- {ge:.2f} "
            f"(sky blocks [{gb[0]:+.1f}, {gb[1]:+.1f}]; sd over repeats {gs:.2f})")
    return out


def main():
    rng = np.random.default_rng(61)
    out = {"Orion": region("Orion, WISE strong discs", *orion(), rng),
           "Upper Sco": region("Upper Sco, Luhman & Esplin discs", *upper_sco(), rng)}
    (DATA / "results_disc_predictors.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
