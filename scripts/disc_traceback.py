"""
Young-star discs against local density: step 15, tracing the Orion groups back with DR4.

The density effect in Orion follows a star's position within its group
(Lambda*) rather than its present absolute density, and present-day densities
are far too low for encounters (disc_age_env.py). Associations expand, so the
dense parts of a group today may have been much denser a few Myr ago. This
step traces every star back along a straight line with its DR4 proper motion
and asks what density it has experienced.

  motions    DR4 positions, parallaxes and proper motions for the 4870 Orion
             stars common to DR3 and DR4; radial velocities are each named
             group's median APOGEE RV (Kounkel et al. 2018; matched by DR2
             source_id), the sample median elsewhere. The radial velocity
             enters only through perspective: positions are traced back in 3D
             but measured on the plane of the sky (the tangent plane at the
             sample's centre, at its median distance), where distance errors
             do not enter.
  traceback  x(t) = x(0) - v t for t = 0..10 Myr, ignoring the Galactic
             potential (relative displacements of ~1 pc over 10 pc and 8 Myr)
             and gravity within the groups. Relative positions do not depend
             on the reference frame.
  densities  at each t, every star's density within its 8th neighbour on the
             sky, taken as the radius of a locally isotropic clump (the upper
             bound of disc_age_env.py) and multiplied by the same completeness
             factor; and its 2D contrast Lambda*_2D (LODESTAR on the traced-back
             positions).
             In 3D, each star keeps its present offset along the line of
             sight from its group (individual radial velocities are known for
             few stars), so Lambda*_3D in the past measures the transverse
             rearrangement only.
  tests      (1) group sizes against time: does each group contract when
             traced back, and when is it smallest? (2) for the test stars, the
             density at the group's age, the largest density along the track,
             and the expected number of encounters closer than 100 au,
             integrated along the track; (3) the disc test with past instead
             of present density, within the strata of the primary test; and
             (4) all of it repeated over proper-motion resamplings within the
             DR4 errors.

    python scripts/disc_traceback.py   -> data/results_disc_traceback.json
"""
import json
import warnings

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table, join
from scipy.spatial import cKDTree

from lodestar import lodestar
from lodestar.paths import DATA, data

import disc_age_env as dae
import disc_density as dd
import disc_fuv as df
import disc_specage as ds
import disc_validation as dv
import dr4_compare as dc
from carina_inference import logit_fit

warnings.filterwarnings("ignore")
T_GRID = np.round(np.arange(0.0, 10.01, 0.5), 2)
K_NN = dae.K_NN
KMS_TO_PC_MYR = 1.0227
N_MC = 20


def log(*a):
    print(*a, flush=True)


def sample():
    """The full Orion sample with DR4 astrometry, group, Lambda*, and a radial velocity per star."""
    env = Table.read(data("disc_env_orion.ecsv"))["dr4_source_id", "group", "lam4", "det4"]
    t4 = Table.read(data("orion_dr4_match.ecsv"))
    t4 = t4[["dr2_source_id", "dr4_source_id", "ra", "dec", "parallax", "pmra", "pmra_error", "pmdec",
             "pmdec_error", "ruwe"]]
    s = join(env, t4, keys="dr4_source_id")
    ap = dv.ref("J/AJ/156/84/table1", "kounkel2018_apogee")
    apt = Table({"dr2_source_id": np.ma.filled(np.ma.asarray(ap["Gaia"]).astype(np.int64), -1),
                 "rv_apogee": dv.fl(ap, "RVmean")})
    apt = apt[np.isfinite(apt["rv_apogee"]) & (apt["dr2_source_id"] > 0)]
    from astropy.table import unique
    s = join(s, unique(apt, keys="dr2_source_id"), keys="dr2_source_id", join_type="left")
    rv = dv.fl(s, "rv_apogee")
    g = np.asarray(s["group"]).astype(str)
    out_rv = np.full(len(s), np.nanmedian(rv))
    med = {}
    for gg in np.unique(g):
        k = (g == gg) & np.isfinite(rv) & (np.abs(rv - np.nanmedian(rv)) < 15)
        if k.sum() >= 10 and gg not in ("field", "other"):
            med[gg] = float(np.median(rv[k]))
            out_rv[g == gg] = med[gg]
    s["rv"] = out_rv
    return s, med, int(np.isfinite(rv).sum())


def frame(s):
    """Present sky-plane positions (pc) and 3D velocities projected on the same plane (pc/Myr)."""
    c = SkyCoord(ra=np.asarray(s["ra"]) * u.deg, dec=np.asarray(s["dec"]) * u.deg,
                 distance=(1000 / np.asarray(s["parallax"], float)) * u.pc,
                 pm_ra_cosdec=np.asarray(s["pmra"], float) * u.mas / u.yr,
                 pm_dec=np.asarray(s["pmdec"], float) * u.mas / u.yr,
                 radial_velocity=np.asarray(s["rv"], float) * u.km / u.s, frame="icrs").galactic
    X = np.column_stack([c.cartesian.x.to(u.pc).value, c.cartesian.y.to(u.pc).value, c.cartesian.z.to(u.pc).value])
    V = np.column_stack([c.velocity.d_x.to(u.km / u.s).value, c.velocity.d_y.to(u.km / u.s).value,
                         c.velocity.d_z.to(u.km / u.s).value])
    n0 = (X / np.linalg.norm(X, axis=1)[:, None]).mean(0)
    n0 /= np.linalg.norm(n0)
    e1 = np.cross([0.0, 0.0, 1.0], n0); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n0, e1)
    dref = float(np.median(np.linalg.norm(X, axis=1)))
    unit = X / np.linalg.norm(X, axis=1)[:, None]
    # angular position on the plane, at the reference distance (distance errors do not enter)
    P0 = np.column_stack([unit @ e1, unit @ e2]) / (unit @ n0)[:, None] * dref
    Vp = np.column_stack([V @ e1, V @ e2]) * KMS_TO_PC_MYR
    return P0, Vp, dref, X, V * KMS_TO_PC_MYR


def density(P):
    r = cKDTree(P).query(P, K_NN + 1)[0][:, -1]
    return (K_NN - 1) / (4 / 3 * np.pi * r ** 3) * dae.COMPLETENESS


def trace(P0, Vp, ages, times=T_GRID, lam2d_times=(), X=None, V=None):
    """Densities along the traceback; per star: at its group's age, the maximum up to it, and the encounter integral."""
    n = np.array([density(P0 - Vp * t) for t in times])                      # (nt, nstar)
    b = dae.B_AU / 206265.0
    sig = np.pi * b ** 2 * (1 + 2 * dae.G_PC * dae.M_TOT / (b * dae.V_KMS ** 2))
    rate = n * sig * dae.V_KMS * KMS_TO_PC_MYR                                # encounters per Myr
    at_age = np.full(n.shape[1], np.nan); peak = np.full(n.shape[1], np.nan); integ = np.full(n.shape[1], np.nan)
    for i, a in enumerate(ages):
        if not np.isfinite(a):
            continue
        k = times <= a + 1e-9
        at_age[i] = np.interp(a, times, n[:, i])
        peak[i] = n[k, i].max()
        integ[i] = np.trapezoid(rate[k, i], times[k])
    lam2d, lam3d = {}, {}
    for t in lam2d_times:
        r = lodestar(P0 - Vp * t, k=dc.K, k_bg=dc.KBG["Orion"], q=0.01, qref=dc.QREF)
        lam2d[t] = r.Lambda_star
        if X is not None:
            lam3d[t] = lodestar(X - V * t, k=dc.K, k_bg=dc.KBG["Orion"], q=0.01, qref=dc.QREF).Lambda_star
    return n, at_age, peak, 1 - np.exp(-integ), lam2d, lam3d


def group_sizes(P0, Vp, g, times=T_GRID):
    out = {}
    for gg in dae.AGES:
        k = g == gg
        sizes = []
        for t in times:
            P = P0[k] - Vp[k] * t
            c = np.median(P, axis=0)
            sizes.append(float(np.median(np.linalg.norm(P - c, axis=1))))
        sizes = np.array(sizes)
        out[gg] = dict(n=int(k.sum()), size_pc=sizes.tolist(), t_min=float(times[np.argmin(sizes)]),
                       size_now=float(sizes[0]), size_min=float(sizes.min()),
                       contracts=bool(sizes.min() < 0.9 * sizes[0]))
    return out


def fit_ll(x, y, lab):
    X = np.column_stack([x] + [(lab == L).astype(float) for L in np.unique(lab)])
    b, _ = logit_fit(X, y.astype(float))
    p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def disc_tests(o, lab, k, cols):
    disc = np.asarray(o["disc"], int)
    out = {}
    for name, x in cols.items():
        ok = k & np.isfinite(x)
        kk = df.informative(lab, disc, ok)
        b, e = df.logit_terms(disc[kk], [x[kk]], lab[kk])
        out[name] = dict(n=int(kk.sum()), n_disc=int(disc[kk].sum()), or_per_unit=float(np.exp(b[0])),
                         or_ci95=[float(np.exp(b[0] - 1.96 * e[0])), float(np.exp(b[0] + 1.96 * e[0]))],
                         loglike=fit_ll(x[kk], disc[kk], lab[kk]))
    return out


def projection(o, lab, keep):
    """Why the sky-plane contrast is weaker: projection, or noisier parallaxes for stars with discs?"""
    from scipy.stats import spearmanr
    t4 = Table.read(data("orion_dr4_match.ecsv"))["dr4_source_id", "parallax_error", "ruwe"]
    o = join(o, t4, keys="dr4_source_id")
    lab, keep = dd.strata(o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    d, G = np.asarray(o["disc"], int), np.asarray(o["G"], float)
    pe, ru = np.asarray(o["parallax_error"], float), np.asarray(o["ruwe"], float)
    rel = np.full(len(o), np.nan)
    for lo in np.arange(10, 19, 0.25):
        m = (G >= lo) & (G < lo + 0.25)
        if m.sum() >= 10:
            rel[m] = pe[m] / np.median(pe[m])
    lam, l2 = np.asarray(o["lam4"], float), np.asarray(o["lam2d_now"], float)
    dm = lambda v: np.concatenate([v[keep & (lab == L)] - v[keep & (lab == L)].mean() for L in np.unique(lab[keep])])
    out = dict(rel_plx_err_disc=float(np.nanmedian(rel[keep & (d == 1)])), rel_plx_err_none=float(np.nanmedian(rel[keep & (d == 0)])),
               ruwe_disc=float(np.median(ru[keep & (d == 1)])), ruwe_none=float(np.median(ru[keep & (d == 0)])),
               rho_3d_2d=float(spearmanr(dm(lam), dm(l2)).statistic),
               rho_3d_relerr=float(spearmanr(dm(lam), np.concatenate([rel[keep & (lab == L)] for L in np.unique(lab[keep])]),
                                             nan_policy="omit").statistic))
    kk = df.informative(lab, d, keep & np.isfinite(rel))
    for name, cols in (("with_rel_plx_err", [lam[kk], rel[kk]]), ("with_lambda2d", [lam[kk], l2[kk]])):
        b, e = df.logit_terms(d[kk], cols, lab[kk])
        out[name] = dict(or_lambda3d=float(np.exp(b[0])), or_ci95=[float(np.exp(b[0] - 1.96 * e[0])), float(np.exp(b[0] + 1.96 * e[0]))],
                         coef_second=float(b[1]), se_second=float(e[1]))
    sub = o[np.isfinite(rel) & (rel <= 1.2)]
    out["precise_parallaxes"] = {k: v for k, v in dd.test("Orion, isolated, parallax error <= 1.2 x median at G", sub,
                                 *dd.strata(sub, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)).items() if k != "groups"}
    log(f"\n== projection or parallax noise? parallax error / median at G: discs {out['rel_plx_err_disc']:.3f}, "
        f"none {out['rel_plx_err_none']:.3f}; RUWE {out['ruwe_disc']:.3f} / {out['ruwe_none']:.3f}")
    log(f"   within strata: Lambda*_3D vs Lambda*_2D {out['rho_3d_2d']:.2f}; vs relative parallax error {out['rho_3d_relerr']:+.2f}")
    for name in ("with_rel_plx_err", "with_lambda2d"):
        r = out[name]
        log(f"   Lambda*_3D {name}: {r['or_lambda3d']:.2f} [{r['or_ci95'][0]:.2f}, {r['or_ci95'][1]:.2f}]; second term "
            f"{r['coef_second']:+.2f} +- {r['se_second']:.2f}")
    return out


def main():
    rng = np.random.default_rng(15)
    s, rv_med, n_rv = sample()
    g = np.asarray(s["group"]).astype(str)
    log(f"Orion sample: {len(s)} stars; APOGEE radial velocities for {n_rv}; group medians (km/s): "
        + ", ".join(f"{k} {v:.1f}" for k, v in rv_med.items()))
    P0, Vp, dref, X, V = frame(s)
    vt = np.linalg.norm(Vp - np.median(Vp, axis=0), axis=1) / KMS_TO_PC_MYR
    log(f"   reference distance {dref:.0f} pc; tangential speed relative to the sample, percentiles 50/90/99: "
        f"{np.round(np.percentile(vt, [50, 90, 99]), 2)} km/s")
    ages = np.array([dae.AGES.get(x, np.nan) for x in g])
    out = dict(n=int(len(s)), n_rv=n_rv, rv_group_median=rv_med, reference_distance=dref, times=T_GRID.tolist())

    # (1) group sizes
    out["group_sizes"] = group_sizes(P0, Vp, g)
    log("\n== median distance from the group centre on the sky (pc), traced back")
    for gg, r in out["group_sizes"].items():
        log(f"   {gg:14s} now {r['size_now']:.1f}; smallest {r['size_min']:.1f} at {r['t_min']:.1f} Myr "
            f"(literature age {dae.AGES[gg]:g} Myr); at 1/2/4/8 Myr "
            + " ".join(f"{r['size_pc'][int(t / 0.5)]:.1f}" for t in (1, 2, 4, 8)))

    # (2) densities along the tracks
    lam_times = tuple(sorted(set(dae.AGES.values()) | {0.0}))
    n, at_age, peak, p_enc, lam2d, lam3d = trace(P0, Vp, ages, lam2d_times=lam_times, X=X, V=V)
    lam_past, lam3_past = np.full(len(s), np.nan), np.full(len(s), np.nan)
    for gg, a in dae.AGES.items():
        lam_past[g == gg] = lam2d[a][g == gg]
        lam3_past[g == gg] = lam3d[a][g == gg]
    s["n_now"], s["n_age"], s["n_peak"], s["p_enc"] = n[0], at_age, peak, p_enc
    s["lam2d_now"], s["lam2d_past"], s["lam3d_past"] = lam2d[0.0], lam_past, lam3_past

    o = join(ds.sample(), s["dr4_source_id", "n_now", "n_age", "n_peak", "p_enc", "lam2d_now", "lam2d_past",
                            "lam3d_past"], keys="dr4_source_id")
    lab, keep = dd.strata(o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    pct = lambda v: [float(x) for x in np.nanpercentile(np.asarray(o[v], float)[keep], [50, 95, 99, 100])]
    out["test_stars"] = dict(n=int(keep.sum()), n_now=pct("n_now"), n_age=pct("n_age"), n_peak=pct("n_peak"),
                             p_enc=pct("p_enc"),
                             frac_peak_above_1e3=float(np.mean(np.asarray(o["n_peak"], float)[keep] > 1e3)),
                             frac_peak_above_tidal=float(np.mean(np.asarray(o["n_peak"], float)[keep] > dae.TIDAL)))
    T = out["test_stars"]
    log(f"\n== test stars ({T['n']}): density (pc^-3, upper bound x{dae.COMPLETENESS:.0f}) percentiles 50/95/99/max")
    log(f"   now {np.round(T['n_now'], 1)};  at the group's age {np.round(T['n_age'], 1)};  "
        f"largest along the track {np.round(T['n_peak'], 1)}")
    log(f"   above 1e3 at any time: {T['frac_peak_above_1e3']:.3f}; above 1e4: {T['frac_peak_above_tidal']:.3f};"
        f"  encounter < {dae.B_AU:.0f} au along the track: {np.round(T['p_enc'], 4)}")
    centred = np.full(len(o), np.nan)
    lam = np.asarray(o["lam4"], float)
    for L in np.unique(lab[keep]):
        m = keep & (lab == L)
        centred[m] = lam[m] - lam[m].mean()
    top = keep & (centred >= np.nanpercentile(centred[keep], 80))
    out["test_stars"]["p_enc_densest_fifth"] = float(np.nanmean(np.asarray(o["p_enc"], float)[top]))
    log(f"   mean encounter probability along the track in the densest fifth (present Lambda*): "
        f"{out['test_stars']['p_enc_densest_fifth']:.4f}")

    # (3) the disc test with past instead of present density
    cols = {"Lambda* (3D, now)": lam,
            "Lambda*_2D now": np.asarray(o["lam2d_now"], float),
            "Lambda*_2D at the group's age": np.asarray(o["lam2d_past"], float),
            "Lambda*_3D at the group's age": np.asarray(o["lam3d_past"], float),
            "log2 density now": np.log2(np.asarray(o["n_now"], float)),
            "log2 density at the group's age": np.log2(np.asarray(o["n_age"], float)),
            "log2 largest density along the track": np.log2(np.asarray(o["n_peak"], float))}
    out["disc_tests"] = disc_tests(o, lab, keep, cols)
    log("\n== disc test, same strata (odds per unit; log-likelihood, same number of parameters)")
    for name, r in out["disc_tests"].items():
        log(f"   {name:38s} {r['or_per_unit']:.2f} [{r['or_ci95'][0]:.2f}, {r['or_ci95'][1]:.2f}]   "
            f"LL {r['loglike']:.2f}   ({r['n']} stars, {r['n_disc']} discs)")

    # (4) proper-motion resamplings
    mc = {name: [] for name in cols if "now" not in name}
    sizes_mc = {gg: [] for gg in dae.AGES}
    for i in range(N_MC):
        s2 = s.copy()
        s2["pmra"] = np.asarray(s["pmra"], float) + rng.normal(0, np.asarray(s["pmra_error"], float))
        s2["pmdec"] = np.asarray(s["pmdec"], float) + rng.normal(0, np.asarray(s["pmdec_error"], float))
        P0b, Vpb, _, Xb, Vb = frame(s2)
        for gg, r in group_sizes(P0b, Vpb, g).items():
            sizes_mc[gg].append(r["t_min"])
        nb, ab, pb, eb, lb, l3b = trace(P0b, Vpb, ages, lam2d_times=tuple(sorted(set(dae.AGES.values()))), X=Xb, V=Vb)
        lp, l3p = np.full(len(s), np.nan), np.full(len(s), np.nan)
        for gg, a in dae.AGES.items():
            lp[g == gg] = lb[a][g == gg]
            l3p[g == gg] = l3b[a][g == gg]
        tb = Table({"dr4_source_id": s["dr4_source_id"], "a": ab, "pk": pb, "lp": lp, "l3p": l3p})
        ob = join(o["dr4_source_id", "group", "disc", "bp_rp", "G"], tb, keys="dr4_source_id")
        labb, keepb = dd.strata(ob, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
        rb = disc_tests(ob, labb, keepb, {"Lambda*_2D at the group's age": np.asarray(ob["lp"], float),
                                          "Lambda*_3D at the group's age": np.asarray(ob["l3p"], float),
                                          "log2 density at the group's age": np.log2(np.asarray(ob["a"], float)),
                                          "log2 largest density along the track": np.log2(np.asarray(ob["pk"], float))})
        for name, r in rb.items():
            mc[name].append(r["or_per_unit"])
    out["mc"] = {name: dict(or_median=float(np.median(v)), or_range=[float(min(v)), float(max(v))]) for name, v in mc.items()}
    out["mc_t_min"] = {gg: dict(median=float(np.median(v)), range=[float(min(v)), float(max(v))]) for gg, v in sizes_mc.items()}
    log(f"\n== over {N_MC} proper-motion resamplings")
    for name, r in out["mc"].items():
        log(f"   {name:38s} odds median {r['or_median']:.2f} (range {r['or_range'][0]:.2f}-{r['or_range'][1]:.2f})")
    for gg, r in out["mc_t_min"].items():
        log(f"   {gg:14s} time of smallest size: median {r['median']:.1f} Myr (range {r['range'][0]:.1f}-{r['range'][1]:.1f})")

    out["projection"] = projection(o, lab, keep)
    Table({"dr4_source_id": o["dr4_source_id"], "group": o["group"], "disc": o["disc"], "lam4": o["lam4"],
           "n_now": o["n_now"], "n_age": o["n_age"], "n_peak": o["n_peak"], "p_enc": o["p_enc"],
           "lam2d_now": o["lam2d_now"], "lam2d_past": o["lam2d_past"], "lam3d_past": o["lam3d_past"]})[keep].write(
        DATA / "disc_orion_traceback.ecsv", format="ascii.ecsv", overwrite=True)
    (DATA / "results_disc_traceback.json").write_text(json.dumps(out, indent=2))
    log(f"\nwrote {DATA / 'results_disc_traceback.json'}")


if __name__ == "__main__":
    main()
