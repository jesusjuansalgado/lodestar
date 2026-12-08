"""
Replication in Sco-Cen of the Orion exposure result (disc_inv_exposure.py, investigation G2), with the test
fixed before the disc data are looked at.

Orion: stars whose reconstructed past density was higher kept their discs MORE often. Odds per sd of log
E_rho (density integrated along straight-line tracks to the group age) 1.39 [1.28, 1.47] over 50
realisations, never below 1; the same for the encounter exposure E_enc. A geometric reading: today's
outskirts, where discs are commoner, hold the fast movers that crossed the group centres.

Tracebacks (all 9 111 Sco-Cen stars of the common DR3/DR4 sample, SigMA groups):
  positions    3D, heliocentric Galactic, from DR4 parallaxes (Orion used sky positions because of its
               distance errors; at ~140 pc distances are good to ~1%)
  velocities   3D, km/s: DR4 tangential velocity plus a model radial velocity n_i . V_g from each SigMA
               group's fitted mean motion (as in phase_scocen.py); individual radial velocities are not
               used, as in Orion
  tracks       straight lines back in time, P(t) = P0 - V t, steps of 0.5 Myr
  density      3D, from the distance to the 8th nearest star of the whole sample at each time,
               n = 7 / (4/3 pi r^3) x a completeness factor (1.5; it does not affect the odds per sd)
  E_rho        int n dt;   E_enc  int n sigma(v) v dt for passes within 100 au, 1 Msun in total, with
               gravitational focusing, v = sqrt(6) x the robust 1D tangential dispersion of the star's 16
               nearest group members (at least 0.3 km/s)
  ends         the group's age (Ratzenboeck et al. 2023b, BHAC15 isochrones with BP-RP; primary), the
               start of its expansion (the time of its smallest traced-back size, if it contracts by > 10%;
               else its age), and 2 Myr
  realisations 50: DR4 proper motions and parallaxes drawn within their errors; a random radial velocity
               offset per star from its group's 1D dispersion (the unknown individual radial velocity);
               ages x U[0.7, 1.3]; completeness U[1, 3]

Disc test, fixed in advance:
  PRIMARY      Upper Sco, Luhman & Esplin (2020) discs (any kind against class III), the disc study's
               strata (SigMA group x colour); logistic regression with stratum intercepts; odds of a disc
               per sd of log10 E_rho to the group age, nominal tracks, 95% interval; plus the median,
               2.5-97.5 percentiles and the fraction below 1 over the 50 realisations.
  Readings     interval above 1: the Orion pattern replicates (more past density, more discs);
               interval below 1: the environmental signature (past density removed discs);
               interval containing 1: no association (as expected if the Orion result is a geometric
               echo of its Lambda* pattern, which Upper Sco lacks: 0.99).
  SECONDARY    (a) E_enc; (b) E_rho beside Lambda*; (c) to the expansion start and to 2 Myr;
               (d) Sco-Cen-wide WISE strong discs, isolated stars, strata group x colour x G.
  Limitations  straight lines (no Galactic potential) over 5-20 Myr; model radial velocities; nothing
               about the embedded phase.

    python scripts/scocen_exposure.py tracks  -> data/results_scocen_exposure_tracks.json (no disc data)
    python scripts/scocen_exposure.py test    -> data/results_scocen_exposure.json
"""
import json
import sys
import warnings

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table, join, unique
from scipy.spatial import cKDTree

from lodestar.paths import DATA, data

import disc_age_env as dae
import disc_checks as dc
import disc_density as dd
import disc_robustness as dr
import disc_validation as dv
import phase_scocen as ps

warnings.filterwarnings("ignore")
AGE_COL = "AgeB-BpRp"
DT = 0.5
K_NN = dae.K_NN
COMP, COMP_RANGE = 1.5, (1.0, 3.0)
N_REAL = 50
B = dae.B_AU / 206265.0
KMS = 1.0227                                   # pc/Myr per km/s


def log(*a):
    print(*a, flush=True)


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c], float), np.nan) if c in t.colnames else np.full(len(t), np.nan)


def group_ages():
    a = dv.ref("J/A+A/678/A71/table1", "ratzenboeck2023_ages")
    cl = Table.read(data("scocen_clusters.ecsv"))
    name = {int(s): f"{str(r).strip()}/{str(g_).strip()}" for s, r, g_ in zip(cl["SigMA"], cl["Region"], cl["Group"])}
    return {name[int(s)]: float(v) for s, v in zip(a["SigMA"], fl(a, AGE_COL)) if int(s) in name and np.isfinite(v)}


def load():
    env = Table.read(data("disc_env_scocen.ecsv"))["dr4_source_id", "group", "lam4"]
    m4 = Table.read(data("scocen_dr4_match.ecsv"))["dr4_source_id", "dr3_source_id", "ra", "dec", "parallax", "parallax_error",
                                                    "pmra", "pmra_error", "pmdec", "pmdec_error"]
    m4["dr4_source_id"] = np.ma.filled(np.ma.asarray(m4["dr4_source_id"]).astype(np.int64), -1)
    t = join(env, unique(m4[m4["dr4_source_id"] > 0], keys="dr4_source_id"), keys="dr4_source_id")
    sg = Table.read(data("scocen_sigma.ecsv"))
    sg = unique(Table({"dr3_source_id": np.asarray(sg["GaiaDR3"], np.int64), "rv_sigma": fl(sg, "RV")}), keys="dr3_source_id")
    t["dr3_source_id"] = np.ma.filled(np.ma.asarray(t["dr3_source_id"]).astype(np.int64), -1)
    return join(t, sg, keys="dr3_source_id", join_type="left")


def tangential(t, rng=None):
    pmra, pmdec, plx = fl(t, "pmra"), fl(t, "pmdec"), fl(t, "parallax")
    if rng is not None:
        pmra = pmra + rng.normal(0, fl(t, "pmra_error"))
        pmdec = pmdec + rng.normal(0, fl(t, "pmdec_error"))
        plx = np.clip(plx + rng.normal(0, fl(t, "parallax_error")), 1.0, None)
    c = SkyCoord(ra=fl(t, "ra") * u.deg, dec=fl(t, "dec") * u.deg, distance=(1000 / plx) * u.pc,
                 pm_ra_cosdec=pmra * u.mas / u.yr, pm_dec=pmdec * u.mas / u.yr,
                 radial_velocity=np.zeros(len(t)) * u.km / u.s, frame="icrs").galactic
    X = np.column_stack([c.cartesian.x.to(u.pc).value, c.cartesian.y.to(u.pc).value, c.cartesian.z.to(u.pc).value])
    vt = np.column_stack([c.velocity.d_x.to(u.km / u.s).value, c.velocity.d_y.to(u.km / u.s).value, c.velocity.d_z.to(u.km / u.s).value])
    return X, vt, X / np.linalg.norm(X, axis=1)[:, None]


def group_motion(t, X, vt, n):
    """Each group's mean space velocity (phase_scocen.group_velocity) and its 1D tangential dispersion."""
    g = np.asarray(t["group"]).astype(str)
    rv = fl(t, "rv_sigma")
    rv_ok = np.isfinite(rv) & (np.abs(rv - np.nanmedian(rv)) < 20)
    allg = ps.group_velocity(n, vt, rv, rv_ok, np.zeros(3), lam=1e-3)
    Vg, s1 = {}, {}
    for gg in np.unique(g):
        k = g == gg
        Vg[gg] = ps.group_velocity(n[k], vt[k], rv[k], rv_ok[k], allg)
        P = np.eye(3)[None] - n[k][:, :, None] * n[k][:, None, :]
        res = vt[k] - P @ Vg[gg]                                       # tangential motion relative to the group's
        s1[gg] = sigma1d(res)
    return Vg, s1


def velocities(t, X, vt, n, Vg, s1, rng=None):
    g = np.asarray(t["group"]).astype(str)
    V = np.empty_like(vt)
    for gg in np.unique(g):
        k = g == gg
        rv = n[k] @ Vg[gg]
        if rng is not None:
            rv = rv + rng.normal(0, s1[gg], k.sum())
        V[k] = vt[k] + rv[:, None] * n[k]
    return V


def sigma1d(v):
    """Robust 1D dispersion of 3D vectors lying in a plane: sqrt(0.5 x sum of squared MAD-scaled spreads)."""
    mad = 1.4826 * np.median(np.abs(v - np.median(v, 0)), 0)
    return float(np.sqrt(0.5 * np.sum(mad ** 2)))


def density(P, comp):
    r = cKDTree(P).query(P, K_NN + 1)[0][:, -1]
    return (K_NN - 1) / (4 / 3 * np.pi * r ** 3) * comp


def local_vrel(X, V, n, g):
    out = np.full(len(X), np.nan)
    for gg in np.unique(g):
        k = np.flatnonzero(g == gg)
        if len(k) < 20:
            continue
        idx = cKDTree(X[k]).query(X[k], k=17)[1][:, 1:]
        for a, i in enumerate(k):
            vv = V[k[idx[a]]]
            vv = vv - (vv @ n[i])[:, None] * n[i]                        # tangential to the star's line of sight
            out[i] = np.sqrt(6) * sigma1d(vv)
    return np.clip(np.nan_to_num(out, nan=2.0), 0.3, None)


def group_sizes(X, V, g, times):
    out = {}
    for gg in np.unique(g):
        k = g == gg
        sizes = np.array([np.median(np.linalg.norm((X[k] - V[k] * KMS * tt) - np.median(X[k] - V[k] * KMS * tt, 0), axis=1)) for tt in times])
        out[gg] = dict(n=int(k.sum()), t_min=float(times[np.argmin(sizes)]), size_now=float(sizes[0]), size_min=float(sizes.min()),
                       contracts=bool(sizes.min() < 0.9 * sizes[0]))
    return out


def exposures(X, V, n, g, ages, comp):
    times = np.arange(0.0, np.ceil(max(ages.values()) + 1) + DT / 2, DT)
    dens = np.array([density(X - V * KMS * tt, comp) for tt in times])
    vrel = local_vrel(X, V, n, g)
    sig = np.pi * B ** 2 * (1 + 2 * dae.G_PC * dae.M_TOT / (B * vrel ** 2))
    rate = dens * sig[None, :] * vrel[None, :] * KMS
    sizes = group_sizes(X, V, g, times)
    t_exp = {gg: (sizes[gg]["t_min"] if sizes[gg]["contracts"] and sizes[gg]["t_min"] > 0 else ages.get(gg, np.nan)) for gg in sizes}
    out = {}
    for var, ends in (("age", ages), ("expansion", t_exp), ("2 Myr", {gg: 2.0 for gg in sizes})):
        E, G = np.full(len(X), np.nan), np.full(len(X), np.nan)
        for gg, T in ends.items():
            k = np.flatnonzero(g == gg)
            if not len(k) or not np.isfinite(T):
                continue
            tt = np.append(times[times < T], T)
            nk = np.vstack([dens[times < T][:, k], np.array([np.interp(T, times, dens[:, i]) for i in k])[None, :]])
            rk = np.vstack([rate[times < T][:, k], np.array([np.interp(T, times, rate[:, i]) for i in k])[None, :]])
            E[k] = np.trapezoid(nk, tt, axis=0)
            G[k] = np.trapezoid(rk, tt, axis=0)
        out[var] = (E, G)
    return out, sizes, t_exp


def realise(t, base, ages, rng=None):
    X, vt, n = tangential(t, rng)
    Vg, s1 = base
    V = velocities(t, X, vt, n, Vg, s1, rng)
    g = np.asarray(t["group"]).astype(str)
    if rng is None:
        a, comp = ages, COMP
    else:
        f = rng.uniform(0.7, 1.3)
        a, comp = {k: v * f for k, v in ages.items()}, rng.uniform(*COMP_RANGE)
    return exposures(X, V, n, g, a, comp)


def tracks():
    t = load()
    ages = group_ages()
    g = np.asarray(t["group"]).astype(str)
    X, vt, n = tangential(t)
    base = group_motion(t, X, vt, n)
    ex, sizes, t_exp = realise(t, base, ages)
    out = {"n": len(t), "n_groups": len(np.unique(g)), "groups_without_age": sorted(set(np.unique(g)) - set(ages)),
           "ages_myr": ages, "t_expansion": t_exp,
           "sizes": {k: {kk: vv for kk, vv in v.items()} for k, v in sizes.items()},
           "median_log10_E": {var: float(np.nanmedian(np.log10(E))) for var, (E, _) in ex.items()},
           "median_E_enc": {var: float(np.nanmedian(G)) for var, (_, G) in ex.items()}}
    us = [k for k in sizes if k.startswith("US/")]
    log(f"Sco-Cen tracks: {len(t)} stars, {out['n_groups']} groups ({len(out['groups_without_age'])} without an age: {out['groups_without_age']})")
    for k in us:
        log(f"   {k:22s} age {ages.get(k, np.nan):5.1f} Myr; size now {sizes[k]['size_now']:5.1f} pc, smallest {sizes[k]['size_min']:5.1f} pc at "
            f"{sizes[k]['t_min']:4.1f} Myr (contracts: {sizes[k]['contracts']}); expansion start {t_exp[k]:.1f}")
    log("   median log10 E_rho: " + ", ".join(f"{k} {v:.2f}" for k, v in out["median_log10_E"].items())
        + "; median E_enc: " + ", ".join(f"{k} {v:.1e}" for k, v in out["median_E_enc"].items()))
    (DATA / "results_scocen_exposure_tracks.json").write_text(json.dumps(out, indent=1))


def odds(y, v, lab, keep, lam=None):
    ok = keep & np.isfinite(v) & (np.isfinite(lam) if lam is not None else True)
    kk = dc.df.informative(lab, y, ok)
    z = (v[kk] - v[kk].mean()) / v[kk].std()
    b, e = dc.df.logit_terms(y[kk].astype(float), [z], lab[kk])
    r = dict(n=int(kk.sum()), n_disc=int(y[kk].sum()), odds=float(np.exp(b[0])),
             ci=[float(np.exp(b[0] - 1.96 * e[0])), float(np.exp(b[0] + 1.96 * e[0]))])
    if lam is not None:
        zl = (lam[kk] - lam[kk].mean()) / lam[kk].std()
        b2, e2 = dc.df.logit_terms(y[kk].astype(float), [zl, z], lab[kk])
        r["joint"] = dict(exposure=float(np.exp(b2[1])), lambda_=float(np.exp(b2[0])),
                          exposure_ci=[float(np.exp(b2[1] - 1.96 * e2[1])), float(np.exp(b2[1] + 1.96 * e2[1]))])
    return r


def test():
    rng = np.random.default_rng(57)
    t = load()
    ages = group_ages()
    X, vt, n = tangential(t)
    base = group_motion(t, X, vt, n)
    pos = {int(s): i for i, s in enumerate(np.asarray(t["dr4_source_id"], np.int64))}
    samples = {}
    s = dd.sample()
    samples["Upper Sco, Luhman & Esplin"] = (s, *dd.strata(s))
    w = dr.with_neighbours("scocen")
    w = w[np.asarray(w["n_nb"]) == 0]
    samples["Sco-Cen, WISE strong discs, isolated"] = (w, *dd.strata(w, gbins=dd.GBINS))
    idx = {k: np.array([pos.get(int(x), -1) for x in np.asarray(v[0]["dr4_source_id"], np.int64)]) for k, v in samples.items()}
    nominal, _, _ = realise(t, base, ages)
    out = {"nominal": {}, "realisations": {}}
    for name, (o, lab, keep) in samples.items():
        y, ii, lam = np.asarray(o["disc"], int), idx[name], fl(o, "lam4")
        ok = ii >= 0
        out["nominal"][name] = {}
        for var, (E, G) in nominal.items():
            vE = np.where(ok, np.log10(E[np.clip(ii, 0, None)]), np.nan)
            vG = np.where(ok, np.log10(G[np.clip(ii, 0, None)]), np.nan)
            out["nominal"][name][var] = dict(E_rho=odds(y, vE, lab, keep, lam), E_enc=odds(y, vG, lab, keep))
        out["nominal"][name]["lambda_alone"] = odds(y, lam, lab, keep)
    reals = {name: {var: {"E_rho": [], "E_enc": [], "E_rho_with_lambda": []} for var in nominal} for name in samples}
    for _ in range(N_REAL):
        r, _, _ = realise(t, base, ages, rng)
        for name, (o, lab, keep) in samples.items():
            y, ii, lam = np.asarray(o["disc"], int), idx[name], fl(o, "lam4")
            ok = ii >= 0
            for var, (E, G) in r.items():
                vE = np.where(ok, np.log10(E[np.clip(ii, 0, None)]), np.nan)
                vG = np.where(ok, np.log10(G[np.clip(ii, 0, None)]), np.nan)
                a = odds(y, vE, lab, keep, lam)
                reals[name][var]["E_rho"].append(a["odds"]); reals[name][var]["E_rho_with_lambda"].append(a["joint"]["exposure"])
                reals[name][var]["E_enc"].append(odds(y, vG, lab, keep)["odds"])
    for name in samples:
        out["realisations"][name] = {var: {k: [float(np.median(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), float(np.mean(np.array(v) < 1))]
                                           for k, v in d.items()} for var, d in reals[name].items()}
    f = lambda d: f"{d['odds']:.2f} [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}]"
    for name in samples:
        nm = out["nominal"][name]
        log(f"\n== {name} ({nm['age']['E_rho']['n']} stars, {nm['age']['E_rho']['n_disc']} discs); Lambda* alone {f(nm['lambda_alone'])}")
        for var in nominal:
            d, q = nm[var], out["realisations"][name][var]
            log(f"   to {var:9s}: E_rho {f(d['E_rho'])} (beside Lambda* {d['E_rho']['joint']['exposure']:.2f}, Lambda* {d['E_rho']['joint']['lambda_']:.2f}); "
                f"E_enc {f(d['E_enc'])}; over {N_REAL} realisations E_rho {q['E_rho'][0]:.2f} [{q['E_rho'][1]:.2f}, {q['E_rho'][2]:.2f}] "
                f"(fraction < 1: {q['E_rho'][3]:.2f}), E_enc {q['E_enc'][0]:.2f}")
    p = out["nominal"]["Upper Sco, Luhman & Esplin"]["age"]["E_rho"]
    verdict = "Orion pattern replicated" if p["ci"][0] > 1 else ("environmental signature" if p["ci"][1] < 1 else "no association")
    out["primary_verdict"] = verdict
    log(f"\n-> PRIMARY (Upper Sco, E_rho to the group age): {f(p)}: {verdict} (Orion 1.39 [1.28, 1.47] over realisations)")
    (DATA / "results_scocen_exposure.json").write_text(json.dumps(out, indent=1))


def posthoc():
    """Added after the primary result, to read the secondary one: the paper notes that the WISE flag gives an
    apparent density effect in Sco-Cen that the infrared census does not confirm. Same nominal E_rho (to the
    group age); WISE isolated stars in Upper Sco and elsewhere; and the stars in both samples with the
    Luhman & Esplin classes against the WISE flag, in the same strata."""
    t = load()
    ages = group_ages()
    X, vt, n = tangential(t)
    nominal, _, _ = realise(t, group_motion(t, X, vt, n), ages)
    E = nominal["age"][0]
    pos = {int(s): i for i, s in enumerate(np.asarray(t["dr4_source_id"], np.int64))}
    logE = lambda o: np.array([np.log10(E[pos[int(x)]]) if int(x) in pos else np.nan for x in np.asarray(o["dr4_source_id"], np.int64)])
    w = dr.with_neighbours("scocen")
    w = w[np.asarray(w["n_nb"]) == 0]
    gw = np.asarray(w["group"]).astype(str)
    out = {}
    for name, sel in (("WISE isolated, Upper Sco groups", np.char.startswith(gw, "US/")), ("WISE isolated, other regions", ~np.char.startswith(gw, "US/"))):
        s = w[sel]
        lab, keep = dd.strata(s, gbins=dd.GBINS)
        out[name] = dict(E_rho=odds(np.asarray(s["disc"], int), logE(s), lab, keep), lambda_=odds(np.asarray(s["disc"], int), fl(s, "lam4"), lab, keep))
    lu = dd.sample()
    wd = dict(zip(np.asarray(w["dr4_source_id"], np.int64), np.asarray(w["disc"], int)))
    both = lu[np.isin(np.asarray(lu["dr4_source_id"], np.int64), list(wd))]
    lab, keep = dd.strata(both)
    yl = np.asarray(both["disc"], int)
    yw = np.array([wd[int(x)] for x in np.asarray(both["dr4_source_id"], np.int64)])
    keepw = dd.strata(Table({"group": both["group"], "bp_rp": both["bp_rp"], "disc": yw}))[1]
    out["same stars, Luhman & Esplin"] = dict(E_rho=odds(yl, logE(both), lab, keep), lambda_=odds(yl, fl(both, "lam4"), lab, keep))
    out["same stars, WISE flag"] = dict(E_rho=odds(yw, logE(both), lab, keepw), lambda_=odds(yw, fl(both, "lam4"), lab, keepw))
    out["same stars, agreement"] = dict(n=int(len(both)), both_disc=int(np.sum((yl == 1) & (yw == 1))), luhman_only=int(np.sum((yl == 1) & (yw == 0))),
                                        wise_only=int(np.sum((yl == 0) & (yw == 1))))
    f = lambda d: f"{d['odds']:.2f} [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}] ({d['n']} stars, {d['n_disc']} discs)"
    log("== post hoc: reading the WISE secondary result (nominal E_rho to the group age; odds per sd)")
    for k, v in out.items():
        if "E_rho" in v:
            log(f"   {k:34s} E_rho {f(v['E_rho'])}; Lambda* {v['lambda_']['odds']:.2f} [{v['lambda_']['ci'][0]:.2f}, {v['lambda_']['ci'][1]:.2f}]")
    a_ = out["same stars, agreement"]
    log(f"   same {a_['n']} stars: discs in both {a_['both_disc']}, Luhman only {a_['luhman_only']}, WISE only {a_['wise_only']}")
    (DATA / "results_scocen_exposure_posthoc.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"tracks": tracks, "test": test, "posthoc": posthoc}[sys.argv[1] if len(sys.argv) > 1 else "tracks"]()
