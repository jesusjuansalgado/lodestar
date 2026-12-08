"""
Level 2 of the dynamical reconstruction: tracks integrated in a Galactic potential instead of straight lines,
for Orion (the paper's sky-plane traceback) and Upper Sco (3D tracks of scocen_exposure.py).

Level 1 (the paper): straight lines, P(t) = P0 - V t, with group radial velocities (Orion) or model radial
velocities (Sco-Cen). Level 2: every star's orbit integrated backwards with galpy (Bovy 2015) in MWPotential2014
(R0 = 8 kpc, v0 = 220 km/s, Schoenrich et al. 2010 solar motion), from the same initial conditions. The same
orbits integrated with no potential reproduce the straight lines (checked), so the Galactic correction is
Delta_i(t) = X_pot(t) - X_free(t): tidal stretching and compression, vertical oscillation and the Coriolis
terms, differential between stars. Level 2 tracks are the Level 1 tracks plus Delta (in Orion projected on
the paper's sky plane and scaled to its reference distance).

For each region and level, from the same density estimators as the paper (Orion: 8th neighbour on the sky;
Upper Sco: 8th neighbour in 3D): the density at the group's age, the highest density along the track, the
density integrated to the group's age and the encounter optical depth within 100 au (focusing, local relative
velocities). Reported: how far Delta moves the stars; how the quantities change (median ratio, Spearman
between levels); the odds of a disc per sd within strata at both levels (Orion: isolated test stars, WISE
strong discs, group x colour x G; Upper Sco: Luhman & Esplin, group x colour); and the encounter budget.
Nominal tracks only (Level 1 uncertainties are in disc_inv_exposure.py and scocen_exposure.py). Also, for the
Level 1 uncertainties: the reliability of log E_rho and log tau across 20 realisations of each region's
Monte Carlo (proper motions, parallaxes, ages, completeness; in Sco-Cen also a radial-velocity offset per star),
1 - mean within-star variance / total variance. It is a lower bound for rankings, since the age and
completeness factors shift every star together; it sets how much noise dilutes the odds per sd.

Needs galpy (pip install galpy).
    python scripts/dynamics_level2.py   -> data/results_dynamics_level2.json
"""
import json
import warnings

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table, join
from galpy.orbit import Orbit
from galpy.potential import MWPotential2014, NullPotential
from scipy.stats import spearmanr

from lodestar.paths import DATA, data

import disc_age_env as dae
import disc_checks as dc
import disc_density as dd
import disc_inv_exposure as dix
import disc_traceback as dt
import scocen_exposure as se

warnings.filterwarnings("ignore")
GALPY = dict(ro=8.0, vo=220.0, zo=0.0208, solarmotion="schoenrich")
KMS = 1.0227
B = dae.B_AU / 206265.0


def log(*a):
    print(*a, flush=True)


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c], float), np.nan) if c in t.colnames else np.full(len(t), np.nan)


def galactic_delta(ra, dec, dist, pmra, pmdec, rv, times, Xhelio):
    """Delta(t) = X_pot(t) - X_free(t) in heliocentric Galactic axes (pc), and the free-orbit check."""
    c = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, distance=dist * u.pc, pm_ra_cosdec=pmra * u.mas / u.yr,
                 pm_dec=pmdec * u.mas / u.yr, radial_velocity=rv * u.km / u.s, frame="icrs")
    ts = -np.asarray(times) * u.Myr
    pos = {}
    for name, pot in (("pot", MWPotential2014), ("free", NullPotential())):
        o = Orbit(c, **GALPY)
        o.integrate(ts, pot, method="dop853_c")
        pos[name] = 1000 * np.stack([o.x(ts), o.y(ts), o.z(ts)], axis=-1)          # (n, nt, 3) pc, galpy axes
    # galpy -> heliocentric Galactic axes, from the present positions (an affine fit; checked orthogonal)
    G0 = pos["free"][:, 0, :]
    A, *_ = np.linalg.lstsq(np.column_stack([G0, np.ones(len(G0))]), Xhelio, rcond=None)
    Rm = A[:3].T
    free_lin = Xhelio[:, None, :] + np.einsum("ij,ntj->nti", Rm, pos["free"] - pos["free"][:, :1, :]) - Xhelio[:, None, :]
    delta = np.einsum("ij,ntj->nti", Rm, pos["pot"] - pos["free"])
    return delta, Rm, free_lin


def quantities(tracks, density, g, ages, times, vrel):
    """Per star: density at the group's age, peak to it, integral to it, encounter optical depth to it."""
    dens = np.array([density(tracks[:, k, :]) for k in range(len(times))])                # (nt, n)
    sig = np.pi * B ** 2 * (1 + 2 * dae.G_PC * dae.M_TOT / (B * vrel ** 2))
    rate = dens * sig[None, :] * vrel[None, :] * KMS
    n = tracks.shape[0]
    out = {k: np.full(n, np.nan) for k in ("n_age", "n_peak", "E_rho", "tau")}
    for gg, T in ages.items():
        k = np.flatnonzero(g == gg)
        if not len(k) or not np.isfinite(T):
            continue
        sel = times < T
        tt = np.append(times[sel], T)
        for i in k:
            d_i = np.append(dens[sel, i], np.interp(T, times, dens[:, i]))
            r_i = np.append(rate[sel, i], np.interp(T, times, rate[:, i]))
            out["n_age"][i], out["n_peak"][i] = d_i[-1], d_i.max()
            out["E_rho"][i], out["tau"][i] = np.trapezoid(d_i, tt), np.trapezoid(r_i, tt)
    return out, dens


def compare(name, q1, q2, idx, y, lab, keep, group_ages):
    r = {}
    for k in ("n_age", "n_peak", "E_rho", "tau"):
        a, b = np.log10(q1[k][idx]), np.log10(q2[k][idx])
        ok = np.isfinite(a) & np.isfinite(b)
        res = {"median_ratio_L2_L1": float(10 ** np.median(b[ok] - a[ok])), "spearman_L1_L2": float(spearmanr(a[ok], b[ok]).statistic)}
        for lev, v in (("L1", a), ("L2", b)):
            kk = dc.df.informative(lab, y, keep & np.isfinite(v))
            z = (v[kk] - v[kk].mean()) / v[kk].std()
            bb, e = dc.df.logit_terms(y[kk].astype(float), [z], lab[kk])
            res[lev] = dict(n=int(kk.sum()), odds=float(np.exp(bb[0])), ci=[float(np.exp(bb[0] - 1.96 * e[0])), float(np.exp(bb[0] + 1.96 * e[0]))])
        r[k] = res
    p1, p2 = 1 - np.exp(-q1["tau"][idx]), 1 - np.exp(-q2["tau"][idx])
    r["budget"] = dict(max_p_enc_L1=float(np.nanmax(p1)), max_p_enc_L2=float(np.nanmax(p2)),
                       median_tau_L1=float(np.nanmedian(q1["tau"][idx])), median_tau_L2=float(np.nanmedian(q2["tau"][idx])),
                       max_peak_density_L1=float(np.nanmax(q1["n_peak"][idx])), max_peak_density_L2=float(np.nanmax(q2["n_peak"][idx])))
    f = lambda d: f"{d['odds']:.2f} [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}]"
    lab_ = {"n_age": "density at the age", "n_peak": "peak density", "E_rho": "integrated density", "tau": "encounter optical depth"}
    for k, v in r.items():
        if k != "budget":
            log(f"   {lab_[k]:24s} L1 {f(v['L1'])}  L2 {f(v['L2'])}  (L2/L1 median {v['median_ratio_L2_L1']:.2f}, Spearman {v['spearman_L1_L2']:+.3f})")
    bu = r["budget"]
    log(f"   budget: max encounter probability L1 {100 * bu['max_p_enc_L1']:.2f}%, L2 {100 * bu['max_p_enc_L2']:.2f}%; "
        f"highest peak density L1 {bu['max_peak_density_L1']:.0f}, L2 {bu['max_peak_density_L2']:.0f} pc^-3")
    return r


def displacement(delta, times, g, ages):
    """|Delta| at each star's group age, and its spread within groups (what changes relative positions)."""
    mag, rel = [], []
    for gg, T in ages.items():
        k = np.flatnonzero(g == gg)
        if len(k) < 10 or not np.isfinite(T):
            continue
        j = int(np.argmin(np.abs(times - T)))
        d = delta[k, j, :]
        mag.extend(np.linalg.norm(d, axis=1).tolist())
        rel.extend(np.linalg.norm(d - np.median(d, 0), axis=1).tolist())
    return dict(median_abs_pc=float(np.median(mag)), median_relative_pc=float(np.median(rel)), p95_relative_pc=float(np.percentile(rel, 95)))


def orion():
    s, _, _ = dt.sample()
    P0, Vp, dref, X, V = dt.frame(s)
    n0 = (X / np.linalg.norm(X, axis=1)[:, None]).mean(0); n0 /= np.linalg.norm(n0)
    e1 = np.cross([0.0, 0.0, 1.0], n0); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n0, e1)
    times = dt.T_GRID
    delta, Rm, free_lin = galactic_delta(fl(s, "ra"), fl(s, "dec"), 1000 / fl(s, "parallax"), fl(s, "pmra"), fl(s, "pmdec"),
                                         fl(s, "rv"), times, X)
    free_err = check_free(free_lin, Xh_minus(X, V, times))
    scale = dref / np.linalg.norm(X, axis=1)
    dsky = np.stack([delta @ e1, delta @ e2], axis=-1) * scale[:, None, None]
    L1 = P0[:, None, :] - Vp[:, None, :] * times[None, :, None]
    L2 = L1 + dsky
    g = np.asarray(s["group"]).astype(str)
    vrel = dix.local_vrel(P0, Vp / KMS, g)
    q1, _ = quantities(L1, dt.density, g, dae.AGES, times, vrel)
    q2, _ = quantities(L2, dt.density, g, dae.AGES, times, vrel)
    o = dc.sample()
    go = np.asarray(o["group"]).astype(str)
    o = o[np.isin(go, dc.NAMED) & (np.asarray(o["disc12"], int) >= 0)]
    pos = {int(x): i for i, x in enumerate(np.asarray(s["dr4_source_id"], np.int64))}
    oi = np.array([pos.get(int(x), -1) for x in np.asarray(o["dr4_source_id"], np.int64)])
    o, oi = o[oi >= 0], oi[oi >= 0]
    lab, keep = dc.quiet(dd.strata, o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    log(f"\n== Orion: {len(s)} stars on the sky plane, groups traced to {dae.AGES} Myr; free-orbit check {free_err:.2e} pc")
    disp = displacement(delta, times, g, dae.AGES)
    log(f"   Galactic correction at the group ages: median |Delta| {disp['median_abs_pc']:.2f} pc; relative to the group "
        f"{disp['median_relative_pc']:.3f} pc (95%: {disp['p95_relative_pc']:.3f})")
    r = compare("Orion", q1, q2, oi, np.asarray(o["disc"], int), lab, keep, dae.AGES)
    return dict(n=len(s), n_test=int(len(o)), free_orbit_check_pc=free_err, rotation_orthogonality=float(np.abs(Rm @ Rm.T - np.eye(3)).max()),
                displacement=disp, quantities=r)


def check_free(free_lin, vt):
    """Free orbits against straight lines, up to the common offset from the Sun's own motion (pc)."""
    d = free_lin + vt
    return float(np.nanmax(np.abs(d - np.nanmedian(d, axis=0, keepdims=True))))


def Xh_minus(X, V, times):
    """Straight lines X - V t (pc, V in pc/Myr) minus the present position, for the free-orbit check."""
    return V[:, None, :] * times[None, :, None]


def upper_sco():
    t = se.load()
    ages = se.group_ages()
    X, vt, n = se.tangential(t)
    Vg, s1 = se.group_motion(t, X, vt, n)
    V = se.velocities(t, X, vt, n, Vg, s1)
    rv = np.einsum("ij,ij->i", V, n)
    times = np.arange(0.0, np.ceil(max(ages.values()) + 1) + se.DT / 2, se.DT)
    delta, Rm, free_lin = galactic_delta(fl(t, "ra"), fl(t, "dec"), 1000 / fl(t, "parallax"), fl(t, "pmra"), fl(t, "pmdec"), rv, times, X)
    free_err = check_free(free_lin, Xh_minus(X, V * KMS, times))
    L1 = X[:, None, :] - V[:, None, :] * KMS * times[None, :, None]
    L2 = L1 + delta
    g = np.asarray(t["group"]).astype(str)
    vrel = se.local_vrel(X, V, n, g)
    dens3 = lambda P: se.density(P, se.COMP)
    q1, _ = quantities(L1, dens3, g, ages, times, vrel)
    q2, _ = quantities(L2, dens3, g, ages, times, vrel)
    s = dd.sample()
    pos = {int(x): i for i, x in enumerate(np.asarray(t["dr4_source_id"], np.int64))}
    si = np.array([pos.get(int(x), -1) for x in np.asarray(s["dr4_source_id"], np.int64)])
    s, si = s[si >= 0], si[si >= 0]
    lab, keep = dd.strata(s)
    log(f"\n== Upper Sco (all 9 111 Sco-Cen stars traced in 3D; ages Ratzenboeck et al. 2023b); free-orbit check {free_err:.2e} pc")
    us_ages = {k: v for k, v in ages.items() if k.startswith("US/")}
    disp = displacement(delta, times, g, us_ages)
    log(f"   Galactic correction at the group ages: median |Delta| {disp['median_abs_pc']:.2f} pc; relative to the group "
        f"{disp['median_relative_pc']:.3f} pc (95%: {disp['p95_relative_pc']:.3f})")
    r = compare("Upper Sco", q1, q2, si, np.asarray(s["disc"], int), lab, keep, ages)
    return dict(n=len(t), n_test=int(len(s)), free_orbit_check_pc=free_err, rotation_orthogonality=float(np.abs(Rm @ Rm.T - np.eye(3)).max()),
                displacement=disp, quantities=r)


def reliability(n_real=20, seed=3):
    rng = np.random.default_rng(seed)
    rel = lambda M: float(1 - np.nanmean(np.nanvar(np.log10(M), axis=0)) /
                          (np.nanvar(np.nanmean(np.log10(M), axis=0)) + np.nanmean(np.nanvar(np.log10(M), axis=0))))
    s, _, _ = dt.sample()
    s = join(s, Table.read(data("orion_dr4_match.ecsv"))["dr4_source_id", "parallax_error"], keys="dr4_source_id", join_type="left")
    o = dc.sample()
    o = o[np.isin(np.asarray(o["group"]).astype(str), dc.NAMED) & (np.asarray(o["disc12"], int) >= 0)]
    pos = {int(x): i for i, x in enumerate(np.asarray(s["dr4_source_id"], np.int64))}
    oi = np.array([pos.get(int(x), -1) for x in np.asarray(o["dr4_source_id"], np.int64)]); oi = oi[oi >= 0]
    E, G = [], []
    for _ in range(n_real):
        r, _ = dc.quiet(dix.one_realisation, s, rng)
        E.append(r["age"][0][oi]); G.append(r["age"][1][oi])
    out = {"Orion": dict(n=int(len(oi)), E_rho=rel(np.array(E)), tau=rel(np.array(G)))}
    t = se.load(); ages = se.group_ages(); X, vt, n = se.tangential(t); base = se.group_motion(t, X, vt, n)
    u_ = dd.sample(); pos = {int(x): i for i, x in enumerate(np.asarray(t["dr4_source_id"], np.int64))}
    ui = np.array([pos.get(int(x), -1) for x in np.asarray(u_["dr4_source_id"], np.int64)]); ui = ui[ui >= 0]
    E, G = [], []
    for _ in range(n_real):
        r, _, _ = se.realise(t, base, ages, rng)
        E.append(r["age"][0][ui]); G.append(r["age"][1][ui])
    out["Upper Sco"] = dict(n=int(len(ui)), E_rho=rel(np.array(E)), tau=rel(np.array(G)))
    log("\n== Level 1 uncertainties: reliability of log E_rho / log tau over 20 realisations: "
        + "; ".join(f"{k} {v['E_rho']:.2f} / {v['tau']:.2f} (n {v['n']})" for k, v in out.items()))
    return out


def main():
    out = {"potential": "MWPotential2014", "galpy": GALPY, "Orion": orion(), "Upper Sco": upper_sco(), "reliability_level1": reliability()}
    (DATA / "results_dynamics_level2.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
