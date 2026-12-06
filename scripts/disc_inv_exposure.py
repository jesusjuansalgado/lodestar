"""
Investigation G2: environmental exposure since the groups began to expand, with propagated
uncertainties (brief, section 3.2).

Quantities (all reconstructed post-expansion, model-dependent; none reaches the embedded phase):
  E_rho      integral of the star's density along its straight-line track, E = int n(t) dt
             (stars pc^-3 Myr), n from the 8th-neighbour separation on the sky as in
             disc_traceback.py (an upper-bound estimator) times the completeness factor
  E_enc      expected number of encounters closer than 100 au, int n sigma(v) v dt, with v the
             star's local relative velocity (sqrt(6) x the 1D tangential dispersion of its 16
             nearest group members on the sky, at least 0.3 km/s) and gravitational focusing for
             1 Msun in total -- instead of the fixed 2 km/s of disc_traceback.py
Integration ends (three variants): the group's literature age; the time at which the traced-back
group is smallest (the start of its expansion; the age where the group does not contract); and a
fixed 2 Myr.
Uncertainties: in each of 50 realisations the DR4 proper motions and parallaxes are drawn within
their errors, the group ages are scaled by a factor uniform in [0.7, 1.3], and the completeness
factor is uniform in [2, 5]. For each realisation and variant, the odds of a disc per standard
deviation of log E (within the primary strata), alone and with Lambda*; the summary is the median
and the 2.5-97.5 percentiles over realisations.

Exploratory.
    python scripts/disc_inv_exposure.py   -> data/results_inv_exposure.json
"""
import json
import warnings

import numpy as np
from astropy.table import Table, join
from scipy.spatial import cKDTree

from lodestar.paths import DATA, data

import disc_age_env as dae
import disc_checks as dc
import disc_density as dd
import disc_traceback as dt

warnings.filterwarnings("ignore")
N_REAL = 50
B = dae.B_AU / 206265.0


def log(*a):
    print(*a, flush=True)


def local_vrel(P, Vkms, g):
    """sqrt(6) x robust 1D tangential dispersion of the 16 nearest members of the same group on the sky (km/s)."""
    out = np.full(len(P), np.nan)
    for gg in np.unique(g):
        k = np.flatnonzero(g == gg)
        if len(k) < 20:
            continue
        idx = cKDTree(P[k]).query(P[k], k=17)[1][:, 1:]
        vv = Vkms[k][idx]                                              # (n, 16, 2)
        mad = 1.4826 * np.median(np.abs(vv - np.median(vv, axis=1, keepdims=True)), axis=1)
        out[k] = np.sqrt(6) * np.sqrt(0.5 * np.sum(mad ** 2, axis=1))
    return np.clip(np.nan_to_num(out, nan=2.0), 0.3, None)


def one_realisation(s, rng, scale_err=True):
    s2 = s.copy()
    if scale_err:
        s2["pmra"] = np.asarray(s["pmra"], float) + rng.normal(0, np.asarray(s["pmra_error"], float))
        s2["pmdec"] = np.asarray(s["pmdec"], float) + rng.normal(0, np.asarray(s["pmdec_error"], float))
        plx = np.asarray(s["parallax"], float) + rng.normal(0, np.asarray(s["parallax_error"], float))
        s2["parallax"] = np.clip(plx, 0.5, None)
    P0, Vp, _, _, _ = dt.frame(s2)
    g = np.asarray(s2["group"]).astype(str)
    fage = rng.uniform(0.7, 1.3) if scale_err else 1.0
    comp = rng.uniform(2.0, 5.0) if scale_err else dae.COMPLETENESS
    ages = {gg: a * fage for gg, a in dae.AGES.items()}
    sizes = dt.group_sizes(P0, Vp, g)
    t_exp = {gg: (sizes[gg]["t_min"] if sizes[gg]["contracts"] else ages[gg]) for gg in ages}
    times = dt.T_GRID
    n = np.array([dt.density(P0 - Vp * t) for t in times]) / dae.COMPLETENESS * comp     # (nt, nstar)
    vrel = local_vrel(P0, Vp / dt.KMS_TO_PC_MYR, g)
    sig = np.pi * B ** 2 * (1 + 2 * dae.G_PC * dae.M_TOT / (B * vrel ** 2))
    rate = n * sig[None, :] * vrel[None, :] * dt.KMS_TO_PC_MYR
    out = {}
    for var, ends in (("age", ages), ("expansion", t_exp), ("2 Myr", {gg: 2.0 for gg in ages})):
        E = np.full(len(s), np.nan)
        G = np.full(len(s), np.nan)
        for gg, T in ends.items():
            k = np.flatnonzero(g == gg)
            tt = np.append(times[times < T], T)
            nn = np.array([np.interp(T, times, n[:, i]) for i in k])
            rr = np.array([np.interp(T, times, rate[:, i]) for i in k])
            nk = np.vstack([n[times < T][:, k], nn[None, :]])
            rk = np.vstack([rate[times < T][:, k], rr[None, :]])
            E[k] = np.trapezoid(nk, tt, axis=0)
            G[k] = np.trapezoid(rk, tt, axis=0)
        out[var] = (E, G)
    return out, dict(t_exp=t_exp, fage=fage, comp=comp)


def odds_sd(o, v, lab, keep):
    y = np.asarray(o["disc"], int)
    ok = keep & np.isfinite(v)
    kk = dc.df.informative(lab, y, ok)
    z = (v[kk] - v[kk].mean()) / v[kk].std()
    lam = np.asarray(o["lam4"], float)[kk]
    zl = (lam - lam.mean()) / lam.std()
    b1, _ = dc.df.logit_terms(y[kk].astype(float), [z], lab[kk])
    b2, _ = dc.df.logit_terms(y[kk].astype(float), [zl, z], lab[kk])
    return float(np.exp(b1[0])), float(np.exp(b2[1])), float(np.exp(b2[0]))


def main():
    rng = np.random.default_rng(32)
    s, _, _ = dt.sample()
    t4 = Table.read(data("orion_dr4_match.ecsv"))["dr4_source_id", "parallax_error"]
    s = join(s, t4, keys="dr4_source_id", join_type="left")
    o = dc.sample()
    g = np.asarray(o["group"]).astype(str)
    o = o[np.isin(g, dc.NAMED) & (np.asarray(o["disc12"], int) >= 0)]
    pos = {int(x): i for i, x in enumerate(np.asarray(s["dr4_source_id"], np.int64))}
    oi = np.array([pos.get(int(x), -1) for x in np.asarray(o["dr4_source_id"], np.int64)])
    o = o[oi >= 0]
    oi = oi[oi >= 0]
    lab, keep = dc.quiet(dd.strata, o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    res = {var: {"E": [], "G": [], "E_joint": [], "G_joint": [], "lam_joint_E": []} for var in ("age", "expansion", "2 Myr")}
    nominal, meta0 = one_realisation(s, rng, scale_err=False)
    out = {"nominal": {}, "t_expansion_nominal": meta0["t_exp"]}
    log(f"== G2 exposure: expansion starts (Myr, nominal): {meta0['t_exp']}")
    for var, (E, G) in nominal.items():
        e1 = odds_sd(o, np.log10(E[oi]), lab, keep)
        g1 = odds_sd(o, np.log10(G[oi]), lab, keep)
        out["nominal"][var] = dict(E=e1, G=g1, median_E=float(np.nanmedian(E[oi])), median_G=float(np.nanmedian(G[oi])))
        log(f"   nominal, to {var:9s}: E_rho odds/sd {e1[0]:.2f} (with Lambda*: {e1[1]:.2f}, Lambda* {e1[2]:.2f}); "
            f"E_enc {g1[0]:.2f} (with Lambda*: {g1[1]:.2f}); median E_enc {np.nanmedian(G[oi]):.2e}")
    for i in range(N_REAL):
        r, meta = one_realisation(s, rng)
        for var, (E, G) in r.items():
            e1 = odds_sd(o, np.log10(E[oi]), lab, keep)
            g1 = odds_sd(o, np.log10(G[oi]), lab, keep)
            res[var]["E"].append(e1[0]); res[var]["E_joint"].append(e1[1]); res[var]["lam_joint_E"].append(e1[2])
            res[var]["G"].append(g1[0]); res[var]["G_joint"].append(g1[1])
    out["realisations"] = N_REAL
    out["mc"] = {}
    log(f"   over {N_REAL} realisations (proper motions, parallaxes, ages x U[0.7,1.3], completeness U[2,5]):")
    for var, d in res.items():
        q = {k: [float(np.median(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), float(np.mean(np.array(v) < 1))]
             for k, v in d.items()}
        out["mc"][var] = q
        log(f"      to {var:9s}: E_rho {q['E'][0]:.2f} [{q['E'][1]:.2f}, {q['E'][2]:.2f}] (fraction < 1: {q['E'][3]:.2f}); "
            f"with Lambda* {q['E_joint'][0]:.2f}; E_enc {q['G'][0]:.2f} [{q['G'][1]:.2f}, {q['G'][2]:.2f}]; Lambda* beside E_rho {q['lam_joint_E'][0]:.2f}")
    (DATA / "results_inv_exposure.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
