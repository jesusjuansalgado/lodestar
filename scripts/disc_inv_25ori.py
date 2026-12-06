"""
Investigation I7: the formation history of 25 Ori (brief, section 8).

  field        The warm population's velocities relative to the cold cluster, fitted as a linear
               field v = v0 + A r on the sky (positions in pc, velocities in km/s): expansion
               (trace / 2), rotation (antisymmetric part), and the anisotropy of the symmetric
               part (its two eigenvalues and orientation), with a bootstrap over stars. The same
               for the cold cluster about its own centre.
  clocks       Expansion time 1/kappa against the traceback convergence time (disc_origins.py)
               and the stellar ages from log g (disc_origins.py).
  age gradient Within the warm population, age indicators (DR4 log g residual, combined age,
               photometric dM) against the distance from the cold cluster and the outward velocity.
  depth        Median distances of the cold and warm populations: a projection of unrelated
               structures would usually put them at different distances.
  RV           Radial-velocity means and dispersions (APOGEE, Gaia-ESO, DR4; disc_spectra.py)
               against the tangential ones.
  chemistry    [Fe/H] of the cold and warm populations from GALAH DR4 (flag 0) and APOGEE DR17.
               Pre-main-sequence abundances from these pipelines are uncertain; read as a check
               for a gross difference only.

Exploratory.
    python scripts/disc_inv_25ori.py   -> data/results_inv_25ori.json
"""
import io
import json
import warnings
from pathlib import Path

import numpy as np
import requests
from astropy.io.votable import parse_single_table
from astropy.table import Table, join
from scipy.stats import mannwhitneyu, spearmanr

from lodestar.paths import DATA, data

import disc_checks as dc
import disc_origins as dor
import disc_spectra as dsp
import disc_validation as dv

warnings.filterwarnings("ignore")
G25 = "25 Ori/OB1a"
PC_KMS_TO_MYR = 0.9778


def log(*a):
    print(*a, flush=True)


def linear_field(r, v):
    X = np.column_stack([np.ones(len(r)), r])
    B = np.linalg.lstsq(X, v, rcond=None)[0]          # (3, 2): v0 and A^T
    A = B[1:].T
    kappa = 0.5 * np.trace(A)
    omega = 0.5 * (A[1, 0] - A[0, 1])
    S = 0.5 * (A + A.T)
    ev, evec = np.linalg.eigh(S)
    pa = float(np.degrees(np.arctan2(evec[1, 1], evec[0, 1])) % 180)
    return dict(kappa=float(kappa), omega=float(omega), s_min=float(ev[0]), s_max=float(ev[1]), pa_major=pa)


def boot_field(r, v, rng, n=1000):
    base = linear_field(r, v)
    bs = [linear_field(r[i], v[i]) for i in (rng.integers(0, len(r), len(r)) for _ in range(n))]
    out = {}
    for k in ("kappa", "omega", "s_min", "s_max"):
        x = np.array([b[k] for b in bs])
        out[k] = dict(value=base[k], ci95=[float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))])
    out["pa_major"] = base["pa_major"]
    t = PC_KMS_TO_MYR / np.array([b["kappa"] for b in bs])
    t = t[np.isfinite(t) & (t > 0)]
    out["expansion_time_myr"] = dict(value=float(PC_KMS_TO_MYR / base["kappa"]) if base["kappa"] > 0 else None,
                                     ci95=[float(np.percentile(t, 2.5)), float(np.percentile(t, 97.5))] if len(t) else None)
    return out


def metallicities():
    out = {}
    for name, src, cols, fe, flag in (("galah", "J/other/PASA/42.51/allstar", "GaiaDR3,Teff,logg,[Fe/H],e_[Fe/H],f_[Fe/H]", "[Fe/H]", "f_[Fe/H]"),
                                      ("apogee", "III/286/catalog", "GaiaEDR3,Teff,logg,[Fe/H],e_[Fe/H],[M/H],AFlag", "[Fe/H]", None)):
        f = Path(data(f"ref_{name}_feh_orion.ecsv"))
        if not f.exists():
            r = requests.get(dv.VIZ, params={"-source": src, "-out.max": "unlimited", "-out": cols, **dsp.BOX}, timeout=900)
            r.raise_for_status()
            t = parse_single_table(io.BytesIO(r.content)).to_table()
            t[[c for c in t.colnames if t[c].dtype.kind != "O"]].write(f, format="ascii.ecsv", overwrite=True)
        t = Table.read(f)
        idc = "GaiaEDR3" if "GaiaEDR3" in t.colnames else "GaiaDR3"
        ids = np.ma.filled(np.ma.asarray(t[idc]).astype(np.int64), -1)
        v = dv.fl(t, [c for c in t.colnames if c.replace("_", "").lower() in ("[fe/h]", "feh", "fe/h") or c in ("__Fe_H_", "[Fe/H]")][0])
        good = np.isfinite(v)
        if flag:
            fc = [c for c in t.colnames if c.startswith("f_") and "Fe" in c]
            if fc:
                good &= dv.fl(t, fc[0]) == 0
        out[name] = Table({"dr3_source_id": ids[good], f"feh_{name}": v[good]})
    return out


def main():
    rng = np.random.default_rng(25)
    ft = dor.frame_table()
    import disc_generations as dgn
    vel, _ = dgn.assign_components()
    ft = join(ft, vel["dr4_source_id", "vcomp"], keys="dr4_source_id")
    g = np.asarray(ft["grp_all"]).astype(str)
    vc = np.asarray(ft["vcomp"]).astype(str)
    P = np.column_stack([ft["px"], ft["py"]])
    V = np.column_stack([ft["vx"], ft["vy"]])
    cold = (g == G25) & (vc == f"{G25}|cold")
    warm = (g == G25) & np.isin(vc, [f"{G25}|mid", f"{G25}|hot"])
    pc, vcold = np.median(P[cold], 0), np.median(V[cold], 0)
    out = {"n_cold": int(cold.sum()), "n_warm": int(warm.sum())}
    r, v = P - pc, V - vcold
    okw = warm & (np.linalg.norm(v, axis=1) < 6)
    okc = cold & (np.linalg.norm(v, axis=1) < 3)
    out["warm_field"] = boot_field(r[okw], v[okw], rng)
    out["cold_field"] = boot_field(r[okc], v[okc], rng)
    W, C = out["warm_field"], out["cold_field"]
    log(f"== 25 Ori velocity field about the cold cluster ({okw.sum()} warm, {okc.sum()} cold stars)")
    for nm, F in (("warm", W), ("cold", C)):
        log(f"   {nm}: expansion {F['kappa']['value']:+.3f} [{F['kappa']['ci95'][0]:+.3f}, {F['kappa']['ci95'][1]:+.3f}] km/s/pc"
            f" (time {F['expansion_time_myr']['value']} Myr, 95% {F['expansion_time_myr']['ci95']}); rotation {F['omega']['value']:+.3f} "
            f"[{F['omega']['ci95'][0]:+.3f}, {F['omega']['ci95'][1]:+.3f}]; principal rates {F['s_min']['value']:+.3f} / {F['s_max']['value']:+.3f} "
            f"(major axis PA {F['pa_major']:.0f} deg)")
    # depth: distances of the two populations
    o_all = Table.read(data("disc_env_orion.ecsv"))["dr4_source_id", "X", "Y", "Z"]
    t = join(ft[cold | warm], o_all, keys="dr4_source_id")
    d = np.sqrt(np.asarray(t["X"], float) ** 2 + np.asarray(t["Y"], float) ** 2 + np.asarray(t["Z"], float) ** 2)
    tc = np.char.endswith(np.asarray(t["vcomp"]).astype(str), "|cold")
    diff = [np.median(d[~tc][rng.integers(0, (~tc).sum(), (~tc).sum())]) - np.median(d[tc][rng.integers(0, tc.sum(), tc.sum())]) for _ in range(2000)]
    out["depth"] = dict(cold_median_pc=float(np.median(d[tc])), warm_median_pc=float(np.median(d[~tc])),
                        warm_minus_cold_pc=float(np.median(d[~tc]) - np.median(d[tc])), ci95=[float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
                        cold_iqr=float(np.subtract(*np.percentile(d[tc], [75, 25]))), warm_iqr=float(np.subtract(*np.percentile(d[~tc], [75, 25]))))
    D = out["depth"]
    log(f"   distances: cold {D['cold_median_pc']:.1f} pc (IQR {D['cold_iqr']:.1f}), warm {D['warm_median_pc']:.1f} (IQR {D['warm_iqr']:.1f}); "
        f"warm - cold {D['warm_minus_cold_pc']:+.1f} [{D['ci95'][0]:+.1f}, {D['ci95'][1]:+.1f}] pc")
    # age gradient within the warm population
    o = dc.sample()
    o, _ = dsp.attach(o)
    pos = {int(s): i for i, s in enumerate(np.asarray(ft["dr4_source_id"], np.int64))}
    oi = np.array([pos.get(int(s), -1) for s in np.asarray(o["dr4_source_id"], np.int64)])
    inw = np.array([i >= 0 and warm[i] for i in oi])
    rr = np.full(len(o), np.nan)
    vo = np.full(len(o), np.nan)
    k = np.flatnonzero(inw)
    rr[k] = np.linalg.norm(r[oi[k]], axis=1)
    vo[k] = np.sum(r[oi[k]] * v[oi[k]], axis=1) / np.maximum(rr[k], 1e-6)
    out["age_gradient"] = {}
    log("   age indicators in the warm population (higher = older) against distance from the cold cluster and outward velocity:")
    for ind in ("dr4_logg_res", "age_comb", "dM"):
        if ind not in o.colnames:
            continue
        a = np.asarray(o[ind], float)
        ok = inw & np.isfinite(a) & np.isfinite(rr)
        if ok.sum() < 20:
            continue
        r1, r2 = spearmanr(a[ok], rr[ok]), spearmanr(a[ok], vo[ok])
        out["age_gradient"][ind] = dict(n=int(ok.sum()), rho_distance=float(r1.statistic), p_distance=float(r1.pvalue),
                                        rho_vout=float(r2.statistic), p_vout=float(r2.pvalue))
        log(f"      {ind:14s} n={ok.sum():4d}: with distance {r1.statistic:+.2f} (p={r1.pvalue:.2g}); with outward velocity {r2.statistic:+.2f} (p={r2.pvalue:.2g})")
    # radial velocities
    rv, rve = np.asarray(o["rv_comb"], float), np.asarray(o["rv_comb_err"], float)
    src = dv.st(o, "rv_src")
    inc = np.array([i >= 0 and cold[i] for i in oi])
    out["rv"] = {}
    for nm, sel in (("cold", inc), ("warm", inw)):
        for s_ in ("APOGEE", "all"):
            kk = sel & np.isfinite(rv) & np.isfinite(rve) & ((src == "APOGEE") if s_ == "APOGEE" else True) & (np.abs(rv - np.nanmedian(rv[sel])) < 15)
            if kk.sum() >= 8:
                m_, sd_, _ = dsp.ml_dispersion(rv[kk], rve[kk])
                out["rv"][f"{nm}_{s_}"] = dict(n=int(kk.sum()), mean=float(m_), sigma=float(sd_))
    out["tangential_sigma"] = dict(cold=float(np.sqrt(0.5 * np.sum(np.var(v[okc], 0)))), warm=float(np.sqrt(0.5 * np.sum(np.var(v[okw], 0)))))
    log("   radial velocities: " + "; ".join(f"{k} n={x['n']} mean {x['mean']:.2f} sigma {x['sigma']:.2f}" for k, x in out["rv"].items())
        + f"; tangential sigma cold {out['tangential_sigma']['cold']:.2f}, warm {out['tangential_sigma']['warm']:.2f} km/s")
    # chemistry
    out["chemistry"] = {}
    fehs = metallicities()
    for name, tab in fehs.items():
        tt = join(o["dr4_source_id", "dr3_source_id"], tab, keys="dr3_source_id")
        p2 = {int(s): i for i, s in enumerate(np.asarray(tt["dr4_source_id"], np.int64))}
        val = {int(s): float(x) for s, x in zip(np.asarray(tt["dr4_source_id"], np.int64), np.asarray(tt[f"feh_{name}"], float))}
        ids_c = [int(s) for s, i in zip(np.asarray(o["dr4_source_id"], np.int64), oi) if i >= 0 and cold[i] and int(s) in val]
        ids_w = [int(s) for s, i in zip(np.asarray(o["dr4_source_id"], np.int64), oi) if i >= 0 and warm[i] and int(s) in val]
        a, b = np.array([val[s] for s in ids_c]), np.array([val[s] for s in ids_w])
        if len(a) >= 5 and len(b) >= 5:
            out["chemistry"][name] = dict(n_cold=int(len(a)), n_warm=int(len(b)), cold_median=float(np.median(a)), warm_median=float(np.median(b)),
                                          cold_sd=float(np.std(a)), warm_sd=float(np.std(b)), p=float(mannwhitneyu(a, b).pvalue))
            x = out["chemistry"][name]
            log(f"   [Fe/H] {name}: cold {x['cold_median']:+.3f} (sd {x['cold_sd']:.2f}, n={x['n_cold']}), warm {x['warm_median']:+.3f} "
                f"(sd {x['warm_sd']:.2f}, n={x['n_warm']}); Mann-Whitney p = {x['p']:.2g}")
        else:
            out["chemistry"][name] = dict(n_cold=int(len(a)), n_warm=int(len(b)))
            log(f"   [Fe/H] {name}: too few ({len(a)} cold, {len(b)} warm)")
    (DATA / "results_inv_25ori.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
