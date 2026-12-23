"""
A test of external photoevaporation with the FRIED v2 mass-loss rates (plan: docs/fried_test_plan.md).

    python scripts/fried_test.py survival   disk survival tables S(M*, G0, t; f) for the fiducial grid subset, and
                                            at f = 1 for the secondary subsets and alpha -> data/fried_survival.npz
    python scripts/fried_test.py inputs     stellar masses, time-averaged FUV and ages (no disk labels)
                                            -> data/fried_inputs.ecsv
    python scripts/fried_test.py test       P1, P2 and the secondary checks -> data/results_fried_test.json
    python scripts/fried_test.py grid      made after the outcome: which (alpha, initial radius) combinations the Upper Sco
                                           data allow at the FRIED v2 rates (f = 1) -> data/results_fried_grid.json
    python scripts/fried_test.py diagnostics   made after the outcome: observed disk fraction and predicted survival
                                               by stellar mass, and P1 with a floor of 0.01 on S (added to the json)

Grid: data/fried_v2/ (Haworth et al. 2023, MNRAS 526, 4315; online supplementary data, CC BY 4.0).
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
from astropy.table import Table  # noqa: E402
from scipy.linalg import lu_factor, lu_solve  # noqa: E402

from lodestar.paths import DATA, data  # noqa: E402

sys.path.insert(0, str(DATA.parent / "scripts"))

AU, MSUN, YR, GRAV, KB, MH = 1.495978707e13, 1.989e33, 3.15576e7, 6.674e-8, 1.380649e-16, 1.6735e-24
MSTARS = (0.1, 0.3, 0.6, 1.0, 1.5)
G0S = (1, 2, 5, 10, 20, 50, 100, 300, 1000)
FS = (0.1, 0.3, 1, 3, 10, 30, 100)
TGRID = np.arange(0.5, 15.01, 0.5)                  # Myr
NCELL, RIN, ROUT = 150, 0.5, 1000.0                 # au
DT, TMAX, MFLOOR = 2500.0, 15e6, 1e-6               # yr, yr, Msun
T1, MU = 280.0, 2.3
MD0 = 10 ** np.linspace(-2, -1, 5)                  # M_d0 / M*
RC = 10 ** np.linspace(1, 2, 4)                     # au
FIDUCIAL = dict(fpah="1p0", dust="growth", alpha=1e-3)
SECONDARY = {"fPAH0.1 growth": dict(fpah="0p1", dust="growth", alpha=1e-3),
             "fPAH1 ISM dust": dict(fpah="1p0", dust="ism", alpha=1e-3),
             "alpha 1e-4": dict(fpah="1p0", dust="growth", alpha=1e-4)}
S_MIN = 1e-3


def log(*a):
    print(*a, flush=True)


def tag(m):
    return f"{m:.1f}".replace(".", "p")


def load_grid(mstar, fpah, dust):
    a = np.loadtxt(DATA / "fried_v2" / f"FRIEDv2_{tag(mstar)}Msol_fPAH{fpah}_{dust}.dat", delimiter=",")
    R, S1, G = np.unique(a[:, 1]), np.unique(a[:, 2]), np.unique(a[:, 4])
    cube = np.full((len(R), len(S1), len(G)), np.nan)
    for row in a:
        cube[np.searchsorted(R, row[1]), np.searchsorted(S1, row[2]), np.searchsorted(G, row[4])] = row[5]
    assert np.all(np.isfinite(cube))
    return np.log10(R), np.log10(S1), np.log10(G), cube


def cell_table(grid, Rc, g0):
    """log Mdot at each cell radius and each Sigma_1au node, for one FUV flux (linear in log R and log G0)."""
    lR, lS, lG, cube = grid
    x = np.clip(np.log10(Rc), lR[0], lR[-1])
    y = np.clip(np.log10(g0), lG[0], lG[-1])
    i = np.clip(np.searchsorted(lR, x) - 1, 0, len(lR) - 2)
    wx = (x - lR[i]) / (lR[i + 1] - lR[i])
    j = int(np.clip(np.searchsorted(lG, y) - 1, 0, len(lG) - 2))
    wy = (y - lG[j]) / (lG[j + 1] - lG[j])
    T = ((1 - wx)[:, None] * ((1 - wy) * cube[i, :, j] + wy * cube[i, :, j + 1])
         + wx[:, None] * ((1 - wy) * cube[i + 1, :, j] + wy * cube[i + 1, :, j + 1]))
    return T, lS


def model(mstar, g0, f, md0, rc, grid, alpha):
    """Dispersal time (yr) of one disk under viscous evolution and external photoevaporation; inf if it survives."""
    edges = np.geomspace(RIN, ROUT, NCELL + 1)
    R = np.sqrt(edges[:-1] * edges[1:])
    dR = np.diff(edges)
    area = 2 * np.pi * R * dR * AU ** 2 / MSUN                       # Msun per (g cm^-2)
    om1 = np.sqrt(GRAV * mstar * MSUN) / AU ** 1.5
    nu1 = alpha * KB * T1 / (MU * MH) / om1 * YR / AU ** 2            # au^2 / yr at 1 au
    c = nu1 * R * np.sqrt(R)                                         # g_i = c_i Sigma_i
    L = np.zeros((NCELL, NCELL))
    for i in range(NCELL):
        den = R[i] * dR[i]
        if i < NCELL - 1:
            k = 3 * np.sqrt(edges[i + 1]) / (R[i + 1] - R[i]) / den
            L[i, i + 1] += k * c[i + 1]
            L[i, i] -= k * c[i]
        rm = R[i - 1] if i > 0 else R[0] ** 2 / R[1]
        k = 3 * np.sqrt(edges[i]) / (R[i] - rm) / den
        L[i, i] -= k * c[i]
        if i > 0:
            L[i, i - 1] += k * c[i - 1]
    lu = lu_factor(np.eye(NCELL) - DT * L)
    sig = (R / rc) ** -1 * np.exp(-R / rc)
    sig *= md0 * mstar / np.sum(sig * area)
    T, lS = cell_table(grid, R, g0)
    nS = len(lS)
    t = 0.0
    while t < TMAX:
        sig = np.clip(lu_solve(lu, sig), 0, None)
        if f > 0:
            ls1 = np.log10(np.maximum(sig * R, 1e-30))
            x = np.clip(ls1, lS[0], lS[-1])
            k = np.clip(np.searchsorted(lS, x) - 1, 0, nS - 2)
            w = (x - lS[k]) / (lS[k + 1] - lS[k])
            lm = T[np.arange(NCELL), k] * (1 - w) + T[np.arange(NCELL), k + 1] * w
            lm += np.minimum(ls1 - lS[0], 0.0)                         # below the grid: Mdot proportional to Sigma
            mdot = f * 10 ** lm
            it = int(np.argmax(mdot))
            m = sig * area
            mout = m[it:].sum()
            dm = mdot[it] * DT
            m[it:] = 0.0 if dm >= mout else m[it:] * (1 - dm / mout)
            sig = m / area
        t += DT
        if np.sum(sig * area) < MFLOOR:
            return t
    return np.inf


def _run(args):
    mstar, g0, f, cfg = args
    grid = load_grid(mstar, cfg["fpah"], cfg["dust"])
    td = np.array([[model(mstar, g0, f, md, rc, grid, cfg["alpha"]) for rc in RC] for md in MD0]).ravel()
    return mstar, g0, f, td


def survival():
    jobs = [(m, g, f, FIDUCIAL) for m in MSTARS for g in G0S for f in FS]
    for name, cfg in SECONDARY.items():
        jobs += [(m, g, 1, cfg) for m in MSTARS for g in G0S]
    with Pool(4) as pool:
        res = pool.map(_run, jobs, chunksize=1)
    out = {}
    nf = len(jobs) - len(SECONDARY) * len(MSTARS) * len(G0S)
    S = np.ones((len(MSTARS), len(G0S), len(FS), len(TGRID)))
    for (m, g, f, td) in res[:nf]:
        S[MSTARS.index(m), G0S.index(g), FS.index(f)] = [(td > t * 1e6).mean() for t in TGRID]
    out["fiducial"] = S
    for k, name in enumerate(SECONDARY):
        S2 = np.ones((len(MSTARS), len(G0S), 1, len(TGRID)))
        for (m, g, f, td) in res[nf + k * len(MSTARS) * len(G0S): nf + (k + 1) * len(MSTARS) * len(G0S)]:
            S2[MSTARS.index(m), G0S.index(g), 0] = [(td > t * 1e6).mean() for t in TGRID]
        out[name] = S2
    np.savez(data("fried_survival.npz"), mstars=MSTARS, g0s=G0S, fs=FS, tgrid=TGRID, **out)
    for f in (1, 10, 100):
        k = FS.index(f)
        log(f"f={f}: survival to 5 Myr, M*=0.3, G0 = 1..1000:",
            np.round(S[1, :, k, np.searchsorted(TGRID, 5.0)], 2))
    log("wrote data/fried_survival.npz")


def S_star(tab, mstar, g0, age_myr):
    """Interpolate a survival table (masses x G0 x times) in log M*, log G0 and t for each star."""
    lm, lg = np.log10(MSTARS), np.log10(G0S)
    x = np.clip(np.log10(mstar), lm[0], lm[-1])
    y = np.clip(np.log10(g0), lg[0], lg[-1])
    z = np.clip(age_myr, TGRID[0], TGRID[-1])
    out = np.empty(len(x))
    for n in range(len(x)):
        i = int(np.clip(np.searchsorted(lm, x[n]) - 1, 0, len(lm) - 2))
        j = int(np.clip(np.searchsorted(lg, y[n]) - 1, 0, len(lg) - 2))
        wi, wj = (x[n] - lm[i]) / (lm[i + 1] - lm[i]), (y[n] - lg[j]) / (lg[j + 1] - lg[j])
        s = ((1 - wi) * (1 - wj) * tab[i, j] + wi * (1 - wj) * tab[i + 1, j]
             + (1 - wi) * wj * tab[i, j + 1] + wi * wj * tab[i + 1, j + 1])
        out[n] = np.interp(z[n], TGRID, s)
    return out


def inputs():
    import disc_inv_mass as dim
    U = Table.read(data("unified_inputs.ecsv"))
    iso = dim.bhac15()
    rows = []
    for name, env_file in (("Upper Sco", "disc_env_scocen.ecsv"), ("Orion-K", "disc_env_orion.ecsv")):
        t = U[np.asarray(U["set"]).astype(str) == name]
        env = Table.read(data(env_file))
        pos = {int(s): i for i, s in enumerate(np.asarray(env["dr4_source_id"]).astype(np.int64))}
        k = np.array([pos.get(int(s), -1) for s in np.asarray(t["dr4_source_id"]).astype(np.int64)])
        ok = k >= 0
        e = env[k[ok]]
        age = 10 ** np.asarray(t["log_age_group"], float)[ok]                    # Myr
        X, Y, Z = (np.asarray(e[c], float) for c in "XYZ")
        MG = np.asarray(e["G"], float) - 5 * np.log10(np.sqrt(X ** 2 + Y ** 2 + Z ** 2) / 10)
        col = np.asarray(e["bp_rp"], float)
        if name == "Orion-K":                                   # disc_env_orion has no colours: take them from the
            import disc_robustness                              # classified stars, as the Orion tests do
            W = disc_robustness.with_neighbours("orion")
            cm = dict(zip(np.asarray(W["dr4_source_id"]).astype(np.int64).tolist(), np.asarray(W["bp_rp"], float)))
            col = np.array([cm.get(int(s), np.nan) for s in np.asarray(e["dr4_source_id"]).astype(np.int64)])
        M = np.full(len(e), np.nan)
        for a in np.unique(age):
            I = dim.isochrone_at(iso, a)
            ci, gi = I[:, 3] - I[:, 4], I[:, 2]
            for n in np.flatnonzero(age == a):
                if not (np.isfinite(col[n]) and np.isfinite(MG[n])):
                    continue
                dc_, dm_ = col[n] - ci, MG[n] - gi
                ee = np.clip((dc_ + 1.9 * dm_) / (1 + 1.9 ** 2), 0, None)
                M[n] = I[int(np.argmin((dc_ - ee) ** 2 + (dm_ - 1.9 * ee) ** 2)), 0]
        ids = np.asarray(t["dr4_source_id"]).astype(np.int64)[ok]
        if name == "Upper Sco":
            fu = Table.read(data("fuv_upper_sco.ecsv"))
            mp = {int(s): (d, g) for s, d, g in zip(np.asarray(fu["dr4_source_id"]).astype(np.int64),
                                                    np.asarray(fu["fuv_dose"], float), np.asarray(fu["g0_now"], float))}
            dose = np.array([mp.get(int(s), (np.nan, np.nan))[0] for s in ids])
            now = np.array([mp.get(int(s), (np.nan, np.nan))[1] for s in ids])
        else:
            fh = Table.read(data("inv_fuv_history_stars.ecsv"))
            mp = {int(s): (d, g) for s, d, g in zip(np.asarray(fh["dr4_source_id"]).astype(np.int64),
                                                    np.asarray(fh["logE_fuv"], float), np.asarray(fh["lognow_fuv"], float))}
            dose = np.array([10 ** mp.get(int(s), (np.nan, np.nan))[0] for s in ids])
            now = np.array([10 ** mp.get(int(s), (np.nan, np.nan))[1] for s in ids])
        for n in range(len(ids)):
            rows.append((name, int(ids[n]), float(np.clip(M[n], 0.1, 1.5)), float(age[n]), float(dose[n] / age[n]), float(now[n])))
    T = Table(rows=rows, names=("set", "dr4_source_id", "mstar", "age_myr", "g0_eff", "g0_now"))
    T.write(data("fried_inputs.ecsv"), format="ascii.ecsv", overwrite=True)
    for name in ("Upper Sco", "Orion-K"):
        m = T["set"] == name
        log(f"{name}: {m.sum()} stars; M* 5/50/95% {np.nanpercentile(T['mstar'][m], [5, 50, 95]).round(2)}; "
            f"G0_eff {np.nanpercentile(T['g0_eff'][m], [5, 50, 95]).round(1)}; age {np.unique(np.round(T['age_myr'][m], 1))}")
    log("wrote data/fried_inputs.ecsv")


def test():
    import disc_unified_model as um
    Z = np.load(data("fried_survival.npz"))
    I = Table.read(data("fried_inputs.ecsv"))
    U = Table.read(data(um.INPUTS))
    out = {}
    for name in ("Upper Sco", "Orion-K"):
        t = U[np.asarray(U["set"]).astype(str) == name]
        ii = I[I["set"] == name]
        mp = {int(s): n for n, s in enumerate(np.asarray(ii["dr4_source_id"]).astype(np.int64))}
        k = np.array([mp.get(int(s), -1) for s in np.asarray(t["dr4_source_id"]).astype(np.int64)])
        ok = (k >= 0)
        ok[ok] &= np.isfinite(np.asarray(ii["g0_eff"], float)[k[ok]]) & np.isfinite(np.asarray(ii["mstar"], float)[k[ok]])
        t, ii = t[ok], ii[k[ok]]
        ds = um.DataSet(t, name)
        X, pX = ds.design("A")
        ms, age = np.asarray(ii["mstar"], float), np.asarray(ii["age_myr"], float)

        def offset(tab, g0):
            return np.log(np.clip(S_star(tab, ms, g0, age), S_MIN, 1))

        def lml(off):
            return um.fit(ds.y, X, pX, ds.Z, off)["lml"]

        def loso(off):
            L0, L1 = np.zeros(ds.n), np.zeros(ds.n)
            for j in range(len(ds.groups)):
                tr, te = ds.gid != j, ds.gid == j
                L0[te] = um.heldout(ds, "A", tr, te, None)
                L1[te] = um.heldout(ds, "A", tr, te, off)
            d = L1 - L0
            dg = np.array([d[ds.gid == j].sum() for j in range(len(ds.groups))])
            return dict(delta=float(d.sum()), se=float(np.sqrt(len(d) * d.var())), groups_worse=int((dg < 0).sum()),
                        n_groups=len(ds.groups))

        g0 = np.asarray(ii["g0_eff"], float)
        F = Z["fiducial"]
        off1 = offset(F[:, :, list(FS).index(1)], g0)
        r = dict(n=int(ds.n), n_disk=int(ds.y.sum()), n_groups=len(ds.groups),
                 g0_eff_5_50_95=[float(v) for v in np.percentile(g0, [5, 50, 95])],
                 mstar_5_50_95=[float(v) for v in np.percentile(ms, [5, 50, 95])],
                 loss_f1=float(1 - np.exp(off1).mean()))
        r["P1"] = loso(off1)
        prof = {"0": lml(np.zeros(ds.n))}
        for f in FS:
            prof[str(f)] = lml(offset(F[:, :, list(FS).index(f)], g0))
        best = max(prof.values())
        r["P2"] = dict(lml=prof, f_best=max(prof, key=prof.get),
                       excluded=[f for f, v in prof.items() if 2 * (best - v) > 3.84],
                       loss_by_f={str(f): float(1 - np.exp(offset(F[:, :, list(FS).index(f)], g0)).mean()) for f in FS})
        sec = {}
        for nm in SECONDARY:
            o = offset(Z[nm][:, :, 0], g0)
            sec[nm] = dict(loss_f1=float(1 - np.exp(o).mean()), P1=loso(o))
        o = offset(F[:, :, list(FS).index(1)], np.asarray(ii["g0_now"], float))
        sec["present G0"] = dict(loss_f1=float(1 - np.exp(o).mean()), P1=loso(o))
        r["secondary"] = sec
        out[name] = r
        log(f"{name}: n={r['n']} ({r['n_disk']} disks), G0_eff {np.round(r['g0_eff_5_50_95'], 1)}; loss at f=1 "
            f"{r['loss_f1']:.3f}; P1 {r['P1']['delta']:+.2f} +- {r['P1']['se']:.2f}; best f {r['P2']['f_best']}; "
            f"excluded {r['P2']['excluded']}")
        for nm, v in sec.items():
            log(f"   {nm}: loss {v['loss_f1']:.3f}, P1 {v['P1']['delta']:+.2f} +- {v['P1']['se']:.2f}")
    (DATA / "results_fried_test.json").write_text(json.dumps(out, indent=1))
    log("wrote data/results_fried_test.json")


GRID_ALPHA = (1e-4, 3e-4, 1e-3, 3e-3)
GRID_RC = {"5-20 au": (5.0, 20.0), "10-100 au": (10.0, 100.0), "30-200 au": (30.0, 200.0)}


def _run_cfg(args):
    mstar, g0, alpha, rc_lo, rc_hi = args
    grid = load_grid(mstar, FIDUCIAL["fpah"], FIDUCIAL["dust"])
    rcs = 10 ** np.linspace(np.log10(rc_lo), np.log10(rc_hi), 4)
    return np.array([[model(mstar, g0, 1.0, md, rc, grid, alpha) for rc in rcs] for md in MD0]).ravel()


def grid_mode():
    import disc_unified_model as um
    I = Table.read(data("fried_inputs.ecsv"))
    U = Table.read(data(um.INPUTS))
    t = U[np.asarray(U["set"]).astype(str) == "Upper Sco"]
    ii = I[I["set"] == "Upper Sco"]
    mp = {int(s): n for n, s in enumerate(np.asarray(ii["dr4_source_id"]).astype(np.int64))}
    k = np.array([mp[int(s)] for s in np.asarray(t["dr4_source_id"]).astype(np.int64)])
    ii = ii[k]
    ds = um.DataSet(t, "Upper Sco")
    X, pX = ds.design("A")
    ms, g0, age = (np.asarray(ii[c], float) for c in ("mstar", "g0_eff", "age_myr"))
    lml0 = um.fit(ds.y, X, pX, ds.Z, np.zeros(ds.n))["lml"]
    out = dict(lml_no_pe=lml0, configs=[])
    with Pool(4) as pool:
        for alpha in GRID_ALPHA:
            for name, (lo, hi) in GRID_RC.items():
                jobs = [(m, g, alpha, lo, hi) for m in MSTARS for g in G0S]
                res = pool.map(_run_cfg, jobs, chunksize=1)
                tab = np.ones((len(MSTARS), len(G0S), len(TGRID)))
                for (m, g, _, _, _), td in zip(jobs, res):
                    tab[MSTARS.index(m), G0S.index(g)] = [(td > tt * 1e6).mean() for tt in TGRID]
                S = S_star(tab, ms, g0, age)
                off = np.log(np.clip(S, S_MIN, 1))
                lml = um.fit(ds.y, X, pX, ds.Z, off)["lml"]
                L0, L1 = np.zeros(ds.n), np.zeros(ds.n)
                for j in range(len(ds.groups)):
                    tr, te = ds.gid != j, ds.gid == j
                    L0[te] = um.heldout(ds, "A", tr, te, None)
                    L1[te] = um.heldout(ds, "A", tr, te, off)
                d = L1 - L0
                low = ms <= 0.2
                r = dict(alpha=alpha, rc=name, loss=float(1 - S.mean()), loss_low_mass=float(1 - S[low].mean()),
                         delta_lml=float(lml - lml0), P1=dict(delta=float(d.sum()), se=float(np.sqrt(len(d) * d.var()))),
                         allowed=bool(2 * (lml0 - lml) <= 3.84))
                out["configs"].append(r)
                log(f"alpha={alpha:.0e} R_c {name:9s}: loss {r['loss']:.3f} (below 0.2 Msun {r['loss_low_mass']:.3f}); "
                    f"d lml {r['delta_lml']:+.1f}; P1 {r['P1']['delta']:+.1f} +- {r['P1']['se']:.1f}; allowed {r['allowed']}")
    (DATA / "results_fried_grid.json").write_text(json.dumps(out, indent=1))
    log("wrote data/results_fried_grid.json")


def diagnostics():
    import disc_unified_model as um
    Z = np.load(data("fried_survival.npz"))
    I = Table.read(data("fried_inputs.ecsv"))
    U = Table.read(data(um.INPUTS))
    R = json.loads((DATA / "results_fried_test.json").read_text())
    k1 = list(FS).index(1)
    for name in ("Upper Sco", "Orion-K"):
        t = U[np.asarray(U["set"]).astype(str) == name]
        ii = I[I["set"] == name]
        mp = {int(s): n for n, s in enumerate(np.asarray(ii["dr4_source_id"]).astype(np.int64))}
        k = np.array([mp.get(int(s), -1) for s in np.asarray(t["dr4_source_id"]).astype(np.int64)])
        t, ii = t[k >= 0], ii[k[k >= 0]]
        y = np.asarray(t["disc"], int)
        ms, g0, age = (np.asarray(ii[c], float) for c in ("mstar", "g0_eff", "age_myr"))
        S1 = S_star(Z["fiducial"][:, :, k1], ms, g0, age)
        bins = []
        for lo, hi in ((0.0, 0.2), (0.2, 0.4), (0.4, 0.8), (0.8, 2.0)):
            m = (ms > lo) & (ms <= hi)
            bins.append(dict(range=[lo, hi], n=int(m.sum()), disk_fraction=float(y[m].mean()) if m.any() else None,
                             survival_f1=float(S1[m].mean()) if m.any() else None,
                             frac_S_below_005=float((S1[m] < 0.05).mean()) if m.any() else None))
        ds = um.DataSet(t, name)
        off = np.log(np.clip(S1, 1e-2, 1))
        L0, L1 = np.zeros(ds.n), np.zeros(ds.n)
        for j in range(len(ds.groups)):
            tr, te = ds.gid != j, ds.gid == j
            L0[te] = um.heldout(ds, "A", tr, te, None)
            L1[te] = um.heldout(ds, "A", tr, te, off)
        d = L1 - L0
        R[name]["diagnostics"] = dict(by_mass=bins, P1_floor_001=dict(delta=float(d.sum()), se=float(np.sqrt(len(d) * d.var()))))
        log(name, json.dumps(R[name]["diagnostics"]))
    (DATA / "results_fried_test.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    {"survival": survival, "inputs": inputs, "test": test, "diagnostics": diagnostics, "grid": grid_mode}[sys.argv[1]]()
