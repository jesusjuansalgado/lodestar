"""
Sco-Cen: a test of disk replenishment by late infall (docs/infall_test_plan.md, committed before it is run).

Kuffmeier et al. (2026, A&A 714, L6) model the disk fraction as primordial disks plus disks replenished by late
infall, with a replenishment rate lambda0 that varies between regions (ln lambda0 ~ N(mu, sigma_lnl^2)) and is set
by the ambient gas. Two signatures follow: the spread of disk occurrence between coeval subgroups grows with age
(I1), and at fixed age subgroups in gas-rich surroundings have more disks, increasingly so with age (I2).

    python scripts/infall_test.py inputs  -> data/infall_inputs.ecsv (per subgroup), data/infall_stars.ecsv (G3),
                                             data/results_infall_inputs.json
    python scripts/infall_test.py sims    -> data/results_infall_sims.json  (power and discrimination; the disk labels
                                             enter only through their total and model A's colour and G terms)
    python scripts/infall_test.py test    -> data/results_infall_test.json  (the tests; written after the sims)

The 3D dust map of Edenhofer et al. (2024) is read with the dustmaps package from DUSTMAPS_DIR (default: the
dustmaps configuration); it is not committed (3.3 GB).
"""
import json
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
from astropy.table import Table
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit

from lodestar.paths import DATA, data

import disc_unified_model as um
import scocen_discs as scd

warnings.filterwarnings("ignore")
KUFF = dict(tau_d=3.6, lam=0.10, tau_r=6.4)          # Kuffmeier et al. (2026) best fit to Sco-Cen
SIG_LN = (0.27, 0.74, 1.98)                         # their 16th, 50th, 84th percentiles of sigma_lnlambda
GAS_FRAC = (0.0, 0.25, 0.5, 0.75)                   # share of var(ln lambda0) explained by the gas proxy (I2 sims)
TAU_EXP = 2.6                                       # single exponential of the paper's joint fit (Myr)
N_SIM, N_BOOT = 200, 1000
R_G1, R_G3, N_PTS_G1, N_PTS_G3 = 10.0, 5.0, 3000, 30
GRID_STEP, GRID_PAD, R_LOCAL = 2.0, 60.0, 300.0
FLOOR_LNT = 0.01 * np.log(10)                       # the age grid step (0.01 dex) as the smallest age error


def log(*a):
    print(*a, flush=True)


def p_disk(t, lam0, tau_d=KUFF["tau_d"], tau_r=KUFF["tau_r"]):
    """Kuffmeier et al. (2026), Eqs. (1)-(4) with the closed form of their appendix A."""
    ld = 1.0 / tau_d
    n = lam0 * (np.exp(-t / tau_r) - np.exp(-ld * t)) / (ld - 1.0 / tau_r)
    pp, pr = np.exp(-t / tau_d), 1.0 - np.exp(-n)
    return pp + pr - pp * pr


# ---------------------------------------------------------------- inputs

def ratzenboeck_formal():
    """sigma of ln age from the 68% bounds of the primary literature age (AgeB-BpRp), per subgroup name."""
    a = Table.read(data("ref_ratzenboeck2023_ages.ecsv"))
    out = {}
    for r, g, lo, hi in zip(a["Region"], a["Group"], scd.fl(a, "e_AgeB-BpRp"), scd.fl(a, "E_AgeB-BpRp")):
        if np.isfinite(lo) and np.isfinite(hi) and lo > 0:
            out[f"{str(r).strip()}/{str(g).strip()}"] = 0.5 * (np.log(hi) - np.log(lo))
    return out


def dust_query():
    from dustmaps.config import config
    if os.environ.get("DUSTMAPS_DIR"):
        config["data_dir"] = os.environ["DUSTMAPS_DIR"]
    from dustmaps.edenhofer2023 import Edenhofer2023Query
    q = Edenhofer2023Query(integrated=False)
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    def dens(P):
        P = np.atleast_2d(P)
        d = np.sqrt((P ** 2).sum(1))
        l = np.degrees(np.arctan2(P[:, 1], P[:, 0])) % 360
        b = np.degrees(np.arcsin(P[:, 2] / d))
        out = np.full(len(P), np.nan)
        for i in range(0, len(P), 200000):
            sl = slice(i, i + 200000)
            c = SkyCoord(l=l[sl] * u.deg, b=b[sl] * u.deg, distance=d[sl] * u.pc, frame="galactic")
            out[sl] = np.asarray(q(c, mode="mean"), float)
        return out
    return dens


def ball(rng, n, r):
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    return v * (r * rng.random(n) ** (1 / 3))[:, None]


def inputs():
    rng = np.random.default_rng(11)
    t = scd.load()
    groups = np.unique(np.asarray(t["group"]).astype(str))
    env = Table.read(data("disc_env_scocen.ecsv"))
    eg = np.asarray(env["group"]).astype(str)
    XYZ = np.column_stack([np.asarray(env[c], float) for c in "XYZ"])
    A = json.load(open(DATA / "results_subgroup_ages.json"))["ages"]
    E = json.load(open(DATA / "results_subgroup_expansion.json"))["subgroups"]
    formal = ratzenboeck_formal()
    g_all = np.asarray(t["group"]).astype(str)
    rows = []
    for g in groups:
        m = g_all == g
        lit = {c: float(np.asarray(t[f"log_age_{c}"], float)[m][0]) for c in scd.AGE_COLS}
        est = [v * np.log(10) for v in lit.values()]                      # ln Myr
        rec = A.get(f"scocen|{g}", {})
        for s in ("P", "B"):
            for d in ("bp_rp", "g_rp"):
                r_ = (rec.get(s) or {}).get(d)
                if r_ and not r_.get("at_grid_edge"):
                    est.append(np.log(r_["age_myr"]))
        ex = E.get(f"scocen|{g}", {})
        if ex.get("expanding") and ex.get("tau_myr"):
            est.append(np.log(ex["tau_myr"]))
        est = np.asarray(est)
        sd_b = 1.4826 * np.median(np.abs(est - np.median(est)))
        sd_a = formal.get(g, np.nan)
        if not np.isfinite(sd_a):                                      # no literature bounds: our BHAC15 BP-RP fit
            r_ = (rec.get("B") or {}).get("bp_rp") or {}
            if r_.get("lo_myr") and r_.get("hi_myr"):
                sd_a = 0.5 * (np.log(r_["hi_myr"]) - np.log(r_["lo_myr"]))
        sd_a = float(np.nanmax([sd_a, FLOOR_LNT]))
        av = ((rec.get("P") or {}).get("bp_rp") or {}).get("av", np.nan)
        cen = np.median(XYZ[eg == g], axis=0)
        rows.append(dict(group=g, n=int(m.sum()), log_age=lit[scd.AGE_COL], sig_lnt_a=sd_a,
                         sig_lnt_b=float(np.nanmax([sd_b, sd_a])), n_age_est=int(len(est)), av=float(av),
                         X=float(cen[0]), Y=float(cen[1]), Z=float(cen[2])))
    T = Table(rows)
    out = dict(n_groups=len(T), sig_lnt_a_median=float(np.median(T["sig_lnt_a"])),
               sig_lnt_b_median=float(np.median(T["sig_lnt_b"])))
    try:
        dens = dust_query()
    except Exception as ex:                                          # the map is not available
        log(f"dust map not available ({ex}); gas proxies left empty")
        dens = None
    if dens is not None:
        C = np.column_stack([T["X"], T["Y"], T["Z"]])
        T["G1"] = [np.nanmean(dens(c + ball(rng, N_PTS_G1, R_G1))) for c in C]
        # dense threshold: 99th percentile within 300 pc of the Sun (where the map is defined)
        P = ball(rng, 400000, R_LOCAL)
        dP = dens(P)
        thr = float(np.nanpercentile(dP, 99))
        lo, hi = C.min(0) - GRID_PAD, C.max(0) + GRID_PAD
        ax = [np.arange(a, b + GRID_STEP, GRID_STEP) for a, b in zip(lo, hi)]
        G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        dG = dens(G)
        from scipy.spatial import cKDTree
        dense = G[np.isfinite(dG) & (dG > thr)]
        tree = cKDTree(dense)
        T["dist_dense"] = tree.query(C)[0]
        T["G2"] = -T["dist_dense"]
        out.update(dense_threshold=thr, n_dense_grid=int(len(dense)), grid_points=int(len(G)))
        # star level (I4)
        ids = np.asarray(t["dr4_source_id"])
        pos = {int(s): p for s, p in zip(np.asarray(env["dr4_source_id"]), XYZ)}
        S = np.array([pos[int(s)] for s in ids])
        off = np.concatenate([ball(rng, N_PTS_G3, R_G3) for _ in range(len(S))])
        g3 = np.nanmean(dens(np.repeat(S, N_PTS_G3, axis=0) + off).reshape(len(S), N_PTS_G3), axis=1)
        Table(dict(dr4_source_id=ids, G3=g3)).write(data("infall_stars.ecsv"), overwrite=True)
        for k in ("G1", "G2"):                  # log10 for the dust density, as for the unified model's quantities
            v = np.log10(np.asarray(T[k], float)) if k == "G1" else np.asarray(T[k], float)
            T[f"{k}_z"] = (v - v.mean()) / v.std()
        la = np.asarray(T["log_age"], float)
        out["spearman_G1_log_age"] = float(np.corrcoef(np.argsort(np.argsort(la)), np.argsort(np.argsort(T["G1"])))[0, 1])
        out["spearman_G1_av"] = float(np.corrcoef(np.argsort(np.argsort(T["av"])), np.argsort(np.argsort(T["G1"])))[0, 1])
    T.write(data("infall_inputs.ecsv"), overwrite=True)
    (DATA / "results_infall_inputs.json").write_text(json.dumps(out, indent=1))
    for r in T:
        log(f"{r['group']:32s} n={r['n']:4d} age={10 ** r['log_age']:5.1f} Myr  sig_lnt a={r['sig_lnt_a']:.2f} "
            f"b={r['sig_lnt_b']:.2f} ({r['n_age_est']} est.)  Av={r['av']:.2f}"
            + (f"  G1={r['G1']:.2e} dist_dense={r['dist_dense']:.0f} pc" if "G1" in T.colnames else ""))
    log(json.dumps(out, indent=1))


# ---------------------------------------------------------------- the model with an age-dependent spread

def fit_sigma_age(y, X, pX, Z, xg, split=False):
    """Random intercepts with log sigma_g = s0 + s1 xg (or one sigma for xg < 0 and one for xg >= 0 if split),
    by maximum Laplace marginal likelihood."""
    D = np.hstack([X, Z])
    state = {"th": None}

    def lml(p):
        ls = (np.where(xg < 0, p[0], p[1]) if split else p[0] + p[1] * xg)
        ls = np.clip(ls, np.log(0.005), np.log(20))
        th, H, L = um.newton(y, D, np.concatenate([pX, np.exp(-2 * ls)]), 0.0, state["th"])
        state["th"] = th
        return -L
    best = None
    for p0 in ([np.log(0.4), 0.0], [np.log(0.4), np.log(0.4)]) if split else ([np.log(0.4), 0.0], [np.log(0.2), 1.0]):
        r = minimize(lml, p0, method="Nelder-Mead", options=dict(xatol=0.01, fatol=0.01, maxiter=400))
        if best is None or r.fun < best.fun:
            best = r
    return dict(p=[float(v) for v in best.x], lml=float(-best.fun))


# ---------------------------------------------------------------- simulations

class Sim:
    def __init__(self):
        t = scd.load()
        self.ds = um.DataSet(t, "Sco-Cen")
        X, pX = self.ds.design("A")
        f = um.fit(self.ds.y, X, pX, self.ds.Z)
        k = self.ds.nuis.shape[1]
        self.th, self.sigA = f["th"], f["sigma"]
        self.nuis_eta = self.ds.nuis @ f["th"][2:2 + k]
        I = Table.read(data("infall_inputs.ecsv"))
        assert list(I["group"]) == list(self.ds.groups)
        self.logt = np.asarray(I["log_age"], float)
        self.t_myr = 10 ** self.logt
        self.sig = {"a": np.asarray(I["sig_lnt_a"], float), "b": np.asarray(I["sig_lnt_b"], float)}
        self.gas = np.asarray(I["G1_z"], float) if "G1_z" in I.colnames else None
        self.n_disc = float(self.ds.y.sum())
        self.gid = self.ds.gid

    def labels_from_group_p(self, Pg, rng):
        """Star probabilities: census factor c (expected total = observed total) times P_g, plus model A's colour
        and G terms."""
        Pg = np.clip(Pg, 1e-6, 0.999)

        def tot(lc):
            c = np.exp(lc)
            return expit(logit(np.clip(c * Pg[self.gid], 1e-9, 1 - 1e-9)) + self.nuis_eta).sum() - self.n_disc
        hi = np.log(0.999 / Pg.max())
        lc = brentq(tot, np.log(1e-4), hi) if tot(hi) > 0 else hi
        p = expit(logit(np.clip(np.exp(lc) * Pg[self.gid], 1e-9, 1 - 1e-9)) + self.nuis_eta)
        return (rng.random(len(p)) < p).astype(float)

    def draw(self, kind, rng, sigma=None, gas_frac=0.0):
        if kind == "replenish":
            mu = np.log(KUFF["lam"]) - 0.5 * sigma ** 2
            z = self.gas if gas_frac > 0 else np.zeros(len(self.t_myr))
            ln_l = mu + np.sqrt(gas_frac) * sigma * z + np.sqrt(1 - gas_frac) * sigma * rng.normal(size=len(z))
            return self.labels_from_group_p(p_disk(self.t_myr, np.exp(ln_l)), rng)
        if kind == "expo":
            return self.labels_from_group_p(np.exp(-self.t_myr / TAU_EXP), rng)
        if kind == "modelA":
            u = rng.normal(0, self.sigA, len(self.t_myr))
            eta = self.th[0] + self.th[1] * self.ds.age + self.nuis_eta + u[self.gid]
            return (rng.random(len(eta)) < expit(eta)).astype(float)
        raise ValueError(kind)

    def observed_age(self, err, rng):
        lg = self.logt + rng.normal(0, self.sig[err]) / np.log(10)
        return lg - lg.mean()

    def design(self, xg, gas=None):
        ds = self.ds
        age = xg[self.gid]
        cols = [np.ones(ds.n), age, ds.nuis]
        if gas is not None:
            g = gas[self.gid]
            cols += [g[:, None], (g * age)[:, None]]
        X = np.column_stack(cols)
        pX = np.full(X.shape[1], um.PRIOR_SD ** -2)
        pX[0] = um.PRIOR_SD_INT ** -2
        return X, pX


SIM = None


def _init():
    global SIM
    SIM = Sim()


def _i1(args):
    kind, sigma, err, seed = args
    rng = np.random.default_rng(seed)
    y = SIM.draw(kind, rng, sigma)
    xg = SIM.observed_age(err, rng)
    X, pX = SIM.design(xg)
    c = fit_sigma_age(y, X, pX, SIM.ds.Z, xg)
    s = fit_sigma_age(y, X, pX, SIM.ds.Z, xg - np.median(xg), split=True)
    return dict(s1=c["p"][1], s0=c["p"][0], sig_young=float(np.exp(s["p"][0])), sig_old=float(np.exp(s["p"][1])))


def i2_detect(y, X0, p0, X1, p1, Z, gid):
    """Left-out subgroups: model A + G + G x age against A (Delta ln L, 2 s.e., subgroup bootstrap), and the signs
    of the two coefficients in the full fit."""
    J = Z.shape[1]
    d = np.zeros(len(y))
    for j in range(J):
        te, tr = gid == j, gid != j
        f0 = um.fit(y[tr], X0[tr], p0, Z[tr])
        f1 = um.fit(y[tr], X1[tr], p1, Z[tr])
        d[te] = um.predict_ll(f1, X1[te], Z[te], y[te]) - um.predict_ll(f0, X0[te], Z[te], y[te])
    per = np.bincount(gid, weights=d, minlength=J)
    rng = np.random.default_rng(5)
    boot = [per[rng.integers(0, J, J)].sum() for _ in range(N_BOOT)]
    f = um.fit(y, X1, p1, Z)
    tot, se = float(d.sum()), float(np.sqrt(len(d)) * d.std())
    b_g, b_ga = float(f["th"][X1.shape[1] - 2]), float(f["th"][X1.shape[1] - 1])
    det = tot > 2 * se and np.percentile(boot, 2.5) > 0 and b_g > 0 and b_ga > 0
    return dict(delta=tot, se=se, boot_lo=float(np.percentile(boot, 2.5)), b_g=b_g, b_gxage=b_ga, detected=bool(det))


def _i2(args):
    frac, err, seed = args
    rng = np.random.default_rng(seed)
    y = SIM.draw("replenish", rng, 0.74, gas_frac=frac)
    xg = SIM.observed_age(err, rng)
    X0, p0 = SIM.design(xg)
    X1, p1 = SIM.design(xg, SIM.gas)
    return i2_detect(y, X0, p0, X1, p1, SIM.ds.Z, SIM.gid)


def summarise(v):
    v = np.asarray(v, float)
    return dict(median=float(np.median(v)), p5=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)))


def sims(part="all"):
    I = Table.read(data("infall_inputs.ecsv"))
    have_gas = "G1_z" in I.colnames
    cases = [("replenish", s, e) for s in SIG_LN for e in ("a", "b")] + \
            [(k, None, e) for k in ("modelA", "expo") for e in ("a", "b")]
    path = DATA / "results_infall_sims.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    out.update(n_sim=N_SIM, kuffmeier=KUFF, sigma_lnl=SIG_LN)
    with Pool(os.cpu_count(), initializer=_init) as pool:
        if part in ("all", "i1"):
            out["cases"] = {}
        for ci, (kind, s, e) in enumerate(cases if part in ("all", "i1") else []):
            res = pool.map(_i1, [(kind, s, e, 1000 * ci + i) for i in range(N_SIM)])
            name = f"{kind}{'' if s is None else f' sigma={s}'} err={e}"
            s1 = [r["s1"] for r in res]
            ratio = [r["sig_old"] / max(r["sig_young"], 1e-3) for r in res]
            out["cases"][name] = dict(s1=summarise(s1), ratio_old_young=summarise(ratio),
                                      sig_young=summarise([r["sig_young"] for r in res]),
                                      sig_old=summarise([r["sig_old"] for r in res]), s1_all=s1)
            log(f"I1 {name:34s} s1 median {np.median(s1):+.2f} [{np.percentile(s1, 5):+.2f}, {np.percentile(s1, 95):+.2f}]"
                f"  sig_old/sig_young {np.median(ratio):.2f}")
        if have_gas and part in ("all", "i2"):
            out["i2"] = {}
            for fi, frac in enumerate(GAS_FRAC):
                for e in ("a", "b"):
                    res = pool.map(_i2, [(frac, e, 50000 + 1000 * (2 * fi + (e == "b")) + i) for i in range(N_SIM)])
                    rate = float(np.mean([r["detected"] for r in res]))
                    out["i2"][f"gas_frac={frac} err={e}"] = dict(rate=rate, delta=summarise([r["delta"] for r in res]))
                    log(f"I2 gas share {frac:.2f} err={e}: detected in {100 * rate:.0f}%")
    if part == "i2":
        path.write_text(json.dumps(out, indent=1))
        return
    # discrimination of I1 (readings fixed in the plan)
    C = out["cases"]
    disc = {}
    for e in ("a", "b"):
        r = np.asarray(C[f"replenish sigma=0.74 err={e}"]["s1_all"])
        for null in ("modelA", "expo"):
            n0 = np.asarray(C[f"{null} err={e}"]["s1_all"])
            ra, na = np.percentile(r, [5, 95]), np.percentile(n0, [5, 95])
            inter = max(0.0, min(ra[1], na[1]) - max(ra[0], na[0]))
            overlap = inter / min(ra[1] - ra[0], na[1] - na[0])
            disc[f"{null} err={e}"] = dict(replenish_5_95=[float(v) for v in ra], null_5_95=[float(v) for v in na],
                                           range_overlap=float(overlap), decidable=bool(overlap <= 0.5))
    out["i1_discrimination"] = disc
    for c in C.values():
        c.pop("s1_all")
    path.write_text(json.dumps(out, indent=1))
    log(json.dumps(disc, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "sims":
        sims(sys.argv[2] if len(sys.argv) > 2 else "all")
    else:
        {"inputs": inputs}[sys.argv[1]]()
