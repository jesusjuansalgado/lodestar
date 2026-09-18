"""
Is the depth real?  The line-of-sight diagnostic and the group depths with
uncertainties, a validation on mocks, and the parallax systematics (referee
report 1: major concerns 4 and 5).

1. The LOS alignment of Sect. 5.4 with a sky-block bootstrap on the observed
   median, the full permutation distribution of its depth-scrambled control,
   and the distributions themselves rather than their medians.

2. SIMEX (Cook & Stefanski 1994): extra parallax noise of variance zeta*sigma^2
   is added in PARALLAX space, the excess is measured as a function of zeta and
   extrapolated to zeta = -1, the error-free value.  A positive excess that
   survives the extrapolation is real radial structure; one that extrapolates
   to zero or below was put there by the errors.

3. Mocks with known truth in the Orion and Sco-Cen geometries and error
   distributions: spherical clusters, radial and transverse filaments, a
   distance gradient across the field, overlapping layers -- with and without
   errors -- to test whether the sign of the excess, and SIMEX, tell smearing
   from structure.

4. Group depths with per-star errors: quadrature with each group's mean
   sigma_d^2 (the published version used the median sigma_d), SIMEX in
   parallax space, member bootstrap, and parallax systematics -- a global
   zero-point offset, a magnitude-dependent term, and a spatially correlated
   field with the angular covariance measured for Gaia EDR3 -- propagated by
   Monte Carlo.  A group is RESOLVED in depth only if its intrinsic variance is
   positive at 97.5% over bootstrap and systematics together.

5. Distances (Orion): 1/parallax against the posterior mode under an
   exponentially decreasing space density prior.  The Sco-Cen distances are
   already the published SigMA posteriors.

    python scripts/depth_diagnostic.py          # ~15 min
"""
import json
import time
import warnings

import numpy as np
from astropy.table import Table
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from lodestar import neighbourhood_shape
from lodestar.paths import DATA, data
from paper_figures import name_orion

warnings.filterwarnings("ignore")
OUT = {}
ZETAS = np.array([0.5, 1.0, 2.0, 3.0])
N_MOCK_SEEDS = 6
MIN_GROUP, LINK_PC = 25, 4.0
NOT_A_GROUP = {"field"}        # the unlabelled remainder, as in run_3d_extended
#: parallax systematics (microarcsec): global zero-point uncertainty, the
#: magnitude term across G = 12..18, and the spatially correlated part
SYS_GLOBAL, SYS_MAG, SYS_FIELD = 15.0, 10.0, 10.0
SYS_THETA = (0.5, 1.0, 3.0)          # correlation lengths tried, degrees


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ inputs
def load_orion():
    t = Table.read(data("orion_dr3_match.ecsv"))
    plx = np.asarray(t["parallax"], float); eplx = np.asarray(t["parallax_error"], float)
    ruwe = np.asarray(t["ruwe"], float)
    ok = np.isfinite(plx) & (plx > 1.8) & (plx < 4.0) & (ruwe < 1.4) & (plx / eplx > 20)
    l = np.radians(np.asarray(t["l"], float))[ok]; b = np.radians(np.asarray(t["b"], float))[ok]
    G = np.asarray(t["phot_g_mean_mag"], float)[ok]
    plx, eplx = plx[ok], eplx[ok]
    unit = np.column_stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)])
    o = Table.read(data("orion_lodestar.ecsv"))
    assert len(o) == len(plx) and np.allclose(o["dist"], 1000 / plx), "Orion selection drifted"
    det = np.asarray(o["detected"], bool); stab = np.asarray(o["stability"], float)
    XYZ = unit * (1000 / plx)[:, None]
    sel = np.flatnonzero(det & (stab > 0.5))
    pairs = cKDTree(XYZ[sel]).query_pairs(LINK_PC, output_type="ndarray")
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(sel),) * 2)
    _, cc = connected_components(g, directed=False)
    groups = np.full(len(plx), "field", dtype=object)
    groups[sel] = [f"g{c:02d}" for c in cc]
    groups = np.array([str(v) for v in groups])
    # name the groups the way the paper does
    names = {}
    for gg in np.unique(groups):
        m = groups == gg
        if gg in NOT_A_GROUP or m.sum() < MIN_GROUP:
            continue
        lm = np.degrees(np.arctan2(XYZ[m, 1], XYZ[m, 0])) % 360
        bm = np.degrees(np.arcsin(XYZ[m, 2] / np.linalg.norm(XYZ[m], axis=1)))
        names[gg] = name_orion(float(np.median(lm)), float(np.median(bm))) or gg
    return dict(name="Orion", unit=unit, plx=plx, eplx=eplx, G=G, l=l, b=b,
                groups=groups, names=names, cell_deg=2.0)


def load_scocen():
    t = Table.read(data("scocen_lodestar.ecsv"))
    XYZ = np.column_stack([t["X"], t["Y"], t["Z"]]).astype(float)
    dist = np.linalg.norm(XYZ, axis=1)
    sig_d = (np.asarray(t["e_Dist"], float) + np.asarray(t["E_Dist"], float)) / 2
    plx = 1000 / dist
    eplx = sig_d * plx ** 2 / 1000          # the published posteriors' width, in parallax
    unit = XYZ / dist[:, None]
    l = np.arctan2(unit[:, 1], unit[:, 0]); b = np.arcsin(unit[:, 2])
    cl = Table.read(data("scocen_clusters.ecsv"))
    cname = {int(a): f"{str(b_).strip()}/{str(c).strip()}"
             for a, b_, c in zip(cl["SigMA"], cl["Region"], cl["Group"])}
    groups = np.array([cname.get(int(v), f"SigMA{int(v)}") for v in t["SigMA"]])
    names = {g: g for g in np.unique(groups)}
    return dict(name="Sco-Cen", unit=unit, plx=plx, eplx=eplx, G=None, l=l, b=b,
                groups=groups, names=names, cell_deg=5.0)


def positions(R, plx):
    return R["unit"] * (1000 / np.clip(plx, 0.2, None))[:, None]


# ------------------------------------------------------------------ 1. LOS
def alignment(XYZ):
    return neighbourhood_shape(XYZ, k=32)["los_alignment"]


def scrambled(XYZ, rng):
    d = np.linalg.norm(XYZ, axis=1)
    return XYZ / d[:, None] * rng.permutation(d)[:, None]


def sky_blocks(R):
    lx = np.degrees((R["l"] - np.median(R["l"]) + np.pi) % (2 * np.pi) - np.pi) * np.cos(R["b"])
    by = np.degrees(R["b"])
    c = R["cell_deg"]
    key = np.floor(lx / c).astype(int) * 100_000 + np.floor(by / c).astype(int)
    _, blk = np.unique(key, return_inverse=True)
    return blk


def block_bootstrap_median(a, blk, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    nb = blk.max() + 1
    members = [np.flatnonzero(blk == i) for i in range(nb)]
    out = np.empty(B)
    for i in range(B):
        pick = rng.integers(0, nb, nb)
        out[i] = np.median(a[np.concatenate([members[j] for j in pick])])
    return out


def excess(XYZ, rng, n_ctrl=3):
    obs = float(np.median(alignment(XYZ)))
    ctrl = [float(np.median(alignment(scrambled(XYZ, rng)))) for _ in range(n_ctrl)]
    return obs, float(np.mean(ctrl)), obs - float(np.mean(ctrl))


def simex(plx, eplx, make_xyz, rng, n_draw=6, zetas=ZETAS):
    """Excess against zeta; quadratic extrapolation to zeta = -1."""
    rows = []
    for z in zetas:
        vals = []
        for _ in range(n_draw):
            p = plx + np.sqrt(z) * eplx * rng.normal(size=len(plx))
            vals.append(excess(make_xyz(p), rng, n_ctrl=1)[2])
        rows.append(vals)
    return rows


def extrapolate(zetas, ex0, rows, B=400, seed=1):
    """SIMEX extrapolant at zeta=-1 from (0, ex0) and the noisy points, with a
    bootstrap over the noise draws."""
    rng = np.random.default_rng(seed)
    z = np.r_[0.0, zetas]
    def fit(means):
        c = np.polyfit(z, means, 2)
        return float(np.polyval(c, -1.0)), float(np.polyval(np.polyfit(z, means, 1), -1.0))
    best = fit(np.r_[ex0, [np.mean(r) for r in rows]])
    bs = np.array([fit(np.r_[ex0, [np.mean(rng.choice(r, len(r))) for r in rows]])
                   for _ in range(B)])
    return dict(quadratic=best[0], linear=best[1],
                quad_sd=float(bs[:, 0].std()), lin_sd=float(bs[:, 1].std()),
                curve=[float(ex0)] + [float(np.mean(r)) for r in rows])


def stage_los(R, seed):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    XYZ = positions(R, R["plx"])
    a = alignment(XYZ)
    obs = float(np.median(a))
    ctrl_meds, ctrl_all = [], []
    for i in range(100):
        ac = alignment(scrambled(XYZ, rng))
        ctrl_meds.append(float(np.median(ac)))
        if i < 5:
            ctrl_all.append(ac)
    ctrl_meds = np.array(ctrl_meds)
    blk = sky_blocks(R)
    boot = block_bootstrap_median(a, blk, seed=seed)
    ex_boot = boot - rng.choice(ctrl_meds, len(boot))
    ex = obs - ctrl_meds.mean()
    # the permutation p-value: how often a scrambled sample is as far out as observed
    p_perm = float((np.sum(ctrl_meds <= obs) + 1) / (len(ctrl_meds) + 1)) if ex < 0 else \
        float((np.sum(ctrl_meds >= obs) + 1) / (len(ctrl_meds) + 1))
    hist_edges = np.linspace(0, 1, 21)
    res = dict(observed=obs, control=float(ctrl_meds.mean()), control_sd=float(ctrl_meds.std()),
               excess=float(ex), excess_ci68=[float(v) for v in np.percentile(ex_boot, [16, 84])],
               excess_ci95=[float(v) for v in np.percentile(ex_boot, [2.5, 97.5])],
               observed_ci95=[float(v) for v in np.percentile(boot, [2.5, 97.5])],
               p_perm=p_perm, n_perm=len(ctrl_meds), n_blocks=int(blk.max() + 1),
               hist_edges=hist_edges.tolist(),
               hist_observed=np.histogram(a, hist_edges)[0].tolist(),
               hist_control=(np.histogram(np.concatenate(ctrl_all), hist_edges)[0] / len(ctrl_all)).tolist(),
               quartiles_observed=[float(v) for v in np.percentile(a, [25, 50, 75])],
               quartiles_control=[float(v) for v in np.percentile(np.concatenate(ctrl_all), [25, 50, 75])])
    # SIMEX
    rows = simex(R["plx"], R["eplx"], lambda p: positions(R, p), rng)
    res["simex"] = extrapolate(ZETAS, ex, rows)
    log(f"  {R['name']:8s} observed {obs:.3f} [{res['observed_ci95'][0]:.3f}, {res['observed_ci95'][1]:.3f}]"
        f"   control {res['control']:.3f} +- {res['control_sd']:.4f} (100 perms)"
        f"   excess {ex:+.3f}  95% [{res['excess_ci95'][0]:+.3f}, {res['excess_ci95'][1]:+.3f}]"
        f"   ({res['n_blocks']} sky blocks)")
    log(f"           SIMEX excess vs zeta (0, {', '.join(f'{z:g}' for z in ZETAS)}): "
        + "  ".join(f"{v:+.3f}" for v in res["simex"]["curve"])
        + f"   ->  error-free {res['simex']['quadratic']:+.3f} +- {res['simex']['quad_sd']:.3f}"
          f" (quadratic), {res['simex']['linear']:+.3f} (linear)   ({time.time()-t0:.0f} s)")
    return res


# ------------------------------------------------------------------ 3. mocks
MOCK = {
    "Orion":   dict(half=10.0, r_bg=(300, 480), r_cl=(360, 420), n_bg=3000, n_cl=8, m_cl=300, s_cl=3.0),
    "Sco-Cen": dict(half=30.0, r_bg=(60, 220), r_cl=(110, 170), n_bg=6000, n_cl=8, m_cl=800, s_cl=5.0),
}


def _cone_dirs(rng, n, half):
    mu = rng.uniform(np.cos(np.radians(half)), 1, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    s = np.sqrt(1 - mu ** 2)
    return np.column_stack([mu, s * np.cos(phi), s * np.sin(phi)])   # axis along +x


def mock(kind, P, rng):
    """Mock positions (true) in a heliocentric cone along +x."""
    u = _cone_dirs(rng, P["n_bg"], P["half"])
    r = rng.uniform(P["r_bg"][0] ** 3, P["r_bg"][1] ** 3, P["n_bg"]) ** (1 / 3)
    bg = u * r[:, None]
    cen_u = _cone_dirs(rng, P["n_cl"], 0.7 * P["half"])
    cen_r = rng.uniform(*P["r_cl"], P["n_cl"])
    if kind == "overlapping layers":             # pairs of clusters on one sightline
        cen_u[1::2] = cen_u[0::2]
        cen_r[0::2] = P["r_cl"][0]; cen_r[1::2] = P["r_cl"][1] + 20
    cls = []
    s = P["s_cl"]
    for cu, cr in zip(cen_u, cen_r):
        c = cu * cr
        if kind in ("radial filaments", "transverse filaments"):
            e1 = cu if kind == "radial filaments" else np.cross(cu, rng.normal(size=3))
            e1 = e1 / np.linalg.norm(e1)
            e2 = np.cross(e1, rng.normal(size=3)); e2 /= np.linalg.norm(e2)
            e3 = np.cross(e1, e2)
            z = rng.normal(size=(P["m_cl"], 3)) * np.array([2.5 * s, 0.63 * s, 0.63 * s])
            cls.append(c + z[:, :1] * e1 + z[:, 1:2] * e2 + z[:, 2:] * e3)
        else:
            cls.append(c + rng.normal(0, s, (P["m_cl"], 3)))
    X = np.vstack(cls + [bg])
    if kind == "distance gradient":            # everything tilts with sky position
        uu = X / np.linalg.norm(X, axis=1, keepdims=True)
        tilt = uu[:, 1] / np.sin(np.radians(P["half"]))
        X = X + uu * (0.3 * (P["r_bg"][1] - P["r_bg"][0]) * tilt)[:, None]
    return X


def stage_mocks(regions):
    log("\n3. THE DIAGNOSTIC ON MOCKS WITH KNOWN TRUTH")
    kinds = ["spherical clusters", "radial filaments", "transverse filaments",
             "distance gradient", "overlapping layers"]
    res = {}
    for R in regions:
        P = MOCK[R["name"]]
        res[R["name"]] = {}
        for kind in kinds:
            rows = []
            for seed in range(N_MOCK_SEEDS):
                rng = np.random.default_rng(70_000 + 10 * seed + kinds.index(kind))
                X = mock(kind, P, rng)
                d = np.linalg.norm(X, axis=1)
                unit = X / d[:, None]
                plx_true = 1000 / d
                eplx = rng.choice(R["eplx"] / R["plx"], len(d)) * plx_true   # same fractional errors
                plx = plx_true + eplx * rng.normal(size=len(d))
                mk = lambda p: unit * (1000 / np.clip(p, 0.2, None))[:, None]
                ex_true = excess(X, rng)[2]
                ex_obs = excess(mk(plx), rng)[2]
                sx = extrapolate(ZETAS, ex_obs, simex(plx, eplx, mk, rng, n_draw=4))
                rows.append((ex_true, ex_obs, sx["quadratic"], sx["linear"]))
            rows = np.array(rows)
            se = rows.std(0, ddof=1) / np.sqrt(len(rows))
            shift = rows[:, 1] - rows[:, 0]              # what the errors do, realisation by realisation
            res[R["name"]][kind] = dict(true=float(rows[:, 0].mean()), true_se=float(se[0]),
                                        observed=float(rows[:, 1].mean()), observed_se=float(se[1]),
                                        simex_quad=float(rows[:, 2].mean()), simex_quad_se=float(se[2]),
                                        simex_lin=float(rows[:, 3].mean()),
                                        error_shift=float(shift.mean()),
                                        error_shift_se=float(shift.std(ddof=1) / np.sqrt(len(shift))),
                                        seeds=len(rows))
            v = res[R["name"]][kind]
            log(f"  {R['name']:8s} {kind:22s} error-free {v['true']:+.3f}+-{v['true_se']:.3f}"
                f"   with errors {v['observed']:+.3f}+-{v['observed_se']:.3f}"
                f"   shift {v['error_shift']:+.3f}+-{v['error_shift_se']:.3f}"
                f"   SIMEX {v['simex_quad']:+.3f}+-{v['simex_quad_se']:.3f}")
    OUT["mocks"] = res


# ------------------------------------------------------------------ 4. depths
def group_depth_stats(XYZ, m):
    q = XYZ[m]
    u = q.mean(0) / np.linalg.norm(q.mean(0))
    return float(np.var(q @ u)), u


def random_field(rng, lx, by, theta, n_feat=400):
    """Gaussian random field on the sky, unit variance, covariance exp(-t^2/2 theta^2)."""
    w = rng.normal(0, 1 / theta, (n_feat, 2))
    ph = rng.uniform(0, 2 * np.pi, n_feat)
    return np.sqrt(2 / n_feat) * np.cos(np.column_stack([lx, by]) @ w.T + ph).sum(1)


def systematic_offsets(R, rng, theta):
    """One realisation of the parallax systematics, in mas."""
    lx = np.degrees((R["l"] - np.median(R["l"]) + np.pi) % (2 * np.pi) - np.pi) * np.cos(R["b"])
    by = np.degrees(R["b"])
    off = rng.normal(0, SYS_GLOBAL) + SYS_FIELD * random_field(rng, lx, by, theta)
    if R["G"] is not None:
        off = off + rng.normal(0, SYS_MAG) * (R["G"] - 15.0) / 3.0   # +-SYS_MAG over G = 12..18
    return off / 1000.0


def stage_depths(R, seed, S=200, B_per=2):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    XYZ = positions(R, R["plx"])
    d = np.linalg.norm(XYZ, axis=1)
    sig_d = d ** 2 * R["eplx"] / 1000
    # one set of systematics realisations, shared by every group
    SYS = []
    for s in range(S):
        Xs = positions(R, R["plx"] + systematic_offsets(R, rng, SYS_THETA[s % len(SYS_THETA)]))
        SYS.append((Xs, (np.linalg.norm(Xs, axis=1) ** 2 * R["eplx"] / 1000) ** 2))
    rows = []
    for g, nm in R["names"].items():
        m = R["groups"] == g
        if g in NOT_A_GROUP or m.sum() < MIN_GROUP:
            continue
        idx = np.flatnonzero(m)
        var_obs, _ = group_depth_stats(XYZ, m)
        err_med, err_rms2 = float(np.median(sig_d[m])), float(np.mean(sig_d[m] ** 2))
        int_old = np.sqrt(max(var_obs - err_med ** 2, 0))
        # SIMEX in parallax space on this group
        zv = [np.mean([group_depth_stats(positions(R, R["plx"] + np.sqrt(z) * R["eplx"]
                                                   * rng.normal(size=len(d))), m)[0]
                       for _ in range(20)]) for z in ZETAS]
        var_simex = float(np.polyval(np.polyfit(np.r_[0, ZETAS], np.r_[var_obs, zv], 1), -1.0))
        # member bootstrap x systematics, quadrature with the per-star errors
        var_int, sys_only = [], []
        for Xs, sd2 in SYS:
            v, _ = group_depth_stats(Xs, m)
            sys_only.append(np.sqrt(max(v - np.mean(sd2[m]), 0)))
            for _ in range(B_per):
                pick = rng.choice(idx, len(idx))
                q = Xs[pick]
                u = q.mean(0) / np.linalg.norm(q.mean(0))
                var_int.append(np.var(q @ u) - np.mean(sd2[pick]))
        var_int = np.array(var_int)
        dep = np.sqrt(np.clip(var_int, 0, None))
        rows.append(dict(group=str(g), name=str(nm), n=int(m.sum()), d=float(np.median(d[m])),
                         depth_obs=float(np.sqrt(var_obs)), sigma_d_med=err_med,
                         sigma_d_rms=float(np.sqrt(err_rms2)),
                         depth_int_published=float(int_old),
                         depth_int=float(np.sqrt(max(var_obs - err_rms2, 0))),
                         depth_int_simex=float(np.sqrt(max(var_simex, 0))),
                         ci68=[float(v) for v in np.percentile(dep, [16, 84])],
                         ci95=[float(v) for v in np.percentile(dep, [2.5, 97.5])],
                         p_var_le0=float(np.mean(var_int <= 0)),
                         sys_range=[float(np.min(sys_only)), float(np.max(sys_only))],
                         resolved=bool(np.mean(var_int <= 0) < 0.025)))
    rows.sort(key=lambda r: -r["n"])
    log(f"  {R['name']}: {len(rows)} groups with >= {MIN_GROUP} members ({time.time()-t0:.0f} s)")
    log(f"    {'group':24s} {'N':>5s} {'obs':>6s} {'sd_med':>6s} {'sd_rms':>6s} {'publ':>6s}"
        f" {'int':>6s} {'SIMEX':>6s}  {'68% CI':>13s}  {'95% CI':>13s}  {'sys-only':>11s}  P(var<=0)")
    for r in rows[:16]:
        log(f"    {r['name'][:24]:24s} {r['n']:5d} {r['depth_obs']:6.2f} {r['sigma_d_med']:6.2f}"
            f" {r['sigma_d_rms']:6.2f} {r['depth_int_published']:6.2f} {r['depth_int']:6.2f}"
            f" {r['depth_int_simex']:6.2f}  [{r['ci68'][0]:5.2f},{r['ci68'][1]:5.2f}]"
            f"  [{r['ci95'][0]:5.2f},{r['ci95'][1]:5.2f}]  [{r['sys_range'][0]:4.2f},{r['sys_range'][1]:4.2f}]"
            f"  {r['p_var_le0']:.3f}{'' if r['resolved'] else '   <- not resolved'}")
    log(f"    resolved (P(var<=0) < 2.5%): {sum(r['resolved'] for r in rows)}/{len(rows)}")
    return rows


def stage_los_systematics(R, seed, S=12):
    rng = np.random.default_rng(seed)
    ex = []
    for s in range(S):
        off = systematic_offsets(R, rng, SYS_THETA[s % len(SYS_THETA)])
        ex.append(excess(positions(R, R["plx"] + off), rng, n_ctrl=2)[2])
    log(f"  {R['name']}: LOS excess under {S} systematics realisations: "
        f"{np.min(ex):+.3f} .. {np.max(ex):+.3f} (mean {np.mean(ex):+.3f})")
    return dict(min=float(np.min(ex)), max=float(np.max(ex)), mean=float(np.mean(ex)))


# ------------------------------------------------------------------ 5. distances
def edsd_mode(plx, eplx, L=1.35):
    """Posterior mode of distance (kpc) under the EDSD prior (Bailer-Jones 2015):
    the real root of r^3/L - 2 r^2 + (plx/eplx^2) r - 1/eplx^2 = 0 nearest 1/plx."""
    out = np.empty(len(plx))
    for i, (p, e) in enumerate(zip(plx, eplx)):
        roots = np.roots([1 / L, -2, p / e ** 2, -1 / e ** 2])
        roots = roots[np.isreal(roots)].real
        roots = roots[roots > 0]
        out[i] = roots[np.argmin(np.abs(roots - 1 / p))]
    return out


def stage_posterior(R):
    r_mode = edsd_mode(R["plx"], R["eplx"]) * 1000
    r_inv = 1000 / R["plx"]
    rel = (r_mode - r_inv) / r_inv
    # group depths with the posterior-mode distances instead of 1/parallax
    XYZ = R["unit"] * r_mode[:, None]
    XYZi = positions(R, R["plx"])
    diffs = []
    for g in R["names"]:
        m = R["groups"] == g
        if g in NOT_A_GROUP or m.sum() < MIN_GROUP:
            continue
        diffs.append(np.sqrt(group_depth_stats(XYZ, m)[0]) - np.sqrt(group_depth_stats(XYZi, m)[0]))
    res = dict(median_rel=float(np.median(rel)), max_abs_rel=float(np.max(np.abs(rel))),
               depth_change_max=float(np.max(np.abs(diffs))) if diffs else 0.0)
    log(f"  {R['name']}: EDSD posterior mode vs 1/parallax: median {100*res['median_rel']:+.3f}%,"
        f" max |.| {100*res['max_abs_rel']:.3f}%;  largest change in a group depth"
        f" {res['depth_change_max']:.3f} pc")
    return res


def main():
    t0 = time.time()
    regions = [load_scocen(), load_orion()]
    log("1-2. LINE-OF-SIGHT ALIGNMENT: uncertainties, permutation null, SIMEX")
    OUT["los"] = {R["name"]: stage_los(R, 11 + i) for i, R in enumerate(regions)}
    log("\n   ... under parallax systematics")
    OUT["los_sys"] = {R["name"]: stage_los_systematics(R, 21 + i) for i, R in enumerate(regions)}
    stage_mocks(regions)
    log("\n4. GROUP DEPTHS: per-star errors, SIMEX, bootstrap, systematics")
    OUT["depths"] = {R["name"]: stage_depths(R, 31 + i) for i, R in enumerate(regions)}
    log("\n5. DISTANCE ESTIMATOR")
    # Orion only: the Sco-Cen distances are already the SigMA posteriors
    OUT["posterior"] = {R["name"]: stage_posterior(R) for R in regions if R["name"] == "Orion"}
    OUT["systematics"] = dict(global_uas=SYS_GLOBAL, mag_uas=SYS_MAG, field_uas=SYS_FIELD,
                              theta_deg=list(SYS_THETA))
    out = DATA / "results_depth.json"
    out.write_text(json.dumps(OUT, indent=1))
    log(f"\nwrote {out} ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
