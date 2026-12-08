"""
Prototype: separating spatial overdensity from phase-space (kinematic) coherence with LODESTAR.

Spatial contrast Lambda*_x is the existing statistic (3D, DR4; disc_env_orion.ecsv). Two new
per-star quantities use tangential velocities on the plane of the sky (disc_traceback frame, km/s)
and need no metric linking parsecs to km/s:

  Lambda*_v|x   kinematic coherence given position: the LODESTAR estimator in velocity space
                (D = 2), with the reference taken from the star's own spatial neighbourhood -- its
                M_POOL nearest neighbours on the sky. For each k in K, the star's k-th nearest
                velocity neighbour among the pool is compared with the median of the pool members'
                own k-th neighbour distances within the pool; u = M_k (r_k / r_ref)^2,
                p = P(Gamma(k) < u), Lambda = log2(k / u). Scales are combined per star with a
                Bonferroni factor and stars with Benjamini-Hochberg at q = 0.01, as in lodestar().
                High values: the star sits in a velocity clump within its region (a cold population).
  Lambda*_v|x,res
                the same after subtracting, in each pool, a linear velocity field fitted around the
                star (v = a + B (x - x_i)): smooth flows such as expansion are removed, clumps remain.
  coupling      does the star move with its own sky neighbours? In a reference pool (its M nearest sky
                neighbours, M in POOLS = 200 and 800), pool members are ranked by velocity distance from
                the star and each rank gets its Savage (log-rank) score; the statistic is the summed score
                of the star's k nearest sky neighbours (k in K_S = 8, 16, 32). If velocities are
                exchangeable within the pool, this is the sum of a random k-subset of fixed scores, and its
                distribution is computed exactly (dynamic programme; with the flow removed the fit uses the
                pool, so it is then approximate). Log-rank scores weigh the closest velocities most without
                fixing a velocity scale. Scales are combined with a Bonferroni
                factor (6) and stars with Benjamini-Hochberg at q = 0.01. Contrast: log2 of how much smaller
                the neighbours' velocity-distance ranks are than random ones (geometric mean), at the most
                significant scale. A star-centric membership test: a field star sitting in a cold core has a
                cold neighbourhood (temperature) but does not move with it (coupling). A smooth flow makes
                neighbours share velocity, so raw coupling also detects flows; with the flow removed it
                does not. (Replaces a first version that counted overlaps between the 16 nearest sky and
                20 nearest velocity neighbours in a 200-star pool: a compact core filled that pool, and
                the counts were too small to pass the FDR threshold, so it detected nothing in the mocks.)

  temperature   is the star's local neighbourhood kinematically colder than its group? The robust velocity
                dispersion of its K_T nearest sky neighbours against random K_T-subsets of its M_TEMP nearest
                group members (exchangeability null, normal approximation to the subset distribution of the
                log dispersion); with and without the local linear flow. Separates intrinsically cold
                populations (cold after the flow is removed) from coherent flows (cold only with the flow).

Reference scale: the clump statistic uses the M_POOL = 200 nearest sky neighbours; a cold core is
invisible against a reference made of itself, so the temperature contrast uses a group-scale reference
(M_TEMP = 800) and coupling uses both. A ladder of reference scales, like k_bg, is part of the design.

Calibration: (a) velocities shuffled among all stars of the same group (spatial-kinematic link
destroyed, group velocity distribution kept); (b) velocities drawn from one Gaussian per group with the
group's dispersion. Detections should then be near q x n.

Known answer to recover (disc_generations.py, disc_inv_25ori.py): the cold velocity components of
25 Ori, the ONC and sigma Ori are dense and kinematically cold; 25 Ori's warm population is diffuse and
expands coherently away from the cold cluster; field stars are neither.

Exploratory.
    python scripts/phase_prototype.py   -> data/results_phase_prototype.json, data/phase_prototype_orion.ecsv,
                                           figures/phase_prototype.{pdf,png}
"""
import json
import warnings

import numpy as np
from astropy.table import Table, join
from scipy.spatial import cKDTree
from scipy.special import gammainc
from scipy.stats import gamma as gamma_dist

from lodestar.lodestar import benjamini_hochberg
from lodestar.paths import DATA, data, figure

import disc_generations as dgn
import disc_origins as dor

warnings.filterwarnings("ignore")
K = np.array([4, 8, 16, 32])
M_POOL = 200
QREF = 0.5
Q_FDR = 0.01
K_S = np.array([8, 16, 32])         # coupling: sky-neighbour ladder
RES = 100                          # coupling: Savage scores on a 1/RES grid (the null is exact for the gridded statistic)
K_T = 32
M_TEMP = 800
POOLS = (200, 800)                 # coupling: reference ladder (M_POOL and M_TEMP)
V_CLIP = 10.0                      # km/s from the group median: runaways and bad motions excluded


def log(*a):
    print(*a, flush=True)


def decide(p):
    """Per-star p (Bonferroni over the k ladder) and BH detection at Q_FDR."""
    pj = np.minimum(1.0, len(K) * p.min(1))
    return pj, benjamini_hochberg(pj, Q_FDR)


def _robust_whiten(Vp):
    """Robust centre and covariance (median and MAD-scaled, with a correlation from the trimmed core)."""
    mu = np.median(Vp, 0)
    d = Vp - mu
    s = 1.4826 * np.median(np.abs(d), 0)
    core = np.all(np.abs(d) < 2.5 * s, axis=1)
    C = np.cov(d[core].T) if core.sum() > 10 else np.diag(s ** 2)
    C = C * (np.sum(s ** 2) / max(np.trace(C), 1e-9))          # scale to the robust spread
    L = np.linalg.cholesky(C + 1e-6 * np.eye(2))
    return mu, L


def velocity_contrast(P, V, residual=False, same=None):
    """Lambda*_v|x: is the star's velocity in a clump relative to a smooth (Gaussian) model of its
    spatial pool's velocities? Exact under that null: the k-th neighbour radius r_k has
    P(r_k <= r) = P(Binomial(M, p_model(r)) >= k), with p_model from the non-central chi-square."""
    from scipy.special import betainc
    from scipy.stats import ncx2
    n = len(P)
    tree = cKDTree(P)
    kq = M_POOL * 3 if same is not None else M_POOL + 1
    _, cand = tree.query(P, k=min(kq, n))
    lam = np.full((n, len(K)), np.nan)
    pv = np.ones((n, len(K)))
    for i in range(n):
        idx = cand[i]
        idx = idx[idx != i]
        if same is not None:
            idx = idx[same[idx] == same[i]]
        idx = idx[:M_POOL]
        M = len(idx)
        if M < 4 * K.max():
            continue
        Vp, vi = V[idx].copy(), V[i].copy()
        if residual:
            Xd = np.column_stack([np.ones(M), P[idx] - P[i]])
            coef, *_ = np.linalg.lstsq(Xd, Vp, rcond=None)
            Vp = Vp - Xd[:, 1:] @ coef[1:]
        mu, L = _robust_whiten(Vp)
        Z = np.linalg.solve(L, (Vp - mu).T).T
        zi = np.linalg.solve(L, vi - mu)
        dz = np.sort(np.linalg.norm(Z - zi, axis=1))
        rk = dz[K - 1]
        pm = ncx2.cdf(rk ** 2, 2, float(zi @ zi))                 # model probability within r_k
        pm = np.clip(pm, 1e-300, 1.0)
        lam[i] = np.log2(K / (M * pm))
        pv[i] = betainc(K.astype(float), (M - K + 1).astype(float), pm)   # P(Bin(M, pm) >= k)
    pj, det = decide(pv)
    istar = np.nanargmin(np.where(np.isfinite(lam), pv, 2.0), 1)
    return lam[np.arange(n), istar], pj, det


def _pools(P, same, M):
    """Each star's M nearest sky neighbours (itself excluded), within its own group when `same` is given, in
    order of sky distance. Rows are padded with -1 when the group has fewer than M + 1 members."""
    n = len(P)
    out = np.full((n, M), -1, int)
    for gi in ([np.arange(n)] if same is None else [np.flatnonzero(same == s) for s in np.unique(same)]):
        m = min(M, len(gi) - 1)
        if m < 1:
            continue
        _, nn = cKDTree(P[gi]).query(P[gi], k=m + 1)
        keep = nn != np.arange(len(gi))[:, None]
        keep[keep.sum(1) > m, -1] = False                         # a duplicate position took the star's own slot
        out[gi, :m] = gi[nn[keep].reshape(len(gi), m)]
    return out


_SCORES, _SF = {}, {}


def _savage(M):
    """Savage (log-rank) scores for velocity-distance ranks 1..M (rank 1 = closest), on an integer grid of
    1/RES: a_r = sum_{j=r..M} 1/j, the expected r-th largest of M unit exponentials (mean exactly 1)."""
    if M not in _SCORES:
        _SCORES[M] = np.rint(RES * np.cumsum(1.0 / np.arange(M, 0, -1))[::-1]).astype(int)
    return _SCORES[M]


def _null_sf(M):
    """Exact null of the sum of k of the M gridded scores drawn without replacement, for k = 0..max(K_S):
    sf[k][s] = P(S >= s). Counting dynamic programme over subsets (0/1 knapsack)."""
    if M not in _SF:
        s, kmax = _savage(M), int(K_S.max())
        smax = int(s[:kmax].sum())
        C = np.zeros((kmax + 1, smax + 1))
        C[0, 0] = 1.0
        for a in s:
            C[1:, a:] += C[:-1, :smax + 1 - a]                   # numpy buffers overlapping operands
        _SF[M] = [np.cumsum(row[::-1])[::-1] / row.sum() if row.sum() > 0 else None for row in C]
    return _SF[M]


def coupling(P, V, residual=False, same=None, pools=None, ks=None):
    """Does the star move with its own sky neighbours? Within each reference pool (its M nearest sky
    neighbours, M in POOLS), rank the pool members by velocity distance from the star and give each rank its
    Savage score; the statistic is the summed score of the star's k nearest sky neighbours (k in K_S).
    Under the null that velocities are exchangeable within the pool, this is the sum of a random k-subset of
    the M scores, whose distribution is computed exactly. Scales (pool x k) are combined per star with a
    Bonferroni factor and stars with Benjamini-Hochberg at Q_FDR. Contrast at the most significant scale:
    log2 of how much smaller the neighbours' velocity-distance ranks are than random (geometric mean)."""
    pools = POOLS if pools is None else tuple(pools)
    ks = K_S if ks is None else np.asarray(ks)
    n = len(P)
    pmin, c = np.ones(n), np.full(n, np.nan)
    for M in pools:
        NB = _pools(P, same, M)
        for i in range(n):
            idx = NB[i][NB[i] >= 0]
            m = len(idx)
            kk = ks[4 * ks <= m]
            if not len(kk):
                continue
            Vp, vi = V[idx], V[i]
            if residual:                                         # local linear field centred on the star
                Xd = np.column_stack([np.ones(m), P[idx] - P[i]])
                coef, *_ = np.linalg.lstsq(Xd, Vp, rcond=None)
                Vp = Vp - Xd[:, 1:] @ coef[1:]
            rank = np.empty(m, int)
            rank[np.argsort(np.linalg.norm(Vp - vi, axis=1), kind="stable")] = np.arange(m)
            cs = np.cumsum(_savage(m)[rank])                     # pool is in sky order: cs[k-1] = k nearest
            sf = _null_sf(m)
            for k in kk:
                S = int(cs[k - 1])
                p = float(sf[k][S])
                if p < pmin[i] or np.isnan(c[i]):
                    pmin[i], c[i] = p, (S / (RES * k) - 1.0) / np.log(2)
    pj = np.minimum(1.0, len(pools) * len(ks) * pmin)
    return c, pj, benjamini_hochberg(pj, Q_FDR)


def _rdisp(X):
    m = np.median(X, axis=-2, keepdims=True)
    return np.sqrt(0.5 * np.sum((1.4826 * np.median(np.abs(X - m), axis=-2)) ** 2, axis=-1))


def temperature(P, V, same, residual=False, k_t=None, m_t=None, ndraw=200, seed=3):
    """log2(group-scale / local robust velocity dispersion) and a one-sided p (local colder)."""
    from scipy.stats import norm
    k_t, m_t = k_t or K_T, m_t or M_TEMP
    rng = np.random.default_rng(seed)
    n = len(P)
    _, cand = cKDTree(P).query(P, k=min(3 * m_t, n))
    T, p = np.full(n, np.nan), np.ones(n)
    for i in range(n):
        idx = cand[i]
        idx = idx[same[idx] == same[i]][:m_t]                     # the star itself comes first
        if len(idx) < 4 * k_t:
            continue
        Vp = V[idx].copy()
        if residual:
            Xd = np.column_stack([np.ones(len(idx)), P[idx] - P[i]])
            coef, *_ = np.linalg.lstsq(Xd, Vp, rcond=None)
            Vp = Vp - Xd[:, 1:] @ coef[1:]
        loc = np.log(_rdisp(Vp[:k_t][None])[0])
        nul = np.log(_rdisp(Vp[np.array([rng.choice(len(idx), k_t, replace=False) for _ in range(ndraw)])]))
        p[i] = norm.cdf((loc - nul.mean()) / nul.std())
        T[i] = (nul.mean() - loc) / np.log(2)
    return T, p, benjamini_hochberg(p, Q_FDR)


def summary(name, lam, det, groups):
    out = {"n_detected": int(det.sum()), "frac_detected": float(det.mean())}
    out["by_group"] = {g: [int(det[gi].sum()), int(gi.sum())] for g, gi in groups.items()}
    return out


def run_all(P, V, groups_id):
    r = {}
    for ctx, same in (("all", None), ("group", groups_id)):
        for res in (False, True):
            tag = f"{ctx}{'_res' if res else ''}"
            r[f"v_{tag}"] = velocity_contrast(P, V, residual=res, same=same)
            r[f"c_{tag}"] = coupling(P, V, residual=res, same=same)
    r["t_group"] = temperature(P, V, groups_id)
    r["t_group_res"] = temperature(P, V, groups_id, residual=True)
    return r


def main():
    rng = np.random.default_rng(31)
    ft = dor.frame_table()
    env = Table.read(data("disc_env_orion.ecsv"))["dr4_source_id", "lam4", "det4"]
    ft = join(ft, env, keys="dr4_source_id", join_type="left")
    vel, _ = dgn.assign_components()
    ft = join(ft, vel["dr4_source_id", "vcomp"], keys="dr4_source_id", join_type="left")
    g = np.asarray(ft["grp_all"]).astype(str)
    vc = np.ma.filled(np.ma.asarray(ft["vcomp"]).astype(str), "")
    P = np.column_stack([ft["px"], ft["py"]]).astype(float)
    V = np.column_stack([ft["vx"], ft["vy"]]).astype(float)
    ok = np.ones(len(ft), bool)
    for gg in np.unique(g):
        k = g == gg
        ok[k] = np.linalg.norm(V[k] - np.median(V[k], 0), axis=1) < V_CLIP
    ft, g, vc, P, V = ft[ok], g[ok], vc[ok], P[ok], V[ok]
    n = len(ft)
    gid = np.unique(g, return_inverse=True)[1]
    lam_x = np.asarray(ft["lam4"], float)
    core = np.zeros(n, bool)                                      # spatial axis: Lambda* above the group median
    for gg in np.unique(g):
        k = g == gg
        core[k] = lam_x[k] > np.median(lam_x[k])
    log(f"{n} Orion stars (pool {M_POOL}, k = {K.tolist()}, q = {Q_FDR}); spatial axis: Lambda*_x above / below the group median")
    cls = {"cold components": np.char.endswith(vc, "|cold"),
           "25 Ori warm": np.isin(vc, ["25 Ori/OB1a|mid", "25 Ori/OB1a|hot"]),
           "ONC warm": np.isin(vc, ["ONC|mid", "ONC|hot"]),
           "sigma Ori warm": vc == "$\\sigma$ Ori|hot",
           "lambda Ori": vc == "$\\lambda$ Ori|single",
           "field": g == "field"}
    out = {"n": n, "config": dict(K=K.tolist(), M_POOL=M_POOL, Q_FDR=Q_FDR, coupling=dict(K_S=K_S.tolist(), POOLS=list(POOLS), scores="Savage", null="exact"),
                                  temperature=dict(K_T=K_T, M_TEMP=M_TEMP))}
    R = run_all(P, V, gid)
    labels = {"v_all": "v-clump vs neighbourhood", "v_all_res": "  same, flow removed", "c_all": "coupling vs neighbourhood",
              "c_all_res": "  same, flow removed", "v_group": "v-clump within own group", "v_group_res": "  same, flow removed",
              "c_group": "coupling within own group", "c_group_res": "  same, flow removed",
              "t_group": "colder than own group", "t_group_res": "  same, flow removed"}
    out["real"] = {}
    log("\n== fraction detected at q = 0.01, by known population")
    log(f"   {'statistic':28s}" + "".join(f"{nm[:13]:>14s}" for nm in cls))
    for key, lab in labels.items():
        det = R[key][2]
        out["real"][key] = {nm: [int(det[sel].sum()), int(sel.sum())] for nm, sel in cls.items()}
        log(f"   {lab:28s}" + "".join(f"{100 * det[sel].mean():13.1f}%" for sel in cls.values()))
    for key in ("v_all", "c_all", "v_group", "c_group", "c_group_res", "t_group", "t_group_res"):
        ft[f"lam_{key}"], ft[f"p_{key}"], ft[f"det_{key}"] = R[key]
    # nulls
    out["null"] = {}
    log("\n== nulls (detections of n stars; should be near zero)")
    for label in ("gaussian per group", "shuffled within groups"):
        Vn = V.copy()
        for gg in np.unique(g):
            k = np.flatnonzero(g == gg)
            if label.startswith("shuffled"):
                Vn[k] = V[rng.permutation(k)]
            else:
                mu = np.median(V[k], 0)
                Vn[k] = mu + rng.standard_normal((len(k), 2)) * (1.4826 * np.median(np.abs(V[k] - mu), 0))
        Rn = run_all(P, Vn, gid)
        out["null"][label] = {key: int(Rn[key][2].sum()) for key in labels}
        log(f"   {label:24s} " + ", ".join(f"{key} {Rn[key][2].sum()}" for key in labels))
    # 2x2 within the named groups: core/outskirt x coherent (v-clump or coupling, within own group)
    kin = R["t_group_res"][2]
    named = np.isin(g, ["ONC", "25 Ori/OB1a", "$\\lambda$ Ori", "$\\sigma$ Ori"])
    quad = {"core, cold": core & kin, "core, not cold": core & ~kin, "outskirts, cold": ~core & kin, "outskirts, not cold": ~core & ~kin}
    out["quadrants_named"] = {q: {nm: int((m & sel & named).sum()) for nm, sel in cls.items()} for q, m in quad.items()}
    log("\n== within the named groups: spatial core/outskirts x intrinsically cold (dispersion contrast, flow removed)")
    log(f"   {'':24s}" + "".join(f"{nm[:13]:>14s}" for nm in cls if nm != "field"))
    for q, m in quad.items():
        log(f"   {q:24s}" + "".join(f"{(m & sel & named).sum():>14d}" for nm, sel in cls.items() if nm != "field"))
    ft["core"] = core
    keep = [c for c in ft.colnames if c in ("dr4_source_id", "grp_all", "vcomp", "px", "py", "vx", "vy", "lam4", "core") or c.startswith(("lam_", "p_", "det_"))]
    ft[keep].write(data("phase_prototype_orion.ecsv"), format="ascii.ecsv", overwrite=True)
    (DATA / "results_phase_prototype.json").write_text(json.dumps(out, indent=1))
    plot(ft, g, vc)


def plot(ft, g, vc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "mathtext.fontset": "dejavusans"})
    k = g == "25 Ori/OB1a"
    t = ft[k]
    px, py = np.asarray(t["px"], float), np.asarray(t["py"], float)
    core, cold_k = np.asarray(t["core"], bool), np.asarray(t["det_t_group_res"], bool)
    vck = vc[k]
    cold = np.char.endswith(vck, "|cold")
    warm = np.isin(vck, ["25 Ori/OB1a|mid", "25 Ori/OB1a|hot"])
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7))
    cols = {(True, True): ("#7a2fb5", "dense core, cold"), (True, False): ("#f2a33a", "dense core only"),
            (False, True): ("#2a9d8f", "outskirts, cold"), (False, False): ("0.82", "neither")}
    a = axs[0]
    for (c1, c2), (col, lab) in sorted(cols.items(), key=lambda x: x[0] == (False, False), reverse=True):
        m = (core == c1) & (cold_k == c2)
        a.scatter(px[m], py[m], s=5, color=col, lw=0, label=lab)
    a.set_title("(a) 25 Ori: density x intrinsic coldness", fontsize=7.5, loc="left")
    a.set_xlabel("x (pc)", fontsize=7.5); a.set_ylabel("y (pc)", fontsize=7.5)
    a.legend(fontsize=5.6, frameon=False, loc="lower right", markerscale=2)
    a.set_ylim(-34, 16)
    a.set_aspect("equal")
    for ax, col, ttl in ((axs[1], "lam_t_group", "(b) colder than the group, flow kept"),
                         (axs[2], "lam_t_group_res", "(c) colder than the group, flow removed")):
        v = np.asarray(t[col], float)
        fin = np.isfinite(v)
        bins = np.linspace(-2, 3, 41)
        ax.hist(v[cold & fin], bins=bins, histtype="step", color="#257de0", lw=1.3, density=True, label="cold component")
        ax.hist(v[warm & fin], bins=bins, histtype="step", color="#f47230", lw=1.3, density=True, label="warm components")
        ax.axvline(0, color="0.6", lw=0.7, ls="--")
        ax.set_title(ttl, fontsize=7.5, loc="left")
        ax.set_xlabel("log$_2$(group / local velocity dispersion)", fontsize=7.5)
        ax.legend(fontsize=5.6, frameon=False, loc="upper right")
        ax.set_yticks([])
    for ax in axs:
        ax.tick_params(labelsize=7)
        for sd in ("right", "top"):
            ax.spines[sd].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figure(f"phase_prototype.{ext}"), dpi=250 if ext == "png" else None, bbox_inches="tight")
    log("wrote figures/phase_prototype.pdf/.png")


if __name__ == "__main__":
    main()
