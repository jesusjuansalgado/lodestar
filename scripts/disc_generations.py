"""
Young-star discs against local density: step 16, one generation or two?

The Orion density effect follows a star's position within its group, not the
density it has experienced (disc_age_env.py, disc_traceback.py). One reading:
the dense cores are a first, older generation and the outskirts hold
later-born stars. Because the disc fraction falls exponentially with age, a
young minority in the outskirts can produce the whole effect while moving the
mean age only a little, so the linear age budget would underestimate age.
Two tests:

  1 young tail   For each age indicator (CIDA and Gaia-ESO lithium, Gaia-ESO
                 gamma, APOGEE log g, photometric dM; all oriented so that
                 higher = older and corrected for Teff or colour), the
                 youngest fifth and third of each named group are flagged, and
                 the odds of being young are fitted against Lambda* with a
                 fixed effect per group (permutation p within groups). The
                 shape of the difference: quantiles of the group-centred
                 indicator in the denser and the sparser half of each group.
                 A young minority predicts a difference concentrated in the
                 young quantiles; a uniform age gradient, the same difference
                 at every quantile.

  2 kinematic    Stars are grouped by position and DR4 motion together
    groups       (DBSCAN on the sky-plane position and the tangential velocity
                 times a timescale, so that 1 km/s weighs as a few pc), which
                 tends to separate generations, and the disc test is repeated
                 with kinematic group x colour x G strata. Control: DBSCAN on
                 position alone, tuned to a similar number of groups. If the
                 effect lives between generations, it should weaken inside
                 kinematic groups but not inside spatial ones. Across the
                 kinematic groups: do the disc-poor ones have higher Lambda*
                 and older ages?

    python scripts/disc_generations.py   -> data/results_disc_generations.json
"""
import json
import warnings

import numpy as np
from astropy.table import Table, join, unique
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from lodestar.paths import DATA, data

import disc_density as dd
import disc_fuv as df
import disc_ges as dg
import disc_specage as ds
import disc_traceback as dt
import disc_validation as dv

warnings.filterwarnings("ignore")
N_PERM = 2000
N_BOOT = 500
QUANT = (10, 25, 50, 75, 90)
T_SCALE = 3.0            # Myr: 1 pc/Myr of velocity weighs as T_SCALE pc
MIN_SAMPLES = 10
MIN_GROUP = 25
INDICATORS = ("age_li", "age_li_ges", "age_gamma", "age_logg", "dM")


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ data
def with_indicators():
    """Isolated, WISE-classified Orion stars with every age indicator attached."""
    o, _, _ = ds.attach(ds.sample())
    G = dg.ges()
    _, refs = dg.calibrate(G)
    w = Table.read(data("wise_discs_orion.ecsv"))["dr4_source_id", "dr3_source_id"]
    o = join(o, w, keys="dr4_source_id", join_type="left")
    go = G[np.isin(G["cluster"], dg.ORION)]
    go = unique(go[np.argsort(-np.asarray(go["p3d"]))], keys="dr3_source_id", keep="first")
    o = join(o, go["dr3_source_id", "teff", "gamma", "ewli"], keys="dr3_source_id", join_type="left")
    for col, name in (("gamma", "age_gamma"), ("ewli", "age_li_ges")):
        o[name] = dg.indicator(Table({"teff": dv.fl(o, "teff"), col: dv.fl(o, col)}), col, refs[col])
    return o


# ------------------------------------------------------------------ test 1
def centred(v, g):
    out = np.full(len(v), np.nan)
    for gg in np.unique(g):
        k = g == gg
        out[k] = v[k] - np.median(v[k])
    return out


def young_tail(o, ind, rng):
    g = np.asarray(o["group"]).astype(str)
    v, lam = np.asarray(o[ind], float), np.asarray(o["lam4"], float)
    k = np.isfinite(v) & np.isfinite(lam) & ~np.isin(g, list(dd.ORI_NOT_GROUPS))
    for gg in np.unique(g[k]):
        if (k & (g == gg)).sum() < 15:
            k &= g != gg
    v, lam, g = v[k], lam[k], g[k]
    r = dict(n=int(k.sum()), groups={gg: int((g == gg).sum()) for gg in np.unique(g)})
    if r["n"] < 40:
        return r
    for frac, name in ((0.2, "fifth"), (1 / 3, "third")):
        young = np.zeros(len(v), int)
        for gg in np.unique(g):
            m = g == gg
            young[m] = (v[m] <= np.quantile(v[m], frac)).astype(int)
        b, e = df.logit_terms(young, [lam], g)
        obs = b[0]
        null = []
        for _ in range(N_PERM // 4):
            lp = lam.copy()
            for gg in np.unique(g):
                m = np.flatnonzero(g == gg)
                lp[m] = lp[rng.permutation(m)]
            null.append(df.logit_terms(young, [lp], g)[0][0])
        p = (1 + np.sum(np.abs(null) >= abs(obs))) / (1 + len(null))
        r[f"young_{name}"] = dict(or_per_lambda=float(np.exp(obs)), or_ci95=[float(np.exp(obs - 1.96 * e[0])), float(np.exp(obs + 1.96 * e[0]))],
                                  p_perm=float(p))
    vc, lc = centred(v, g), centred(lam, g)
    lo, hi = lc < 0, lc >= 0
    q = lambda x: np.percentile(x, QUANT)
    d0 = q(vc[hi]) - q(vc[lo])
    boot = []
    for _ in range(N_BOOT):
        a = rng.choice(np.flatnonzero(lo), lo.sum()); b2 = rng.choice(np.flatnonzero(hi), hi.sum())
        boot.append(q(vc[b2]) - q(vc[a]))
    boot = np.array(boot)
    sd = float(np.nanstd(vc))
    r["quantile_shift"] = dict(quantiles=list(QUANT), dense_minus_sparse=[float(x) for x in d0],
                               ci95=[[float(a), float(b)] for a, b in zip(*np.percentile(boot, [2.5, 97.5], axis=0))],
                               in_sd=[float(x / sd) for x in d0], indicator_sd=sd)
    # young-end minus median shift: > 0 when the denser half lacks a young tail beyond a uniform shift
    tail = boot[:, 0] - boot[:, 2]
    r["quantile_shift"]["q10_minus_q50"] = float(d0[0] - d0[2])
    r["quantile_shift"]["q10_minus_q50_ci95"] = [float(x) for x in np.percentile(tail, [2.5, 97.5])]
    return r


# ------------------------------------------------------------------ test 2
def dbscan(F, eps, min_samples=MIN_SAMPLES):
    tree = cKDTree(F)
    core = tree.query_ball_point(F, eps, return_length=True) >= min_samples
    ci = np.flatnonzero(core)
    pairs = tree.query_pairs(eps, output_type="ndarray")
    pairs = pairs[core[pairs[:, 0]] & core[pairs[:, 1]]]
    lab = np.full(len(F), -1)
    if len(ci):
        A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(F), len(F)))
        _, cc = connected_components(A, directed=False)
        lab[ci] = cc[ci]
        border = np.flatnonzero(~core)
        if len(border):
            d, j = cKDTree(F[ci]).query(F[border])
            ok = d <= eps
            lab[border[ok]] = cc[ci[j[ok]]]
    ids, counts = np.unique(lab[lab >= 0], return_counts=True)
    small = ids[counts < MIN_GROUP]
    lab[np.isin(lab, small)] = -1
    ids = np.unique(lab[lab >= 0])
    remap = {old: new for new, old in enumerate(ids)}
    return np.array([remap.get(x, -1) for x in lab])


def eps_for(F, target, lo=0.2, hi=20.0):
    """The eps giving the number of groups closest to target (ties: more stars assigned)."""
    best = None
    for eps in np.geomspace(lo, hi, 40):
        lab = dbscan(F, eps)
        n, frac = int(lab.max() + 1), float(np.mean(lab >= 0))
        key = (abs(n - target), -frac)
        if best is None or key < best[0]:
            best = (key, eps, n, frac)
    return best[1], best[2], best[3]


def kinematic_groups(o, rng):
    s, _, _ = dt.sample()
    P0, Vp, _, _, _ = dt.frame(s)
    Vc = Vp - np.median(Vp, axis=0)
    out = {}
    feats = {"kinematic": np.column_stack([P0, Vc * T_SCALE]), "spatial": P0}
    labels = {}
    kin_eps = None
    for name in ("kinematic", "spatial"):
        F = feats[name]
        if name == "kinematic":
            k10 = cKDTree(F).query(F, MIN_SAMPLES + 1)[0][:, -1]
            kin_eps = float(np.median(k10))
            lab = dbscan(F, kin_eps)
            eps = kin_eps
        else:
            eps, _, _ = eps_for(F, int(labels["kinematic"].max() + 1))
            lab = dbscan(F, eps)
        labels[name] = lab
        out[name] = dict(eps=float(eps), n_groups=int(lab.max() + 1), frac_assigned=float(np.mean(lab >= 0)))
        log(f"   {name:9s} DBSCAN eps {eps:.2f}: {out[name]['n_groups']} groups, {out[name]['frac_assigned']:.0%} of stars assigned")
    tab = Table({"dr4_source_id": np.asarray(s["dr4_source_id"], np.int64),
                 "kin": labels["kinematic"].astype(str), "spa": labels["spatial"].astype(str)})
    oo = join(o, tab, keys="dr4_source_id")
    named = ~np.isin(np.asarray(oo["group"]).astype(str), list(dd.ORI_NOT_GROUPS))
    both = named & (np.asarray(oo["kin"]) != "-1") & (np.asarray(oo["spa"]) != "-1")
    sub = oo[both]
    out["n_common"] = int(both.sum())
    log(f"   test stars in a named group and in both a kinematic and a spatial group: {both.sum()}")
    res = {}
    for name, col in (("named groups", "group"), ("kinematic groups", "kin"), ("spatial groups", "spa")):
        t = sub.copy()
        t["group"] = t[col]
        lab, keep = dd.strata(t, gbins=dd.GBINS, drop=("-1",))
        r = dd.test(f"Orion, isolated, common stars, {name} x colour x G", t, lab, keep)
        lam = np.asarray(t["lam4"], float)
        within = np.concatenate([lam[keep & (lab == L)] - lam[keep & (lab == L)].mean() for L in np.unique(lab[keep])])
        res[name] = {k: v for k, v in r.items() if k != "groups"}
        res[name]["lambda_sd_within_strata"] = float(within.std())
    out["tests"] = res

    # across kinematic groups: disc fraction against Lambda* and age
    g = np.asarray(oo["kin"]).astype(str)
    rows = []
    for gg in np.unique(g[g != "-1"]):
        k = g == gg
        if k.sum() < 15:
            continue
        rows.append(dict(group=gg, n=int(k.sum()), disc_frac=float(np.mean(np.asarray(oo["disc"], int)[k])),
                         lam_med=float(np.median(np.asarray(oo["lam4"], float)[k])),
                         dM_med=float(np.nanmedian(np.asarray(oo["dM"], float)[k])),
                         named=str(max(set(np.asarray(oo["group"]).astype(str)[k]), key=list(np.asarray(oo["group"]).astype(str)[k]).count))))
    out["kinematic_group_table"] = rows
    if len(rows) >= 5:
        f = np.array([r["disc_frac"] for r in rows])
        out["across_groups"] = dict(
            n_groups=len(rows),
            spearman_disc_lambda=float(spearmanr(f, [r["lam_med"] for r in rows]).statistic),
            p_disc_lambda=float(spearmanr(f, [r["lam_med"] for r in rows]).pvalue),
            spearman_disc_age=float(spearmanr(f, [r["dM_med"] for r in rows], nan_policy="omit").statistic),
            p_disc_age=float(spearmanr(f, [r["dM_med"] for r in rows], nan_policy="omit").pvalue))
    return out


# ------------------------------------------------------------------ test 2b: velocity populations within each group
def gmm(X, k, rng, n_iter=300, n_init=8):
    """Gaussian mixture by EM (full covariances); returns responsibilities, BIC and the components."""
    n, d = X.shape
    best = None
    for _ in range(n_init):
        mu = X[rng.choice(n, k, replace=False)]
        cov = np.array([np.cov(X.T) for _ in range(k)])
        w = np.full(k, 1 / k)
        ll_old = -np.inf
        for _ in range(n_iter):
            logp = np.empty((n, k))
            for j in range(k):
                c = cov[j] + 1e-6 * np.eye(d)
                diff = X - mu[j]
                sol = np.linalg.solve(c, diff.T).T
                logp[:, j] = np.log(w[j]) - 0.5 * (np.sum(diff * sol, 1) + np.log(np.linalg.det(c)) + d * np.log(2 * np.pi))
            mx = logp.max(1, keepdims=True)
            ll = float(np.sum(mx[:, 0] + np.log(np.exp(logp - mx).sum(1))))
            r = np.exp(logp - mx); r /= r.sum(1, keepdims=True)
            nk = r.sum(0) + 1e-9
            w, mu = nk / n, (r.T @ X) / nk[:, None]
            cov = np.array([((X - mu[j]).T * r[:, j]) @ (X - mu[j]) / nk[j] for j in range(k)])
            if ll - ll_old < 1e-6:
                break
            ll_old = ll
        if best is None or ll > best[0]:
            best = (ll, r, w, mu, cov)
    ll, r, w, mu, cov = best
    npar = k * (d + d * (d + 1) / 2) + (k - 1)
    return r, -2 * ll + npar * np.log(n), w, mu, cov


def velocity_populations(o, rng):
    """Within each named group: Gaussian mixtures in tangential velocity (BIC), components named by dispersion.

    Then: disc fraction and ages of the cold against the hot component (Fisher, Mann-Whitney), and the disc
    test on the same stars with named-group strata, with velocity-component strata, and within the hot
    and the cold components separately.
    """
    from scipy.stats import fisher_exact, mannwhitneyu
    vel, out = assign_components()
    oo = join(o, vel["dr4_source_id", "vcomp"], keys="dr4_source_id")
    return _component_tests(oo, out)


def assign_components():
    """Velocity component ('<group>|cold', '|mid', '|hot', '|single' or '|none') for every star of the four named groups."""
    s, _, _ = dt.sample()
    _, Vp, _, _, _ = dt.frame(s)
    vel = Table({"dr4_source_id": np.asarray(s["dr4_source_id"], np.int64),
                 "vx": Vp[:, 0] / dt.KMS_TO_PC_MYR, "vy": Vp[:, 1] / dt.KMS_TO_PC_MYR, "grp_all": s["group"]})
    gall = np.asarray(vel["grp_all"]).astype(str)
    comp_all = np.full(len(vel), "", dtype=object)
    out = {"groups": {}}
    for ig, gg in enumerate(("ONC", "25 Ori/OB1a", "$\\lambda$ Ori", "$\\sigma$ Ori")):
        k = np.flatnonzero(gall == gg)
        X = np.column_stack([vel["vx"][k], vel["vy"][k]])
        keep = np.linalg.norm(X - np.median(X, 0), axis=1) < 10          # drop runaways and bad motions
        grng = np.random.default_rng(100 + ig)
        fits = {kk: gmm(X[keep], kk, grng, n_init=20) for kk in (1, 2, 3)}
        kb = min(fits, key=lambda kk: fits[kk][1])
        r, bic, w, mu, cov = fits[kb]
        disp = np.array([np.sqrt(np.trace(c) / 2) for c in cov])
        order = np.argsort(disp)
        name = {0: "single"} if kb == 1 else {j: ("cold" if j == order[0] else "hot" if j == order[-1] else "mid") for j in range(kb)}
        lab = np.full(len(k), -1)
        lab[keep] = np.argmax(r, 1)
        comp_all[k] = [f"{gg}|{name.get(x, 'none')}" for x in lab]
        out["groups"][gg] = dict(n=int(len(k)), k_best=int(kb), bic={str(kk): float(fits[kk][1]) for kk in fits},
                                 components={name[j]: dict(weight=float(w[j]), sigma_kms=float(disp[j]),
                                                           mean_kms=[float(a) for a in mu[j]]) for j in range(kb)})
        log(f"   {gg:14s} {len(k)} stars: BIC prefers {kb} velocity component(s): "
            + ", ".join(f"{name[j]} {w[j]:.2f} ({disp[j]:.2f} km/s)" for j in order))
    vel["vcomp"] = comp_all.astype(str)
    return vel, out


def _component_tests(oo, out):
    from scipy.stats import fisher_exact, mannwhitneyu
    g = np.asarray(oo["group"]).astype(str)
    vc = np.asarray(oo["vcomp"]).astype(str)
    disc = np.asarray(oo["disc"], int)
    named = ~np.isin(g, list(dd.ORI_NOT_GROUPS))
    out["cold_vs_hot"] = {}
    for gg in out["groups"]:
        c = named & (vc == f"{gg}|cold")
        h = named & np.char.startswith(vc, f"{gg}|") & ~np.isin(vc, [f"{gg}|cold", f"{gg}|none"])   # warmer components
        if c.sum() < 20 or h.sum() < 20:
            continue
        tab = [[int(disc[c].sum()), int(c.sum() - disc[c].sum())], [int(disc[h].sum()), int(h.sum() - disc[h].sum())]]
        r = dict(cold_n=int(c.sum()), cold_discs=tab[0][0], hot_n=int(h.sum()), hot_discs=tab[1][0],
                 fisher_p=float(fisher_exact(tab)[1]),
                 cold_lam_med=float(np.median(np.asarray(oo["lam4"], float)[c])), hot_lam_med=float(np.median(np.asarray(oo["lam4"], float)[h])))
        for ind in ("age_li", "age_logg", "dM", "age_gamma"):
            a, b = np.asarray(oo[ind], float)[c], np.asarray(oo[ind], float)[h]
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            if len(a) >= 8 and len(b) >= 8:
                r[ind] = dict(cold_median=float(np.median(a)), hot_median=float(np.median(b)), n_cold=int(len(a)),
                              n_hot=int(len(b)), mannwhitney_p=float(mannwhitneyu(a, b).pvalue))
        out["cold_vs_hot"][gg] = r
        log(f"   {gg:14s} cold: {r['cold_discs']}/{r['cold_n']} discs, median Lambda* {r['cold_lam_med']:+.2f};  hot: "
            f"{r['hot_discs']}/{r['hot_n']}, {r['hot_lam_med']:+.2f};  Fisher p = {r['fisher_p']:.2g}  (hot = all warmer components)")
        for ind in ("age_li", "age_logg", "dM", "age_gamma"):
            if ind in r:
                x = r[ind]
                log(f"      {ind:9s} cold {x['cold_median']:+.3f} (n={x['n_cold']}), hot {x['hot_median']:+.3f} (n={x['n_hot']}); "
                    f"Mann-Whitney p = {x['mannwhitney_p']:.2g}")
    sub = oo[named & ~np.char.endswith(vc, "none")]
    svc = np.asarray(sub["vcomp"]).astype(str)
    res = {}
    for name, rows, col in (("named groups", np.ones(len(sub), bool), "group"),
                            ("velocity components", np.ones(len(sub), bool), "vcomp"),
                            ("hot and single components", np.array([x.endswith(("|hot", "|single")) for x in svc]), "vcomp"),
                            ("cold components", np.array([x.endswith("|cold") for x in svc]), "vcomp")):
        t = sub[rows].copy()
        t["group"] = t[col]
        r = dd.test(f"Orion, isolated, {name} x colour x G", t, *dd.strata(t, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS))
        res[name] = {kk: v for kk, v in r.items() if kk != "groups"}
    out["tests"] = res
    return out


def tail_link(o, ind):
    """Disc fraction among the youngest fifth and the rest, and the disc effect the young-tail gradient implies."""
    g = np.asarray(o["group"]).astype(str)
    v, lam, disc = np.asarray(o[ind], float), np.asarray(o["lam4"], float), np.asarray(o["disc"], int)
    lab, keep = dd.strata(o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    k = keep & np.isfinite(v)
    young = np.zeros(len(o), int)
    for gg in np.unique(g[k]):
        m = k & (g == gg)
        young[m] = (v[m] <= np.quantile(v[m], 0.2)).astype(int)
    fy, fo = float(disc[k & (young == 1)].mean()), float(disc[k & (young == 0)].mean())
    # young fraction against Lambda* within strata, then the disc fraction it implies
    b, _ = df.logit_terms(young[k], [lam[k]], lab[k])
    pr = 1 / (1 + np.exp(-(np.log(0.2 / 0.8) + b[0] * (lam[k] - np.mean(lam[k])))))
    implied = fy * pr + fo * (1 - pr)
    X = np.column_stack([lam[k], np.ones(k.sum())])
    lo_odds = np.log(implied / (1 - implied))
    slope = float(np.polyfit(lam[k] - lam[k].mean(), lo_odds, 1)[0])
    kk = df.informative(lab, disc, k)
    bl, el = df.logit_terms(disc[kk], [lam[kk]], lab[kk])
    by, ey = df.logit_terms(disc[kk], [lam[kk], young[kk].astype(float)], lab[kk])
    return dict(n=int(k.sum()), disc_frac_young=fy, disc_frac_rest=fo, implied_or_per_lambda=float(np.exp(slope)),
                or_lambda=float(np.exp(bl[0])), or_lambda_with_young=float(np.exp(by[0])),
                or_lambda_with_young_ci95=[float(np.exp(by[0] - 1.96 * ey[0])), float(np.exp(by[0] + 1.96 * ey[0]))])


# ------------------------------------------------------------------ main
def main():
    rng = np.random.default_rng(16)
    o = with_indicators()
    out = {}
    log("\n== test 1: is there a young tail in the outskirts?")
    out["young_tail"] = {}
    for ind in INDICATORS:
        r = young_tail(o, ind, rng)
        out["young_tail"][ind] = r
        if "young_fifth" not in r:
            log(f"   {ind:11s} {r['n']} stars -- too few")
            continue
        Q = r["quantile_shift"]
        log(f"   {ind:11s} {r['n']:4d} stars; odds of being in the youngest fifth per unit Lambda* "
            f"{r['young_fifth']['or_per_lambda']:.2f} [{r['young_fifth']['or_ci95'][0]:.2f}, {r['young_fifth']['or_ci95'][1]:.2f}] "
            f"(p={r['young_fifth']['p_perm']:.3f}); youngest third {r['young_third']['or_per_lambda']:.2f} "
            f"(p={r['young_third']['p_perm']:.3f})")
        log(f"      dense minus sparse half, quantiles {QUANT} in sd: " + " ".join(f"{x:+.2f}" for x in Q["in_sd"])
            + f";  q10 - q50 = {Q['q10_minus_q50'] / Q['indicator_sd']:+.2f} sd "
            f"[{Q['q10_minus_q50_ci95'][0] / Q['indicator_sd']:+.2f}, {Q['q10_minus_q50_ci95'][1] / Q['indicator_sd']:+.2f}]")

    log("\n== test 2: within kinematic groups")
    out["kinematic"] = {}
    global T_SCALE
    for ts in (1.5, 3.0, 5.0):
        T_SCALE = ts
        log(f"-- velocity weight: 1 pc/Myr = {ts:g} pc")
        r = kinematic_groups(o, rng)
        out["kinematic"][f"t{ts:g}"] = r
        for name, x in r["tests"].items():
            log(f"   {name:17s} odds {x['odds_ratio_per_lambda']:.2f} [{x['or_ci95'][0]:.2f}, {x['or_ci95'][1]:.2f}] "
                f"p={x['p_perm']:.3f}  ({x['n']} stars, {x['n_disc']} discs, {x['n_strata']} strata; "
                f"Lambda* sd within strata {x['lambda_sd_within_strata']:.2f})")
        if "across_groups" in r:
            A = r["across_groups"]
            log(f"   across {A['n_groups']} kinematic groups: disc fraction vs median Lambda* Spearman "
                f"{A['spearman_disc_lambda']:+.2f} (p={A['p_disc_lambda']:.2f}); vs median dM (older = higher) "
                f"{A['spearman_disc_age']:+.2f} (p={A['p_disc_age']:.2f})")
    log("\n== does the young tail carry the discs? (youngest fifth by each indicator, test stars)")
    out["tail_link"] = {}
    for ind in ("age_li", "dM", "age_logg"):
        r = tail_link(o, ind)
        out["tail_link"][ind] = r
        log(f"   {ind:9s} {r['n']:4d} stars: disc fraction youngest fifth {r['disc_frac_young']:.3f}, rest {r['disc_frac_rest']:.3f};"
            f" implied odds per unit Lambda* {r['implied_or_per_lambda']:.2f}; Lambda* odds {r['or_lambda']:.2f} -> "
            f"{r['or_lambda_with_young']:.2f} with the young flag")

    log("\n== test 2b: velocity populations within each group")
    out["velocity_populations"] = vp = velocity_populations(o, rng)
    for name, x in vp["tests"].items():
        log(f"   {name:19s} odds {x['odds_ratio_per_lambda']:.2f} [{x['or_ci95'][0]:.2f}, {x['or_ci95'][1]:.2f}] p={x['p_perm']:.3f}"
            f"  ({x['n']} stars, {x['n_disc']} discs, {x['n_strata']} strata)")
    out["n_perm_young"] = N_PERM // 4
    (DATA / "results_disc_generations.json").write_text(json.dumps(out, indent=2))
    log(f"\nwrote {DATA / 'results_disc_generations.json'}")


if __name__ == "__main__":
    main()
