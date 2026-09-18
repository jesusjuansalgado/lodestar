"""
The Carina NW/SE comparison as a statistical inference (referee report 1,
major concern 6).

The question, stated as a null hypothesis:

    H0: at fixed local surface density, the probability that a star is
        called clustered does not depend on whether it lies in the NW or the
        SE region.

Section 6 of the paper answered it with a weighted mean of the NW-SE
difference within four equal-count bins of log density.  Here:

  1. the same matched gap with a spatial block bootstrap CI, and its
     sensitivity to the number of bins (3-8), equal-count against
     equal-width bins, and the k of the density estimator (5, 10, 20);
  2. a logistic regression
         logit P(flag) = b0 + f(log rho) + b_R SE + b_I SE x log rho,
     f a cubic in log rho, with the average marginal effect of region at
     each star's own density (the continuous version of the matched gap),
     its block-bootstrap CI, and the likelihood-ratio test of b_R = b_I = 0;
  3. a stratified permutation test: region labels shuffled within density
     strata, which keeps the density distribution of each region fixed.

Stars in one cluster are not independent draws, so every interval comes
from resampling 2 x 2 pc blocks of the field, not stars.

    python scripts/carina_inference.py
"""
import json
import time
import warnings

import numpy as np
from astropy.table import Table
from scipy.stats import chi2

from lodestar import lodestar
from lodestar.carina import I_SIG, local_surface_density, nw_se_masks
from lodestar.paths import DATA, data

warnings.filterwarnings("ignore")
K = (4, 8, 16, 32)
KBGS = (400, 600, 800, 1200, 1600, 2400)
BLOCK_PC = 2.0
OUT = {}


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------ matched gap
def matched_gap(flag, nw, se, lg, nbin=4, scheme="count", min_n=20):
    sel = nw | se
    if scheme == "count":
        edges = np.percentile(lg[sel], np.linspace(0, 100, nbin + 1))
    else:
        edges = np.linspace(lg[sel].min(), lg[sel].max(), nbin + 1)
    gaps, wts = [], []
    for i in range(nbin):
        m = (lg >= edges[i]) & (lg <= edges[i + 1])
        a, c = m & nw, m & se
        if a.sum() < min_n or c.sum() < min_n:
            continue
        gaps.append(flag[a].mean() - flag[c].mean()); wts.append(min(a.sum(), c.sum()))
    return 100 * float(np.average(gaps, weights=wts)) if gaps else float("nan")


# ------------------------------------------------------------ logistic regression
def design(lg, se, interaction=True):
    z = (lg - 1.0)
    cols = [np.ones_like(z), z, z ** 2, z ** 3, se.astype(float)]
    if interaction:
        cols.append(se * z)
    return np.column_stack(cols)


def logit_fit(X, y, ridge=1e-6, iters=50):
    """IRLS for a logistic regression; returns coefficients and log-likelihood."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = np.clip(X @ b, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + ridge * np.eye(len(b))
        step = np.linalg.solve(H, X.T @ (y - p) - ridge * b)
        b = b + step
        if np.max(np.abs(step)) < 1e-10:
            break
    eta = np.clip(X @ b, -30, 30)
    ll = float(np.sum(y * eta - np.log1p(np.exp(eta))))
    return b, ll


def ame(flag, nw, se, lg):
    """Average marginal effect of region, in points, over NW+SE stars."""
    sel = nw | se
    y, l, s = flag[sel].astype(float), lg[sel], se[sel]
    b, _ = logit_fit(design(l, s), y)
    p_nw = 1 / (1 + np.exp(-(design(l, np.zeros_like(s)) @ b)))
    p_se = 1 / (1 + np.exp(-(design(l, np.ones_like(s)) @ b)))
    return 100 * float(np.mean(p_nw - p_se)), b


def lr_test(flag, nw, se, lg):
    sel = nw | se
    y, l, s = flag[sel].astype(float), lg[sel], se[sel]
    _, ll1 = logit_fit(design(l, s), y)
    X0 = design(l, s)[:, :4]
    _, ll0 = logit_fit(X0, y)
    stat = 2 * (ll1 - ll0)
    return float(stat), float(chi2.sf(stat, 2))


# ------------------------------------------------------------ resampling
def blocks(xy):
    key = np.floor(xy[:, 0] / BLOCK_PC).astype(int) * 10_000 + np.floor(xy[:, 1] / BLOCK_PC).astype(int)
    _, blk = np.unique(key, return_inverse=True)
    return blk


def block_bootstrap(stat, n_blocks_idx, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    nb = len(n_blocks_idx)
    out = []
    for _ in range(B):
        pick = np.concatenate([n_blocks_idx[j] for j in rng.integers(0, nb, nb)])
        v = stat(pick)
        if np.isfinite(v):
            out.append(v)
    return np.array(out)


def stratified_permutation(flag, nw, se, lg, P=2000, nstrata=10, seed=0):
    """p-value of the regression AME under shuffling region labels within density strata."""
    rng = np.random.default_rng(seed)
    sel = np.flatnonzero(nw | se)
    edges = np.percentile(lg[sel], np.linspace(0, 100, nstrata + 1))
    stratum = np.clip(np.searchsorted(edges, lg[sel], side="right") - 1, 0, nstrata - 1)
    obs, _ = ame(flag, nw, se, lg)
    null = []
    se_sel = se[sel].copy()
    for _ in range(P):
        perm = se_sel.copy()
        for s in range(nstrata):
            m = np.flatnonzero(stratum == s)
            perm[m] = rng.permutation(perm[m])
        se_p = np.zeros_like(se); nw_p = np.zeros_like(nw)
        se_p[sel] = perm; nw_p[sel] = ~perm
        null.append(ame(flag, nw_p, se_p, lg)[0])
    null = np.array(null)
    return float((np.sum(np.abs(null) >= abs(obs)) + 1) / (P + 1)), float(null.std())


def analyse(name, flag, nw, se, xy, dens10, blk_idx, seed):
    lg = np.log10(dens10)
    raw = 100 * float(flag[nw].mean() - flag[se].mean())
    mg = matched_gap(flag, nw, se, lg)
    a, b = ame(flag, nw, se, lg)
    lr, p_lr = lr_test(flag, nw, se, lg)

    def boot_stat(kind):
        def f(pick):
            fl, n_, s_, l_ = flag[pick], nw[pick], se[pick], lg[pick]
            if kind == "raw":
                return 100 * (fl[n_].mean() - fl[s_].mean()) if n_.any() and s_.any() else np.nan
            if kind == "matched":
                return matched_gap(fl, n_, s_, l_)
            return ame(fl, n_, s_, l_)[0]
        return f
    ci = {k: [float(v) for v in np.percentile(block_bootstrap(boot_stat(k), blk_idx, seed=seed), [2.5, 97.5])]
          for k in ("raw", "matched", "ame")}
    p_perm, perm_sd = stratified_permutation(flag, nw, se, lg, seed=seed)
    # sensitivity of the matched gap to its construction
    sens = {}
    for kd, dd in (("k=5", "d5"), ("k=10", "d10"), ("k=20", "d20")):
        lgk = np.log10(DENS[dd])
        for scheme in ("count", "width"):
            for nb in (3, 4, 5, 6, 8):
                sens[f"{kd} {scheme} {nb}"] = matched_gap(flag, nw, se, lgk, nb, scheme)
    vals = np.array([v for v in sens.values() if np.isfinite(v)])
    res = dict(raw=raw, raw_ci95=ci["raw"], matched=mg, matched_ci95=ci["matched"],
               ame=a, ame_ci95=ci["ame"], coef=[float(v) for v in b],
               lr_stat=lr, p_lr=p_lr, p_perm=p_perm, perm_sd=perm_sd,
               sensitivity=sens, sens_min=float(vals.min()), sens_max=float(vals.max()))
    log(f"  {name:22s} raw {raw:+6.1f} [{ci['raw'][0]:+6.1f},{ci['raw'][1]:+6.1f}]"
        f"   matched {mg:+6.1f} [{ci['matched'][0]:+6.1f},{ci['matched'][1]:+6.1f}]"
        f"   AME {a:+6.1f} [{ci['ame'][0]:+6.1f},{ci['ame'][1]:+6.1f}]"
        f"   LR p={p_lr:.2g}  perm p={p_perm:.3f}   matched over 30 constructions"
        f" {res['sens_min']:+.1f}..{res['sens_max']:+.1f}")
    return res


def main():
    global DENS
    t0 = time.time()
    t = Table.read(data("kuhn_carina_Ipos.ecsv"))
    ra = np.asarray(t["RAJ2000"], float); de = np.asarray(t["DEJ2000"], float)
    xy = np.column_stack([t["x_pc"], t["y_pc"]]).astype(float)
    nw, se = nw_se_masks(ra, de)
    DENS = {f"d{k}": local_surface_density(xy, k=k) for k in (5, 10, 20)}
    blk = blocks(xy)
    blk_idx = [np.flatnonzero(blk == i) for i in range(blk.max() + 1)]
    log(f"CARINA: {nw.sum()} NW, {se.sum()} SE stars; {len(blk_idx)} blocks of {BLOCK_PC:.0f} pc")
    flags = {"INDICATE (published)": np.asarray(t["I_pos"], float) > I_SIG}
    for kb in KBGS:
        flags[f"LODESTAR k_bg={kb}"] = lodestar(xy, k=K, k_bg=kb).any_detected
    OUT["methods"] = {n: analyse(n, f, nw, se, xy, DENS["d10"], blk_idx, seed=i)
                      for i, (n, f) in enumerate(flags.items())}
    OUT["n_nw"], OUT["n_se"], OUT["n_blocks"] = int(nw.sum()), int(se.sum()), len(blk_idx)
    OUT["block_pc"] = BLOCK_PC
    out = DATA / "results_carina_inference.json"
    out.write_text(json.dumps(OUT, indent=1))
    log(f"wrote {out} ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
