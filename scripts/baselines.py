"""
The methods LODESTAR is compared against, implemented once so the comparison
and the validation scripts use identical code.

Per-object methods (return a boolean flag per star):
  naive_adaptive   k-NN surface density over the median of the star's own
                   k_bg neighbours, fixed ratio threshold -- the obvious
                   do-it-yourself version of Lambda (Casertano & Hut 1985;
                   the nearest-neighbour method of Schmeja 2011)
  grid_background  k-NN density against sigma-clipped statistics in a fixed
                   g x g grid of cells, flag rho > mean + 5 sigma. g = 4 is the
                   background scheme of CANDiSC's nearest-neighbour component
                   (Obasi et al. 2026), reimplemented from the paper's
                   description because the code is not public; g = 1 is the
                   same thing with one global background.
  s2d2             S2D2 (Gonzalez et al. 2021), using S2D2's own statistical
                   functions from its repository (set S2D2_PATH); only the
                   O(N^3) pure-Python MST and the dense distance matrix are
                   replaced, so it runs above N ~ 1000. scripts/validate_s2d2.py
                   checks this reproduces S2D2's own class exactly.
  hdbscan          scikit-learn HDBSCAN; a star is flagged if it is in any
                   cluster. No significance test, by design.

Region-level statistics:
  q_parameter      Cartwright & Whitworth (2004) Q, in S2D2's convention
  lambda_msr       Allison et al. (2009) mass segregation ratio
  sigma_ldr        Maschberger & Clarke (2011) local density ratio
"""
import os
import sys
from itertools import combinations

import numpy as np
from scipy import stats
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist

from lodestar import ball_volume


# ----------------------------------------------------------------- densities
def knn_density(X, k=10):
    """k-NN density estimate k / (V_D r_k^D) per object, self excluded."""
    X = np.asarray(X, float)
    d, _ = cKDTree(X).query(X, k=k + 1)
    D = X.shape[1]
    return k / (ball_volume(D) * d[:, k] ** D)


def naive_adaptive(X, k=10, k_bg=400, ratio=2.0):
    """Density over the median density of the object's own k_bg neighbours.

    Same local reference idea as LODESTAR, but with no calibrated null: the
    threshold is a fixed ratio and there is no multiplicity control.
    Returns (flag, log2 ratio).
    """
    X = np.asarray(X, float)
    rho = knn_density(X, k)
    _, idx = cKDTree(X).query(X, k=min(k_bg + 1, len(X)))
    ref = np.median(rho[idx[:, 1:]], axis=1)
    lr = np.log2(rho / ref)
    return lr > np.log2(ratio), lr


def grid_background(X, k=10, g=4, nsig=5.0, clip=3.0, min_cell=20):
    """CANDiSC-style: sigma-clipped background per fixed grid cell."""
    from astropy.stats import sigma_clipped_stats
    X = np.asarray(X, float)
    rho = knn_density(X, k)
    lo, hi = X.min(0), X.max(0)
    cell = np.clip(((X - lo) / (hi - lo) * g).astype(int), 0, g - 1)
    key = np.ravel_multi_index(cell.T, (g,) * X.shape[1])
    flag = np.zeros(len(X), bool)
    for c in np.unique(key):
        m = key == c
        if m.sum() < min_cell:
            continue
        mean, _, std = sigma_clipped_stats(rho[m], sigma=clip)
        flag[m] = rho[m] > mean + nsig * std
    return flag


# ----------------------------------------------------------------- MST and Q
def _mst_edges(X):
    """Edge lengths of the Euclidean minimum spanning tree.

    Exact: the Euclidean MST is a subgraph of the Delaunay triangulation.
    Falls back to the dense distance matrix for small N.
    """
    X = np.asarray(X, float)
    n, D = X.shape
    if n < 2:
        return np.zeros(0)
    if n <= 1500 or n <= D + 1:
        M = cdist(X, X) + 1e-12                     # keep zero-length edges
        np.fill_diagonal(M, 0.0)
        T = minimum_spanning_tree(M)
        return T.data - 1e-12
    tri = Delaunay(X)
    e = np.vstack([np.sort(tri.simplices[:, [a, b]], axis=1)
                   for a, b in combinations(range(D + 1), 2)])
    e = np.unique(e, axis=0)
    w = np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1) + 1e-12
    T = minimum_spanning_tree(coo_matrix((w, (e[:, 0], e[:, 1])), shape=(n, n)))
    assert T.nnz == n - 1, "Delaunay graph was not connected"
    return T.data - 1e-12


def mst_length(X):
    return float(_mst_edges(X).sum())


def mean_separation(X, chunk=500):
    """Exact mean pairwise distance over i != j, in chunks."""
    X = np.asarray(X, float)
    n = len(X)
    tot = 0.0
    for i in range(0, n, chunk):
        tot += cdist(X[i:i + chunk], X).sum()
    return tot / (n * (n - 1))


def q_parameter(X):
    """Cartwright & Whitworth Q = m_bar / s_bar, in S2D2's convention.

    S2D2 takes np.nanmean over the full distance matrix, zero diagonal
    included, i.e. the mean separation times (N-1)/N; matched here so the
    values agree with S2D2 exactly.
    """
    X = np.asarray(X, float)
    n = len(X)
    mbar = _mst_edges(X).mean() / (np.sqrt(n) / (n - 1))
    s = mean_separation(X) * (n - 1) / n
    sbar = s / np.sqrt(1 / np.pi)
    return float(mbar / sbar)


# ----------------------------------------------------------------- S2D2
def _s2d2_aux():
    path = os.environ.get("S2D2_PATH")
    if not path:
        raise RuntimeError("set S2D2_PATH to a clone of github.com/martaGG/S2D2")
    if path not in sys.path:
        sys.path.insert(0, path)
    import auxFuncts                                   # S2D2's own module
    return auxFuncts


def s2d2(X, signif=99.85, qlim=0.7, force=False, q=None):
    """S2D2 in automatic mode, with S2D2's own statistics.

    Reproduces SFRegion2D/3D.calculateRho, calculateEps, calculateNmin and
    detectStructs. In 2D S2D2's main.py refuses to run when Q >= qlim
    ("cannot guarantee that the region is structured"); that gate is honoured
    unless force=True. S2D2 applies no gate in 3D, and neither does this.
    """
    from sklearn.cluster import DBSCAN
    aux = _s2d2_aux()
    X = np.asarray(X, float)
    n, D = X.shape
    out = dict(ran=False, q=None, eps=None, nmin=None, rho=None,
               labels=np.full(n, -1), note="")
    if D == 2:
        out["q"] = q_parameter(X) if q is None else q
        if out["q"] >= qlim and not force:
            out["note"] = f"declined: Q = {out['q']:.3f} >= {qlim}"
            return out
    d, _ = cKDTree(X).query(X, k=7)
    nn1, nn6 = d[:, 1], d[:, 6]
    dmean = np.mean(nn6)
    rho = (1.151082 * 5 / (np.pi * dmean ** 2) if D == 2
           else 3 * 5.673173 / (4 * np.pi * dmean ** 3))
    std, bw = aux.calcSilvermanFactor(nn1)
    rads = np.linspace(nn1.min(), nn1.max(), 5000)
    dens_samp = stats.gaussian_kde(nn1, bw_method=bw / std)
    dens_theo = aux.densNNDim(1, D, rho, rads)
    with np.errstate(divide="ignore", invalid="ignore"):
        opcf = dens_samp(rads) / dens_theo
        dsl = np.diff(np.sign(np.log(opcf)))
    idx = np.where(dsl < 0)[0]
    if len(idx) == 0:
        out["note"] = "no OPCF crossing: S2D2 cannot set eps"
        return out
    eps = 0.5 * (rads[idx[0]] + rads[idx[0] + 1])
    pval, k, integ = 1 - signif / 100.0, 0, 1000.0
    while (integ - pval) > 1e-5:
        k += 1
        integ = aux.integraDensNN(k, D, rho, 0, eps)
    nmin = k + 1
    labels = DBSCAN(eps=eps, min_samples=nmin).fit(X).labels_
    out.update(ran=True, eps=float(eps), nmin=int(nmin), rho=float(rho),
               labels=labels, note="forced past the Q gate" if (D == 2 and force
                                                               and out["q"] >= qlim) else "")
    return out


# ----------------------------------------------------------------- HDBSCAN
def hdbscan_flags(X, min_cluster_size=10, min_samples=10):
    from sklearn.cluster import HDBSCAN
    lab = HDBSCAN(min_cluster_size=min_cluster_size,
                  min_samples=min_samples).fit(np.asarray(X, float)).labels_
    return lab >= 0, lab


# ----------------------------------------------------------------- mass segregation
def lambda_msr(X, massive, ndraw=500, seed=0):
    """Allison et al. (2009): <l_random> / l_massive, with 1/6 and 5/6 bounds.

    p is the fraction of random trees as short as the massive one.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float)
    nm = int(massive.sum())
    lm = mst_length(X[massive])
    lr = np.array([mst_length(X[rng.choice(len(X), nm, replace=False)])
                   for _ in range(ndraw)])
    return dict(n=nm, lam=float(lr.mean() / lm),
                lo=float(np.percentile(lr, 100 / 6) / lm),
                hi=float(np.percentile(lr, 500 / 6) / lm),
                p=float(np.mean(lr <= lm)))


def sigma_ldr(dens, massive, region):
    """Maschberger & Clarke (2011): median Sigma of massive / median of all."""
    a, b = dens[massive & region], dens[region]
    ks = stats.ks_2samp(a, dens[~massive & region])
    return dict(n=int(len(a)), ldr=float(np.median(a) / np.median(b)),
                p=float(ks.pvalue))


# ----------------------------------------------------------------- scoring
def score(flag, truth):
    tp = int((flag & truth).sum()); fp = int((flag & ~truth).sum())
    c = tp / max(truth.sum(), 1); p = tp / max(tp + fp, 1)
    return dict(completeness=c, purity=p,
                f1=2 * c * p / max(c + p, 1e-12), flagged=int(flag.sum()))
