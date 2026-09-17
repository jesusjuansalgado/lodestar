"""
INDICATE (Buckner et al. 2019, A&A 622, A184) -- vectorised re-implementation.

Faithful to the reference code at github.com/abuckner89/INDICATE:
  * control field = evenly spaced square lattice, spacing = (V/Ntot)^(1/D),
    spanning the data bounding box expanded by 50% on every side  -> CDB,
    i.e. 4x the area in 2D ("extended control distribution" of Appendix B).
  * rbar = mean over data points of the distance to the Nth nearest CONTROL point
  * I_j  = (# data points with d <= rbar, excluding self) / N
"""
import numpy as np
from scipy.spatial import cKDTree


def control_field(bounds, ntot, expand=0.5):
    """bounds: array (D,2) of (min,max). Returns (M,D) lattice, spacing."""
    bounds = np.asarray(bounds, float)
    span = bounds[:, 1] - bounds[:, 0]
    volume = np.prod(span)
    spacing = (volume / ntot) ** (1.0 / len(span))
    axes = []
    for (lo, hi), L in zip(bounds, span):
        start = (lo - expand * L) + 0.5 * spacing
        stop = (hi + expand * L) - 0.5 * spacing
        n = int(np.floor((stop - start) / spacing)) + 1
        axes.append(start + spacing * np.arange(max(n, 1)))
    grid = np.meshgrid(*axes, indexing="ij")
    return np.column_stack([g.ravel() for g in grid]), spacing


def indicate(data, N=5, bounds=None, control=None, return_rbar=False):
    """data: (S,D). Returns index I_{j,N} per point."""
    data = np.asarray(data, float)
    S = len(data)
    if control is None:
        if bounds is None:
            bounds = np.column_stack([data.min(0), data.max(0)])
        control, _ = control_field(bounds, S)
    ctree = cKDTree(control)
    dN, _ = ctree.query(data, k=N)
    rbar = float(np.mean(dN[:, N - 1]))
    dtree = cKDTree(data)
    counts = dtree.query_ball_point(data, r=rbar, return_length=True)
    I = (counts - 1) / float(N)          # exclude self
    return (I, rbar) if return_rbar else I


def random_threshold(S, bounds, N=5, nreal=100, nsigma=3.0, seed=0, control=None):
    """Significance threshold  I_sig = <I_random> + nsigma*sigma  (Sect. 3.1)."""
    rng = np.random.default_rng(seed)
    bounds = np.asarray(bounds, float)
    if control is None:
        control, _ = control_field(bounds, S)
    means, allI = [], []
    for _ in range(nreal):
        pts = rng.uniform(bounds[:, 0], bounds[:, 1], size=(S, bounds.shape[0]))
        allI.append(indicate(pts, N=N, control=control))
    allI = np.concatenate(allI)
    return allI.mean() + nsigma * allI.std(), allI
