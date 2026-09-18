"""
LODESTAR -- LOcal Density Excess STatistic with Astrometric Resampling
======================================================================

A local indicator of spatial association, in the spirit of INDICATE
(Buckner et al. 2019, A&A 622, A184) but rebuilt to remove five defects:

  (1) HIDDEN FREE PARAMETER.  INDICATE's index is the ratio of a local count
      to the count expected in a uniform lattice whose spacing is set by A/S,
      where A is the area the *user* draws around the data.  The published
      Carina values cannot be reproduced without knowing A (it is not in the
      paper; it is 0.38 deg^2), and enlarging the drawn field multiplies every
      index value.  LODESTAR's contrast is a property of the data.

  (2) HOMOGENEOUS NULL.  One density for the whole field, so a large-scale
      gradient or a survey hole reads as clustering.  LODESTAR compares each
      object to the LOCAL background, and so measures substructure relative to
      the large-scale envelope.

  (3) QUANTISED INDEX, NO ERRORS.  I = N_r/N is a multiple of 1/N and carries
      no uncertainty -- fatal in 3D, where the parallax error is large and
      radially anisotropic.  LODESTAR is continuous and resamples the full
      per-object astrometric covariance.

  (4) GLOBAL THRESHOLD, NO MULTIPLICITY CONTROL.  One "3 sigma above random"
      cut applied to 10^3-10^4 objects.  LODESTAR gives each object a p-value
      and controls the false discovery rate across the catalogue.

  (5) ONE FIXED SCALE.  r_bar is a single global length.  LODESTAR runs on a
      ladder of scales and reports, per object, the scale at which its
      overdensity is most significant.

The statistic
-------------
For object j, with r_k(j) the distance to its k-th nearest neighbour and
lambda_0(x_j) the background intensity at its position,

    u_j(k)      = lambda_0(x_j) * V_D * r_k(j)^D
    Lambda_j(k) = log2( k / u_j(k) )            [log2 local density contrast]

Under a Poisson null of KNOWN intensity lambda_0 the enclosed volume
V_D r_k^D is Gamma(k, 1/lambda_0) distributed (Slivnyak/Palm), so u ~ Gamma(k,1)
and p = P(Gamma(k,1) <= u) would be an exact one-sided p-value for
overdensity.  lambda_0 is not known; it is estimated from the object's own
neighbourhood, so p is exact only conditionally on that estimate, and the
calibration of the complete procedure is measured on simulated nulls
(scripts/null_calibration.py).
Lambda = 0 means "as dense as the local background", Lambda = 3 means eight
times denser.

lambda_0 is taken from the q_ref quantile of the k-NN radii of the object's
k_bg nearest neighbours (see _local_reference); with a survey window the
neighbours whose own ball crosses the boundary are left out (see window.py).
"""
from __future__ import annotations

import os
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import gammainc, gamma as _gamma_fn
from scipy.stats import gamma as _gamma_dist
from dataclasses import dataclass, field


# ----------------------------------------------------------------- helpers
def _gamma_median(k):
    """Median of the Gamma(k, 1) distribution."""
    return _gamma_dist.ppf(0.5, np.asarray(k, float))


def ball_volume(D: int) -> float:
    """Volume of the unit ball in D dimensions."""
    return np.pi ** (D / 2.0) / _gamma_fn(D / 2.0 + 1.0)


def benjamini_hochberg(p: np.ndarray, q: float = 0.01) -> np.ndarray:
    """Boolean mask of discoveries at false-discovery-rate q."""
    p = np.asarray(p, float)
    n = p.size
    order = np.argsort(p)
    passed = p[order] <= q * np.arange(1, n + 1) / n
    out = np.zeros(n, bool)
    if passed.any():
        out[order[: np.max(np.flatnonzero(passed)) + 1]] = True
    return out


COMBINE_RULES = ("bonferroni", "or")


def decide(p, q=0.01, combine="bonferroni"):
    """One detection decision per object from its (n, n_k) per-scale p-values.

    "bonferroni" (default)  p_obj = min(1, n_k * min_k p), then one BH over the
                            objects.  Valid under any dependence between the
                            scales, so the per-object FDR is controlled at q.
    "or"                    BH separately at each scale, detected if any scale
                            is.  The rule used up to v0.1; it does not correct
                            for the n_k looks per object, and on Poisson nulls
                            it returned discoveries in ~5% of fields against a
                            nominal 1% (scripts/scale_combination.py).

    Returns (detected, p_obj).  For "or", p_obj is the uncorrected min_k p.
    """
    p = np.asarray(p, float)
    if p.ndim == 1:
        p = p[:, None]
    nk = p.shape[1]
    if combine == "bonferroni":
        p_obj = np.minimum(1.0, nk * p.min(axis=1))
        return benjamini_hochberg(p_obj, q), p_obj
    if combine == "or":
        det = np.column_stack([benjamini_hochberg(p[:, i], q) for i in range(nk)])
        return det.any(axis=1), p.min(axis=1)
    raise ValueError(f"combine must be one of {COMBINE_RULES}, got {combine!r}")


def _contrast(X, ks, k_bg, VD, D):
    """Lambda, u, lambda_0, r_bg, r_k for one point set."""
    tree = cKDTree(X)
    kk = int(max(ks.max(), k_bg))
    d, _ = tree.query(X, k=kk + 1)                 # col 0 is the point itself
    lam0 = (k_bg - 1) / (VD * d[:, k_bg] ** D)     # unbiased for a Poisson lambda
    r_sel = d[:, ks]
    u = lam0[:, None] * VD * r_sel ** D
    return np.log2(ks[None, :] / np.maximum(u, 1e-300)), u, lam0, d[:, k_bg], r_sel


# ------------------------------------------------ local reference estimate
def _local_reference(r_k, idx_bg, qref=0.75):
    """
    Median k-NN radius over each object's own background neighbourhood.

    This is what makes the statistic self-calibrating.  The reference level for
    object j is built from the SAME estimator applied to the objects around it,
    so survey edges, holes, gradients and the shape of the footprint affect the
    object and its reference identically and cancel.  Estimating an absolute
    intensity instead leaves a large edge bias -- a k-NN density estimate runs
    ~45% low within one background radius of a boundary, which in 3D is most of
    a catalogue -- and that bias is read out as clustering.

    A quantile (not the mean) is used so that a genuine cluster has to fill more
    than a fraction `qref` of an object's background neighbourhood before it
    starts to raise its own reference level.  qref=0.5 (the median) tolerates
    structures filling up to half the neighbourhood; raising it to 0.75 buys
    robustness against richer structures at the cost of a noisier reference.
    """
    return np.quantile(r_k[idx_bg], qref, axis=1)


def _quantile_linear(a, q):
    """np.quantile(a, q, axis=-1) with method 'linear', via one np.partition.

    Reproduces numpy's own virtual index and _lerp formula, so the result is
    bit-identical to np.quantile, without its generic overhead.
    """
    n = a.shape[-1]
    vi = (n - 1) * q                         # numpy's 'linear' get_virtual_index, verbatim
    lo = int(np.floor(vi))
    t = vi - lo
    hi = min(lo + 1, n - 1)
    part = np.partition(a, [lo, hi], axis=-1)
    x, y = part[..., lo], part[..., hi]
    d = y - x
    return y - d * (1 - t) if t >= 0.5 else x + d * t


def _quantile_linear_masked(v, ok, q, min_valid):
    """Row-wise np.quantile(v[row][ok[row]], q) with numpy's 'linear' method.

    Rows with fewer than `min_valid` usable entries fall back to the unmasked
    quantile.  When every entry is usable the arithmetic is the same as
    _quantile_linear's, so the result is bit-identical to it.
    """
    m = ok.sum(axis=1)
    vv = np.where(ok, v, np.inf)
    vv.sort(axis=1)
    vi = (np.maximum(m, 1) - 1) * q
    lo = np.floor(vi).astype(int)
    t = vi - lo
    hi = np.minimum(lo + 1, np.maximum(m, 1) - 1)
    rows = np.arange(len(v))
    x, y = vv[rows, lo], vv[rows, hi]
    d = y - x
    out = np.where(t >= 0.5, y - d * (1 - t), x + d * t)
    bad = m < min_valid
    if bad.any():
        out[bad] = _quantile_linear(v[bad], q)
    return out


def _reference(tree, X, r_k, k_bg, qref, chunk=128, workers=None, border=None,
               min_valid=50):
    """The local reference for every object: what _local_reference computes,
    in row chunks on a thread pool.

    Memory is O(workers * chunk * k_bg) instead of O(n * k_bg), so the sample
    size is no longer bounded by RAM; each scale is gathered into contiguous
    rows and the quantile taken with one partition. scipy's query and numpy's
    partition and fancy indexing release the GIL, so the chunks run in
    parallel. Every row is computed independently from the same neighbours
    with the same arithmetic, so the result does not depend on chunk or
    workers and is bit-identical to the unchunked computation.

    With `border` (each object's distance to the survey window's boundary) the
    quantile is taken only over neighbours whose own k-NN ball lies inside the
    window, falling back to all neighbours for an object with fewer than
    `min_valid` of them; `valid` records the usable fraction per object and
    scale.

    Returns (r_ref of shape (n, n_k), r_bg = distance to the k_bg-th
    neighbour, valid = usable fraction of the neighbours, or None).
    """
    n = len(X)
    workers = os.cpu_count() if workers is None else max(1, int(workers))
    r_kT = np.ascontiguousarray(r_k.T)       # (n_k, n)
    r_ref = np.empty_like(r_k)
    r_bg = np.empty(n)
    valid = None if border is None else np.empty_like(r_k)

    def one(start):
        end = min(start + chunk, n)
        d, idx = tree.query(X[start:end], k=k_bg + 1, workers=1)
        r_bg[start:end] = d[:, k_bg]
        idx = idx[:, 1:]                     # drop the object itself
        if border is not None:
            b_nb = border[idx]
        for i in range(r_kT.shape[0]):
            v = r_kT[i][idx]
            if border is None:
                r_ref[start:end, i] = _quantile_linear(v, qref)
            else:
                ok = b_nb >= v               # the neighbour's own ball is inside
                r_ref[start:end, i] = _quantile_linear_masked(v, ok, qref, min_valid)
                valid[start:end, i] = ok.mean(axis=1)

    starts = range(0, n, chunk)
    if workers == 1:
        for start in starts:
            one(start)
    else:
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, starts))
    return r_ref, r_bg, valid


# --------------------------------------------------------------- the tool
@dataclass
class LodestarResult:
    k: np.ndarray                 # scale ladder
    Lambda: np.ndarray            # (n, nk) log2 density contrast vs local background
    p: np.ndarray                 # (n, nk) p-values
    r_k: np.ndarray               # (n, nk) k-NN radii
    r_ref: np.ndarray             # (n, nk) local reference radii
    detected: np.ndarray          # (n, nk) BH-FDR discoveries, per scale separately
    k_star: np.ndarray            # (n,) scale of maximum significance (see note)
    Lambda_star: np.ndarray       # (n,) contrast at that scale
    r_star: np.ndarray            # (n,) radius at that scale
    object_detected: np.ndarray = None   # (n,) the per-object decision
    p_object: np.ndarray = None          # (n,) the p-value that decision used
    q: float = 0.01
    meta: dict = field(default_factory=dict)

    @property
    def saturated(self):
        """Fraction of objects whose most significant scale is the largest one
        offered.  If it is not small the ladder is truncated: the structures are
        bigger than anything tested, and the detection count and r_star are LOWER
        LIMITS.  Extending the ladder is NOT the remedy -- k>32 is not calibrated
        -- so a saturated result must be reported as a lower limit."""
        return float((self.k_star == self.k.max()).mean())

    @property
    def any_detected(self):
        """The per-object detection, under the rule in meta['combine'].

        Kept under this name for compatibility: with combine="or" it is exactly
        the old OR over the per-scale BH tests.
        """
        return self.object_detected

    def summary(self) -> str:
        out = [f"LODESTAR  n={self.r_k.shape[0]}  D={self.meta.get('D')}  "
               f"k_bg={self.meta.get('k_bg')}  q={self.q}"]
        for i, k in enumerate(self.k):
            out.append(f"   k={k:3d}  detected {self.detected[:, i].sum():6d} "
                       f"({100*self.detected[:, i].mean():5.1f}%)   "
                       f"median Lambda {np.median(self.Lambda[:, i]):+6.2f}   "
                       f"max {self.Lambda[:, i].max():+6.2f}")
        out.append(f"   objects detected ({self.meta.get('combine')}): "
                   f"{self.any_detected.sum()} ({100*self.any_detected.mean():.1f}%)")
        if self.saturated > 0.15:
            out.append(f"   ** {100*self.saturated:.0f}% of objects prefer the largest k "
                       f"({self.k.max()}): the ladder is TRUNCATED -- report the counts "
                       f"and r_star as lower limits (extending it is not the remedy) **")
        return "\n".join(out)


def lodestar(X, k=(4, 8, 16, 32), k_bg=400, q=0.01, qref=0.75,
             combine="bonferroni", *, window=None, min_valid=50,
             workers=None, chunk=128) -> LodestarResult:
    """
    Run LODESTAR on positions X of shape (n, D).

    k      ladder of neighbour orders -- the scales probed
    k_bg   background scale: structure enclosing fewer than ~k_bg objects is
           what is being looked for; anything smoother is the reference level.
           Keep k_bg >~ 8*max(k).
    q      false-discovery rate for the per-object detections
    combine  how the scales become one decision per object: "bonferroni"
           (default; controls the per-object FDR across the ladder) or "or"
           (the v0.1 rule, kept for comparison) -- see decide()
    window  optional survey window (see lodestar.window): anything with a
           distance(X) method giving each object's distance to the boundary.
           The reference is then built only from neighbours whose own k-NN
           ball lies inside the window (border correction), which removes the
           edge bias of bounded samples; objects with fewer than `min_valid`
           such neighbours keep the uncorrected reference.  Without a window
           the result is identical to earlier versions.
    workers, chunk  threads and rows per chunk for the reference computation;
           they change speed and memory, never the result (default: all cores,
           128 rows)
    qref   quantile of the background neighbourhood used as the reference level.
           0.5 (the median) is the only value calibrated across the full ladder.
           0.75 resists a rich structure raising its own reference, but its tail
           is badly miscalibrated beyond k~32 -- see README. k_bg must also
           comfortably exceed the membership of the richest structure to be
           detected, or a cluster becomes its own background; those two demands
           can be incompatible in a catalogue dominated by one rich group.
    """
    X = np.asarray(X, float)
    n, D = X.shape
    ks = np.atleast_1d(np.asarray(k, int))
    k_bg = int(min(k_bg, n - 1))
    if ks.max() * 4 > k_bg:
        warnings.warn(f"k_bg={k_bg} is close to max(k)={ks.max()}: the background "
                      f"then absorbs the structure being tested (raise k_bg above the richest structure).")
    if ks.max() > 32:
        warnings.warn(f"max(k)={ks.max()} is outside the validated range. On matched 3D "
                      f"Poisson fields (n~13000, 5 realisations) k<=32 gives 0 false "
                      f"discoveries at q=0.01; k<=48 gives 1.4, k<=64 gives 4.0, and "
                      f"k<=128 gives 11 (qref=0.5) to 93 (qref=0.75). Extending the "
                      f"ladder to chase a truncated k* makes things worse, not better.")

    tree = cKDTree(X)
    # only the ladder columns are needed, not the whole (n, k_bg) distance block
    r_k = tree.query(X, k=[int(v) + 1 for v in ks], workers=-1)[0]      # (n, nk)
    border = None if window is None else np.asarray(window.distance(X), float)
    r_ref, r_bg_col, valid = _reference(tree, X, r_k, k_bg, qref, chunk=chunk,
                                        workers=workers, border=border,
                                        min_valid=min_valid)

    # under a local Poisson null, lambda*V_D*r_k^D ~ Gamma(k,1); matching the
    # local MEDIAN of that quantity fixes the local intensity with no reference
    # to any bounding box, lattice or survey mask
    M_k = _gamma_dist.ppf(qref, ks.astype(float))           # same quantile of Gamma(k,1)
    u = M_k[None, :] * (r_k / np.maximum(r_ref, 1e-300)) ** D
    Lam = np.log2(ks[None, :] / np.maximum(u, 1e-300))
    p = gammainc(ks[None, :].astype(float), u)

    det = np.column_stack([benjamini_hochberg(p[:, i], q) for i in range(len(ks))])
    obj_det, p_obj = decide(p, q, combine)
    i_star = np.argmin(p, axis=1)
    rows = np.arange(n)
    sat = float((ks[i_star] == ks.max()).mean())
    if sat > 0.15 and len(ks) > 1:
        warnings.warn(f"{100*sat:.0f}% of objects are most significant at the largest "
                      f"k ({ks.max()}): the ladder is truncated, so the detection count "
                      f"and r_star are LOWER LIMITS. Extending the ladder is not the "
                      f"remedy (k>32 costs both calibration and recovery) -- report "
                      f"the lower limit.")
    return LodestarResult(k=ks, Lambda=Lam, p=p, r_k=r_k, r_ref=r_ref,
                          detected=det, k_star=ks[i_star],
                          Lambda_star=Lam[rows, i_star], r_star=r_k[rows, i_star],
                          object_detected=obj_det, p_object=p_obj,
                          q=q, meta=dict(D=D, k_bg=k_bg, n=n, qref=qref,
                                         r_bg=r_bg_col, combine=combine,
                                         window=None if window is None else type(window).__name__,
                                         valid=valid))


# --------------------------------------------- astrometric error resampling
def lodestar_resampled(sampler, n_draws=100, k=(4, 8, 16, 32), k_bg=400,
                       q=0.01, qref=0.75, seed=0, progress=False,
                       combine="bonferroni", *, window=None, workers=None, chunk=128):
    """
    Propagate positional uncertainty.  `sampler(rng)` returns one (n, D)
    realisation of the positions drawn from their posterior.  In 3D with Gaia
    parallaxes that error is strongly anisotropic -- elongated along the line
    of sight -- which is exactly the regime where a statistic that ignores it
    manufactures radial structure.

    Returns posterior summaries of Lambda and the DETECTION STABILITY: the
    fraction of draws in which an object is a discovery at FDR q.
    """
    rng = np.random.default_rng(seed)
    Lam, det = [], []
    for i in range(n_draws):
        res = lodestar(sampler(rng), k=k, k_bg=k_bg, q=q, qref=qref, combine=combine,
                       window=window, workers=workers, chunk=chunk)
        Lam.append(res.Lambda_star)
        det.append(res.any_detected)
        if progress and (i + 1) % 10 == 0:
            print(f"      draw {i+1}/{n_draws}", flush=True)
    Lam = np.asarray(Lam)
    det = np.asarray(det, float)
    return dict(Lambda_med=np.median(Lam, 0),
                Lambda_lo=np.percentile(Lam, 16, axis=0),
                Lambda_hi=np.percentile(Lam, 84, axis=0),
                stability=det.mean(0), n_draws=n_draws)


# ------------------------------------------------------ 3D artefact control
def neighbourhood_shape(X, k=32, observer=None):
    """
    Shape of each object's local neighbourhood and its orientation relative to
    the line of sight.

    Distance errors stretch structure radially.  A real 3D overdensity has no
    reason to line up with the vector to the observer; a parallax artefact
    always does.  `los_alignment` is the absolute cosine between the local
    major axis and the line of sight: ~0.5 for randomly oriented structures in
    3D, -> 1 for artefacts.
    """
    X = np.asarray(X, float)
    n, D = X.shape
    observer = np.zeros(D) if observer is None else np.asarray(observer, float)
    _, idx = cKDTree(X).query(X, k=k + 1)
    nb = X[idx]
    nb = nb - nb.mean(axis=1, keepdims=True)
    C = np.einsum('nki,nkj->nij', nb, nb) / k
    w, v = np.linalg.eigh(C)
    elong = np.sqrt(np.maximum(w[:, -1], 1e-30) / np.maximum(w[:, 0], 1e-30))
    major = v[:, :, -1]
    los = X - observer
    los = los / np.linalg.norm(los, axis=1, keepdims=True)
    align = np.abs(np.einsum('ni,ni->n', major, los))
    return dict(elongation=elong, los_alignment=align, eigenvalues=w, major_axis=major)


def los_alignment_control(X, k=32, n_draws=3, seed=0, observer=None):
    """
    Reference level for `neighbourhood_shape`'s LOS alignment.

    0.5 is NOT the right baseline: the alignment a structureless sample produces
    depends on the shape of the surveyed volume.  A uniform box at 400 pc gives
    0.47, but a uniform shell around the Sun gives 0.27, because volume grows as
    r^2.  The honest reference is the sample's own angular distribution with its
    depth structure destroyed -- distances permuted among the objects.  That
    control keeps the survey envelope and the angular clustering and removes
    only the third dimension, so:

        observed > control  ->  neighbourhoods are MORE radially aligned than a
                                sample with no depth structure at all, i.e. the
                                depths are dominated by distance error
        observed < control  ->  the third dimension carries real information
    """
    X = np.asarray(X, float)
    observer = np.zeros(X.shape[1]) if observer is None else np.asarray(observer, float)
    rel = X - observer
    d = np.linalg.norm(rel, axis=1)
    unit = rel / d[:, None]
    rng = np.random.default_rng(seed)
    vals = [np.median(neighbourhood_shape(observer + unit*rng.permutation(d)[:, None],
                                          k=k, observer=observer)['los_alignment'])
            for _ in range(n_draws)]
    return float(np.mean(vals))


# ------------------------------------------------------- combining the scales
def combine_scales(p, n_ref=None, D=None, k=None, k_bg=None, qref=0.75, seed=0,
                   _null_p=None):
    """
    Combine the per-scale p-values of each object into ONE test.

    Taking the minimum p over a ladder of scales and then running FDR per scale
    wastes power twice: it pays a look-elsewhere penalty it never accounts for,
    and it throws away the shape of the profile.  A real cluster is overdense at
    every scale up to its own size; a chance fluctuation spikes at one.
    Fisher's statistic T = -2 sum log p uses the whole profile, and because the
    scales are nested and strongly correlated its null is calibrated by Brown's
    method -- match the mean and variance of T on a matched Poisson field and
    read the tail off a scaled chi-squared.
    """
    from scipy.stats import chi2
    p = np.clip(np.asarray(p, float), 1e-300, 1.0)
    T = -2.0 * np.log(p).sum(axis=1)
    if _null_p is None:
        rng = np.random.default_rng(seed)
        Y = rng.uniform(0, 1, (int(n_ref), int(D)))
        _null_p = lodestar(Y, k=k, k_bg=k_bg, qref=qref).p
    Tn = -2.0 * np.log(np.clip(_null_p, 1e-300, 1.0)).sum(axis=1)
    m, v = Tn.mean(), Tn.var()
    c = v / (2.0 * m)                      # Brown scale
    f = 2.0 * m * m / v                    # Brown dof
    return chi2.sf(T / c, f), dict(c=c, f=f, T=T)


def storey_pi0(p, lam=0.5):
    """Fraction of true nulls.  BH implicitly assumes it is 1; when a good part
    of the sample really is clustered that costs a lot of detections."""
    p = np.asarray(p, float)
    return float(min(1.0, ((p > lam).mean()) / (1.0 - lam)))


def discoveries(p, q=0.01, pi0=True):
    """BH-FDR, optionally with Storey's pi0 adjustment."""
    p = np.asarray(p, float)
    f = storey_pi0(p) if pi0 else 1.0
    f = max(f, 1e-3)
    return benjamini_hochberg(p, q / f), f
