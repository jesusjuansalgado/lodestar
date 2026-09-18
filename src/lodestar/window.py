"""
Survey windows, for the border-corrected reference.

The reference for object j is the q_ref quantile of the k-NN radii of its
k_bg neighbours.  A neighbour close to the edge of the surveyed volume has a
truncated k-NN ball, so its radius is too large, and enough such neighbours
inflate the reference of the objects just inside the edge, which then look
overdense.  In two dimensions with k_bg a few per cent of the sample this is
negligible; in three dimensions, where the edge-affected fraction of a
neighbourhood is larger and k_bg is often a large fraction of the sample, it
is not.

Given the window, `lodestar(..., window=W)` builds the reference only from
neighbours whose own k-NN ball lies entirely inside it -- the border, or
minus-sampling, method of spatial statistics (Ripley 1988; Baddeley, Rubak &
Turner 2015).  Excluding the truncated balls biases the reference slightly
towards smaller radii, i.e. in the conservative direction.

A window is any object with a method

    distance(X) -> (n,) array, each point's distance to the window boundary
                   (>= 0 inside, in the units of X)

Three are provided: an axis-aligned box, a boolean grid mask, and the
heliocentric sky-rectangle-by-distance-shell that a parallax-selected sample
occupies.
"""
from __future__ import annotations

import numpy as np


class BoxWindow:
    """Axis-aligned box [lo, hi] in D dimensions."""

    def __init__(self, lo, hi):
        self.lo = np.asarray(lo, float)
        self.hi = np.asarray(hi, float)

    def distance(self, X):
        X = np.asarray(X, float)
        return np.minimum(X - self.lo, self.hi - X).min(axis=1)


class MaskWindow:
    """A boolean grid over the box [lo, hi]; True cells are inside.

    The distance to the boundary is the Euclidean distance transform of the
    mask, measured to the nearest outside cell centre less half a cell, and
    capped by the distance to the edge of the grid itself.
    """

    def __init__(self, mask, lo, hi):
        from scipy.ndimage import distance_transform_edt
        self.mask = np.asarray(mask, bool)
        self.lo = np.asarray(lo, float)
        self.hi = np.asarray(hi, float)
        self.cell = (self.hi - self.lo) / np.array(self.mask.shape)
        if not np.allclose(self.cell, self.cell[0]):
            raise ValueError("MaskWindow needs square (cubic) cells")
        self._dt = distance_transform_edt(self.mask) * self.cell[0] - 0.5 * self.cell[0]
        self._box = BoxWindow(self.lo, self.hi)

    def distance(self, X):
        X = np.asarray(X, float)
        idx = np.clip(((X - self.lo) / self.cell).astype(int), 0, np.array(self.mask.shape) - 1)
        d = self._dt[tuple(idx.T)]
        return np.maximum(np.minimum(d, self._box.distance(X)), 0.0)

    @classmethod
    def from_function(cls, inside, lo, hi, cell):
        """Grid mask of a boolean function of position over the box [lo, hi]."""
        lo = np.asarray(lo, float)
        shape = np.ceil((np.asarray(hi, float) - lo) / cell).astype(int)
        axes = [lo[i] + (np.arange(shape[i]) + 0.5) * cell for i in range(len(lo))]
        pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(lo))
        return cls(np.asarray(inside(pts), bool).reshape(shape), lo, lo + shape * cell)

    @classmethod
    def from_hull(cls, X, cell, pad=0.0):
        """The convex hull of the data -- a footprint estimate for a survey
        whose field is contiguous and whose edge is where the objects stop."""
        from scipy.spatial import Delaunay
        X = np.asarray(X, float)
        tri = Delaunay(X)
        return cls.from_function(lambda P: tri.find_simplex(P) >= 0,
                                 X.min(0) - pad - cell, X.max(0) + pad + cell, cell)

    @classmethod
    def from_points(cls, X, cell, dilate, lo=None, hi=None):
        """An empirical window: every cell within `dilate` of a data point.

        For a catalogue whose footprint is not given explicitly. `dilate`
        should be a few mean interparticle distances, so that the sampled
        region is filled without bridging genuine gaps.  Beware: in strongly
        clustered data the mask follows the density, leaving holes in the
        sparse parts that are not survey edges; prefer the real footprint, or
        from_hull for a contiguous field.
        """
        from scipy.ndimage import distance_transform_edt
        X = np.asarray(X, float)
        lo = X.min(0) - dilate if lo is None else np.asarray(lo, float)
        hi = X.max(0) + dilate if hi is None else np.asarray(hi, float)
        shape = np.ceil((hi - lo) / cell).astype(int)
        hi = lo + shape * cell
        occ = np.zeros(shape, bool)
        idx = np.clip(((X - lo) / cell).astype(int), 0, shape - 1)
        occ[tuple(idx.T)] = True
        near = distance_transform_edt(~occ) * cell <= dilate
        return cls(near, lo, hi)


class SkyShellWindow:
    """The volume of a parallax-selected sample: a rectangle in Galactic
    (l, b) times a distance shell [d_lo, d_hi], observer at the origin,
    X towards l = 0, Z towards b = +90 deg.

    l may wrap through 0: give l_range = (l_min, l_max) with l_min > l_max
    for a rectangle that crosses l = 0.
    """

    def __init__(self, l_range, b_range, d_range):
        self.l_range = tuple(float(v) for v in l_range)
        self.b_range = tuple(float(v) for v in b_range)
        self.d_range = tuple(float(v) for v in d_range)

    def distance(self, X):
        X = np.asarray(X, float)
        d = np.linalg.norm(X, axis=1)
        l = np.arctan2(X[:, 1], X[:, 0])
        b = np.arcsin(np.clip(X[:, 2] / d, -1, 1))
        l1, l2 = np.radians(self.l_range)
        b1, b2 = np.radians(self.b_range)
        width = (l2 - l1) % (2 * np.pi)
        dl1 = (l - l1) % (2 * np.pi)                  # angle past the first meridian
        dl2 = width - dl1                             # angle before the second
        inside_l = dl1 <= width
        # a meridian edge is a half-plane through the Z axis: distance d cos b sin(dl)
        to_l = d * np.cos(b) * np.sin(np.clip(np.minimum(dl1, dl2), 0, np.pi / 2))
        # a parallel edge is a cone of constant b: distance d sin(db)
        to_b = d * np.sin(np.clip(np.minimum(b - b1, b2 - b), 0, np.pi / 2))
        to_d = np.minimum(d - self.d_range[0], self.d_range[1] - d)
        out = np.minimum(np.minimum(to_l, to_b), to_d)
        out[~inside_l] = 0.0
        return np.maximum(out, 0.0)
