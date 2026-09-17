"""
The NW and SE regions of Buckner et al. (2019), Fig. 5.

The paper draws the two region borders on a figure but does not give them
numerically, so they are reconstructed here from the clusters each one
encloses: bounding boxes around the MWSC ``r1`` discs of the member clusters,
expanded by a common margin fitted to the published percentages.

At the fitted margin (0.045 deg) this gives NW 51.2% / SE 12.5% against the
published 49.9% / 9.1%.  The SE never falls below 12.3% at any margin, so the
true SE box is probably slightly tighter than any reconstruction here.  That
error is in the conservative direction: a tighter SE box lowers the SE
percentage, widens the raw gap, and leaves *less* of it surviving density
matching, not more.

**The two boxes do not tile the field.** 412 stars (15% of the catalogue) fall
in neither, which is why no single dividing line reproduces the paper's
numbers.  A straight RA cut gives a raw gap of +34.3 points against +38.7 on
the boxes; the box geometry is the one that matches the paper.
"""
import numpy as np

# cluster centre (RA, Dec) and MWSC r1 radius, degrees
CLUSTERS = {
    "Tr14":    (160.980, -59.555, 0.070),
    "Tr15":    (161.163, -59.360, 0.100),
    "Tr16":    (161.310, -59.720, 0.070),
    "TC":      (161.475, -59.949, 0.024),   # Treasure Chest
    "Boch11":  (161.812, -60.083, 0.122),   # Bochum 11
}

NW_CLUSTERS = ("Tr14", "Tr15", "Tr16")
SE_CLUSTERS = ("TC", "Boch11")

#: margin fitted to the published NW/SE percentages
FITTED_PAD_DEG = 0.045

#: the reproduced INDICATE significance threshold (paper: 2.3)
I_SIG = 2.28


def box_bounds(names, pad=FITTED_PAD_DEG):
    """(ra_min, ra_max, dec_min, dec_max) enclosing the named clusters' r1 discs."""
    ra_lo = min(CLUSTERS[n][0] - (CLUSTERS[n][2] + pad) / np.cos(np.radians(CLUSTERS[n][1]))
                for n in names)
    ra_hi = max(CLUSTERS[n][0] + (CLUSTERS[n][2] + pad) / np.cos(np.radians(CLUSTERS[n][1]))
                for n in names)
    de_lo = min(CLUSTERS[n][1] - (CLUSTERS[n][2] + pad) for n in names)
    de_hi = max(CLUSTERS[n][1] + (CLUSTERS[n][2] + pad) for n in names)
    return ra_lo, ra_hi, de_lo, de_hi


def in_box(ra, dec, names, pad=FITTED_PAD_DEG):
    r1, r2, d1, d2 = box_bounds(names, pad)
    return (ra >= r1) & (ra <= r2) & (dec >= d1) & (dec <= d2)


def nw_se_masks(ra, dec, pad=FITTED_PAD_DEG):
    """NW and SE membership masks. Overlap, if any, is removed from both.

    Returns (nw, se). Stars in neither box are in neither mask -- the regions
    deliberately do not tile the field.
    """
    ra = np.asarray(ra, float)
    dec = np.asarray(dec, float)
    nw = in_box(ra, dec, NW_CLUSTERS, pad)
    se = in_box(ra, dec, SE_CLUSTERS, pad)
    both = nw & se
    if both.any():
        nw = nw & ~both
        se = se & ~both
    return nw, se


def local_surface_density(xy, k=10):
    """Surface density per star from its k nearest neighbours, in stars pc^-2."""
    from scipy.spatial import cKDTree
    xy = np.asarray(xy, float)
    d, _ = cKDTree(xy).query(xy, k=k + 1)
    return k / (np.pi * d[:, k] ** 2)
