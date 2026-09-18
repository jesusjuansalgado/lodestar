"""
Gaia astrometric performance, from ESA's published science-performance model.

    sigma_plx [uas] = T * sqrt(40 + 800 z + 30 z^2)
    z = max(10^(0.4 (13 - 15)), 10^(0.4 (G - 15)))

with the proper-motion error a fixed multiple of the parallax error of the same
release (sigma_mu = 0.96 sigma_plx for DR3, 0.54 sigma_plx for DR4).

Source: https://www.cosmos.esa.int/web/gaia/science-performance (accessed
2026-09-18). ESA gives T = 0.749 for DR4 and 0.527 for DR5; the formula itself
is fitted to EDR3, whose astrometry DR3 reuses unchanged, so T = 1 for DR3.

Checked against this work's own data: at the Orion sample's median G = 16.0
the model gives 47.3 uas against a measured median of 46.5 uas.
"""
import numpy as np

#: ESA temporal improvement factor on the parallax error, per release
TFACTOR = {"DR3": 1.0, "DR4": 0.749, "DR5": 0.527}

#: proper-motion error as a multiple of the same release's parallax error
PM_PER_PLX = {"DR3": 0.96, "DR4": 0.54, "DR5": 0.27}


def _release(release: str) -> str:
    r = release.upper()
    if r not in TFACTOR:
        raise ValueError(f"release must be one of {sorted(TFACTOR)}, got {release!r}")
    return r


def sigma_plx(G, release: str = "DR3"):
    """Parallax standard error in mas at magnitude G."""
    r = _release(release)
    G = np.asarray(G, float)
    z = np.maximum(10 ** (0.4 * (13 - 15)), 10 ** (0.4 * (G - 15)))
    return TFACTOR[r] * np.sqrt(40 + 800 * z + 30 * z ** 2) / 1000.0


def sigma_pm(G, release: str = "DR3"):
    """Proper-motion standard error in mas/yr at magnitude G."""
    r = _release(release)
    return PM_PER_PLX[r] * sigma_plx(G, r)


def plx_gain(frm: str = "DR3", to: str = "DR4") -> float:
    """Factor by which the parallax error shrinks between two releases."""
    return TFACTOR[_release(frm)] / TFACTOR[_release(to)]


def pm_gain(frm: str = "DR3", to: str = "DR4") -> float:
    """Factor by which the proper-motion error shrinks between two releases."""
    a, b = _release(frm), _release(to)
    return (PM_PER_PLX[a] * TFACTOR[a]) / (PM_PER_PLX[b] * TFACTOR[b])
