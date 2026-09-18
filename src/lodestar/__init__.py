"""
LODESTAR -- LOcal Density Excess STatistic with Astrometric Resampling.

A per-object indicator of spatial association for 2D/3D point sets, built to
replace INDICATE (Buckner et al. 2019) in applications where the reference
level, the measurement errors, or the number of objects tested matter.
"""
from .lodestar import (
    lodestar,
    lodestar_resampled,
    neighbourhood_shape,
    los_alignment_control,
    combine_scales,
    benjamini_hochberg,
    storey_pi0,
    discoveries,
    ball_volume,
    LodestarResult,
    decide,
    COMBINE_RULES,
)
from . import indicate
from .window import BoxWindow, MaskWindow, SkyShellWindow
from .regions import REGIONS, Region, get_region
from .dr4 import (
    DR4_PARALLAX_GAIN,
    DR4_PM_GAIN,
    depth_uncertainty,
    velocity_precision,
    readiness,
    forecast_table,
)

__version__ = "0.3.0"

__all__ = [
    "lodestar", "lodestar_resampled", "neighbourhood_shape",
    "los_alignment_control", "combine_scales", "benjamini_hochberg",
    "storey_pi0", "discoveries", "ball_volume", "LodestarResult",
    "decide", "COMBINE_RULES",
    "indicate", "BoxWindow", "MaskWindow", "SkyShellWindow", "REGIONS", "Region", "get_region",
    "DR4_PARALLAX_GAIN", "DR4_PM_GAIN", "depth_uncertainty",
    "velocity_precision", "readiness", "forecast_table",
]
