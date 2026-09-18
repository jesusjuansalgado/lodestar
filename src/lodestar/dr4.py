"""
Is the third dimension worth having yet?

Depth costs the parallax error and buys separation of chance superpositions.
Angular positions are essentially exact, so the whole trade is governed by the
depth uncertainty

    sigma_d = d^2 * sigma_plx / 1000            (d in pc, sigma_plx in mas)

and the velocity precision that comes with the proper motions

    sigma_v = 4.74047 * d_kpc * sigma_pm        (sigma_pm in mas/yr -> km/s)

**Two different questions, two different ratios.**  scripts/is_3d_worth_it.py
measures the 2D-vs-3D crossover on synthetic fields with known truth, and the
result is that they do not move together:

  * *Detection* -- does adding depth raise F1?  This is governed by
    sigma_d / field_depth, not by the structure size.  In a 300 pc deep field
    3D still won at sigma_d = 9.7 pc (ratio 0.03); in a 40 pc shell 2D took
    over between sigma_d = 2.1 pc (ratio 0.05, 3D wins) and sigma_d = 5.4 pc
    (ratio 0.13, 2D wins).  The thresholds below bracket that measured flip.

  * *Shape fidelity* -- are the recovered structures their true shape, or
    smeared into line-of-sight cigars?  This is governed by
    sigma_d / structure_scale.  Above ~1 the depth of an individual group is
    dominated by its own error bar, and `neighbourhood_shape` /
    `los_alignment_control` will register elongation that is instrumental.

Orion is the case that separates them: detection ratio 0.02 (depth helps find
clusters) but shape ratio 1.5 (their depths are not measured, only bounded).
Reporting a single verdict would hide exactly the distinction that matters.

Gaia DR4 (release 2 December 2026) is built on 66 months of data against DR3's
34.  The gains come from ESA's published performance model (see `gaia_perf`):
the parallax error shrinks by 1/0.749 = 1.34 and the proper-motion error by
0.96 / (0.54 x 0.749) = 2.37.  The naive photon-noise scalings T^-1/2 and
T^-3/2 would give 1.39 and 2.70 -- the proper-motion one ~14% optimistic --
so the ESA values are used.  Both remain module-level constants to override
once DR4 itself can be measured.
"""
from dataclasses import dataclass
from typing import Optional

from .gaia_perf import plx_gain, pm_gain
from .regions import REGIONS, Region, get_region, KMS_PER_MASYR_KPC

# Mission integration times (months) -- Gaia DR3 vs DR4
T_DR3_MONTHS = 34.0
T_DR4_MONTHS = 66.0

DR4_PARALLAX_GAIN = plx_gain("DR3", "DR4")   # 1.335, ESA Tfactor 0.749
DR4_PM_GAIN = pm_gain("DR3", "DR4")          # 2.374

# sigma_d / field_depth, bracketing the measured 2D->3D crossover
DETECT_GOOD = 0.05          # 3D clearly wins below this
DETECT_CROSSOVER = 0.13     # 2D has taken over above this

# sigma_d / structure_scale: above 1 an individual group's depth is unresolved
SHAPE_RESOLVED = 1.0


def depth_uncertainty(distance_pc: float, sigma_plx_mas: float) -> float:
    """Line-of-sight distance uncertainty in pc from a parallax error in mas."""
    return distance_pc ** 2 * sigma_plx_mas / 1000.0


def velocity_precision(distance_pc: float, sigma_pm_masyr: float) -> float:
    """Transverse velocity precision in km/s from a proper-motion error."""
    return KMS_PER_MASYR_KPC * (distance_pc / 1000.0) * sigma_pm_masyr


def detection_verdict(ratio: float) -> str:
    """Does depth help find structures? Governed by sigma_d / field_depth."""
    if ratio < DETECT_GOOD:
        return "depth helps detection"
    if ratio < DETECT_CROSSOVER:
        return "near crossover"
    return "2D is better"


def shape_verdict(ratio: float) -> str:
    """Are recovered depths real? Governed by sigma_d / structure_scale."""
    return "depths resolved" if ratio < SHAPE_RESOLVED else "depths unresolved"


@dataclass
class Readiness:
    region: str
    release: str
    sigma_plx: float        # mas
    sigma_pm: float         # mas/yr
    sigma_d: float          # pc
    sigma_v: float          # km/s
    field_depth_pc: float
    structure_pc: float
    detect_ratio: float     # sigma_d / field_depth
    shape_ratio: float      # sigma_d / structure_scale
    detection: str
    shape: str
    measured: bool

    def __str__(self) -> str:
        flag = "" if self.measured else "   [sigmas assumed]"
        return (f"{self.region:<14s} {self.release:<4s} "
                f"sigma_d={self.sigma_d:8.2f} pc  sigma_v={self.sigma_v:5.2f} km/s  "
                f"detect={self.detect_ratio:6.3f} ({self.detection})  "
                f"shape={self.shape_ratio:6.2f} ({self.shape}){flag}")


def readiness(region, release: str = "DR3",
              sigma_plx: Optional[float] = None,
              sigma_pm: Optional[float] = None) -> Readiness:
    """Depth and velocity precision for a region at a given Gaia release.

    `sigma_plx` / `sigma_pm` override the region's stored DR3 values; the DR4
    gains are applied on top of whatever is supplied, so re-running against a
    measured DR4 error bar is a one-argument change.
    """
    r = region if isinstance(region, Region) else get_region(region)
    sp = r.sigma_plx_dr3 if sigma_plx is None else sigma_plx
    sm = r.sigma_pm_dr3 if sigma_pm is None else sigma_pm

    release = release.upper()
    if release == "DR4":
        sp /= DR4_PARALLAX_GAIN
        sm /= DR4_PM_GAIN
    elif release != "DR3":
        raise ValueError(f"release must be 'DR3' or 'DR4', got {release!r}")

    sd = depth_uncertainty(r.distance_pc, sp)
    sv = velocity_precision(r.distance_pc, sm)
    dr = sd / r.field_depth_pc
    sr = sd / r.structure_scale_mid_pc
    return Readiness(region=r.name, release=release, sigma_plx=sp, sigma_pm=sm,
                     sigma_d=sd, sigma_v=sv, field_depth_pc=r.field_depth_pc,
                     structure_pc=r.structure_scale_mid_pc,
                     detect_ratio=dr, shape_ratio=sr,
                     detection=detection_verdict(dr), shape=shape_verdict(sr),
                     measured=r.measured)


def forecast_table(regions=None) -> str:
    """DR3 -> DR4 forecast for every region, as a printable table."""
    keys = list(REGIONS) if regions is None else list(regions)
    w = 108
    out = ["=" * w,
           "GAIA DR4 3D READINESS".center(w),
           (f"parallax gain x{DR4_PARALLAX_GAIN:.2f}   "
            f"proper-motion gain x{DR4_PM_GAIN:.2f}   "
            f"(ESA model; {T_DR3_MONTHS:.0f} -> {T_DR4_MONTHS:.0f} months)").center(w),
           "=" * w,
           f"  {'region':<14s} {'rel':>4s} {'sigma_d':>9s} {'sigma_v':>8s} "
           f"{'sd/depth':>9s}  {'detection':<22s} {'sd/size':>8s}  {'shape':<18s}",
           f"  {'':14s} {'':4s} {'(pc)':>9s} {'(km/s)':>8s}",
           "-" * w]
    for k in keys:
        r = get_region(k)
        for i, rel in enumerate(("DR3", "DR4")):
            a = readiness(r, rel)
            out.append(f"  {r.name if i == 0 else '':<14s} {rel:>4s} "
                       f"{a.sigma_d:>9.2f} {a.sigma_v:>8.2f} "
                       f"{a.detect_ratio:>9.3f}  {a.detection:<22s} "
                       f"{a.shape_ratio:>8.2f}  {a.shape:<18s}")
        tail = [f"d = {r.distance_pc:.0f} pc, field depth {r.field_depth_pc:.0f} pc, "
                f"structures {r.structure_scale_pc[0]:.0f}-{r.structure_scale_pc[1]:.0f} pc"]
        if not r.measured:
            tail.append(f"DR3 sigmas ASSUMED: ESA model at G = {r.assumed_G:g} "
                        f"-- see regions.{k.upper()}.notes")
        for t in tail:
            out.append(f"  {'':14s} -> {t}")
        out.append("-" * w)
    return "\n".join(out)
