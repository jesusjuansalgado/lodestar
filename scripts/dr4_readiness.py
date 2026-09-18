"""
Gaia DR4 readiness for the three regions.

Prints the forecast table and, for each region, the specific run that becomes
possible (or does not) when DR4 lands. Nothing here needs DR4 to exist -- it
propagates the measured DR3 error bars forward on the mission's own scalings,
so the plan can be written, reviewed and coded now and executed on release day.

    python scripts/dr4_readiness.py
"""
import sys

from lodestar import REGIONS, forecast_table, readiness
from lodestar.dr4 import DR4_PARALLAX_GAIN, DR4_PM_GAIN

PLAN = {
    "scocen": """\
Already 3D at DR3 and stays 3D. DR4 tightens sigma_d from {d3:.2f} to {d4:.2f} pc, so
the eight groups that split into multiple cores (sigma Cen into 4, phi Lup into
5) can be re-tested with the cores better separated than the error bar.
  RUN  scripts/run_scocen.py, scripts/scocen_followup.py
  NEW  the core-splitting claim becomes a significance test against SigMA's own
       mode-merging rather than a visual one
  WATCH k_bg must still exceed the richest group (1805 members); keep k_bg=4000""",

    "orion": """\
The region that changes. Detection already benefits from depth (sigma_d is small
against a 271 pc deep field), but individual group depths are NOT resolved at
DR3: sigma_d = {d3:.2f} pc against 3-5 pc structures (sigma_d/size {s3:.2f}).
DR4 brings that to {d4:.2f} pc ({s4:.2f}) -- closer to unity but still above it,
so DR4 alone does not resolve Orion's group depths, though it cuts the
variance the deconvolution has to remove by 44% (1 - 0.749^2).
  RUN  scripts/run_orion.py
  NEW  the deconvolved intrinsic depths (ONC 8.5 pc, 25 Ori 7.1, lambda Ori 4.8,
       sigma Ori 1.7, Monoceros consistent with zero) can be remeasured with the
       deconvolution carrying about half the weight it carries now
  WATCH los_alignment was 0.672 observed vs 0.627 depth-scrambled control at DR3
       -- i.e. MORE radially aligned than a sample with no depth structure, the
       signature of parallax smearing. Re-run los_alignment_control first; if the
       excess persists at DR4 it is not instrumental and Orion has real radial
       structure. That single number is the cleanest DR4 test in this work.""",

    "carina": """\
Depth is out of reach and stays out of reach: sigma_d = {d3:.0f} pc at DR3, {d4:.0f} pc
at DR4, against structures of 1-5 pc. Do not attempt a 3D run.
  The DR4 gain here is VELOCITY, not depth. sigma_v falls from {v3:.2f} to {v4:.2f}
  km/s at G = 17 -- sub-km/s for the intermediate-mass population at 2.35 kpc.
  RUN  scripts/08_ipos_iv.py (needs the Gaia crossmatch; see WATCH)
  NEW  the NW/SE comparison can be repeated in tangential-velocity space. This is
       the question Buckner et al. explicitly defer: "in the absence of kinematic
       data we refrain from drawing any conclusions as to the physical origin".
       A density-matched comparison of I_v (or Lambda in velocity space) between
       NW and SE separates "the NW is denser" from "the NW is kinematically more
       structured" -- which the position-space test cannot do.
  WATCH the DR3 sigmas for this region are ASSUMED, not measured: the Gaia
       crossmatch has not been run. Do it first (scripts/fetch/02_fetch_gaia.py
       then 08_ipos_iv.py) and re-run this forecast with the measured values:
           readiness("carina", "DR4", sigma_plx=<measured>, sigma_pm=<measured>)""",
}


def main(argv):
    keys = argv[1:] or list(REGIONS)
    unknown = [k for k in keys if k not in REGIONS]
    if unknown:
        raise SystemExit(f"unknown region(s) {unknown}; have {sorted(REGIONS)}")

    print(forecast_table(keys))
    print()
    print(f"DR4 gains: parallax x{DR4_PARALLAX_GAIN:.2f}, proper motion "
          f"x{DR4_PM_GAIN:.2f}, from ESA's published performance model")
    print("(https://www.cosmos.esa.int/web/gaia/science-performance). DR4 is due")
    print("2 December 2026; override lodestar.dr4.DR4_PARALLAX_GAIN / DR4_PM_GAIN")
    print("once DR4 error bars can be measured directly.")
    print()

    for k in keys:
        r = REGIONS[k]
        a3, a4 = readiness(r, "DR3"), readiness(r, "DR4")
        print("=" * 78)
        print(f"{r.name.upper()}   d = {r.distance_pc:.0f} pc   n = {r.n_stars}")
        print("=" * 78)
        print(f"  sigma_d  {a3.sigma_d:8.2f} -> {a4.sigma_d:8.2f} pc")
        print(f"  sigma_v  {a3.sigma_v:8.2f} -> {a4.sigma_v:8.2f} km/s")
        print(f"  selection: {r.selection}")
        print()
        print(PLAN[k].format(d3=a3.sigma_d, d4=a4.sigma_d, v3=a3.sigma_v,
                             v4=a4.sigma_v, s3=a3.shape_ratio, s4=a4.shape_ratio))
        print()


if __name__ == "__main__":
    main(sys.argv)
