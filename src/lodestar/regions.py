"""
The three star-forming regions this work is applied to, described in enough
detail that a 3D run can be rebuilt from the definition alone.

Each Region carries the astrometric selection, the catalogue it comes from,
the LODESTAR configuration appropriate to its richest structure, and the
measured (or, where no catalogue is yet in hand, assumed) DR3 astrometric
precision that `dr4.readiness` propagates forward.

`sigma_plx_dr3` and `sigma_pm_dr3` each carry a `provenance` entry in
`notes` so a reader can tell a measurement from a placeholder without
reading the git history.
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple

from .gaia_perf import sigma_plx as _esa_plx, sigma_pm as _esa_pm

# km/s per mas/yr at 1 kpc
KMS_PER_MASYR_KPC = 4.74047


@dataclass(frozen=True)
class Region:
    key: str
    name: str
    catalogue: str                 # file under data/
    distance_pc: float             # median heliocentric distance of the sample
    n_stars: int                   # size of the selected sample
    structure_scale_pc: Tuple[float, float]   # characteristic (min, max) size
    field_depth_pc: float          # line-of-sight extent of the sample
    k_bg: int                      # LODESTAR background neighbourhood
    sigma_plx_dr3: float           # mas
    sigma_pm_dr3: float            # mas/yr
    dim_dr3: int                   # dimensionality actually usable at DR3
    measured: bool                 # True if the DR3 sigmas come from the data
    selection: str = ""            # human-readable astrometric cut
    richest_structure: Optional[int] = None
    notes: str = ""
    assumed_G: Optional[float] = None  # set when the sigmas come from the
                                       # ESA performance model, not the data

    @property
    def distance_kpc(self) -> float:
        return self.distance_pc / 1000.0

    @property
    def structure_scale_mid_pc(self) -> float:
        lo, hi = self.structure_scale_pc
        return 0.5 * (lo + hi)


SCOCEN = Region(
    key="scocen",
    name="Sco-Cen",
    catalogue="scocen_sigma.ecsv",
    distance_pc=140.0,
    n_stars=13103,
    structure_scale_pc=(3.0, 5.0),
    field_depth_pc=189.0,   # 54-243 pc
    k_bg=4000,                     # richest SigMA group holds 1805 members
    sigma_plx_dr3=0.0515,
    sigma_pm_dr3=0.030,
    dim_dr3=3,
    measured=True,
    selection="SigMA census of Ratzenboeck et al. (2023) on Gaia DR3; "
              "XYZ taken directly from the published table",
    richest_structure=1805,
    notes="provenance: sigma_plx implied from the published e_Dist/E_Dist "
          "(median sigma_d = 1.011 pc at median d = 140 pc). 3D already "
          "informative at DR3 -- los_alignment 0.552 observed vs 0.582 "
          "depth-scrambled control, i.e. real depth structure.",
)

ORION = Region(
    key="orion",
    name="Orion",
    catalogue="orion_dr3_match.ecsv",
    distance_pc=361.0,
    n_stars=5512,
    structure_scale_pc=(3.0, 5.0),
    field_depth_pc=271.0,   # 250-521 pc
    k_bg=2500,
    sigma_plx_dr3=0.0465,
    sigma_pm_dr3=0.041,
    dim_dr3=3,
    measured=True,
    selection="Zari et al. (2018) PMS census re-matched to Gaia DR3; "
              "1.8 < plx < 4.0 mas, RUWE < 1.4, plx/e_plx > 20",
    richest_structure=None,
    notes="provenance: measured on the selected sample (median sigma_plx = "
          "0.0465 mas, median sigma_d = 5.97 pc, median G = 16.0, "
          "sigma_pm from the mean of pmra_error and pmdec_error). "
          "3D is marginal at DR3: los_alignment 0.672 observed vs 0.627 "
          "control, and sigma_d is comparable to the structures themselves.",
)

CARINA = Region(
    key="carina",
    name="Carina Nebula",
    catalogue="kuhn_carina_Ipos.ecsv",
    distance_pc=2350.0,
    n_stars=2790,
    structure_scale_pc=(1.0, 5.0),
    field_depth_pc=30.0,    # assumed: no depth information in the catalogue
    k_bg=800,
    sigma_plx_dr3=float(_esa_plx(17.0, "DR3")),   # 0.0793 mas
    sigma_pm_dr3=float(_esa_pm(17.0, "DR3")),     # 0.0761 mas/yr
    dim_dr3=2,
    measured=False,
    assumed_G=17.0,
    selection="Kuhn et al. (2014) table 3, Carina, X=1 OR IR=1 OR OB=1; "
              "Gaia DR3 counterparts within 1 arcsec of the back-propagated "
              "J2000 positions",
    richest_structure=552,
    notes="provenance: ASSUMED, not measured -- the Gaia DR3 crossmatch for "
          "this field has not been run here. The sigmas are ESA's published "
          "performance model (lodestar.gaia_perf) evaluated at G = 17, the "
          "bright end of the intermediate-mass population the DR4 velocity "
          "test targets. The same model reproduces Orion's measured median "
          "sigma_plx to 2% (47.3 vs 46.5 uas at G = 16.0). Fainter members "
          "(G = 18) have errors 1.8x larger. Re-measure with "
          "scripts/08_ipos_iv.py once the crossmatch exists; readiness() "
          "takes the sigmas as arguments so nothing downstream is hard-wired. "
          "Structure scale from the MWSC r1 radii (0.024-0.122 deg) at "
          "2.35 kpc. Distance from Goeppl & Preibisch (2022).",
)

REGIONS = {r.key: r for r in (SCOCEN, ORION, CARINA)}


def get_region(key: str) -> Region:
    try:
        return REGIONS[key]
    except KeyError:
        raise KeyError(f"unknown region {key!r}; have {sorted(REGIONS)}") from None
