# LODESTAR

**LO**cal **D**ensity **E**xcess **ST**atistic with **A**strometric **R**esampling

A per-object indicator of spatial association for 2D/3D point sets, built to replace
INDICATE (Buckner et al. 2019, A&A 622, A184) in applications where the reference
level, the measurement errors, or the number of objects tested actually matter.

Two papers use this code: the LODESTAR paper for *The Open Journal of Astrophysics*, and a
study of protoplanetary discs against local stellar density in Upper Scorpius and Orion.
Every number in them is generated from this repository's results (see *Numbers for the
papers*).

<p align="center"><img src="figures/orion_3d_dr3_dr4.gif" width="800" alt="Orion's stars in a 3D box, viewed side-on to the line of sight, blending from Gaia DR3 to DR4 and back, then turning once"></p>

*Orion in 3D, seen side-on to the line of sight (gold arrow: toward the Sun). Detected
stars are coloured by their contrast Λ\* (yellow: cluster cores); the field is a faint haze.
The view blends Gaia DR3 → DR4 and back, then turns once. Both releases show the same
4 870 stars (`scripts/export_3d.py`). At DR4 the median distance error falls from 6.0 to
4.4 pc, so the line-of-sight smear of the groups shrinks, except in the ONC, whose
observed spread grows ([Gaia DR4](#gaia-dr4)).*

## The statistic

For object *j* at neighbour order *k*:

```
u_j(k)      = M_k · ( r_k(j) / r_ref,j(k) )^D
Λ_j(k)      = log2( k / u_j(k) )
p_j(k)      = P( Gamma(k,1) ≤ u_j(k) )
```

* `r_k(j)` — distance to the *k*-th nearest neighbour
* `r_ref,j(k)` — the `qref` quantile of `r_k` over *j*'s own `k_bg` nearest neighbours
* `M_k` — the same quantile of Gamma(k, 1)

Under a Poisson null of *known* intensity λ the enclosed volume `V_D·r_k^D` is
Gamma(k, 1/λ) distributed (Slivnyak/Palm). λ is estimated from the reference, so
`p` is exact only *conditionally* on it; `scripts/null_calibration.py` measures
the complete procedure. On edge-free Poisson fields the tail is within a factor
0.6–1.3 of nominal down to α = 10⁻⁴. **Λ = 0** means "as dense as the local
background", **Λ = 3** means eight times denser.

What it tests: whether an object is significantly denser, at some scale k ≤ 32,
than its own `k_bg` nearest neighbours. Local overdensity — not membership,
origin or physical association.

The reference follows large-scale gradients. It does **not** cancel survey edges:
neighbours near a boundary have truncated balls, which inflates the reference of
objects just inside it. In 3D, with `k_bg` a large fraction of the sample, that
roughly doubles the false-discovery rate on bounded boxes and is far worse on
irregular footprints. Pass the survey window and the reference is border-corrected
(v0.3, below).

## What a local reference changes

INDICATE is used here as the **calibration reference**, not as a general
comparison: the point is to establish in which specific respects a local
reference behaves differently, so the 3D results can be read with that known.
On homogeneous fields with real clusters the two perform comparably
(completeness/purity 96.9%/81.1% vs 91.4%/84.1%). The differences are all in
gradients, multiplicity, error bars and line-of-sight diagnostics.


| | INDICATE | LODESTAR |
|---|---|---|
| reference level | uniform lattice at density `S/A`, **A drawn by the user** | `qref` quantile of the object's own `k_bg` neighbours |
| reproducibility | index scales with `A`; Carina used A = 0.38 deg², not stated in the paper | Λ is a property of the data |
| gradients | read as clustering | absorbed into the local background |
| significance | one global "mean + 3σ vs random" | per-object p-value (Gamma null, calibrated on simulated nulls), Benjamini–Hochberg FDR |
| resolution | quantised in steps of 1/N | continuous |
| errors | none | full resampling → credible intervals + detection stability |
| scale | one global `r̄` | ladder of `k`; per-object `k*`, `r*` |
| 3D artefacts | invisible | `neighbourhood_shape` + `los_alignment_control` |

Measured on synthetic fields (`scripts/validate.py`):

* **Poisson field, n = 8000** — INDICATE flags 61 stars as "clustered above random";
  LODESTAR returns 0 discoveries at FDR q = 0.01.
* **Pure density gradient, 3.1× across the field, no substructure** — INDICATE calls
  7.2% of stars clustered (mean I = 1.66 on the dense side vs 0.33 on the sparse side);
  LODESTAR detects 0.0%.
* **Enlarging the drawn field of view** with the data unchanged — INDICATE's mean index
  in the cluster goes 25.8 → 67.0 → 142.1 for boxes 1×, 3×, 10× the data extent;
  LODESTAR's Λ stays at +2.4.
* **Recovery of 6 known clusters on a uniform field** — completeness/purity
  96.9%/81.1% (LODESTAR) vs 91.4%/84.1% (INDICATE), with a scale per object as a bonus.

## Install

```bash
pip install -e .
```

Requires numpy, scipy and astropy. `matplotlib` for the figures (`pip install -e '.[plots]'`).

## Usage

```python
from lodestar import lodestar, lodestar_resampled, neighbourhood_shape, los_alignment_control

res = lodestar(XYZ, k=(4, 8, 16, 32), k_bg=2500, q=0.01, qref=0.75)   # validated default
res.Lambda_star      # contrast at each object's most significant scale
res.any_detected     # per-object detection: Bonferroni across scales, then BH-FDR
res.p_object         # the p-value that decision used
# lodestar(..., combine="or") reproduces the v0.1 per-scale rule
res.k_star, res.r_star  # see limitation 3 before interpreting these
res.saturated        # ladder truncated? -> counts are lower limits

mc = lodestar_resampled(sampler, n_draws=30, k=(4,8,16,32), k_bg=2500, qref=0.75)
mc['stability']      # fraction of astrometric draws in which the object is a discovery
```

### Survey windows and the border correction (v0.3)

```python
from lodestar import BoxWindow, MaskWindow, SkyShellWindow

# a parallax-selected sample: sky rectangle in (l, b) times a distance shell
W = SkyShellWindow(l_range=(190, 220), b_range=(-30, 0), d_range=(250, 555.6))
res = lodestar(XYZ, k_bg=2500, window=W)
res.meta["valid"]    # fraction of reference neighbours whose own ball is inside W

# a box, or any footprint as a boolean grid
lodestar(X, window=BoxWindow([0, 0], [100, 100]))
lodestar(X, window=MaskWindow(mask, lo, hi))
lodestar(X, window=MaskWindow.from_hull(X, cell=0.2))   # contiguous field, edge = where objects stop
```

With a window, the reference of each object is taken only over neighbours whose own
k-NN ball lies inside it (border / minus sampling). Without one the result is
bit-identical to v0.2.1. Over 220 bounded Poisson boxes it brings the rate of
fields with any false discovery from 2.7% to 0.9% at q = 0.01 and from 9.5% to
4.5% at q = 0.05; on fragmented 3D footprints from 8 of 10 fields to none
(`scripts/null_calibration.py`). Two nulls a window cannot fix: a gradient steep
enough to vary by a large factor across one reference neighbourhood, and a sharp
density step, whose dense side is, correctly, a local overdensity. Mask or model
known completeness discontinuities first.

## Performance

Two steps take essentially all the time, both already in compiled code: finding each
object's `k_bg` nearest neighbours (scipy) and taking a quantile of their k-NN radii (numpy).
Python itself is under 2% (`scripts/profile_lodestar.py`), so a rewrite in another language
would buy little. What did matter was memory: v0.2 materialised `n × k_bg` arrays.

Since v0.2.1 the reference is computed in row chunks on a thread pool, each scale gathered
into contiguous rows and the quantile taken with a single partition:

| sample | v0.2 | v0.2.1 |
|---|---|---|
| Sco-Cen, 13 103 stars, `k_bg` 4000 | 3.4 s, 1.05 GB | **0.8 s, 0.18 GB** |
| 50 000 stars, 3D | 14.6 s, 4.0 GB | **3.8 s, 0.37 GB** |
| 200 000 stars, 3D | ~16 GB — out of reach | **17.5 s, 0.37 GB** |

Memory no longer grows with the sample, which is what DR4-scale catalogues need. The results
are **bit-identical** to v0.2 and independent of `workers` and `chunk`
(`lodestar(..., workers=None, chunk=128)`); `tests/test_reference.py` pins both.

### Against INDICATE (`scripts/bench_vs_indicate.py`)

For a complete result — every star with a significance statement — INDICATE needs its index
plus a threshold calibrated on random fields (100 realisations in Buckner et al. 2019);
LODESTAR's significance is analytic, from one call.

| sample | INDICATE, vectorised (index + 100 realisations) | LODESTAR | LODESTAR faster by | INDICATE index alone |
|---|---|---|---|---|
| Carina — 2 790 stars, 2D | 0.67 s | **0.04 s** | 16× | 0.007 s |
| Orion — 5 512 stars, 3D | 1.96 s | **0.24 s** | 8× | 0.029 s |
| Sco-Cen — 13 103 stars, 3D | 5.17 s | **0.92 s** | 6× | 0.070 s |
| synthetic, 50k — 50 000 stars, 3D | 21.89 s | **4.54 s** | 5× | 0.217 s |
| synthetic, 200k — 200 000 stars, 3D | 99.20 s | **18.21 s** | 5× | 1.043 s |

The last column is INDICATE with no significance threshold: cheaper than LODESTAR, but not a
result on its own. The original INDICATE code (the 2019 reference implementation) builds full
distance matrices and sorts every row in pure Python: on Carina one index run takes
22 s, and with its 100-realisation threshold about 37 minutes, against
0.04 s for LODESTAR. Its index values are identical to the vectorised version's for every star.

## The three regions

`lodestar.regions` holds the astrometric selection, LODESTAR configuration and
measured DR3 precision for each region, so a run can be rebuilt from the
definition alone. The DR4 column is measured on the stars common to both releases
(`data/results_dr4.json`; details in [Gaia DR4](#gaia-dr4)).

```python
from lodestar import REGIONS, readiness, forecast_table
print(forecast_table())
```

| region | d | n (DR3) | σ_d (DR3) | σ_d (DR4, measured) | at DR4 |
|---|---|---|---|---|---|
| Sco-Cen | 140 pc | 13 103 | 1.01 pc | **0.47 pc** (0.78 at DR3 on the same 9 111 stars) | 3D, depth real: 33/33 groups resolved |
| Orion | 361 pc | 5 512 | 5.97 pc | **4.39 pc** (6.02 at DR3 on the same 4 870 stars) | 3D; 5/6 group depths resolved, but not consistent between releases |
| Carina | 2.35 kpc | 2 790 | ~440 pc (G = 17) | not rerun (~330 pc by the model) | 2D only |

> Carina's DR3 σ values are **assumed, not measured** — the Gaia crossmatch for that
> field has not been run. They come from ESA's performance model at G = 17
> (`lodestar.gaia_perf`), which reproduces Orion's measured σ_ϖ to 2%.
> See `lodestar.regions.CARINA.notes`.

## Gaia DR4

DR4 was released on **2 December 2026** (66 months of data against DR3's 34). The 3D
analysis has been rerun on it; the forecast that preceded it is kept below for comparison.

```bash
python scripts/fetch/12_fetch_dr4.py      # DR4 counterparts (and Orion's DR3) -> data/
python scripts/dr4_compare.py             # DR3 vs DR4 on identical stars -> data/results_dr4.json
python scripts/core_split_test.py         # Sco-Cen core splitting vs one smooth component (~2 h)
python scripts/paper_numbers.py           # -> data/numbers_lodestar.tex, with the DR4 claims checked
```

**How the comparison is made.** DR4 sources are linked to the census identifiers through
the cross-release neighbourhood table (`gaiadr4_complements.all_dr_neighbourhood`, from the
[ARI Heidelberg TAP mirror](https://gaia.ari.uni-heidelberg.de/tap); on release day the ESA
archive refused anonymous jobs). Configuration, selections, group memberships and seeds are
those of the DR3 run; only the astrometry changes. Every comparison is on **identical stars**:

* DR4 cuts — RUWE < 1.4, ϖ/σ > 10 (Sco-Cen) or the Orion selection, no `unreliable_astrometry` flag.
* Stars whose distance moved **> 5σ between releases are dropped from both** — 1.6% in
  Sco-Cen. Their identifications are secure (sub-mas, mostly the same `source_id`); they
  are real revisions, plausibly binaries. Left in, a handful of them makes a group look
  hundreds of parsecs deep.
* Sco-Cen at DR3 is still the published SigMA posteriors; at DR4 it is 1/ϖ along the DR4
  direction. Orion uses catalogue parallaxes in both releases.

### Sco-Cen (9 111 common stars)

| | DR3 | DR4 |
|---|---|---|
| median σ_d | 0.78 pc | **0.47 pc** |
| detected in 3D | 4 916 (54.0%) | 4 912 (53.9%) |
| found only with depth | 1 903 | 1 875 |
| detections with stability > 0.9 / < 0.5 | 4 180 / 120 | **4 446 / 61** |
| median 68% width of Λ\* | 0.45 | **0.33** |
| LOS alignment excess (95%) | −0.034 [−0.068, −0.002] | −0.034 [−0.063, −0.001] |
| groups resolved in depth | 30 / 33 | **33 / 33** |

* **Detection was already settled at DR3.** 94.5% of stars get the same verdict; the
  SigMA groups >50% detected go 19 → 18 only because US/ρ Sco sits on the line (50.6% → 49.4%).
* **What DR4 buys is confidence:** unstable detections halve, credible intervals narrow by a quarter.
* **Group depths:** CrA-Main, μ Sco and Chamaeleon-2 — whose DR3 intervals reached zero —
  are now resolved. No DR3-resolved group is lost, and depths resolved in both releases agree
  within their intervals (σ Cen 14.5 → 14.6 pc). The DR3 depths stand.
* **Precision gain ×1.63** against ×1.34 forecast — but the DR3 σ here is the SigMA posterior
  width, not the catalogue `parallax_error`; Orion is the clean test of the model.

### Sco-Cen core splitting (`scripts/core_split_test.py`)

At DR3, 2 pc single-linkage on the detections splits 8 SigMA groups into ≥ 2 cores of
≥ 15 stars; SigMA's own mode-merging had kept each as one group. The test asks whether
a **single smooth component** — the group's own mean and error-deconvolved covariance,
drawn as a Gaussian and as a uniform ellipsoid — put through the same pipeline (members'
real parallax errors, LODESTAR on the full field, same linking) produces a second core as
large as the observed one. 100 realizations per group, null and release; a split counts if
it is significant under **both** nulls after Benjamini–Hochberg across the 10 groups that
split in either release on the common stars.

| group | cores DR3 | cores DR4 | significant |
|---|---|---|---|
| σ Cen | 99, 51, 45, 16 | 103, 61, 37, 15 | **DR3 and DR4** |
| ν Cen | 59, 29 | 47, 23, 17 | **DR3 and DR4** |
| φ Lup | 28, 20, 15 | 25, 19, 18 | **DR3 and DR4** |
| Antares | 73, 29 | 84, 26 | **DR3 and DR4** |
| β Sco | 64, 18 | 52, 22, 20 | **DR4** |
| δ Sco | 306, 17 | 336 | no |
| σ Sco | 171 | 159, 22 | no |
| Acrux | 89, 15 | 103, 16 | no |
| CrA-North | 40, 18 | 72 | no |
| Chamaeleon-1 | 80 | 50, 30 | no (Gaussian null only, at DR4) |

* **Four splits are real in both releases:** no null realization of either shape reaches
  their second core (p at the 1/101 floor). β Sco joins them at DR4, as a real split
  should once the errors fall; nothing significant at DR3 loses significance at DR4.
* **The others are what one smooth group does:** the Gaussian null splits δ Sco, σ Sco and
  Acrux in 31–70% of realizations. For those, SigMA's merging stands.
* The run takes ~2 h on 4 cores and resumes from `data/core_split_cache.json`.

### Orion (4 870 common stars)

DR4 counterparts for 5 957 of 6 159 Zari+18 stars; DR3 astrometry for the same `source_id`s
from GAVO's `gaia.dr3lite` (the ESA archive was still refusing anonymous jobs and the
VizieR mirrors timed out). Groups are defined once, on the DR3 stable detections, and
reused unchanged at DR4.

| | DR3 | DR4 |
|---|---|---|
| median σ_d | 6.02 pc | **4.39 pc** |
| detected in 3D | 1 988 (40.8%) | 2 061 (42.3%) |
| found only with depth | 786 | 835 |
| detections with stability > 0.9 / < 0.5 | 1 195 / 115 | **1 428 / 81** |
| median 68% width of Λ\* | 0.98 | 0.90 |
| LOS alignment excess (95%) | +0.033 [−0.025, +0.078] | +0.031 [−0.026, +0.084] |
| groups resolved in depth | 2 / 6 | **5 / 6** |

| group (N) | DR3 depth, 95% | DR4 depth, 95% | DR4 − tentative bias |
|---|---|---|---|
| 25 Ori/OB1a (1 033) | 6.0 [5.5, 6.7] | 7.9 [7.4, 8.7] | 7.5 |
| ONC (356) | 7.6 [6.5, 9.0] | 10.1 [9.0, 11.4] | 9.6 |
| λ Ori (188) | 2.0 [0, 4.1] | **4.1** [2.8, 5.5] | 3.8 |
| σ Ori (170) | 0 [0, 1.5] | **4.4** [3.0, 5.7] | 4.2 |
| Monoceros (28) | 0 [0, 0] | **3.8** [1.6, 5.1] | 3.7 |

(The sixth group is a 29-star λ Ori fragment that single-linkage splits off on the common
stars; it is unresolved in every release.)

* **Precision gain ×1.42 in parallax, ×2.23 in proper motion** against ×1.34 / ×2.37
  forecast — this is the clean test of ESA's model (catalogue errors in both releases), and
  it holds to 6%.
* **Detection and LOS behave as in Sco-Cen:** 91.3% same verdict, unstable detections
  fall, LOS excess unchanged and consistent with zero.
* **The two test cases are now resolved:** λ Ori and σ Ori both have measurable depth at
  DR4, as does Monoceros. No DR3-resolved group is lost.
* **But the depths are not consistent between releases.** The ONC and 25 Ori/OB1a come out
  *deeper* at DR4 than their DR3 95% intervals allow. This is not a deconvolution artefact:
  the ONC's *observed* line-of-sight spread rises (10.2 → 11.3 pc) while the error it is
  corrected for falls (6.7 → 5.0 pc). With correct errors in both releases the observed
  spread should have fallen. Either DR3 errors were too large in this field (DR3 depths
  too low) or DR4 errors are too small (DR4 depths too high). The releases share epochs,
  so comparing them cannot tell which; across the whole sample the DR4−DR3 parallax
  differences scatter *less* than the combined errors, so it is not a global DR4
  underestimate.
* **Zero-point:** DR4 parallaxes are smaller than DR3 by a median 40 µas, close to DR4's
  `tentative_parallax_bias` (−65 µas median, near-constant over the field) less the DR3
  zero-point. Subtracting the tentative bias shifts the distance scale but barely changes
  the depths — it cannot explain a change in spread.
* **What holds in both releases** is the ordering: ONC and 25 Ori are deepest; λ Ori,
  σ Ori and Monoceros shallower. Absolute Orion depths need an independent calibration of
  the parallax errors (e.g. VLBI parallaxes in the ONC) before either release is believed.

### Carina

Not rerun. Depth stays out of reach (σ_d ≈ 330 pc at G = 17); the DR4 gain is kinematic
(σ_v 0.85 → 0.36 km/s). DR4 does make it possible to crossmatch directly instead of using
the performance model — see `lodestar.regions.CARINA.notes`.

### The forecast, for reference

```bash
python scripts/dr4_readiness.py           # all three
python scripts/dr4_readiness.py orion     # just one
```

Depth costs the parallax error and buys separation of chance superpositions.
**Two ratios matter and they do not move together:**

* `σ_d / field_depth` — does depth help *detection*? On synthetic fields 3D still wins
  at σ_d = 9.7 pc in a 300 pc deep field, while in a 40 pc shell 2D takes over between
  σ_d = 2.1 and 5.4 pc.
* `σ_d / structure_size` — are the recovered depths *real*? Above ~1 a group's depth is
  dominated by its own error bar and line-of-sight elongation is instrumental.

The forecast used [ESA's published performance model](https://www.cosmos.esa.int/web/gaia/science-performance)
(`lodestar.gaia_perf`): parallax ×1.34 (T-factor 0.749), proper motion ×2.37
(0.96 / (0.54 × 0.749)). `lodestar.dr4.DR4_PARALLAX_GAIN` / `DR4_PM_GAIN` remain the model
values; the measured gains are in `data/results_dr4.json`.

| region | σ_d DR3→DR4 (forecast) | σ_v DR3→DR4 (forecast) | what DR4 was expected to change |
|---|---|---|---|
| Sco-Cen | 1.01 → 0.76 pc | 0.02 → 0.01 km/s | core-splitting in 8 SigMA groups becomes testable |
| Orion | 6.06 → 4.54 pc | 0.07 → 0.03 km/s | σ_d/size 1.51 → 1.13: closer to resolved, not there |
| Carina (G = 17) | 438 → 328 pc | 0.85 → **0.36** km/s | depth stays hopeless; the gain is **kinematic** |

For Carina, the sub-km/s proper motions allow the NW/SE comparison to be repeated in
velocity space — the question Buckner et al. explicitly defer ("in the absence of kinematic
data we refrain from drawing any conclusions as to the physical origin"). Two cautions:
young clusters typically expand at ~0.5 km/s with a radial gradient (Kuhn et al. 2019) — a
bulk velocity gradient is to a velocity-space statistic what the density gradient was to
INDICATE, and must be modelled out first; and the membership should start from the Gaia DR3
census of Göppl & Preibisch (2025).

## Results

These are the Gaia DR3 runs. How each result moves at DR4 is in [Gaia DR4](#gaia-dr4).

### Sco-Cen and Orion in 3D (`scripts/run_3d_extended.py`)

The two regions differ by a factor six in depth precision while containing
structures of comparable size, which is what makes the comparison informative.

| | Sco-Cen | Orion |
|---|---|---|
| n | 13 103 (SigMA) | 5 512 (Zari+18 / DR3) |
| d | 54–243 pc | 250–521 pc |
| σ_d | 1.01 pc | 5.97 pc |
| detected (3D) | 51.9% — a lower limit, ladder saturates | 40.1% |
| **3D vs 2D** | 6796 vs 5409; **2299 found only with depth**, 912 only without | 2208 vs 1609; **925 only with depth**, 326 only without |
| LOS alignment excess (95% CI) | −0.029 [−0.058, +0.004] | +0.038 [−0.024, +0.083] |
| **groups resolved in depth** (per-star errors, systematics) | **31 / 36** | **2 / 5** |
| Λ\* vs distance | r = +0.024 | r = −0.035 |

**The line-of-sight alignment test does not answer the depth question** (corrected
in v0.3; `scripts/depth_diagnostic.py`). With a sky-block bootstrap neither excess
differs from zero at 95%. On mocks of known truth its sign does not separate radial
from transverse filaments; what drives it positive is structures superposed at
different distances along the same sightlines. Earlier versions of this README
read Orion's positive excess as parallax smearing — that reading is withdrawn.

**Group depths** are the test instead: dispersion along the group's line of sight,
minus the members' *mean* σ_d² (not the square of the median, which understates it
when the errors have a tail), with a member bootstrap and a Monte Carlo over Gaia
parallax systematics (15 μas zero point, ±10 μas magnitude term, 10 μas correlated
field). Resolved = intrinsic variance > 0 at 97.5%.

| Orion group | observed | rms σ_d | intrinsic | 95% |
|---|---|---|---|---|
| ONC | 10.2 pc | 6.7 | **7.6 pc** | 6.5–8.6 |
| 25 Ori/OB1a | 8.5 | 6.2 | **5.8** | 5.3–6.5 |
| λ Ori | 7.8 | 7.3 | 2.7 | 0–4.5, not resolved |
| σ Ori | 8.1 | 8.2 | 0.0 | < 3.7, not resolved |
| Monoceros | 4.4 | 5.3 | 0.0 | < 0.8, not resolved |

Recovery is by detection rate per published group, from positions only:
ρ Oph/L1688 92.5%, Acrux 81.5%, δ Sco 78.1%, CrA-North 70.9%, β Sco 68.8%.
18/37 SigMA groups have >50% of members detected. **Scorpio-Body (373 members)
has 0.5%** — a kinematic selection that is not a local overdensity at any scale
tested; that says nothing about whether its members share an origin.

### Carina in projection (`scripts/run_carina.py`)

At 2.35 kpc, σ_d ≈ 440 pc at G = 17 against 1–5 pc structures: no 3D problem here at DR3.
Reconstructing the Fig. 5 boxes (NW = Tr14/15/16, SE = Treasure Chest +
Bochum 11; they do **not** tile the field — 412 stars, 15%, fall in neither):

| | NW | SE | raw gap | density-matched |
|---|---|---|---|---|
| INDICATE | 51.2% | 12.5% | +38.7 | **+2.0** (5.3% survives) |
| LODESTAR | 43.0% | 25.6% | +17.4 | −14.1 |

**The raw LODESTAR gap depends on `k_bg`** — +0.6 at k_bg 400 up to +42.7 at
2400, where a near-global reference reproduces INDICATE's — so it measures the reference
scale. **The density-matched gap is the robust quantity: between −14.9 and +5.7
at every k_bg tested**, against +38.7 published.

The NW is 2.5× denser (11.80 vs 4.81 pc⁻²). Sub-cluster P (151 stars) is **not** a field
fluctuation as suggested — detected at every k_bg (16.6–33.8%); S (23) is marginal, vanishing
with the most global reference (at the k_bg used, 33.8% of P and 21.7% of S are detected).
R and F are confirmed as fluctuations at every k_bg. The OB result is fully robust (56.0% vs
33.7%, OR 2.50, Fisher p = 3.5e-7; OR 2.37–2.82 across k_bg), holding within NW and within
SE separately.

## Figures

```bash
python scripts/run_3d_extended.py   # writes data/results_3d.json
python scripts/export_3d.py         # writes data/scocen_3d.json, data/orion_3d.json (for fig10)
python scripts/paper_figures.py     # writes figures/fig1..fig10 as PDF + PNG
```

Every number in the figures and in the manuscript is read from the result
tables or from `results_3d.json`; none is transcribed by hand.

| figure | content |
|---|---|
| `fig1_calibration` | Poisson null, pure gradient, field-of-view dependence |
| `fig2_scocen` | Sco-Cen XY/XZ coloured by Λ\*, per-SigMA-group detection rate |
| `fig3_orion` | Orion sky and distance views, 3D vs 2D detections |
| `fig4_depths` | observed vs deconvolved group depths, both regions |
| `fig5_los` | line-of-sight alignment vs scrambled control |
| `fig6_carina` | NW−SE gap vs local density, raw and matched |
| `fig7_dr4` | σ_d and σ_v, DR3 → DR4: forecast bars, measured DR4 markers |
| `fig8_comparison` | LODESTAR against the other methods: nulls, recovery and Carina |
| `fig9_nullcal` | calibration of the complete procedure (`scripts/null_calibration.py`) |
| `fig10_cube` | Sco-Cen and Orion at DR4 in a 3D box, detected stars coloured by Λ\* |
| `orion_3d_dr3_dr4.gif` | the animation at the top: Orion's common stars, DR3 → DR4, from `export_3d.py`'s data |

## Comparison with other methods

```bash
pip install -e '.[compare]'
git clone https://github.com/martaGG/S2D2 /somewhere/S2D2   # not vendored: no licence file
export S2D2_PATH=/somewhere/S2D2
python scripts/validate_s2d2.py        # our S2D2 driver == S2D2's own classes, to machine precision
python scripts/compare_methods.py      # -> data/results_compare.json   (~2 min)
python scripts/scale_combination.py    # -> data/results_scales.json
python scripts/rule_comparison.py      # both rules, every paper number -> data/results_rules.json
```

`scripts/baselines.py` implements every comparator once: the naive k-NN contrast
(Casertano & Hut 1985; Schmeja 2011), a fixed-grid background in the style of CANDiSC's
nearest-neighbour component (Obasi et al. 2026; reimplemented from the paper, whose code is
not public) and its global 1×1 limit, HDBSCAN (scikit-learn), S2D2 (González et al. 2021,
driven through S2D2's own `auxFuncts`, with only its O(N³) MST replaced), and the region-level
Q, Λ_MSR and Σ_LDR.

What it shows:

* **Pure 3.1× ramp, no structure** — LODESTAR 0.00%; INDICATE 7.4% (15% of the dense
  quarter); HDBSCAN 88–96%. S2D2 declines to run (Q = 0.73 ≥ 0.7), which is correct.
* **Clusters on a ramp** — LODESTAR has the best F1 (87.2%; INDICATE 74.6%).
* **3D Sco-Cen-like benchmark** — **INDICATE wins at the k_bg used** (F1 93.3% vs 90.6%): with very
  high-contrast clusters over a smooth background a global reference is near-ideal. The
  cause is measured (`scripts/why_indicate_wins.py`): LODESTAR's reference is right for
  background stars but 1.4–5.7× too high for cluster members, whose neighbours' radii
  are shortened by the same cluster, so outskirts at 2–2.5σ are missed (78% vs 98%).
  With the true background it recovers 99.4% of members. Raising `k_bg` to
  8000 gives F1 93.6%, level with INDICATE, nulls still clean — but the same move
  costs 8 points on the 2D gradient benchmark and makes a bare ramp produce false
  detections. INDICATE has no setting that recovers the gradient case.
* **Carina** — *every* method's raw NW/SE gap vanishes or reverses at matched density,
  including S2D2 (+11.8 → +0.5), whose significance also uses one global density. The Carina
  conclusion does not depend on LODESTAR.
* **Raw HDBSCAN is not a significance method**: it assigns 47–62% of a Poisson field to
  clusters. Hunt & Reffert prune its output with a density test and a CMD classifier.
* **S2D2's Q gate** also declines a field that is 10% clusters (Q ≈ 0.71); forced past it,
  its completeness is 24–30%.

**Scale combination (v0.2).** Up to v0.1, `any_detected` ORed four separately
BH-controlled scales, which does not correct for the four looks per object: on
69 Poisson fields (2D and 3D, n = 2000–32 000) it returned discoveries in
3 (up to 5 stars). The default is now **Bonferroni across scales, then one
BH over objects** (`lodestar(..., combine="bonferroni")`): **0 of 69** fields, at equal or
slightly better F1. `combine="or"` reproduces v0.1 exactly. `scripts/rule_comparison.py`
applies both rules to the same p-values for every number in the paper
(→ `data/results_rules.json`, and Appendix A); no conclusion changes.

## Choosing the parameters

Chosen by measurement, not by argument. Every candidate was scored on matched 3D
Poisson nulls (n = 13 103, 5 realisations, q = 0.01) **and** on synthetic fields with
known truth:

| config | false disc. (mean / max) | completeness | purity | F1 |
|---|---|---|---|---|
| **qref = 0.75, k ≤ 32** | **0.0 / 0** | **90.1%** | 91.4% | **90.7%** |
| qref = 0.75, k ≤ 48 | 0.0 / 0 | 91.7% | 89.4% | 90.6% |
| qref = 0.75, k ≤ 64 | 1.4 / 7 | 92.6% | 87.6% | 90.0% |
| qref = 0.60, k ≤ 64 | 1.0 / 5 | 76.6% | 92.0% | 83.6% |
| qref = 0.50, k ≤ 32 | 0.0 / 0 | 54.7% | 95.4% | 69.6% |
| qref = 0.50, k ≤ 128 | 4.0 / 20 | 67.3% | 92.9% | 78.1% |

**`k = (4, 8, 16, 32)`, `qref = 0.75` has the best F1 with no false discoveries** and is
the default. With the per-object rule `k ≤ 48` is equally clean and essentially tied;
from `k ≤ 64` false discoveries return even with the correction, so at large k they come
from the tail of the reference estimate, not only from multiplicity.
(`scripts/rule_comparison.py` regenerates this table; under `combine="or"` it reproduces the
v0.1 table exactly.)

* **`k_bg`** — the one parameter that needs thought: it sets **how local the reference is**.
  It must comfortably exceed the *combined* membership of the structures that share an
  object's neighbourhood — not only the richest (the old `2.5 × N_richest` rule is too weak
  when several rich groups sit together). Beyond that it is a dial: a smooth background
  favours a larger, more global value; one that varies on the scale of the structures, a
  smaller one (`scripts/kbg_dial.py`). How much the real-region results move with it is
  in `scripts/kbg_sensitivity.py` and Appendix B of the paper.
* **`qref`** — 0.75. The median (0.5) is more conservative and gives higher purity,
  but a rich cluster filling half its own background neighbourhood then suppresses
  its own contrast: completeness on the *richest* cluster falls from 85.9% to 44.0%.

### Things this cost me, recorded so they are not repeated

1. **Tail ratios are not the decision variable.** At qref = 0.75 the tail runs ~3×
   hot at α = 10⁻³ for k = 32, which looks alarming; it produces no false
   discoveries under BH, because BH tests at p ≈ q·i/n ≈ 10⁻⁶ where the tail is
   fine. Judge a configuration on realised FDR and F1, not on a tail ratio at a
   threshold nobody uses.
2. **One null realisation is not a calibration.** A single Poisson field said the
   k ≤ 128 configuration gave 0 false discoveries; five realisations gave a mean of
   11 and a worst case of 55 (v0.1 rule). The same mistake hid the scale-combination
   problem: one 2D field of 8000 points showed nothing under the v0.1 rule, which on
   69 fields returned discoveries in 3.

### Ladder truncation

In Sco-Cen 63% of stars are most significant at k = 32, the top of the
ladder. That is real: the structures are larger than anything the calibrated range
can test, so **the detection counts and `r_star` are lower limits**. Extending to
k ≤ 48 — calibrated under the per-object rule — lowers the saturation only to
60% (detected 51.9% → 55.4%); beyond 48 false discoveries return. Report the
saturation (`res.saturated`) and the lower limit.

## Limitations, stated plainly

1. **Only the overdensity tail is calibrated.** The upper tail runs 3–19× hot at
   α < 0.01. Do not use `p > 1-α` to claim voids without separate calibration.
   The negative gaps in the Carina table mean "no detection", not measured underdensity.
2. **Λ is a contrast against the local background.** A sample that is one structure
   with nothing around it has, correctly, no contrast. Feed it the region, not the cluster.
3. **`k_star` is not a physical scale.** It is the scale of maximum *detectability*,
   which grows with richness. The interpretable quantity is `r_star` compared *at fixed k*.
4. **`los_alignment` is descriptive only.** It has no universal baseline (a uniform box
   at 400 pc gives 0.47, a uniform shell around the Sun 0.27), its sign does not separate
   radial from transverse structure, and it responds to superposition along the line of
   sight. Do not use it to decide whether depth is real; use group depths with
   propagated errors.
5. **Survey edges.** Without a window the reference is biased just inside a boundary.
   Pass the window whenever it is known, especially in 3D with large `k_bg`.
6. **The Carina NW/SE boxes are reconstructed**, not published. See
   `lodestar.carina` — the error is in the conservative direction.

## An application: discs and local density — environment or formation history?

Do protoplanetary discs depend on the local density of young stars, and if they seem to, is
that the environment or a record of how the region formed? With Λ\* measured in 3D from DR4
and infrared disc censuses, comparing stars only within the same group, colour and
brightness:

- **Upper Scorpius:** no effect (0.99 [0.88, 1.12] per unit Λ\*).
- **Orion:** fewer discs towards the dense parts of the groups (0.62 [0.48, 0.80]),
  robust to every confounder tested, but **not caused by encounters**: densities are two
  orders of magnitude too low, also when the groups are traced back with DR4 motions.
- **A substantial part of it is formation history:** in 25 Ori and the ONC the dense parts
  are older, kinematically cold populations with almost no discs; population membership
  alone accounts for about a third of the effect. A weaker association remains within the
  populations, not removed by spectroscopic ages, and its physical origin is not
  established.

So the spatial distribution of discs in a young association is not necessarily a direct
tracer of its present-day environment.

The full account, step by step with scripts and results, is in
[`docs/disc_environment.md`](docs/disc_environment.md); the paper's numbers are in
`data/numbers_disc.tex`.

## Layout

```
src/lodestar/
  lodestar.py     the statistic
  indicate.py     vectorised re-implementation of INDICATE, verified against the
                  published Appendix A calibration and against Table 2 of the Carina paper
  regions.py      the three regions: selection, configuration, measured DR3 precision
  dr4.py          DR4 forecast -- detection vs shape-fidelity ratios
  gaia_perf.py    ESA's published Gaia performance model, sigma(G, release)
  carina.py       the Fig. 5 NW/SE box reconstruction (single source of truth)
  paths.py        data locations (override with $LODESTAR_DATA)

scripts/
  run_3d_extended.py         the 3D exercise, symmetric across both regions:
                             2D-vs-3D, measured LOS control, deconvolved depths,
                             contrast-vs-distance -> data/results_3d.json
  paper_figures.py           the manuscript figures
  baselines.py               every comparison method, implemented once
  compare_methods.py         LODESTAR vs INDICATE, k-NN, grid, HDBSCAN, S2D2; Q/MSR/LDR
  validate_s2d2.py           checks our S2D2 driver against S2D2's own classes
  scale_combination.py       how the four scales should be combined
  rule_comparison.py         the v0.1 and v0.2 rules side by side on every paper number
  paper_numbers.py           writes the paper's numbers.tex; asserts the claims the text makes
  why_indicate_wins.py       3D benchmark: reference bias, oracle, candidate fixes
  reference_fix.py           qref 0.85, clipped reference, Lambda >= 1 cut, with guards
  kbg_dial.py                k_bg as the local/global dial on both benchmarks
  kbg_sensitivity.py         real-region results against k_bg (paper Appendix B)
  profile_lodestar.py        where lodestar() spends time and memory, and how it scales
  bench_reference.py         the chunked, threaded reference against the v0.2 one
  bench_vs_indicate.py       speed and memory against INDICATE, original and vectorised
  dr4_readiness.py           DR4 forecast + per-region plan
  dr4_compare.py             DR3 vs DR4 on identical stars -> data/results_dr4.json
  core_split_test.py         Sco-Cen core splitting against a single smooth component
  run_carina.py              Buckner+2019 conclusions tested one by one
  run_scocen.py, run_orion.py   the per-region 3D runs
  figures.py                 exploratory 12-panel dashboard (superseded by
                             paper_figures.py, kept as a quick overview)
  nwse_boxes.py              NW/SE box margin sensitivity
  fit_boundary.py            the superseded straight-line reconstruction
  is_3d_worth_it.py          the measured 2D/3D crossover
  validate.py, power.py, benchmark.py, config_compare.py
  scocen_followup.py         substructure inside the SigMA groups
  05_reproduce_table2.py, 06_solve_area.py, 07_table2_final.py   the reproduction
  08_ipos_iv.py              position vs velocity space (needs the Gaia crossmatch)
  export_3d.py               per-star 3D positions and Λ* at DR3 and DR4 (fig10, animation)
  disc_*.py, wise_discs.py   the disc study, steps 1-19 (docs/disc_environment.md);
                             disc_paper_numbers.py -> data/numbers_disc.tex,
                             disc_figures.py -> figures/disc_*.pdf
  fetch/                     catalogue retrieval (TAP)

tests/
  test_reference.py          the fast reference is bit-identical to the plain one,
                             whatever the chunk size or thread count (`pytest tests/`)
  test_window.py             the border-corrected reference (lodestar.window)

data/       small catalogues, committed; the large ones are fetched
docs/
  disc_environment.md        the disc study: question, data, method, pipeline, results
```

### Numbers for the papers

Every number in the two papers is a LaTeX macro written here from the result files in
`data/`, by a script that also fails loudly if a claim the text makes no longer holds:

```bash
python scripts/paper_numbers.py       # LODESTAR paper      -> data/numbers_lodestar.tex
python scripts/disc_paper_numbers.py  # discs and density   -> data/numbers_disc.tex
python scripts/paper_figures.py       # LODESTAR figures    -> figures/
python scripts/disc_figures.py        # disc figures        -> figures/disc_*.pdf
```

If a manuscript checkout is present (the directory in `LODESTAR_PAPER`), the two scripts also
copy the macros there.

### Data

`data/` ships the Carina catalogues, so `scripts/run_carina.py` works from a fresh
clone. The Sco-Cen and Orion catalogues are several MB and are **not** committed —
regenerate them with `scripts/fetch/10_fetch_regions.py` and
`scripts/fetch/11_orion_dr3.py` before running `run_scocen.py` / `run_orion.py`,
and `scripts/fetch/12_fetch_dr4.py` before `dr4_compare.py`.

Run scripts with the package importable:

```bash
pip install -e .        # then scripts work from anywhere
# or
PYTHONPATH=src python scripts/run_carina.py
```

## Licence

MIT. See [LICENSE](LICENSE).
