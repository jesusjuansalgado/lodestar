# LODESTAR

**LO**cal **D**ensity **E**xcess **ST**atistic with **A**strometric **R**esampling

A per-object indicator of spatial association for 2D/3D point sets, built to replace
INDICATE (Buckner et al. 2019, A&A 622, A184) in applications where the reference
level, the measurement errors, or the number of objects tested actually matter.

The accompanying manuscript is in [`paper/`](paper/).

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

Under a locally Poisson null the enclosed volume `V_D·r_k^D` is Gamma(k, 1/λ)
distributed (Slivnyak/Palm), so `u ~ Gamma(k,1)` and `p` is an exact one-sided
p-value for overdensity. **Λ = 0** means "as dense as the local background",
**Λ = 3** means eight times denser.

The reference is built from the object's own neighbours using the *same* estimator,
so the survey footprint, holes, gradients and edges affect object and reference
identically and cancel. There is no bounding box, no lattice and no mask.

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
| significance | one global "mean + 3σ vs random" | exact per-object p-value, Benjamini–Hochberg FDR |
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
definition alone.

```python
from lodestar import REGIONS, readiness, forecast_table
print(forecast_table())
```

| region | d | n | σ_d (DR3) | dimensionality at DR3 |
|---|---|---|---|---|
| Sco-Cen | 140 pc | 13 103 | 1.01 pc | 3D, depth real |
| Orion | 361 pc | 5 512 | 5.97 pc | 3D detection, depths unresolved |
| Carina | 2.35 kpc | 2 790 | ~440 pc (G = 17) | 2D only |

> Carina's DR3 σ values are **assumed, not measured** — the Gaia crossmatch for that
> field has not been run. They come from ESA's performance model at G = 17
> (`lodestar.gaia_perf`), which reproduces Orion's measured σ_ϖ to 2%.
> See `lodestar.regions.CARINA.notes`.

## Gaia DR4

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

Orion is the case that separates them: detection ratio 0.02, shape ratio 1.51. Reporting
one verdict would hide exactly the distinction that matters.

DR4 is due **2 December 2026** and rests on 66 months against DR3's 34. The gains come
from [ESA's published performance model](https://www.cosmos.esa.int/web/gaia/science-performance)
(`lodestar.gaia_perf`): parallax ×1.34 (T-factor 0.749), proper motion ×2.37
(0.96 / (0.54 × 0.749)). The naive T^-1/2 and T^-3/2 scalings would give 1.39 and 2.70,
the proper-motion one ~14% optimistic. Override `lodestar.dr4.DR4_PARALLAX_GAIN` /
`DR4_PM_GAIN` once DR4 error bars can be measured.

These are statistical errors only. The parallax zero-point (Lindegren et al. 2021) varies
by a few tens of µas with magnitude and colour; 10 µas is 1.3 pc at Orion's distance,
comparable to the smallest deconvolved depths. At DR4 that systematic, not the noise,
sets the floor on differential depth.

| region | σ_d DR3→DR4 | σ_v DR3→DR4 | what DR4 changes |
|---|---|---|---|
| Sco-Cen | 1.01 → 0.76 pc | 0.02 → 0.01 km/s | core-splitting in 8 SigMA groups becomes testable |
| Orion | 6.06 → 4.54 pc | 0.07 → 0.03 km/s | **the region that changes most** — σ_d/size 1.51 → 1.13: closer to resolved, not there |
| Carina (G = 17) | 438 → 328 pc | 0.85 → **0.36** km/s | depth stays hopeless; the gain is **kinematic** |

For Carina, do not attempt a 3D run at DR4. The sub-km/s proper motions instead allow the
NW/SE comparison to be repeated in velocity space — the question Buckner et al. explicitly
defer ("in the absence of kinematic data we refrain from drawing any conclusions as to the
physical origin"). Two cautions: young clusters typically expand at ~0.5 km/s with a
radial gradient (Kuhn et al. 2019) — a bulk velocity gradient is to a velocity-space
statistic what the density gradient was to INDICATE, and must be modelled out first; and
the membership should start from the Gaia DR3 census of Göppl & Preibisch (2025).

## Results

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
| **LOS alignment** | 0.552 vs **0.581** scrambled control → **−0.029** | 0.672 vs **0.635** control → **+0.037** |
| **groups resolved in depth** | **36 / 36** | **4 / 5** |
| Λ\* vs distance | r = +0.024 | r = −0.035 |

**The line-of-sight test is the key one.** Permuting distances among the objects
destroys real depth structure while preserving the error distribution, so the
excess over that control isolates the instrumental part. Sco-Cen sits *below*
its control — genuine resolved 3D structure. Orion sits *above* it — the
signature of parallax smearing. The control is measured, not assumed; there is
no universal baseline (a uniform box at 400 pc gives 0.47, a uniform shell
around the Sun 0.27).

**Deconvolved group depths.** Removing σ_d in quadrature barely moves Sco-Cen
(σ Cen 14.9 pc with σ_d = 0.5) but transforms Orion:

| Orion group | observed | σ_d | intrinsic |
|---|---|---|---|
| ONC | 10.2 pc | 5.8 | **8.3 pc** |
| 25 Ori/OB1a | 8.5 | 5.5 | 6.5 |
| λ Ori | 7.8 | 6.4 | 4.5 |
| σ Ori | 8.1 | 7.9 | **1.8** |
| Monoceros | 4.4 | 4.8 | **0.0 — unresolved** |

Recovery is by detection rate per published group, from positions only:
ρ Oph/L1688 92.5%, Acrux 81.5%, δ Sco 78.1%, CrA-North 70.9%, β Sco 68.8%.
18/37 SigMA groups have >50% of members detected. **Scorpio-Body (373 members)
has 0.5%** — a real kinematic selection that is not a local density structure.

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
python scripts/paper_figures.py     # writes figures/fig1..fig7 as PDF + PNG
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
| `fig7_dr4` | σ_d and σ_v, DR3 → DR4 |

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
4. **`los_alignment` has no universal baseline.** A uniform box at 400 pc gives 0.47 but a
   uniform shell around the Sun gives 0.27, because volume grows as r². Always compare
   against `los_alignment_control`.
5. **The Carina NW/SE boxes are reconstructed**, not published. See
   `lodestar.carina` — the error is in the conservative direction.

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
  paper_numbers.py           writes paper/numbers.tex; asserts the claims the text makes
  why_indicate_wins.py       3D benchmark: reference bias, oracle, candidate fixes
  reference_fix.py           qref 0.85, clipped reference, Lambda >= 1 cut, with guards
  kbg_dial.py                k_bg as the local/global dial on both benchmarks
  kbg_sensitivity.py         real-region results against k_bg (paper Appendix B)
  profile_lodestar.py        where lodestar() spends time and memory, and how it scales
  bench_reference.py         the chunked, threaded reference against the v0.2 one
  bench_vs_indicate.py       speed and memory against INDICATE, original and vectorised

tests/
  test_reference.py          the fast reference is bit-identical to the plain one,
                             whatever the chunk size or thread count (`pytest tests/`)
  dr4_readiness.py           DR4 forecast + per-region plan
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
  fetch/                     catalogue retrieval (TAP)

data/       small catalogues, committed; the large ones are fetched
paper/      the A&A manuscript (numbers.tex is generated; see below)
```

### Building the manuscript

```bash
cd paper
make            # the real A&A layout (aa.cls v9.4)
make preview    # article-class preview, no A&A files needed
```

`make` needs three files from the official A&A macro package v9.4 (March 2026) —
`aa.cls`, `aa.bst`, `linenoaa.sty` — from `macro-latex-aa.zip` on
[aanda.org](https://www.aanda.org/for-authors/latex-issues/texnical-background-information).
They are copyright EDP Sciences, "all rights reserved", so they are **gitignored and never
committed**; drop them into `paper/`. The Makefile checks each against the SHA-256 of the
official v9.4 file and refuses anything else.

Every pipeline number in the text is a macro from `paper/numbers.tex`, written by
`scripts/paper_numbers.py`. After re-running the pipeline (e.g. on Gaia DR4), re-run that
script and rebuild; it fails loudly if a claim the prose makes no longer holds.

### Data

`data/` ships the Carina catalogues, so `scripts/run_carina.py` works from a fresh
clone. The Sco-Cen and Orion catalogues are several MB and are **not** committed —
regenerate them with `scripts/fetch/10_fetch_regions.py` and
`scripts/fetch/11_orion_dr3.py` before running `run_scocen.py` / `run_orion.py`.

Run scripts with the package importable:

```bash
pip install -e .        # then scripts work from anywhere
# or
PYTHONPATH=src python scripts/run_carina.py
```

## Licence

MIT. See [LICENSE](LICENSE).
