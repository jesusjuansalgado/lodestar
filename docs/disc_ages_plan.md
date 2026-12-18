# Subgroup ages on several model scales: plan, written before the ages are computed

The disk study tests whether disk fractions follow the ages of subgroups or their stellar density.
Its ages come from three literature scales (Kounkel et al. 2018 in Orion, Ratzenböck et al. 2023b
in Sco-Cen, Krolikowski et al. 2021 in Taurus), and isochrone ages of 1–20 Myr populations change
by factors of 1.5–3 between model families (e.g. Pérez Paolino et al. 2026; Towner et al. 2026).
This plan fixes how the subgroup ages are recomputed on several model scales with one method, how
the method is validated, and which existing results must hold on every scale. It was committed
before any new age was computed.

## Model sets

Grids from `scripts/isochrones_fetch.py`, in `data/isochrones/` (sources and checksums in
`provenance.json`), all at solar metallicity:

| set | grid | passbands |
|---|---|---|
| P | PARSEC v1.2S | Gaia DR4 |
| B | BHAC15 | Gaia (DR2 era; not stated in the file) |
| S0 | SPOTS, unspotted | Gaia (DR2 era) |
| S34, S51 | SPOTS, spot filling factors 0.34 and 0.51 | Gaia (DR2 era) |

The spotted SPOTS models stand in for magnetic models (Feiden 2016), whose grids are not used:
spots and magnetic inhibition of convection both make young low-mass stars look younger in the
HR diagram, so S34 and S51 give the older end of the plausible age scale. The empirical colour
corrections of Wang et al. (2024) are not applied in this pass.

## Subgroups

- Sco-Cen: the SigMA clusters of Ratzenböck et al. (2023a), with the membership used in
  `scocen_discs.py`.
- Orion: the subgroups of Kounkel et al. (2018) used in `disc_unified_model.py`, and the four named
  groups (ONC, 25 Ori/OB1a, λ Ori, σ Ori).
- Taurus: the subgroups C1–C8 and D1–D4 of Krolikowski et al. (2021) used in `taurus_discs.py`.

## Fitting method (fixed here)

- **Stars**: members with Gaia DR4 G, G_BP, G_RP; parallax_over_error > 10; RUWE < 1.4; no
  infrared excess (the W1−W2 flag in Orion and Sco-Cen; not disk-bearing in the census of Esplin &
  Luhman 2019 in Taurus), because disks change the photometry; absolute magnitude M_G from the
  individual parallax. Magnitude range M_G < 10 for P and M_G < 12 for B and SPOTS, where the
  models are reliable (as in Ratzenböck et al. 2023b). At least 10 stars per subgroup, otherwise no
  age.
- **Model**: in each colour–magnitude diagram (BP−RP and G−RP, separately), each star's colour is
  compared with the isochrone colour at its M_G. The likelihood is a mixture of three components:
  the single-star sequence (Gaussian, variance = photometric variance + an intrinsic width σ_int
  in [0.01, 0.3] mag), the equal-mass binary sequence (the isochrone shifted 0.753 mag brighter),
  with fraction f_b in [0, 0.5], and a uniform outlier component with fraction f_out in [0, 0.2].
  One extinction A_V per subgroup in [0, 3] mag, with A_λ/A_V = 0.864 (G), 1.062 (G_BP) and 0.645
  (G_RP) for every model set (the PARSEC DR4 values, `provenance.json`).
- **Ages**: on a grid of log age from 5.8 to 7.7 in 0.01 dex, interpolating colour linearly in
  log age between the grid isochrones of each set. The nuisance parameters are maximised at each
  age (profile likelihood); the age is the maximum, its 68% interval where the profile drops by
  0.5. BP−RP is the primary diagram; G−RP is reported alongside.

## Validation (before the ages are used)

| check | requirement |
|---|---|
| V1 | Sco-Cen, set P, BP−RP, against Ratzenböck et al. (2023b) PARSEC BP−RP ages: Spearman ρ ≥ 0.8 over subgroups and median ratio between 0.85 and 1.15 |
| V2 | the same for set B against their BHAC15 BP−RP ages |
| V3 | Orion, set P, against Kounkel et al. (2018) CMD ages: reported (different method and isochrone offsets; ρ ≥ 0.6 expected) |
| V4 | Taurus, against Krolikowski et al. (2021): reported |

If V1 or V2 fails, the method may be revised (no disk information is involved); the revision and
the reason are recorded here, and the method is then frozen before any test is rerun.

## Which results must hold on every scale (decision D1)

On each model set and diagram, the ages replace the literature ages in the existing tests, with
Orion's age coefficient re-estimated on the same set. The disk conclusion of the paper holds on a
scale if all of the following hold on it:

1. **Sco-Cen**: Orion's age relation, applied without refitting its slope, improves the predicted
   disk fractions of subgroups left out of the fit (Δln L > 0, with the 95% subgroup-bootstrap
   interval above 0).
2. **Sco-Cen**: the age relation fitted within Sco-Cen predicts the left-out subgroups (age
   permutation p < 0.05).
3. **Orion**: the ages of Kounkel's subgroups predict the left-out subgroups (age permutation
   p < 0.05).
4. **Every region**: the observed sign of the correlation between disk occurrence and Λ* agrees
   with the sign predicted from the subgroup ages.

Reported on every scale, without a pass/fail: Λ* added to the age in Sco-Cen; Taurus with Orion's
age relation; the joint three-region model (single e-folding time against one per region); the
e-folding time itself.

Outcome: the conclusion is **scale-independent** if 1–4 hold on every set and diagram; **scale-
dependent** otherwise, in which case the paper reports which sets support it and why the others
do not (for example, a change in the age order of subgroups).

## Implementation notes (recorded before the full run and before any test was rerun)

Written after a first trial on four Sco-Cen subgroups, which is part of the validation step.

- **Bright limit.** Stars with M_G < 2 are not fitted, so that the isochrone colour is single-valued
  in M_G (the pre-main-sequence knee of intermediate-mass stars is excluded).
- **Range each model covers.** BHAC15 stops at 1.4 M⊙ and SPOTS gives Gaia magnitudes only where
  both of its surface temperatures are inside its colour tables (about 0.35–1.3 M⊙ unspotted and
  0.55–1.3 M⊙ spotted). For each set the fitted stars are those whose dereddened M_G lies inside the
  range the set covers at every age considered: 4.5–12 mag for BHAC15, about 4.8–8.6 mag for S0 and
  about 4.9–6.0 mag for S34 and S51. The SPOTS ages use 2–40 Myr, where that range is widest. The
  spotted ages therefore rest on K and early-M stars and exist only for subgroups with at least 10
  of them.
- **Extinction in two passes.** A_V is first estimated with PARSEC over all ages (2 < M_G < 10);
  the star set of each model is then fixed with that A_V, and the age is profiled with A_V within
  ±0.5 mag of it (with a 0.5 mag margin on the M_G range), so that likelihoods at different ages
  compare the same stars. For S34 and S51, whose range is only about 1 mag wide, there is no margin
  and A_V is fixed at the first estimate.
- **Trial (four subgroups, PARSEC and BHAC15 against Ratzenböck et al. 2023b, Myr)**: σ Sco 10.5 vs
  10.0 and 6.3 vs 6.0; ν Cen 15.8 vs 15.7 and 10.2 vs 9.5; σ Cen 14.8 vs 15.5 and 9.8 vs 9.5; δ Sco
  7.6 vs 9.8 and 5.8 vs 6.4.
- **Permutations in the rerun.** The paper's permutation test refits the subgroup scatter for
  every held-out subgroup of every permutation, about 30 s per permutation in Sco-Cen; 11 scales
  would take most of a day. Before any result of the rerun was written, the test was changed to a
  sequential permutation test (Besag & Clifford 1991): it stops when 10 permutations give a gain at
  least as large as observed (p = 10/n) or after 400 (p = (k+1)/(n+1), at least 0.0025). Its
  statistic fixes the subgroup scatter at the full-data value of the model without ages, for the
  observed and every permuted assignment, which makes a permutation about 100 times faster. The
  reported gains of criteria 1 and 2 still use the full model as in the paper.

## Results (2026-12-18)

### Validation

| check | result |
|---|---|
| V1 Sco-Cen, PARSEC BP−RP vs Ratzenböck et al. (2023b), 33 subgroups | Spearman 0.95, median ratio 0.94: passes |
| V2 Sco-Cen, BHAC15 BP−RP vs Ratzenböck et al. (2023b), 33 subgroups | Spearman 0.85, median ratio 1.00: passes |
| V3 Orion, Kounkel subgroups, PARSEC BP−RP vs Kounkel et al. (2018), 22 subgroups | Spearman 0.75; our ages 1.65 times older |
| V4 Taurus, PARSEC BP−RP vs Krolikowski et al. (2021) | only 4 subgroups have at least 10 diskless stars in range; ages about 3.7 times older |

Across model sets the order of the subgroups is mostly kept (Spearman against PARSEC, BP−RP):
BHAC15 0.84 in Sco-Cen and 0.80 in Orion, SPOTS unspotted 0.98 and 0.96, with absolute ages 0.68
(BHAC15), 1.12 (SPOTS unspotted) and 1.55 (SPOTS, 51% spots; 9 subgroups) times the PARSEC ages.

### D1 (criteria 1–4)

Orion: Kounkel's subgroups, S1 = Δln L of the ages for left-out subgroups with its permutation p.
Sco-Cen: S1 the same; S2 Orion's age relation applied without refitting (95% subgroup-bootstrap
interval, subgroups better predicted). Signs, in the order Orion, Upper Sco, Sco-Cen, Taurus:
+ agrees with the age prediction, − disagrees, 0 not evaluable (prediction 1.00: fewer than two
subgroups with ages, or no age gradient).

| scale | Orion subgroups | Orion S1 | Sco-Cen subgroups | Sco-Cen S1 | Sco-Cen S2 | signs | holds |
|---|---|---|---|---|---|---|---|
| literature | 15 | +16.2 (p 0.0025) | 29 | +100.8 (p 0.0025) | +104.5 [+54.3, +158.5], 24/29 | ++++ | yes |
| P bp_rp | 15 | +11.2 (p 0.0050) | 28 | +110.8 (p 0.0025) | +116.4 [+68.3, +171.2], 24/28 | ++++ | yes |
| B bp_rp | 15 | +11.3 (p 0.0025) | 28 | +97.5 (p 0.0025) | +102.4 [+52.5, +160.4], 24/28 | ++++ | yes |
| S0 bp_rp | 15 | +10.1 (p 0.0025) | 24 | +108.2 (p 0.0025) | +109.6 [+64.6, +158.2], 21/24 | +++0 | no |
| P g_rp | 15 | -0.1 (p 0.1875) | 27 | +109.5 (p 0.0025) | +36.8 [+21.3, +56.2], 24/27 | −+++ | no |
| B g_rp | 15 | -1.5 (p 0.3000) | 28 | +114.2 (p 0.0025) | +12.5 [+6.6, +19.4], 23/28 | 0+++ | no |
| S0 g_rp | 15 | +0.2 (p 0.2125) | 24 | +95.7 (p 0.0025) | +46.3 [+24.7, +72.8], 20/24 | 0++0 | no |
| S34 bp_rp | 3 | +0.0 (p 0.5750) | 5 | -0.1 (p 0.5500) | -0.0 [-0.1, +0.0], 2/5 | 00+0 | no |
| S34 g_rp | 4 | +0.3 (p 0.1250) | 6 | -0.0 (p 0.4250) | -0.2 [-0.4, -0.0], 2/6 | −0+0 | no |
| S51 bp_rp | 3 | +0.3 (p 0.1875) | 9 | +35.2 (p 0.0050) | +5.7 [+2.1, +10.4], 9/9 | 00+0 | no |
| S51 g_rp | 5 | -4.6 (p 0.7250) | 7 | +10.3 (p 0.1000) | -6.1 [-12.9, -1.5], 1/7 | ++−0 | no |

**Outcome, as specified: scale-dependent.** The conclusion holds on the literature ages and on the
PARSEC and BHAC15 ages from BP−RP. On SPOTS unspotted BP−RP it holds in Orion and Sco-Cen and fails
only the Taurus sign, which cannot be evaluated there (one Taurus subgroup has an age). On the G−RP
ages of every model set, Orion's subgroup ages no longer predict the left-out subgroups, and the
Orion sign is lost with them, while the Sco-Cen results hold on every G−RP scale. The spotted SPOTS
scales leave 3–9 subgroups per region and cannot test anything.

**Diagnostic (made after the results).** In Sco-Cen the ages from the two diagrams agree (Spearman
between BP−RP and G−RP ages 0.95, 0.89 and 0.96 for PARSEC, BHAC15 and SPOTS unspotted; our G−RP
ages against Ratzenböck et al.'s G−RP ages 0.94). In Orion they do not (0.47, 0.62 and 0.69), and the
G−RP ages follow Kounkel et al.'s ages less closely than the BP−RP ones (0.69, 0.44, 0.45 against 0.75,
0.58, 0.70). The G−RP baseline is about half as long, so Orion's small age differences between
subgroups are measured less precisely in it. The Orion failures on G−RP are therefore consistent with
imprecise ages rather than with a different age dependence, but this reading was made after the test.

## Second pass: sharper Orion ages (plan, committed before these ages are computed)

The first pass left Orion's result dependent on the colour used: Orion's BP−RP and G−RP ages agree
poorly (Spearman 0.47–0.69). Two more precise sets of Orion ages are added; nothing in the first
pass or its verdict is changed.

- **Joint colour fit.** The age profile of each subgroup is the sum of its BP−RP and G−RP profiles
  at the same age and A_V (the intrinsic width, binary and outlier fractions maximised separately
  for each diagram). This treats the two colours as independent, which they are not entirely (both
  use G_RP), so only the maximum is used, not the interval. Computed for every region and set.
- **HR-diagram ages (Orion).** Spectroscopic temperatures and bolometric fluxes of Kounkel et al.
  (2018, APOGEE; Teff and Fbol from their SED fits, which include extinction), with L from Fbol and
  the DR4 parallax. Each star's log L is compared with the isochrone's log L at its Teff, with the
  same three-component mixture (binary sequence 0.301 dex brighter; uniform outliers over 3 dex; a
  measurement width of 0.05 dex in log L plus the intrinsic width). Stars: Kounkel subgroup members
  with Teff between 3200 and 5500 K and inside the range each model covers at every age, the same
  quality cuts, and no infrared excess. Sets P, B, S0, S34 and S51: in the HR diagram the spotted
  SPOTS models cover M dwarfs, so the spotted scale can be tested in Orion here.
- **Precision (reported).** Spearman between joint-colour and HR ages of the same subgroups, per set.
- **Tests on each new Orion scale.** Criterion 3 (Orion's ages predict the left-out subgroups,
  age permutation p < 0.05) and criterion 4 for Orion (sign). Criterion 1 (Sco-Cen, Orion's age
  relation applied without refitting) with Orion's coefficient from the new scale and the Sco-Cen
  ages from the joint colour fit of the same model set. The outcome is reported per scale as for the
  first pass.

## Second pass: results (2026-12-18)

### Implementation notes

- Joint colour fit: the star set and the A_V window are those of the first pass, with the first A_V
  estimate taken from the PARSEC BP−RP fit for both colours. 370 fits (74 subgroups, 5 sets).
- HR diagram: 1546 Orion members carry a Kounkel subgroup, and 283 of them have APOGEE Teff and Fbol
  in Kounkel et al. (2018). After the quality cuts and removing stars with infrared excess, 228 stars
  remain. That leaves 9 subgroups (PARSEC) and 7 (BHAC15, SPOTS unspotted) with at least 10 stars
  inside the model's temperature range. BHAC15 and SPOTS reach only about 4650 K at every age, so
  their upper temperature limit is lower than the planned 5500 K.
- Tests: `python scripts/disc_age_scales.py second`, results under `second_pass` in
  `data/results_disc_age_scales.json`. On a model set's HR scale the Sco-Cen and Taurus ages are the
  joint-colour ages of the same set, so Sco-Cen S1 is the same on both scales of a set.

### Precision of the Orion ages

Spearman rank correlation between age sets of the same Orion subgroups. Kounkel = Kounkel et al.
(2018) CMD ages, as used in the tests.

| set | joint vs Kounkel | joint vs BP−RP | joint vs G−RP | HR vs joint | HR vs Kounkel |
|---|---|---|---|---|---|
| PARSEC | 0.75 (22) | 0.75 | 0.62 | −0.23 (9) | 0.10 (9) |
| BHAC15 | 0.61 (22) | 0.97 | 0.68 | 0.45 (7) | 0.77 (7) |
| SPOTS unspotted | 0.71 (21) | 0.96 | 0.63 | 0.49 (7) | 0.72 (7) |

In Sco-Cen the joint ages follow the BP−RP ages at 0.97, 0.85 and 0.97. The joint fit is weighted
towards BP−RP, the longer colour baseline. It does not decide between the two colours on its own.
The HR ages do not use Gaia colours or our extinction, so they are the independent check, but each
subgroup has only 10–47 stars with spectra. No method ranks Orion's subgroups as consistently as
the methods agree in Sco-Cen.

### Tests on the new Orion scales

Columns as in the first-pass table. Orion odds = the odds of a disk per dex of subgroup age, with
its 95% interval. "planned" = criteria 1 and 3 and the Orion sign, as fixed for this pass. "all four"
= the first-pass criteria 1–4.

| scale | Orion subgroups | Orion odds per dex | Orion S1 | Sco-Cen S2 | signs | planned | all four |
|---|---|---|---|---|---|---|---|
| P joint | 15 | 0.045 [0.001, 2.0] | +8.2 (p 0.0025) | +115.9 [+67.7, +171.7], 23/28 | ++++ | yes | yes |
| P HR | 9 | 0.68 [0.008, 58] | −2.4 (p 0.875) | +21.9 [+12.0, +33.7], 23/28 | ++++ | no | no |
| B joint | 15 | 0.030 [0.001, 1.4] | +9.8 (p 0.0025) | +70.9 [+29.3, +114.2], 20/28 | +−++ | yes | no |
| B HR | 7 | 0.088 [0.001, 7.7] | +5.3 (p 0.022) | +56.3 [+25.4, +93.4], 21/28 | +−++ | yes | no |
| S0 joint | 15 | 0.039 [0.001, 2.0] | +8.6 (p 0.015) | +103.1 [+62.0, +152.5], 21/24 | +++0 | yes | no |
| S0 HR | 7 | 0.028 [0.000, 1.6] | +10.2 (p 0.0125) | +106.8 [+63.9, +153.4], 21/24 | +++0 | yes | no |
| S34 joint / HR | 3 / 6 | — | p 0.48 / 0.65 | 5 Sco-Cen subgroups | — | no | no |
| S51 joint / HR | 3 / 5 | — | p 0.53 / 0.70 | 9 Sco-Cen subgroups | — | no | no |

Sco-Cen S1 (the age relation fitted within Sco-Cen, left-out subgroups): p = 0.0025 on P, B and S0.
The two failing Upper Sco signs (B joint, B HR) come from predictions of 0.9996 and 0.9998: on
BHAC15 the Upper Sco subgroup ages show no trend with Λ*, so that test has nothing to test there.
The Taurus zeros are the single Taurus subgroup with an age, as in the first pass.

**Outcome, as specified.** The planned criteria hold on the joint-colour scales of all three model
sets with enough subgroups, and on the HR scales of BHAC15 and SPOTS unspotted. They fail on the
PARSEC HR scale: the PARSEC HR ages do not predict the left-out Orion subgroups (Δln L −2.4,
p 0.875). The spotted SPOTS scales leave 3–6 Orion subgroups and test nothing. We have not found
why the PARSEC HR ages differ. They are the only Orion scale that follows neither Kounkel's ages
(0.10) nor the joint colour ages (−0.23); this is a reading made after the test.

**What this pass settles and what it does not.** Across both passes, Orion's ages predict the left-out
subgroups on eight of the nine informative scales that use BP−RP or spectroscopic temperatures
(BP−RP, joint and HR, each on P, B and S0; the joint scales lean on BP−RP, so these are not nine
independent checks). They do not on the three G−RP scales or on PARSEC HR. Its strength is poorly constrained on every scale: the
95% intervals of the odds per dex span about three orders of magnitude. The Sco-Cen transfer (S2)
holds on every scale where Orion's coefficient is estimated, including PARSEC HR, where that
coefficient is close to 1 and the gain is smaller. The remaining weakness is the precision of
Orion's subgroup ages, not the choice of model set. A larger spectroscopic sample (APOGEE DR17 or
GALAH temperatures for the members without Kounkel's fluxes) or an age that does not use
isochrones (expansion, lithium) is needed to sharpen them further; that is phase 1e.

## Phase 1e: expansion ages (plan, committed before they are computed)

Isochrone ages in Orion are imprecise and depend on the colour and the model (second pass). An
expansion age does not use isochrones, photometry or extinction: if a subgroup expands linearly
from a compact state, its velocity grows with distance from the centre and the inverse of the
expansion rate is the time since expansion began. It is expected to be shorter than the stellar
age by the time spent before the expansion started (e.g. Miret-Roig et al. 2024); what the disk
tests use is the order of the subgroups and the log-age differences between them.

**Stars.** Every member of the subgroup, with or without an infrared excess (disk labels are not
used), with DR4 astrometry, parallax/error > 10 and RUWE < 1.4. Subgroups with fewer than 20 such
stars get no expansion age. The subgroups are those of the isochrone fits (Kounkel et al. 2018 in
Orion, SigMA in Sco-Cen, the Taurus groups).

**Velocities relative to the subgroup.** Tangential velocities from DR4 proper motions and
parallaxes. The subgroup's mean 3D velocity is fitted from the tangential velocities and the DR4
radial velocities with errors below 5 km/s (least squares with 3σ rejection, as in the existing
traceback code, regularised towards the region's mean velocity). Each star's velocity relative to
the subgroup is its tangential velocity minus the projection of the mean velocity on its line of
sight's tangent plane; this removes the apparent (perspective) expansion of a group that moves
towards or away from us.

**Expansion rate.** On the tangent plane at the subgroup's centre (axes along Galactic longitude
and latitude), positions are angular offsets times the subgroup's median distance, so distance
errors do not enter the positions. On each axis, the relative velocity is fitted as a straight line
in position (least squares, iterative 3σ rejection on residuals with a MAD-based scale, 5
iterations), giving κ_l and κ_b in km s⁻¹ pc⁻¹. The expansion rate is κ = (κ_l + κ_b)/2 and the
expansion age τ = 1/(1.0227 κ) Myr.

**Uncertainty and significance.** 1000 bootstrap resamples of the stars, each with proper motions,
parallaxes and radial velocities drawn within their errors and the mean velocity refitted. A
subgroup has an expansion age only if the 2.5th percentile of κ is above 0 (expansion at 95%
confidence). Otherwise it is left out of the expansion scale, as subgroups without an isochrone
age were left out of the isochrone scales. Reported per subgroup: κ_l, κ_b, κ with 68% and 95%
intervals, τ, and the numbers of stars and radial velocities.

**Validation, fixed here.**
- E1 (decides whether the clock is used). Sco-Cen, subgroups with an expansion age: Spearman
  correlation with the ages of Ratzenböck et al. (2023b) used in the tests. The expansion ages
  count as an age scale if ρ ≥ 0.5 with p < 0.05; the median ratio τ/age is reported.
- E2 (reported). Orion: Spearman with Kounkel et al.'s ages and with our PARSEC BP−RP and joint
  ages. Taurus: the same with the ages used in the Taurus test.

**Tests on the expansion scale.** Criteria 1–4 of the first pass, with the expansion ages replacing
the subgroup ages in every region (`run_scale`): Orion's coefficient re-estimated on expansion
ages, Sco-Cen S1 and S2, and the signs. If E1 fails, the results are reported but do not count for
D1. If fewer than 6 Orion subgroups have expansion ages, the Orion test (criterion 3) is reported as
not informative.

**Readings, fixed here.** E1 passes and the criteria hold: an age that uses no isochrones
reproduces the result, in Orion as well. E1 passes and Orion fails: Orion's age relation depends on
isochrone ages there. E1 fails: expansion does not trace age in these subgroups and this pass adds
nothing to D1.

**Lithium, not pursued as a clock.** Gaia-ESO EW(Li) covers only two Orion subgroups with at least
10 members (25 Ori, 43 stars; λ Ori, 19), and the lithium measurements of Orion stars from
different surveys agree poorly star by star (correlation of the Teff-corrected indicators between
surveys −0.68 to 0.28; `data/results_phase_lithium.json`). Lithium cannot rank 15 subgroups.

Code: `scripts/subgroup_expansion.py` → `data/results_subgroup_expansion.json`; tests with
`python scripts/disc_age_scales.py expansion`, added to `data/results_disc_age_scales.json`.

## Phase 1e: expansion ages, results (2026-12-18)

`python scripts/subgroup_expansion.py`, then `python scripts/disc_age_scales.py expansion`.

**Samples.** Orion: 1528 stars in 26 Kounkel subgroups (371 with DR4 radial velocities), 21
subgroups with at least 20 stars. Sco-Cen: 10249 stars (3640 with radial velocities), 36 of 37
subgroups. Taurus: 287 stars (96), 7 of 12 groups.

**Expanding subgroups** (κ above 0 at 95%): 16 of 21 in Orion (expansion ages 5.4–25 Myr),
25 of 36 in Sco-Cen (7–65 Myr), 2 of 7 in Taurus. Not expanding: in Orion Rigel, NGC 1981, ori CC,
ori CN and σ Ori; in Sco-Cen, among others, Antares, ρ Oph/L1688, Lupus 1–4 and Centaurus-Far
(which contracts); in Taurus C3, C5, C6 (contracts), D2 and D4. Per-subgroup rates and intervals
are in `data/results_subgroup_expansion.json`.

**Validation.**

| check | Spearman | n | p | median ratio expansion/isochrone age |
|---|---|---|---|---|
| E1 Sco-Cen vs Ratzenböck et al. (2023b) | 0.75 | 25 | 2 × 10⁻⁵ | 2.2 |
| E2 Orion vs Kounkel et al. (2018) | 0.49 | 16 | 0.057 | 2.7 |
| E2 Orion vs our PARSEC BP−RP ages | 0.73 | 16 | 0.0015 | 1.3 |
| E2 Orion vs our PARSEC joint ages | 0.73 | 16 | 0.0013 | 1.5 |
| E2 Taurus | — | 2 | — | — |

E1 passes: the expansion ages count as an age scale. They are longer than the isochrone ages, not
shorter as expected for a delayed start. A group that expands from a finite size has a velocity
gradient below 1/t (positions keep their initial spread), so 1/κ overestimates the time since the
expansion began. The order of the subgroups is kept. In Orion the expansion ages follow our
isochrone ages more closely than Kounkel et al.'s.

**Tests on the expansion scale.**

| quantity | result |
|---|---|
| Orion subgroups with expansion ages (in the test set) | 13 |
| Orion odds of a disk per dex of age | 0.16 [0.011, 2.3] (literature scale: 0.015 [0.001, 0.17]) |
| Orion S1 (left-out subgroups) | Δln L = +5.3; permutation p = 0.055 (11 of 200) |
| Sco-Cen subgroups with expansion ages | 24 |
| Sco-Cen odds per dex | 0.093 [0.039, 0.22] |
| Sco-Cen S1 | +35.2, p = 0.0025 |
| Sco-Cen S2 (Orion's relation without refitting) | +34.6 [+19.0, +51.9], better in 19/24 |
| Sco-Cen S3 (Λ* added to the age) | +9.6 |
| signs (predicted/observed odds per sd of Λ*) | Orion 0.9994/0.65, Upper Sco 1.12/1.09, Sco-Cen 1.14/1.83, Taurus 1.002/1.23 |

**Outcome, as specified.** E1 passes and criteria 1, 2 and 4 hold; criterion 3 fails (Orion
p = 0.055 against the 0.05 threshold). By the reading fixed in the plan, Orion's age relation
depends on the isochrone ages there. On expansion ages Orion's age relation keeps its direction,
but its strength is lower (odds per dex 0.16 against 0.015) and not significant. In Orion the
expansion ages show no trend with Λ* (slope of log age +0.0003 per sd), so the Orion and Taurus
signs agree only formally: the predictions are 1.00. In Sco-Cen an age that uses no isochrones
reproduces both the within-region result (S1) and Orion's relation applied without refitting
(S2), with gains about a third of those on isochrone ages.

**Where this leaves D1.** Sco-Cen's result holds on every isochrone scale and on expansion ages.
Orion's age relation holds on BP−RP, joint and spectroscopic ages of three model families (except
PARSEC HR). It is lost with G−RP ages, and only marginal with expansion ages (p = 0.055). The
Orion part of the paper's argument should be stated as dependent on the age scale. The
Sco-Cen part is not.
