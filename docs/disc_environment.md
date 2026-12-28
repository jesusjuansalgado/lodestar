# Protoplanetary discs and local stellar density in Upper Scorpius and Orion: environment or formation history?

An application of LODESTAR to a physical question: **do protoplanetary discs
depend on the local density of young stars, and if they seem to, is that the
environment acting on discs or a record of how the region formed?** Close
encounters and far-UV radiation can both truncate discs, so disc survival may
depend on a star's environment; but young associations are also built from
populations of different ages and kinematic histories, superposed in space.

**The central message.** The spatial distribution of protoplanetary discs in
young stellar associations is not necessarily a direct tracer of the
present-day physical environment. In Orion, a substantial part of the
relation between density contrast and disc occurrence (about a third in
log-odds) reflects the superposition of stellar populations with different
ages and kinematic histories. A weaker association remains within these
populations, but its physical origin is not established.

This page records what was done, in which script, what each step
found, and how the interpretation changed along the way. Every number in the
accompanying paper is a macro in [`data/numbers_disc.tex`](../data/numbers_disc.tex),
written by `scripts/disc_paper_numbers.py` from the result files in `data/`;
that script also checks 112 statements the text makes. The numbers quoted
below are from those files at the time of writing; the macros are
authoritative.

## The answer so far

- **Upper Scorpius: no effect.** The odds of having a disc change by 0.99
  [0.88, 1.12] per unit of Λ\* (a factor two in density relative to the
  star's surroundings), for all discs and for full discs alike.
- **Orion: fewer discs towards the dense parts of the groups.** 0.62 [0.48,
  0.80] per unit Λ\* (p = 0.002); 9.1 % of the stars at the lowest relative
  density have a strong disc, 2.6 % at the highest, 7.2 % expected with no
  effect. Robust to the clustering of stars on the sky, blending, the nebular
  background, extinction, the far-UV field, parallax noise and age as a
  stratum or covariate. Not manufactured by the census or the statistics
  (step 20): discs injected into the WISE photometry are recovered equally
  at all Λ\* (0.61 / 0.61 / 0.61 by tercile) and in both populations; WISE
  thresholds from 3 to 8σ give 0.57–0.63; every fixed neighbour scale gives
  odds below 1 (k = 32: 0.61), and Λ\* from tracers that exclude all test
  stars gives 0.58; per-group slopes agree (random-slope model 0.63
  [0.49, 0.81]); and simulations show the population split neither creates
  nor absorbs a density effect.
- **Encounters are unlikely to explain it after the groups began to expand.**
  The test stars sit at no more than
  ~10² stars pc⁻³ (upper bound), two orders of magnitude below the ~10⁴ pc⁻³
  where tidal truncation matters; traced back with DR4 proper motions they
  were at most a few times denser since their groups began to expand, and the
  past densities do not predict the missing discs. The effect is as strong in
  the sparsest groups, and the relative density predicts discs better than
  the absolute density. The traceback cannot reach the embedded phase: had
  the groups begun as compact clusters with half-mass radii of 0.3 pc,
  encounters within 100 au would have reached a few to ~10 % of stars in
  1 Myr, so encounters at that stage cannot be excluded.
- **Part of it records star-formation history.** In 25 Ori and the ONC the
  dense parts are kinematically cold populations (cold in radial velocity
  too), older by lithium and surface gravity, with almost no discs (25 Ori: 2
  of 278 test stars, against 25 of 459 in its warmer population). Their age
  difference predicts their difference in discs. In 25 Ori the warmer,
  younger population streams out of the cold cluster (traced back, together
  ~8.5 Myr ago; ≈5.7 Myr old by log g), consistent with a second generation
  formed from material that left the cluster, though formation in a cloud
  whose fragments were already moving apart, or superposed independent
  populations, fit the same data.
  Separating the populations removes about a quarter of the effect.
- **A weaker association remains within the populations, of unresolved
  origin** (0.68 [0.47, 0.97] in
  the warmer components), not removed by finer kinematic splits, and not by
  age either: with spectroscopic gravities from GALAH DR4, LAMOST DR11,
  APOGEE DR17 and the DR4 source table for 641 warm stars (nearly six times
  the APOGEE sample), the odds go from 0.68 to 0.69 with age in the model, and
  the age gradient with Λ\* is close to zero (Spearman +0.05). The same
  gravities confirm that the cold 25 Ori population is older (p ≤ 0.004 in
  each survey). It is an observational relation, not evidence of an
  environmental mechanism. Candidate origins: substructure finer than the
  mixtures resolve, initial disc conditions that depend on the forming clump,
  the embedded phase (encounters, past FUV), the restriction to strong discs
  (WISE finds 19 of 23 Spitzer strong discs but 5 of 17 weak or evolved
  ones), or a weak non-dynamical dependence on the surroundings. The denser parts of the warm populations
  are colder in DR4 radial velocity (Spearman −0.17, p = 0.003), a hint of
  structure that more precise velocities could resolve.

The general lesson: where discs are found in a young association is not
necessarily a direct tracer of its present-day environment. A correlation
between discs and density can record star-formation history rather than an
effect of the environment; testing a mechanism needs the absolute density,
the age, the history of the density and the kinematic populations, and an
association that survives all of them is still not a mechanism.

## Data

| what | source | used for |
|---|---|---|
| samples | the DR3/DR4 common samples: 10 837 Sco-Cen stars (SigMA; 9 111 before the DR4 cross-match was corrected), 4 870 Orion stars (Zari et al. 2018) | positions, Λ\* in 3D with DR4 |
| groups | SigMA groups (Sco-Cen); LODESTAR groups of detected stars (Orion: ONC, 25 Ori/OB1a, λ Ori, σ Ori) | strata |
| discs, Upper Sco | Luhman & Esplin (2020) infrared census | primary Upper Sco test |
| discs, both regions | AllWISE W1−W2 excess over the photospheric locus (4σ) | primary Orion test |
| DR4 indicators | YSO variability, emission-line classes, accretion rates | tested and rejected as disc tracers |
| far-UV | DR4 hot stars (ESP-HS) and bright O stars; Anania et al. (2026) | radiation tests |
| extinction | DR4 total Galactic extinction map | clear-sightline tests |
| ages | APOGEE log g (Kounkel et al. 2018), CIDA lithium (Briceño et al. 2019), Gaia-ESO γ and lithium (DR5.1), photometry | age budget, populations |
| more ages | GALAH DR4 (Buder et al. 2025), LAMOST DR11 (low and medium resolution), APOGEE DR17 (Abdurro'uf et al. 2022), DR4 `gaia_source` log g | residual at fixed T_eff; validated against disc loss and APOGEE |
| clusters | Hunt & Reffert (2023) | independent populations and ages |
| radial velocities | APOGEE, Gaia-ESO, LAMOST MRS, DR4 `gaia_source` (median error 5.6 km/s) | perspective, 3D populations |

**DR4 cross-match (corrected 2026-12-09).** `scripts/fetch/12_fetch_dr4.py` links each sample to DR4 through
`gaiadr4_complements.all_dr_neighbourhood`, which has no row for many sources that kept their earlier source_id:
2 086 of 13 103 SigMA stars and 202 of 6 159 Orion stars. They are now taken from `gaiadr4.gaia_source` by the same
id (2 044 and 199 recovered). Sco-Cen was recomputed with the corrected match throughout (`disc_environment.py` now
caches the DR4 indicator rows and queries only new ids). For Orion the published sample is kept, and
`scripts/dr4_gap.py` measures the effect of the correction on the primary test (0.62 to 0.61). The LODESTAR paper's
DR4 comparison (`dr4_compare.py scocen`, `data/results_dr4.json`, `paper_numbers.py`, Fig. 7) was rerun with the
corrected Sco-Cen match (10 837 common stars; detection, depths and line-of-sight results unchanged in substance).

## Method

Within strata of group × BP−RP × G (G only in Orion), the mean Λ\* of
disc-bearing and discless stars is compared against 10 000 permutations of
Λ\* within strata; the effect size is the odds ratio per unit Λ\* from a
logistic regression with a fixed effect per stratum. Strata with fewer than
ten stars, or with only discs or only none, are dropped. The Orion primary
test uses isolated stars (no Gaia neighbour within 10″ brighter than G + 3),
a restriction added after the blending check; on all stars the result is the
same (0.63). A sky-block bootstrap (1° and 2°) gives intervals that respect
the clustering of stars.

## The pipeline

Run in this order from `scripts/`; each writes a JSON file in `data/`.

| step | script | question | main result |
|---|---|---|---|
| 1 | `disc_environment.py` | cross-match the samples with the DR4 disc and accretion indicators | `data/disc_env_*.ecsv` |
| 2 | `disc_validation.py` | do DR4 indicators track discs? | no: against Luhman & Esplin, the YSO-variability flags carry no information (precision 0.25 at a base rate of 0.24); the T Tauri class is pure (0.97) but finds 16 % of discs |
| 3, 5 | `disc_density.py` | the primary tests | Upper Sco 0.99; Orion (WISE) 0.63 |
| 4 | `wise_discs.py` | a uniform WISE classifier | precision 0.99 against Luhman & Esplin; recovers 62 % of Spitzer discs in Orion |
| 6 | `disc_robustness.py` | blending, nebular background | blending inflates WISE discs in Sco-Cen but cannot create the Orion trend; isolated-star primary 0.62 |
| 7 | `disc_age.py` | photometric age | the age proxy tracks discs; with an age stratum 0.64 |
| 8 | `disc_fuv.py` | far-UV (Anania et al.) and clear sightlines | Λ\* keeps its effect with the FUV flux in the model; 0.64 on A₀ ≤ 1 |
| 9 | `disc_fuv_full.py` | FUV for every star from DR4 hot stars | 0.58 with FUV; FUV goes with more discs |
| 10 | `disc_specage.py` | APOGEE log g and CIDA lithium; SIMEX | dense parts older; in the APOGEE subsample age does not remove the effect (SIMEX 0.47) |
| 11 | `disc_scale.py` | sky cells instead of groups | the effect holds within 1–8° cells on group members |
| 12 | `disc_review.py` | sky blocks, full discs, parallax resampling | Orion block intervals [0.44, 0.78] and [0.45, 0.81]; Upper Sco full discs 1.00 |
| 13 | `disc_age_env.py` | age budget; absolute density | a smooth age gradient explains 13 % [5, 22]; densities ≤ ~10² pc⁻³, encounters 0.05 % in the densest fifth |
| 14 | `disc_ges.py` | Gaia-ESO γ and lithium, calibrated on seven clusters of known age | both track disc loss; too few stars for the gradient |
| 15 | `disc_traceback.py` | straight-line DR4 traceback; projection check | 25 Ori and λ Ori contract to their ages; peak densities ≤ 836 pc⁻³; past density does not predict discs; the signal is in 3D, not a parallax artefact |
| 16 | `disc_generations.py` | a young tail? kinematic populations (own Gaussian-mixture EM) | cold, dense, older, disc-poor components in 25 Ori and the ONC; velocity-component strata give 0.71 |
| 17 | `disc_populations.py` | Hunt & Reffert clusters; radial velocities | the compact 25 Ori clusters have 0 discs in 123; the cold components are cold in radial velocity (96 % agreement in 3D) |
| 18 | `disc_origins.py` | finer splits; population ages; where the warm stars came from; the residual | ages predict the disc ratio between populations; the warm 25 Ori population streams out of the cold cluster (expansion age 8.8 Myr); 0.68 remains within populations |
| 19 | `disc_spectra.py` | GALAH, LAMOST, APOGEE DR17 and DR4 gravities and radial velocities: is the residual age? | GALAH lithium fails validation, the gravities pass (DR4: 3104 stars, discs 9.9 % → 2.2 %); the cold 25 Ori population is older in every survey; within the warm populations age leaves the odds at 0.69 (DR4, 641 stars), only GALAH moves them (0.76 → 1.20 in 120 stars); disc stars do not differ in radial velocity |
| 20 | `disc_checks.py` | could the census or the statistics create the effect? | Spitzer classes for 323 test stars (inconclusive alone); injected discs recovered equally at all Λ\* and in both populations; thresholds 3–8σ give 0.57–0.63; fixed scales k = 4–32 give 0.83–0.61, tracers without test stars 0.58; random group slopes 0.63; population nulls: the split neither creates nor absorbs an effect; smooth sky patterns in the disc odds (sd 0.5 / 1.0 in log-odds) are called significant in 6.5–8.5 % / 16–23 % of realisations, the 1° block bootstrap least, so the block intervals are primary; a compact embedded phase (r_h 0.3 pc) gives encounter probabilities of a few to ~10 % |
| 21 | `disc_power.py` | made after the tests: what the nulls exclude (effects injected into the real labels) and a permutation of the subgroup ages | Orion's subgroup-age gain is matched by 28 of 10 000 permutations (p = 0.003); an Orion-sized Λ\* effect would be detected in Upper Sco by both the primary test and the held-out score; Taurus T2 would detect Orion's age relation in under a third of simulations, but T3 excludes that relation at full strength (not at half) |
| 22 | `scocen_discs.py` | fixed in advance: Sco-Cen as a fourth test (29 SigMA subgroups, 2.8–12.5 Myr, WISE strong discs on isolated stars) | subgroup ages predict unseen subgroups (+100.8 ± 13.0 nats, permuted ages p = 0.0001); Orion's age coefficient carries over (+104.5); Λ\* adds nothing beyond age (−5.6); Orion's Λ\* slope makes predictions worse (−47.9); between subgroups more discs at high Λ\* (1.83 per sd), where dense means young |
| 23 | `disc_synthesis.py` | made afterwards: the density–disc odds in each region against the odds predicted from subgroup ages; disc fraction by Λ\* quintile | the sign follows the age structure in all four regions (Orion 0.65 vs 0.92 predicted; Upper Sco 1.09 vs 1.10; Taurus 1.23 vs 1.47; Sco-Cen 1.83 vs 1.29) |
| 24 | `scocen_posthoc.py` | made after the Sco-Cen tests, for a review: how far the Sco-Cen sample overlaps the Upper Sco tests; the Sco-Cen tests without the nine Upper Sco subgroups and on them alone; Orion's age coefficient at the ends of its interval and averaged over its uncertainty | the Upper Sco subgroups hold 39 % of the Sco-Cen stars and 57 % of its discs, and about half of the Upper Sco test stars are in the Sco-Cen sample; without them Orion's age relation still gains +98.0 ± 8.4 nats (better in 17 of 20 subgroups) and the ages predict (p = 0.0005); Λ\* adds nothing; the Upper Sco subgroups alone (nine, 3.2–12.5 Myr) give +24 [−9, +57]; averaged over the uncertainty of Orion's coefficient the transfer gains +103.4 ± 11.4 (+95.7 without Upper Sco), positive in every draw |
| 25 | `disc_residual_check.py` | made afterwards: the residual association within Orion's warmer velocity components under four uncertainty assessments on one sample | odds 0.68 per unit Λ\*: model interval [0.47, 0.97], 1° block interval [0.44, 1.00]; permuting Λ\* within strata gives p = 0.03 with the odds as statistic but 0.42 with the difference in mean Λ\*, which weights strata by their stars (−0.11) rather than their discs (−0.27): marginal |
| 26 | `disc_referee.py` | made afterwards, for a referee report: the residual association with the preferred statistic, without λ Ori and against within-component age gradients; a joint model of Orion, Sco-Cen and Taurus (shared or regional slopes in log age or in age); how much of Λ\*'s predictive power the distance from the velocity-population centre and a cold-core flag carry; census completeness and Sco-Cen age-scale spread | residual 0.68 [0.44, 0.99] (p = 0.046), 0.85 [0.54, 1.30] without λ Ori; age structure could produce 18 % [−6, 41]; one exponential decline with τ = 2.6 [2.1, 3.6] Myr fits all three regions (+107 nats; separate rates +0.8), and Taurus allows at most ~0.5 of Orion's log-age slope; distance carries 73 % of Λ\*'s held-out gain, distance + cold flag all of it |
| 27 | `isochrones_fetch.py` | isochrone grids in the Gaia passbands: PARSEC v1.2S, BHAC15, SPOTS | `data/isochrones/` (sources and checksums in `docs/disc_ages_plan.md`) |
| 28 | `subgroup_ages.py` | fixed in advance (`docs/disc_ages_plan.md`): our own subgroup ages from BP−RP, G−RP and both colours, and HR-diagram ages in Orion | the ages reproduce Ratzenböck et al. in Sco-Cen (ρ = 0.95 PARSEC, 0.85 BHAC15; 33 subgroups) and follow Kounkel et al. in Orion (ρ = 0.75); the two colours rank the subgroups alike in Sco-Cen (ρ 0.89–0.96) but not in Orion (0.47–0.69) |
| 29 | `subgroup_expansion.py` | fixed in advance: expansion ages from DR4 proper motions and radial velocities, no stellar models | 25 of 36 Sco-Cen, 16 of 21 Orion and 2 of 7 Taurus subgroups expand; in Sco-Cen the expansion ages rank the subgroups as Ratzenböck et al. do (ρ = 0.75) |
| 30 | `disc_age_scales.py` | fixed in advance: the Orion and Sco-Cen disc tests repeated on every age scale (default run, `second`, `expansion`) | Sco-Cen: the ages predict left-out subgroups and Orion's age relation carries over on all 14 scales, Λ\* adds nothing; Orion: the result depends on the scale |
| 31 | `disc_classes.py` | what the W1−W2 flag selects, against the classes of Luhman & Esplin (2020) | 87 % of the flagged stars are full discs; it recovers 84 % of the full discs and 46 % of the evolved and transitional ones (`docs/disc_classes.md`) |
| 32 | `region_discs.py` (`perseus_discs.py` for Perseus) | fixed in advance (`docs/perseus_plan.md`, `docs/vela_cfn_plan.md`): inputs and an age-precision requirement for Perseus, Vela OB2 and Cepheus Far North | all three fail the requirement, so no disc test is run |
| 33 | `positive_control.py` | fixed in advance (`docs/positive_control_plan.md`): does the method recover the FUV decline of the disc fraction in Cygnus OB2, and could Orion's data show an FUV effect? | X-ray catalogue: not detected; published sample: 0.57 [0.35, 0.76] per dex, not in held-out cells; corrected for the X-ray completeness 0.59 [0.37, 0.78]; flux-limited X-ray sample 0.93; Orion: an injected Cygnus-sized FUV effect is found in at most 5 % of simulations |
| 34 | `disc_power.py scocen` | fixed in advance (`docs/scocen_injection_plan.md`): what the Sco-Cen density-beyond-age null excludes | an Orion-sized effect (0.59 per sd) is detected in 98 % (left-out subgroups) and 100 % (held-out cells) of simulations; 90 % power at 0.63 |
| 35 | `disc_removal_limit.py` | made after the tests: how many disks a density-dependent removal process could have removed without being detected | Sco-Cen: 53 % of the inner disks at the 90 % detection limit; Upper Sco: 30 % of all disks; Gaia-member densities below ~1 pc⁻³ for 95 % of the stars |
| 36 | `disc_catalogue.py` | the value-added catalogue: every star and subgroup with the quantities used in the tests | 16 016 stars and 72 subgroups (`docs/disc_catalogue.md`) |
| 37 | `disc_design.py` | made after the tests, no disk labels: design curves from synthetic associations | across subgroups, age errors of 0.15–0.2 dex (Orion-like) give a false environmental detection in 53–82 % of studies, 0.05–0.1 dex (Sco-Cen-like) in 10–28 %; within subgroups, 90 % power at odds ratios of 0.60, 0.75 and 0.82 per sd for 70, 245 and 700 disks |
| 38 | `disc_physical_limits.py` | made after the tests: the limits per dex of absolute density and FUV flux, from the model of the tests with the quantity in place of Λ\* | Upper Sco (all disks): a tenfold higher density lowers the odds of a disk by at most 29 %, a tenfold higher present FUV flux by at most 19 % (95 %), so Cygnus OB2's 0.57 per dex is excluded over 5–29 G₀; Sco-Cen: more disks at higher absolute density beyond age (1.45 [1.19, 1.78] per dex); Orion: wide intervals |
| 39 | `fried_test.py` (`survival`, `inputs`, `test`, `diagnostics`) | fixed in advance (`docs/fried_test_plan.md`): disk survival under external photoevaporation at the FRIED v2 rates (grid in `data/fried_v2/`), viscous disks with α = 10⁻³, each star's mass and FUV history | Upper Sco: 41 % of disks predicted lost at 3–11 G₀, almost all below 0.2 M☉, where the observed disk fraction is highest (33 %); ΔlnL = −539 ± 49 for left-out subgroups, every scaling from 0.1 to 100 excluded; with α = 10⁻⁴ the loss is 0.6 %. Orion: rates allowed, three or more times higher excluded |
| 40 | `fried_test.py grid` | made after the FRIED test: which viscous α and initial radii the Upper Sco data allow at the FRIED v2 rates | only α = 10⁻⁴ with R_c of 5–20 or 10–100 au (predicted losses 0.1 % and 0.6 %); every α ≥ 3 × 10⁻⁴ predicts at least 31 % loss and is rejected |
| 41 | `onc_core_test.py` (`inputs`, `power`, `test`) | fixed in advance (`docs/onc_core_plan.md`): in the cores of the ONC and NGC 2024 (Getman et al. 2014b), does the distance from the centre predict a disk beyond each star's X-ray age? | ONC (391 stars, 86 K-band excesses): more disks towards the centre than the ages predict, 0.13 [0.07, 0.24] per dex of distance; the X-ray ages predict disks poorly; NGC 2024: nothing |
| 42 | `accretion_test.py` (`inputs`, `test`) | fixed in advance (`docs/accretion_test_plan.md`): the Sco-Cen and Orion tests with accretion (Gaia XP Hα, Delfini et al. 2025) in place of W1−W2 | the flag traces disks (odds ratio 11 against W1−W2); Sco-Cen: ages predict left-out subgroups (+19.1 ± 5.9, p = 0.004), Λ\* adds nothing (−1.3 ± 1.2); Orion: Kounkel's ages predict accretion (+9.2 ± 3.8); density trends weaker than with W1−W2 |
| 43 | `onc_core_test.py dario` | addendum to the ONC-core plan, committed before it was run: the same test with the HR-diagram ages of Da Rio et al. (2012) | the X-ray and HR ages do not correlate (ρ = −0.06); with HR ages the distance adds nothing (+0.4 ± 2.1; 0.37 [0.13, 1.23] per dex); neither age scale gives more disks at younger ages |
| 44 | `disc_standard_density.py` | made after the tests: the region-wide odds with the projected density within the 10th nearest member and the absolute density in place of Λ\* | Sco-Cen 1.78 and 1.82 (both significant); Orion 0.84 [0.60, 1.16] and 0.80 [0.58, 1.04], same direction, consistent with 1; Upper Sco and Taurus consistent with 1 |
| 45 | `disc_multiplicity.py` | made after the tests: Holm and Benjamini–Hochberg corrections over the 27 primary tests specified in advance | 13 with p < 0.05, 7 after Holm, 11 after Benjamini–Hochberg; the Orion and accretion age tests pass Benjamini–Hochberg (and Holm with the normal approximation) but not Holm with their permutation p |
| 46 | `disc_abs_density_gain.py` | made after the tests: does the absolute density (log n_abs) improve the predictions for Sco-Cen subgroups left out of the fit, as Λ\* was judged in S3? | no: ΔlnL = −4.0 ± 4.3 [−24.6, +13.2], better for 15 of 29 subgroups, although its coefficient fitted to all subgroups is 1.45 [1.19, 1.78] per dex; Λ\* on the same stars reproduces S3 (−5.6 ± 4.2) |
| — | `disc_aa_numbers.py` | the macros, tables and checked claims added for the A&A version | `data/numbers_disc_aa.tex`, `data/tab_disc_*.tex` |
| — | `disc_aa_figures.py` | the figures added for the A&A version (age scales, Sco-Cen predictions, age agreement) | `figures/disc_*.pdf` |
| — | `disc_paper_numbers.py` | the paper's macros and checked claims | `data/numbers_disc.tex` |
| — | `disc_figures.py` | the paper's figures: the regions on the sky over DSS2 colour images (`disc_regions`; STScI/NASA, coloured by CDS, fetched with the CDS hips2fits service and cached as `data/sky_dss2_*.jpg`; free for research with the DSS acknowledgement), the sign reversal (`disc_reversal`), the summary of held-out gains (`disc_scoreboard`) and the others | `figures/disc_*.pdf` |

## How the interpretation changed

1. The first reading of the Orion signal was **encounters**. Absolute
   densities (step 13) and the traceback (step 15) ruled that out.
2. The next was **age**, as a smooth gradient: the dense parts are older,
   but a smooth gradient explains only ~13 % (step 13).
3. The traceback showed that the disc-bearing outskirts came from the dense
   centres, and that the projected (2D) contrast misses the signal: the
   structure is three-dimensional (step 15).
4. Because disc loss is exponential in age, distinct populations do more
   than a smooth gradient with the same mean age. Kinematic populations
   (steps 16–17) and their ages (step 18) explain the difference between
   populations, and reveal 25 Ori's two-step history.
5. A weaker within-population effect remains, unexplained (step 18).
6. Larger spectroscopic samples (step 19) confirm the older cold population
   but do not find an age gradient within the warm populations: age below
   the resolution of the earlier indicators is now unlikely to be the cause.
7. A review asked whether the census or the statistics could manufacture the
   effect, and whether the traceback excludes encounters (step 20). They do
   not manufacture it; the traceback does not reach the embedded phase. The
   within-population residual is now described as an association of
   unresolved origin rather than an environmental effect.

Two earlier readings were corrected on the way: that age was the leading
explanation (SIMEX, step 10, did not support it as a covariate effect), and
that the effect was group-scale only (step 11 showed that was sample
composition).

## Caveats

- Orion discs are WISE W1−W2 strong discs; weak discs may behave
  differently.
- Λ\* is a contrast relative to each star's surroundings; absolute densities
  are bounds, with an assumed completeness factor of 3 (2–5).
- The traceback is ballistic and two-dimensional on the sky; it does not
  follow bound stars or reach the embedded phase.
- Velocity populations come from Gaussian mixtures; the ONC decomposition is
  sensitive to the settings, 25 Ori's is stable and confirmed in radial
  velocity.
- Absolute ages rest on literature calibrations (Hunt & Reffert ages,
  Hayashi contraction for log g, τ = 2–5 Myr for the disc decline).

## Reproducing

The numbers, tables and figures of the paper can be checked in minutes from the result files
with `python reproduce_disc_paper.py` (in `scripts/`), which needs the cached data products of
the archive; [`disc_archive.md`](disc_archive.md) describes the archive. The full sequence
of analyses is below (`python reproduce_disc_paper.py full` runs it).

```bash
cd scripts
python disc_environment.py      # needs network access to the Gaia archives (see the README on DR4 access)
python disc_validation.py
python wise_discs.py
python disc_density.py
python disc_robustness.py
python disc_age.py
python disc_fuv.py
python disc_fuv_full.py
python disc_specage.py
python disc_scale.py
python disc_review.py
python disc_age_env.py
python disc_ges.py
python disc_traceback.py
python disc_generations.py
python disc_populations.py
python disc_origins.py
python disc_spectra.py          # GALAH, LAMOST and APOGEE DR17 from VizieR; DR4 radial velocities from the Gaia archive
python disc_checks.py           # Spitzer classes from VizieR; the spatial null takes ~20 min
python disc_power.py inject      # injected effects (~25 min)
python disc_power.py perm        # subgroup-age permutations (~5 min)
python scocen_discs.py inputs; python scocen_discs.py power; python scocen_discs.py dryrun
python scocen_discs.py test      # ~1.5 h (10 000 age permutations); set OPENBLAS_NUM_THREADS=1 for the pooled runs
python scocen_posthoc.py         # checks made afterwards (~30 min, 4 000 permutations)
python disc_residual_check.py    # residual association, four assessments (~5 min)
python disc_referee.py all       # referee checks (~20 min)
python isochrones_fetch.py       # isochrone grids
python subgroup_ages.py phot; python subgroup_ages.py fit; python subgroup_ages.py validate
python subgroup_ages.py second   # joint-colour and HR-diagram ages
python subgroup_expansion.py     # needs DR4 radial velocities from the Gaia archive (cached, not committed)
python disc_age_scales.py; python disc_age_scales.py second; python disc_age_scales.py expansion
python disc_classes.py
python perseus_discs.py fetch; python perseus_discs.py inputs; python subgroup_ages.py fit perseus; python perseus_discs.py gate
python region_discs.py fetch vela; python region_discs.py inputs vela   # and cfn
python subgroup_ages.py fit vela cfn; python subgroup_ages.py second vela cfn; python subgroup_expansion.py vela cfn
python region_discs.py gate vela; python region_discs.py gate cfn
python positive_control.py; python positive_control.py published
python positive_control.py inject; python positive_control.py completeness
python disc_power.py scocen      # Sco-Cen injections
python disc_paper_numbers.py    # -> data/numbers_disc.tex, fails if a claim no longer holds
python disc_removal_limit.py
python disc_catalogue.py
python disc_design.py
python disc_physical_limits.py
python fried_test.py survival && python fried_test.py inputs && python fried_test.py test && python fried_test.py diagnostics && python fried_test.py grid
python onc_core_test.py inputs && python onc_core_test.py power && python onc_core_test.py test
python accretion_test.py inputs && python accretion_test.py test
python onc_core_test.py dario
python disc_standard_density.py && python disc_multiplicity.py
python disc_abs_density_gain.py
python disc_aa_numbers.py       # -> data/numbers_disc_aa.tex and tables, fails if a claim no longer holds
python disc_figures.py
python disc_aa_figures.py
```

Reference catalogues are fetched from VizieR on first use and cached in
`data/` (not committed).
