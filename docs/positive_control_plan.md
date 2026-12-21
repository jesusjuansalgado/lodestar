# Positive control: Cygnus OB2 (plan, committed before the test is run)

The disk study finds no environmental effect on disk occurrence beyond what subgroup ages explain
(Sco-Cen; Orion depending on the age scale), and synthetic injections set limits on the effects it
could have missed. A referee can still ask whether the method would detect a real effect in real
data. Cygnus OB2 is the nearby association with the strongest reported effect: its disk fraction
falls as the far-ultraviolet (FUV) flux from its O stars rises (Guarcello et al. 2016, 2023). This
plan applies the study's statistics to it.

The effect is published, so this control is not blind. It measures sensitivity, not discovery. The
disk census is the published Spitzer-based one, not the study's WISE classifier, which cannot work
at 1.4 kpc (the WISE beam spans about 8000 au there). Only projected positions are used.

## Data

- **Members**: Guarcello et al. (2023, ApJS 269, 9; J/ApJS/269/9 table A1), the optical–infrared
  counterparts of the Chandra Cygnus OB2 Legacy Survey, with the class `member` from the Bayesian
  classification of Kashyap et al. (2023): 4787 stars. Their per-star masses and ages (from optical
  photometry, individual extinctions and isochrones) are used.
- **Disks**: their `Disk` tag (the classification of Guarcello et al. 2013: class I, flat
  spectrum and class II, including transition disks). Disk = any tag. No disk = no tag and both
  IRAC 3.6 and 4.5 µm magnitudes measured. Members with neither are undecided and left out.
- **Massive stars**: Wright et al. (2015, J/MNRAS/449/741): 167 stars with luminosity and
  effective temperature.

## Quantities

- **FUV flux** G0 at each member: the sum over the massive stars of L_FUV / (4π r²), with r the
  projected separation at 1.4 kpc (the distance of Wright et al. 2015; another distance shifts every
  log G0 by the same amount and leaves the odds per dex unchanged). L_FUV = L times the fraction of
  a blackbody's flux at T between 6 and 13.6 eV. In Habing units (1.6 × 10⁻³ erg s⁻¹ cm⁻²). No
  extinction between the stars, as in Guarcello et al. (2016): an upper bound.
- **Λ\***: LODESTAR in 2D on the projected positions (pc at 1.4 kpc) of all members, k = 4, 8, 16,
  32; q = 0.01; qref = 0.75; k_bg = half the members, rounded to 50.
- **Sample**: decided members with 0.5 ≤ M < 3 M☉. **Strata**: mass bins [0.5, 0.8), [0.8, 1.2),
  [1.2, 2.0), [2.0, 3.0) M☉, each with a separate intercept (the study's logistic model with fixed
  strata). Strata without both disks and diskless stars, or with fewer than 10 stars, drop out.
- **Sky blocks**: 0.25° (about 6 pc at 1.4 kpc, as the study's ~7 pc blocks), for the bootstrap and
  the cross-validation.

## Tests, fixed here

- **P1, detection.** Odds of a disk per dex of G0, with its 95% interval from 2000 resamples of
  sky blocks. Detected if the upper limit is below 1.
- **P2, held-out prediction.** Leave one block out: Δln L of the model with log G0 over the model
  with strata only, summed over the held-out blocks; 95% interval from 2000 resamples of the
  blocks' contributions. Detected if the gain and the interval's lower limit are above 0.
- **P3, age.** P1 with log age added, on the members with an age. The FUV effect survives the
  per-star ages if the upper limit stays below 1.
- **Reported**: Λ\* alone (odds per sd, block interval); Λ\* and log G0 together; log age alone;
  Spearman correlations of log G0 with Λ\* and with log age; the numbers of stars, disks and blocks.
- **Dry run**: 200 shuffles of the disk labels within the mass strata, 300 block resamples each;
  how often P1 and P2 declare a detection.

## Readings, fixed here

- P1 and P2 detect: the study's statistics recover a known FUV effect on disk occurrence in real
  data. If P3 also holds, the effect is not an artefact of the per-star ages (as far as those ages
  can be trusted at A_V of several magnitudes).
- P1 or P2 fails: with these data the method does not recover the published effect, and the weight
  of the study's nulls is reduced accordingly; reported as such.

Code: `python scripts/positive_control.py` → `data/results_positive_control.json`.

## Results (2026-12-20)

`python scripts/positive_control.py` → `data/results_positive_control.json`.

**Implementation notes.** Three of the 167 massive stars lack a luminosity or temperature
(164 used). The coordinates of the massive stars are sexagesimal in the catalogue and were parsed
as such. A floor of 0.01 pc on the projected separation keeps G0 finite for members that coincide
with a massive star (not in the plan; it affects only the highest values of G0).

**Sample.** 4787 members; 439 carry a disk tag. Sample (decided, 0.5–3 M☉): 2330 stars, 243 with
disks, in 22 sky blocks. log G0 (Habing): 3.2, 3.8 and 4.9 at the 5th, 50th and 95th percentiles.

| test | result | detected |
|---|---|---|
| P1 odds of a disk per dex of G0 | 1.25; model [0.98, 1.61]; blocks [0.97, 1.62] | no |
| P2 held-out gain of log G0 | +1.7 [−1.2, +4.7] over 22 blocks | no |
| P3 per dex of G0, with log age | 1.25; blocks [1.01, 1.57] (age: 0.62 per dex) | no |
| Λ\* alone, per sd | 1.18; blocks [1.08, 1.29] | — |
| Λ\* with log G0 | Λ\* 1.16 [1.01, 1.34]; G0 1.05 per dex | — |
| log age alone, per dex | 0.62; blocks [0.44, 1.01] | — |
| Spearman log G0 vs Λ\*; vs log age | +0.69; +0.03 | — |
| dry run, false detections in 200 shuffles | P1 0.045; P2 0.000 | — |

**Outcome, as specified: the positive control fails.** With these data the study's statistics do
not recover the published fall of the disk fraction with FUV flux. If anything, disks are slightly
commoner at high FUV and high Λ\*. The dry run behaves as intended.

**Diagnostic (after the test).** In this catalogue the disk fraction does not fall with FUV even
in simple bins: 0.07, 0.10, 0.09, 0.12 and 0.10 of the members of 0.5–3 M☉ across the quintiles of
G0. Only 9% of the X-ray members carry a disk tag. Guarcello et al. (2016, Sect. II–III; full
text checked) built their sample differently: the 1843 disk-bearing members selected in the
infrared by Guarcello et al. (2013), plus the 4479 X-ray candidate members without a disk as the
class III stars. With that sample they find a smooth decline of the disk fraction from about 40%
where the UV flux is low to about 18% near the O stars. The X-ray catalogue alone contains only
441 of the disk-bearing stars, and X-ray surveys detect disk-bearing stars less completely than
diskless ones. The failure therefore says more about this census than about the statistics: no
method could recover an effect that the binned fractions do not show. A control built on the published analysis's own
samples would be a new plan. Two further points, also after the test: per-star ages behave as
expected (fewer disks among older stars, 0.62 per dex), and in Cygnus OB2, as in Sco-Cen, disks are
commoner where Λ\* is high.

## Second control: the published sample (plan, committed before it is run)

The first control used the X-ray catalogue alone, in which the disk fraction is flat with FUV.
Guarcello et al. (2016) found the decline with a sample built from two selections, and this control
uses that sample. It also checks whether combining the two selections could produce a decline
by itself.

**Sample.**
- Disk-bearing: the 1843 infrared-selected disk-bearing stars of Guarcello et al. (2013,
  J/ApJ/773/135), together with the X-ray members that carry a disk tag (first control).
- Without disks: the X-ray members without a disk tag and without a counterpart within 1″ in the
  2013 catalogue, leaving out the massive stars of Wright et al. (2015) (counterpart within 1″) and
  members of 3 M☉ or more.
- J magnitude (UKIDSS; the 2023 catalogue's J for X-ray members, else the 2013 J) as the
  stratifier available for both selections; strata J < 13, 13–14, 14–15, 15–16 (16–17 added for
  the J ≤ 17 sample).
- **Primary sample J ≤ 16**, one of the cuts of Guarcello et al. (2016), who report a decline from
  35% to 19% with it. Secondary: J ≤ 17 and J ≤ 15. The contaminant purge of the 2016 paper is not
  repeated.

**Tests**, as in the first control: P1 (odds of a disk per dex of G0, block-bootstrap interval;
detected if below 1), P2 (leave-one-block-out gain; detected if it and its lower limit are above
0), and the dry run (200 shuffles within strata). FUV flux, blocks and the logistic model as before.

**Selection check, fixed here.**
- S1: among the infrared-selected disk-bearing stars with J ≤ 16, the fraction that the X-ray
  catalogue detects, as a function of G0 (odds of an X-ray detection per dex of G0, block interval;
  and by quintile). If the X-ray survey reaches deeper towards the centre, X-ray-selected diskless
  stars are also found more completely there, and the combined disk fraction falls towards high
  G0 even without any effect of the FUV. An interval above 1 is read as such a gradient.
- S2: P1 on the stars that both selections share in kind (X-ray members only, J ≤ 16; the first
  control's census with the J strata).

**Readings, fixed here.**
- P1 and P2 detect: the study's statistics recover the published decline from the published data.
  The positive control holds in the sense of sensitivity.
- If S1 also shows an X-ray detection gradient with G0 while S2 shows no decline, the published
  decline may come partly or wholly from combining selections of different spatial depth. That is
  reported as a caveat on the published effect, and the control is then weaker evidence of
  sensitivity.
- P1 or P2 fails: the published decline is not recovered even with the published sample.

Code: `python scripts/positive_control.py published` → `data/results_positive_control_published.json`.

## Second control: results (2026-12-20)

`python scripts/positive_control.py published` → `data/results_positive_control_published.json`.

**Implementation notes.** The classes and J magnitudes of the 2013 catalogue were listed before
the plan was written (no link to FUV was looked at). Of the 1843 infrared-selected disk-bearing
stars, 442 have an X-ray member within 1″. X-ray members not in the 2013 catalogue: 4340, of which
156 are massive stars or of 3 M☉ or more; 4182 without a disk tag are used, and 2 tagged ones are
added to the disks.

| sample | stars (disks) | disk fraction by G0 quintile, low to high | P1 per dex of G0 [block 95%] | P2 held-out gain [95%] | detected |
|---|---|---|---|---|---|
| J ≤ 16 (primary) | 2597 (528) | 0.28, 0.23, 0.22, 0.16, 0.14 | 0.57 [0.35, 0.76] | +15.0 [−2.6, +32.7] | P1 yes, P2 no |
| J ≤ 17 | 4474 (1026) | 0.31, 0.24, 0.24, 0.19, 0.16 | 0.55 [0.34, 0.71] | +31.0 [−1.4, +61.8] | P1 yes, P2 no |
| J ≤ 15 | 1117 (225) | 0.28, 0.21, 0.18, 0.16, 0.18 | 0.72 [0.32, 0.99] | −3.4 [−22.0, +7.6] | P1 yes, P2 no |

Dry run on the primary sample: false detections 3.5% (P1) and 0.5% (P2).

**Selection check.**
- S1: the X-ray catalogue detects 23%, 53%, 51%, 46% and 76% of the infrared-selected disk-bearing
  stars with J ≤ 16, from the lowest to the highest quintile of G0: odds of a detection 4.2 per dex
  of G0 [2.7, 8.0].
- S2: X-ray members only, J ≤ 16 (2310 stars, 239 disks): 0.94 per dex [0.72, 1.32]. No decline.

**Outcome, as specified.** The published decline is present in the published sample (27% to 14%
across the quintiles for J ≤ 16) and P1 detects it in all three samples. P2 does not: the gain from
log G0 in held-out sky blocks is positive but its interval reaches below 0 in every sample. By the
reading fixed in the plan, the decline is not recovered. S1 shows a strong gradient in the depth of
the X-ray census with G0, and S2 shows no decline within the X-ray selection. By the plan's
reading, the published decline may come partly or wholly from combining two selections of
different spatial depth, and Cygnus OB2 is weak evidence of the method's sensitivity.

**Diagnostic (after the test).** Part of the gradient is the survey footprint: 28% of the
infrared-selected disks in the lowest G0 quintile lie outside the area of the X-ray sources (their
convex hull), against 0–2% in the others. Inside it, the X-ray detection rate still rises from 23%
to 74%. Where the X-ray census is shallow, diskless stars are missed while infrared-selected disks
are not, and the combined disk fraction rises. A dependence of X-ray detection on the disks
themselves, or contaminants among the infrared-selected sources in the outskirts, would act in the
same direction. The data do not separate these from a real FUV effect.

## Third control: a known FUV effect injected into Orion (plan, committed before it is run)

Cygnus OB2 gives no clean real-data control. This control keeps every real ingredient except the
effect: Orion's members, their disk labels, positions, subgroups and ages, and their measured
present-day FUV fluxes (Anania et al. 2026, J/A+A/713/A57, matched by Gaia DR3 id). Disks are then
removed with a known dependence on the FUV flux, and the study's held-out tests are asked to find it.

**Data sets.** The study's unified-model sets (`data/unified_inputs.ecsv`), restricted to stars with
an Anania et al. FUV flux: Orion-L (the four named groups; spatial validation) and Orion-K (Kounkel
subgroups with ages; leave-one-subgroup-out). The sizes were counted before this plan: 700 stars
with 44 disks in Orion-L, 512 with 33 in Orion-K; log G0 0.6, 1.0 and 2.1 at the 5th, 50th and 95th
percentiles.

**Injection.** For a strength R (odds of a disk per dex of G0), each disk-bearing star keeps its disk
with probability p′/p, where p is the observed disk fraction of its subgroup × colour stratum (capped
at 0.99) and p′ = logistic(logit p + ln R × (log G0 − min log G0)). Disks are only removed. Strengths:
R = 0.57 (what the study's statistics measure in the published Cygnus OB2 sample, J ≤ 16), 0.3 and
0.15; 20 random injections each. The observed data (no injection) are the reference.

**Detectors** (the unified model: colour bins, subgroup age, random subgroup intercepts):
- D1 (Orion-L, spatial: 1° sky blocks, 10 folds, 5 repeats): log G0 added to model A; detected if
  the held-out gain exceeds 2 standard errors.
- D2 (Orion-L, spatial): Λ\* added to model A (model B, the study's density test); detected as D1.
  This asks whether an FUV effect would show up in the study's density statistic.
- D3 (Orion-K, leave one subgroup out): log G0 added to model A; detected if the gain exceeds 2
  standard errors and the subgroup-bootstrap interval is above 0.
- D4 (Orion-L, full fit): odds per dex of G0 with its 95% Laplace interval; median over injections
  and the fraction with the interval below 1.

**Reported.** Detection rates of D1–D4 for each R and for the observed data; the median recovered
odds against the injected R.

**Readings, fixed here.** If D1 detects R = 0.57 in at least 80% of the injections, the Orion data
and the study's held-out tests would see an FUV effect of the size measured in Cygnus OB2. If not,
the smallest R detected in 80% of the injections is the size of FUV effect that Orion can test, and
the paper states that limit. D2 tells whether the study's density test, not the FUV flux, would have
registered such an effect.

Code: `python scripts/positive_control.py inject` → `data/results_positive_control_inject.json`.

## Third control: results (2026-12-20)

`python scripts/positive_control.py inject` → `data/results_positive_control_inject.json`.

**Samples.** Orion-L: 700 stars with an FUV flux, 44 disks (3 of the four named groups have FUV
fluxes); Orion-K: 512 stars, 33 disks, 12 subgroups. log G0: 0.64, 1.0 and 2.06 at the 5th, 50th
and 95th percentiles.

**Observed data (no injection).** Odds per dex of G0 1.11 [0.45, 2.70]; D1 −1.3 ± 0.5; D2 (Λ\*)
+3.0 ± 2.3; D3 −6.5 ± 2.8. Nothing is detected.

| injected odds per dex of G0 | disks left in Orion-L (median) | recovered odds per dex (median) | D1 | D2 | D3 | D4 |
|---|---|---|---|---|---|---|
| 0.57 | 28 | 0.74 | 0% | 5% | 0% | 5% |
| 0.30 | 18 | 0.42 | 0% | 20% | 0% | 5% |
| 0.15 | 14 | 0.28 | 5% | 15% | 0% | 10% |

Detection rates over 20 injections each.

**Outcome, as specified.** D1 does not detect R = 0.57, and no strength tried reaches 80%. The
Orion data cannot test an FUV effect on disk occurrence of the size measured in Cygnus OB2, nor one
four times stronger. The paper must state this limit: Orion's null for the FUV flux is
uninformative.

**Diagnostic (after the test).** Three reasons, all visible in the numbers. (1) Few disks: 44 with
an FUV flux, and fewer than 30 once an effect of this size removes some. (2) A narrow FUV range:
most stars lie between G0 ≈ 4 and 100, against 10³–10⁵ in Cygnus OB2. (3) Most of the FUV
variation is between subgroups (64% in Orion-L, 81% in Orion-K), where the model's subgroup
intercepts absorb it. The recovered odds are attenuated towards 1 for the same reason. The test of
an environmental effect within subgroups only uses the within-subgroup spread of log G0, a
standard deviation of 0.2–0.3 dex.

## Fourth step: the Cygnus OB2 decline corrected for completeness (plan, committed before it is run)

The second control found that the X-ray catalogue detects 23% of the infrared-selected disk-bearing
stars at low FUV and 76% at high FUV, and that within the X-ray selection there is no decline. This
step asks whether the published decline survives once the spatial completeness of the two surveys
is corrected. No official completeness maps are public, so the maps are built from the catalogues.

**X-ray exposure map.** For each of the 7924 sources of the Chandra catalogue (Wright et al. 2023,
J/ApJS/269/7), the ratio of net counts to energy flux (full band) is proportional to the effective
exposure at its position. The map is the median of this ratio over the 30 nearest sources on the
sky. A source is detected if it gives at least C net counts, with C the 5th percentile of the net
counts of all sources; the local flux limit is F_lim = C / E.

**Detection probability of a diskless member.** For each J bin (as in the second control), the
reference distribution of X-ray fluxes is that of the X-ray members without a disk in the deepest
quarter of the exposure map. The probability that a diskless member of that J bin is detected at a
position is the fraction of the reference fluxes above F_lim there, with a floor of 0.1.

**Infrared completeness.** The fraction of X-ray members with IRAC 3.6 and 4.5 µm magnitudes among
the 50 nearest X-ray members of the same J bin. It is applied to the disk-bearing stars only in a
secondary version, because disks are brighter in the infrared than the stars used to measure it.

**Corrected test (primary).** The published sample of the second control, J ≤ 16. Each diskless
X-ray member is weighted by the inverse of its detection probability; disk-bearing stars have weight
1. The odds of a disk per dex of G0 come from the weighted logistic model with the J strata; the
95% interval from 2000 resamples of 0.25° sky cells (the weights recomputed in each). The disk
fraction in quintiles of G0, corrected in the same way.

**Secondary.** (a) The infrared completeness applied to the disks as well. (b) A flux-limited
X-ray sample, complete over the whole field: X-ray members with F_X above the flux limit of the
shallowest 5% of the exposure map, any disk status, J ≤ 16; odds per dex of G0. (c) The
uncorrected numbers of the second control for comparison.

**Readings, fixed here.** Corrected interval below 1: the decline survives the completeness
correction, and Cygnus OB2 becomes a usable positive control with this correction. Corrected
interval including 1 with the point estimate moving towards 1: the published decline is
explained, at least in part, by the spatial completeness of the X-ray census. In every case the
correction depends on assumptions stated above (the reference flux distribution and the exposure
proxy), and is reported as such.

Code: `python scripts/positive_control.py completeness` → `data/results_positive_control_completeness.json`.

## Fourth step: results (2026-12-21)

`python scripts/positive_control.py completeness` → `data/results_positive_control_completeness.json`.

**Exposure map.** Built from all 7924 Chandra sources; detection threshold C = 3 net counts. The
median exposure at the sample stars rises by a factor of about 3 from the lowest to the highest
fifth of G0 (0.55, 0.87, 1.00, 1.49 and 1.74 relative to the median).

| sample, J ≤ 16 | stars (disks) | odds per dex of G0 [block 95%] | disk fraction by G0 quintile |
|---|---|---|---|
| uncorrected (second control) | 2595 (527) | 0.57 [0.36, 0.75] | 0.28, 0.23, 0.22, 0.16, 0.14 |
| corrected for X-ray completeness (primary) | 2595 (527) | 0.59 [0.37, 0.78] | 0.26, 0.22, 0.21, 0.16, 0.14 |
| also corrected for infrared completeness | 2595 (527) | 0.61 [0.39, 0.79] | 0.27, 0.23, 0.22, 0.16, 0.15 |
| flux-limited X-ray sample, complete over the field | 2146 (230) | 0.93 [0.71, 1.29] | — |

The weights are small: median 1.02, 90th percentile 1.07, largest 1.85. For diskless members with
J ≤ 16, the X-ray fluxes in the deepest quarter of the map lie almost all above the flux limit of
the shallowest parts, so the X-ray census of diskless stars at these magnitudes is nearly complete
everywhere.

**Outcome, as specified.** The corrected interval is below 1: the decline survives the
completeness correction. With this correction, our statistics detect the published decline as an
odds ratio. The held-out test of the second control (not repeated here) did not detect it.

**After the run (not in the plan).** (1) A fix: in the secondary version, the corrected quintile
fractions now weight the disks as well as the diskless stars (the odds were already weighted).
(2) Inside the X-ray footprint (the convex hull of all Chandra sources; 33 stars, 30 of them
disk-bearing, lie outside): uncorrected 0.66 [0.46, 0.85], corrected 0.68 [0.48, 0.88]; the
decline remains, slightly weaker.

**Reading.** This revises the diagnostic of the second control. The depth gradient of the X-ray
survey does not explain the published decline: diskless stars at J ≤ 16 are bright enough in X-rays
to be detected across the field. What remains unexplained is the flat disk fraction within the X-ray
selection, including a flux-limited sample complete over the field (0.93 [0.71, 1.29], which
excludes the published size at its lower edge). The two selections therefore find different
disk-bearing populations at low FUV: the infrared-selected disks there are rarely detected in X-rays
(23%). They could be disk-bearing members fainter in X-rays than the diskless stars (accreting stars
are, on average), or contaminants among the infrared-selected sources, which would be commonest where
the member density is lowest. The data do not decide between them.
