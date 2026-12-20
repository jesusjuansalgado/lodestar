# Sco-Cen: what the density-beyond-age test can detect (plan, committed before it is run)

In Sco-Cen, density (Λ\*) adds no significant information on disk occurrence beyond subgroup age
on any age scale (S3: Δln L = −5.6 [−28.5, +12.5] with the literature ages). The earlier
injections (`scripts/disc_power.py`) set the power of such nulls in Upper Sco and Taurus, not
across Sco-Cen's 29 subgroups. This step gives the Sco-Cen null its scope.

**Data.** The S1–S3 sample of `scripts/scocen_discs.py` (`load()`): isolated stars with a WISE
W1−W2 classification in the 29 SigMA subgroups with at least 10 such stars, literature ages
(Ratzenböck et al. 2023b, BHAC15 BP−RP), the unified model (colour and G bins, subgroup age,
random subgroup intercepts).

**Injection** (as U2 for Upper Sco). Labels drawn from the full fit of model A (its linear predictor,
random intercepts included) plus ln R times the standardised Λ\*: R = 0.59 (Orion's odds per sd in
the comparison table), 0.7, 0.8, 0.9 and 1.0 (no effect: the false-detection rate), with 100 draws
each. Because the labels keep model A's age relation, a detection means Λ\* is found beyond age.

**Detectors.**
- S3, as specified for Sco-Cen: leave one subgroup out, model B (A + Λ\*) against A; detected if the
  gain exceeds 2 standard errors and the subgroup-bootstrap interval is above 0.
- S4 (spatial): model B against A over held-out 1° sky blocks (10 folds, 3 repeats); detected if the
  gain exceeds 2 standard errors.

**Reported.** Detection rate with its binomial error for each R and each detector; the median gain;
the R at which detection reaches 90% (interpolated as for the earlier injections).

**Readings, fixed here.** If S3 or S4 detects R = 0.59 in at least 80% of the draws, the Sco-Cen null
excludes a density effect of the size seen in Orion; the paper quotes the 90% limit. If not, the
paper states the smallest R that each test detects with 90% power and that Sco-Cen's null does not
exclude an Orion-size effect.

Code: `python scripts/disc_power.py scocen` → `data/results_disc_power_scocen.json`.
