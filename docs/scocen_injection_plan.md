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

## Results (2026-12-20)

Sample: 3547 stars, 253 with a W1−W2 excess, 29 subgroups. 100 draws per strength.

| injected odds per sd of Λ\* | S3 (left-out subgroups) | S4 (held-out sky blocks) |
|---|---|---|
| 0.59 (Orion's size) | 98% (median gain +33.4) | 100% (+26.6) |
| 0.70 | 75% (+14.9) | 68% (+10.4) |
| 0.80 | 19% (+6.4) | 18% (+4.4) |
| 0.90 | 5% (+0.6) | 0% (−0.2) |
| 1.00 (no effect) | 0% (−0.9) | 0% (−0.8) |

Binomial standard errors are at most 0.05. Detection reaches 90% at an odds of 0.63 per sd for both
tests (interpolated).

**Outcome, as specified.** Both tests detect an effect of Orion's size (0.59 per sd) in at least 98%
of the draws. The Sco-Cen null therefore excludes a density effect on disk occurrence beyond age as
strong as Orion's: any such effect is weaker than an odds of about 0.63 per standard deviation of
Λ\* (90% detection). Weaker effects, 0.7–0.9 per sd, are not excluded. Neither test gives a false
detection without an injected effect.

## What the limit allows, in disks (made after the tests, 2026-12-22)

`python scripts/disc_removal_limit.py` → `data/results_disc_removal_limit.json`. A process that removes
disks increasingly with Λ\* (odds of keeping a disk multiplied by R^(z − z_ref), z the standardised Λ\*,
z_ref its 5th percentile), at the 90% detection limit R = 0.63 per sd, could have removed 53% of the
inner disks of the 3547 Sco-Cen stars (64% in the densest tenth; 72% with z_ref the minimum). For
Upper Sco (Luhman & Esplin census, all disks, U1 limit 0.73 per sd): 30% (43%; 54%). Λ\* spans
several standard deviations, so a modest odds ratio per sd accumulates. Gaia-member densities within
the 8th-neighbour distance (a lower bound): Sco-Cen 5th–95th percentile 0.00–0.98 pc⁻³, median
0.034; Upper Sco 0.02–1.2 pc⁻³, median 0.16.
