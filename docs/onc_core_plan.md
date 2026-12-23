# Plan: disk occurrence beyond age in the cores of the ONC and NGC 2024

Written and committed before the test is run. Code: `scripts/onc_core_test.py`. Before this plan, only the
numbers of stars with and without a disk flag in each cluster were looked at (ONC 86 of 391 with a K-band
excess; NGC 2024 73 of 112 with a disk), not their positions or ages.

## Why

The Gaia sample of the paper does not reach the ONC: no member lies within 1 pc of θ¹ Ori C. Getman et al.
(2014b, ApJ 787, 109; VizieR J/ApJ/787/109) give, for X-ray-selected members of the ONC and NGC 2024 within about
1 pc of their centres, an age for each star (AgeJX, from the X-ray luminosity and the J magnitude), the projected
distance from the cluster centre R and a disk flag (ONC: K-band excess or not; NGC 2024: infrared disk or not).
These are the scales of the core–halo age gradients. The question is the paper's: does the position in the
cluster add information on disk occurrence beyond the age of each star?

## Sample and variables (fixed here)

* Stars with a finite age and a disk flag (ONC: Ks or noKs; NGC 2024: DSK or NOD).
* disk = 1 for Ks or DSK, 0 for noKs or NOD.
* x_age = log10 AgeJX; x_LX = log LX (a proxy for stellar mass, on which both the age estimate and the detection of
  an excess depend); x_R = log10 R (pc), R from the table. Secondary: x_Σ = log10 of the projected density of
  catalogue members within the distance to the 10th nearest member of the same cluster.

## Model and tests

Logistic regression with a weak Gaussian prior (sd 5 on the intercept, 2.5 on slopes), predictors standardised
within the sample.

* **P1 (primary, ONC)**: does x_R add to x_age + x_LX? Ten-fold cross-validation, 50 repeats with different
  random folds stratified by disk flag; ΔlnL (summed over stars, averaged over repeats) with the standard error
  from the pointwise differences; and the odds ratio per dex of R from the full fit with a 95% interval from 2000
  bootstrap resamplings of the stars.
* **P2 (ONC)**: does x_age add to x_R + x_LX? Same set-up.
* **Readings of P1** (the sign matters):
  - odds ratio per dex of R above 1 with the interval excluding 1 and ΔlnL > 2 s.e.: fewer disks towards the
    centre than the ages predict, the direction of an environmental effect. Age errors cannot produce this sign if
    the core is younger than the outskirts (checked by the Spearman correlation of x_age and x_R, reported first),
    because then noisy ages would leave an excess of disks, not a deficit, towards the centre.
  - interval including 1 and |ΔlnL| ≤ 2 s.e.: position adds nothing detectable beyond age; the detection limit is
    given by the power simulation below.
  - odds ratio below 1 with the interval excluding 1: more disks towards the centre than the ages predict,
    consistent with residual age structure (noisy ages), not with disk removal.
* **Secondary** (reported whatever the outcome): the same tests in NGC 2024 and in both clusters together (with a
  separate intercept per cluster); x_Σ in place of x_R; P1 without x_LX.

## Power (run before the test, without disk labels)

Labels are drawn from the model with the observed ages and positions, an age dependence of −4.2 per dex (Orion's
age relation of the paper, 0.28 per factor of two), the overall disk fraction of the sample, and an added
dependence on x_R with odds ratios of 1.5, 2, 3 and 5 per dex of R (100 simulations each, and 100 without an
effect). For each, the fraction of simulations in which P1 reads as an environmental effect.

## Limits

AgeJX ages carry errors of a few tenths of a dex for individual stars; a K-band excess traces only the innermost,
hottest dust, so it misses weaker disks; the X-ray selection is incomplete towards faint, low-mass members.
