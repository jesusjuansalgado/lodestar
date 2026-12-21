# Sco-Cen: a test of disk replenishment by late infall (plan, committed before it is run)

## Why

Kuffmeier et al. (2026, A&A 714, L6; arXiv:2609.17046) argue that disk fractions need not trace
the lifetimes of primordial disks, because late infall of ambient gas can replenish or rebuild
disks after collapse. In their model every disk generation disperses with one timescale τ_disk;
replenishment events arrive as a Poisson process whose rate decays as the gas disperses,
λ(t) = λ₀ exp(−t/τ_rep); and λ₀, set by the ambient gas density, the stellar density and the
capture cross-section, varies from region to region as ln λ₀ ~ N(μ, σ²_lnλ). The disk fraction of
a group of age t is

  P_disk(t | λ₀) = P_prim + P_rep − P_prim P_rep,  P_prim = exp(−t/τ_disk),
  P_rep = 1 − exp(−n),  n = λ₀ [exp(−t/τ_rep) − exp(−t/τ_disk)] / (1/τ_disk − 1/τ_rep).

Fitted to the Sco-Cen disk fractions of Polnitzky et al. (2026) they find τ_disk = 3.6 (+0.6/−0.8)
Myr, mean λ₀ = 0.10 (+0.18/−0.06) Myr⁻¹, τ_rep = 6.4 (+2.6/−1.8) Myr and σ_lnλ = 0.74
(+1.24/−0.47), and they name the key test: "whether regions of the same stellar age show a genuine
spread in disk fractions, as environmental variation in the replenishment supply predicts".

The disk study already has what that test needs: 29 Sco-Cen subgroups with ages, a hierarchical
model whose random subgroup intercepts measure the spread of disk occurrence between subgroups at
fixed age, predictions for subgroups left out of the fit, and injection–recovery simulations.

## What the model predicts for our data

With their best fit, the share of disks that are replenished grows with age, and so does the spread
of log-odds between coeval subgroups (computed from the equations above, 2×10⁵ draws of λ₀):

| age (Myr) | primordial fraction | replenished share of disks | s.d. of logit P_disk between coeval groups, σ_lnλ = 0.27 / 0.74 / 1.98 |
|---|---|---|---|
| 3 | 0.43 | 0.15 | 0.08 / 0.23 / 0.73 |
| 5 | 0.25 | 0.31 | 0.13 / 0.34 / 0.87 |
| 8 | 0.11 | 0.52 | 0.17 / 0.44 / 0.96 |
| 10 | 0.06 | 0.62 | 0.19 / 0.49 / 0.98 |
| 12.5 | 0.03 | 0.73 | 0.21 / 0.54 / 1.02 |

At small disk fractions a census that misses a constant fraction of disks shifts the log-odds by a
constant, so the spread is nearly independent of the census; our W1−W2 census can therefore test it
even though it finds fewer disks than the census Kuffmeier et al. fitted.

Two signatures follow. (1) The spread between coeval subgroups grows with age. (2) Because λ₀ is set
by the ambient gas and the stellar density, subgroups in gas-rich surroundings have more disks at
fixed age, increasingly so with age.

## What has already been seen

The Sco-Cen disk labels were used in the tests S1–S6 and their checks. The fitted spread of the
subgroup intercepts in model A (one value for all ages) is σ = 0.48 in log-odds; it includes the
effect of age errors. Not yet computed: the spread as a function of age, any measure of ambient
gas, and the power of the density test for an effect that increases disk occurrence.

## Data

- **Stars and disks**: the S1–S3 sample of `scripts/scocen_discs.py` (`load()`): 3547 unblended
  stars, 253 with a W1−W2 excess, in 29 SigMA subgroups with at least 10 classifiable stars.
- **Ages**: primary, the literature ages (Ratzenböck et al. 2023b, BHAC15 BP−RP) as in S1–S3;
  secondary, our joint PARSEC and BHAC15 ages and the expansion ages (`results_subgroup_ages.json`,
  `results_subgroup_expansion.json`).
- **Age errors per subgroup**, two versions that bracket the truth: (a) minimum, the formal 68%
  interval of the isochrone fit; (b) maximum, the robust standard deviation (1.4826 × MAD) of log
  age among the independent estimates of that subgroup (the four of Ratzenböck et al., our BP−RP and
  G−RP ages for PARSEC and BHAC15, and the expansion age where it exists).
- **Ambient gas**, at present (a proxy for the gas available over the last few Myr):
  - G1 (primary): the mean dust density within 10 pc of the subgroup's 3D centre in the 3D dust map
    of Edenhofer et al. (2024); if that map cannot be obtained, the map of Leike et al. (2020).
  - G2 (secondary): the 3D distance from the subgroup centre to the nearest voxel denser than the
    map's 99th percentile within 300 pc (proximity to a cloud), sign-reversed so that larger means
    more gas.
  - G3 (star level, for test I4): the dust density at each star's 3D position, smoothed over 5 pc.
  - Each standardised over the 29 subgroups (G3 over stars).
- **Extinction** of each subgroup (A_V from the age fits), as a control.

## Tests

**I1. Does the spread between coeval subgroups grow with age?** Model A (colour and G bins, log
subgroup age, random subgroup intercepts) with log σ_g = s₀ + s₁ (log t_g − mean log t). Statistic:
s₁ with its 95% profile-likelihood interval; also σ_g for the younger and the older half of the
subgroups (split at the median age) with intervals.

**I2. Ambient gas at fixed age.** Model A plus G1 and G1 × (log t − mean log t). Predicted:
positive coefficients for both. Statistics: Δln L for left-out subgroups against model A (as S1 and
S3), with standard errors, a subgroup bootstrap and the number of subgroups better predicted; the
coefficients with 95% Laplace intervals; a permutation of G1 among the subgroups (sequential, up to
400). Checks: with A_V added; with G2 instead of G1; on the joint PARSEC, joint BHAC15 and
expansion age scales.

**I3. Stellar density in the positive direction.** The injection–recovery test of
`docs/scocen_injection_plan.md` repeated with odds ratios 1.25, 1.5 and 1.7 per standard deviation
of Λ\*, to give the limit that the Sco-Cen null places on a density effect that adds disks.

**I4 (secondary). Gas within subgroups.** G3 with a separate intercept for each subgroup × colour × G
bin, as in the Λ\* tests; odds ratio per standard deviation with the 1° sky-cell bootstrap interval.

## Simulations, run before the tests

On the real stars, with their subgroups and ages; the only uses of the disk labels are the total
number of disks (to set the census factor) and model A's colour and G terms (nuisance terms).

- **Replenishment**: for each subgroup draw ln λ₀ ~ N(μ, σ²_lnλ) and compute P_disk at its true age;
  multiply by a census factor c so that the expected total matches the 253 observed disks; apply
  model A's colour and G terms; draw labels. σ_lnλ = 0.27, 0.74 and 1.98 (their 16th, 50th and
  84th percentiles), other parameters at their best fit. For I2, ln λ₀ = μ + β G1 + e with β set so
  that G1 explains 0, 25, 50 and 75% of σ²_lnλ.
- **No replenishment**: labels from model A itself (log-age relation, σ_g fitted), and from a
  single exponential with τ = 2.6 Myr (the joint fit of the paper).
- **Age errors**: the observed age of each subgroup is the true age times exp(ε),
  ε ~ N(0, σ²_ln t,g), with both error versions (a) and (b).
- 200 draws per case. Reported: the distributions of s₁ and of σ_old/σ_young under each model, the
  detection rate of I2 at each β, and the false-detection rates with no gas link and with no
  replenishment.

## Readings, fixed here

- **Power first.** If, under the maximum age errors, the 5–95% ranges of s₁ for σ_lnλ = 0.74 and for
  no replenishment overlap by more than half, I1 is reported as unable to decide and no conclusion
  is drawn from it. The same rule applies to I2 at β explaining 50% of the variance.
- **I1, against replenishment**: if the observed s₁ lies below the 5th percentile of the simulations
  with σ_lnλ = 0.74 under both age-error versions, the paper states that the spread between coeval
  Sco-Cen subgroups does not grow with age as replenishment with that dispersion predicts, and gives
  the largest σ_lnλ still allowed (observed s₁ above the 5th percentile).
- **I1, for replenishment**: if s₁ lies above the 95th percentile of the no-replenishment
  simulations under the maximum age errors, the paper states that the spread grows with age beyond
  what age errors produce, as replenishment predicts.
- **I2**: detected if Δln L exceeds two standard errors, the subgroup-bootstrap interval is above
  zero, the permutation p is below 0.05 and both coefficients are positive; then "consistent with
  replenishment that depends on the ambient gas", not proof of it. If the A_V check or the expansion
  ages remove the signal, it is attributed to age errors that follow extinction. If not detected,
  the paper gives the β excluded with 90% power.
- **I3, I4**: reported as limits.
- Outcomes are reported whatever they are.

## Not in scope

Kuffmeier et al.'s other diagnostics (accretion beyond the primordial lifetime, misaligned inner
and outer disks, decoupled chemistry) need spectroscopy or resolved imaging.

Code: `python scripts/infall_test.py inputs | sims | test` → `data/results_infall_test.json`.

## Inputs and simulations: results (2026-12-21)

`python scripts/infall_test.py inputs` and `sims` (I1 and I2 run separately: `sims i1`, `sims i2`; set
OPENBLAS_NUM_THREADS=1 for the pooled runs). Nothing in this step used the disk labels beyond their
total and model A's colour and G terms; the tests themselves have not been run.

**Inputs.** Age errors per subgroup: (a) median σ(ln t) = 0.06 (Ratzenböck et al. bounds; our own
BHAC15 BP−RP bounds for the 6 subgroups without them; floor 0.023, the grid step), (b) median 0.19
(spread of 5–9 independent estimates per subgroup). Gas: the Edenhofer et al. (2024) map (Zenodo
record 8187943, `mean_and_std_healpix.fits`; the dustmaps `fetch()` URL is outdated). G1, the mean
dust density within 10 pc, spans 4×10⁻⁵ to 1.2×10⁻² (map units), so it is standardised in log10, as
the unified model does for its quantities (decided before the test). G1 and G2 correlate
(r = 0.92); G1 is higher for younger subgroups (Spearman −0.36 with log age) and nearly independent
of the subgroups' A_V (+0.11). Dense threshold (99th percentile within 300 pc): 3.3×10⁻³.

**I1, spread growing with age** (200 draws per case; s₁ is the slope of ln σ_g per dex of age):

| simulated truth | age errors | s₁, median [5%, 95%] | σ_old / σ_young, median |
|---|---|---|---|
| replenishment, σ_lnλ = 0.27 | a / b | +0.01 [−9.0, +15.0] / +0.37 [−4.8, +8.4] | 1.24 / 1.20 |
| replenishment, σ_lnλ = 0.74 | a / b | +1.52 [−2.3, +14.3] / +1.42 [−2.0, +7.3] | 1.47 / 1.49 |
| replenishment, σ_lnλ = 1.98 | a / b | +2.23 [−1.0, +13.9] / +1.65 [−0.8, +4.6] | 1.85 / 1.73 |
| no replenishment, model A | a / b | −0.40 [−3.6, +3.5] / −0.46 [−2.4, +2.3] | 0.79 / 0.86 |
| no replenishment, one exponential | a / b | +0.43 [−16.2, +7.5] / +0.48 [−1.9, +3.0] | 0.97 / 1.08 |

The 5–95% ranges for σ_lnλ = 0.74 and for no replenishment overlap by 59–100% of the shorter range
(model A: 82% and 92%; one exponential: 59% and 100%). **By the rule fixed above, I1 cannot decide.**
Even at σ_lnλ = 1.98 the overlap with model A under the larger age errors is about 66%.

**I2, gas at fixed age** (σ_lnλ = 0.74; detection as specified):

| share of var(ln λ₀) explained by G1 | detected (age errors a / b) | median Δln L |
|---|---|---|
| 0 | 0.5% / 0.5% | −3.1 / −2.9 |
| 0.25 | 3% / 4.5% | +0.2 / +3.1 |
| 0.50 | 9% / 10% | +4.2 / +7.1 |
| 0.75 | 23% / 22% | +6.9 / +11.5 |

False detections are rare, but the power is low: 9–10% at a 50% share. **By the rule fixed above,
I2 cannot decide either.**

**Reading.** With 29 subgroups and a W1−W2 census, the Sco-Cen data cannot test the replenishment
model at the dispersion Kuffmeier et al. fitted. Their spread in log-odds (0.2–0.5) is comparable to
the binomial noise of small subgroups and to the effect of age errors. Following the plan, no
conclusion about replenishment will be drawn from I1 or I2; running them on the real labels would
add no information. I3 and I4 remain limits and can still be run.
