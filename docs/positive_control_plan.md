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
