# Plan: the Sco-Cen and Orion tests with accretion in place of the W1−W2 excess

Written and committed before the test is run. Code: `scripts/accretion_test.py`. Before this plan, only the
numbers of our test stars in the catalogue of Delfini et al. (2025) and of those flagged as accreting were
counted (Sco-Cen 528 of 3547, Orion 106 of 1155, Taurus 85 of 216), not their subgroups, densities or ages.

## Why

The paper's disk tracer in Sco-Cen and Orion is a W1−W2 excess, warm dust in the inner disk. Accretion is an
independent tracer of the inner gas disk. Delfini et al. (2025, A&A 699, A145; VizieR J/A+A/699/A145) derive
accretion from the Gaia DR3 XP Hα pseudo-equivalent width for young stars within 500 pc and flag those that
accrete above the level of chromospheric emission.

## Labels (fixed here)

* Sample: the test stars of each region (the paper's samples: Sco-Cen, the 3547 unblended stars in SigMA
  subgroups with at least ten stars; Orion, the 1155 unblended stars of the four groups and their members in the
  subgroups of Kounkel et al. 2018) that have a Gaia DR3 Hα pseudo-equivalent width (`ew_espels_halpha` not null in
  `gaiadr3.astrophysical_parameters`, with the DR4 identifier equal to the DR3 one).
* accretor = 1 if the star is in the catalogue of Delfini et al. with `Flgabove` true; 0 otherwise.

## Validation of the tracer (before the tests; uses the disk labels, not the densities or ages)

* V1: among stars with a W1−W2 excess, the fraction of accretors must exceed that among stars without one, with an
  odds ratio of at least 5. If not, the accretion flag is taken not to trace disks in this sample (chromospheric
  emission of M dwarfs is the likely contaminant), the tests below are still run and reported, but they are not
  counted as evidence either way.
* V2 (reported): in Upper Scorpius, the accretor fractions of stars with a disk of any kind and without one in the
  census of Luhman & Esplin (2020), the unified-model sample.

## Tests (Sco-Cen primary; the machinery of `scocen_discs.py`, unchanged except the label)

* **A1**: the subgroup ages (Ratzenböck et al. 2023, BHAC15 BP−RP) predict the accretor fractions of subgroups left
  out of the fit (model A against A0; ΔlnL > 2 s.e., subgroup-bootstrap interval above zero, age permutation
  p < 0.05).
* **A2 (primary environmental test)**: Λ* added to the age (model B against A) for left-out subgroups. Held as an
  environmental effect if ΔlnL > 2 s.e. and the interval is above zero with the odds ratio per standard deviation
  below one; otherwise no detectable effect beyond age.
* **A3**: the odds of accretion per standard deviation of Λ* across the region, among stars of similar colour and
  brightness (the sign test of the paper), with the sky-cell bootstrap; compared with the W1−W2 result (1.83).
* **Reported**: the odds per standard deviation of Λ* among stars of the same subgroup; the age odds per dex.

## Orion (secondary)

* The odds of accretion per unit of Λ* among unblended stars of the same group, colour and brightness (the
  paper's Orion statistic, 0.62 for W1−W2), with the sky-cell bootstrap.
* For Kounkel's subgroups left out of the fit (the unified-model sample Orion-K), the subgroup ages against no
  ages (ΔlnL), if at least 20 accretors are in the sample.

## Limits

Gaia XP Hα is measured at low resolution; its sensitivity depends on the spectral type and the brightness
(G ≲ 17.6); the flag of Delfini et al. separates accretion from chromospheric emission statistically, not star by
star.
