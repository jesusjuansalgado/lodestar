# Perseus as a fourth region (plan, step 1: inputs and ages)

Committed before anything below is computed and before any Perseus disk label is used.

## Why Perseus, and the risk

Perseus (about 300 pc) has two dense clusters, IC 348 and NGC 1333, and sparser Gaia groups, at
ages of about 1–5 Myr. It is independent of Orion, Sco-Cen and Taurus, so it can test the
age–density reading on new data. The risk is the one Orion showed. The ages span a narrow range,
and at this distance and extinction the subgroups may not be ranked reliably by age. Step 1
therefore ends with an age-precision check (the gate below) before any disk test is designed.

The published disk fractions of IC 348 and NGC 1333 are known. A test on Perseus cannot be blind
to them. The more informative parts are the subgroup-level predictions for the sparse groups and
the sign test across the region.

## Data

- **Members and subgroups.** Olivares et al. (2023, A&A 671, A1; VizieR J/A+A/671/A1, table C1):
  1052 Gaia DR3 candidate members in eight groups: IC 348 core (329), IC 348 halo (172), NGC 1333
  (84), Heleus (124), Alcaeus (127), Gorgophone core (46), Gorgophone halo (145) and Autochthe (25).
  It is a single homogeneous membership on DR3, covering both clusters and the sparse groups. Their
  per-star masses and extinctions come from their isochrone model and are not used.
- **Astrometry and photometry.** Gaia DR4 through the DR3→DR4 neighbourhood table, best match by
  angular distance and magnitude difference (sources without a neighbourhood row are looked up by
  their DR3 id), as for Taurus. DR4 G, BP, RP and their flux errors for the isochrone fits; DR4
  radial velocities for the expansion ages.
- **Disk census.** AllWISE photometry through the Gaia DR3 best-neighbour table, classified with the
  study's W1−W2 classifier (photospheric locus fitted on Orion and Sco-Cen; flag at 4σ), and the
  W1−W3 flag where W3 decides. In this step the flags are used only to remove stars with an
  infrared excess from the isochrone fits, and only their total numbers are reported.

## Inputs

- **Quality cuts** as for Taurus: `unreliable_astrometry` = 0, RUWE < 1.4, parallax/error > 20 for
  the density contrast. The isochrone and expansion fits use their own cuts (parallax/error > 10,
  RUWE < 1.4), as in the other regions.
- **Λ\*** with LODESTAR in 3D (heliocentric Galactic positions from DR4 parallaxes), with the
  study's configuration (k = 4, 8, 16, 32; q = 0.01; qref = 0.75). k_bg = half of the stars that
  pass the cuts, rounded to the nearest 50, with k_bg × 0.6 and × 1.6 as sensitivity values (as
  Taurus used 250, 150 and 400).
- **Sky blocks** of 1.5° in Galactic coordinates (about 8 pc at 300 pc, like Orion's 1° and
  Taurus's 3° blocks), for the later bootstrap and cross-validation.
- **Colour bins**: the study's BP−RP edges.
- **3D densities** (8th neighbour, completeness 1.5) and the encounter probability within 100 au
  over each group's age, as for Taurus.

## Ages

- **Isochrone ages**: `scripts/subgroup_ages.py`, unchanged: five model sets (PARSEC v1.2S,
  BHAC15, SPOTS with 0, 34 and 51% spots), BP−RP, G−RP and the joint fit. Stars without an infrared
  excess, at least 10 per subgroup. One A_V per subgroup, as elsewhere. Differential extinction
  within a subgroup widens the sequence and is absorbed by the intrinsic width.
- **Expansion ages**: `scripts/subgroup_expansion.py`, unchanged (every member with
  parallax/error > 10 and RUWE < 1.4, at least 20 per subgroup, expansion at 95%).
- **Literature**: Olivares et al.'s group ages, if available in their tables, are reported
  for comparison only.

## Gate: can Perseus's subgroups be ranked by age?

Perseus goes on to the power simulation and the pre-specified disk tests only if all of these
hold:

- **G1** (colour). Spearman between the BP−RP and G−RP ages of the same subgroups ≥ 0.8, for
  PARSEC and for BHAC15. Sco-Cen gave 0.95 and 0.89; Orion 0.47 and 0.62.
- **G2** (number and range). At least 6 subgroups with a PARSEC BP−RP age, spanning at least
  0.3 dex.
- **G3** (independent clock). If at least 5 subgroups have both an expansion age and a PARSEC
  BP−RP age: Spearman between them ≥ 0.5. If fewer have both, G3 is reported and not applied.

If the gate passes, step 2 fixes the primary age scale, the power simulation and the predictions
(sign test, held-out subgroups, Orion's and Sco-Cen's relations applied without refitting) before
any disk label is examined. If it fails, Perseus is reported as a region whose subgroups cannot be
ranked by age with these data, and the next region (NGC 2264 or Vela OB2) is taken up.

## Code and outputs

- `python scripts/perseus_discs.py fetch` → catalogues, DR4, AllWISE (cached)
- `python scripts/perseus_discs.py inputs` → `data/perseus_inputs.ecsv`,
  `data/results_perseus_inputs.json`
- Perseus is added as a region to `subgroup_ages.py` (`fit`, `second`) and `subgroup_expansion.py`,
  and the gate is written by `python scripts/perseus_discs.py gate` → `data/results_perseus_gate.json`.
