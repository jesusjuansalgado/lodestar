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
