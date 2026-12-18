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
