# Plan: a test of external photoevaporation with the FRIED v2 mass-loss rates

Written and committed before the test is run on any disk label (the disk data of both samples have been seen
in earlier tests). Code: `scripts/fried_test.py`. The grid: `data/fried_v2/` (Haworth et al. 2023, MNRAS 526,
4315, online supplementary data, CC BY 4.0), 36 files of 360 models each.

## Question

The density and FUV tests of the paper use proxies. Here the proxy is replaced by a physical prediction: for
each star, the probability S that external photoevaporation, at the FRIED v2 mass-loss rates and the star's own
FUV history, has dispersed its disk by the age of its subgroup. Two questions:

1. **Prediction**: do these probabilities improve the prediction of which stars have disks, beyond the subgroup
   ages? (The rates at face value, f = 1.)
2. **Limit**: by what factor f can the FRIED v2 rates be scaled before the data reject them?

## Disk model (fixed here)

* 1D viscous α-disk, ν = α c_s²/Ω with T = 280 K (R/1 au)^−1/2 and μ = 2.3, so ν ∝ R; α = 10⁻³.
* Initial surface density Σ ∝ (R/R_c)^−1 exp(−R/R_c) (Lynden-Bell & Pringle 1974). A population of 20 initial
  disks per star mass: log10(M_d0/M*) on a uniform grid of five values in [−2, −1] and R_c on a uniform grid of
  four values of log R_c in [log 10 au, log 100 au].
* Grid: 150 cells, logarithmic, 0.5–1000 au; zero torque at the inner edge (mass accreted onto the star), no flux at
  the outer edge; implicit (backward Euler) viscous step of 2500 yr.
* External photoevaporation as in Sellek et al. (2020) and Coleman & Haworth (2022): at each step the FRIED v2 rate
  Ṁ(R_i) is evaluated at every cell with R_d = R_i and the cell's Σ (through Σ_1au = Σ R_i / 1 au, linear
  interpolation in log Ṁ, log R_d, log Σ_1au and log G0, clipped to the grid); the truncation radius is the cell
  where Ṁ is largest; f Ṁ(R_t) dt is removed from the cells outside it in proportion to their mass.
* Subset of the grid: fPAH,d = 1 with grain growth (the authors' fiducial subset).
* A disk is dispersed when its mass falls below 10⁻⁶ M☉. The model has no internal photoevaporation, so S is the
  probability of surviving external photoevaporation alone; the age dependence of the data, which includes every
  other dispersal process, is carried by the subgroup ages.
* S(M*, G0, t; f) is tabulated for M* ∈ {0.1, 0.3, 0.6, 1.0, 1.5} M☉, G0 ∈ {1, 2, 5, 10, 20, 50, 100, 300, 1000} and
  f ∈ {0.1, 0.3, 1, 3, 10, 30, 100}, as the fraction of the 20 initial disks not dispersed by t; for each star it is
  interpolated in log M*, log G0 and t.

## Inputs for each star (fixed here; no disk labels)

* FUV: the time-averaged flux along the star's track, G0_eff = (FUV dose)/(subgroup age), from the products used in
  the paper (Upper Scorpius: `fuv_upper_sco.ecsv`; Orion: `inv_fuv_history_stars.ecsv`).
* Mass: BHAC15 isochrone at the subgroup's literature age; the star is moved back along the reddening vector
  (A_G = 1.9 E(BP−RP)) to the isochrone, as in `disc_inv_mass.py`; clipped to 0.1–1.5 M☉.
* Age: the literature subgroup age (Upper Scorpius: Ratzenböck et al. 2023, BHAC15 BP−RP; Orion: Kounkel et al.
  2018).

## Samples

* **Primary**: Upper Scorpius, the census of Luhman & Esplin (2020), disks of every kind, the stars of the unified
  model (`unified_inputs.ecsv`, set Upper Sco).
* **Secondary**: Orion, W1−W2 disks, stars in the subgroups of Kounkel et al. (2018) (set Orion-K).

## Statistics

The model of the tests (`disc_unified_model.py`, model A: colour and brightness bins, subgroup age, random subgroup
intercepts) with an offset ln S_i(f) in the linear predictor.

* **P1 (prediction, f = 1)**: for subgroups left out of the fit, ΔlnL of the model with the offset against the model
  without it, with the standard error from the differences between stars. Reading: ΔlnL > 2 s.e., the FRIED
  prediction adds information; ΔlnL < −2 s.e., it makes the predictions worse (the rates overpredict disk loss at
  these fluxes); otherwise no detectable effect.
* **P2 (limit)**: the profile of the Laplace log marginal likelihood over f ∈ {0, 0.1, 0.3, 1, 3, 10, 30, 100}
  (f = 0: no external photoevaporation); f is excluded when 2[ℓ(f̂) − ℓ(f)] > 3.84, with f̂ the best value on the
  grid.
* **Reported**: the mean predicted loss 1 − ⟨S⟩ at f = 1 for each sample, the range of G0_eff, and P1 and P2 for the
  secondary sample.
* **Secondary checks** (reported whatever the outcome), each with P1 and the mean predicted loss at f = 1: the grid
  subsets fPAH,d = 0.1 with grain growth and fPAH,d = 1 with ISM-like dust; α = 10⁻⁴; the present G0 in place of
  G0_eff.

## Limits of the test

The disk population, α and the temperature profile are assumptions; the secondary checks show how far the
result depends on them. FUV fluxes are optically thin from the present hot stars and miss any extinction; the
tracks start after gas expulsion.
