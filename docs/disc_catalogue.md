# Catalogue of the disk study

`scripts/disc_catalogue.py` assembles two tables from the products of the other disk scripts; nothing is
refitted. They hold, for every star and subgroup of the study, the quantities used in the tests, so that the
tests can be repeated, or new ones made, without rerunning the pipeline.

```
python scripts/disc_catalogue.py   -> data/catalogue_disc_stars.ecsv (16 016 stars)
                                      data/catalogue_disc_subgroups.ecsv (72 subgroups)
```

Missing values are NaN (floats), −1 (integer flags) or an empty string. Ages are log10 of the age in years.

## Stars (`catalogue_disc_stars.ecsv`)

| column | unit | description |
|---|---|---|
| `region` | | Sco-Cen, Orion or Taurus |
| `dr4_source_id` | | *Gaia* DR4 source identifier |
| `group` | | Sco-Cen: SigMA subgroup (Ratzenböck et al. 2023a); Orion: LODESTAR group (ONC, 25 Ori/OB1a, lambda Ori, sigma Ori, Monoceros, other, field); Taurus: group of Krolikowski et al. (2021) |
| `subgroup_k18` | | Orion: subgroup of Kounkel et al. (2018), for stars of the test sample that belong to one |
| `X`, `Y`, `Z` | pc | heliocentric Galactic Cartesian position from the DR4 parallax |
| `lam_star` | | density contrast Λ\* (log2 of the observed over the expected number of neighbours at the most significant scale, k = 4–32; reference from the 4000, 2500 or 250 nearest neighbours in Sco-Cen, Orion and Taurus) |
| `n_abs` | pc⁻³ | members of the same catalogue within the distance to the 8th nearest member, in 3D (a lower bound on the stellar density, since faint and unlisted members are missing) |
| `classifiable` | | the star has a W1−W2 classification (Sco-Cen, Orion) or a class in the census of Esplin & Luhman (2019) (Taurus) |
| `disk_w12` | | 1 if W1−W2 lies more than 4σ above the photospheric locus at the star's BP−RP, 0 if not (Sco-Cen, Orion) |
| `disk_census` | | 1 for a disk of any kind in a published census: Luhman & Esplin (2020) in Upper Scorpius, Esplin & Luhman (2019) in Taurus |
| `disk_class` | | Taurus: class in Esplin & Luhman (2019) |
| `unblended` | | 1 if no *Gaia* source within 10″ is brighter than G + 3 mag |
| `in_test` | | the star is in the sample of the main disk test of its region |
| `n_now_ub`, `n_age_ub`, `n_peak_ub` | pc⁻³ | Orion test stars: density from sky separations within the 8th neighbour, multiplied by 3 for faint and missing members (an upper bound), at present, at the group's age along the straight-line traceback, and at its highest |
| `n_peak` | pc⁻³ | Upper Scorpius: highest density along the 3D traceback |
| `n_enc_100au` | | expected number of encounters within 100 au over the group's age (Orion: along the traceback; Upper Scorpius: along the 3D tracks) |
| `g0_now` | G₀ | present FUV flux from the region's hot stars, optically thin (Orion: 3D positions; Upper Scorpius) |
| `fuv_dose` | G₀ Myr | FUV flux integrated along the track over the group's age (Orion test stars; Upper Scorpius) |
| `g0_peak` | G₀ | highest FUV flux along the track |

## Subgroups (`catalogue_disc_subgroups.ecsv`)

| column | unit | description |
|---|---|---|
| `region`, `grouping`, `subgroup` | | region; grouping (SigMA, LODESTAR, Kounkel2018, Krolikowski2021); subgroup name |
| `n_fit` | | stars without an excess used in the isochrone fits |
| `lit_log_age` | log yr | literature age used in the main tests: Ratzenböck et al. (2023a), BHAC15 BP−RP, in Sco-Cen; Kounkel et al. (2018), colour–magnitude ages averaged over each top-level group, in Orion; the ages adopted for the LODESTAR groups; Krolikowski et al. (2021) in Taurus |
| `lit_AgeB-BpRp`, `lit_AgeP-BpRp`, `lit_AgeB-GRp`, `lit_AgeP-GRp` | log yr | Sco-Cen: the four age estimates of Ratzenböck et al. (2023a) |
| `{P,B,S0}_{bp_rp,g_rp}` | log yr | our isochrone age (PARSEC v1.2S, BHAC15, unspotted SPOTS) from the BP−RP or G−RP colour–magnitude diagram; `_lo`, `_hi`: the interval of the profile likelihood; NaN at the edge of the grid |
| `{P,B,S0}_joint` | log yr | the same, from both colours together |
| `{P,B,S0}_hr` | log yr | Orion (Kounkel subgroups): age from the Hertzsprung–Russell diagram built from APOGEE temperatures |
| `exp_age_myr`, `exp_age_lo`, `exp_age_hi` | Myr | expansion age (γκ)⁻¹ with its 95% interval, for subgroups whose expansion rate is above zero at the 95% level |
| `expanding` | | the subgroup expands at the 95% level |
| `n_test`, `n_disk` | | stars of the test sample, and those with a disk flag (W1−W2 in Sco-Cen and Orion, the census in Taurus) |
| `lam_star_median` | | median Λ\* of the subgroup's members |

The 14 age scales of the paper are `lit_log_age`, the nine `{P,B,S0}_{bp_rp,g_rp,joint}` columns, the three
`_hr` columns (Orion; Sco-Cen then uses the joint ages of the same model set) and the expansion ages.
