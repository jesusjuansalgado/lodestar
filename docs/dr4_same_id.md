# DR4 counterparts that the neighbourhood table missed

`scripts/fetch/12_fetch_dr4.py` linked both samples to Gaia DR4 only through
ARI's `gaiadr4_complements.all_dr_neighbourhood`. That table has no row for
many sources whose `source_id` did not change between releases, so those stars
were dropped without a message. The script now looks up the ids left without a
row in `gaiadr4.gaia_source` under the same id (as `taurus_discs.py` does) and
flags them `same_id`.

The published results (`results_dr4.json`, `results_disc_density.json`,
`results_disc_robustness.json`, `results_wise_discs.json`, `numbers_disc.tex`)
predate the fix and are unchanged. The rerun with the fix is in the same files
with a `_same_id` suffix; `results_dr4_same_id_impact.json` compares the two.

## How it was measured

Two complete runs of the chain, each in its own `LODESTAR_DATA` directory,
from the same SigMA and Zari+18 tables: `12_fetch_dr4.py` without the fallback
(BASE) and with it (NEW), each followed by `dr4_compare.py`,
`disc_environment.py`, `wise_discs.py`, `disc_density.py` and
`disc_robustness.py`. BASE reproduces the committed result files value for
value (2 892 values) and `numbers_disc.tex` byte for byte, so every difference
below is due to the fallback.

    python scripts/dr4_same_id_impact.py BASE NEW

## Recovery

| | Sco-Cen (SigMA, DR3 ids) | Orion (Zari+18, DR2 ids) |
|---|---|---|
| no neighbourhood row | 2 086 of 13 103 | 202 of 6 159 |
| in DR4 under the same id | 2 044 | 199 (all also in DR3 under that id) |
| still unmatched | 42 | 3 |
| recovered stars in the common sample | 1 726 (84 %; table-linked 83 %) | 164 (82 %; table-linked 82 %) |
| DR3/DR4 common sample | 9 111 → 10 837 | 4 870 → 5 034 |

The recovered stars are the same objects: DR3 and DR4 positions agree to
0.3 mas (median; 3.7 mas at 99 %) after propagation to the DR4 epoch, the
median G difference is 0.02–0.03 mag, and ESA's own
`gaiadr4.dr3_neighbourhood` links every one of them to the same id as its
nearest DR4 source.

The loss was not random. In Sco-Cen the table missed 2 % of the DR4
counterparts between G = 8 and 14, but 28–35 % of those fainter than G = 16
and 37 % of those brighter than G = 8 (60 of the 73 brighter than G = 6). The
young embedded groups lost most: ρ Oph/L1688 a third of its
common-sample members, Chamaeleon-I 32 %, CrA 25–26 %. The recovered stars
sit at higher Λ\* (median 1.49 against 1.19). In Orion the loss was 2–6 %
between G = 12 and 18.

## Downstream

**Λ\*.** It depends on the whole sample, so every star's contrast changes. In
Sco-Cen the shift on the 9 111 original stars has MAD 0.24 (5–95 %:
−0.47 to +0.61); 74 % move by more than 0.1, and 189 lose and 147 gain a
detection. In Orion the MAD is 0.06 and 16 % move by more than 0.1.

**WISE flags.** The photospheric locus is refitted on both regions, but only 3
of the original stars change class. The recovered Sco-Cen stars add 96 strong
discs to 350 (826 classifiable).

**Primary tests** (odds ratio of a disc per unit Λ\*, 95 % interval,
permutation p):

| test | published | with the fallback |
|---|---|---|
| Upper Sco, Luhman & Esplin | 0.99 [0.88, 1.12], p = 0.90, n = 843 | 0.97 [0.88, 1.07], p = 0.52, n = 1 033 |
| Orion, isolated stars, groups | 0.62 [0.48, 0.80], p = 0.002, n = 1 155 | 0.63 [0.50, 0.81], p = 0.003, n = 1 202 |

Taken in steps for Orion: recomputing Λ\* for the same stars gives 0.60
[0.47, 0.78]; adding the refitted flags and group labels, 0.61; adding the
recovered stars, 0.63. For Upper Sco each step gives 0.97.

The variants move as well. The Sco-Cen WISE test (all stars) goes from p = 0.042
to 0.016 at the same odds ratio (1.16 → 1.15). The Orion test stratified by
the W2-background tercile goes from p = 0.002 to 0.052, with an odds ratio of
0.58 → 0.64 [0.49, 0.85]. The sky-cell variants still include 1.

**Paper claims.** `disc_paper_numbers.py` run on NEW fails 3 of 152 claims.
One is a real change: in δ Sco the Luhman & Esplin disc fraction is now 6.9
points higher in overdensities than outside them (it was 1.5), so "WISE shows
a gap Luhman does not" no longer holds. The other two compare the new primary
test with result files that were not rerun: the sky-block bootstrap
(`disc_review.py`) and the independent-membership reproduction
(`disc_independent_groups.py`). Only the five scripts above were rerun; at
least 20 others read these samples (among them `disc_review.py`,
`disc_validation.py`, `disc_age.py` and the `phase_*` scripts).

## Not done here

- 38 of the 42 Sco-Cen stars still unmatched have a `probable_match` row in
  the official `gaiadr4.dr3_neighbourhood` to a DR4 source with a different
  id. Linking through that table rather than ARI's complement would recover
  them too.
- Before and after the fix, `dr4_compare` lets a star through when its RUWE
  or `unreliable_astrometry` is missing: the ECSV reads a missing value back
  as 0. That applies to 520 of the 9 111 Sco-Cen stars (588 of 10 837 with
  the fallback) and to 65 of the 4 870 in Orion, mostly
  `astrometric_params` 31 and 2079 solutions.
