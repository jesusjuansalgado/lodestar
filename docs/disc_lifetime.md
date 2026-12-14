# How long do protoplanetary discs last?

A study that follows from the [disc-environment study](disc_environment.md). Its joint model
gives one e-folding time of the disc fraction for Orion, Sco-Cen and Taurus. That value
depends on the ages behind it: published e-folding times for the same Sco-Cen subgroups and
the same isochrone ages differ by a factor of two. This study separates the parts of that
difference that come from the stellar models and from the discs that are counted, and puts
disc fractions on a kinematic clock from *Gaia* DR4.

Every number in the accompanying paper is a macro in
[`data/numbers_lifetime.tex`](../data/numbers_lifetime.tex), written by
[`scripts/lifetime_paper_numbers.py`](../scripts/lifetime_paper_numbers.py), which also checks
the claims the text makes. The disc-environment numbers
([`data/numbers_disc.tex`](../data/numbers_disc.tex)) are not changed by this study.

| step | script | result file | what it found |
|---|---|---|---|
| 1 | [`disc_polnitzky.py`](../scripts/disc_polnitzky.py) | `results_disc_polnitzky.json` | Comparison with Polnitzky et al. (2026, A&A 707, A216), tau = 5.8 ± 0.3 Myr in Sco-Cen. In the 22 clusters both use, f0 exp(-t/tau) by binomial likelihood: our strong discs 3.7 [2.6, 5.4] Myr with BHAC15 BP-RP ages and 5.9 [4.2, 7.6] with PARSEC BP-RP; their census 4.6 [3.6, 6.0] and 7.5 [6.2, 9.1]. The age scale lengthens tau by a factor of 1.6, their broader census by a further 28%. Of 3 525 stars both classify, they find 98% of our discs and we find 66% of theirs. Refitted on all 32 of their clusters, their census gives 6.7 [5.6, 7.5] Myr: fitting choices account for the rest. |

Next: reproduce the published 5.8 Myr with its fitting choices; kinematic ages per subgroup
(inputs only, no disc labels); a test plan fixed before the disc labels are used.

    python scripts/disc_polnitzky.py
    python scripts/lifetime_paper_numbers.py
