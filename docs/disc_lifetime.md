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
| 1 | [`disc_polnitzky.py`](../scripts/disc_polnitzky.py) | `results_disc_polnitzky.json` | Comparison with Polnitzky et al. (2026, A&A 707, A216), tau = 5.8 ± 0.3 Myr in Sco-Cen. In the 22 clusters both use, f0 exp(-t/tau) by binomial likelihood: our strong discs 3.7 [2.6, 5.4] Myr with BHAC15 BP-RP ages and 5.9 [4.2, 7.6] with PARSEC BP-RP; their census 4.6 [3.6, 6.0] and 7.5 [6.2, 9.1]. The age scale lengthens tau by a factor of 1.6, their broader census by a further 28%. Of 3 525 stars both classify, they find 98% of our discs and we find 66% of theirs. Refitted on the 32 matched clusters, their census gives 6.7 [5.6, 7.5] Myr; step 2 separates the remaining choices. |
| 2 | [`disc_polnitzky_fit.py`](../scripts/disc_polnitzky_fit.py) | `results_disc_polnitzky_fit.json` | Their fit reproduced: f0 exp(-(t - t0)/tau) on their 33 clusters, a Beta likelihood per cluster with a half-normal outlier component and their priors, sampled with an ensemble sampler. Fiducial 5.73 Myr against their 5.76; seven of their eight published values within 0.08 Myr; the RUWE < 1.4 subset gives 6.0 against 6.49 (unresolved). From their value to ours, one choice at a time: 5.7 -> 6.1 without the outlier component -> 6.6 with a binomial fit of f0 exp(-t/tau) -> 6.9 without the embedded subgroups -> 7.5 on the 22 shared clusters -> 4.6 with BHAC15 ages -> 3.7 with our census. Over all eight combinations of fit, age scale and census on the shared clusters, PARSEC ages lengthen tau by 1.9 on average (1.6-2.3), their census by 1.4 (1.2-1.7); their fit gives 0.79 of the binomial value. |

The two published values do not disagree about the discs: the e-folding time depends on the
age scale and the disc census by up to a factor of two each.

Next: kinematic ages per subgroup (inputs only, no disc labels); a test plan fixed before the
disc labels are used.

    python scripts/disc_polnitzky.py
    python scripts/disc_polnitzky_fit.py
    python scripts/lifetime_paper_numbers.py
