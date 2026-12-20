# Vela OB2 and Cepheus Far North (plan, step 1: inputs and ages)

Committed before anything below is computed and before any disk label of either region is used.
The steps and the gate are those of Perseus (`docs/perseus_plan.md`), which failed its gate
because patchy extinction made its ages depend on the colour. Both regions here have low
extinction and a wide spread of ages, the regime where Sco-Cen's ages worked. The risk is the
opposite one: few disks at these ages, which the power simulation of step 2 will measure.

## Members and subgroups

- **Vela OB2.** No public membership of the young association carries subgroup labels (the
  populations of Cantat-Gaudin et al. 2019 are not in their VizieR table; Armstrong et al. 2022
  have none). The subgroups are therefore the clusters of Hunt & Reffert (2023, J/A+A/673/A114)
  in the Vela OB2 volume. Rule: Galactic 250° < l < 275°, −16° < b < −2°, 250 < dist50 < 550 pc, at
  least 20 members, and a catalogue age (logAge50) below 7.7 (50 Myr), to leave out the older
  open clusters in the same direction (NGC 2516, Alessi 3 and others, 125–625 Myr). The
  cluster list was read, without any disk information, to write this rule; it gives 16 clusters
  of 7–34 Myr with catalogue A_V of 0.1–0.9 mag. Members: their member table, inside the tidal
  radius (`inrt`) with membership probability ≥ 0.5. The catalogue ages are used only for this
  selection; the tests use our ages.
- **Cepheus Far North.** Kerr et al. (2022, SPYGLASS II; J/ApJ/941/49 table 2): candidate members
  with their subgroup (SG 1–7). Their disk column is not used in this step.

## Inputs, ages and the gate

As for Perseus, unchanged, except for the size of the sky blocks, chosen to be about 7 pc at each
region's distance: 1° for Vela OB2 (about 400 pc) and 2.5° for Cepheus Far North (about 170 pc).

- Gaia DR4 through the ESA archive's DR3→DR4 neighbourhood table; DR4 photometry and radial
  velocities.
- WISE W1−W2 and W1−W3 flags with the study's classifier, used in this step only to remove stars
  with an excess from the isochrone fits and reported as totals.
- Λ\* (LODESTAR 3D, parallax/error > 20, RUWE < 1.4, k_bg = half the sample rounded to 50).
- Isochrone ages (five model sets; BP−RP, G−RP, joint) and expansion ages, unchanged.
- **Gate**, per region: G1 Spearman between BP−RP and G−RP ages ≥ 0.8 for PARSEC and BHAC15; G2 at
  least 6 subgroups with a PARSEC BP−RP age, spanning ≥ 0.3 dex; G3 Spearman between expansion and
  PARSEC BP−RP ages ≥ 0.5 where at least 5 subgroups have both.
- Reported as well, for choosing between the regions: the number of stars flagged by W1−W2 among
  the classifiable members of each region (a total, not by subgroup).

A region that passes goes to step 2 (power simulation and predictions, committed before its disk
labels are examined). If both pass, both go on; the power simulation decides how much each can
test.

## Code

`scripts/region_discs.py` (the Perseus code made general; `perseus_discs.py` calls it):

    python scripts/region_discs.py fetch  vela|cfn
    python scripts/region_discs.py inputs vela|cfn
    python scripts/subgroup_ages.py fit vela cfn; python scripts/subgroup_ages.py second vela cfn
    python scripts/subgroup_expansion.py vela cfn
    python scripts/region_discs.py gate   vela|cfn   -> data/results_{region}_gate.json

## Step 1 results (2026-12-20)

**Inputs.**

| | Vela OB2 | Cepheus Far North |
|---|---|---|
| members, groups | 4012 in 16 clusters | 549 in 7 subgroups |
| in DR4; passing the Λ\* cuts | 3932; 3331 (k_bg 1650) | 513; 381 (k_bg 200) |
| W1−W2 flags among classifiable members (total) | 24 of 1596 | 3 of 304 |
| W1−W3 flags (total) | 3 of 70 | 4 of 91 |

**Gate.**

| check | Vela OB2 | passes | Cepheus Far North | passes |
|---|---|---|---|---|
| G1 PARSEC BP−RP vs G−RP | 0.92 (15) | yes | 0.11 (7) | no |
| G1 BHAC15 BP−RP vs G−RP | 0.75 (16) | no | 0.35 (7) | no |
| G2 groups with a PARSEC age; range | 15; 0.62 dex | yes | 7; 0.43 dex | yes |
| G3 expansion vs PARSEC BP−RP | 0.67 (8 groups) | yes | 2 groups: not applied | — |

PARSEC BP−RP ages: Vela OB2 9.5–40 Myr (OC 0470, OC 0479 and Pozzo 1 youngest, about 10 Myr);
Cepheus Far North 14–38 Myr.

**Outcome, as specified: both regions fail the gate.** Vela OB2 fails on BHAC15 alone (0.75 against
0.80) and passes the other checks, including the expansion ages. Cepheus Far North fails on both model
sets. Neither region goes to step 2, and their disk labels stay unexamined beyond the totals above.

**The disk totals settle the question independently of the gate.** Vela OB2 has 24 stars with a
W1−W2 excess among 1596 classifiable members, Cepheus Far North 3 among 304 (Sco-Cen: 451; Orion:
218). At these ages few disks remain, and a test of held-out subgroups would have little power
even if the ages passed.
