# Disk classes of the WISE census (science plan WP4)

## What the WISE flags contain (2026-12-18)

`python scripts/disc_classes.py` → `data/results_disc_classes.json`.

The census (`scripts/wise_discs.py`) flags a star when its W1−W2 colour (`disc12`) or its W1−W3
colour (`disc13`, only where the photosphere would be detected in W3) lies more than 4σ above the
photospheric locus at the star's Gaia BP−RP. In Upper Sco, Luhman & Esplin (2020) classify every
member from Spitzer and WISE excesses, with the scheme of Luhman & Mamajek (2012) and Esplin et al.
(2018). For the 1264 Sco-Cen stars matched to their table:

| Luhman & Esplin class | stars | W1−W2 classifiable | W1−W2 flagged (recall) | share of W1−W2 flags | W1−W3 classifiable | W1−W3 flagged (recall) |
|---|---|---|---|---|---|---|
| full | 213 | 147 | 123 (0.84) | 0.87 | 42 | 40 (0.95) |
| evolved | 34 | 22 | 10 (0.45) | 0.07 | 8 | 5 (0.62) |
| transitional | 15 | 13 | 4 (0.31) | 0.03 | 4 | 4 (1.00) |
| evolved or transitional | 12 | 4 | 4 | 0.03 | 0 | 0 |
| debris/evolved transitional | 110 | 71 | 0 (0.00) | 0.00 | 48 | 2 (0.04) |
| class III | 848 | 619 | 1 (0.00) | 0.01 | 254 | 1 (0.00) |

**Reading.** A W1−W2 excess selects full disks: 87% of the flagged stars are full disks in Luhman
& Esplin's classification, 13% evolved or transitional disks, and one is a class III star. It
recovers 84% of the full disks, 46% of the evolved and transitional disks (18 of 39, counting the stars classed as either), and none of the
debris or evolved transitional disks. The W1−W3 flag reaches the weaker disks too (recall 0.62–1.00
for evolved and transitional disks) but can be decided for few stars (42 of 213 full disks here;
146 stars in all of Orion), because W3 detects the photosphere only for the brighter members.

For the paper: the W1−W2 census can be described in the field's terms as disks with a W1−W2
excess, mostly full (primordial) disks (87% in Upper Sco against Luhman & Esplin 2020). This
replaces the label "strong disks" that the editor found unclear.

## Remaining WP4 steps (proposed, not yet fixed)

1. Upper Sco, where Luhman & Esplin's classes cover every member: the disk tests with full disks
   only and with all disks (full, evolved, transitional), with the choices fixed in advance (how
   evolved disks are counted in the full-disk test: excluded, or as no full disk).
2. Orion and the rest of Sco-Cen: W3 and W4 decide too few stars for a class scheme (146 in
   Orion), so the WISE census stays a W1−W2 census, described as above.
3. An accretion tracer independent of WISE: Hα from Gaia XP spectra (DR4), restricted to K and
   early-M stars, where a molecular band does not mimic Hα.
4. Disk fractions and the tests by spectral type (K, early M, mid M).
