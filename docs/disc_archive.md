# Archive of the disk study

The archive of the disk paper (Salgado, in preparation; an earlier version is arXiv:2612.18684)
fixes the exact code and data behind every number, table and figure. It has two files:

| file | contents |
|---|---|
| `lodestar-LABEL-code.tar.gz` | this repository at the archived commit (`git archive`), including the result files `data/results_*.json`, the number macros, the tables, the figures and the analysis plans |
| `lodestar-LABEL-data.tar.gz` | every file under `data/` that git does not track: the catalogues fetched from the archives and the cached data products (about 200 MB), with `data/SHA256SUMS` and `data/MANIFEST`, which gives the commit |

Both are built by `scripts/make_disc_archive.py LABEL` from a clean working tree.

## Reproducing

```bash
tar xzf lodestar-LABEL-code.tar.gz && cd lodestar-LABEL
tar xzf ../lodestar-LABEL-data.tar.gz            # files land in data/
sha256sum -c --quiet data/SHA256SUMS
pip install -r requirements-paper.txt && pip install -e .
cd scripts
python reproduce_disc_paper.py                   # minutes
```

`reproduce_disc_paper.py` rewrites the number macros (`data/numbers_disc.tex`,
`data/numbers_disc_aa.tex`) and the two tables from the result files, which fails if any of
the 254 statements that the scripts check against the results no longer holds; it redraws the
ten figures of the paper and compares everything with the archived versions (the macros and
tables byte for byte, the figures pixel by pixel). `python reproduce_disc_paper.py full` first
reruns every analysis, in the order of [`disc_environment.md`](disc_environment.md)
("Reproducing"); with the data bundle in place the fetch steps read the cached catalogues.
Several steps take an hour or more (the Sco-Cen test runs 10 000 age permutations); set
`OPENBLAS_NUM_THREADS=1`. The quick path was checked in a fresh copy of the archive; the full
path is the sequence in which the results were produced, not rerun end to end from the archive.

`requirements-paper.txt` gives the package versions used (Python 3.13). `pdftoppm`
(poppler-utils) is needed only for the comparison of the figures.

## Analyses specified in advance and made after inspecting the data

Each analysis that was specified before it was run has a plan committed before the run:
`disc_ages_plan.md`, `perseus_plan.md`, `vela_cfn_plan.md`, `positive_control_plan.md`,
`scocen_injection_plan.md`, `fried_test_plan.md`, `onc_core_plan.md`, `accretion_test_plan.md`
and `infall_test_plan.md` in this directory, and, for the Sco-Cen, Taurus, Upper Scorpius and
joint-model tests, the plan fixed in the docstrings of `scripts/scocen_discs.py`,
`scripts/taurus_discs.py`, `scripts/scocen_exposure.py`, `scripts/scocen_fuv.py` and
`scripts/disc_unified_model.py` before the disk data were used.
The git history records the order of plan, inputs and test. The pipeline table of
[`disc_environment.md`](disc_environment.md) marks each step as fixed in advance or made after
the tests, and Appendix A of the paper lists both. `scripts/disc_multiplicity.py` gives the
family of primary tests and the corrections for multiple testing.

## Sources and terms of use

The code is under the MIT licence of this repository. The data bundle contains, besides our
own products, subsets of public catalogues, each fetched by the script named in
[`disc_environment.md`](disc_environment.md) and to be cited as the paper cites it:
*Gaia* DR3 and DR4 (ESA/Gaia/DPAC), AllWISE, 2MASS, APOGEE DR17, GALAH DR4, LAMOST DR11, the
*Gaia*-ESO Survey DR5.1, Hipparcos, and the published tables of the papers named in the file
names (`ref_AUTHORYEAR_*.ecsv`, from VizieR or the journals' supplementary data). The DSS2
colour images (`sky_dss2_*.jpg`) are from STScI/NASA, coloured by the CDS and fetched with the
CDS hips2fits service; their use requires the DSS acknowledgement. The FRIED v2 grid
(`data/fried_v2/`, in the repository) is from Haworth et al. (2023, MNRAS 526, 4315) under
CC BY 4.0. Users of the archive must follow the terms of each source.
