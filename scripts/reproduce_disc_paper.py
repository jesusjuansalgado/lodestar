"""Reproduce the numbers, tables and figures of the disk paper.

    python reproduce_disc_paper.py            # quick: from the result files (minutes)
    python reproduce_disc_paper.py full       # rerun every analysis first (many hours)

quick   Rewrites the number macros and the two tables from the committed result files
        (data/results_*.json), checking every statement they assert, redraws the ten
        figures, and compares everything with the committed versions: the macros and
        tables byte for byte, the figures pixel by pixel (PDFs embed their creation
        time, so their bytes always differ). The figures also read the cached data
        products that are not committed; extract the data bundle of the archive
        (docs/disc_archive.md) into data/ first.
full    Runs the analyses in the order of docs/disc_environment.md ("Reproducing"),
        then quick. The fetch steps read the cached catalogues of the data bundle when
        they are present and query the archives otherwise. Several steps take an hour
        or more; set OPENBLAS_NUM_THREADS=1.

Nothing is copied into a manuscript checkout: LODESTAR_PAPER is set to a path that
does not exist for every step. Exit status 0 means everything matched.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
DATA = ROOT / "data"
FIGS = ROOT / "figures"

TEXT_OUTPUTS = ["numbers_disc.tex", "numbers_disc_aa.tex", "tab_disc_scales.tex", "tab_disc_regions.tex"]
FIGURES = ["disc_regions", "disc_reversal", "disc_populations", "disc_scoreboard", "disc_scocen_pred",
           "disc_scales", "disc_agree", "disc_traceback", "disc_design", "disc_checks"]
QUICK = [["disc_paper_numbers.py"], ["disc_aa_numbers.py"], ["disc_figures.py"], ["disc_aa_figures.py"]]
# cached products the figures read (in the data bundle, not in git)
NEEDED = ["disc_env_orion.ecsv", "disc_env_scocen.ecsv", "wise_discs_orion.ecsv", "wise_discs_scocen.ecsv",
          "sky_dss2_orion.jpg", "sky_dss2_scocen.jpg", "sky_dss2_taurus.jpg"]

FULL = [s.split() for s in """
disc_environment.py
disc_validation.py
wise_discs.py
disc_density.py
disc_robustness.py
disc_age.py
disc_fuv.py
disc_fuv_full.py
disc_specage.py
disc_scale.py
disc_review.py
disc_age_env.py
disc_ges.py
disc_traceback.py
disc_generations.py
disc_populations.py
disc_origins.py
disc_spectra.py
disc_checks.py
disc_power.py inject
disc_power.py perm
scocen_discs.py inputs
scocen_discs.py power
scocen_discs.py dryrun
scocen_discs.py test
scocen_posthoc.py
disc_residual_check.py
disc_referee.py all
isochrones_fetch.py
subgroup_ages.py phot
subgroup_ages.py fit
subgroup_ages.py validate
subgroup_ages.py second
subgroup_expansion.py
disc_age_scales.py
disc_age_scales.py second
disc_age_scales.py expansion
disc_classes.py
perseus_discs.py fetch
perseus_discs.py inputs
subgroup_ages.py fit perseus
perseus_discs.py gate
region_discs.py fetch vela
region_discs.py inputs vela
region_discs.py fetch cfn
region_discs.py inputs cfn
subgroup_ages.py fit vela cfn
subgroup_ages.py second vela cfn
subgroup_expansion.py vela cfn
region_discs.py gate vela
region_discs.py gate cfn
positive_control.py
positive_control.py published
positive_control.py inject
positive_control.py completeness
disc_power.py scocen
disc_removal_limit.py
disc_catalogue.py
disc_design.py
disc_physical_limits.py
fried_test.py survival
fried_test.py inputs
fried_test.py test
fried_test.py diagnostics
fried_test.py grid
onc_core_test.py inputs
onc_core_test.py power
onc_core_test.py test
accretion_test.py inputs
accretion_test.py test
onc_core_test.py dario
disc_standard_density.py
disc_multiplicity.py
disc_abs_density_gain.py
""".strip().splitlines()]


def run(step, env):
    print("$ python " + " ".join(step), flush=True)
    subprocess.run([sys.executable] + step, cwd=SCRIPTS, env=env, check=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def raster(pdf, out_prefix):
    subprocess.run(["pdftoppm", "-r", "60", "-png", "-singlefile", str(pdf), str(out_prefix)], check=True)
    return Path(str(out_prefix) + ".png")


def same_image(a, b):
    import numpy as np
    from matplotlib.image import imread
    x, y = imread(a), imread(b)
    return x.shape == y.shape and float(np.abs(x - y).max()) < 1e-6


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "quick"
    if mode not in ("quick", "full"):
        raise SystemExit(__doc__)
    missing = [n for n in NEEDED if not (DATA / n).exists()]
    if missing:
        raise SystemExit("missing cached data products " + ", ".join(missing)
                         + "; extract the data bundle into data/ (docs/disc_archive.md)")
    if shutil.which("pdftoppm") is None:
        raise SystemExit("pdftoppm (poppler-utils) is needed to compare the figures")
    env = dict(os.environ, LODESTAR_PAPER=str(ROOT / "no-manuscript-checkout"), MPLBACKEND="Agg")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ref_text = {n: sha(DATA / n) for n in TEXT_OUTPUTS}
        ref_png = {n: raster(FIGS / f"{n}.pdf", tmp / f"ref_{n}") for n in FIGURES}
        if mode == "full":
            for step in FULL:
                run(step, env)
        for step in QUICK:
            run(step, env)
        bad = [n for n in TEXT_OUTPUTS if sha(DATA / n) != ref_text[n]]
        bad += [f"{n}.pdf" for n in FIGURES
                if not same_image(ref_png[n], raster(FIGS / f"{n}.pdf", tmp / f"new_{n}"))]
    if bad:
        print("differ from the committed versions: " + ", ".join(bad))
        raise SystemExit(1)
    print(f"all {len(TEXT_OUTPUTS)} number and table files and all {len(FIGURES)} figures match the committed versions")


if __name__ == "__main__":
    main()
