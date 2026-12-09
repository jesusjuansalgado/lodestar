"""
Taurus as a third region for the disc test, fixed before any Taurus disc label is used.

Why Taurus. In Orion the dense parts of the groups are also the older parts, so "the environment removed discs"
and "older stars have lost them" both predict fewer discs where Lambda* is high. Taurus has densities and FUV
fields far too low for disc removal, and an age structure that probably runs the other way: Krolikowski et al.
(2021) find clustered groups near the clouds and an older distributed population. If dense means young there, the
formation-history reading predicts MORE discs at high Lambda*, which no density-driven loss of discs can produce.

Data.
  members     Krolikowski et al. 2021 (AJ 162, 110; VizieR J/AJ/162/110 table1): 587 Gaia EDR3 members; subgroups
              C1-C8 (clustered) and D1-D4 (distributed) from their GMM column; outlier groups (NM) and unassigned
              stars are used only for the geometry of Lambda*.
  ages        their Table 3 (arXiv:2105.13370 v1): Bayesian isochrone fits (BHAC15 below 0.1 Msun, MIST above) to
              each group's G vs G-J diagram, with unresolved binaries; medians of the age posteriors (AGES_MYR).
              The fits include disc-bearing stars; if those look fainter, disc-rich groups look older, which works
              against the expected age effect (conservative).
  discs       Esplin & Luhman 2019 (AJ 158, 54; J/AJ/158/54 table1, column Disk), mapped as for Upper Sco
              (disc_validation.DISC / NODISC): full, full?, transitional, evolved, ev or trans = disc; III, III? =
              none; class 0/I, debris-like and blank excluded. Matched to the members by 2MASS designation.
  astrometry  Gaia DR4 from the ARI TAP mirror via gaiadr4_complements.all_dr_neighbourhood (EDR3 id -> DR4),
              best match by angular distance and magnitude difference (sources without a neighbourhood row keep
              their DR3 source_id in DR4 and are taken from gaiadr4.gaia_source by id); kept if unreliable_astrometry = 0,
              RUWE < 1.4 and parallax/error > 20 (the Orion cuts).
  Lambda*     LODESTAR 3D (heliocentric Galactic positions from DR4 parallaxes) on all members that pass, with the
              paper's configuration (k = 4, 8, 16, 32; q = 0.01; qref = 0.75) and k_bg = 250 (about half the
              sample, as Orion 2500 of 4870 and Sco-Cen 4000 of 9111). One unit is not the same quantity as in
              Orion or Upper Sco (smaller background), so the tests concern sign and prediction, not size.
  strata      BP-RP bins with the paper's edges (mass proxy); no G bins (the census is Spitzer-based, as Upper Sco).
  blocks      3-degree Galactic sky blocks (about 7 pc at 140 pc, like Orion's 1-degree blocks), for the bootstrap
              and the cross-validation.
  model       the hierarchical logistic model of disc_unified_model.py (random subgroup intercepts, subgroup age
              in log10 Myr, colour bins), unchanged.

Inputs stage (no disc label used beyond total counts):
  Lambda*; Spearman rho between Lambda* and the subgroup age (star level, members of C1-C8/D1-D4 that pass the
  cuts); the slope of log10 age per sd of Lambda*; the formation-history prediction for T1, exp(slope x beta_age)
  with beta_age = Orion's age coefficient per dex from the unified model (Kounkel subgroups); absolute 3D densities
  (8th neighbour, completeness 1.5 as Upper Sco) and the paper's encounter probability within each group's age.

Tests fixed in advance.
  T1 (primary, sign test). Subgroup members with a disc class; strata colour only (the formation-history effect is
  a contrast between subgroups); odds of a disc per sd of Lambda*; 95% interval from 2000 resamples of 3-degree sky
  blocks (primary, as in Orion), the model interval and a within-strata permutation p for comparison.
    - |rho(Lambda*, age)| < 0.1: non-diagnostic (Lambda* does not track age), reported as such.
    - rho >= 0.1 (dense = old, as in Orion): non-discriminating (both readings predict fewer discs), reported.
    - rho <= -0.1 (dense = young):
        interval above 1  -> formation history supported; a density-driven loss of discs is excluded here;
        interval below 1  -> a density-linked effect that age does not explain and encounters cannot produce;
        interval contains 1 -> no association; reported with the predicted odds.
    Whether the predicted odds lie inside the interval is reported in every case.
  T2 (age predicts unseen subgroups). Leave one subgroup out over C1-C8, D1-D4: model A (age + colour, random
  intercepts) against A0 (colour, random intercepts); held if the gain exceeds 2 standard errors and the
  subgroup-bootstrap interval (4000 resamples) is above 0.
  T3 (Orion's age relation transfers). Leave one subgroup out: A0 plus a fixed term beta_age x log10 age (Orion's
  coefficient, not refitted) against A0; held as T2.
  T4 (secondary, within subgroups). Lambda* with subgroup x colour strata (odds per sd, block-bootstrap and model
  intervals), and model B against A (random intercepts; odds per sd and 3-degree block cross-validation gain). At
  Taurus densities encounters cannot act: an association here would point to initial conditions or unresolved age
  structure; none would leave Orion's residual Orion-specific.
  Other secondaries: T1 with k_bg = 150 and 400; T1 without stars carrying any binary flag in Krolikowski et al.
  (column Bin: U, R1, R2 or combinations);
  T1 and T2 with WISE strong discs (the paper's W1-W2 classifier, locus fitted on Orion and Sco-Cen, applied to
  AllWISE photometry of the members) instead of the Esplin & Luhman classes; T4 with the clusters of Galli et al.
  (2019; J/A+A/630/A137) as the grouping (cluster 0, stars in no cluster, left out).
Calibration (dry run): 200 shuffles of the disc labels (T1 within colour bins; T2 and T3 within colour bins across
the region; T4 within subgroup x colour), 300 block resamples each; how often each test declares a result.
Caveats: Lambda* not comparable across regions; photometric group ages that include disc-bearing stars; the most
embedded members are missing from Gaia and protostars are excluded; the literature may already relate Taurus disc
fractions to group ages, so T2 is less blind than T1 and T4; about 350 stars over 12 subgroups.

    python scripts/taurus_discs.py fetch    -> catalogues, DR4 and AllWISE (cached)
    python scripts/taurus_discs.py inputs   -> data/taurus_inputs.ecsv, data/results_taurus_inputs.json
    python scripts/taurus_discs.py dryrun   -> data/results_taurus_dryrun.json
    python scripts/taurus_discs.py test     -> data/results_taurus.json
    python scripts/taurus_discs.py posthoc  -> data/results_taurus_posthoc.json (after the test, not fixed in advance)
"""
import importlib.util
import io
import json
import re
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import requests
from astropy.io.votable import parse_single_table
from astropy.table import Table, join, vstack
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from lodestar import lodestar
from lodestar.paths import DATA, data

import disc_age_env as dae
import disc_checks as dc
import disc_density as dd
import disc_unified_model as um
import disc_validation as dv
import dr4_compare as dco
import wise_discs as wd

warnings.filterwarnings("ignore")
_spec = importlib.util.spec_from_file_location("f12", str(Path(__file__).parent / "fetch" / "12_fetch_dr4.py"))
f12 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(f12)

AGES_MYR = {"C1": 1.73, "C2": 1.34, "C3": 2.34, "C4": 2.53, "C5": 2.01, "C6": 1.57, "C7": 2.59, "C8": 3.09,
            "D1": 3.40, "D2": 3.27, "D3": 6.22, "D4": 2.49}
KBG, KBG_SENS = 250, (150, 400)
BLOCK_DEG = 3.0
N_BOOT, N_PERM = 2000, 10_000
N_SHUF, N_BOOT_DRY = 200, 300
RHO_MIN = 0.1
COMP = 1.5
INPUTS = "taurus_inputs.ecsv"
INPUTS_RELAXED = "taurus_inputs_relaxed.ecsv"


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- fetch

def viz(src, cols, name):
    f = Path(data(f"ref_{name}.ecsv"))
    if not f.exists():
        r = requests.get(dv.VIZ, params={"-source": src, "-out.max": "unlimited", "-out": cols}, timeout=600)
        r.raise_for_status()
        parse_single_table(io.BytesIO(r.content)).to_table().write(f, format="ascii.ecsv", overwrite=True)
    return Table.read(f)


def catalogues():
    kr = viz("J/AJ/162/110/table1", "Gaia,Name,2MASS,RA_ICRS,DE_ICRS,Gmag,GMM,Bin,SysArc", "krolikowski2021")
    es = viz("J/AJ/158/54/table1", "2MASS,Gaia,SpType,Disk,Pop,W1mag,e_W1mag,W2mag,e_W2mag", "esplin2019_taurus")
    ga = viz("J/A+A/630/A137/tablea1", "2MASS,GaiaDR2,Cluster,Member", "galli2019_taurus")
    return kr, es, ga


def edr3_id(s):
    m = re.search(r"(\d{6,})", str(s))
    return int(m.group(1)) if m else -1


def twomass(s):
    """The 16-character 2MASS designation, or '' (never matches) when there is none."""
    m = re.search(r"(\d{8}[+-]\d{7})", str(s))
    return m.group(1) if m else ""


def col(t, name):
    """VizieR renames columns that start with a digit (2MASS -> _2MASS)."""
    return t[name] if name in t.colnames else t["_" + name]


def dr4(kr):
    f = Path(data("taurus_dr4_match.ecsv"))
    if f.exists():
        return Table.read(f)
    ids = Table({"sid": np.array(sorted({edr3_id(x) for x in kr["Gaia"]} - {-1}), np.int64)})
    t = f12.tap_chunked("SELECT n.dr3_source_id, n.dr3_angular_distance, n.dr3_magnitude_difference, "
                        f"{f12.DR4_COLS} FROM tap_upload.ids AS u "
                        "JOIN gaiadr4_complements.all_dr_neighbourhood AS n ON n.dr3_source_id = u.sid "
                        "JOIN gaiadr4.gaia_source AS g ON g.source_id = n.dr4_source_id", ids,
                        cache=data("gaia_dr4_taurus_chunk"))
    t = f12.best(t, "dr3_source_id", np.hypot(np.asarray(t["dr3_angular_distance"], float) / 100,
                                              np.nan_to_num(np.asarray(t["dr3_magnitude_difference"], float), nan=9)))
    # sources without a neighbourhood row keep their DR3 source_id in DR4: look them up directly
    miss = Table({"sid": np.setdiff1d(np.asarray(ids["sid"], np.int64), np.asarray(t["dr3_source_id"], np.int64))})
    if len(miss):
        t2 = f12.tap_chunked(f"SELECT u.sid AS dr3_source_id, {f12.DR4_COLS} FROM tap_upload.ids AS u "
                             "JOIN gaiadr4.gaia_source AS g ON g.source_id = u.sid", miss, cache=data("gaia_dr4_taurus_same_id"))
        t2["dr3_angular_distance"] = np.zeros(len(t2))
        t2["dr3_magnitude_difference"] = np.zeros(len(t2))
        log(f"   {len(miss)} without a neighbourhood row; {len(t2)} found in gaiadr4.gaia_source under the same id")
        t = vstack([t, t2[t.colnames]])
    t.write(f, format="ascii.ecsv", overwrite=True)
    return t


def fetch():
    kr, es, ga = catalogues()
    t4 = dr4(kr)
    aw = wd.allwise("taurus", np.unique(np.asarray(t4["dr3_source_id"], np.int64)))
    log(f"Krolikowski {len(kr)}, Esplin & Luhman {len(es)}, Galli {len(ga)}; DR4 matches {len(t4)}; AllWISE {len(aw)}")


# ---------------------------------------------------------------- inputs

def blocks(l, b):
    return np.char.add(np.floor(l / BLOCK_DEG).astype(int).astype(str), np.char.add(":", np.floor(b / BLOCK_DEG).astype(int).astype(str)))


def wise_flag(t):
    """The paper's W1-W2 strong-disc flag: locus fitted on Orion and Sco-Cen, applied to the members' AllWISE photometry."""
    R = wd.regions()
    allp = [wd.phot(x) for x in R.values()]
    L12 = wd.locus(np.concatenate([p["bprp"] for p in allp]), np.concatenate([p["w1"] - p["w2"] for p in allp]),
                   np.concatenate([p["ok12"] for p in allp]))
    L13 = wd.locus(np.concatenate([p["bprp"] for p in allp]), np.concatenate([p["w1"] - p["w3"] for p in allp]),
                   np.concatenate([p["ok12"] & p["ok3"] for p in allp]))
    aw = wd.allwise("taurus", np.unique(np.asarray(t["dr3_source_id"], np.int64)))
    w = join(t["dr3_source_id", "bp_rp"], aw, keys="dr3_source_id", join_type="left")
    w = wd.classify(w, L12, L13)
    m = dict(zip(np.asarray(w["dr3_source_id"], np.int64), np.asarray(w["disc12"], int)))
    return np.array([m.get(int(x), -1) for x in np.asarray(t["dr3_source_id"], np.int64)])


def build(relaxed=False):
    kr, es, ga = catalogues()
    t4 = dr4(kr)
    t = Table()
    t["dr3_source_id"] = np.array([edr3_id(x) for x in kr["Gaia"]], np.int64)
    t["twomass"] = np.array([twomass(x) for x in col(kr, "2MASS")])
    t["gmm"] = np.ma.filled(np.ma.asarray(kr["GMM"]).astype(str), "").astype(str)
    t["bin"] = np.ma.filled(np.ma.asarray(kr["Bin"]).astype(str), "").astype(str)
    t = join(t, t4, keys="dr3_source_id", join_type="left")
    f = lambda c: np.ma.filled(np.ma.asarray(t[c], float), np.nan)
    unrel = np.nan_to_num(f("unreliable_astrometry"), nan=1.0)
    if relaxed:                                                # post hoc: no RUWE cut, parallax/error > 10
        t["good"] = np.isfinite(f("parallax")) & (f("parallax") / f("parallax_error") > 10) & (unrel == 0)
    else:
        t["good"] = np.isfinite(f("parallax")) & (f("parallax") / f("parallax_error") > 20) & (f("ruwe") < 1.4) & (unrel == 0)
    # disc classes (Esplin & Luhman 2019) by 2MASS
    ecls = dict(zip([twomass(x) for x in col(es, "2MASS")], np.ma.filled(np.ma.asarray(es["Disk"]).astype(str), "").astype(str)))
    ecls.pop("", None)
    cls = np.array([ecls.get(x, "(not in census)") if x else "(no 2MASS)" for x in t["twomass"]])
    t["disk_class"] = cls
    t["disc"] = np.where(np.isin(cls, list(dv.DISC)), 1, np.where(np.isin(cls, list(dv.NODISC)), 0, -1))
    gal = dict(zip([twomass(x) for x in col(ga, "2MASS")], np.ma.filled(np.ma.asarray(ga["Cluster"]).astype(str), "").astype(str)))
    gal.pop("", None)
    t["galli"] = np.array([gal.get(x, "") if x else "" for x in t["twomass"]])
    return t


def lambda_star(t, kbg):
    g = np.asarray(t["good"], bool)
    l, b, p = (np.ma.filled(np.ma.asarray(t[c], float), np.nan)[g] for c in ("l", "b", "parallax"))
    X = dco.unit_vec(np.radians(l), np.radians(b)) * (1000 / p)[:, None]
    r = lodestar(X, k=dco.K, k_bg=kbg, q=0.01, qref=dco.QREF)
    lam = np.full(len(t), np.nan)
    lam[g] = r.Lambda_star
    xyz = np.full((len(t), 3), np.nan)
    xyz[g] = X
    return lam, xyz


def orion_beta_age():
    UM = json.loads((DATA / "results_disc_unified.json").read_text())
    return float(np.log(UM["fits"]["Orion-K"]["A"]["age_odds_per_dex"][0]))


def inputs(relaxed=False):
    t = build(relaxed)
    lam, X = lambda_star(t, KBG)
    t["lam"] = lam
    for k in KBG_SENS:
        t[f"lam_{k}"] = lambda_star(t, k)[0]
    t["X"], t["Y"], t["Z"] = X[:, 0], X[:, 1], X[:, 2]
    t["age_myr"] = np.array([AGES_MYR.get(x, np.nan) for x in t["gmm"]])
    t["in_group"] = np.isin(t["gmm"], list(AGES_MYR)) & np.asarray(t["good"], bool)
    lb = np.ma.filled(np.ma.asarray(t["l"], float), np.nan), np.ma.filled(np.ma.asarray(t["b"], float), np.nan)
    t["block"] = blocks(lb[0] % 360, lb[1])
    t["cbin"] = np.digitize(np.ma.filled(np.ma.asarray(t["bp_rp"], float), np.nan), dd.COLOUR_BINS)
    t["wise12"] = wise_flag(t)
    g = np.asarray(t["good"], bool)
    n3 = np.full(len(t), np.nan)
    r8 = cKDTree(X[g]).query(X[g], dae.K_NN + 1)[0][:, -1]
    n3[g] = (dae.K_NN - 1) / (4 / 3 * np.pi * r8 ** 3) * COMP
    t["n3d"] = n3
    t.write(data(INPUTS_RELAXED if relaxed else INPUTS), format="ascii.ecsv", overwrite=True)

    m = np.asarray(t["in_group"], bool)
    la, ag = lam[m], np.log10(t["age_myr"][m])
    rho = spearmanr(la, ag)
    z = (la - la.mean()) / la.std()
    slope = float(np.polyfit(z, ag, 1)[0])
    beta_age = orion_beta_age()
    pred = float(np.exp(slope * beta_age))
    ages = np.array([AGES_MYR[x] for x in np.asarray(t["gmm"])[m]])
    p_enc = dae.p_encounter(n3[m], ages)
    d = np.asarray(t["disc"], int)
    s1 = m & (d >= 0)
    out = dict(
        n_members=len(t), n_dr4=int(np.isfinite(np.ma.filled(np.ma.asarray(t["parallax"], float), np.nan)).sum()),
        n_good=int(g.sum()), n_in_groups=int(m.sum()), n_t1_sample=int(s1.sum()), n_t1_discs=int(d[s1].sum()),
        n_classes={k: int(v) for k, v in zip(*np.unique(np.asarray(t["disk_class"])[m], return_counts=True))},
        kbg=KBG, rho_lambda_age=float(rho.statistic), p_rho=float(rho.pvalue), slope_logage_per_sd=slope,
        beta_age_orion_per_dex=beta_age, predicted_odds_per_sd=pred,
        t1_mode=("non-diagnostic" if abs(rho.statistic) < RHO_MIN else
                 "non-discriminating (dense = old)" if rho.statistic >= RHO_MIN else "diagnostic (dense = young)"),
        n3d_pct_5_50_95_99=[float(x) for x in np.percentile(n3[m], [5, 50, 95, 99])],
        p_encounter_100au_median=float(np.median(p_enc)), p_encounter_100au_max=float(np.max(p_enc)),
        lambda_by_group={k: float(np.median(lam[m & (t["gmm"] == k)])) for k in AGES_MYR if (m & (t["gmm"] == k)).any()},
        wise12_classifiable_t1=int(np.sum(np.asarray(t["wise12"])[s1] >= 0)))
    log(f"== Taurus: {out['n_members']} members, {out['n_dr4']} in DR4, {out['n_good']} pass the cuts, {out['n_in_groups']} in C1-C8/D1-D4")
    log(f"   T1 sample {out['n_t1_sample']} stars, {out['n_t1_discs']} discs; classes {out['n_classes']}")
    log(f"   Lambda* against age: rho {rho.statistic:+.2f} (p {rho.pvalue:.2g}); slope {slope:+.3f} dex per sd; "
        f"Orion beta_age {beta_age:+.2f} per dex -> predicted odds per sd {pred:.2f}; T1 is {out['t1_mode']}")
    log(f"   density (3D, completeness {COMP}) percentiles 5/50/95/99: " + ", ".join(f"{x:.1f}" for x in out["n3d_pct_5_50_95_99"])
        + f" pc^-3; encounter within 100 au over the group age: median {100 * out['p_encounter_100au_median']:.3f}%, max {100 * out['p_encounter_100au_max']:.2f}%")
    log("   median Lambda* by group: " + "; ".join(f"{k} {v:+.2f} ({AGES_MYR[k]} Myr)" for k, v in out["lambda_by_group"].items()))
    (DATA / ("results_taurus_inputs_relaxed.json" if relaxed else "results_taurus_inputs.json")).write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- tests

def load(disc_col="disc", path=INPUTS):
    t = Table.read(data(path))
    t = t[np.asarray(t["in_group"], bool) & (np.asarray(t[disc_col], int) >= 0)]
    t["disc"] = np.asarray(t[disc_col], int)
    t["group"] = np.asarray(t["gmm"]).astype(str)
    t["log_age_group"] = np.log10(np.asarray(t["age_myr"], float))
    t["gbin"] = np.zeros(len(t), int)
    rng = np.random.default_rng(0)
    for k in ("n_peak", "tau", "fuv_dose"):
        t[k] = rng.normal(size=len(t))                          # unused placeholders for the unified model
    return t


def strata(t, by_group):
    s = Table({"group": np.asarray(t["group"]).astype(str) if by_group else np.full(len(t), "Taurus"),
               "bp_rp": np.asarray(t["bp_rp"], float), "disc": np.asarray(t["disc"], int)})
    return dd.strata(s)


def odds_sd(y, lam, lab, keep, blk, rng, n_boot):
    z = (lam - lam[keep].mean()) / lam[keep].std()
    b, e = dc.df.logit_terms(y[keep].astype(float), [z[keep]], lab[keep])
    out = dict(n=int(keep.sum()), n_disc=int(y[keep].sum()), odds=float(np.exp(b[0])),
               ci_model=[float(np.exp(b[0] - 1.96 * e[0])), float(np.exp(b[0] + 1.96 * e[0]))])
    idx = np.flatnonzero(keep)
    if not len(idx):
        raise ValueError("no informative strata")
    ub = np.unique(blk[idx])
    by = {u: idx[blk[idx] == u] for u in ub}
    bs = []
    for _ in range(n_boot):
        ii = np.concatenate([by[u] for u in rng.choice(ub, len(ub), replace=True)])
        k = dc.df.informative(lab[ii], y[ii], np.ones(len(ii), bool))
        if k.sum() < 20:
            continue
        bb, _ = dc.df.logit_terms(y[ii][k].astype(float), [z[ii][k]], lab[ii][k])
        bs.append(bb[0])
    out["ci_block"] = [float(np.exp(np.percentile(bs, 2.5))), float(np.exp(np.percentile(bs, 97.5)))]
    out["n_blocks"] = int(len(ub))
    return out


def perm_p(y, lam, lab, keep, rng):
    obs = dd.stat(lam[keep], y[keep], lab[keep])
    null = np.array([dd.stat(dd.permute(lam[keep], lab[keep], rng), y[keep], lab[keep]) for _ in range(N_PERM)])
    return float((np.sum(np.abs(null) >= abs(obs)) + 1) / (N_PERM + 1))


def t1(t, rng, n_boot=N_BOOT, lam_col="lam"):
    lab, keep = strata(t, by_group=False)
    return odds_sd(np.asarray(t["disc"], int), np.asarray(t[lam_col], float), lab, keep, np.asarray(t["block"]).astype(str), rng, n_boot)


def t4_fixed(t, rng, n_boot=N_BOOT, group_col="group"):
    s = t.copy()
    s["group"] = np.asarray(t[group_col]).astype(str)
    lab, keep = strata(s, by_group=True)
    return odds_sd(np.asarray(t["disc"], int), np.asarray(t["lam"], float), lab, keep, np.asarray(t["block"]).astype(str), rng, n_boot)


def loso_t2_t3(ds, beta_age, rng):
    L = {"A0": np.zeros(ds.n), "A": np.zeros(ds.n), "A0+Orion age": np.zeros(ds.n)}
    off = beta_age * ds.age                                    # ds.age: log10 age centred over the subgroups
    for j in range(len(ds.groups)):
        tr, te = ds.gid != j, ds.gid == j
        L["A0"][te] = um.heldout(ds, "A0", tr, te)
        L["A"][te] = um.heldout(ds, "A", tr, te)
        L["A0+Orion age"][te] = um.heldout(ds, "A0", tr, te, off)
    c2, c3 = um.compare(L, "A0", "A", ds, rng), um.compare(L, "A0", "A0+Orion age", ds, rng)
    for c in (c2, c3):
        c["held"] = bool(c["delta"] > 2 * c["se"] and c["boot_ci"][0] > 0)
    return c2, c3


def reading_t1(r, inp):
    lo, hi = r["ci_block"]
    mode = inp["t1_mode"]
    inside = bool(lo <= inp["predicted_odds_per_sd"] <= hi)
    if mode.startswith("non-diagnostic"):
        verdict = "non-diagnostic: Lambda* does not track age"
    elif mode.startswith("non-discriminating"):
        verdict = "non-discriminating: dense = old, both readings predict fewer discs"
    elif lo > 1:
        verdict = "formation history supported: more discs at high Lambda*, where the stars are younger"
    elif hi < 1:
        verdict = "density-linked effect not explained by age: fewer discs at high Lambda* although dense = young"
    else:
        verdict = "no association"
    return verdict, inside


def dryrun():
    rng = np.random.default_rng(41)
    inp = json.loads((DATA / "results_taurus_inputs.json").read_text())
    beta = inp["beta_age_orion_per_dex"]
    base = load()
    cb = np.asarray(base["cbin"]).astype(str)
    gr = np.asarray(base["group"]).astype(str)
    res = []
    for i in range(N_SHUF):
        y0 = np.asarray(base["disc"], int)
        out = {}
        for name, key in (("T1", cb), ("T23", cb), ("T4", np.char.add(gr, cb))):
            y = y0.copy()
            for k in np.unique(key):
                ii = np.flatnonzero(key == k)
                y[ii] = y0[rng.permutation(ii)]
            t = base.copy()
            t["disc"] = y
            if name == "T1":
                r = t1(t, rng, N_BOOT_DRY)
                out["T1"] = bool(r["ci_block"][0] > 1 or r["ci_block"][1] < 1)
            elif name == "T23":
                c2, c3 = loso_t2_t3(um.DataSet(t, "Taurus shuffled"), beta, rng)
                out["T2"], out["T3"] = c2["held"], c3["held"]
            else:
                r = t4_fixed(t, rng, N_BOOT_DRY)
                out["T4"] = bool(r["ci_block"][0] > 1 or r["ci_block"][1] < 1)
        res.append(out)
        if (i + 1) % 20 == 0:
            log(f"   {i + 1} shuffles: " + ", ".join(f"{k} {np.mean([r_[k] for r_ in res]):.1%}" for k in ("T1", "T2", "T3", "T4")))
    summ = {k: float(np.mean([r_[k] for r_ in res])) for k in ("T1", "T2", "T3", "T4")}
    log("-> declared on shuffled labels: " + ", ".join(f"{k} {v:.1%}" for k, v in summ.items()))
    (DATA / "results_taurus_dryrun.json").write_text(json.dumps(dict(n=N_SHUF, rates=summ), indent=1))


def test():
    rng = np.random.default_rng(42)
    inp = json.loads((DATA / "results_taurus_inputs.json").read_text())
    beta = inp["beta_age_orion_per_dex"]
    t = load()
    out = {"inputs": inp}
    r = t1(t, rng)
    lab, keep = strata(t, by_group=False)
    r["p_perm"] = perm_p(np.asarray(t["disc"], int), np.asarray(t["lam"], float), lab, keep, rng)
    r["verdict"], r["predicted_inside"] = reading_t1(r, inp)
    out["T1"] = r
    log(f"== T1 (strata colour): {r['n']} stars, {r['n_disc']} discs; odds per sd {r['odds']:.2f} block [{r['ci_block'][0]:.2f}, "
        f"{r['ci_block'][1]:.2f}] model [{r['ci_model'][0]:.2f}, {r['ci_model'][1]:.2f}] p_perm {r['p_perm']:.3g}; predicted "
        f"{inp['predicted_odds_per_sd']:.2f} ({'inside' if r['predicted_inside'] else 'outside'} the interval)\n   -> {r['verdict']}")
    ds = um.DataSet(t, "Taurus")
    c2, c3 = loso_t2_t3(ds, beta, rng)
    out["T2"], out["T3"] = c2, c3
    for nm, c in (("T2 age (A vs A0)", c2), ("T3 Orion age slope", c3)):
        log(f"== {nm}, leave one subgroup out: {c['delta']:+.2f} +- {c['se']:.2f} nats, bootstrap [{c['boot_ci'][0]:+.1f}, "
            f"{c['boot_ci'][1]:+.1f}], better in {c['groups_better']} of {c['n_groups']}: {'HELD' if c['held'] else 'not held'}")
    out["fit_A"] = um.full_fit(ds, "A")
    log(f"   model A: age odds per dex {out['fit_A']['age_odds_per_dex'][0]:.3f} [{out['fit_A']['age_odds_per_dex'][1]:.3f}, "
        f"{out['fit_A']['age_odds_per_dex'][2]:.3f}] (Orion {np.exp(beta):.3f}); sigma {out['fit_A']['sigma']:.2f}")
    r4 = t4_fixed(t, rng)
    fB = um.full_fit(ds, "B")
    with Pool(4) as pool:
        L = um.spatial(ds, ("A", "B"), um.N_REP, 3, pool)
    r4.update(B_odds_per_sd=fB["odds"]["lam"], B_sigma=fB["sigma"], B_vs_A_spatial=um.compare(L, "A", "B"))
    out["T4"] = r4
    log(f"== T4 (strata subgroup x colour): {r4['n']} stars; odds per sd {r4['odds']:.2f} block [{r4['ci_block'][0]:.2f}, {r4['ci_block'][1]:.2f}] "
        f"model [{r4['ci_model'][0]:.2f}, {r4['ci_model'][1]:.2f}]; random intercepts {fB['odds']['lam'][0]:.2f} [{fB['odds']['lam'][1]:.2f}, "
        f"{fB['odds']['lam'][2]:.2f}], spatial B - A {r4['B_vs_A_spatial']['delta']:+.2f} +- {r4['B_vs_A_spatial']['se']:.2f}")
    sec = {}
    for k in KBG_SENS:
        sec[f"T1 k_bg {k}"] = t1(t, rng, lam_col=f"lam_{k}")
    bv = np.char.strip(np.ma.filled(np.ma.asarray(t["bin"]).astype(str), ""))
    nb = np.isin(bv, ["", "--"])                               # no binary flag (empty cells read back as masked)
    sec["T1 without flagged binaries"] = t1(t[nb], rng)
    tw = load("wise12")
    sec["T1 WISE strong discs"] = t1(tw, rng)
    cw2, _ = loso_t2_t3(um.DataSet(tw, "Taurus WISE"), beta, rng)
    sec["T2 WISE strong discs"] = cw2
    gv = np.char.strip(np.ma.filled(np.ma.asarray(t["galli"]).astype(str), ""))
    tg = t[~np.isin(gv, ["", "--", "0"])]
    try:
        sec["T4 Galli clusters"] = t4_fixed(tg, rng, group_col="galli")
    except ValueError as e:                                    # cluster x colour strata too small after the cuts
        sec["T4 Galli clusters"] = dict(n_stars=len(tg), not_computable=str(e))
    out["secondary"] = sec
    for k, v in sec.items():
        if "not_computable" in v:
            log(f"   {k:28s} {v['n_stars']} stars: not computable ({v['not_computable']})")
        elif "odds" in v:
            log(f"   {k:28s} {v['n']} stars, {v['n_disc']} discs: {v['odds']:.2f} block [{v['ci_block'][0]:.2f}, {v['ci_block'][1]:.2f}]")
        else:
            log(f"   {k:28s} {v['delta']:+.2f} +- {v['se']:.2f}, bootstrap [{v['boot_ci'][0]:+.1f}, {v['boot_ci'][1]:+.1f}]")
    (DATA / "results_taurus.json").write_text(json.dumps(out, indent=1))


def posthoc():
    """After the test, not fixed in advance: the same tests without the RUWE cut (parallax/error > 10, reliable astrometry).
    RUWE < 1.4 removes 36% of the subgroup members in Taurus, where binaries are common and distances stay precise."""
    rng = np.random.default_rng(43)
    inp = inputs(relaxed=True)
    beta = inp["beta_age_orion_per_dex"]
    t = load(path=INPUTS_RELAXED)
    out = {"inputs": inp}
    r = t1(t, rng)
    r["verdict"], r["predicted_inside"] = reading_t1(r, inp)
    out["T1"] = r
    c2, c3 = loso_t2_t3(um.DataSet(t, "Taurus relaxed"), beta, rng)
    out["T2"], out["T3"] = c2, c3
    out["T4"] = t4_fixed(t, rng)
    tw = load("wise12", path=INPUTS_RELAXED)
    out["T1 WISE strong discs"] = t1(tw, rng)
    out["T2 WISE strong discs"] = loso_t2_t3(um.DataSet(tw, "Taurus relaxed WISE"), beta, rng)[0]
    log(f"== post hoc, no RUWE cut: T1 {r['n']} stars, {r['n_disc']} discs: {r['odds']:.2f} block [{r['ci_block'][0]:.2f}, {r['ci_block'][1]:.2f}] "
        f"(predicted {inp['predicted_odds_per_sd']:.2f}) -> {r['verdict']}")
    for nm, c in (("T2", c2), ("T3", c3), ("T2 WISE", out["T2 WISE strong discs"])):
        log(f"   {nm}: {c['delta']:+.2f} +- {c['se']:.2f}, bootstrap [{c['boot_ci'][0]:+.1f}, {c['boot_ci'][1]:+.1f}], better in {c['groups_better']} of {c['n_groups']}")
    w = out["T1 WISE strong discs"]
    log(f"   T4 {out['T4']['odds']:.2f} block [{out['T4']['ci_block'][0]:.2f}, {out['T4']['ci_block'][1]:.2f}]; "
        f"T1 WISE strong discs {w['n']} stars, {w['n_disc']} discs: {w['odds']:.2f} block [{w['ci_block'][0]:.2f}, {w['ci_block'][1]:.2f}]")
    (DATA / "results_taurus_posthoc.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"fetch": fetch, "inputs": inputs, "dryrun": dryrun, "test": test, "posthoc": posthoc}[sys.argv[1]]()
