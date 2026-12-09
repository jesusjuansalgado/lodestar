"""
A unified hierarchical model of the disc census: which quantities add predictive information, fixed in advance.

Question. The comparison table (disc_predictors.py) scores each quantity on its own against the strata. A single
hierarchical model asks instead (i) whether the reconstructed encounter and FUV exposures add anything to the
present-day relative density Lambda*, and (ii) whether any environmental quantity predicts the disc fraction of
a subgroup the model has not seen, where it competes with the subgroups' ages.

Data sets (the stars of the comparison table that have every quantity; no star is dropped for its disc label):
  Orion-L   isolated test stars of the four named LODESTAR groups, WISE strong discs (the paper's sample)
  Orion-K   the same stars that are members of a Kounkel et al. (2018) group, grouped by Kounkel's top-level
            group (onc, 25Ori, etaOri, ...); groups with fewer than 10 stars here are left out
  Upper Sco the Luhman & Esplin (2020) census, discs of any kind, SigMA groups with at least 10 stars
Subgroup ages, all independent of our disc labels: Orion-L, the ages adopted for the exposure reconstruction
(disc_age_env.AGES); Orion-K, Kounkel et al. table 3 (colour-magnitude ages, Nstars-weighted mean of log age over
each group's subgroups); Upper Sco, Ratzenboeck et al. (2023b). Individual photometric ages are not used: in Upper
Sco the disc-bearing stars sit 0.14 mag fainter at fixed colour, so the photometric position measures the disc
itself (comparison table: odds 1.74, +19 nats, the wrong sign for an age effect).

Model (logistic, per data set):
  logit P(disc_i) = mu + delta * age_g(i) + colour bin + [G bin, Orion: WISE detectability] + sum_k beta_k x_ik + u_g(i)
  u_g ~ N(0, sigma^2)                    random subgroup intercepts
  fixed effects ~ N(0, 2.5^2) (mu ~ N(0, 5^2)); x standardised in the data set (log10 except Lambda*)
  sigma by maximum Laplace marginal likelihood; fixed and random effects at the posterior mode; Laplace
  covariance for intervals and for predictions (probit approximation; an unseen subgroup gets u ~ N(0, sigma^2))
Models:  A0 colour (+G) + subgroup intercepts      A   A0 + subgroup age
         B  A + Lambda*      C  A + highest past density     D  A + encounter optical depth tau
         E  A + tau + FUV dose      F  A + Lambda* + tau + FUV dose
Validation (held-out log-likelihood in nats, relative to A; standard error from the pointwise differences, as for
LOO comparisons):
  spatial   1-degree sky blocks, 10-fold, 20 repeats (as the comparison table); held-out stars keep their subgroup
  LOSO      leave one subgroup out: its stars are predicted from the variables and the subgroup age alone; also a
            bootstrap over subgroups (4 000 resamples) for the interval of the summed difference

PRIMARY (two comparisons):
  P1  Orion-L, spatial: F against B. tau and FUV add information beyond Lambda* if the gain exceeds 2 standard
      errors. Expected: they do not.
  P2  Orion-K and Upper Sco, LOSO: the environmental model (B-F) with the largest spatial gain over A in that data
      set, against A. Environment predicts the disc fraction of unseen subgroups if the gain exceeds 2 standard
      errors and the subgroup-bootstrap interval excludes 0. Expected: it does not, in either.
SECONDARY:
  - every model against A, spatial and LOSO, in all three data sets (Orion-L LOSO has only four subgroups)
  - A against A0 under LOSO: do subgroup ages predict unseen subgroups' disc fractions
  - full-data fits: odds per standard deviation (95% Laplace intervals), age coefficient per dex, sigma
  - transfer: the slopes of models B-F per physical unit fitted in one region, applied as a fixed offset in the
    other (Orion-L <-> Upper Sco), spatial validation in the target against A
  - measurement error: tau replaced by its mean over 20 realisations of the tracks (regression calibration) in
    D-F; reliability of log tau; model D's slope corrected for attenuation
  - random slopes: model B with a random Lambda* slope per subgroup (sigma_u, sigma_v on a grid)
Calibration (dry run): disc labels shuffled within subgroup x colour bin, 100 shuffles, 5 spatial repeats each;
how often P1 and P2 would declare a gain.
Not modelled: WISE misclassification (the earlier hierarchical model, disc_inv_bayes.py, found it changes the
Lambda* slope little), spatial correlation below the subgroup scale beyond the blocked validation.

    python scripts/disc_unified_model.py inputs   -> data/unified_inputs.ecsv, data/results_disc_unified_inputs.json
    python scripts/disc_unified_model.py dryrun   -> data/results_disc_unified_dryrun.json
    python scripts/disc_unified_model.py test     -> data/results_disc_unified.json
    python scripts/disc_unified_model.py posthoc  -> data/results_disc_unified_posthoc.json (after the test, not fixed in advance)
"""
import json
import sys
import warnings
from multiprocessing import Pool

import numpy as np
from astropy.table import Table, join, vstack
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import spearmanr

from lodestar.paths import DATA, data

import disc_age_env as dae
import disc_checks as dc
import disc_density as dd
import disc_independent_groups as dig
import disc_inv_exposure as dix
import disc_predictors as dp
import disc_traceback as dt
import scocen_exposure as se

warnings.filterwarnings("ignore")
QUANT = ("lam", "n_peak", "tau", "fuv_dose")
MODELS = {"A0": (), "A": (), "B": ("lam",), "C": ("n_peak",), "D": ("tau",), "E": ("tau", "fuv_dose"),
          "F": ("lam", "tau", "fuv_dose")}
ENV = ("B", "C", "D", "E", "F")
POSTHOC = {"BT": ("lam", "tau"), "BF": ("lam", "fuv_dose")}
TERMS = {**MODELS, **POSTHOC}
SETS = ("Orion-L", "Orion-K", "Upper Sco")
N_REP, N_FOLD, N_REAL, N_BOOT = 20, 10, 20, 4000
N_SHUF, N_REP_DRY = 100, 5
MIN_GROUP = 10
PRIOR_SD, PRIOR_SD_INT = 2.5, 5.0
SIGMA_GRID = np.exp(np.linspace(np.log(0.02), np.log(4.0), 12))
INPUTS = "unified_inputs.ecsv"


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- inputs (no fits against the disc labels)

def kounkel_ages():
    t = dig.kounkel("table3", "Group,RAJ2000,DEJ2000,Plx,Age-CMD,e_Age-CMD,Age-HR,e_Age-HR,Nstars,NAPOGEE", "kounkel2018_groups")
    name = np.array([str(x).rsplit("-", 1)[0] for x in t["Group"]])
    a, w = np.log10(dp.fl(t, "Age-CMD")), dp.fl(t, "Nstars")
    out = {}
    for n in np.unique(name):
        m = (name == n) & np.isfinite(a)
        if m.any():
            out[n] = float(np.sum(w[m] * a[m]) / np.sum(w[m]))
    return out


def reliability(M):
    within = np.nanmean(np.nanvar(M, axis=0))
    return float(1 - within / (np.nanvar(np.nanmean(M, axis=0)) + within))


def tau_realisations_orion(rng):
    s, _, _ = dt.sample()
    s = join(s, Table.read(data("orion_dr4_match.ecsv"))["dr4_source_id", "parallax_error"], keys="dr4_source_id", join_type="left")
    M = []
    for i in range(N_REAL):
        r, _ = dc.quiet(dix.one_realisation, s, rng)
        G = np.asarray(r["age"][1], float)
        M.append(np.log10(np.where(G > 0, G, np.nan)))
        log(f"   Orion realisation {i + 1}/{N_REAL}")
    return np.asarray(s["dr4_source_id"], np.int64), np.array(M)


def tau_realisations_usco(rng):
    t = se.load()
    ages = se.group_ages()
    X, vt, n = se.tangential(t)
    base = se.group_motion(t, X, vt, n)
    M = []
    for i in range(N_REAL):
        r, _, _ = se.realise(t, base, ages, rng)
        G = np.asarray(r["age"][1], float)
        M.append(np.log10(np.where(G > 0, G, np.nan)))
        log(f"   Upper Sco realisation {i + 1}/{N_REAL}")
    return np.asarray(t["dr4_source_id"], np.int64), np.array(M)


def table_for(name, o, sel, group, gage, gbin, ids_M):
    ids, M = ids_M
    pos = {int(x): i for i, x in enumerate(ids)}
    ii = np.array([pos.get(int(x), -1) for x in np.asarray(o["dr4_source_id"], np.int64)[sel]])
    Mi = np.where(ii[None, :] >= 0, M[:, np.clip(ii, 0, None)], np.nan)
    t = Table()
    t["set"] = np.full(sel.sum(), name)
    t["dr4_source_id"] = np.asarray(o["dr4_source_id"], np.int64)[sel]
    t["group"] = group[sel]
    t["log_age_group"] = gage[sel]
    t["disc"] = np.asarray(o["disc"], int)[sel]
    t["cbin"] = np.digitize(dp.fl(o, "bp_rp"), dd.COLOUR_BINS)[sel]
    t["gbin"] = gbin[sel]
    t["block"] = dp.blocks(o)[sel]
    for k in QUANT:
        t[k] = dp.fl(o, k)[sel]
    t["tau_rc"] = np.nanmean(Mi, axis=0)
    rel = reliability(Mi)
    return t, rel


def inputs():
    rng = np.random.default_rng(31)
    out = {}
    # Orion
    o, _, _ = dp.orion()
    fin = np.all(np.column_stack([np.isfinite(dp.fl(o, k)) for k in QUANT]), axis=1)
    g = np.asarray(o["group"]).astype(str)
    gbin = np.digitize(dp.fl(o, "G"), dd.GBINS)
    realis_o = tau_realisations_orion(rng)
    selL = fin & np.isin(g, dc.NAMED)
    ageL = np.array([np.log10(dae.AGES.get(x, np.nan)) for x in g])
    tL, relL = table_for("Orion-L", o, selL, g, ageL, gbin, realis_o)
    k = dig.sample()
    kmap = dict(zip(np.asarray(k["dr4_source_id"], np.int64), np.asarray(k["kgroup"]).astype(str)))
    kg = np.array([kmap.get(int(x), "") for x in np.asarray(o["dr4_source_id"], np.int64)])
    kages = kounkel_ages()
    selK = selL & ~np.isin(kg, dig.NOT_MEMBER) & np.isin(kg, list(kages))
    for x in np.unique(kg[selK]):
        if (selK & (kg == x)).sum() < MIN_GROUP:
            selK &= kg != x
    ageK = np.array([kages.get(x, np.nan) for x in kg])
    tK, relK = table_for("Orion-K", o, selK, kg, ageK, gbin, realis_o)
    # Upper Sco
    s, _, _ = dp.upper_sco()
    fin = np.all(np.column_stack([np.isfinite(dp.fl(s, k)) for k in QUANT]), axis=1)
    g = np.asarray(s["group"]).astype(str)
    uages = se.group_ages()
    selU = fin & np.isin(g, list(uages))
    for x in np.unique(g[selU]):
        if (selU & (g == x)).sum() < MIN_GROUP:
            selU &= g != x
    ageU = np.array([np.log10(uages.get(x, np.nan)) for x in g])
    tU, relU = table_for("Upper Sco", s, selU, g, ageU, np.zeros(len(s), int), tau_realisations_usco(rng))
    T = vstack([tL, tK, tU])
    T.write(data(INPUTS), format="ascii.ecsv", overwrite=True)
    for t, rel in ((tL, relL), (tK, relK), (tU, relU)):
        name = t["set"][0]
        gr = np.asarray(t["group"]).astype(str)
        groups = {x: dict(n=int((gr == x).sum()), n_disc=int(t["disc"][gr == x].sum()),
                          age_myr=float(10 ** t["log_age_group"][gr == x][0])) for x in np.unique(gr)}
        out[name] = dict(n=len(t), n_disc=int(t["disc"].sum()), n_groups=len(groups), groups=groups,
                         reliability_log_tau=rel, corr_tau_nominal_rc=float(np.corrcoef(t["tau"], t["tau_rc"])[0, 1]))
        log(f"== {name}: {len(t)} stars, {int(t['disc'].sum())} discs, {len(groups)} subgroups; reliability of log tau {rel:.2f}")
        for x, v in groups.items():
            log(f"   {x:22s} {v['n']:4d} {v['n_disc']:3d}  age {v['age_myr']:.1f} Myr")
    (DATA / "results_disc_unified_inputs.json").write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- the model

class DataSet:
    def __init__(self, t, name, tau_col="tau", extra=()):
        self.name = name
        self.y = np.asarray(t["disc"], float)
        self.n = len(t)
        gr = np.asarray(t["group"]).astype(str)
        self.groups = np.unique(gr)
        self.gid = np.searchsorted(self.groups, gr)
        J = len(self.groups)
        self.Z = np.zeros((self.n, J))
        self.Z[np.arange(self.n), self.gid] = 1.0
        a = np.asarray(t["log_age_group"], float)
        self.age = a - np.mean([a[self.gid == j][0] for j in range(J)])
        nuis = []
        for col in ("cbin", "gbin"):
            v = np.asarray(t[col], int)
            cats, cnt = np.unique(v, return_counts=True)
            ref = cats[np.argmax(cnt)]
            nuis += [(v == c).astype(float) for c in cats if c != ref]
        nuis += [np.asarray(e, float) for e in extra]
        self.nuis = np.column_stack(nuis) if nuis else np.zeros((self.n, 0))
        self.raw = {k: np.asarray(t[tau_col if k == "tau" else k], float) for k in QUANT}
        self.mean = {k: v.mean() for k, v in self.raw.items()}
        self.sd = {k: v.std() for k, v in self.raw.items()}
        self.z = {k: (v - self.mean[k]) / self.sd[k] for k, v in self.raw.items()}
        self.block = np.asarray(t["block"]).astype(str)

    def design(self, model):
        cols = [np.ones(self.n)]
        if model != "A0":
            cols.append(self.age)
        X = np.column_stack(cols + [self.nuis] + [self.z[k][:, None] for k in TERMS[model]])
        prec = np.full(X.shape[1], PRIOR_SD ** -2)
        prec[0] = PRIOR_SD_INT ** -2
        return X, prec

    def env_index(self, model):
        """Column positions of the environmental terms in design(model)."""
        p = self.design(model)[0].shape[1]
        k = len(TERMS[model])
        return list(range(p - k, p))


def newton(y, D, prec, off, th0=None):
    th = np.zeros(D.shape[1]) if th0 is None else th0.copy()
    for _ in range(100):
        eta = D @ th + off
        mu = expit(eta)
        w = mu * (1 - mu)
        H = (D * w[:, None]).T @ D + np.diag(prec)
        step = np.linalg.solve(H, D.T @ (mu - y) + prec * th)
        m = np.max(np.abs(step))
        if m > 5:
            step *= 5 / m
        th -= step
        if m < 1e-7:
            break
    eta = D @ th + off
    w = expit(eta) * (1 - expit(eta))
    H = (D * w[:, None]).T @ D + np.diag(prec)
    ll = float(np.sum(y * eta - np.logaddexp(0, eta)))
    lml = ll - 0.5 * np.sum(prec * th ** 2) + 0.5 * np.sum(np.log(prec)) - 0.5 * np.linalg.slogdet(H)[1]
    return th, H, lml


def fit(y, X, pX, Z, off=0.0, sigmas=None):
    """Random intercepts (columns of Z) with a common sd chosen by Laplace marginal likelihood."""
    D = np.hstack([X, Z])

    def run(ls, th0=None):
        return newton(y, D, np.concatenate([pX, np.full(Z.shape[1], np.exp(-2 * ls))]), off, th0)

    grid = np.log(SIGMA_GRID if sigmas is None else sigmas)
    th, res = None, []
    for ls in grid:
        th, H, lml = run(ls, th)
        res.append((lml, th))
    i = int(np.argmax([r[0] for r in res]))
    if sigmas is None and 0 < i < len(grid) - 1:
        th0 = res[i][1]
        r = minimize_scalar(lambda ls: -run(ls, th0)[2], bounds=(grid[i - 1], grid[i + 1]), method="bounded",
                            options=dict(xatol=0.03))
        ls = float(r.x)
    else:
        ls = grid[i]
    th, H, lml = run(ls, res[i][1])
    return dict(th=th, H=H, sigma=float(np.exp(ls)), lml=float(lml), p=X.shape[1])


def predict_ll(f, X, Z, y, off=0.0):
    D = np.hstack([X, Z])
    eta = D @ f["th"] + off
    v = np.einsum("ij,jk,ik->i", D, np.linalg.inv(f["H"]), D)
    p = np.clip(expit(eta / np.sqrt(1 + np.pi * v / 8)), 1e-9, 1 - 1e-9)
    return y * np.log(p) + (1 - y) * np.log(1 - p)


def heldout(ds, model, tr, te, off=None):
    X, pX = ds.design(model)
    o = np.zeros(ds.n) if off is None else off
    f = fit(ds.y[tr], X[tr], pX, ds.Z[tr], o[tr])
    return predict_ll(f, X[te], ds.Z[te], ds.y[te], o[te])


# ---------------------------------------------------------------- validation

def _spatial_rep(args):
    ds, specs, seed = args
    rng = np.random.default_rng(seed)
    ub = np.unique(ds.block)
    fold_of = dict(zip(ub, rng.permutation(len(ub)) % N_FOLD))
    f = np.array([fold_of[x] for x in ds.block])
    L = {m: np.zeros(ds.n) for m in specs}
    for fo in range(N_FOLD):
        tr, te = f != fo, f == fo
        for m, (base, off) in specs.items():
            L[m][te] = heldout(ds, base, tr, te, off)
    return L


def spatial(ds, models, n_rep, seed, pool, specs=None):
    """Pointwise held-out log-likelihood per repeat; specs: label -> (model, fixed offset or None)."""
    specs = specs or {m: (m, None) for m in models}
    reps = pool.map(_spatial_rep, [(ds, specs, seed * 1000 + r) for r in range(n_rep)])
    return {m: np.array([r[m] for r in reps]) for m in specs}


def _loso_one(args):
    ds, models, j = args
    tr, te = ds.gid != j, ds.gid == j
    return j, {m: heldout(ds, m, tr, te) for m in models}


def loso(ds, models, pool):
    L = {m: np.zeros(ds.n) for m in models}
    for j, r in pool.map(_loso_one, [(ds, models, j) for j in range(len(ds.groups))]):
        for m in models:
            L[m][ds.gid == j] = r[m]
    return L


def compare(L, a, b, ds=None, rng=None, blocks=None):
    """Held-out log-likelihood of b minus a: total, pointwise standard error, spread over repeats, group bootstrap,
    and (with `blocks`) a 95% interval from resampling the sky blocks."""
    La, Lb = np.atleast_2d(L[a]), np.atleast_2d(L[b])
    d = (Lb - La).mean(0)
    out = dict(delta=float(d.sum()), se=float(np.sqrt(len(d) * d.var())))
    if blocks is not None:
        ub, inv = np.unique(np.asarray(blocks).astype(str), return_inverse=True)
        tot = np.bincount(inv, weights=d, minlength=len(ub))
        brng = np.random.default_rng(7)
        bs = np.array([tot[brng.integers(0, len(ub), len(ub))].sum() for _ in range(N_BOOT)])
        out["block_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    if La.shape[0] > 1:
        out["rep_sd"] = float((Lb - La).sum(1).std())
    if ds is not None:
        J = len(ds.groups)
        dg = np.array([d[ds.gid == j].sum() for j in range(J)])
        bs = np.array([dg[rng.integers(0, J, J)].sum() for _ in range(N_BOOT)])
        out.update(boot_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                   groups_better=int((dg > 0).sum()), n_groups=J,
                   per_group={str(ds.groups[j]): float(dg[j]) for j in range(J)})
    return out


def full_fit(ds, model):
    X, pX = ds.design(model)
    f = fit(ds.y, X, pX, ds.Z)
    C = np.linalg.inv(f["H"])
    se_ = np.sqrt(np.diag(C))
    out = dict(sigma=f["sigma"], lml=f["lml"], odds={})
    if model != "A0":
        b, e = f["th"][1], se_[1]
        out["age_odds_per_dex"] = [float(np.exp(b)), float(np.exp(b - 1.96 * e)), float(np.exp(b + 1.96 * e))]
    for k, i in zip(TERMS[model], ds.env_index(model)):
        b, e = f["th"][i], se_[i]
        out["odds"][k] = [float(np.exp(b)), float(np.exp(b - 1.96 * e)), float(np.exp(b + 1.96 * e))]
        out.setdefault("beta_per_sd", {})[k] = float(b)
        out.setdefault("beta_se", {})[k] = float(e)
    return out


def random_slope(ds):
    """Model B with a random Lambda* slope per subgroup; sigma_u x sigma_v grid."""
    X, pX = ds.design("B")
    Z = np.hstack([ds.Z, ds.Z * ds.z["lam"][:, None]])
    J = len(ds.groups)
    D = np.hstack([X, Z])
    su, sv = np.exp(np.linspace(np.log(0.02), np.log(3.0), 10)), np.exp(np.linspace(np.log(0.01), np.log(2.0), 10))
    best, th = None, None
    for a in su:
        for b in sv:
            prec = np.concatenate([pX, np.full(J, a ** -2), np.full(J, b ** -2)])
            th, H, lml = newton(ds.y, D, prec, 0.0, th)
            if best is None or lml > best[0]:
                best = (lml, a, b, th, H)
    lml, a, b, th, H = best
    i = ds.env_index("B")[0]
    e = np.sqrt(np.linalg.inv(H)[i, i])
    no_slope = max(newton(ds.y, D, np.concatenate([pX, np.full(J, aa ** -2), np.full(J, sv[0] ** -2)]), 0.0)[2] for aa in su)
    return dict(sigma_u=float(a), sigma_v=float(b), lam_odds=[float(np.exp(th[i])), float(np.exp(th[i] - 1.96 * e)),
                float(np.exp(th[i] + 1.96 * e))], delta_lml_vs_fixed_slope=float(lml - no_slope),
                group_slopes={str(ds.groups[j]): float(np.exp(th[i] + th[X.shape[1] + J + j])) for j in range(J)})


def load_sets(tau_col="tau", shuffle_rng=None):
    T = Table.read(data(INPUTS))
    out = {}
    for name in SETS:
        t = T[np.asarray(T["set"]).astype(str) == name]
        if shuffle_rng is not None:
            t = t.copy()
            key = np.char.add(np.asarray(t["group"]).astype(str), np.asarray(t["cbin"]).astype(str))
            y = np.asarray(t["disc"], int).copy()
            for k in np.unique(key):
                i = np.flatnonzero(key == k)
                y[i] = y[shuffle_rng.permutation(i)]
            t["disc"] = y
        out[name] = DataSet(t, name, tau_col)
    return out


def primaries(S, pool, n_rep, seed, rng, verbose=True):
    res = {}
    models = ("A",) + ENV
    sp = {name: spatial(S[name], models, n_rep, seed + i, pool) for i, name in enumerate(SETS)}
    c = compare(sp["Orion-L"], "B", "F", blocks=S["Orion-L"].block)
    c["gain"] = bool(c["delta"] > 2 * c["se"])
    res["P1"] = c
    res["spatial"] = {name: {m: compare(sp[name], "A", m, blocks=S[name].block) for m in ENV} for name in SETS}
    res["P2"] = {}
    for name in ("Orion-K", "Upper Sco"):
        best = max(ENV, key=lambda m: res["spatial"][name][m]["delta"])
        L = loso(S[name], ("A", best), pool)
        c = compare(L, "A", best, S[name], rng)
        c["model"] = best
        c["gain"] = bool(c["delta"] > 2 * c["se"] and c["boot_ci"][0] > 0)
        res["P2"][name] = c
    if verbose:
        log(f"   P1 Orion-L spatial F - B: {res['P1']['delta']:+.2f} +- {res['P1']['se']:.2f}")
        for name, c in res["P2"].items():
            log(f"   P2 {name} LOSO {c['model']} - A: {c['delta']:+.2f} +- {c['se']:.2f} boot [{c['boot_ci'][0]:+.1f}, {c['boot_ci'][1]:+.1f}]")
    return res, sp


def dryrun():
    rng = np.random.default_rng(32)
    out = []
    with Pool(4) as pool:
        for i in range(N_SHUF):
            S = load_sets(shuffle_rng=rng)
            r, _ = primaries(S, pool, N_REP_DRY, 100 + i, rng, verbose=False)
            out.append(dict(P1=r["P1"], P2=r["P2"]))
            log(f"shuffle {i + 1}: P1 {r['P1']['delta']:+.2f} +- {r['P1']['se']:.2f} ({'gain' if r['P1']['gain'] else '-'}); "
                + "; ".join(f"P2 {k} {v['model']} {v['delta']:+.2f} +- {v['se']:.2f} ({'gain' if v['gain'] else '-'})" for k, v in r["P2"].items()))
    summ = dict(n=N_SHUF, P1_gain_rate=float(np.mean([o["P1"]["gain"] for o in out])),
                P2_gain_rate={k: float(np.mean([o["P2"][k]["gain"] for o in out])) for k in ("Orion-K", "Upper Sco")})
    log(f"\n-> calibration: P1 declared a gain in {summ['P1_gain_rate']:.0%} of shuffles; P2 "
        + ", ".join(f"{k} {v:.0%}" for k, v in summ["P2_gain_rate"].items()))
    (DATA / "results_disc_unified_dryrun.json").write_text(json.dumps(dict(summary=summ, shuffles=out), indent=1))


def test():
    rng = np.random.default_rng(33)
    S = load_sets()
    out = {}
    with Pool(4) as pool:
        log("== primary")
        prim, sp = primaries(S, pool, N_REP, 1, rng)
        out.update(P1=prim["P1"], P2=prim["P2"], spatial=prim["spatial"])
        log("\n== full-data fits (odds per sd; age per dex)")
        out["fits"] = {}
        for name in SETS:
            out["fits"][name] = {m: full_fit(S[name], m) for m in MODELS}
            for m, f in out["fits"][name].items():
                terms = "; ".join(f"{k} {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]" for k, v in f["odds"].items())
                age = f.get("age_odds_per_dex")
                log(f"   {name:9s} {m:2s} sigma {f['sigma']:.2f}  " + (f"age {age[0]:.2f} [{age[1]:.2f}, {age[2]:.2f}]  " if age else "") + terms)
        log("\n== spatial validation, against A (nats)")
        for name in SETS:
            log(f"   {name}: " + "; ".join(f"{m} {c['delta']:+.2f} +- {c['se']:.2f}" for m, c in out["spatial"][name].items()))
        log("\n== leave one subgroup out, against A (nats)")
        out["loso"] = {}
        for name in SETS:
            L = loso(S[name], tuple(MODELS), pool)
            out["loso"][name] = {m: compare(L, "A", m, S[name], rng) for m in ENV}
            out["loso"][name]["age"] = compare(L, "A0", "A", S[name], rng)
            log(f"   {name}: " + "; ".join(f"{m} {c['delta']:+.2f} +- {c['se']:.2f} [{c['boot_ci'][0]:+.1f}, {c['boot_ci'][1]:+.1f}]"
                                         for m, c in out["loso"][name].items()) + "  (age: A against A0)")
        log("\n== transfer of slopes per physical unit (target spatial validation, against A)")
        out["transfer"] = {}
        for src, tgt in (("Orion-L", "Upper Sco"), ("Upper Sco", "Orion-L")):
            specs = {"A": ("A", None)}
            for m in ENV:
                f = out["fits"][src][m]
                specs[m] = ("A", sum(f["beta_per_sd"][k] / S[src].sd[k] * (S[tgt].raw[k] - S[tgt].mean[k]) for k in MODELS[m]))
            L = spatial(S[tgt], None, N_REP, 50 + len(out["transfer"]), pool, specs=specs)
            out["transfer"][f"{src} -> {tgt}"] = {m: compare(L, "A", m) for m in ENV}
            log(f"   {src} -> {tgt}: " + "; ".join(f"{m} {c['delta']:+.2f} +- {c['se']:.2f}" for m, c in out["transfer"][f"{src} -> {tgt}"].items()))
        log("\n== measurement error: tau as its mean over realisations")
        Src = load_sets(tau_col="tau_rc")
        inp = json.loads((DATA / "results_disc_unified_inputs.json").read_text())
        out["regression_calibration"] = {}
        for i, name in enumerate(SETS):
            L = spatial(Src[name], ("A", "D", "E", "F"), N_REP, 70 + i, pool)
            fits = {m: full_fit(Src[name], m) for m in ("D", "E", "F")}
            rel = inp[name]["reliability_log_tau"]
            bD, eD = out["fits"][name]["D"]["beta_per_sd"]["tau"], out["fits"][name]["D"]["beta_se"]["tau"]
            out["regression_calibration"][name] = dict(
                reliability=rel, fits=fits, spatial={m: compare(L, "A", m) for m in ("D", "E", "F")},
                D_attenuation_corrected=[float(np.exp(bD / rel)), float(np.exp((bD - 1.96 * eD) / rel)), float(np.exp((bD + 1.96 * eD) / rel))])
            r = out["regression_calibration"][name]
            log(f"   {name}: reliability {rel:.2f}; D tau {fits['D']['odds']['tau'][0]:.2f} [{fits['D']['odds']['tau'][1]:.2f}, "
                f"{fits['D']['odds']['tau'][2]:.2f}], corrected nominal {r['D_attenuation_corrected'][0]:.2f}; spatial "
                + "; ".join(f"{m} {c['delta']:+.2f} +- {c['se']:.2f}" for m, c in r["spatial"].items()))
    log("\n== random Lambda* slopes (model B)")
    out["random_slope"] = {}
    for name in SETS:
        r = random_slope(S[name])
        out["random_slope"][name] = r
        log(f"   {name}: sigma_u {r['sigma_u']:.2f}, sigma_v {r['sigma_v']:.2f}; Lambda* {r['lam_odds'][0]:.2f} "
            f"[{r['lam_odds'][1]:.2f}, {r['lam_odds'][2]:.2f}]; log ML gain over a common slope {r['delta_lml_vs_fixed_slope']:+.2f}")
    p1 = out["P1"]
    log(f"\n-> P1 Orion-L, F against B (spatial): {p1['delta']:+.2f} +- {p1['se']:.2f}: "
        + ("tau and FUV ADD information beyond Lambda*" if p1["gain"] else "no gain beyond Lambda*"))
    for name, c in out["P2"].items():
        log(f"-> P2 {name}, {c['model']} against A (LOSO): {c['delta']:+.2f} +- {c['se']:.2f}, bootstrap [{c['boot_ci'][0]:+.1f}, "
            f"{c['boot_ci'][1]:+.1f}], better in {c['groups_better']} of {c['n_groups']} subgroups: "
            + ("environment PREDICTS unseen subgroups" if c["gain"] else "no gain for unseen subgroups"))
    (DATA / "results_disc_unified.json").write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- post hoc (after the test; not fixed in advance)

def kounkel_stars():
    """Orion-L rows of the stars in Orion-K, and each one's Kounkel subgroup log age."""
    T = Table.read(data(INPUTS))
    st = np.asarray(T["set"]).astype(str)
    tL, tK = T[st == "Orion-L"], T[st == "Orion-K"]
    kid = dict(zip(np.asarray(tK["dr4_source_id"], np.int64), np.asarray(tK["log_age_group"], float)))
    sub = tL[np.isin(np.asarray(tL["dr4_source_id"], np.int64), list(kid))]
    return sub, np.array([kid[int(i)] for i in sub["dr4_source_id"]])


def tau_by_group(ds):
    """Model F with a separate tau slope in each subgroup (fixed), random intercepts."""
    Xb, pX = ds.design("B")
    X = np.hstack([Xb, ds.z["fuv_dose"][:, None], ds.Z * ds.z["tau"][:, None]])
    pX = np.concatenate([pX, np.full(1 + len(ds.groups), PRIOR_SD ** -2)])
    f = fit(ds.y, X, pX, ds.Z)
    C = np.linalg.inv(f["H"])
    out = {}
    for j, g in enumerate(ds.groups):
        i = Xb.shape[1] + 1 + j
        b, e = f["th"][i], np.sqrt(C[i, i])
        out[str(g)] = [float(np.exp(b)), float(np.exp(b - 1.96 * e)), float(np.exp(b + 1.96 * e))]
    return out


def posthoc():
    S = load_sets()
    sub, kage = kounkel_stars()
    out = {}
    with Pool(4) as pool:
        L = spatial(S["Orion-L"], ("B", "BT", "BF", "F"), N_REP, 90, pool)
        out["orion_L_terms"] = dict(BT_vs_B=compare(L, "B", "BT"), BF_vs_B=compare(L, "B", "BF"), F_vs_BT=compare(L, "BT", "F"),
                                    BT_fit=full_fit(S["Orion-L"], "BT"))
        r = out["orion_L_terms"]
        log(f"== Orion-L: Lambda* + tau against Lambda* {r['BT_vs_B']['delta']:+.2f} +- {r['BT_vs_B']['se']:.2f}; Lambda* + FUV "
            f"{r['BF_vs_B']['delta']:+.2f} +- {r['BF_vs_B']['se']:.2f}; F against Lambda* + tau {r['F_vs_BT']['delta']:+.2f} +- {r['F_vs_BT']['se']:.2f}")
        log("   B+tau: " + "; ".join(f"{k} {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]" for k, v in r["BT_fit"]["odds"].items()))
        for key, ds in (("kstars_lodestar_groups", DataSet(sub, "Orion-K stars, LODESTAR groups")),
                        ("kstars_lodestar_groups_kage", DataSet(sub, "Orion-K stars, LODESTAR groups + Kounkel subgroup age",
                                                                extra=[kage - kage.mean()])),
                        ("orion_K", S["Orion-K"])):
            L = spatial(ds, ("A", "B", "BT", "F"), N_REP, 91 + len(out), pool)
            out[key] = dict(n=ds.n, n_disc=int(ds.y.sum()), BT_vs_B=compare(L, "B", "BT"), F_vs_B=compare(L, "B", "F"),
                            B_vs_A=compare(L, "A", "B"), BT_fit=full_fit(ds, "BT"))
            r = out[key]
            log(f"== {ds.name} ({ds.n} stars, {r['n_disc']} discs): B - A {r['B_vs_A']['delta']:+.2f} +- {r['B_vs_A']['se']:.2f}; "
                f"B+tau - B {r['BT_vs_B']['delta']:+.2f} +- {r['BT_vs_B']['se']:.2f}; F - B {r['F_vs_B']['delta']:+.2f} +- {r['F_vs_B']['se']:.2f}")
            log("   B+tau: " + "; ".join(f"{k} {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]" for k, v in r["BT_fit"]["odds"].items()))
    ds = S["Orion-K"]
    J = len(ds.groups)
    mean = {k: np.array([ds.raw[k][ds.gid == j].mean() for j in range(J)]) for k in ("tau", "lam")}
    age = np.array([ds.age[ds.gid == j][0] for j in range(J)])
    frac = np.array([ds.y[ds.gid == j].mean() for j in range(J)])
    sp = lambda a_, b_: dict(rho=float(spearmanr(a_, b_).correlation), p=float(spearmanr(a_, b_).pvalue))
    out["subgroup_means_orion_K"] = dict(tau_vs_age=sp(mean["tau"], age), tau_vs_disc_fraction=sp(mean["tau"], frac),
                                         lam_vs_age=sp(mean["lam"], age), disc_fraction_vs_age=sp(frac, age))
    log("== Orion-K subgroup means (Spearman): " + "; ".join(f"{k} {v['rho']:+.2f} (p {v['p']:.3f})" for k, v in out["subgroup_means_orion_K"].items()))
    out["tau_by_group"] = {name: tau_by_group(S[name]) for name in ("Orion-L", "Orion-K")}
    for name, r in out["tau_by_group"].items():
        log(f"== tau slope by subgroup, {name} (model F): " + "; ".join(f"{g} {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]" for g, v in r.items()))
    (DATA / "results_disc_unified_posthoc.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"inputs": inputs, "dryrun": dryrun, "test": test, "posthoc": posthoc}[sys.argv[1]]()
