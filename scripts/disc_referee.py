"""
Checks made for a referee report on the disc paper. None was fixed in advance; the paper labels them as made afterwards.

  residual  The residual association between Lambda* and discs within Orion's warmer velocity components (hot, mid and
            single; 622 stars): (a) the paper's preferred statistic, the odds per unit Lambda* with the 1-degree
            sky-block bootstrap interval, and the two-sided p from that bootstrap; (b) the same with and without
            lambda Ori, and per group; (c) how much of it age structure inside the warm components could produce:
            the within-component gradient of each age indicator with Lambda* (sky-block bootstrap), converted to dex of
            age (log g x 1.5, photometric dM x 0.6, Gaia-ESO gamma with its calibration) and to disc odds with an
            exponential decline (tau = 2.5 Myr) at each group's age, as for the whole association in disc_age_env.py
            and disc_ges.py; the inverse-variance mean gives the share of the residual's log-odds age could produce.
  joint     One model for the three independent regions (Orion with Kounkel's subgroups, Sco-Cen, Taurus): logistic,
            random subgroup intercepts, region intercepts, region-specific colour (and G) terms, and
              M0  no age;  L1  one slope in log10 age;  L3  a slope per region;
              T1  one slope in age in Myr (an exponential decline with one e-folding time for all regions: for small
                  disc fractions logit f ~ ln f0 - t/tau, so the slope per dex grows with the age);  T3  per region.
            Ages are centred on each region's mean, so only relative ages within a region enter. Leave-one-subgroup-
            out held-out log-likelihood over all 55 subgroups, by region, with subgroup-bootstrap intervals; full fits
            for the slopes. Taurus's own slope in L3, as a fraction of Orion's, bounds the age dependence Taurus allows.
  lambda    How much of Lambda*'s predictive power a core/halo description carries (Orion, the investigation sample of
            disc_inv_environment.py): held-out log-likelihood (20 repeats of 10-fold cross-validation over 1-degree
            sky blocks) of strata plus Lambda*, the distance from the centre of the star's velocity population, the
            cold-component flag, and their combinations; strata group x colour x G, and velocity component x colour x G.
  minor     Numbers for the minor comments: the share of all Luhman & Esplin discs the WISE flag misses, the spread
            between the four Sco-Cen age estimates.

    python scripts/disc_referee.py [residual|joint|lambda|minor|all]   -> data/results_disc_referee.json (merged)
"""
import json
import sys
from multiprocessing import Pool

import numpy as np
from astropy.table import Table, join
from scipy.stats import norm

from lodestar.paths import DATA, data

import disc_age_env as dae
import disc_density as dd
import disc_generations as dg
import disc_review as drv
import disc_unified_model as um
import scocen_discs as scd
import taurus_discs as td
from carina_inference import logit_fit

OUT = DATA / "results_disc_referee.json"
N_BOOT = 4000
N_REP, N_FOLD = 20, 10
TAU = 2.5


def log(*a):
    print(*a, flush=True)


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c], float), np.nan)


def blocks(t, size=1.0):
    l, b = drv.lb(t)
    return np.char.add(np.floor(l / size).astype(int).astype(str), np.char.add(":", np.floor(b / size).astype(int).astype(str)))


# ------------------------------------------------------------------ residual

def warm_sample():
    o = dg.with_indicators()
    vel, _ = dg.assign_components()
    oo = join(o, vel["dr4_source_id", "vcomp"], keys="dr4_source_id")
    g, vc = np.asarray(oo["group"]).astype(str), np.asarray(oo["vcomp"]).astype(str)
    named = ~np.isin(g, list(dd.ORI_NOT_GROUPS))
    t = oo[named & np.array([x.endswith(("|hot", "|mid", "|single")) for x in vc])].copy()
    t["named"] = t["group"]
    t["group"] = t["vcomp"]
    return t


def odds_block(t, rng, n_boot=N_BOOT):
    lab, keep = dd.strata(t, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    s, L = t[keep], lab[keep]
    lam, y = fl(s, "lam4"), np.asarray(s["disc"], int)
    S = np.unique(L)
    X = np.column_stack([lam] + [(L == u).astype(float) for u in S])
    b, _ = logit_fit(X, y.astype(float))
    pr = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
    cov = np.linalg.inv(X.T @ (X * (pr * (1 - pr))[:, None]) + 1e-6 * np.eye(X.shape[1]))
    se = float(np.sqrt(cov[0, 0]))
    blk = blocks(s)
    ub = np.unique(blk)
    members = {u: np.flatnonzero(blk == u) for u in ub}
    bs = []
    for _ in range(n_boot):
        idx = np.concatenate([members[u] for u in rng.choice(ub, len(ub), replace=True)])
        if y[idx].sum() < 5:
            continue
        bs.append(drv.fit(lam[idx], y[idx], L[idx])[0])
    bs = np.array(bs)
    frac_ge = float(np.mean(bs >= 0))
    return dict(n=int(len(s)), n_disc=int(y.sum()), n_strata=int(len(S)), odds=float(np.exp(b[0])),
                model_ci=[float(np.exp(b[0] - 1.96 * se)), float(np.exp(b[0] + 1.96 * se))],
                wald_p=float(2 * norm.sf(abs(b[0] / se))),
                block_ci=[float(np.exp(np.percentile(bs, 2.5))), float(np.exp(np.percentile(bs, 97.5)))],
                block_p=float(min(1.0, 2 * min(frac_ge, 1 - frac_ge))), n_blocks=int(len(ub)), n_boot=int(len(bs)))


def residual():
    rng = np.random.default_rng(101)
    t = warm_sample()
    out = {"all": odds_block(t, rng)}
    nm = np.asarray(t["named"]).astype(str)
    lo = "$\\lambda$ Ori"
    out["without lambda Ori"] = odds_block(t[nm != lo], rng)
    out["lambda Ori only"] = odds_block(t[nm == lo], rng)
    for gg in np.unique(nm):
        if gg != lo:
            out[f"only {gg}"] = odds_block(t[nm == gg], rng)
    for k, r in out.items():
        log(f"== {k}: {r['n']} stars, {r['n_disc']} discs: odds {r['odds']:.2f} model [{r['model_ci'][0]:.2f}, "
            f"{r['model_ci'][1]:.2f}] (p {r['wald_p']:.3f}); blocks [{r['block_ci'][0]:.2f}, {r['block_ci'][1]:.2f}] "
            f"(p {r['block_p']:.3f}, {r['n_blocks']} blocks)")
    # age structure inside the warm components
    lab, keep = dd.strata(t, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    tn = t.copy()
    tn["group"] = tn["named"]
    sens = dae.dlogit_dlogt(tn, keep, TAU)
    ln_res = np.log(out["all"]["odds"])
    GE = json.loads((DATA / "results_disc_ges.json").read_text())
    conv = {"age_logg": 1.5, "dM": 0.6, "age_gamma": 1 / GE["calibration"]["gamma"]["slope_per_dex"]}
    est = {}
    for ind, c in conv.items():
        if ind not in t.colnames:
            continue
        gr = dae.gradient(t[keep], ind, rng)          # within velocity component ('group' = vcomp)
        boot = np.asarray(gr.pop("boot"))
        dlt, err = c * gr["slope"], abs(c) * (gr["ci95"][1] - gr["ci95"][0]) / 3.92
        est[ind] = dict(n=gr["n"], slope=gr["slope"], ci95=gr["ci95"], dlogt=float(dlt), err=float(err),
                        share=float(dlt * sens / ln_res))
        log(f"   {ind}: {gr['n']} stars, gradient {gr['slope']:+.4f} [{gr['ci95'][0]:+.4f}, {gr['ci95'][1]:+.4f}] "
            f"-> {dlt:+.3f} +- {err:.3f} dex per unit Lambda*; share of the residual {dlt * sens / ln_res:+.2f}")
    w = np.array([1 / v["err"] ** 2 for v in est.values()])
    m = float(np.sum(w * np.array([v["dlogt"] for v in est.values()])) / w.sum())
    e = float(1 / np.sqrt(w.sum()))
    sh = [float((m - 1.96 * e) * sens / ln_res), float((m + 1.96 * e) * sens / ln_res)]
    out["age_structure"] = dict(sensitivity=float(sens), estimates=est, mean_dlogt=m, err_dlogt=e,
                                share=float(m * sens / ln_res), share_ci95=sorted(sh),
                                needed_dlogt=float(ln_res / sens))
    A = out["age_structure"]
    log(f"   combined {m:+.3f} +- {e:.3f} dex per unit Lambda* (needed {A['needed_dlogt']:+.3f}): share of the residual "
        f"{A['share']:+.2f} [{A['share_ci95'][0]:+.2f}, {A['share_ci95'][1]:+.2f}]")
    return out


# ------------------------------------------------------------------ joint model

def region_table():
    U = Table.read(data(um.INPUTS))
    ok = np.asarray(U["set"]).astype(str) == "Orion-K"
    rows = []
    for name, t in (("Orion", U[ok]), ("Sco-Cen", scd.load()), ("Taurus", td.load())):
        rows.append(Table({"region": np.full(len(t), name), "group": np.char.add(f"{name}:", np.asarray(t["group"]).astype(str)),
                           "log_age": np.asarray(t["log_age_group"], float), "disc": np.asarray(t["disc"], int),
                           "cbin": np.asarray(t["cbin"], int), "gbin": np.asarray(t["gbin"], int)}))
    from astropy.table import vstack
    return vstack(rows)


class Joint:
    REG = ("Orion", "Sco-Cen", "Taurus")

    def __init__(self, t):
        self.y = np.asarray(t["disc"], float)
        self.reg = np.asarray(t["region"]).astype(str)
        gr = np.asarray(t["group"]).astype(str)
        self.groups = np.unique(gr)
        self.gid = np.searchsorted(self.groups, gr)
        self.greg = np.array([self.reg[self.gid == j][0] for j in range(len(self.groups))])
        self.Z = np.zeros((len(gr), len(self.groups)))
        self.Z[np.arange(len(gr)), self.gid] = 1.0
        la = np.asarray(t["log_age"], float)
        tm = 10 ** la
        self.la, self.tm = np.zeros(len(la)), np.zeros(len(la))
        for r in self.REG:
            k = self.reg == r
            js = np.unique(self.gid[k])
            self.la[k] = la[k] - np.mean([la[self.gid == j][0] for j in js])
            self.tm[k] = tm[k] - np.mean([tm[self.gid == j][0] for j in js])
        self.R = np.column_stack([(self.reg == r).astype(float) for r in self.REG])
        nuis = []
        for r in self.REG:
            k = self.reg == r
            for col in ("cbin", "gbin"):
                v = np.asarray(t[col], int)
                cats, cnt = np.unique(v[k], return_counts=True)
                ref = cats[np.argmax(cnt)]
                nuis += [(k & (v == c)).astype(float) for c in cats if c != ref]
        self.nuis = np.column_stack(nuis)

    def design(self, model):
        age = {"M0": [], "L1": [self.la[:, None]], "L3": [self.R * self.la[:, None]],
               "T1": [self.tm[:, None]], "T3": [self.R * self.tm[:, None]]}[model]
        X = np.column_stack([self.R, self.nuis] + age)
        prec = np.full(X.shape[1], um.PRIOR_SD ** -2)
        prec[:3] = um.PRIOR_SD_INT ** -2
        return X, prec


def _loso(args):
    J, j, model = args
    X, p = J.design(model)
    tr, te = J.gid != j, J.gid == j
    f = um.fit(J.y[tr], X[tr], p, J.Z[tr])
    return j, um.predict_ll(f, X[te], J.Z[te], J.y[te])


def joint():
    J = Joint(region_table())
    models = ("M0", "L1", "L3", "T1", "T3")
    L = {m: np.zeros(len(J.y)) for m in models}
    with Pool(4) as pool:
        for m in models:
            for j, v in pool.map(_loso, [(J, j, m) for j in range(len(J.groups))]):
                L[m][J.gid == j] = v
    rng = np.random.default_rng(103)
    out = {"n": int(len(J.y)), "n_groups": int(len(J.groups)),
           "regions": {r: dict(n=int((J.reg == r).sum()), n_disc=int(J.y[J.reg == r].sum()),
                               n_groups=int((J.greg == r).sum())) for r in J.REG}, "compare": {}, "fits": {}}

    def cmp(a, b, mask=None):
        d = L[b] - L[a]
        dg_ = np.array([d[J.gid == j].sum() for j in range(len(J.groups))])
        sel = np.ones(len(J.groups), bool) if mask is None else (J.greg == mask)
        x = dg_[sel]
        bs = [x[rng.integers(0, len(x), len(x))].sum() for _ in range(N_BOOT)]
        return dict(delta=float(x.sum()), boot_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                    groups_better=int((x > 0).sum()), n_groups=int(len(x)))
    for a, b in (("M0", "L1"), ("L1", "L3"), ("L1", "T1"), ("M0", "T1"), ("T1", "T3")):
        out["compare"][f"{b} vs {a}"] = {"all": cmp(a, b), **{r: cmp(a, b, r) for r in J.REG}}
        c = out["compare"][f"{b} vs {a}"]
        log(f"== {b} vs {a}: all {c['all']['delta']:+.1f} [{c['all']['boot_ci'][0]:+.1f}, {c['all']['boot_ci'][1]:+.1f}]; "
            + "; ".join(f"{r} {c[r]['delta']:+.1f} [{c[r]['boot_ci'][0]:+.1f}, {c[r]['boot_ci'][1]:+.1f}]" for r in J.REG))
    for m in ("L1", "L3", "T1", "T3"):
        X, p = J.design(m)
        f = um.fit(J.y, X, p, J.Z)
        cov = np.linalg.inv(f["H"])
        k = X.shape[1]
        idx = list(range(k - (3 if m.endswith("3") else 1), k))
        sl = {(J.REG[i] if m.endswith("3") else "shared"): [float(f["th"][q]), float(np.sqrt(cov[q, q]))] for i, q in enumerate(idx)}
        out["fits"][m] = dict(slopes=sl, sigma=f["sigma"])
        log(f"   {m}: " + "; ".join(f"{r} {v[0]:+.3f} +- {v[1]:.3f}" for r, v in sl.items()) + f"; sigma {f['sigma']:.2f}")
    # Taurus's own log-age slope as a fraction of Orion's (unified model, Kounkel subgroups)
    beta_o = float(np.log(json.loads((DATA / "results_disc_unified.json").read_text())["fits"]["Orion-K"]["A"]["age_odds_per_dex"][0]))
    bt, et = out["fits"]["L3"]["slopes"]["Taurus"]
    out["taurus_fraction_of_orion"] = dict(beta_orion=beta_o, frac=bt / beta_o,
                                           ci95=sorted([(bt - 1.96 * et) / beta_o, (bt + 1.96 * et) / beta_o]))
    g1, e1 = out["fits"]["T1"]["slopes"]["shared"]
    out["tau_myr"] = dict(tau=-1 / g1, ci95=sorted([-1 / (g1 - 1.96 * e1), -1 / (g1 + 1.96 * e1)]) if g1 + 1.96 * e1 < 0 else None)
    tf = out["taurus_fraction_of_orion"]
    log(f"   Taurus slope / Orion's: {tf['frac']:.2f} [{tf['ci95'][0]:.2f}, {tf['ci95'][1]:.2f}]; shared e-folding "
        f"{out['tau_myr']['tau']:.1f} Myr {out['tau_myr']['ci95']}")
    return out


# ------------------------------------------------------------------ Lambda* decomposition

def cv_models(y, cols, lab, blk, rng):
    """Held-out log-likelihood over 1-degree sky blocks for strata plus each set of standardised columns."""
    ub = np.unique(blk)
    keys = list(cols)
    D = {k: np.full((N_REP, len(y)), np.nan) for k in keys}
    for r_ in range(N_REP):
        fold_of = dict(zip(ub, rng.permutation(len(ub)) % N_FOLD))
        f = np.array([fold_of[x] for x in blk])
        for fo in range(N_FOLD):
            tr, te = f != fo, f == fo
            S = np.unique(lab[tr])
            seen = te & np.isin(lab, S)
            St = np.column_stack([(lab == L).astype(float) for L in S])
            for k in keys:
                Z = [((v - v[tr].mean()) / v[tr].std())[:, None] for v in cols[k]]
                Xm = np.column_stack(Z + [St]) if Z else St
                bb, _ = logit_fit(Xm[tr], y[tr].astype(float))
                p = np.clip(1 / (1 + np.exp(-np.clip(Xm[seen] @ bb, -30, 30))), 1e-9, 1 - 1e-9)
                D[k][r_, seen] = y[seen] * np.log(p) + (1 - y[seen]) * np.log(1 - p)
    ll = {k: np.nanmean(D[k], axis=0) for k in keys}
    return ll


def lambda_decomp():
    rng = np.random.default_rng(104)
    o = Table.read(data("inv_orion_environment.ecsv"))
    xyz = Table.read(data("disc_env_orion.ecsv"))["dr4_source_id", "X", "Y", "Z"]
    o = join(o, xyz, keys="dr4_source_id")
    out = {}
    for name, gcol in (("group x colour x G", "group"), ("velocity component x colour x G", "vcomp")):
        t = o[np.isfinite(fl(o, "lam4")) & np.isfinite(fl(o, "d_centre"))].copy()
        if gcol == "vcomp":
            t = t[~np.char.endswith(np.asarray(t["vcomp"]).astype(str), "none")]
            t["group"] = t["vcomp"]
        lab, keep = dd.strata(t, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
        t, lab = t[keep], lab[keep]
        y = np.asarray(t["disc"], int)
        lam, dc_, cold = fl(t, "lam4"), fl(t, "d_centre"), fl(t, "cold")
        cols = {"strata": [], "lam": [lam], "dist": [dc_], "lam+dist": [lam, dc_]}
        if gcol == "group":
            cols.update({"cold": [cold], "lam+cold": [lam, cold], "dist+cold": [dc_, cold], "lam+dist+cold": [lam, dc_, cold]})
        ll = cv_models(y, cols, lab, blocks(t), rng)
        base = ll["strata"]
        ok = np.isfinite(base)
        g = {k: float(np.nansum(ll[k][ok] - base[ok])) for k in cols if k != "strata"}
        se = {k: float(np.sqrt(ok.sum() * np.nanvar(ll[k][ok] - base[ok]))) for k in g}
        S = np.unique(lab)
        X = np.column_stack([(lam - lam.mean()) / lam.std(), (dc_ - dc_.mean()) / dc_.std()] + [(lab == L).astype(float) for L in S])
        b, _ = logit_fit(X, y.astype(float))
        X1 = np.column_stack([(lam - lam.mean()) / lam.std()] + [(lab == L).astype(float) for L in S])
        b1, _ = logit_fit(X1, y.astype(float))
        r = dict(n=int(len(t)), n_disc=int(y.sum()), gains=g, se=se,
                 lam_unique=float(g["lam+dist"] - g["dist"]), lam_shared_with_dist=float(g["lam"] - (g["lam+dist"] - g["dist"])),
                 odds_lam_alone=float(np.exp(b1[0])), odds_lam_with_dist=float(np.exp(b[0])), odds_dist_with_lam=float(np.exp(b[1])))
        out[name] = r
        log(f"== {name}: {r['n']} stars, {r['n_disc']} discs; held-out gains over strata: "
            + ", ".join(f"{k} {v:+.1f}+-{se[k]:.1f}" for k, v in g.items()))
        log(f"   Lambda* alone {g['lam']:+.1f}; beyond distance {r['lam_unique']:+.1f}; odds per sd {r['odds_lam_alone']:.2f} alone, "
            f"{r['odds_lam_with_dist']:.2f} with distance (distance {r['odds_dist_with_lam']:.2f})")
    return out


# ------------------------------------------------------------------ minor

def minor():
    W = json.loads((DATA / "results_wise_discs.json").read_text())["validation"]["upper_sco"]
    a, f = W["disc12_any_disc"], W["disc12_full_disc"]
    other_pos, other_tp = a["pos"] - f["pos"], a["tp"] - f["tp"]
    out = {"census": dict(any_recall=a["recall"], full_recall=f["recall"], n_any=a["pos"], n_full=f["pos"],
                          n_other=other_pos, other_recall=other_tp / other_pos, precision=a["precision"])}
    SI = json.loads((DATA / "results_scocen_discs_inputs.json").read_text())
    groups = list(SI["groups"])
    ages = {c: scd.group_ages(c) for c in scd.AGE_COLS}
    ratios = {c: [ages[c][g] / ages[scd.AGE_COL][g] for g in groups if g in ages[c]] for c in scd.AGE_COLS[1:]}
    out["scocen_ages"] = {c: dict(median=float(np.median(v)), lo=float(np.min(v)), hi=float(np.max(v))) for c, v in ratios.items()}
    allr = np.concatenate(list(ratios.values()))
    out["scocen_ages_all"] = dict(median=float(np.median(allr)), p16=float(np.percentile(allr, 16)), p84=float(np.percentile(allr, 84)),
                                  lo=float(allr.min()), hi=float(allr.max()))
    log(f"== census: W1-W2 finds {a['recall']:.2f} of all discs ({a['pos']}), {f['recall']:.2f} of full discs, "
        f"{other_tp / other_pos:.2f} of the {other_pos} transitional/evolved")
    log("== Sco-Cen ages, other estimate / AgeB-BpRp: " + "; ".join(f"{c} {v['median']:.2f} ({v['lo']:.2f}-{v['hi']:.2f})"
                                                                    for c, v in out["scocen_ages"].items()))
    return out


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name, fn in (("residual", residual), ("joint", joint), ("lambda", lambda_decomp), ("minor", minor)):
        if mode in (name, "all"):
            res[name] = fn()
    OUT.write_text(json.dumps(res, indent=1))
    log(f"wrote {OUT}")


if __name__ == "__main__":
    main()
