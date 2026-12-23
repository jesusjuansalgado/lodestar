"""
Disk occurrence beyond age in the cores of the ONC and NGC 2024 (plan: docs/onc_core_plan.md).

    python scripts/onc_core_test.py inputs   Getman et al. (2014b) table -> data/ref_getman2014b.ecsv (no analysis)
    python scripts/onc_core_test.py power    simulated labels only -> data/results_onc_core_power.json
    python scripts/onc_core_test.py test     P1, P2 and the secondary tests -> data/results_onc_core.json
    python scripts/onc_core_test.py dario    the addendum: the same tests with the HR-diagram ages of Da Rio et al. (2012)
                                             -> data/results_onc_core_dario.json
"""
import io
import json
import sys

import numpy as np
import requests
from astropy.table import Table
from scipy.spatial import cKDTree
from scipy.special import expit
from scipy.stats import spearmanr

from lodestar.paths import DATA, data

VIZ = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
N_FOLD, N_REP, N_BOOT, N_SIM = 10, 50, 2000, 100
BETA_AGE = np.log(0.28) / np.log10(2)          # Orion's age relation, per dex of age
POWER_ORS = (1.5, 2.0, 3.0, 5.0)


def log(*a):
    print(*a, flush=True)


def inputs():
    r = requests.get(VIZ, params={"-source": "J/ApJ/787/109/table1", "-out.all": "", "-out.max": "5000"}, timeout=300)
    r.raise_for_status()
    rows = [l.split("\t") for l in r.text.splitlines() if l and not l.startswith("#")]
    hdr = [h.strip() for h in rows[0]]
    body = [x for x in rows[3:] if len(x) == len(hdr)]
    col = {h: [x[i].strip() for x in body] for i, h in enumerate(hdr)}

    def f(v):
        try:
            return float(v)
        except ValueError:
            return np.nan
    t = Table({"cluster": col["CID"], "desig": col["MPCM"], "ra": [f(v) for v in col["RAJ2000"]],
               "dec": [f(v) for v in col["DEJ2000"]], "R_pc": [f(v) for v in col["R"]],
               "logLX": [f(v) for v in col["logLX"]], "age_myr": [f(v) for v in col["Age"]],
               "dflag": col["DFlag"], "annulus": col["AFlag"]})
    sig = np.full(len(t), np.nan)
    for c in np.unique(t["cluster"]):
        m = np.asarray(t["cluster"]) == c
        dec0 = np.deg2rad(np.nanmedian(np.asarray(t["dec"])[m]))
        xy = np.column_stack([np.asarray(t["ra"])[m] * np.cos(dec0), np.asarray(t["dec"])[m]])
        d, _ = cKDTree(xy).query(xy, k=11)
        sig[m] = 10 / (np.pi * d[:, 10] ** 2)                    # members per square degree within the 10th
    t["log_sigma10"] = np.log10(sig)
    t.meta["source"] = "Getman et al. 2014, ApJ 787, 109 (VizieR J/ApJ/787/109)"
    t.write(data("ref_getman2014b.ecsv"), format="ascii.ecsv", overwrite=True)
    for c in np.unique(t["cluster"]):
        m = np.asarray(t["cluster"]) == c
        log(f"{c}: {m.sum()} stars; R 5-95% {np.nanpercentile(np.asarray(t['R_pc'])[m], [5, 95]).round(2)} pc")
    log("wrote data/ref_getman2014b.ecsv")


def sample(cluster, need_flag=True):
    t = Table.read(data("ref_getman2014b.ecsv"))
    c = np.asarray(t["cluster"]).astype(str)
    fl = np.asarray(t["dflag"]).astype(str)
    keep = np.isin(c, cluster) & np.isfinite(np.asarray(t["age_myr"], float)) & (np.asarray(t["age_myr"], float) > 0)
    keep &= np.isfinite(np.asarray(t["logLX"], float)) & (np.asarray(t["R_pc"], float) > 0)
    if need_flag:
        keep &= np.isin(fl, ["Ks", "noKs", "DSK", "NOD"])
    t = t[keep]
    y = np.isin(np.asarray(t["dflag"]).astype(str), ["Ks", "DSK"]).astype(float)
    X = dict(age=np.log10(np.asarray(t["age_myr"], float)), LX=np.asarray(t["logLX"], float),
             R=np.log10(np.asarray(t["R_pc"], float)), sigma=np.asarray(t["log_sigma10"], float))
    clus = np.asarray(t["cluster"]).astype(str)
    return t, y, X, clus


def design(X, cols, clus):
    Z = [np.ones(len(clus))]
    for u in np.unique(clus)[1:]:
        Z.append((clus == u).astype(float))
    sd = {}
    for c in cols:
        v = X[c]
        sd[c] = v.std()
        Z.append((v - v.mean()) / v.std())
    return np.column_stack(Z), sd


def fit(D, y, prior_int=5.0, prior=2.5):
    prec = np.full(D.shape[1], prior ** -2)
    prec[0] = prior_int ** -2
    b = np.zeros(D.shape[1])
    for _ in range(100):
        p = expit(D @ b)
        H = (D * (p * (1 - p))[:, None]).T @ D + np.diag(prec)
        step = np.linalg.solve(H, D.T @ (y - p) - prec * b)
        b += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return b


def ll(D, y, b):
    p = np.clip(expit(D @ b), 1e-9, 1 - 1e-9)
    return y * np.log(p) + (1 - y) * np.log(1 - p)


def cv_gain(X, y, clus, base, extra, rng, n_rep=N_REP):
    D0, _ = design(X, base, clus)
    D1, _ = design(X, base + [extra], clus)
    d = np.zeros((n_rep, len(y)))
    for r in range(n_rep):
        folds = np.empty(len(y), int)
        for v in (0, 1):
            idx = rng.permutation(np.flatnonzero(y == v))
            folds[idx] = np.arange(len(idx)) % N_FOLD
        for k in range(N_FOLD):
            tr, te = folds != k, folds == k
            d[r, te] = ll(D1[te], y[te], fit(D1[tr], y[tr])) - ll(D0[te], y[te], fit(D0[tr], y[tr]))
    m = d.mean(0)
    return dict(delta=float(m.sum()), se=float(np.sqrt(len(m) * m.var())))


def odds_per_dex(X, y, clus, cols, which, rng, n_boot=N_BOOT):
    D, sd = design(X, cols, clus)
    j = 1 + (len(np.unique(clus)) - 1) + cols.index(which)
    b = fit(D, y)[j] / sd[which]
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        bs.append(fit(D[i], y[i])[j] / sd[which])
    return [float(np.exp(b)), float(np.exp(np.percentile(bs, 2.5))), float(np.exp(np.percentile(bs, 97.5)))]


def reading(o, c):
    if o[1] > 1 and c["delta"] > 2 * c["se"]:
        return "fewer disks towards the centre than the ages predict (environmental direction)"
    if o[2] < 1:
        return "more disks towards the centre than the ages predict (residual age structure)"
    return "no detectable effect of position beyond age"


def run(cluster, rng, xcol="R", with_lx=True, boot=True):
    t, y, X, clus = sample(cluster)
    base = ["age"] + (["LX"] if with_lx else [])
    out = dict(n=int(len(y)), n_disk=int(y.sum()),
               rho_age_R=float(spearmanr(X["age"], X["R"]).statistic), p_rho=float(spearmanr(X["age"], X["R"]).pvalue))
    out["P1"] = cv_gain(X, y, clus, base, xcol, rng)
    out["P2"] = cv_gain(X, y, clus, [xcol] + (["LX"] if with_lx else []), "age", rng)
    if boot:
        out["odds_per_dex"] = odds_per_dex(X, y, clus, base + [xcol], xcol, rng)
        out["age_odds_per_dex"] = odds_per_dex(X, y, clus, base + [xcol], "age", rng, n_boot=500)
        o = out["odds_per_dex"]                       # for the surface density, denser means closer to the centre
        out["reading"] = reading(o if xcol == "R" else [1 / o[0], 1 / o[2], 1 / o[1]], out["P1"])
    return out


def power():
    rng = np.random.default_rng(1)
    t, y_obs, X, clus = sample(["ONC"])
    frac = y_obs.mean()                               # the overall disk fraction only
    za = X["age"] - X["age"].mean()
    out = {}
    for orr in (1.0,) + POWER_ORS:
        hits = 0
        for _ in range(N_SIM):
            eta0 = BETA_AGE * za + np.log(orr) * (X["R"] - X["R"].mean())
            off = np.log(frac / (1 - frac))
            for _ in range(30):                       # match the overall disk fraction
                off += np.log(frac / expit(eta0 + off).mean())
            y = (rng.uniform(size=len(za)) < expit(eta0 + off)).astype(float)
            c = cv_gain(X, y, clus, ["age", "LX"], "R", rng, n_rep=5)
            D, sd = design(X, ["age", "LX", "R"], clus)
            b = fit(D, y)[3] / sd["R"]
            hits += (c["delta"] > 2 * c["se"]) and (b > 0)
        out[str(orr)] = hits / N_SIM
        log(f"injected odds ratio {orr} per dex of R: P1 reads environmental in {hits / N_SIM:.2f}")
    (DATA / "results_onc_core_power.json").write_text(json.dumps(dict(frac=float(frac), n=int(len(y_obs)), rates=out), indent=1))
    log("wrote data/results_onc_core_power.json")


def test():
    rng = np.random.default_rng(7)
    out = {"ONC": run(["ONC"], rng)}
    o = out["ONC"]
    log(f"ONC: {o['n']} stars, {o['n_disk']} disks; Spearman(age, R) {o['rho_age_R']:+.2f} (p {o['p_rho']:.2g})")
    log(f"   P1 position beyond age: dlnL {o['P1']['delta']:+.2f} +- {o['P1']['se']:.2f}; odds per dex of R "
        f"{o['odds_per_dex'][0]:.2f} [{o['odds_per_dex'][1]:.2f}, {o['odds_per_dex'][2]:.2f}] -> {o['reading']}")
    log(f"   P2 age beyond position: dlnL {o['P2']['delta']:+.2f} +- {o['P2']['se']:.2f}; age odds per dex "
        f"{o['age_odds_per_dex'][0]:.2f} [{o['age_odds_per_dex'][1]:.2f}, {o['age_odds_per_dex'][2]:.2f}]")
    sec = {"NGC 2024": run(["NGC 2024"], rng), "both clusters": run(["ONC", "NGC 2024"], rng),
           "ONC, surface density": run(["ONC"], rng, xcol="sigma"), "ONC, without log LX": run(["ONC"], rng, with_lx=False)}
    for k, v in sec.items():
        log(f"   {k}: {v['n']} stars ({v['n_disk']} disks); P1 {v['P1']['delta']:+.2f} +- {v['P1']['se']:.2f}; odds per dex "
            f"{v['odds_per_dex'][0]:.2f} [{v['odds_per_dex'][1]:.2f}, {v['odds_per_dex'][2]:.2f}]; P2 {v['P2']['delta']:+.2f} "
            f"+- {v['P2']['se']:.2f}; {v['reading']}")
    out["secondary"] = sec
    (DATA / "results_onc_core.json").write_text(json.dumps(out, indent=1))
    log("wrote data/results_onc_core.json")


def dario_table():
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    r = requests.get(VIZ, params={"-source": "J/ApJ/748/14/table3", "-out": "RAJ2000,DEJ2000,M1,l_logA1,logA1,M2,logA2",
                                  "-out.max": "5000"}, timeout=300)
    r.raise_for_status()
    rows = [l.split("\t") for l in r.text.splitlines() if l and not l.startswith("#")]
    hdr = [h.strip() for h in rows[0]]
    body = [x for x in rows[3:] if len(x) == len(hdr)]
    col = {h: [x[i].strip() for x in body] for i, h in enumerate(hdr)}

    def f(v):
        try:
            return float(v)
        except ValueError:
            return np.nan
    c = SkyCoord(col["RAJ2000"], col["DEJ2000"], unit=(u.hourangle, u.deg))
    return c, {k: np.array([f(v) for v in col[k]]) for k in ("M1", "logA1", "M2", "logA2")}, np.array([v != "" for v in col["l_logA1"]])


def dario():
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    rng = np.random.default_rng(11)
    t, y, X, clus = sample(["ONC"])
    cd, D, lim = dario_table()
    idx, d2, _ = SkyCoord(np.asarray(t["ra"]) * u.deg, np.asarray(t["dec"]) * u.deg).match_to_catalog_sky(cd)
    m = (d2.arcsec < 1.0) & np.isfinite(D["logA1"][idx]) & ~lim[idx] & (D["M1"][idx] > 0)
    out = {"n_matched": int(m.sum())}
    yy, cc = y[m], clus[m]
    base = {k: v[m] for k, v in X.items()}
    sets = {"B98": dict(age=D["logA1"][idx][m], LX=np.log10(D["M1"][idx][m]), R=base["R"]),
            "DM98": dict(age=D["logA2"][idx][m], LX=np.log10(np.clip(D["M2"][idx][m], 1e-3, None)), R=base["R"]),
            "AgeJX, same stars": dict(age=base["age"], LX=base["LX"], R=base["R"])}
    out["rho_ageJX_B98"] = float(spearmanr(base["age"], D["logA1"][idx][m]).statistic)
    for name, Xs in sets.items():
        ok = np.all([np.isfinite(v) for v in Xs.values()], axis=0)
        Xo = {k: v[ok] for k, v in Xs.items()}
        r = dict(n=int(ok.sum()), n_disk=int(yy[ok].sum()), rho_age_R=float(spearmanr(Xo["age"], Xo["R"]).statistic))
        r["P1"] = cv_gain(Xo, yy[ok], cc[ok], ["age", "LX"], "R", rng)
        r["P2"] = cv_gain(Xo, yy[ok], cc[ok], ["R", "LX"], "age", rng)
        r["odds_per_dex"] = odds_per_dex(Xo, yy[ok], cc[ok], ["age", "LX", "R"], "R", rng)
        r["age_odds_per_dex"] = odds_per_dex(Xo, yy[ok], cc[ok], ["age", "LX", "R"], "age", rng, n_boot=500)
        r["reading"] = reading(r["odds_per_dex"], r["P1"])
        out[name] = r
        log(f"{name}: {r['n']} stars ({r['n_disk']} disks); rho(age, R) {r['rho_age_R']:+.2f}; P1 {r['P1']['delta']:+.2f} +- "
            f"{r['P1']['se']:.2f}, odds per dex of R {r['odds_per_dex'][0]:.2f} [{r['odds_per_dex'][1]:.2f}, {r['odds_per_dex'][2]:.2f}]; "
            f"P2 {r['P2']['delta']:+.2f} +- {r['P2']['se']:.2f}, age odds per dex {r['age_odds_per_dex'][0]:.2f} "
            f"[{r['age_odds_per_dex'][1]:.2f}, {r['age_odds_per_dex'][2]:.2f}] -> {r['reading']}")
    log(f"Spearman AgeJX vs B98 age: {out['rho_ageJX_B98']:+.2f} ({out['n_matched']} matched)")
    (DATA / "results_onc_core_dario.json").write_text(json.dumps(out, indent=1))
    log("wrote data/results_onc_core_dario.json")


if __name__ == "__main__":
    {"inputs": inputs, "power": power, "test": test, "dario": dario}[sys.argv[1]]()
