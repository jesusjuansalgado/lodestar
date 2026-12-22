"""
Value-added catalogue of the disk study: one table of stars and one of subgroups, for Sco-Cen, Orion and
Taurus, assembled from the products of the other disc scripts (nothing is refitted here).

    python scripts/disc_catalogue.py   -> data/catalogue_disc_stars.ecsv, data/catalogue_disc_subgroups.ecsv
                                          (column descriptions: docs/disc_catalogue.md)

Stars: every member with a density contrast (SigMA in Sco-Cen, Zari et al. 2018 pre-main-sequence stars in
Orion, Krolikowski et al. 2021 in Taurus), with the density contrast Lambda*, the absolute density of Gaia
members within the 8th neighbour, the disk flags, the unblended flag and the test-sample flag, and, where
computed, past densities, expected encounters and FUV fluxes.
Subgroups: the literature ages, our isochrone ages on every model set and colour, the HR-diagram ages
(Orion), the expansion ages, and the disk counts of the test samples.
"""
import json
import sys

import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree

from lodestar.paths import DATA, data

sys.path.insert(0, str(DATA.parent / "scripts"))
import disc_age_env  # noqa: E402
import disc_robustness  # noqa: E402
import scocen_discs  # noqa: E402

K_ABS = 8                                      # as scripts/disc_removal_limit.py
SETS = ("P", "B", "S0")                        # PARSEC v1.2S, BHAC15, SPOTS unspotted
DIAGRAMS = ("bp_rp", "g_rp", "joint", "hr")


def log(*a):
    print(*a, flush=True)


def clean(name):
    return str(name).replace("$\\lambda$", "lambda").replace("$\\sigma$", "sigma")


def ids(t, col="dr4_source_id"):
    return np.asarray(t[col]).astype(np.int64)


def lookup(keys, t, col, key="dr4_source_id", fill=np.nan, dtype=float):
    m = dict(zip(ids(t, key).tolist(), np.asarray(t[col]).tolist()))
    return np.array([m.get(int(k), fill) for k in keys], dtype=dtype)


def sig(x, n):
    """Round to n significant digits (NaN kept)."""
    x = np.asarray(x, float)
    out = x.copy()
    ok = np.isfinite(x) & (x != 0)
    e = np.floor(np.log10(np.abs(x[ok])))
    out[ok] = np.round(x[ok] / 10 ** e, n - 1) * 10 ** e
    return out


def abs_density(t):
    """Gaia members per pc^3 within the distance to the 8th nearest member (3D, DR4 parallaxes)."""
    XYZ = np.column_stack([np.asarray(t[c], float) for c in "XYZ"])
    ok = np.all(np.isfinite(XYZ), axis=1)
    n = np.full(len(t), np.nan)
    d, _ = cKDTree(XYZ[ok]).query(XYZ[ok], k=K_ABS + 1)
    n[ok] = (K_ABS - 1) / (4 / 3 * np.pi * d[:, K_ABS] ** 3)
    return n


def stars():
    out = []
    # ------------------------------------------------------------------ Sco-Cen
    env = Table.read(data("disc_env_scocen.ecsv"))
    k = ids(env)
    inp = Table.read(data("scocen_discs_inputs.ecsv"))
    test = set(ids(scocen_discs.load()).tolist())
    uni = Table.read(data("unified_inputs.ecsv"))
    us = uni[np.asarray(uni["set"]).astype(str) == "Upper Sco"]
    fuv = Table.read(data("fuv_upper_sco.ecsv"))
    t = Table()
    t["region"] = np.full(len(env), "Sco-Cen")
    t["dr4_source_id"] = k
    t["group"] = [clean(g) for g in np.asarray(env["group"]).astype(str)]
    t["X"], t["Y"], t["Z"] = [np.asarray(env[c], float) for c in "XYZ"]
    t["lam_star"] = np.asarray(env["lam4"], float)
    t["n_abs"] = abs_density(env)
    cl = set(ids(inp).tolist())
    t["classifiable"] = np.array([int(x) in cl for x in k])
    t["disk_w12"] = lookup(k, inp, "disc", fill=-1, dtype=int)
    t["unblended"] = lookup(k, inp, "isolated", fill=-1, dtype=int)
    t["in_test"] = np.array([int(x) in test for x in k])
    t["disk_census"] = lookup(k, us, "disc", fill=-1, dtype=int)            # Luhman & Esplin (2020), Upper Sco
    t["n_peak"] = 10 ** lookup(k, us, "n_peak")
    t["n_enc_100au"] = 10 ** lookup(k, us, "tau")
    t["g0_now"] = lookup(k, fuv, "g0_now")
    t["fuv_dose"] = lookup(k, fuv, "fuv_dose")
    t["g0_peak"] = lookup(k, fuv, "g0_peak")
    out.append(t)
    # ------------------------------------------------------------------ Orion
    env = Table.read(data("disc_env_orion.ecsv"))
    k = ids(env)
    W = disc_robustness.with_neighbours("orion")
    test = Table.read(data("disc_orion_test_stars.ecsv"))
    tb = Table.read(data("disc_orion_traceback.ecsv"))
    fo = Table.read(data("fuv_orion.ecsv"))
    fh = Table.read(data("inv_fuv_history_stars.ecsv"))
    km = uni[np.asarray(uni["set"]).astype(str) == "Orion-K"]
    t = Table()
    t["region"] = np.full(len(env), "Orion")
    t["dr4_source_id"] = k
    t["group"] = [clean(g) for g in np.asarray(env["group"]).astype(str)]
    t["subgroup_k18"] = lookup(k, km, "group", fill="", dtype=object).astype(str)
    t["X"], t["Y"], t["Z"] = [np.asarray(env[c], float) for c in "XYZ"]
    t["lam_star"] = np.asarray(env["lam4"], float)
    t["n_abs"] = abs_density(env)
    cl = set(ids(W).tolist())
    t["classifiable"] = np.array([int(x) in cl for x in k])
    t["disk_w12"] = lookup(k, W, "disc", fill=-1, dtype=int)
    nb = lookup(k, W, "n_nb", fill=-1, dtype=int)
    t["unblended"] = np.where(nb < 0, -1, (nb == 0).astype(int))
    tid = set(ids(test).tolist())
    t["in_test"] = np.array([int(x) in tid for x in k])
    t["n_now_ub"] = lookup(k, tb, "n_now")
    t["n_age_ub"] = lookup(k, tb, "n_age")
    t["n_peak_ub"] = lookup(k, tb, "n_peak")
    t["n_enc_100au"] = lookup(k, tb, "p_enc")
    t["g0_now"] = lookup(k, fo, "g0_3d")
    t["fuv_dose"] = 10 ** lookup(k, fh, "logE_fuv")
    t["g0_peak"] = 10 ** lookup(k, fh, "logpeak_fuv")
    out.append(t)
    # ------------------------------------------------------------------ Taurus
    ta = Table.read(data("taurus_inputs.ecsv"))
    ta = ta[np.asarray(ta["good"], bool)]
    k = ids(ta)
    t = Table()
    t["region"] = np.full(len(ta), "Taurus")
    t["dr4_source_id"] = k
    t["group"] = [g if inn else "" for g, inn in zip(np.asarray(ta["gmm"]).astype(str), np.asarray(ta["in_group"], bool))]
    t["X"], t["Y"], t["Z"] = [np.asarray(ta[c], float) for c in "XYZ"]
    t["lam_star"] = np.asarray(ta["lam"], float)
    t["n_abs"] = abs_density(ta)
    d = np.asarray(ta["disc"], int)
    t["classifiable"] = d >= 0
    t["disk_census"] = d                                                    # Esplin & Luhman (2019), any disk
    t["disk_class"] = np.asarray(ta["disk_class"]).astype(str)
    t["in_test"] = np.asarray(ta["in_group"], bool) & (d >= 0)
    out.append(t)
    # ------------------------------------------------------------------ merge
    cols = []
    for t in out:
        cols += [c for c in t.colnames if c not in cols]
    rows = []
    for t in out:
        for c in cols:
            if c not in t.colnames:
                kind = {"subgroup_k18": "", "disk_class": "", "group": ""}.get(c)
                if kind is not None:
                    t[c] = np.full(len(t), "", dtype=object).astype(str)
                elif c in ("disk_w12", "unblended", "disk_census"):
                    t[c] = np.full(len(t), -1, int)
                else:
                    t[c] = np.full(len(t), np.nan)
        rows.append(t[cols])
    from astropy.table import vstack
    S = vstack(rows)
    for c in S.colnames:
        if S[c].dtype.kind == "f":
            S[c] = sig(S[c], 5)
    return S


def subgroups(S):
    A = json.loads((DATA / "results_subgroup_ages.json").read_text())["ages"]
    E = json.loads((DATA / "results_subgroup_expansion.json").read_text())["subgroups"]
    inp = Table.read(data("scocen_discs_inputs.ecsv"))
    uni = Table.read(data("unified_inputs.ecsv"))
    ta = Table.read(data("taurus_inputs.ecsv"))
    lit = {}
    g = np.asarray(inp["group"]).astype(str)
    for name in np.unique(g):
        m = g == name
        lit[("scocen", name)] = {c.replace("log_age_", "lit_"): 6 + float(np.nanmedian(np.asarray(inp[c], float)[m]))
                                 for c in inp.colnames if c.startswith("log_age_")}          # log10(Myr) -> log10(yr)
    km = uni[np.asarray(uni["set"]).astype(str) == "Orion-K"]
    for name in np.unique(np.asarray(km["group"]).astype(str)):
        m = np.asarray(km["group"]).astype(str) == name
        lit[("orion_kounkel", name)] = {"lit_log_age": 6 + float(np.median(np.asarray(km["log_age_group"], float)[m]))}
    for name, age in disc_age_env.AGES.items():
        lit[("orion", name)] = {"lit_log_age": float(np.log10(age * 1e6))}
    gm, ag = np.asarray(ta["gmm"]).astype(str), np.asarray(ta["age_myr"], float)
    for name in np.unique(gm[np.asarray(ta["in_group"], bool)]):
        lit[("taurus", name)] = {"lit_log_age": float(np.log10(np.nanmedian(ag[gm == name]) * 1e6))}

    region_of = {"scocen": "Sco-Cen", "orion": "Orion", "orion_kounkel": "Orion", "taurus": "Taurus"}
    rows = []
    for key, v in A.items():
        reg, name = key.split("|", 1)
        if reg not in region_of or name in ("other", "field"):
            continue
        r = {"region": region_of[reg], "grouping": {"scocen": "SigMA", "orion": "LODESTAR", "orion_kounkel": "Kounkel2018",
                                                     "taurus": "Krolikowski2021"}[reg],
             "subgroup": clean(name), "n_fit": int(v.get("n_stars", 0))}
        r.update({"lit_log_age": np.nan, "lit_AgeB-BpRp": np.nan, "lit_AgeP-BpRp": np.nan, "lit_AgeB-GRp": np.nan,
                  "lit_AgeP-GRp": np.nan})
        r.update(lit.get((reg, name), {}))
        if reg == "scocen":
            r["lit_log_age"] = r["lit_AgeB-BpRp"]
        for s in SETS:
            for dg in DIAGRAMS:
                f = (v.get(s) or {}).get(dg) or {}
                r[f"{s}_{dg}"] = f.get("log_age", np.nan) if f and not f.get("at_grid_edge", False) else np.nan
                if dg in ("bp_rp", "g_rp"):
                    r[f"{s}_{dg}_lo"] = np.log10(f["lo_myr"] * 1e6) if f and f.get("lo_myr") else np.nan
                    r[f"{s}_{dg}_hi"] = np.log10(f["hi_myr"] * 1e6) if f and f.get("hi_myr") else np.nan
        e = E.get(key) or {}
        ex = bool(e.get("expanding", False))
        r["exp_age_myr"] = e.get("tau_myr", np.nan) if ex else np.nan
        r["exp_age_lo"], r["exp_age_hi"] = (e.get("tau_95") or [np.nan, np.nan])[:2] if ex else (np.nan, np.nan)
        r["expanding"] = ex
        # disk counts of the test sample and median Lambda*
        if reg == "scocen":
            m = (S["region"] == "Sco-Cen") & (S["group"] == name)
            w = m & S["in_test"]
            r["n_test"], r["n_disk"] = int(w.sum()), int(np.sum(S["disk_w12"][w] == 1))
        elif reg == "orion":
            m = (S["region"] == "Orion") & (S["group"] == clean(name))
            w = m & S["in_test"]
            r["n_test"], r["n_disk"] = int(w.sum()), int(np.sum(S["disk_w12"][w] == 1))
        elif reg == "orion_kounkel":
            m = (S["region"] == "Orion") & (S["subgroup_k18"] == name)
            w = m & S["in_test"]
            r["n_test"], r["n_disk"] = int(w.sum()), int(np.sum(S["disk_w12"][w] == 1))
        else:
            m = (S["region"] == "Taurus") & (S["group"] == name)
            w = m & S["in_test"]
            r["n_test"], r["n_disk"] = int(w.sum()), int(np.sum(S["disk_census"][w] == 1))
        r["lam_star_median"] = float(np.nanmedian(np.asarray(S["lam_star"][m], float))) if m.sum() else np.nan
        rows.append(r)
    T = Table(rows=rows, names=list(rows[0].keys()))
    for c in T.colnames:
        if T[c].dtype.kind == "f":
            T[c] = np.round(np.asarray(T[c], float), 3)
    T.sort(["region", "grouping", "subgroup"])
    return T


def main():
    S = stars()
    S.meta["description"] = "Stars of the disk study (Sco-Cen, Orion, Taurus); columns in docs/disc_catalogue.md"
    S.write(data("catalogue_disc_stars.ecsv"), format="ascii.ecsv", overwrite=True)
    T = subgroups(S)
    T.meta["description"] = "Subgroups of the disk study: ages on every scale and disk counts; docs/disc_catalogue.md"
    T.write(data("catalogue_disc_subgroups.ecsv"), format="ascii.ecsv", overwrite=True)
    for reg in ("Sco-Cen", "Orion", "Taurus"):
        m = S["region"] == reg
        log(f"{reg}: {m.sum()} stars, {int(np.sum(S['in_test'][m]))} in the test sample, "
            f"{int(np.sum((S['disk_w12'][m] == 1) | (S['disk_census'][m] == 1)))} with a disk flag")
    log(f"{len(T)} subgroups; wrote data/catalogue_disc_stars.ecsv and data/catalogue_disc_subgroups.ecsv")


if __name__ == "__main__":
    main()
