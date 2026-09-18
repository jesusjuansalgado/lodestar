"""
The corrected scale combination against the v0.1 default, on every number the
manuscript quotes that depends on the detection decision.

Both rules are applied to the SAME per-scale p-values -- one lodestar() call
per field or astrometric draw -- so any difference is the rule and nothing
else. Lambda*, k*, r* and every line-of-sight diagnostic are independent of
the rule and are not repeated here.

    python scripts/rule_comparison.py      # -> data/results_rules.json (~40 min)
"""
import json
import time
import warnings

import numpy as np
from astropy.table import Table
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import fisher_exact

import baselines as B
from compare_methods import bench3d, clusters2d, matched_gap, poisson2d
from paper_figures import name_orion
from run_3d_extended import deconvolved_depths, tangent_plane
from lodestar import decide, lodestar
from lodestar.carina import local_surface_density, nw_se_masks
from lodestar.paths import DATA, data

warnings.filterwarnings("ignore")
RULES = ("or", "bonferroni")
K = (4, 8, 16, 32)
OUT = {}


def log(*a):
    print(*a, flush=True)


def both(X, k_bg, qref=0.75, k=K):
    res = lodestar(X, k=k, k_bg=k_bg, q=0.01, qref=qref, combine="or")
    return {"or": res.any_detected,
            "bonferroni": decide(res.p, 0.01, "bonferroni")[0]}, res


def resample_both(sampler, k_bg, seed, n_draws=30):
    """lodestar_resampled's draws, with both decisions taken from each draw."""
    rng = np.random.default_rng(seed)
    det = {r: [] for r in RULES}
    for _ in range(n_draws):
        f, _ = both(sampler(rng), k_bg)
        for r in RULES:
            det[r].append(f[r])
    return {r: np.mean(det[r], axis=0) for r in RULES}


def pct(x):
    return float(100 * np.mean(x))


# ================================================================ 1. nulls
def nulls():
    log("\n1. POISSON NULLS -- fields with any discovery (nominal: 1%)")
    fields = {"2D n=2000": [], "2D n=8000": [], "2D n=32000": [], "3D n=13103": []}
    for n in (2000, 8000, 32000):
        fields[f"2D n={n}"] += [(poisson2d(n, np.random.default_rng(1000 + 10 * n + s)), 400)
                                for s in range(3)]                        # compare_methods
        fields[f"2D n={n}"] += [(np.random.default_rng(5000 + 97 * n + s).uniform(0, 100, (n, 2)), 400)
                                for s in range(20 if n < 32000 else 10)]  # scale_combination
    fields["3D n=13103"] = ([(np.random.default_rng(200 + s).uniform(0, 100, (13103, 3)), 4000)
                             for s in range(5)] +                         # Table 1 nulls
                            [(np.random.default_rng(5000 + 97 * 13103 + s).uniform(0, 100, (13103, 3)), 4000)
                             for s in range(5)])
    res = {}
    for tag, fl in fields.items():
        c = {r: [] for r in RULES}
        for X, kbg in fl:
            f, _ = both(X, kbg)
            for r in RULES:
                c[r].append(int(f[r].sum()))
        res[tag] = {r: dict(n_fields=len(fl), fields_any=int(np.sum(np.array(c[r]) > 0)),
                            mean=float(np.mean(c[r])), max=int(np.max(c[r]))) for r in RULES}
        log(f"  {tag:12s} " + "   ".join(
            f"{r}: {res[tag][r]['fields_any']}/{len(fl)} fields, max {res[tag][r]['max']}" for r in RULES))
    tot = {r: (sum(v[r]["fields_any"] for v in res.values()),
               sum(v[r]["n_fields"] for v in res.values())) for r in RULES}
    res["total"] = {r: dict(fields_any=tot[r][0], n_fields=tot[r][1]) for r in RULES}
    log("  TOTAL        " + "   ".join(f"{r}: {tot[r][0]}/{tot[r][1]}" for r in RULES))
    OUT["nulls"] = res


# ================================================================ 2. calibration section
def calibration():
    log("\n2. CALIBRATION FIELDS (the validate.py / Fig. 1 sequence, seed 7)")
    rng = np.random.default_rng(7)
    X1 = rng.uniform(0, 100, (8000, 2))
    X2 = np.column_stack([100 * np.sqrt(rng.uniform(0, 1, 8000)), rng.uniform(0, 100, 8000)])
    rng.normal(50, 2.0, (300, 2)); rng.uniform(0, 100, (1500, 2))          # the FOV test
    cen = rng.uniform(15, 85, (6, 2))
    X4 = np.vstack([rng.normal(c, 1.5, (120, 2)) for c in cen] + [rng.uniform(0, 100, (6000, 2))])
    t4 = np.r_[np.ones(720, bool), np.zeros(6000, bool)]
    f1, _ = both(X1, 400); f2, _ = both(X2, 400); f4, _ = both(X4, 400)
    OUT["calibration"] = {r: dict(poisson_discoveries=int(f1[r].sum()), ramp_pct=pct(f2[r]),
                                  **{f"six_{k}": v for k, v in B.score(f4[r], t4).items()})
                          for r in RULES}
    for r in RULES:
        v = OUT["calibration"][r]
        log(f"  {r:10s} Poisson n=8000: {v['poisson_discoveries']} discoveries   ramp: {v['ramp_pct']:.2f}%"
            f"   six clusters: {100*v['six_completeness']:.1f}% / {100*v['six_purity']:.1f}%")


# ================================================================ 3. Table 1
CFGS = [("qref=0.75, k<=32", 0.75, (4, 8, 16, 32)),
        ("qref=0.75, k<=48", 0.75, (4, 8, 16, 32, 48)),
        ("qref=0.75, k<=64", 0.75, (4, 8, 16, 32, 64)),
        ("qref=0.60, k<=64", 0.60, (4, 8, 16, 32, 64)),
        ("qref=0.50, k<=32", 0.50, (4, 8, 16, 32)),
        ("qref=0.50, k<=128", 0.50, (4, 8, 16, 32, 64, 128))]


def table1():
    log("\n3. TABLE 1 -- configuration selection, both rules")
    nullX = [np.random.default_rng(200 + s).uniform(0, 100, (13103, 3)) for s in range(5)]
    bench = [bench3d(s) for s in range(300, 304)]
    res = {}
    for name, qr, lad in CFGS:
        t0 = time.time()
        fd = {r: [] for r in RULES}
        sc = {r: {"c": [], "p": [], "rc": []} for r in RULES}
        for X in nullX:
            f, _ = both(X, 4000, qref=qr, k=lad)
            for r in RULES:
                fd[r].append(int(f[r].sum()))
        for X, truth, rich in bench:
            f, _ = both(X, 4000, qref=qr, k=lad)
            for r in RULES:
                s_ = B.score(f[r], truth)
                sc[r]["c"].append(s_["completeness"]); sc[r]["p"].append(s_["purity"])
                sc[r]["rc"].append((f[r] & rich).sum() / rich.sum())
        res[name] = {}
        for r in RULES:
            c, p = np.mean(sc[r]["c"]), np.mean(sc[r]["p"])
            res[name][r] = dict(fd_mean=float(np.mean(fd[r])), fd_max=int(np.max(fd[r])),
                                completeness=float(c), purity=float(p),
                                f1=float(2 * c * p / (c + p)), rich=float(np.mean(sc[r]["rc"])))
        log(f"  {name:18s} " + "  |  ".join(
            f"{r}: FD {res[name][r]['fd_mean']:.1f}/{res[name][r]['fd_max']}"
            f"  c {100*res[name][r]['completeness']:.1f}  p {100*res[name][r]['purity']:.1f}"
            f"  F1 {100*res[name][r]['f1']:.1f}" for r in RULES) + f"   ({time.time()-t0:.0f} s)")
    OUT["table1"] = res


# ================================================================ 4. Carina
def carina():
    log("\n4. CARINA")
    t = Table.read(data("kuhn_carina_Ipos.ecsv"))
    xy = np.column_stack([t["x_pc"], t["y_pc"]]).astype(float)
    nw, se = nw_se_masks(np.asarray(t["RAJ2000"], float), np.asarray(t["DEJ2000"], float))
    dens = local_surface_density(xy, k=10)
    lab = np.array([str(x).strip() for x in t["m_MSFR"]])
    ob = np.asarray(t["OB"], int) == 1
    f, _ = both(xy, 800)
    res = {}
    for r in RULES:
        v = f[r]
        g = matched_gap(v, nw, se, dens)
        odds, p = fisher_exact([[v[ob].sum(), (~v[ob]).sum()], [v[~ob].sum(), (~v[~ob]).sum()]])
        res[r] = dict(all=pct(v), **g,
                      subclusters={s: pct(v[lab == s]) for s in "PSRF"},
                      ob=pct(v[ob]), non_ob=pct(v[~ob]), odds=float(odds), fisher_p=float(p),
                      ob_nw=pct(v[nw & ob]), non_ob_nw=pct(v[nw & ~ob]),
                      ob_se=pct(v[se & ob]), non_ob_se=pct(v[se & ~ob]))
        log(f"  {r:10s} all {res[r]['all']:.1f}%  NW {g['nw']:.1f}  SE {g['se']:.1f}  raw {g['raw']:+.1f}"
            f" -> matched {g['matched']:+.1f}   P {res[r]['subclusters']['P']:.1f}  S {res[r]['subclusters']['S']:.1f}"
            f"  R {res[r]['subclusters']['R']:.1f}  F {res[r]['subclusters']['F']:.1f}   OB {res[r]['ob']:.1f} vs"
            f" {res[r]['non_ob']:.1f} (OR {odds:.2f}, p {p:.1e})")
    OUT["carina"] = res


# ================================================================ 5. Sco-Cen
def scocen():
    log("\n5. SCO-CEN")
    s = Table.read(data("scocen_sigma.ecsv"))
    cl = Table.read(data("scocen_clusters.ecsv"))
    XYZ = np.column_stack([s["X"], s["Y"], s["Z"]]).astype(float)
    dist = np.asarray(s["Dist"], float)
    elo, ehi = np.asarray(s["e_Dist"], float), np.asarray(s["E_Dist"], float)
    lab = np.asarray(s["SigMA"], int)
    name = {int(a): f"{str(b).strip()}/{str(c).strip()}" for a, b, c in
            zip(cl["SigMA"], cl["Region"], cl["Group"])}
    f3, _ = both(XYZ, 4000)
    f2, _ = both(tangent_plane(XYZ), 4000)
    unit = XYZ / np.linalg.norm(XYZ, axis=1)[:, None]

    def sampler(rng):
        z = rng.normal(size=len(dist))
        return unit * np.clip(dist + np.where(z < 0, elo, ehi) * z, 1.0, None)[:, None]
    log("  resampling 30 draws...")
    stab = resample_both(sampler, 4000, seed=2)
    res = {}
    named = ["US/rho Oph/L1688", "LCC/Acrux", "US/delta Sco", "CrA/CrA-North", "US/beta Sco",
             "US/Antares", "LCC/sigma Cen", "US/Scorpio-Body"]
    for r in RULES:
        d3, d2 = f3[r], f2[r]
        rates = {name[c]: pct(d3[lab == c]) for c in sorted(set(lab))}
        res[r] = dict(detected=pct(d3), groups_over_50=int(sum(v > 50 for v in rates.values())),
                      n_groups=len(rates), named={n: rates[n] for n in named},
                      n3d=int(d3.sum()), n2d=int(d2.sum()), both=int((d3 & d2).sum()),
                      only3d=int((d3 & ~d2).sum()), only2d=int((d2 & ~d3).sum()),
                      agreement=pct(d3 == d2),
                      stab_gt09=float(100 * (stab[r][d3] > 0.9).mean()),
                      stab_lt05=int(((stab[r] < 0.5) & d3).sum()))
        v = res[r]
        log(f"  {r:10s} detected {v['detected']:.1f}%  groups>50% {v['groups_over_50']}/{v['n_groups']}"
            f"  3D {v['n3d']} 2D {v['n2d']} (3D-only {v['only3d']}, 2D-only {v['only2d']}, agree {v['agreement']:.1f}%)"
            f"  stable>0.9 {v['stab_gt09']:.1f}%")
        log("             " + "  ".join(f"{n.split('/')[-1]} {x:.1f}" for n, x in v["named"].items()))
    OUT["scocen"] = res


# ================================================================ 6. Orion
def orion():
    log("\n6. ORION")
    t = Table.read(data("orion_dr3_match.ecsv"))
    plx = np.asarray(t["parallax"], float); eplx = np.asarray(t["parallax_error"], float)
    ruwe = np.asarray(t["ruwe"], float)
    l = np.radians(np.asarray(t["l"], float)); b = np.radians(np.asarray(t["b"], float))
    ok = np.isfinite(plx) & (plx > 1.8) & (plx < 4.0) & (ruwe < 1.4) & (plx / eplx > 20)
    l, b, plx, eplx = l[ok], b[ok], plx[ok], eplx[ok]
    d = 1000.0 / plx
    XYZ = np.column_stack([d * np.cos(b) * np.cos(l), d * np.cos(b) * np.sin(l), d * np.sin(b)])
    sig_d = d ** 2 * eplx / 1000.0
    f3, res3 = both(XYZ, 2500)
    f2, _ = both(tangent_plane(XYZ), 2500)
    unit = XYZ / d[:, None]

    def sampler(rng):
        p = plx + rng.normal(0, eplx, len(plx))
        return unit * (1000.0 / np.clip(p, 0.5, None))[:, None]
    log("  resampling 30 draws...")
    stab = resample_both(sampler, 2500, seed=4)
    res = {}
    for r in RULES:
        d3, d2 = f3[r], f2[r]
        sel = np.flatnonzero(d3 & (stab[r] > 0.5))
        P = XYZ[sel]
        pairs = cKDTree(P).query_pairs(4.0, output_type="ndarray")
        _, cc = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                                                shape=(len(P),) * 2), directed=False)
        groups = np.full(len(XYZ), "field", dtype=object); groups[sel] = [f"g{c:02d}" for c in cc]
        dep = deconvolved_depths(XYZ, sig_d, np.array([str(g) for g in groups]), res3.Lambda_star)
        named = {name_orion(x["l"], x["b"]) or x["group"]: dict(n=x["n"], obs=x["depth_obs"],
                 sigma_d=x["sigma_d"], intrinsic=x["depth_int"]) for x in dep}
        res[r] = dict(detected=pct(d3), n3d=int(d3.sum()), n2d=int(d2.sum()),
                      both=int((d3 & d2).sum()), only3d=int((d3 & ~d2).sum()),
                      only2d=int((d2 & ~d3).sum()), agreement=pct(d3 == d2),
                      robust=int((d3 & (stab[r] >= 0.9)).sum()),
                      marginal=int((d3 & (stab[r] >= 0.5) & (stab[r] < 0.9)).sum()),
                      unstable=int((d3 & (stab[r] < 0.5)).sum()), groups=named)
        v = res[r]
        log(f"  {r:10s} detected {v['detected']:.1f}%  3D {v['n3d']} 2D {v['n2d']} (3D-only {v['only3d']},"
            f" 2D-only {v['only2d']}, agree {v['agreement']:.1f}%)  robust/marginal/unstable"
            f" {v['robust']}/{v['marginal']}/{v['unstable']}")
        log("             " + "  ".join(f"{k}: n={g['n']} {g['obs']:.1f}->{g['intrinsic']:.1f} pc"
                                         for k, g in named.items()))
    OUT["orion"] = res


def main():
    t0 = time.time()
    for stage in (nulls, calibration, carina, scocen, orion, table1):
        stage()
        (DATA / "results_rules.json").write_text(json.dumps(OUT, indent=2))
    log(f"\nwrote data/results_rules.json   ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
