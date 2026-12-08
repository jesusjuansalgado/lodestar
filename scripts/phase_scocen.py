"""
Replication in Sco-Cen of the Orion coupling-disc association (phase_discs.py), with the analysis fixed
before the disc data are looked at.

Orion (exploratory): stars that move with their sky neighbours have more discs, 1.87 [1.48, 2.37] per sd of
the coupling contrast (within the own group, flow kept), within strata of group x colour x G.

Frame (all 9 111 Sco-Cen stars of the common DR3/DR4 sample, SigMA groups):
  positions   3D, heliocentric Galactic, from DR4 parallaxes (at ~140 pc distances are good to ~1 pc;
              Orion used sky positions because its distance errors are ~10 pc)
  velocities  3D, km/s: the observed tangential velocity (DR4 proper motion and parallax) plus a model
              radial velocity n_i . V_g, where V_g is the group's mean space velocity fitted by least
              squares to its members' tangential velocities and the radial velocities that SigMA estimated
              for them (Ratzenboeck et al. 2023), with 3-sigma clipping and a weak prior towards the Sco-Cen
              mean; individual radial velocities are not used, as in Orion. Sco-Cen spans tens
              of degrees, so one radial velocity per group (as in Orion) would leave perspective gradients.
              Stars more than 10 km/s from their group's median velocity are left out, as in Orion.
  coupling    phase_prototype.coupling, unchanged: pools of 200 and 800 within the own group, k = 8, 16, 32,
              Savage scores, exact null, Bonferroni and Benjamini-Hochberg at q = 0.01; contrast at the most
              significant scale; flow kept and flow removed
  calibration velocities shuffled within groups, and drawn from one Gaussian per group: detections
              should be near zero (checked before the disc test)

Disc test, fixed in advance:
  PRIMARY     Upper Sco, Luhman & Esplin (2020) disc classes (disc of any kind against class III), the
              disc study's Upper Sco sample and strata (SigMA group x colour, informative strata); logistic
              regression with stratum intercepts; odds of a disc per sd of coupling (flow kept). Prediction
              from Orion: odds ratio > 1. Replicated if the lower 95% limit is above 1.
  SECONDARY   (a) coupling with the flow removed; (b) coupling together with Lambda* (and Lambda* alone);
              (c) full discs only against class III; (d) Sco-Cen-wide WISE strong discs (W1-W2), isolated
              stars, strata group x colour x G, as in the disc study (blending inflates WISE discs in
              Sco-Cen, hence isolated stars); (e) leave one Upper Sco group out: log-likelihood gain of the
              coupling model on the held-out group
  Power       with ~840 stars and ~210 discs the standard error of the log odds per sd is about 0.08, so
              the Orion size (log 1.87 = 0.63) would be detected many times over, and an odds ratio of 1.2
              would reach about 2 sigma.

    python scripts/phase_scocen.py frame   -> data/phase_scocen_frame.ecsv, data/results_phase_scocen_frame.json
    python scripts/phase_scocen.py test    -> data/results_phase_scocen.json
"""
import json
import sys
import warnings

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table, join, unique

from lodestar.paths import DATA, data

import disc_checks as dc
import disc_density as dd
import disc_inv_environment as die
import disc_robustness as dr
import disc_validation as dv
import phase_discs as pd_
import phase_prototype as pp

warnings.filterwarnings("ignore")
V_CLIP = 10.0
FULL = {"full", "full?", "full or class I"}


def log(*a):
    print(*a, flush=True)


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c], float), np.nan) if c in t.colnames else np.full(len(t), np.nan)


def group_velocity(n, vt, rv, rv_ok, prior, lam=1.0, n_iter=5):
    """Least-squares mean space velocity of a group from tangential velocities and measured RVs."""
    keep = np.ones(len(n), bool)
    V = prior.copy()
    for _ in range(n_iter):
        P = np.eye(3)[None] - n[:, :, None] * n[:, None, :]
        A = P[keep].sum(0) + lam * np.eye(3)
        b = vt[keep].sum(0) + lam * prior
        kr = keep & rv_ok
        A += (n[kr, :, None] * n[kr, None, :]).sum(0)
        b += (rv[kr, None] * n[kr]).sum(0)
        V = np.linalg.solve(A, b)
        res = np.linalg.norm(vt - (P @ V), axis=1)
        s = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        keep = res < np.median(res) + 3 * max(s, 0.5)
    return V


def build_frame():
    env = Table.read(data("disc_env_scocen.ecsv"))["dr4_source_id", "X", "Y", "Z", "group", "lam4"]
    m4 = Table.read(data("scocen_dr4_match.ecsv"))["dr4_source_id", "dr3_source_id", "ra", "dec", "parallax", "pmra", "pmdec"]
    m4["dr4_source_id"] = np.ma.filled(np.ma.asarray(m4["dr4_source_id"]).astype(np.int64), -1)
    t = join(env, unique(m4[m4["dr4_source_id"] > 0], keys="dr4_source_id"), keys="dr4_source_id")
    sg = Table.read(data("scocen_sigma.ecsv"))
    sg = unique(Table({"dr3_source_id": np.asarray(sg["GaiaDR3"], np.int64), "rv_sigma": fl(sg, "RV")}), keys="dr3_source_id")
    t["dr3_source_id"] = np.ma.filled(np.ma.asarray(t["dr3_source_id"]).astype(np.int64), -1)
    t = join(t, sg, keys="dr3_source_id", join_type="left")
    c = SkyCoord(ra=fl(t, "ra") * u.deg, dec=fl(t, "dec") * u.deg, distance=(1000 / fl(t, "parallax")) * u.pc,
                 pm_ra_cosdec=fl(t, "pmra") * u.mas / u.yr, pm_dec=fl(t, "pmdec") * u.mas / u.yr,
                 radial_velocity=np.zeros(len(t)) * u.km / u.s, frame="icrs").galactic
    X = np.column_stack([c.cartesian.x.to(u.pc).value, c.cartesian.y.to(u.pc).value, c.cartesian.z.to(u.pc).value])
    vt = np.column_stack([c.velocity.d_x.to(u.km / u.s).value, c.velocity.d_y.to(u.km / u.s).value, c.velocity.d_z.to(u.km / u.s).value])
    n = X / np.linalg.norm(X, axis=1)[:, None]
    rv = fl(t, "rv_sigma")
    rv_ok = np.isfinite(rv) & (np.abs(rv - np.nanmedian(rv)) < 20)
    g = np.asarray(t["group"]).astype(str)
    allg = group_velocity(n, vt, rv, rv_ok, np.zeros(3), lam=1e-3)
    V3 = np.full((len(t), 3), np.nan)
    gv = {}
    for gg in np.unique(g):
        k = g == gg
        Vg = group_velocity(n[k], vt[k], rv[k], rv_ok[k], allg)
        V3[k] = vt[k] + (n[k] @ Vg)[:, None] * n[k]
        gv[gg] = dict(n=int(k.sum()), n_rv=int(rv_ok[k].sum()), V=[float(x) for x in Vg])
    ok = np.ones(len(t), bool)
    for gg in np.unique(g):
        k = g == gg
        ok[k] = np.linalg.norm(V3[k] - np.median(V3[k], 0), axis=1) < V_CLIP
    t["vx"], t["vy"], t["vz"] = V3[:, 0], V3[:, 1], V3[:, 2]
    t["px"], t["py"], t["pz"] = X[:, 0], X[:, 1], X[:, 2]
    return t[ok], gv, int((~ok).sum())


def frame():
    t, gv, n_clip = build_frame()
    g = np.asarray(t["grp_all"] if "grp_all" in t.colnames else t["group"]).astype(str)
    gid = np.unique(g, return_inverse=True)[1]
    P = np.column_stack([t["px"], t["py"], t["pz"]]).astype(float)
    V = np.column_stack([t["vx"], t["vy"], t["vz"]]).astype(float)
    out = {"n": len(t), "n_clipped": n_clip, "groups": gv}
    log(f"Sco-Cen frame: {len(t)} stars in {len(np.unique(g))} SigMA groups ({n_clip} beyond {V_CLIP} km/s left out)")
    for res, tag in ((False, ""), (True, "_res")):
        c, p, det = pp.coupling(P, V, residual=res, same=gid)
        t[f"lam_c_group{tag}"], t[f"p_c_group{tag}"], t[f"det_c_group{tag}"] = c, p, det
        out[f"detected{tag}"] = int(det.sum())
        log(f"   coupling (flow {'removed' if res else 'kept'}): {det.sum()} of {len(t)} detected ({100 * det.mean():.1f}%)")
    rng = np.random.default_rng(41)
    out["null"] = {}
    for label in ("shuffled within groups", "gaussian per group"):
        Vn = V.copy()
        for gg in np.unique(g):
            k = np.flatnonzero(g == gg)
            if label.startswith("shuffled"):
                Vn[k] = V[rng.permutation(k)]
            else:
                mu = np.median(V[k], 0)
                Vn[k] = mu + rng.standard_normal((len(k), 3)) * (1.4826 * np.median(np.abs(V[k] - mu), 0))
        out["null"][label] = {}
        for res in (False, True):
            _, _, d = pp.coupling(P, Vn, residual=res, same=gid)
            out["null"][label]["removed" if res else "kept"] = int(d.sum())
        log(f"   null, {label}: flow kept {out['null'][label]['kept']}, flow removed {out['null'][label]['removed']} of {len(t)}")
    keep = ["dr4_source_id", "group", "px", "py", "pz", "vx", "vy", "vz", "lam4"] + [c for c in t.colnames if c.startswith(("lam_c_", "p_c_", "det_c_"))]
    t[keep].write(data("phase_scocen_frame.ecsv"), format="ascii.ecsv", overwrite=True)
    (DATA / "results_phase_scocen_frame.json").write_text(json.dumps(out, indent=1))


def attach(s):
    f = Table.read(data("phase_scocen_frame.ecsv"))["dr4_source_id", "lam_c_group", "lam_c_group_res"]
    return join(s, f, keys="dr4_source_id", join_type="left")


def odds_block(name, s, lab, keep, y, cols):
    """Odds per sd for each column alone, and all together, within strata."""
    V = {c: fl(s, c) for c in cols}
    k = dc.df.informative(lab, y, keep & np.all(np.column_stack([np.isfinite(v) for v in V.values()]), axis=1))
    r = dict(n=int(k.sum()), n_disc=int(y[k].sum()))
    for c, v in V.items():
        r[f"{c}_alone"] = pd_.odds(y[k], [pd_.z(v, k)[k]], lab[k])[0]
    if len(cols) > 1:
        j = pd_.odds(y[k], [pd_.z(V[c], k)[k] for c in cols], lab[k])
        r["together"] = dict(zip(cols, j))
    f = lambda x: f"{x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]"
    log(f"   {name}: {r['n']} stars, {r['n_disc']} discs; " + "; ".join(f"{c} alone {f(r[f'{c}_alone'])}" for c in cols)
        + (("; together " + ", ".join(f"{c} {f(x)}" for c, x in r["together"].items())) if "together" in r else ""))
    return r, k


def logo(s, lab, keep, y, cols):
    g = np.array([L.split("|")[0] for L in lab])
    Vm = np.column_stack([fl(s, c) for c in cols])
    res = {}
    for G_ in np.unique(g[keep]):
        tr, te = keep & (g != G_), keep & (g == G_)
        ktr, kte = dc.df.informative(lab, y, tr & np.all(np.isfinite(Vm), 1)), dc.df.informative(lab, y, te & np.all(np.isfinite(Vm), 1))
        if kte.sum() < 10 or ktr.sum() < 30:
            continue
        mu, sd = Vm[ktr].mean(0), Vm[ktr].std(0)
        Z = (Vm - mu) / sd
        b, _, _ = die.fit(y[ktr], [Z[ktr, i] for i in range(Vm.shape[1])], lab[ktr])
        res[G_] = float(die.intercepts_ll(y[kte], Z[kte] @ b, lab[kte]) - die.intercepts_ll(y[kte], np.zeros(kte.sum()), lab[kte]))
    return dict(total=float(sum(res.values())), groups=res)


def test():
    out = {}
    log("== PRIMARY: Upper Sco, Luhman & Esplin discs (any kind vs class III), strata SigMA group x colour")
    s = attach(dd.sample())
    lab, keep = dd.strata(s)
    y = np.asarray(s["disc"], int)
    r, k = odds_block("coupling, flow kept", s, lab, keep, y, ["lam_c_group"])
    lo = r["lam_c_group_alone"][1]
    r["replicated"] = bool(lo > 1)
    out["primary"] = r
    log(f"   -> {'REPLICATED' if lo > 1 else 'NOT replicated'} (lower 95% limit {lo:.2f}; Orion 1.87 [1.48, 2.37])")
    log("\n== SECONDARY")
    out["a_flow_removed"], _ = odds_block("(a) coupling, flow removed", s, lab, keep, y, ["lam_c_group_res"])
    s["lam_x"] = fl(s, "lam4")
    out["b_with_lambda"], _ = odds_block("(b) coupling and Lambda*", s, lab, keep, y, ["lam_c_group", "lam_x"])
    dt = np.asarray(s["disc_type"]).astype(str)
    sf = s[np.isin(dt, list(FULL)) | np.isin(dt, list(dv.NODISC))]
    labf, keepf = dd.strata(sf)
    out["c_full_discs"], _ = odds_block("(c) full discs only", sf, labf, keepf, np.asarray(sf["disc"], int), ["lam_c_group"])
    w = dr.with_neighbours("scocen")
    w = attach(w[np.asarray(w["n_nb"]) == 0])
    labw, keepw = dd.strata(w, gbins=dd.GBINS)
    out["d_wise_isolated"], _ = odds_block("(d) Sco-Cen, WISE strong discs, isolated", w, labw, keepw, np.asarray(w["disc"], int), ["lam_c_group"])
    out["e_leave_one_group_out"] = logo(s, lab, keep, y, ["lam_c_group"])
    e = out["e_leave_one_group_out"]
    log(f"   (e) leave one Upper Sco group out, coupling: total {e['total']:+.2f} (" + ", ".join(f"{a} {b:+.2f}" for a, b in e["groups"].items()) + ")")
    (DATA / "results_phase_scocen.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"frame": frame, "test": test}[sys.argv[1] if len(sys.argv) > 1 else "frame"]()
