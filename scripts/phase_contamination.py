"""
Is the coupling-disc association contamination? A test with radial velocities.

Hypothesis: stars that do not move with their sky neighbours (low coupling, phase_prototype.py) are more
often interlopers from other, older populations seen in projection, and interlopers have fewer discs.

Radial velocities are an independent check. Neither the Orion sample (Zari et al. 2018: astrometry and
photometry), nor the groups (LODESTAR detections in 3D position), nor the coupling test (tangential
velocities computed with one radial velocity per group) uses the radial velocities of individual stars.

Marker: RV discordance. For each star with a precise RV (APOGEE or LAMOST MRS, error < 1.5 km/s, as in
G4), z = (rv - m) / sqrt(s^2 + e^2), where m and s are the median and 1.4826 x MAD of the RVs of its
N_NB = 20 nearest same-group sky neighbours with precise RVs; discordant if |z| > Z_CUT = 3.
Secondary marker: parallax discordance, the same with DR4 parallaxes against the 20 nearest same-group
neighbours. It is weaker by construction, because the groups were built from 3D positions.

Predictions of the contamination hypothesis, fixed before looking at the results:
  T1  marker       lower coupling goes with more discordance (members of the named groups: odds of being
                   discordant per sd of coupling, group strata; discordant fraction by coupling third)
  T2  mediation    adding discordance to the disc model (test stars, strata as in the disc study) weakens
                   the coupling odds ratio, and discordant stars have fewer discs
  T3  restriction  among concordant stars the coupling-disc association weakens
  T4  bound        if interlopers had no discs (the case most favourable to the hypothesis), the disc gap
                   between the lowest and highest coupling thirds (Mantel-Haenszel risk ratio RR, test
                   stars, within strata) needs a contamination gap of at least 1 - RR (1 - upper 95% limit,
                   conservatively). An interloper is flagged with efficiency eff, measured by placing the RV
                   (or parallax) of every star of the other groups and the field in each member's
                   neighbourhood; members are flagged at a rate no higher than the high-coupling third's
                   discordant fraction D_hi. The observed gap D_lo - D_hi (named-group members) then allows a
                   contamination gap of at most (D_lo - D_hi + 2 se) / (eff - D_hi).
Sensitivity: without RV variables (APOGEE visit scatter s_HRV > 1.5 km/s) and astrometric binary
candidates (RUWE > 1.2); with Z_CUT = 2.5.
Coupling: within the own group, with the flow kept (lam_c_group: the version that predicts discs) and with
the flow removed (lam_c_group_res).

    python scripts/phase_contamination.py   -> data/results_phase_contamination.json
"""
import json
import warnings

import numpy as np
from astropy.table import Table, join, unique
from scipy.spatial import cKDTree

from lodestar.paths import DATA, data

import disc_checks as dc
import disc_density as dd
import disc_inv_environment as die
import disc_spectra as dsp
import phase_discs as pd_

warnings.filterwarnings("ignore")
NAMED = dc.NAMED
N_NB = 20
Z_CUT = 3.0
COUPLING = {"flow kept": "lam_c_group", "flow removed": "lam_c_group_res"}


def log(*a):
    print(*a, flush=True)


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c], float), np.nan)


def members():
    """Every star of the phase-space frame with its coupling, precise RV, parallax, RUWE and RV-variability flag."""
    ph = Table.read(data("phase_prototype_orion.ecsv"))
    m = Table.read(data("orion_dr4_match.ecsv"))["dr4_source_id", "dr3_source_id", "bp_rp", "parallax", "parallax_error", "ruwe"]
    m["dr4_source_id"] = np.ma.filled(np.ma.asarray(m["dr4_source_id"]).astype(np.int64), -1)
    m = unique(m[m["dr4_source_id"] > 0], keys="dr4_source_id")
    t = join(ph, m, keys="dr4_source_id", join_type="left")
    t["dr3_source_id"] = np.ma.filled(np.ma.asarray(t["dr3_source_id"]).astype(np.int64), -1)
    t, _ = dc.quiet(dsp.attach, t)
    ap = dsp.survey("apogee_dr17")
    ap = unique(Table({"dr3_source_id": ap["dr3_source_id"], "s_HRV": fl(ap, "s_HRV")}), keys="dr3_source_id")
    t = join(t, ap, keys="dr3_source_id", join_type="left")
    rv, e, src = fl(t, "rv_comb"), fl(t, "rv_comb_err"), np.asarray(t["rv_src"]).astype(str)
    t["rv_ok"] = np.isfinite(rv) & (e < 1.5) & np.isin(src, ["APOGEE", "LAMOST MRS"])
    t["rv_variable"] = (src == "APOGEE") & (fl(t, "s_HRV") > 1.5)
    t["binary_cand"] = t["rv_variable"] | (fl(t, "ruwe") > 1.2)
    assert len(t) == len(ph) and len(np.unique(np.asarray(t["dr4_source_id"]))) == len(ph)
    return t


def discordance(P, x, e, grp, eligible, zcut):
    """z of each eligible star against its N_NB nearest eligible same-group sky neighbours, and the
    efficiency with which each star's reference would flag the values of all eligible stars of other groups."""
    n = len(x)
    z, eff = np.full(n, np.nan), np.full(n, np.nan)
    for gg in np.unique(grp):
        k = np.flatnonzero(eligible & (grp == gg))
        if len(k) <= N_NB:
            continue
        _, nn = cKDTree(P[k]).query(P[k], k=N_NB + 1)
        tmpl = np.flatnonzero(eligible & (grp != gg))
        for a, i in enumerate(k):
            nb = k[nn[a][nn[a] != a][:N_NB]]
            m = np.median(x[nb])
            s = 1.4826 * np.median(np.abs(x[nb] - m))
            z[i] = (x[i] - m) / np.sqrt(s ** 2 + e[i] ** 2)
            eff[i] = np.mean(np.abs(x[tmpl] - m) / np.sqrt(s ** 2 + e[tmpl] ** 2) > zcut)
    return z, eff


def cuts(t):
    """Coupling tertile cut points within each named group, from all its members."""
    g = np.asarray(t["grp_all"]).astype(str)
    return {name: {gg: np.nanpercentile(fl(t, col)[g == gg], [100 / 3, 200 / 3]) for gg in NAMED} for name, col in COUPLING.items()}


def thirds(c, grp, cut):
    """Coupling third (0 low, 1 middle, 2 high) with the members' cut points of each named group."""
    out = np.full(len(c), -1)
    for gg, q in cut.items():
        k = (grp == gg) & np.isfinite(c)
        out[k] = np.digitize(c[k], q)
    return out


def mh_rr(y, expo, lab):
    """Mantel-Haenszel risk ratio of exposed (expo True) against unexposed within strata, with the
    Greenland-Robins 95% interval."""
    num = den = var = 0.0
    for L in np.unique(lab):
        m = lab == L
        a, n1 = y[m & expo].sum(), (m & expo).sum()
        c, n0 = y[m & ~expo].sum(), (m & ~expo).sum()
        N = n1 + n0
        if n1 == 0 or n0 == 0:
            continue
        num += a * n0 / N
        den += c * n1 / N
        var += (n1 * n0 * (a + c) - a * c * N) / N ** 2
    if num == 0 or den == 0:
        return [np.nan, np.nan, np.nan]
    rr, se = num / den, np.sqrt(var / (num * den))
    return [float(rr), float(rr * np.exp(-1.96 * se)), float(rr * np.exp(1.96 * se))]


def marker_tests(t, zname, gather, cut):
    """T1 on the named-group members with the marker."""
    g = np.asarray(t["grp_all"]).astype(str)
    named = np.isin(g, NAMED)
    disc_ = np.abs(np.asarray(t[zname], float)) > gather["zcut"]
    has = named & np.isfinite(np.asarray(t[zname], float))
    out = {"n": int(has.sum()), "n_discordant": int(disc_[has].sum()), "efficiency": float(np.nanmean(np.asarray(t[f"{zname}_eff"], float)[has]))}
    for lab, col in COUPLING.items():
        c = fl(t, col)
        k = has & np.isfinite(c)
        zc = np.full(len(c), np.nan)
        for gg in NAMED:
            kg = k & (g == gg)
            zc[kg] = (c[kg] - c[kg].mean()) / c[kg].std()
        b, e, _ = die.fit(disc_[k].astype(int), [zc[k]], g[k])
        th = thirds(c, g, cut[lab])
        rates = []
        for j in range(3):
            s = k & (th == j)
            rates.append([int(disc_[s].sum()), int(s.sum())])
        dlo, nlo = rates[0][0] / max(rates[0][1], 1), rates[0][1]
        dhi, nhi = rates[2][0] / max(rates[2][1], 1), rates[2][1]
        se = np.sqrt(dlo * (1 - dlo) / max(nlo, 1) + dhi * (1 - dhi) / max(nhi, 1))
        out[lab] = dict(odds_discordant_per_sd=[float(np.exp(b[0])), float(np.exp(b[0] - 1.96 * e[0])), float(np.exp(b[0] + 1.96 * e[0]))],
                        discordant_by_third=rates, gap=float(dlo - dhi), gap_se=float(se))
    return out


def fin(r):
    """Odds triple with a degenerate interval (no discs among the discordant stars) set to None."""
    return [float(x) if np.isfinite(x) and 1e-6 < x < 1e6 else None for x in r]


def disc_tests(o, zname, zcut, lab, y, base, cut, eff):
    """T2 and T3 on the test stars with the marker. T3 also compares the low/high-third risk ratio among
    concordant stars with the one expected if the whole gap came from disc-less interlopers of which a
    fraction eff is flagged: c_lo = 1 - RR_all, c_lo' = c_lo (1 - eff) / (1 - c_lo eff), RR' = 1 - c_lo'."""
    g = np.asarray(o["group"]).astype(str)
    zz = np.asarray(o[zname], float)
    has = base & np.isfinite(zz)
    dsc = (np.abs(zz) > zcut).astype(float)
    out = {}
    for name, col in COUPLING.items():
        c = fl(o, col)
        k = dc.df.informative(lab, y, has & np.isfinite(c))
        kc = dc.df.informative(lab, y, has & np.isfinite(c) & (dsc == 0))
        r = dict(n=int(k.sum()), n_disc=int(y[k].sum()), n_discordant=int(dsc[k].sum()),
                 discs_discordant=[int(y[k & (dsc == 1)].sum()), int((k & (dsc == 1)).sum())],
                 discs_concordant=[int(y[k & (dsc == 0)].sum()), int((k & (dsc == 0)).sum())])
        if k.sum() > 30 and y[k].sum() >= 5:
            r["coupling_alone"] = pd_.odds(y[k], [pd_.z(c, k)[k]], lab[k])[0]
            if dsc[k].sum() >= 3:
                j = pd_.odds(y[k], [pd_.z(c, k)[k], dsc[k]], lab[k])
                r["with_discordance"] = dict(coupling=j[0], discordant=fin(j[1]))
        if kc.sum() > 30 and y[kc].sum() >= 5:
            r["concordant_only"] = dict(n=int(kc.sum()), n_disc=int(y[kc].sum()), coupling=pd_.odds(y[kc], [pd_.z(c, kc)[kc]], lab[kc])[0])
        th = thirds(c, g, cut[name])
        ka, kb = k & np.isin(th, [0, 2]), kc & np.isin(th, [0, 2])
        rr_all, rr_conc = mh_rr(y[ka], th[ka] == 0, lab[ka]), mh_rr(y[kb], th[kb] == 0, lab[kb])
        c_lo = 1 - rr_all[0]
        c_lo2 = c_lo * (1 - eff) / (1 - c_lo * eff) if np.isfinite(c_lo) and c_lo > 0 else 0.0
        r["thirds_rr"] = dict(all=rr_all, concordant=rr_conc, expected_concordant_if_contamination=float(1 - c_lo2))
        out[name] = r
    return out


def bound(o, lab, y, base, tr, label, cut):
    """T4: required against allowed contamination gap between the lowest and highest coupling thirds."""
    out = {}
    g = np.asarray(o["group"]).astype(str)
    for name, col in COUPLING.items():
        c = fl(o, col)
        th = thirds(c, g, cut[name])
        k = base & np.isfinite(c) & np.isin(th, [0, 2])
        rr = mh_rr(y[k], th[k] == 0, lab[k])
        need = 1 - rr[2]
        m = tr[name]
        eff = tr["efficiency"]
        dhi = m["discordant_by_third"][2][0] / max(m["discordant_by_third"][2][1], 1)
        allow = (m["gap"] + 2 * m["gap_se"]) / (eff - dhi) if eff > dhi else np.inf
        implied = m["gap"] / (eff - dhi) if eff > dhi else np.nan
        out[name] = dict(rr_low_vs_high=rr, required_gap=float(1 - rr[0]), required_gap_min=float(need), efficiency=eff, d_hi=float(dhi),
                         implied_gap=float(implied), allowed_gap_max=float(allow), excluded=bool(allow < need))
        log(f"   T4 {label}, {name}: discs low/high third RR {rr[0]:.2f} [{rr[1]:.2f}, {rr[2]:.2f}] -> needs a contamination gap of {1 - rr[0]:.2f} "
            f"(>= {need:.2f}); flagging efficiency {eff:.2f}, D_hi {dhi:.3f}, observed gap {m['gap']:+.3f} +- {m['gap_se']:.3f} -> implies {implied:.2f}, "
            f"allows <= {allow:.2f}: {'contamination of this kind cannot explain it' if allow < need else 'not excluded'}")
    return out


def run(t, o, lab, y, base, zcut, clean, tag):
    elig_rv = np.asarray(t["rv_ok"], bool) & (~np.asarray(t["binary_cand"], bool) if clean else True)
    elig_px = np.isfinite(fl(t, "parallax")) & (~np.asarray(t["binary_cand"], bool) if clean else True)
    P = np.column_stack([fl(t, "px"), fl(t, "py")])
    g = np.asarray(t["grp_all"]).astype(str)
    t["z_rv"], t["z_rv_eff"] = discordance(P, fl(t, "rv_comb"), fl(t, "rv_comb_err"), g, elig_rv, zcut)
    t["z_plx"], t["z_plx_eff"] = discordance(P, fl(t, "parallax"), fl(t, "parallax_error"), g, elig_px, zcut)
    oo = o.copy()
    pos = {int(s): i for i, s in enumerate(np.asarray(t["dr4_source_id"], np.int64))}
    ix = np.array([pos.get(int(s), -1) for s in np.asarray(o["dr4_source_id"], np.int64)])
    for c_ in ("z_rv", "z_plx"):
        v = np.asarray(t[c_], float)
        oo[c_] = np.where(ix >= 0, v[np.maximum(ix, 0)], np.nan)
    cut = cuts(t)
    res = {}
    for zname, label in (("z_rv", "radial velocity"), ("z_plx", "parallax")):
        tr = marker_tests(t, zname, dict(zcut=zcut), cut)
        dt_ = disc_tests(oo, zname, zcut, lab, y, base, cut, tr["efficiency"])
        log(f"\n== {tag}: {label} discordance (|z| > {zcut})")
        log(f"   T1 members of the named groups with the marker: {tr['n']}, discordant {tr['n_discordant']}; injected interlopers flagged {100 * tr['efficiency']:.0f}%")
        for name in COUPLING:
            r = tr[name]
            fr = ", ".join(f"{a}/{b}" for a, b in r["discordant_by_third"])
            log(f"   T1 {name}: odds of discordance per sd of coupling {r['odds_discordant_per_sd'][0]:.2f} [{r['odds_discordant_per_sd'][1]:.2f}, "
                f"{r['odds_discordant_per_sd'][2]:.2f}] (contamination predicts < 1); discordant by coupling third low/mid/high: {fr}")
        for name in COUPLING:
            r = dt_[name]
            s = f"   T2/T3 {name}: test stars {r['n']} ({r['n_disc']} discs), discordant {r['n_discordant']} (discs {r['discs_discordant'][0]}/{r['discs_discordant'][1]}, concordant {r['discs_concordant'][0]}/{r['discs_concordant'][1]})"
            if "coupling_alone" in r:
                a = r["coupling_alone"]
                s += f"; coupling alone {a[0]:.2f} [{a[1]:.2f}, {a[2]:.2f}]"
            if "with_discordance" in r:
                w = r["with_discordance"]
                dd_ = w["discordant"]
                s += f"; with discordance: coupling {w['coupling'][0]:.2f} [{w['coupling'][1]:.2f}, {w['coupling'][2]:.2f}], discordant " + (
                    f"{dd_[0]:.2f} [{dd_[1]:.2f}, {dd_[2]:.2f}]" if None not in dd_ else "not estimable")
            if "concordant_only" in r:
                cc = r["concordant_only"]
                s += f"; concordant only ({cc['n']}, {cc['n_disc']} discs): coupling {cc['coupling'][0]:.2f} [{cc['coupling'][1]:.2f}, {cc['coupling'][2]:.2f}]"
            log(s)
            q = r["thirds_rr"]
            log(f"      low/high coupling third, risk ratio of discs: all {q['all'][0]:.2f} [{q['all'][1]:.2f}, {q['all'][2]:.2f}], concordant "
                f"{q['concordant'][0]:.2f} [{q['concordant'][1]:.2f}, {q['concordant'][2]:.2f}]; expected among concordant if the gap were "
                f"contamination: {q['expected_concordant_if_contamination']:.2f}")
        bd = bound(oo, lab, y, base, tr, label, cut)
        res[label] = dict(T1=tr, T2_T3=dt_, T4=bd)
    return res


def main():
    t = members()
    o = dc.sample()
    g = np.asarray(o["group"]).astype(str)
    o = o[np.isin(g, NAMED) & (np.asarray(o["disc12"], int) >= 0)]
    ph = Table.read(data("phase_prototype_orion.ecsv"))["dr4_source_id", "lam_c_group", "lam_c_group_res"]
    o = join(o, ph, keys="dr4_source_id", join_type="left")
    lab, keep = dc.quiet(dd.strata, o, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    y = np.asarray(o["disc"], int)
    base = keep & np.isfinite(fl(o, "lam_c_group")) & np.isfinite(fl(o, "lam_c_group_res"))
    gt = np.asarray(t["grp_all"]).astype(str)
    out = {"config": dict(N_NB=N_NB, Z_CUT=Z_CUT, rv="APOGEE or LAMOST MRS, error < 1.5 km/s"),
           "n_members_named": int(np.isin(gt, NAMED).sum()),
           "n_members_named_rv": int((np.isin(gt, NAMED) & np.asarray(t["rv_ok"], bool)).sum()),
           "n_test": int(dc.df.informative(lab, y, base).sum())}
    log(f"{out['n_members_named']} members of the named groups, {out['n_members_named_rv']} with a precise RV; {out['n_test']} test stars")
    out["main"] = run(t, o, lab, y, base, Z_CUT, False, "main")
    out["no_binary_candidates"] = run(t, o, lab, y, base, Z_CUT, True, "without RV variables and RUWE > 1.2")
    out["z_cut_2.5"] = run(t, o, lab, y, base, 2.5, False, "|z| > 2.5")
    (DATA / "results_phase_contamination.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
