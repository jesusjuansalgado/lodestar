"""
Outer versus inner discs: do stars that do not move with their sky neighbours lose their discs from the
outside in (close encounters, external truncation) or from the inside out (internal clearing as discs age)?

Outside-in truncation removes the cold outer disc first and leaves the inner disc: weaker 24-micron and
millimetre emission relative to the near-infrared excess, and no inner holes. Inside-out clearing removes
the inner disc first: weaker near-infrared excess, transition discs (an inner hole with the outer disc
still there) and evolved discs.

Data, matched within 1.5 arcsec to the members of the phase-space frame (phase_prototype.py):
  Spitzer classes   Hernandez et al. 2007 (sigma Ori; Orion OB1a/b), Hernandez et al. 2010 (lambda Ori):
                    full, evolved, transition / pre-transitional, diskless
  Spitzer colours   Megeath et al. 2012 (Orion A and B clouds): [3.6]-[8.0] (inner disc) and [8.0]-[24]
                    (outer relative to inner), for the stars it lists as discs (class D)
  millimetre        SODA, van Terwisga et al. 2022 (ALMA Band 6, Orion A): dust mass, matched to Megeath by
                    its identifier
Coupling: within the own group, flow kept (lam_c_group), as a percentile within the group (0 = moves least
with its neighbours); the named groups, with the field as a sensitivity check.

Predictions, fixed before looking at the results:
                                          outside-in (encounters)        inside-out (ageing)
  O1 [8.0]-[24] against coupling          rises with coupling (rho > 0)   no rise (rho <= 0)
     [3.6]-[8.0] against coupling         no rise                         rises with coupling
  O2 log dust mass against coupling, also at fixed [3.6]-[8.0]
                                          rises with coupling             no rise
  O3 coupling of transition and evolved discs against full discs
                                          not lower                       lower
The samples are small (the Gaia members are mostly outside the Spitzer and ALMA fields), so the intervals
decide whether any of this is informative.

    python scripts/phase_discshape.py   -> data/results_phase_discshape.json
"""
import io
import json
import warnings
from pathlib import Path

import numpy as np
import requests
from astropy.io.votable import parse_single_table
from astropy.table import Table, join
from scipy.stats import mannwhitneyu, spearmanr

from lodestar.paths import DATA, data

import disc_validation as dv
import phase_lithium as pl

warnings.filterwarnings("ignore")
NAMED = ("ONC", "25 Ori/OB1a", "$\\lambda$ Ori", "$\\sigma$ Ori")
N_BOOT = 2000
CLASSES = {"full": ("II", "CII", "Thk"), "evolved": ("EV", "Ev", "Ev/Thk"), "transition": ("TD", "PTD", "TD-CII"),
           "none": ("III", "CIII", "diskless")}
SPITZER = {"Hernandez et al. 2007, sigma Ori": ("ref_hernandez2007_sigori", "Disk"),
           "Hernandez et al. 2007, OB1": ("ref_hernandez2007_ob1_members", "DType"),
           "Hernandez et al. 2010, lambda Ori": ("ref_hernandez2010_lamori", "DType")}


def log(*a):
    print(*a, flush=True)


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c], float), np.nan) if c in t.colnames else np.full(len(t), np.nan)


def members():
    o = Table.read(data("phase_prototype_orion.ecsv"))["dr4_source_id", "grp_all", "lam_c_group"]
    o = join(o, Table.read(data("disc_env_orion.ecsv"))["dr4_source_id", "X", "Y", "Z"], keys="dr4_source_id")
    g = np.asarray(o["grp_all"]).astype(str)
    c = fl(o, "lam_c_group")
    pct = np.full(len(o), np.nan)
    for gg in np.unique(g):
        k = (g == gg) & np.isfinite(c)
        if k.sum() > 1:
            pct[k] = (np.argsort(np.argsort(c[k])) + 0.5) / k.sum()
    o["coupling_pct"] = pct
    return o


def radec(t):
    if "RAdeg" in t.colnames:
        return np.asarray(t["RAdeg"], float), np.asarray(t["DEdeg"], float)
    return pl.coords(t)


def soda():
    f = Path(data("ref_soda2022.ecsv"))
    if not f.exists():
        r = requests.get(dv.VIZ, params={"-source": "J/A+A/661/A53/table1", "-out.max": "unlimited", "-out.all": ""}, timeout=600)
        r.raise_for_status()
        parse_single_table(io.BytesIO(r.content)).to_table().write(f, format="ascii.ecsv", overwrite=True)
    return Table.read(f)


def rho_ci(x, y, rng):
    k = np.isfinite(x) & np.isfinite(y)
    if k.sum() < 8:
        return dict(n=int(k.sum()))
    x, y = x[k], y[k]
    r = float(spearmanr(x, y).statistic)
    b = [spearmanr(x[s], y[s]).statistic for s in (rng.integers(0, len(x), len(x)) for _ in range(N_BOOT))]
    return dict(n=int(len(x)), rho=r, ci=[float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))])


def main():
    rng = np.random.default_rng(29)
    o = members()
    g = np.asarray(o["grp_all"]).astype(str)
    named = np.isin(g, NAMED)
    pct = np.asarray(o["coupling_pct"], float)
    out = {}
    # O3: Spitzer classes
    cls = np.full(len(o), "", dtype=object)
    for name, (f, col) in SPITZER.items():
        t = Table.read(data(f + ".ecsv"))
        ra, de = radec(t)
        i = dv.match(o, ra, de)
        lab = np.asarray(t[col]).astype(str)
        for kind, keys in CLASSES.items():
            k = (i >= 0) & np.isin(lab, keys)
            cls[i[k]] = kind
    o3 = {}
    for scope, sel in (("named groups", named), ("named groups and field", named | (g == "field"))):
        r = {kind: [float(x) for x in pct[sel & (cls == kind) & np.isfinite(pct)]] for kind in CLASSES}
        part = r["transition"] + r["evolved"]
        mw = mannwhitneyu(part, r["full"], alternative="less").pvalue if len(part) >= 3 and len(r["full"]) >= 3 else None
        o3[scope] = dict(counts={k_: len(v) for k_, v in r.items()}, percentiles=r, p_partial_below_full=mw)
        log(f"== O3 Spitzer classes, {scope}: " + ", ".join(f"{k_} {len(v)}" for k_, v in r.items())
            + f"; coupling percentile, transition+evolved median {np.median(part) if part else np.nan:.2f} vs full "
              f"{np.median(r['full']) if r['full'] else np.nan:.2f}" + (f" (one-sided p {mw:.2f})" if mw is not None else ""))
    out["O3"] = o3
    # O1: Megeath colours
    me = Table.read(data("ref_megeath2012_ysos.ecsv"))
    i = dv.match(o, *radec(me))
    k = (i >= 0) & (np.asarray(me["Cl"]).astype(str) == "D")
    m36, m80, m24 = fl(me, "__3.6_"), fl(me, "__8.0_"), fl(me, "__24_")
    inner, outer, seq = np.full(len(o), np.nan), np.full(len(o), np.nan), np.full(len(o), -1)
    inner[i[k]], outer[i[k]], seq[i[k]] = (m36 - m80)[k], (m80 - m24)[k], np.asarray(me["Seq"])[k]
    out["O1"] = {}
    for scope, sel in (("named groups", named), ("named groups and field", named | (g == "field"))):
        a = rho_ci(np.where(sel, pct, np.nan), outer, rng)
        b = rho_ci(np.where(sel, pct, np.nan), inner, rng)
        out["O1"][scope] = {"[8.0]-[24]": a, "[3.6]-[8.0]": b}
        s = lambda d: f"rho {d['rho']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}] (n {d['n']})" if "rho" in d else f"n {d['n']} (too few)"
        log(f"== O1 Megeath discs, {scope}: coupling vs [8.0]-[24] {s(a)}; vs [3.6]-[8.0] {s(b)}")
    # O2: SODA dust masses (joined to Megeath by sequence number)
    so = soda()
    sid = np.asarray(so["__MGM2012_"], int)
    md = dict(zip(sid, fl(so, "Mdust")))
    lim = dict(zip(sid, np.asarray(so["l_Mdust"]).astype(str)))
    logm = np.array([np.log10(md[s]) if s in md and np.isfinite(md[s]) and md[s] > 0 else np.nan for s in seq])
    is_lim = np.array([lim.get(s, "") == "<" for s in seq])
    out["O2"] = {}
    for scope, sel in (("named groups", named), ("named groups and field", named | (g == "field"))):
        a = rho_ci(np.where(sel, pct, np.nan), logm, rng)
        # at fixed inner excess: residual of log dust mass from a linear fit on [3.6]-[8.0]
        kk = sel & np.isfinite(logm) & np.isfinite(inner) & np.isfinite(pct)
        res = np.full(len(o), np.nan)
        if kk.sum() >= 8:
            p = np.polyfit(inner[kk], logm[kk], 1)
            res[kk] = logm[kk] - np.polyval(p, inner[kk])
        b = rho_ci(np.where(sel, pct, np.nan), res, rng)
        out["O2"][scope] = {"log Mdust": a, "log Mdust at fixed [3.6]-[8.0]": b, "n_upper_limits": int((sel & np.isfinite(logm) & is_lim).sum())}
        s = lambda d: f"rho {d['rho']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}] (n {d['n']})" if "rho" in d else f"n {d['n']} (too few)"
        log(f"== O2 SODA, {scope}: coupling vs log dust mass {s(a)}; at fixed [3.6]-[8.0] {s(b)} "
            f"({out['O2'][scope]['n_upper_limits']} upper limits kept at their value)")
    (DATA / "results_phase_discshape.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
