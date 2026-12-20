"""
Isochrone ages of the subgroups of Orion, Sco-Cen and Taurus on several model scales, by one method
(docs/disc_ages_plan.md, committed before any age was computed).

  stars     members with Gaia DR4 G, G_BP, G_RP; parallax_over_error > 10; RUWE < 1.4; no infrared excess
            (W1-W2 or W1-W3 disc flag in Orion and Sco-Cen; disk-bearing in Esplin & Luhman 2019 or a W1-W2
            excess in Taurus); M_G from the individual parallax; 2 < M_G < 10 (PARSEC) or < 12 (BHAC15, SPOTS).
            The bright limit keeps the isochrone colour single-valued in M_G (it is not at the pre-main-
            sequence knee of intermediate-mass stars). At least 10 stars per subgroup.
  model     each star's colour against the isochrone colour at its M_G, in BP-RP and in G-RP separately: a
            mixture of the single-star sequence (Gaussian; photometric variance + intrinsic width sigma_int),
            the equal-mass binary sequence (0.753 mag brighter; fraction f_b) and a uniform outlier component
            (fraction f_out, over 4 mag of colour). One A_V per subgroup in [0, 3] mag, with
            A_G/A_V = 0.864, A_BP/A_V = 1.062, A_RP/A_V = 0.645 for every model set.
  ages      log age 5.8-7.7 in 0.01 dex; colour interpolated linearly in log age between grid isochrones. The
            nuisance parameters (A_V, sigma_int, f_b, f_out) are maximised on grids at each age (profile
            likelihood); the age is the maximum and its 68% interval where the profile drops by 0.5.
  sets      P (PARSEC v1.2S, DR4 passbands), B (BHAC15), S0, S34, S51 (SPOTS, spot filling 0, 0.34, 0.51);
            grids from scripts/isochrones_fetch.py.

    python scripts/subgroup_ages.py phot       DR4 photometry of all members (cached, data/phot_dr4_{region}.ecsv)
    python scripts/subgroup_ages.py fit        all subgroups, sets and diagrams -> data/results_subgroup_ages.json
    python scripts/subgroup_ages.py validate   V1-V4 of the plan, appended to the results file
    python scripts/subgroup_ages.py fit perseus      one region only, added to the existing results file
    python scripts/subgroup_ages.py second     second pass: joint colour fit (all regions) and HR-diagram ages
                                               (Orion, Kounkel et al. 2018 APOGEE Teff and Fbol), added to the file
"""
import gzip
import io
import json
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import requests
from astropy.io.votable import from_table, parse_single_table, writeto
from astropy.table import Table, join, unique, vstack
from scipy.stats import spearmanr

from lodestar.paths import DATA, data

ESA = "https://gea.esac.esa.int/tap-server/tap/sync"
ISO = Path(DATA) / "isochrones"
LOG_AGES = np.round(np.arange(5.8, 7.7001, 0.01), 2)
AV_GRID = np.round(np.arange(0.0, 3.0001, 0.1), 2)
SIG_GRID = np.array([0.02, 0.04, 0.07, 0.10, 0.15, 0.25])
FB_GRID = np.array([0.10, 0.25, 0.40])
FO_GRID = np.array([0.00, 0.05, 0.10])
EXT = dict(G=0.864, BP=1.062, RP=0.645)
BIN_SHIFT = 0.753
OUT_RANGE = 4.0
MIN_N = 10
MG_FAINT = dict(P=10.0, B=12.0, S0=12.0, S34=12.0, S51=12.0)
MG_BRIGHT = 2.0
SETS = ("P", "B", "S0", "S34", "S51")
DIAGRAMS = ("bp_rp", "g_rp")


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ isochrones

def _read_gz(name):
    return gzip.decompress((ISO / f"{name}.gz").read_bytes()).decode()


def load_parsec():
    rows = [l.split() for l in _read_gz("parsec_v1.2S_gaiaDR4").splitlines() if l.strip() and not l.startswith("#")]
    hdr = [l for l in _read_gz("parsec_v1.2S_gaiaDR4").splitlines() if l.startswith("# Zini")][0][1:].split()
    a = np.array(rows, float)
    c = {k: a[:, hdr.index(k)] for k in ("logAge", "Mini", "label", "Gmag", "G_BPmag", "G_RPmag")}
    out = {}
    for la in np.unique(c["logAge"]):
        s = (c["logAge"] == la) & (c["label"] <= 1)              # pre-main sequence and main sequence
        out[round(float(la), 2)] = (c["Mini"][s], c["Gmag"][s], c["G_BPmag"][s], c["G_RPmag"][s])
    return out


def load_bhac15():
    out, age, rows = {}, None, []
    for l in _read_gz("bhac15_gaia").splitlines():
        m = re.search(r"t \(Gyr\)\s*=\s*([0-9.]+)", l)
        if m:
            if age is not None and rows:
                out[age] = rows
            age, rows = round(float(np.log10(float(m.group(1)) * 1e9)), 3), []
        elif age is not None and l.strip() and not l.strip().startswith("!"):
            v = l.split()
            rows.append((float(v[0]), float(v[-3]), float(v[-2]), float(v[-1])))   # M, G, G_BP, G_RP
    if age is not None and rows:
        out[age] = rows
    return {a: tuple(np.array(r).T) for a, r in out.items() if 5.5 <= a <= 8.0}


def load_spots(f):
    out, age, rows = {}, None, []
    for l in _read_gz(f"spots_{f}").splitlines():
        m = re.search(r"log10 Age\(yr\) = ([0-9.]+)", l)
        if m:
            if age is not None and rows:
                out[age] = rows
            age, rows = round(float(m.group(1)), 3), []
        elif age is not None and l.strip() and not l.startswith("#"):
            v = l.split()
            g, bp, rp = float(v[-3]), float(v[-2]), float(v[-1])
            if g > -90 and bp > -90 and rp > -90:
                rows.append((float(v[1]), g, bp, rp))
    if age is not None and rows:
        out[age] = rows
    return {a: tuple(np.array(r).T) for a, r in out.items() if 5.5 <= a <= 8.0}


def monotonic(mass, g, bp, rp):
    """The part of an isochrone where M_G falls with mass, skipping local wiggles (each kept point is brighter than
    every lower-mass point), sorted by M_G."""
    o = np.argsort(mass)
    g, bp, rp = g[o], bp[o], rp[o]
    keep, low = [], np.inf
    for i in range(len(g)):
        if g[i] < low - 1e-4:
            keep.append(i)
            low = g[i]
    g, bp, rp = g[keep], bp[keep], rp[keep]
    o = np.argsort(g)
    return g[o], (bp - rp)[o], (g - rp)[o]


class Grid:
    """Colour as a function of M_G and log age, linear in log age between the grid's isochrones."""

    def __init__(self, iso, age_range=(LOG_AGES.min(), LOG_AGES.max())):
        self.ages = np.array(sorted(iso))
        self.curves = [monotonic(*iso[a]) for a in self.ages]
        lo, hi = max(self.ages.min(), age_range[0]), min(self.ages.max(), age_range[1])
        self.log_ages = LOG_AGES[(LOG_AGES >= lo - 1e-9) & (LOG_AGES <= hi + 1e-9)]
        inside = [c for a, c in zip(self.ages, self.curves) if lo - 0.15 <= a <= hi + 0.15]
        self.mg_bright = max(c[0].min() for c in inside)        # covered at every age considered
        self.mg_faint = min(c[0].max() for c in inside)

    def colour(self, mg, la, diagram):
        k = int(np.clip(np.searchsorted(self.ages, la) - 1, 0, len(self.ages) - 2))
        a0, a1 = self.ages[k], self.ages[k + 1]
        w = float(np.clip((la - a0) / (a1 - a0), 0.0, 1.0))
        j = 1 if diagram == "bp_rp" else 2
        c = []
        for cur in (self.curves[k], self.curves[k + 1]):
            x, y = cur[0], cur[j]
            v = np.interp(mg, x, y, left=np.nan, right=np.nan)
            c.append(v)
        return (1 - w) * c[0] + w * c[1]


def grids():
    # SPOTS gives Gaia magnitudes only where both surface temperatures are inside its colour tables: roughly
    # 0.35-1.3 Msun unspotted and 0.55-1.3 Msun spotted. Its ages use 2-40 Myr, where that range is widest,
    # and rest on K and early-M stars (a deviation from the plan, recorded there).
    sp = (6.3, 7.6)
    return {"P": Grid(load_parsec()), "B": Grid(load_bhac15()), "S0": Grid(load_spots("f000"), sp),
            "S34": Grid(load_spots("f034"), sp), "S51": Grid(load_spots("f051"), sp)}


# ------------------------------------------------------------------ stars

def _tap(adql, ids, what):
    parts = []
    for i in range(0, len(ids), 3000):
        buf = io.BytesIO()
        writeto(from_table(Table({"sid": np.asarray(ids[i:i + 3000], np.int64)})), buf)
        for k in range(8):
            try:
                r = requests.post(ESA, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable",
                                             "UPLOAD": "ids,param:ids", "QUERY": adql},
                                  files={"ids": ("ids.xml", buf.getvalue())}, timeout=900)
                if r.status_code == 200:
                    parts.append(parse_single_table(io.BytesIO(r.content)).to_table())
                    break
                log(f"   http {r.status_code}: {r.text[:200]}")
            except Exception as e:                  # noqa: BLE001 -- network retry
                log(f"   retry: {str(e)[:80]}")
            time.sleep(20 * (k + 1))
        else:
            raise RuntimeError(f"ESA TAP: gave up on {what}")
    return vstack([p for p in parts if len(p)])


def phot(reg, ids=None):
    f = Path(data(f"phot_dr4_{reg}.ecsv"))
    if f.exists():
        return Table.read(f)
    adql = ("SELECT u.sid AS dr4_source_id, g.phot_g_mean_mag, g.phot_bp_mean_mag, g.phot_rp_mean_mag, "
            "g.phot_g_mean_flux_over_error, g.phot_bp_mean_flux_over_error, g.phot_rp_mean_flux_over_error "
            "FROM tap_upload.ids AS u JOIN gaiadr4.gaia_source AS g ON g.source_id = u.sid")
    t = _tap(adql, np.unique(np.asarray(ids, np.int64)), f"photometry {reg}")
    t.write(f, format="ascii.ecsv", overwrite=True)
    return t


def members(reg):
    """dr4_source_id, group labels, parallax, parallax_error, ruwe, excess (bool) for a region's members."""
    if reg in ("perseus", "vela", "cfn"):                # scripts/region_discs.py inputs
        t = Table.read(data(f"{reg}_inputs.ecsv"))
        t = t[np.asarray(t["dr4_source_id"], np.int64) > 0]
        out = Table({"dr4_source_id": np.asarray(t["dr4_source_id"], np.int64),
                     "group": np.asarray(t["group"]).astype(str),
                     "parallax": np.ma.filled(np.ma.asarray(t["parallax"]).astype(float), np.nan),
                     "parallax_error": np.ma.filled(np.ma.asarray(t["parallax_error"]).astype(float), np.nan),
                     "ruwe": np.ma.filled(np.ma.asarray(t["ruwe"]).astype(float), np.nan),
                     "excess": (np.asarray(t["wise12"], int) == 1) | (np.asarray(t["wise13"], int) == 1)})
        return {reg: out}
    if reg == "taurus":
        t = Table.read(data("taurus_inputs.ecsv"))
        t = t[np.asarray(t["in_group"], bool)]
        out = Table({"dr4_source_id": np.asarray(t["dr4_source_id"], np.int64),
                     "group": np.asarray(t["gmm"]).astype(str),
                     "parallax": np.asarray(t["parallax"], float), "parallax_error": np.asarray(t["parallax_error"], float),
                     "ruwe": np.asarray(t["ruwe"], float),
                     "excess": (np.asarray(t["disc"], int) == 1) | (np.asarray(t["wise12"], int) == 1)})
        return {"taurus": out}
    e = Table.read(data(f"disc_env_{reg}.ecsv"))["dr4_source_id", "group"]
    m = unique(Table.read(data(f"{reg}_dr4_match.ecsv"))["dr4_source_id", "parallax", "parallax_error", "ruwe"],
               keys="dr4_source_id")
    w = Table.read(data(f"wise_discs_{reg}.ecsv"))["dr4_source_id", "disc12", "disc13"]
    t = join(join(e, m, keys="dr4_source_id", join_type="left"), w, keys="dr4_source_id", join_type="left")
    ex = np.zeros(len(t), bool)
    for c in ("disc12", "disc13"):
        v = np.ma.filled(np.ma.asarray(t[c]).astype(float), 0.0)
        ex |= v == 1
    t["excess"] = ex
    t["group"] = np.asarray(t["group"]).astype(str)
    out = {reg: t}
    if reg == "orion":
        import disc_independent_groups as dig
        k = dig.sample()
        kmap = dict(zip(np.asarray(k["dr4_source_id"], np.int64), np.asarray(k["kgroup"]).astype(str)))
        tk = t.copy()
        tk["group"] = [kmap.get(int(x), "") for x in np.asarray(t["dr4_source_id"], np.int64)]
        out["orion_kounkel"] = tk[~np.isin(np.asarray(tk["group"]), dig.NOT_MEMBER)]
    return out


def stars(reg):
    """Per sample: the stars that enter the fits, with M_G, colours and colour errors."""
    samples = members(reg)
    ids = np.concatenate([np.asarray(s["dr4_source_id"], np.int64) for s in samples.values()])
    p = phot(reg, ids)
    out = {}
    for name, s in samples.items():
        t = join(s, p, keys="dr4_source_id", join_type="inner")
        f = lambda c: np.ma.filled(np.ma.asarray(t[c]).astype(float), np.nan)
        plx, eplx = f("parallax"), f("parallax_error")
        ok = (plx / eplx > 10) & (f("ruwe") < 1.4) & ~np.asarray(t["excess"], bool)
        g, bp, rp = f("phot_g_mean_mag"), f("phot_bp_mean_mag"), f("phot_rp_mean_mag")
        ok &= np.isfinite(g) & np.isfinite(bp) & np.isfinite(rp)
        sg = 1.0857 / f("phot_g_mean_flux_over_error")
        sb = 1.0857 / f("phot_bp_mean_flux_over_error")
        sr = 1.0857 / f("phot_rp_mean_flux_over_error")
        mg = g + 5 * np.log10(plx) - 10
        t["mg"], t["bp_rp"], t["g_rp"] = mg, bp - rp, g - rp
        t["e_bp_rp"] = np.hypot(np.hypot(sb, sr), 0.01)
        t["e_g_rp"] = np.hypot(np.hypot(sg, sr), 0.01)
        out[name] = t[ok]
    return out


# ------------------------------------------------------------------ fitting

def profile(mg, col, ecol, grid, diagram, faint, av_grid=AV_GRID, fixed=None):
    """Profile log-likelihood over log age, maximised over A_V, sigma_int, f_b, f_out. `fixed` is the boolean
    star selection, the same at every age and A_V; stars outside the model at some (age, A_V) count as
    outliers."""
    ext_col = EXT["BP"] - EXT["RP"] if diagram == "bp_rp" else EXT["G"] - EXT["RP"]
    ages = grid.log_ages
    prof = np.full(len(ages), -np.inf)
    best = [None] * len(ages)
    sel = fixed
    for i, la in enumerate(ages):
        for av in av_grid:
            m0 = mg[sel] - EXT["G"] * av
            c0 = col[sel] - ext_col * av
            cs = grid.colour(m0, la, diagram)
            cb = grid.colour(m0 + BIN_SHIFT, la, diagram)
            ds = (c0 - cs)[None, :]
            db = (c0 - cb)[None, :]
            var = ecol[sel][None, :] ** 2 + SIG_GRID[:, None] ** 2                     # (n_sig, n)
            ns = np.where(np.isnan(ds), 0.0, np.exp(-0.5 * np.nan_to_num(ds) ** 2 / var) / np.sqrt(2 * np.pi * var))
            nb = np.where(np.isnan(db), 0.0, np.exp(-0.5 * np.nan_to_num(db) ** 2 / var) / np.sqrt(2 * np.pi * var))
            for fb in FB_GRID:
                for fo in FO_GRID:
                    L = (1 - fb - fo) * ns + fb * nb + max(fo, 1e-3) / OUT_RANGE
                    ll = np.sum(np.log(L), axis=1)
                    j = int(np.argmax(ll))
                    if ll[j] > prof[i]:
                        prof[i] = ll[j]
                        best[i] = dict(av=float(av), sigma_int=float(SIG_GRID[j]), f_b=float(fb), f_out=float(fo),
                                       n=int(sel.sum()))
    return ages, prof, best


def summarise(ages, prof, best):
    if not np.isfinite(prof).any():
        return None
    i = int(np.nanargmax(prof))
    ok = prof >= prof[i] - 0.5
    lo, hi = ages[ok].min(), ages[ok].max()
    edge = bool(i == 0 or i == len(ages) - 1)
    return dict(log_age=float(ages[i]), age_myr=float(10 ** (ages[i] - 6)),
                lo_myr=float(10 ** (lo - 6)), hi_myr=float(10 ** (hi - 6)), at_grid_edge=edge, **best[i])


def _fit_one(args):
    """Two passes: A_V from PARSEC over all ages with stars 2 < M_G < 10 (observed); then, for the model set,
    the stars whose dereddened M_G lies inside the set's range (with 0.5 mag margins) are fixed and the age is
    profiled with A_V within +-0.5 mag of the first estimate."""
    key, set_, diagram, mg, col, ecol = args
    P, G = GRIDS["P"], GRIDS[set_]
    first = (mg > MG_BRIGHT) & (mg < MG_FAINT["P"])
    if first.sum() < MIN_N:
        return key, set_, diagram, None
    ages, prof, best = profile(mg, col, ecol, P, diagram, MG_FAINT["P"], fixed=first)
    if not np.isfinite(prof).any():
        return key, set_, diagram, None
    av0 = best[int(np.nanargmax(prof))]["av"]
    m0 = mg - EXT["G"] * av0
    narrow = set_ in ("S34", "S51")           # ~1 mag of K stars: no margins, A_V fixed at the first estimate
    margin = 0.0 if narrow else 0.5
    bright = max(MG_BRIGHT, G.mg_bright) + margin
    faint = min(MG_FAINT[set_], G.mg_faint) - margin
    fixed = (m0 > bright) & (m0 < faint)
    if fixed.sum() < MIN_N:
        return key, set_, diagram, None
    avg = np.array([av0]) if narrow else AV_GRID[(AV_GRID >= av0 - 0.5 - 1e-9) & (AV_GRID <= av0 + 0.5 + 1e-9)]
    ages, prof, best = profile(mg, col, ecol, G, diagram, faint, av_grid=avg, fixed=fixed)
    r = summarise(ages, prof, best)
    if r:
        r.update(av_first=float(av0), mg_range=[float(bright), float(faint)])
    return key, set_, diagram, r


GRIDS = {}


def _init():
    global GRIDS
    GRIDS = grids()


REGIONS = ("scocen", "orion", "taurus")


def fit(regions=REGIONS):
    """All regions (writes a new results file), or the named ones (added to the existing file)."""
    jobs, sizes = [], {}
    for reg in regions:
        for name, t in stars(reg).items():
            g = np.asarray(t["group"]).astype(str)
            for x in np.unique(g):
                s = g == x
                if s.sum() < MIN_N or x in ("", "nan"):
                    continue
                sizes[f"{name}|{x}"] = int(s.sum())
                for set_ in SETS:
                    for d in DIAGRAMS:
                        jobs.append((f"{name}|{x}", set_, d, np.asarray(t["mg"])[s], np.asarray(t[d])[s],
                                     np.asarray(t[f"e_{d}"])[s]))
    log(f"{len(sizes)} subgroups, {len(jobs)} fits")
    res = {}
    with Pool(4, initializer=_init) as pool:
        for n, (key, set_, d, r) in enumerate(pool.imap_unordered(_fit_one, jobs, chunksize=4)):
            res.setdefault(key, {"n_stars": sizes[key]}).setdefault(set_, {})[d] = r
            if n % 100 == 0:
                log(f"   {n}/{len(jobs)}")
    if tuple(regions) == REGIONS:
        R = {"ages": res}
    else:
        R = json.loads(Path(DATA, "results_subgroup_ages.json").read_text())
        R["ages"].update(res)
    Path(DATA, "results_subgroup_ages.json").write_text(json.dumps(R, indent=1))
    log("wrote data/results_subgroup_ages.json")


# ------------------------------------------------------------------ second pass: joint colours, HR diagram

def ll_grid(mg, col, ecol, grid, diagram, av_grid, fixed):
    """Log-likelihood maximised over sigma_int, f_b, f_out, for every (age, A_V): shape (n_age, n_av)."""
    ext_col = EXT["BP"] - EXT["RP"] if diagram == "bp_rp" else EXT["G"] - EXT["RP"]
    ages = grid.log_ages
    LL = np.full((len(ages), len(av_grid)), -np.inf)
    sel = fixed
    for i, la in enumerate(ages):
        for a, av in enumerate(av_grid):
            m0 = mg[sel] - EXT["G"] * av
            c0 = col[sel] - ext_col * av
            ds = (c0 - grid.colour(m0, la, diagram))[None, :]
            db = (c0 - grid.colour(m0 + BIN_SHIFT, la, diagram))[None, :]
            var = ecol[sel][None, :] ** 2 + SIG_GRID[:, None] ** 2
            ns = np.where(np.isnan(ds), 0.0, np.exp(-0.5 * np.nan_to_num(ds) ** 2 / var) / np.sqrt(2 * np.pi * var))
            nb = np.where(np.isnan(db), 0.0, np.exp(-0.5 * np.nan_to_num(db) ** 2 / var) / np.sqrt(2 * np.pi * var))
            for fb in FB_GRID:
                for fo in FO_GRID:
                    ll = np.sum(np.log((1 - fb - fo) * ns + fb * nb + max(fo, 1e-3) / OUT_RANGE), axis=1)
                    LL[i, a] = max(LL[i, a], float(ll.max()))
    return ages, LL


def _fit_joint(args):
    """Both colours at the same age and A_V; star set and A_V window as in _fit_one (first-pass A_V from PARSEC
    BP-RP). Only the maximum is used."""
    key, set_, mg, cols, ecols = args
    P, G = GRIDS["P"], GRIDS[set_]
    first = (mg > MG_BRIGHT) & (mg < MG_FAINT["P"])
    if first.sum() < MIN_N:
        return key, set_, None
    ages, prof, best = profile(mg, cols["bp_rp"], ecols["bp_rp"], P, "bp_rp", MG_FAINT["P"], fixed=first)
    if not np.isfinite(prof).any():
        return key, set_, None
    av0 = best[int(np.nanargmax(prof))]["av"]
    m0 = mg - EXT["G"] * av0
    narrow = set_ in ("S34", "S51")
    margin = 0.0 if narrow else 0.5
    bright, faint = max(MG_BRIGHT, G.mg_bright) + margin, min(MG_FAINT[set_], G.mg_faint) - margin
    fixed = (m0 > bright) & (m0 < faint)
    if fixed.sum() < MIN_N:
        return key, set_, None
    avg = np.array([av0]) if narrow else AV_GRID[(AV_GRID >= av0 - 0.5 - 1e-9) & (AV_GRID <= av0 + 0.5 + 1e-9)]
    tot = None
    for d in DIAGRAMS:
        ages, LL = ll_grid(mg, cols[d], ecols[d], G, d, avg, fixed)
        tot = LL if tot is None else tot + LL
    i, a = np.unravel_index(int(np.nanargmax(tot)), tot.shape)
    return key, set_, dict(log_age=float(ages[i]), age_myr=float(10 ** (ages[i] - 6)), av=float(avg[a]),
                           n=int(fixed.sum()), at_grid_edge=bool(i in (0, len(ages) - 1)))


# HR diagram: log L against log Teff
HR_TEFF = (3200.0, 5500.0)
HR_SIG_MEAS = 0.05
HR_BIN = 0.301
HR_OUT = 3.0


def load_hr(set_):
    """{log age: (mass, log Teff, log L)} for a model set."""
    if set_ == "P":
        txt = _read_gz("parsec_v1.2S_gaiaDR4")
        hdr = [l for l in txt.splitlines() if l.startswith("# Zini")][0][1:].split()
        a = np.array([l.split() for l in txt.splitlines() if l.strip() and not l.startswith("#")], float)
        c = {k: a[:, hdr.index(k)] for k in ("logAge", "Mini", "label", "logTe", "logL")}
        return {round(float(la), 2): (c["Mini"][s], c["logTe"][s], c["logL"][s])
                for la in np.unique(c["logAge"]) for s in [(c["logAge"] == la) & (c["label"] <= 1)]}
    if set_ == "B":
        out, age, rows = {}, None, []
        for l in _read_gz("bhac15_gaia").splitlines():
            m = re.search(r"t \(Gyr\)\s*=\s*([0-9.]+)", l)
            if m:
                if age is not None and rows:
                    out[age] = rows
                age, rows = round(float(np.log10(float(m.group(1)) * 1e9)), 3), []
            elif age is not None and l.strip() and not l.strip().startswith("!"):
                v = l.split()
                rows.append((float(v[0]), np.log10(float(v[1])), float(v[2])))
        if age is not None and rows:
            out[age] = rows
        return {a: tuple(np.array(r).T) for a, r in out.items() if 5.5 <= a <= 8.0}
    f = {"S0": "f000", "S34": "f034", "S51": "f051"}[set_]
    out, age, rows = {}, None, []
    for l in _read_gz(f"spots_{f}").splitlines():
        m = re.search(r"log10 Age\(yr\) = ([0-9.]+)", l)
        if m:
            if age is not None and rows:
                out[age] = rows
            age, rows = round(float(m.group(1)), 3), []
        elif age is not None and l.strip() and not l.startswith("#"):
            v = l.split()
            rows.append((float(v[1]), float(v[7]), float(v[4])))            # mass, log Teff (effective), log L
    if age is not None and rows:
        out[age] = rows
    return {a: tuple(np.array(r).T) for a, r in out.items() if 5.5 <= a <= 8.0}


class HRGrid:
    """log L as a function of log Teff and log age (the part of each isochrone where Teff rises with mass)."""

    def __init__(self, iso, age_range=(LOG_AGES.min(), LOG_AGES.max())):
        self.ages = np.array(sorted(iso))
        self.curves = []
        for a in self.ages:
            m, t, L = iso[a]
            o = np.argsort(m)
            t, L = t[o], L[o]
            keep, hi = [], -np.inf
            for i in range(len(t)):
                if t[i] > hi + 1e-5:
                    keep.append(i)
                    hi = t[i]
            self.curves.append((t[keep], L[keep]))
        lo, hi_ = max(self.ages.min(), age_range[0]), min(self.ages.max(), age_range[1])
        self.log_ages = LOG_AGES[(LOG_AGES >= lo - 1e-9) & (LOG_AGES <= hi_ + 1e-9)]
        inside = [c for a, c in zip(self.ages, self.curves) if lo - 0.15 <= a <= hi_ + 0.15]
        self.t_lo = max(c[0].min() for c in inside)
        self.t_hi = min(c[0].max() for c in inside)

    def logl(self, logt, la):
        k = int(np.clip(np.searchsorted(self.ages, la) - 1, 0, len(self.ages) - 2))
        a0, a1 = self.ages[k], self.ages[k + 1]
        w = float(np.clip((la - a0) / (a1 - a0), 0.0, 1.0))
        v = [np.interp(logt, c[0], c[1], left=np.nan, right=np.nan) for c in (self.curves[k], self.curves[k + 1])]
        return (1 - w) * v[0] + w * v[1]


def hr_stars():
    """Orion Kounkel-subgroup members with APOGEE Teff and bolometric flux (Kounkel et al. 2018)."""
    ok_ = members("orion")["orion_kounkel"]
    k = Table.read(data("ref_kounkel2018_apogee.ecsv"))
    m = unique(Table.read(data("orion_dr4_match.ecsv"))["dr2_source_id", "dr4_source_id"], keys="dr4_source_id")
    d2 = dict(zip(np.ma.filled(np.ma.asarray(m["dr2_source_id"]), 0).astype(np.int64), np.asarray(m["dr4_source_id"], np.int64)))
    kid = np.ma.filled(np.ma.asarray(k["Gaia"]), 0).astype(np.int64)
    kt = Table({"dr4_source_id": np.array([d2.get(int(x), -1) for x in kid], np.int64),
                "teff": np.ma.filled(np.ma.asarray(k["Teff"]).astype(float), np.nan),
                "fbol": np.ma.filled(np.ma.asarray(k["Fbol"]).astype(float), np.nan)})
    kt = unique(kt[kt["dr4_source_id"] > 0], keys="dr4_source_id")
    t = join(ok_, kt, keys="dr4_source_id", join_type="inner")
    f = lambda c: np.ma.filled(np.ma.asarray(t[c]).astype(float), np.nan)
    plx = f("parallax")
    ok = (plx / f("parallax_error") > 10) & (f("ruwe") < 1.4) & ~np.asarray(t["excess"], bool)
    ok &= np.isfinite(f("teff")) & np.isfinite(f("fbol")) & (f("fbol") > 0)
    d_cm = 1000.0 / plx * 3.0857e18
    t["logt"] = np.log10(f("teff"))
    t["logl"] = np.log10(4 * np.pi * d_cm ** 2 * f("fbol") * 1e-10 / 3.828e33)
    return t[ok]


HR_GRIDS = {}


def _init_hr():
    global GRIDS, HR_GRIDS
    GRIDS = grids()
    sp = (6.3, 7.6)
    HR_GRIDS = {s: HRGrid(load_hr(s), sp if s.startswith("S") else (LOG_AGES.min(), LOG_AGES.max())) for s in SETS}


def _fit_hr(args):
    key, set_, logt, logl = args
    G = HR_GRIDS[set_]
    fixed = (logt > max(np.log10(HR_TEFF[0]), G.t_lo)) & (logt < min(np.log10(HR_TEFF[1]), G.t_hi))
    if fixed.sum() < MIN_N:
        return key, set_, None
    x, y = logt[fixed], logl[fixed]
    ages = G.log_ages
    prof = np.full(len(ages), -np.inf)
    best = [None] * len(ages)
    var = HR_SIG_MEAS ** 2 + SIG_GRID[:, None] ** 2
    for i, la in enumerate(ages):
        iso = G.logl(x, la)
        ds = (y - iso)[None, :]
        db = (y - iso - HR_BIN)[None, :]
        ns = np.where(np.isnan(ds), 0.0, np.exp(-0.5 * np.nan_to_num(ds) ** 2 / var) / np.sqrt(2 * np.pi * var))
        nb = np.where(np.isnan(db), 0.0, np.exp(-0.5 * np.nan_to_num(db) ** 2 / var) / np.sqrt(2 * np.pi * var))
        for fb in FB_GRID:
            for fo in FO_GRID:
                ll = np.sum(np.log((1 - fb - fo) * ns + fb * nb + max(fo, 1e-3) / HR_OUT), axis=1)
                j = int(np.argmax(ll))
                if ll[j] > prof[i]:
                    prof[i] = ll[j]
                    best[i] = dict(sigma_int=float(SIG_GRID[j]), f_b=float(fb), f_out=float(fo), n=int(fixed.sum()))
    r = summarise(ages, prof, best)
    if r:
        r["teff_range"] = [float(10 ** max(np.log10(HR_TEFF[0]), G.t_lo)), float(10 ** min(np.log10(HR_TEFF[1]), G.t_hi))]
    return key, set_, r


def second_pass(regions=REGIONS):
    R = json.loads(Path(DATA, "results_subgroup_ages.json").read_text())
    A = R["ages"]
    jobs = []
    for reg in regions:
        for name, t in stars(reg).items():
            g = np.asarray(t["group"]).astype(str)
            for x in np.unique(g):
                s = g == x
                if s.sum() < MIN_N or x in ("", "nan"):
                    continue
                for set_ in SETS:
                    jobs.append(("joint", (f"{name}|{x}", set_, np.asarray(t["mg"])[s],
                                           {d: np.asarray(t[d])[s] for d in DIAGRAMS},
                                           {d: np.asarray(t[f"e_{d}"])[s] for d in DIAGRAMS})))
    h = hr_stars() if "orion" in regions else Table({"group": np.array([], str), "logt": [], "logl": []})
    g = np.asarray(h["group"]).astype(str)
    for x in np.unique(g):
        s = g == x
        if s.sum() < MIN_N or x in ("", "nan"):
            continue
        for set_ in SETS:
            jobs.append(("hr", (f"orion_kounkel|{x}", set_, np.asarray(h["logt"])[s], np.asarray(h["logl"])[s])))
    log(f"second pass: {sum(1 for j in jobs if j[0] == 'joint')} joint fits, {sum(1 for j in jobs if j[0] == 'hr')} HR fits "
        f"({len(h)} Orion stars with APOGEE Teff and Fbol)")
    with Pool(4, initializer=_init_hr) as pool:
        joint = pool.map(_fit_joint, [a for kind, a in jobs if kind == "joint"], chunksize=4)
        hr = pool.map(_fit_hr, [a for kind, a in jobs if kind == "hr"], chunksize=4)
    for key, set_, r in joint:
        A.setdefault(key, {}).setdefault(set_, {})["joint"] = r
    for key, set_, r in hr:
        A.setdefault(key, {}).setdefault(set_, {})["hr"] = r
    Path(DATA, "results_subgroup_ages.json").write_text(json.dumps(R, indent=1))
    log("wrote data/results_subgroup_ages.json (joint and hr added)")


# ------------------------------------------------------------------ validation

def validate():
    import scocen_discs as scd
    import disc_unified_model as dum
    import taurus_discs as tdm
    R = json.loads(Path(DATA, "results_subgroup_ages.json").read_text())
    A = R["ages"]
    val = {}

    def compare(prefix, ref, set_, d="bp_rp"):
        x, y, names = [], [], []
        for k, v in A.items():
            reg, grp = k.split("|", 1)
            if reg != prefix or grp not in ref or v.get(set_, {}).get(d) is None:
                continue
            x.append(ref[grp])
            y.append(v[set_][d]["age_myr"])
            names.append(grp)
        x, y = np.array(x), np.array(y)
        if len(x) < 4:
            return dict(n=int(len(x)))
        rho = float(spearmanr(x, y)[0])
        return dict(n=int(len(x)), spearman=rho, median_ratio=float(np.median(y / x)),
                    p16_ratio=float(np.percentile(y / x, 16)), p84_ratio=float(np.percentile(y / x, 84)))

    val["V1 Sco-Cen P vs Ratzenboeck PARSEC BP-RP"] = compare("scocen", scd.group_ages("AgeP-BpRp"), "P")
    val["V2 Sco-Cen B vs Ratzenboeck BHAC15 BP-RP"] = compare("scocen", scd.group_ages("AgeB-BpRp"), "B")
    kag = {g: 10 ** v for g, v in dum.kounkel_ages().items()}              # kounkel_ages: log10 of Myr
    val["V3 Orion (Kounkel subgroups) P vs Kounkel CMD"] = compare("orion_kounkel", kag, "P")
    val["V4 Taurus P vs Krolikowski"] = compare("taurus", dict(tdm.AGES_MYR), "P")
    for k, v in val.items():
        log(f"   {k}: {v}")
    v1, v2 = val["V1 Sco-Cen P vs Ratzenboeck PARSEC BP-RP"], val["V2 Sco-Cen B vs Ratzenboeck BHAC15 BP-RP"]
    passed = lambda v: v.get("spearman", 0) >= 0.8 and 0.85 <= v.get("median_ratio", 0) <= 1.15
    val["V1_pass"], val["V2_pass"] = passed(v1), passed(v2)
    R["validation"] = val
    Path(DATA, "results_subgroup_ages.json").write_text(json.dumps(R, indent=1))
    log(f"V1 {'passes' if val['V1_pass'] else 'FAILS'}; V2 {'passes' if val['V2_pass'] else 'FAILS'}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "fit"
    if mode == "phot":
        for reg in ("scocen", "orion", "taurus"):
            s = stars(reg)
            log(reg, {k: len(v) for k, v in s.items()})
    elif mode == "fit":
        fit(tuple(sys.argv[2:]) or REGIONS)
    elif mode == "validate":
        validate()
    elif mode == "second":
        second_pass(tuple(sys.argv[2:]) or REGIONS)
