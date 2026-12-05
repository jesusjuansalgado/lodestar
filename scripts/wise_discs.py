"""
Young-star discs against local density: step 4, a uniform WISE disc classifier.

The Upper Sco test (disc_density.py) used Luhman & Esplin's infrared census,
which has no counterpart covering all of Orion (Spitzer, Megeath et al. 2012,
covers the clouds only). This classifies both regions with one method:

  photosphere  W1-W2 and W1-W3 as a function of Gaia DR4 BP-RP, fitted on both
               regions together: running median and robust scatter in BP-RP
               bins, iterated with stars more than 3 sigma above the locus
               (the disc candidates) removed
  excess       (colour - locus) / sqrt(photometric error^2 + locus scatter^2)
  disc13       W1-W3 excess > 4 -- discs of all kinds -- decided only where
               the photosphere would be detected in W3 (predicted W3 <= W3_LIM)
               and W3 is clean (quality A/B, no artefact flag, not extended);
               a clean photospheric detection, or no W3 detection although the
               photosphere would have been seen, counts as no disc. Elsewhere
               the star is not classifiable at 12 micron.
  disc12       W1-W2 excess > 4 -- strong, full discs -- for every star with
               clean W1 and W2

Photometry: AllWISE through the ESA archive (gaiadr3.allwise_best_neighbour ->
gaiadr1.allwise_original_valid), by each star's DR3 identifier; cached in
data/allwise_{region}.ecsv. Validation: Luhman & Esplin 2020 (Upper Sco) and
Megeath et al. 2012 (Spitzer YSOs, Orion A/B clouds).

    python scripts/wise_discs.py   -> data/wise_discs_{scocen,orion}.ecsv
"""
import io
import time
import warnings
from pathlib import Path

import numpy as np
import requests
from astropy.io.votable import from_table, parse_single_table, writeto
from astropy.table import Table, join, vstack

from lodestar.paths import data

import disc_validation as dv

warnings.filterwarnings("ignore")
ESA = "https://gea.esac.esa.int/tap-server/tap/sync"
W3_LIM = 10.5          # predicted photospheric W3 brighter than this: decidable at 12 micron
CUT = 4.0              # excess threshold, in sigma
BINS = np.arange(0.4, 4.61, 0.2)


def log(*a):
    print(*a, flush=True)


def allwise(reg, dr3_ids):
    f = Path(data(f"allwise_{reg}.ecsv"))
    if f.exists():
        return Table.read(f)
    adql = ("SELECT u.sid AS dr3_source_id, a.w1mpro, a.w1mpro_error, a.w2mpro, a.w2mpro_error, "
            "a.w3mpro, a.w3mpro_error, a.w4mpro, a.w4mpro_error, a.cc_flags, a.ext_flag, a.ph_qual "
            "FROM tap_upload.ids AS u JOIN gaiadr3.allwise_best_neighbour AS x ON x.source_id = u.sid "
            "JOIN gaiadr1.allwise_original_valid AS a ON a.allwise_oid = x.allwise_oid")
    parts = []
    for i in range(0, len(dr3_ids), 3000):
        buf = io.BytesIO()
        writeto(from_table(Table({"sid": np.asarray(dr3_ids[i:i + 3000], np.int64)})), buf)
        for k in range(6):
            r = requests.post(ESA, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable",
                                         "UPLOAD": "ids,param:ids", "QUERY": adql},
                              files={"ids": ("ids.xml", buf.getvalue())}, timeout=900)
            if r.status_code == 200:
                parts.append(parse_single_table(io.BytesIO(r.content)).to_table())
                break
            log(f"   http {r.status_code}, retrying")
            time.sleep(15 * (k + 1))
        else:
            raise RuntimeError("ESA TAP: gave up")
    t = vstack(parts)
    t.write(f, format="ascii.ecsv", overwrite=True)
    return t


def regions():
    """Each region's sample (from disc_environment.py) with DR3 ids, DR4 BP-RP and AllWISE."""
    out = {}
    import dr4_compare as dc
    sc = Table.read(data("disc_env_scocen.ecsv"))
    S = dc.load_scocen()
    m = Table({"dr4_source_id": np.asarray(S["t"]["dr4_source_id"], np.int64),
               "dr3_source_id": np.asarray(S["t"]["dr3_source_id"], np.int64)})
    out["scocen"] = join(sc, m, keys="dr4_source_id")
    orr = Table.read(data("disc_env_orion.ecsv"))
    m4 = Table.read(data("orion_dr4_match.ecsv"))["dr4_source_id", "dr3_source_id", "bp_rp"]
    orr.remove_column("bp_rp")
    out["orion"] = join(orr, m4, keys="dr4_source_id")
    for reg, t in out.items():
        w = allwise(reg, np.unique(np.asarray(t["dr3_source_id"], np.int64)))
        out[reg] = join(t, w, keys="dr3_source_id", join_type="left")
        log(f"{reg}: {len(t)} stars, {int(np.sum(~np.ma.getmaskarray(out[reg]['w1mpro'])))} with AllWISE")
    return out


def phot(t):
    f = lambda c: dv.fl(t, c)
    pq = dv.st(t, "ph_qual")
    cc = dv.st(t, "cc_flags")
    ext = np.nan_to_num(f("ext_flag"), nan=9)
    q = lambda k: np.array([len(p) > k and p[k] in "AB" for p in pq])
    clean = lambda k: np.array([len(c) > k and c[k] == "0" for c in cc])
    return dict(w1=f("w1mpro"), w2=f("w2mpro"), w3=f("w3mpro"), e1=f("w1mpro_error"), e2=f("w2mpro_error"),
                e3=f("w3mpro_error"), ok12=q(0) & q(1) & clean(0) & clean(1),
                ok3=q(2) & clean(2) & (ext == 0), det3=np.array([len(p) > 2 and p[2] in "ABC" for p in pq]),
                bprp=f("bp_rp"))


def locus(x, y, ok):
    """Running median and robust scatter of y(x), iterated without > 3 sigma outliers."""
    keep = ok & np.isfinite(x) & np.isfinite(y)
    for _ in range(5):
        cen = 0.5 * (BINS[1:] + BINS[:-1])
        med, sd = np.full(len(cen), np.nan), np.full(len(cen), np.nan)
        for i in range(len(cen)):
            k = keep & (x >= BINS[i]) & (x < BINS[i + 1])
            if k.sum() >= 15:
                med[i] = np.median(y[k])
                sd[i] = 1.4826 * np.median(np.abs(y[k] - med[i]))
        g = np.isfinite(med)
        fm = lambda z: np.interp(z, cen[g], med[g])
        fs = lambda z: np.interp(z, cen[g], sd[g])
        keep = ok & np.isfinite(x) & np.isfinite(y) & ((y - fm(x)) < 3 * fs(x))
    return fm, fs, cen[g], med[g], sd[g]


def classify(t, L12, L13):
    p = phot(t)
    x = p["bprp"]
    inside = (x >= BINS[0]) & (x <= BINS[-1])
    c12, c13 = p["w1"] - p["w2"], p["w1"] - p["w3"]
    ex12 = (c12 - L12[0](x)) / np.hypot(np.hypot(p["e1"], p["e2"]), L12[1](x))
    ex13 = (c13 - L13[0](x)) / np.hypot(np.hypot(p["e1"], np.nan_to_num(p["e3"], nan=0.3)), L13[1](x))
    w3_pred = p["w1"] - L13[0](x)
    decidable = inside & p["ok12"] & np.isfinite(w3_pred) & (w3_pred <= W3_LIM)
    disc13 = np.full(len(t), -1)                                     # -1: not classifiable
    measured = decidable & p["ok3"]
    disc13[measured] = (ex13[measured] > CUT).astype(int)
    unseen = decidable & ~p["det3"]                                  # photosphere would show, nothing seen
    disc13[unseen] = 0
    disc12 = np.full(len(t), -1)
    k = inside & p["ok12"] & np.isfinite(ex12)
    disc12[k] = (ex12[k] > CUT).astype(int)
    t["ex12"], t["ex13"], t["w3_pred"] = ex12, ex13, w3_pred
    t["disc13"], t["disc12"] = disc13, disc12
    return t


def validate(R):
    res = {"upper_sco": {}, "orion_spitzer": {}}
    log("\n== validation, Upper Sco: WISE classes against Luhman & Esplin 2020")
    sc = R["scocen"]
    lu = dv.ref("J/AJ/160/44/table5", "luhman2020_disks")
    dt = dv.st(lu, "DiskType")
    idx = dv.match(sc, lu["RAJ2000"], lu["DEJ2000"])
    pos, neg = np.isin(dt, list(dv.DISC)), np.isin(dt, list(dv.NODISC))
    full = np.isin(dt, ["full", "full?", "full or class I"])
    for name, flag in (("disc13 (W1-W3)", "disc13"), ("disc12 (W1-W2)", "disc12")):
        v = np.asarray(sc[flag])
        for tname, P in (("any disc", pos), ("full disc", full)):
            ok = (idx >= 0) & (P | neg)
            vv = v[idx[ok]]
            cl = vv >= 0
            Pk, Nk = P[ok] & cl, neg[ok] & cl
            tp, fp = int(np.sum(vv[Pk] == 1)), int(np.sum(vv[Nk] == 1))
            res["upper_sco"][f"{flag}_{tname.replace(' ', '_')}"] = dict(
                classifiable=int(cl.sum()), matched=int(ok.sum()), tp=tp, pos=int(Pk.sum()), fp=fp,
                neg=int(Nk.sum()), recall=tp / max(Pk.sum(), 1), precision=tp / max(tp + fp, 1))
            log(f"  {name:15s} vs {tname:9s}: classifiable {cl.sum():4d}/{ok.sum()}   recall {tp}/{Pk.sum()}"
                f" = {tp / max(Pk.sum(), 1):.2f}   false positives {fp}/{Nk.sum()} = {fp / max(Nk.sum(), 1):.3f}"
                f"   precision {tp / max(tp + fp, 1):.2f}")
    log("\n== validation, Orion clouds: WISE classes against Spitzer YSOs (Megeath et al. 2012)")
    orr = R["orion"]
    me = dv.ref("J/AJ/144/192/table4", "megeath2012_ysos")
    idx = dv.match(orr, me["RAJ2000"], me["DEJ2000"])
    sp = np.zeros(len(orr), bool)
    sp[idx[(idx >= 0) & (dv.st(me, "Cl")[np.arange(len(me))] == "D")]] = True
    s = dv.sky(orr)
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    mc = SkyCoord(np.asarray(me["RAJ2000"]).astype(str), np.asarray(me["DEJ2000"]).astype(str),
                  unit=(u.hourangle, u.deg)) if np.asarray(me["RAJ2000"]).dtype.kind in "US" else \
        SkyCoord(np.asarray(me["RAJ2000"], float) * u.deg, np.asarray(me["DEJ2000"], float) * u.deg)
    _, sep, _ = s.match_to_catalog_sky(mc)
    area = sep < 0.25 * u.deg                                        # inside the surveyed clouds (proxy)
    for name, flag in (("disc13 (W1-W3)", "disc13"), ("disc12 (W1-W2)", "disc12")):
        v = np.asarray(orr[flag])
        k = area & (v >= 0)
        tp, fn = int(np.sum(k & sp & (v == 1))), int(np.sum(k & sp & (v == 0)))
        extra = int(np.sum(k & ~sp & (v == 1)))
        res["orion_spitzer"][flag] = dict(classifiable_in_area=int(k.sum()), recovered=tp, spitzer_discs=tp + fn,
                                          wise_only=extra)
        log(f"  {name:15s}: in the Spitzer area and classifiable {k.sum():4d}; Spitzer discs recovered "
            f"{tp}/{tp + fn}; WISE discs without a Spitzer counterpart {extra}")
    return res


def main():
    R = regions()
    allp = [phot(t) for t in R.values()]
    x = np.concatenate([p["bprp"] for p in allp])
    ok = np.concatenate([p["ok12"] for p in allp])
    ok3 = np.concatenate([p["ok12"] & p["ok3"] for p in allp])
    L12 = locus(x, np.concatenate([p["w1"] - p["w2"] for p in allp]), ok)
    L13 = locus(x, np.concatenate([p["w1"] - p["w3"] for p in allp]), ok3)
    log("photospheric locus (BP-RP: W1-W2 / W1-W3, scatter):")
    for xi in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        log(f"  {xi:.1f}: {L12[0](xi):+.3f} ({L12[1](xi):.3f})   {L13[0](xi):+.3f} ({L13[1](xi):.3f})")
    summary = {}
    for reg in R:
        R[reg] = classify(R[reg], L12, L13)
        t = R[reg]
        d13, d12 = np.asarray(t["disc13"]), np.asarray(t["disc12"])
        log(f"{reg}: W1-W3 classifiable {np.sum(d13 >= 0)} -> discs {np.sum(d13 == 1)} "
            f"({np.mean(d13[d13 >= 0] == 1):.3f});   W1-W2 classifiable {np.sum(d12 >= 0)} -> "
            f"strong discs {np.sum(d12 == 1)} ({np.mean(d12[d12 >= 0] == 1):.3f})")
        summary[reg] = dict(n=int(len(t)), with_allwise=int(np.sum(np.isfinite(dv.fl(t, "w1mpro")))),
                            classifiable13=int(np.sum(d13 >= 0)), discs13=int(np.sum(d13 == 1)),
                            classifiable12=int(np.sum(d12 >= 0)), discs12=int(np.sum(d12 == 1)))
        keep = ["dr4_source_id", "dr3_source_id", "bp_rp", "w1mpro", "w2mpro", "w3mpro", "ex12", "ex13",
                "w3_pred", "disc13", "disc12"]
        t[keep].write(data(f"wise_discs_{reg}.ecsv"), format="ascii.ecsv", overwrite=True)
    summary["validation"] = validate(R)
    summary.update(cut_sigma=CUT, w3_limit=W3_LIM)
    import json
    from lodestar.paths import DATA
    (DATA / "results_wise_discs.json").write_text(json.dumps(summary, indent=2))
    log(f"wrote {DATA / 'results_wise_discs.json'}")


if __name__ == "__main__":
    main()
