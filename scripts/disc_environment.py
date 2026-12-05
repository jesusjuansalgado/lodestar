"""
Young-star accretion against local density: step 1, the cross-match.

Question: do disc and accretion indicators of young stars depend on their
local environment, and can stellar density (dynamical encounters) be told
apart from far-ultraviolet irradiation (external photoevaporation)? Sco-Cen has
few massive stars and weak FUV, Orion strong FUV, so the two regions separate
the mechanisms.

This step takes the DR3/DR4 common samples of the paper (dr4_compare:
9 111 Sco-Cen and 4 870 Orion stars), computes each star's DR4 local contrast
Lambda* and detection with the paper's configuration, and joins the Gaia DR4
accretion indicators by DR4 source_id from the ESA archive:

  vari_yso               variability of classified YSOs; colour_label FA =
                         fluctuating accretion, CI = colour-independent, SB =
                         short brightening (Audard et al. 2026)
  vari_classifier_result prob_yso of each variability classifier (max kept),
                         i.e. whether and how confidently a star is a YSO
  ap_emission            ESP-ELS class (T Tauri / Herbig probabilities) and the
                         ESP-CS mass-accretion rate and Ca II activity index

    python scripts/disc_environment.py
    -> data/disc_env_scocen.ecsv, data/disc_env_orion.ecsv
"""
import io
import time
import warnings

import numpy as np
import requests
from astropy.io.votable import from_table, writeto
from astropy.table import Table, join, unique

from lodestar import lodestar
from lodestar.paths import data

import dr4_compare as dc

warnings.filterwarnings("ignore")
ESA = "https://gea.esac.esa.int/tap-server/tap/sync"

QUERIES = {
    "yso": "SELECT u.sid AS dr4_source_id, y.colour_label, y.periodicity_asymmetry_class_g, "
           "y.amplitude_g, y.timescale_g, y.periodicity_index_g, y.asymmetry_index_g, "
           "y.slope_gvs_g_rp, y.correlation_gvs_g_rp "
           "FROM tap_upload.ids AS u JOIN gaiadr4.vari_yso AS y ON y.source_id = u.sid",
    "cls": "SELECT u.sid AS dr4_source_id, c.classifier_name, c.classifier_best_class_name, c.prob_yso "
           "FROM tap_upload.ids AS u JOIN gaiadr4.vari_classifier_result AS c ON c.source_id = u.sid",
    "ems": "SELECT u.sid AS dr4_source_id, e.classlabel_espels, e.classprob_espels_ttauristar, "
           "e.classprob_espels_herbigstar, e.massaccrrate_espcs, e.massaccrrate_espcs_lower, "
           "e.massaccrrate_espcs_upper, e.activityindex, e.activityindex_uncertainty, e.teff_espcs "
           "FROM tap_upload.ids AS u JOIN gaiadr4.ap_emission AS e ON e.source_id = u.sid",
}


def log(*a):
    print(*a, flush=True)


def tap(adql, ids, tries=6):
    buf = io.BytesIO()
    writeto(from_table(Table({"sid": np.asarray(ids, np.int64)})), buf)
    for i in range(tries):
        try:
            r = requests.post(ESA, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable",
                                         "UPLOAD": "ids,param:ids", "QUERY": adql},
                              files={"ids": ("ids.xml", buf.getvalue())}, timeout=600)
            if r.status_code == 200:
                from astropy.io.votable import parse_single_table
                return parse_single_table(io.BytesIO(r.content)).to_table()
            log(f"   http {r.status_code}: {r.text[:120]}")
        except Exception as e:                      # noqa: BLE001 -- network retry
            log(f"   retry: {str(e)[:100]}")
        time.sleep(15 * (i + 1))
    raise RuntimeError("ESA TAP: gave up")


def fetch(name, ids, chunk=3000):
    parts = [tap(QUERIES[name], ids[i:i + chunk]) for i in range(0, len(ids), chunk)]
    parts = [p for p in parts if len(p)]
    from astropy.table import vstack
    return vstack(parts) if parts else Table()


def samples():
    """Per region: DR4 source_id, DR4 position, Lambda*, detection, group, G."""
    out = {}
    S = dc.load_scocen()
    r = lodestar(S["XYZ4"], k=dc.K, k_bg=dc.KBG["Sco-Cen"], q=0.01, qref=dc.QREF)
    out["scocen"] = Table({"dr4_source_id": np.asarray(S["t"]["dr4_source_id"], np.int64),
                           "X": S["XYZ4"][:, 0], "Y": S["XYZ4"][:, 1], "Z": S["XYZ4"][:, 2],
                           "lam4": r.Lambda_star, "det4": r.any_detected, "group": S["groups"],
                           "G": S["G"], "bp_rp": np.asarray(S["t"]["bp_rp"], float)})
    t, ok3, ok4 = dc.load_orion()
    both = ok3 & ok4 & ~t.meta["moved"]
    f = lambda c: np.asarray(t[f"{c}_4"], float)[both]
    X = dc.unit_vec(np.radians(f("l")), np.radians(f("b"))) * (1000 / f("parallax"))[:, None]
    r = lodestar(X, k=dc.K, k_bg=dc.KBG["Orion"], q=0.01, qref=dc.QREF)
    grp, names = dc.orion_groups(X, r.any_detected, np.ones(len(X)))
    out["orion"] = Table({"dr4_source_id": np.asarray(t["dr4_source_id"], np.int64)[both],
                          "X": X[:, 0], "Y": X[:, 1], "Z": X[:, 2],
                          "lam4": r.Lambda_star, "det4": r.any_detected,
                          "group": np.array([names.get(g, "field" if g == "field" else "other") for g in grp]),
                          "G": f("phot_g_mean_mag"), "bp_rp": np.full(both.sum(), np.nan)})
    return out


def main():
    for reg, s in samples().items():
        ids = np.asarray(s["dr4_source_id"])
        log(f"== {reg}: {len(s)} stars, {int(np.sum(s['det4']))} detected at DR4")
        yso = fetch("yso", ids)
        cls = fetch("cls", ids)
        ems = fetch("ems", ids)
        m = s.copy()
        if len(cls):
            cls.sort(["dr4_source_id", "prob_yso"], reverse=True)
            best = unique(cls, keys="dr4_source_id", keep="first")
            best = best[["dr4_source_id", "prob_yso", "classifier_best_class_name"]]
            m = join(m, best, keys="dr4_source_id", join_type="left")
        for extra in (yso, ems):
            if len(extra):
                m = join(m, unique(extra, keys="dr4_source_id"), keys="dr4_source_id", join_type="left")
        m.write(data(f"disc_env_{reg}.ecsv"), format="ascii.ecsv", overwrite=True)
        summarise(reg, m)


def col(m, c):
    return np.ma.filled(np.ma.asarray(m[c]), np.nan) if c in m.colnames else np.full(len(m), np.nan)


def summarise(reg, m):
    det = np.asarray(m["det4"], bool)
    has = lambda c: (~np.ma.getmaskarray(m[c])) if c in m.colnames else np.zeros(len(m), bool)
    cls, yso, ems = has("prob_yso"), has("colour_label"), has("classlabel_espels")
    pyso = col(m, "prob_yso")
    acc = np.isfinite(col(m, "massaccrrate_espcs"))
    tts = col(m, "classprob_espels_ttauristar") > 0.5
    log(f"   classified as variable (any classifier): {cls.sum()}   prob_yso > 0.5: {(pyso > 0.5).sum()}")
    log(f"   in vari_yso: {yso.sum()}   in ap_emission: {ems.sum()}   with an accretion rate: {acc.sum()}"
        f"   T Tauri prob > 0.5: {tts.sum()}")
    if yso.any():
        lab = np.asarray(m["colour_label"]).astype(str)
        for L in sorted(set(lab[yso])):
            k = yso & (lab == L)
            log(f"     colour_label {L:6s}: {k.sum():5d}   of which detected (Lambda): {(k & det).sum()}")
    for name, k in (("vari_yso", yso), ("accretion rate", acc), ("T Tauri", tts)):
        log(f"   {name:15s} detected {np.sum(k & det):5d}  not detected {np.sum(k & ~det):5d}")
    g = np.asarray(m["group"]).astype(str)
    rows = []
    for gg in sorted(set(g)):
        k = g == gg
        rows.append((int((k & yso).sum()), int((k & acc).sum()), int(k.sum()), gg))
    log("   per group (vari_yso / accretion rate / N), richest in YSO first:")
    for a, b, n, gg in sorted(rows, reverse=True)[:12]:
        log(f"     {gg:28s} {a:5d} {b:5d} {n:6d}")


if __name__ == "__main__":
    main()
