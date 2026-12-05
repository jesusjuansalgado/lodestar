"""
Young-star discs against local density: step 7, age and the extinction bias.

After blending and the WISE background were ruled out (disc_robustness.py),
the Orion signal -- discs commoner at lower Lambda* within named groups --
still tracks the cloud side of each group and vanishes inside 2 x 2 deg
cells. Two explanations remain, tested here on the isolated stars.

  age        A pre-main-sequence star fades as it ages, so at fixed intrinsic
             colour a brighter star is younger. The proxy dM is the
             extinction-corrected absolute G minus the region's median
             sequence at the same intrinsic BP-RP (negative = brighter =
             younger); extinction and reddening per star are GSP-Phot's
             (gaiadr4.ap_xp, cached in data/apxp_{region}.ecsv). GSP-Phot's
             own age (not calibrated for pre-main-sequence stars) is a second
             proxy. The density test is rerun with an age-tercile stratum and
             within each age tercile.

  extinction Stars behind or inside a cloud drop out of a magnitude-limited
             sample, which lowers Lambda* on the cloud side. Lambda* is
             recomputed from the stars that would pass the selection at any
             extinction in the sample (intrinsically bright enough), and the
             test is rerun with it.

    python scripts/disc_age.py   -> data/results_disc_age.json
"""
import io
import json
import time
import warnings
from pathlib import Path

import numpy as np
import requests
from astropy.io.votable import from_table, parse_single_table, writeto
from astropy.table import Table, join, vstack

from lodestar import lodestar
from lodestar.paths import DATA, data

import disc_density as dd
import disc_robustness as dr
import dr4_compare as dc

warnings.filterwarnings("ignore")
ESA = "https://gea.esac.esa.int/tap-server/tap/sync"
CBIN = 0.1


def log(*a):
    print(*a, flush=True)


def apxp(reg, ids):
    f = Path(data(f"apxp_{reg}.ecsv"))
    if f.exists():
        return Table.read(f)
    adql = ("SELECT u.sid AS dr4_source_id, a.ag_gspphot, a.ebpminrp_gspphot, a.age_gspphot "
            "FROM tap_upload.ids AS u JOIN gaiadr4.ap_xp AS a ON a.source_id = u.sid")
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
                log(f"   http {r.status_code}, retrying")
            except Exception as e:                  # noqa: BLE001 -- network retry
                log(f"   retry: {str(e)[:80]}")
            time.sleep(20 * (k + 1))
        else:
            raise RuntimeError("ESA TAP: gave up on ap_xp")
    t = vstack([p for p in parts if len(p)])
    t.write(f, format="ascii.ecsv", overwrite=True)
    return t


def fl(t, c):
    return np.ma.filled(np.ma.asarray(t[c]).astype(float), np.nan)


def add_age(t, reg, bp_rp):
    """Attach intrinsic colour, absolute G and the age proxy dM to t (bp_rp aligned with t)."""
    a = apxp(reg, np.unique(np.asarray(t["dr4_source_id"], np.int64)))
    t = join(t, a, keys="dr4_source_id", join_type="left")
    X, Y, Z = (np.asarray(t[c], float) for c in "XYZ")
    d = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    c0 = np.asarray(t[bp_rp], float) - fl(t, "ebpminrp_gspphot")
    M0 = np.asarray(t["G"], float) - fl(t, "ag_gspphot") - 5 * np.log10(d / 10)
    ok = np.isfinite(c0) & np.isfinite(M0)
    edges = np.arange(np.nanmin(c0[ok]), np.nanmax(c0[ok]) + CBIN, CBIN)
    cen, med = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = ok & (c0 >= lo) & (c0 < hi)
        if k.sum() >= 15:
            cen.append(0.5 * (lo + hi)); med.append(np.median(M0[k]))
    t["c0"], t["M0"] = c0, M0
    t["dM"] = np.where(ok, M0 - np.interp(c0, cen, med), np.nan)
    return t


def stratified(name, s, proxy, extra_note=""):
    v = np.asarray(s[proxy], float)
    ok = np.isfinite(v)
    ter = np.digitize(v, np.nanpercentile(v[ok], [33.3, 66.7])).astype(str)
    lab, keep = dd.strata(s, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS)
    lab = np.char.add(np.char.add(lab, "|age"), ter)
    k2 = np.zeros(len(s), bool)
    for L in np.unique(lab[keep & ok]):
        m = keep & ok & (lab == L)
        if m.sum() >= 10 and 0 < s["disc"][m].sum() < m.sum():
            k2 |= m
    return dd.test(f"{name}, named group x colour x G x {proxy} tercile{extra_note}", s, lab, k2)


def main():
    out = {}
    S = {reg: dr.with_neighbours(reg) for reg in ("orion", "scocen")}
    iso = {reg: s[np.asarray(s["n_nb"]) == 0] for reg, s in S.items()}
    o = add_age(iso["orion"], "orion", "bp_rp")
    has = np.isfinite(np.asarray(o["dM"], float))
    log(f"Orion isolated: {len(o)} stars, {has.sum()} with a GSP-Phot extinction and an age proxy")

    disc = np.asarray(o["disc"], int)
    dM = np.asarray(o["dM"], float)
    lam = np.asarray(o["lam4"], float)
    g = np.asarray(o["group"]).astype(str)
    named = ~np.isin(g, list(dd.ORI_NOT_GROUPS))
    from scipy.stats import spearmanr
    ter = np.digitize(dM, np.nanpercentile(dM[has], [33.3, 66.7]))
    rates = [float(disc[has & (ter == i)].mean()) for i in range(3)]
    rl, rv = [], []
    for gg in np.unique(g[named & has]):
        k = named & has & (g == gg)
        rl.append(lam[k] - lam[k].mean()); rv.append(dM[k] - dM[k].mean())
    rho = spearmanr(np.concatenate(rl), np.concatenate(rv))
    log(f"   disc rate, youngest / middle / oldest tercile of dM: {rates[0]:.3f} / {rates[1]:.3f} / {rates[2]:.3f}")
    log(f"   Lambda* vs dM within named groups: Spearman {rho.statistic:+.3f} (p={rho.pvalue:.2g})"
        f"  (positive: denser parts are older)")
    out["age_proxy"] = dict(n=int(has.sum()), disc_rate_by_age_tercile=rates,
                            spearman_lambda_dM_within_groups=float(rho.statistic), p=float(rho.pvalue))

    oa = o[has]
    out["orion_age_strata"] = stratified("Orion, isolated", oa, "dM")
    out["orion_gspphot_age_strata"] = stratified("Orion, isolated", oa[np.isfinite(fl(oa, "age_gspphot"))],
                                                 "age_gspphot")
    terc = np.digitize(np.asarray(oa["dM"], float), np.nanpercentile(np.asarray(oa["dM"], float), [33.3, 66.7]))
    for i, nm in enumerate(("youngest", "middle", "oldest")):
        sub = oa[terc == i]
        out[f"orion_{nm}_tercile"] = dd.test(f"Orion, isolated, {nm} third by dM, named group x colour x G",
                                             sub, *dd.strata(sub, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS))

    # extinction bias in Lambda*: recompute it from an extinction-complete subsample
    full = Table.read(data("disc_env_orion.ecsv"))
    m4 = Table.read(data("orion_dr4_match.ecsv"))["dr4_source_id", "bp_rp"]
    full.remove_column("bp_rp")
    full = add_age(join(full, m4, keys="dr4_source_id"), "orion", "bp_rp")
    ag = fl(full, "ag_gspphot")
    X, Y, Z = (np.asarray(full[c], float) for c in "XYZ")
    dmod = 5 * np.log10(np.sqrt(X ** 2 + Y ** 2 + Z ** 2) / 10)
    G = np.asarray(full["G"], float)
    glim = np.nanpercentile(G, 98)
    mlim = glim - np.nanpercentile(ag, 95) - np.nanmax(dmod)
    comp = np.isfinite(full["M0"]) & (np.asarray(full["M0"], float) < mlim)
    log(f"\nextinction-complete subsample: G limit {glim:.2f} (98th percentile), A_G 95th percentile "
        f"{np.nanpercentile(ag, 95):.2f}, -> M_G0 < {mlim:.2f}: {comp.sum()} of {len(full)} stars")
    Xc = np.column_stack([X, Y, Z])[comp]
    r = lodestar(Xc, k=dc.K, k_bg=min(dc.KBG["Orion"], int(0.8 * comp.sum())), q=0.01, qref=dc.QREF)
    lc = Table({"dr4_source_id": np.asarray(full["dr4_source_id"], np.int64)[comp], "lam_c": r.Lambda_star})
    oc = join(o, lc, keys="dr4_source_id")
    from scipy.stats import spearmanr as sp2
    a0 = np.asarray(oc["ag_gspphot"], float)
    okc = np.isfinite(a0)
    log(f"   stars in both: {len(oc)};  Spearman(Lambda*_complete - Lambda*, A_G) = "
        f"{sp2(np.asarray(oc['lam_c']) - np.asarray(oc['lam4']), a0, nan_policy='omit').statistic:+.3f}")
    oc["lam4"] = oc["lam_c"]
    out["orion_lambda_complete"] = dd.test("Orion, isolated, Lambda* from the extinction-complete sample, "
                                           "named group x colour x G", oc,
                                           *dd.strata(oc, gbins=dd.GBINS, drop=dd.ORI_NOT_GROUPS))
    out["lambda_complete"] = dict(g_limit=float(glim), ag95=float(np.nanpercentile(ag, 95)), m_limit=float(mlim),
                                  n_complete=int(comp.sum()), k_bg=int(min(dc.KBG["Orion"], int(0.8 * comp.sum()))))
    (DATA / "results_disc_age.json").write_text(json.dumps(out, indent=2))
    log(f"\nwrote {DATA / 'results_disc_age.json'}")


if __name__ == "__main__":
    main()
