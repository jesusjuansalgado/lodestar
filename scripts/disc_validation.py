"""
Young-star accretion against local density: step 2, validating the DR4
accretion indicators against published ground truth.

Step 1 (disc_environment.py) joined, for the Sco-Cen and Orion samples, the
Gaia DR4 indicators: vari_yso variability classes (FA = fluctuating
accretion), the ESP-ELS T Tauri class and the ESP-CS mass-accretion rate and
Ca II activity index. Before any of them is used against Lambda*, each is
tested here against independent measurements:

  Upper Sco  Luhman & Esplin 2020 (AJ 160, 44; VizieR J/AJ/160/44, table 5):
             infrared-excess disc classes. Truth: full / transitional /
             evolved disc against class III (no disc); debris-like and
             uncertain classes are left out.
  ONC        Manara et al. 2012 (ApJ 755, 154; J/ApJ/755/154): HST mass-
             accretion rates (log Mdot) for 730 stars.
  Lupus      Alcala et al. 2017 (A&A 600, A20; J/A+A/600/A20): X-shooter
             accretion rates; upper limits mark non-accretors.

The reference tables come from VizieR's CfA mirror and are cached in data/.
Stars are matched by position within 1.5 arcsec (DR4 positions recovered from
the stored heliocentric XYZ).

    python scripts/disc_validation.py
"""
import io
import warnings
from pathlib import Path

import numpy as np
import requests
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.io.votable import parse_single_table
from astropy.table import Table
from scipy.stats import mannwhitneyu, spearmanr

from lodestar.paths import data

warnings.filterwarnings("ignore")
VIZ = "https://vizier.cfa.harvard.edu/viz-bin/votable"
MATCH = 1.5 * u.arcsec
DISC = {"full", "full?", "full or class I", "transitional", "evolved", "evolved?", "ev or trans"}
NODISC = {"III", "III?"}


def log(*a):
    print(*a, flush=True)


def ref(src, name):
    f = Path(data(f"ref_{name}.ecsv"))
    if f.exists():
        return Table.read(f)
    r = requests.get(VIZ, params={"-source": src, "-out.max": "unlimited", "-out.all": ""}, timeout=600)
    r.raise_for_status()
    t = parse_single_table(io.BytesIO(r.content)).to_table()
    t.write(f, format="ascii.ecsv", overwrite=True)
    return t


def fl(t, c):
    if c not in t.colnames:
        return np.full(len(t), np.nan)
    a = np.ma.asarray(t[c])
    try:
        return np.ma.filled(a.astype(float), np.nan)
    except (TypeError, ValueError):
        return np.full(len(t), np.nan)


def st(t, c):
    return np.ma.filled(np.ma.asarray(t[c]).astype(str), "") if c in t.colnames else np.full(len(t), "")


def sky(m):
    X, Y, Z = (np.asarray(m[c], float) for c in "XYZ")
    d = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    return SkyCoord(l=np.degrees(np.arctan2(Y, X)) * u.deg, b=np.degrees(np.arcsin(Z / d)) * u.deg,
                    frame="galactic").icrs


def match(m, ra, dec):
    """Index into m for each reference row (-1 if no counterpart within MATCH)."""
    ra, dec = np.asarray(ra), np.asarray(dec)
    if ra.dtype.kind in "US":                       # sexagesimal strings, as in some VizieR tables
        c = SkyCoord(ra.astype(str), dec.astype(str), unit=(u.hourangle, u.deg))
    else:
        c = SkyCoord(ra.astype(float) * u.deg, dec.astype(float) * u.deg)
    i, sep, _ = c.match_to_catalog_sky(sky(m))
    return np.where(sep < MATCH, i, -1)


def indicators(m):
    """Boolean / continuous DR4 indicators for every star of m."""
    lab = st(m, "colour_label")
    return {
        "FA variability": lab == "FA",
        "any YSO colour class": lab != "",
        "in vari_yso": np.isfinite(fl(m, "amplitude_g")),
        "prob_yso > 0.5": fl(m, "prob_yso") > 0.5,
        "ESP-ELS T Tauri": st(m, "classlabel_espels") == "TTauri",
    }, {
        "ESP-CS log Mdot": fl(m, "massaccrrate_espcs"),
        "Ca II activity index": fl(m, "activityindex"),
        "G amplitude": fl(m, "amplitude_g"),
    }


def auc(pos, neg):
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) < 5 or len(neg) < 5:
        return np.nan, len(pos), len(neg)
    return mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg)), len(pos), len(neg)


def binary_report(name, truth_pos, truth_neg, m, idx):
    """Truth labels on reference rows; idx maps them to rows of m."""
    ok = idx >= 0
    P, N = truth_pos & ok, truth_neg & ok
    log(f"  {name}: {ok.sum()} matched ({P.sum()} positive, {N.sum()} negative)")
    if P.sum() == 0 or N.sum() == 0:
        return {}
    b, c = indicators(m)
    out = {}
    log(f"    {'indicator':24s} {'flags pos':>10s} {'flags neg':>10s} {'precision':>10s} {'recall':>8s}")
    for k, v in b.items():
        tp, fp = int(v[idx[P]].sum()), int(v[idx[N]].sum())
        prec = tp / (tp + fp) if tp + fp else np.nan
        rec = tp / P.sum()
        out[k] = dict(tp=tp, fp=fp, pos=int(P.sum()), neg=int(N.sum()), precision=prec, recall=rec)
        log(f"    {k:24s} {tp:5d}/{P.sum():<4d} {fp:5d}/{N.sum():<4d} {prec:10.2f} {rec:8.2f}")
    for k, v in c.items():
        a, n1, n0 = auc(v[idx[P]], v[idx[N]])
        out[k] = dict(auc=a, n_pos=n1, n_neg=n0)
        log(f"    {k:24s} AUC {a:5.2f}  (with a value: {n1} positive, {n0} negative)")
    return out


def rate_report(name, ref_mdot, upper, m, idx):
    """Continuous truth: published log Mdot (upper = upper limit)."""
    ok = (idx >= 0) & np.isfinite(ref_mdot)
    log(f"  {name}: {ok.sum()} matched with a published accretion rate ({(ok & upper).sum()} upper limits)")
    _, c = indicators(m)
    e = c["ESP-CS log Mdot"][np.where(ok, idx, 0)]
    k = ok & ~upper & np.isfinite(e)
    out = dict(n=int(ok.sum()), n_espcs=int(k.sum()))
    if k.sum() >= 5:
        rho = spearmanr(ref_mdot[k], e[k])
        d = e[k] - ref_mdot[k]
        out.update(spearman=float(rho.statistic), p=float(rho.pvalue), median_diff=float(np.median(d)),
                   mad=float(1.4826 * np.median(np.abs(d - np.median(d)))))
        log(f"    ESP-CS vs published log Mdot: n={k.sum()}  Spearman {rho.statistic:+.2f} (p={rho.pvalue:.2g})"
            f"  ESP-CS - published: median {np.median(d):+.2f} dex, scatter {out['mad']:.2f} dex")
    else:
        log(f"    ESP-CS vs published log Mdot: only {k.sum()} stars with both -- no comparison")
    b, _ = indicators(m)
    hi = ok & ~upper & (ref_mdot > -9.0)
    lo = ok & (upper | (ref_mdot < -10.0))
    for kk in ("FA variability", "ESP-ELS T Tauri", "in vari_yso"):
        v = b[kk]
        log(f"    {kk:20s} among strong accretors (log Mdot > -9): {int(v[idx[hi]].sum())}/{hi.sum()}"
            f"   among weak or none (< -10 or limit): {int(v[idx[lo]].sum())}/{lo.sum()}")
    return out


def main():
    sc = Table.read(data("disc_env_scocen.ecsv"))
    orr = Table.read(data("disc_env_orion.ecsv"))

    log("== Upper Sco: DR4 indicators against infrared-excess discs (Luhman & Esplin 2020)")
    lu = ref("J/AJ/160/44/table5", "luhman2020_disks")
    dt = st(lu, "DiskType")
    idx = match(sc, lu["RAJ2000"], lu["DEJ2000"])
    res = {}
    res["upper_sco_any"] = binary_report("disc vs no disc", np.isin(dt, list(DISC)), np.isin(dt, list(NODISC)), sc, idx)
    full = np.isin(dt, ["full", "full?", "full or class I"])
    res["upper_sco_full"] = binary_report("full disc vs no disc", full, np.isin(dt, list(NODISC)), sc, idx)

    log("\n== ONC: DR4 indicators against HST accretion rates (Manara et al. 2012)")
    for tab in ("2cd", "dario"):
        o = ref(f"J/ApJ/755/154/{tab}", f"manara2012_{tab}")
        idx = match(orr, o["RAJ2000"], o["DEJ2000"])
        res[f"onc_{tab}"] = rate_report(f"Manara 2012 ({tab})", fl(o, "logMd1"), np.zeros(len(o), bool), orr, idx)

    log("\n== Lupus: DR4 indicators against X-shooter accretion rates (Alcala et al. 2017)")
    a = ref("J/A+A/600/A20/tablea23", "alcala2017_a23")
    c = ref("J/A+A/600/A20/table1", "alcala2017_t1")
    pos = {str(n): (r, d) for n, r, d in zip(c["Object"], c["RAJ2000"], c["DEJ2000"])}
    keep = np.array([str(n) in pos for n in a["Object"]])
    a = a[keep]
    idx = match(sc, np.array([pos[str(n)][0] for n in a["Object"]]),
                np.array([pos[str(n)][1] for n in a["Object"]]))
    res["lupus"] = rate_report("Alcala 2017 (stars with coordinates)", fl(a, "logdMacc_dt_B15_"),
                st(a, "l_logdMacc_dt_B15_") == "<", sc, idx)

    import json
    from lodestar.paths import DATA
    (DATA / "results_disc_validation.json").write_text(json.dumps(res, indent=2, default=float))
    log(f"wrote {DATA / 'results_disc_validation.json'}")


if __name__ == "__main__":
    main()
