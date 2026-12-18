"""
What the WISE disk flags contain, in the disk classes of Luhman & Esplin (2020) (science plan WP4, first step).

The disk census of the disk study (scripts/wise_discs.py) flags a star when its W1-W2 colour (disc12) or W1-W3
colour (disc13, only where the photosphere would be detected in W3) lies more than 4 sigma above the photospheric
locus at its Gaia BP-RP. In Upper Sco, Luhman & Esplin (2020, J/AJ/160/44, table 5) classify every member as
full, evolved, transitional, evolved or transitional, debris/evolved transitional, or class III, from Spitzer and
WISE excesses (the scheme of Luhman & Mamajek 2012 and Esplin et al. 2018). For the Sco-Cen stars matched to their
table, per class: how many are classifiable with each flag, how many are flagged (recall), and the class mix of the
flagged stars.

    python scripts/disc_classes.py   -> data/results_disc_classes.json
"""
import json
import warnings

import numpy as np
from astropy.table import Table, join

from lodestar.paths import DATA, data

import disc_validation as dv

warnings.filterwarnings("ignore")
CLASSES = {"full": ["full", "full?", "full or class I"], "evolved": ["evolved", "evolved?"],
           "transitional": ["transitional"], "evolved or transitional": ["ev or trans"],
           "debris/evolved transitional": ["debris/ev trans", "debris/ev trans?"], "class III": ["III", "III?"]}


def main():
    sc = join(Table.read(data("wise_discs_scocen.ecsv")),
              Table.read(data("disc_env_scocen.ecsv"))["dr4_source_id", "X", "Y", "Z"], keys="dr4_source_id")
    lu = dv.ref("J/AJ/160/44/table5", "luhman2020_disks")
    dt = dv.st(lu, "DiskType")
    idx = dv.match(sc, lu["RAJ2000"], lu["DEJ2000"])
    ok = idx >= 0
    out = {"matched": int(ok.sum())}
    for flag in ("disc12", "disc13"):
        v = np.asarray(sc[flag])[idx[ok]]
        d = dt[ok]
        rows = {}
        for name, labels in CLASSES.items():
            m = np.isin(d, labels)
            cl = m & (v >= 0)
            f = int(np.sum(v[m] == 1))
            rows[name] = dict(n=int(m.sum()), classifiable=int(cl.sum()), flagged=f,
                              recall=f / max(int(cl.sum()), 1))
        nf = sum(r["flagged"] for r in rows.values())
        for r in rows.values():
            r["share_of_flagged"] = r["flagged"] / max(nf, 1)
        out[flag] = dict(classes=rows, flagged_with_class=nf)
        print(f"== {flag}: {nf} flagged stars with a Luhman & Esplin class")
        for name, r in rows.items():
            print(f"  {name:28s} n {r['n']:4d}  classifiable {r['classifiable']:4d}  flagged {r['flagged']:4d}  "
                  f"recall {r['recall']:.2f}  share of flagged {r['share_of_flagged']:.2f}")
    (DATA / "results_disc_classes.json").write_text(json.dumps(out, indent=1))
    print("wrote data/results_disc_classes.json")


if __name__ == "__main__":
    main()
