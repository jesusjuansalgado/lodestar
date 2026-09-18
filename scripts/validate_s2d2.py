"""
Check that baselines.s2d2 reproduces S2D2's own SFRegion2D / SFRegion3D.

S2D2's classes build a dense distance matrix and compute Q with a pure-Python
MST that is roughly O(N^3), so they are only usable on small samples. On a
sample small enough for both, every intermediate quantity and every label must
agree; the vectorised version is then used at the sizes the comparison needs.

    S2D2_PATH=/path/to/S2D2 python scripts/validate_s2d2.py
"""
import os
import sys
import time

import numpy as np

import baselines as B

sys.path.insert(0, os.environ["S2D2_PATH"])
from clases import SFRegion2D, SFRegion3D          # S2D2's own classes

rng = np.random.default_rng(12)
ok = True
for D, cls in ((2, SFRegion2D), (3, SFRegion3D)):
    cen = rng.uniform(20, 80, (4, D))
    X = np.vstack([rng.normal(c, 1.5, (40, D)) for c in cen] +
                  [rng.uniform(0, 100, (240, D))])

    t0 = time.time()
    ref = cls(X, "X Y") if D == 2 else cls(X, "X Y Z")
    ref.calculateRho(); ref.calculateEps(); ref.setSignif(99.85)
    ref.calculateNmin(); ref.detectStructs()
    t_ref = time.time() - t0

    t0 = time.time()
    ours = B.s2d2(X, force=True)
    t_ours = time.time() - t0

    same_labels = np.array_equal(ref.db.labels_, ours["labels"])
    rows = [("Q", ref.q, B.q_parameter(X)), ("rho", ref.rho, ours["rho"]),
            ("eps", ref.eps, ours["eps"]), ("Nmin", ref.Nmin, ours["nmin"])]
    print(f"{D}D  N={len(X)}   S2D2 class {t_ref:6.1f} s   vectorised {t_ours:5.2f} s")
    for name, a, b in rows:
        rel = abs(a - b) / max(abs(a), 1e-300)
        good = rel < 1e-9
        ok &= good
        print(f"    {name:5s} S2D2 {a:14.9g}   ours {b:14.9g}   rel.diff {rel:.1e}"
              f"   {'OK' if good else 'MISMATCH'}")
    ok &= same_labels
    print(f"    labels identical: {same_labels}   "
          f"({(ref.db.labels_ >= 0).sum()} stars in {len(set(ref.db.labels_)) - 1} NESTs)")
    print()
print("VALIDATION", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
