"""
How should the four scales be combined into one decision per object?

lodestar() runs BH separately at each k and reports any_detected = OR over
scales, so the per-object multiplicity across the ladder is not controlled.
This compares four rules on repeated Poisson nulls and on the benchmarks:

  OR       current default: BH per scale, detected at any scale
  Bonf     p* = min(1, n_k * min_k p), then one BH over objects
  Fisher   combine_scales (Fisher + Brown, calibrated on a matched Poisson
           field), then one BH over objects
  joint    one BH over all n * n_k tests, detected if any test is rejected

    python scripts/scale_combination.py
"""
import json
import warnings

import numpy as np

import baselines as B
from compare_methods import (poisson2d, ramp2d, clusters2d, bench3d, matched_gap)
from lodestar import lodestar, combine_scales, benjamini_hochberg
from lodestar.paths import DATA, data

warnings.filterwarnings("ignore")
K, Q = (4, 8, 16, 32), 0.01
_NULL_CACHE = {}


def rules(X, k_bg):
    res = lodestar(X, k=K, k_bg=k_bg, q=Q, qref=0.75)
    p = res.p
    n, nk = p.shape
    out = {"OR": res.any_detected}
    out["Bonf"] = benjamini_hochberg(np.minimum(1.0, nk * p.min(1)), Q)
    key = (n, X.shape[1], k_bg)
    if key not in _NULL_CACHE:
        Y = np.random.default_rng(99).uniform(0, 1, (n, X.shape[1]))
        _NULL_CACHE[key] = lodestar(Y, k=K, k_bg=k_bg, qref=0.75).p
    pc, _ = combine_scales(p, _null_p=_NULL_CACHE[key])
    out["Fisher"] = benjamini_hochberg(pc, Q)
    out["joint"] = benjamini_hochberg(p.ravel(), Q).reshape(n, nk).any(1)
    return out


def main():
    J = {}
    print("NULLS -- discoveries per realisation (target: none in >99% of realisations)")
    print(f"  {'field':22s} {'real.':>5s} " + "".join(f"{r:>18s}" for r in ("OR", "Bonf", "Fisher", "joint")))
    for tag, D, n, k_bg, nreal in [("2D n=2000", 2, 2000, 400, 20),
                                   ("2D n=8000", 2, 8000, 400, 20),
                                   ("2D n=32000", 2, 32000, 400, 10),
                                   ("3D n=13103", 3, 13103, 4000, 5)]:
        counts = {r: [] for r in ("OR", "Bonf", "Fisher", "joint")}
        for s in range(nreal):
            X = np.random.default_rng(5000 + 97 * n + s).uniform(0, 100, (n, D))
            for r, f in rules(X, k_bg).items():
                counts[r].append(int(f.sum()))
        J[tag] = {r: dict(mean=float(np.mean(c)), max=int(np.max(c)),
                          frac_any=float(np.mean(np.array(c) > 0))) for r, c in counts.items()}
        print(f"  {tag:22s} {nreal:5d} " + "".join(
            f"   {np.mean(c):5.1f} ({100*np.mean(np.array(c)>0):3.0f}% any)" for c in counts.values()))

    print("\nRECOVERY -- F1 (completeness / purity)")
    for tag, gen, k_bg, seeds in [("2D clusters, uniform", "u", 400, range(3000, 3003)),
                                  ("2D clusters, ramp", "r", 400, range(4000, 4003)),
                                  ("3D Sco-Cen-like", "3", 4000, range(300, 304))]:
        sc = {r: [] for r in ("OR", "Bonf", "Fisher", "joint")}
        for s in seeds:
            if gen == "3":
                X, truth, _ = bench3d(s)
            else:
                X, truth = clusters2d(np.random.default_rng(s), poisson2d if gen == "u" else ramp2d)
            for r, f in rules(X, k_bg).items():
                sc[r].append(B.score(f, truth))
        J[tag] = {r: {k: float(np.mean([x[k] for x in v])) for k in ("completeness", "purity", "f1")}
                  for r, v in sc.items()}
        print(f"  {tag:22s} " + "".join(
            f"   {100*J[tag][r]['f1']:5.1f} ({100*J[tag][r]['completeness']:4.1f}/{100*J[tag][r]['purity']:4.1f})"
            for r in sc))

    print("\nCARINA -- NW/SE gap, raw -> density-matched")
    from astropy.table import Table
    from lodestar.carina import nw_se_masks, local_surface_density
    t = Table.read(data("kuhn_carina_Ipos.ecsv"))
    xy = np.column_stack([t["x_pc"], t["y_pc"]]).astype(float)
    nw, se = nw_se_masks(np.asarray(t["RAJ2000"], float), np.asarray(t["DEJ2000"], float))
    dens = local_surface_density(xy, k=10)
    J["carina"] = {}
    for r, f in rules(xy, 800).items():
        g = matched_gap(f, nw, se, dens)
        J["carina"][r] = dict(g, all=100 * f.mean())
        print(f"  {r:7s} all {100*f.mean():5.1f}%   NW {g['nw']:5.1f}%  SE {g['se']:5.1f}%"
              f"   raw {g['raw']:+6.1f} -> matched {g['matched']:+6.1f}")
    (DATA / "results_scales.json").write_text(json.dumps(J, indent=2))
    print("\nwrote data/results_scales.json")


if __name__ == "__main__":
    main()
