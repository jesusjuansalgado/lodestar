"""
k_bg is the dial between a local and a global reference. Where should it sit?

Prediction: on the 3D benchmark -- smooth background everywhere below the
cluster densities -- F1 rises as the reference becomes more global; on the 2D
benchmark with clusters on a ramp, it falls, and the ramp itself starts
producing false detections.

    python scripts/kbg_dial.py        # -> data/results_kbg.json
"""
import json
import time
import warnings

import numpy as np

import baselines as B
from compare_methods import clusters2d, indicate_flags, ramp2d
from why_indicate_wins import K, gen3d
from lodestar import lodestar
from lodestar.paths import DATA

warnings.filterwarnings("ignore")
OUT = {"3d": {}, "2d": {}}


def f1_of(rows):
    c = np.mean([r["completeness"] for r in rows]); p = np.mean([r["purity"] for r in rows])
    return float(c), float(p), float(2 * c * p / (c + p))


t0 = time.time()
print("3D benchmark, N = 11170 (smooth background, strong clusters)", flush=True)
fields = [gen3d(s) for s in range(300, 304)]
for kb in (1000, 2000, 4000, 6000, 8000):
    c, p, f = f1_of([B.score(lodestar(X, k=tuple(K), k_bg=kb).any_detected, lab >= 0) for X, lab, _ in fields])
    OUT["3d"][str(kb)] = dict(frac=kb / 11170, completeness=c, purity=p, f1=f)
    print(f"  k_bg {kb:5d} ({kb/11170:4.2f} N): {100*c:5.1f}/{100*p:5.1f}  F1 {100*f:5.1f}", flush=True)
c, p, f = f1_of([B.score(indicate_flags(X), lab >= 0) for X, lab, _ in fields])
OUT["3d"]["INDICATE"] = dict(completeness=c, purity=p, f1=f)
print(f"  INDICATE (global)        : {100*c:5.1f}/{100*p:5.1f}  F1 {100*f:5.1f}", flush=True)

print("\n2D clusters on the ramp, N = 6720; and the bare ramp, N = 8000", flush=True)
cl = [clusters2d(np.random.default_rng(4000 + s), ramp2d) for s in range(3)]
rp = [ramp2d(8000, np.random.default_rng(2000 + s)) for s in range(10)]
for kb in (200, 400, 1000, 2000, 4000, 6000):
    c, p, f = f1_of([B.score(lodestar(X, k=tuple(K), k_bg=kb).any_detected, t) for X, t in cl])
    fp = [int(lodestar(X, k=tuple(K), k_bg=min(kb, 7999)).any_detected.sum()) for X in rp]
    OUT["2d"][str(kb)] = dict(frac=kb / 6720, completeness=c, purity=p, f1=f,
                              ramp_fields_any=int(np.sum(np.array(fp) > 0)), ramp_mean=float(np.mean(fp)))
    print(f"  k_bg {kb:5d} ({kb/6720:4.2f} N): {100*c:5.1f}/{100*p:5.1f}  F1 {100*f:5.1f}"
          f"   ramp: false detections in {OUT['2d'][str(kb)]['ramp_fields_any']}/10 fields"
          f" (mean {np.mean(fp):.1f} stars)", flush=True)
c, p, f = f1_of([B.score(indicate_flags(X), t) for X, t in cl])
fp = [float(100 * indicate_flags(X).mean()) for X in rp[:3]]
OUT["2d"]["INDICATE"] = dict(completeness=c, purity=p, f1=f, ramp_pct=float(np.mean(fp)))
print(f"  INDICATE (global)        : {100*c:5.1f}/{100*p:5.1f}  F1 {100*f:5.1f}   ramp: {np.mean(fp):.1f}% flagged", flush=True)
(DATA / "results_kbg.json").write_text(json.dumps(OUT, indent=2))
print(f"\nwrote data/results_kbg.json ({(time.time()-t0)/60:.1f} min)")
