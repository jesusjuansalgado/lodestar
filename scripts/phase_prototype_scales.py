"""Reference-scale scan for the phase-space prototype: the coupling statistic within each group with a
single reference pool of 200 or of 800 sky neighbours, and with the full ladder (both pools, as in
phase_prototype.py), with the flow kept and removed; nulls with the full ladder. Each run keeps the
sky-neighbour ladder k = 8, 16, 32 and corrects for the scales it uses. Needs
data/phase_prototype_orion.ecsv from phase_prototype.py.

    python scripts/phase_prototype_scales.py   -> data/results_phase_prototype_scales.json
"""
import json

import numpy as np
from astropy.table import Table

import phase_prototype as pp
from lodestar.paths import DATA, data

t = Table.read(data("phase_prototype_orion.ecsv"))
g = np.asarray(t["grp_all"]).astype(str)
vc = np.ma.filled(np.ma.asarray(t["vcomp"]).astype(str), "")
P = np.column_stack([t["px"], t["py"]]).astype(float)
V = np.column_stack([t["vx"], t["vy"]]).astype(float)
gid = np.unique(g, return_inverse=True)[1]
cls = {"cold": np.char.endswith(vc, "|cold"), "25Ori warm": np.isin(vc, ["25 Ori/OB1a|mid", "25 Ori/OB1a|hot"]),
       "ONC warm": np.isin(vc, ["ONC|mid", "ONC|hot"]), "sigOri warm": vc == "$\\sigma$ Ori|hot",
       "lamOri": vc == "$\\lambda$ Ori|single", "field": g == "field"}
rng = np.random.default_rng(5)
out = {}
print(f"{'pools':>9s} {'flow':>8s}" + "".join(f"{k:>12s}" for k in cls))
for pools in ((200,), (800,), (200, 800)):
    for res in (False, True):
        _, _, det = pp.coupling(P, V, residual=res, same=gid, pools=pools)
        tag = "+".join(map(str, pools))
        out[f"{tag}_{'res' if res else 'raw'}"] = {k: [int(det[s].sum()), int(s.sum())] for k, s in cls.items()}
        print(f"{tag:>9s} {'removed' if res else 'kept':>8s}" + "".join(f"{100 * det[s].mean():11.1f}%" for s in cls.values()))
for label in ("gaussian", "shuffled"):
    Vn = V.copy()
    for gg in np.unique(g):
        k = np.flatnonzero(g == gg)
        if label == "shuffled":
            Vn[k] = V[rng.permutation(k)]
        else:
            mu = np.median(V[k], 0)
            Vn[k] = mu + rng.standard_normal((len(k), 2)) * (1.4826 * np.median(np.abs(V[k] - mu), 0))
    for res in (False, True):
        _, _, d = pp.coupling(P, Vn, residual=res, same=gid)
        out[f"null_{label}_{'res' if res else 'raw'}"] = int(d.sum())
        print(f"null {label:9s} pools 200+800, flow {'removed' if res else 'kept'}: {d.sum()} of {len(P)}")
(DATA / "results_phase_prototype_scales.json").write_text(json.dumps(out, indent=1))
