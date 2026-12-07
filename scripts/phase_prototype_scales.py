"""Reference-scale scan for the phase-space prototype: the coupling statistic within each group with
pools of 50, 200 and 800 sky neighbours, and its nulls at 800. Needs data/phase_prototype_orion.ecsv
from phase_prototype.py. Note: pools of 50 fall below the 4 x m_v minimum and are skipped (all zero).

    python scripts/phase_prototype_scales.py   -> data/results_phase_prototype_scales.json
"""
import sys; sys.path.insert(0, __import__("os").path.dirname(__file__))
import json, numpy as np
from astropy.table import Table
import phase_prototype as pp
from lodestar.paths import data
t = Table.read(data("phase_prototype_orion.ecsv"))
g = np.asarray(t["grp_all"]).astype(str); vc = np.ma.filled(np.ma.asarray(t["vcomp"]).astype(str), "")
P = np.column_stack([t["px"], t["py"]]).astype(float); V = np.column_stack([t["vx"], t["vy"]]).astype(float)
gid = np.unique(g, return_inverse=True)[1]
cls = {"cold": np.char.endswith(vc, "|cold"), "25Ori warm": np.isin(vc, ["25 Ori/OB1a|mid", "25 Ori/OB1a|hot"]),
       "ONC warm": np.isin(vc, ["ONC|mid", "ONC|hot"]), "sigOri warm": vc == "$\\sigma$ Ori|hot",
       "lamOri": vc == "$\\lambda$ Ori|single", "field": g == "field"}
rng = np.random.default_rng(5)
out = {}
print(f"{'pool':>5s} {'flow':>8s}" + "".join(f"{k:>12s}" for k in cls))
for M in (50, 200, 800):
    pp.M_POOL = M
    for res in (False, True):
        c, p, det = pp.coupling(P, V, residual=res, same=gid)
        out[f"{M}_{'res' if res else 'raw'}"] = {k: [int(det[s].sum()), int(s.sum())] for k, s in cls.items()}
        print(f"{M:5d} {'removed' if res else 'kept':>8s}" + "".join(f"{100 * det[s].mean():11.1f}%" for s in cls.values()))
# nulls at the largest pool
pp.M_POOL = 800
for label in ("gaussian", "shuffled"):
    Vn = V.copy()
    for gg in np.unique(g):
        k = np.flatnonzero(g == gg)
        if label == "shuffled": Vn[k] = V[rng.permutation(k)]
        else:
            mu = np.median(V[k], 0); Vn[k] = mu + rng.standard_normal((len(k), 2)) * (1.4826 * np.median(np.abs(V[k] - mu), 0))
    for res in (False, True):
        _, _, d = pp.coupling(P, Vn, residual=res, same=gid)
        out[f"null_{label}_{'res' if res else 'raw'}"] = int(d.sum())
        print(f"null {label:9s} pool 800, flow {'removed' if res else 'kept'}: {d.sum()} of {len(P)}")
json.dump(out, open(str(__import__("lodestar.paths", fromlist=["DATA"]).DATA / "results_phase_prototype_scales.json"), "w"), indent=1)
