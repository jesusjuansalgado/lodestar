"""
Does the third dimension actually help?

3D buys you separation of chance superpositions along the line of sight, and
costs you the parallax error, which enters ONLY in depth (angular positions are
essentially exact).  Whether that trade is worth making is an empirical question
with a crossover, so measure it.
"""
import numpy as np, warnings
warnings.filterwarnings("ignore")
from lodestar import lodestar

D0 = 400.0          # pc
NC, SIG, NCL = 300, 2.5, 5
NFIELD = 6000

def make(depth, sig_plx, seed):
    r = np.random.default_rng(seed)
    half = depth/2
    cen = np.column_stack([r.uniform(-50, 50, NCL), r.uniform(-50, 50, NCL),
                           D0 + r.uniform(-half*0.7, half*0.7, NCL)])
    mem = np.vstack([c + r.normal(0, SIG, (NC, 3)) for c in cen])
    fld = np.column_stack([r.uniform(-50, 50, NFIELD), r.uniform(-50, 50, NFIELD),
                           D0 + r.uniform(-half, half, NFIELD)])
    true = np.vstack([mem, fld])
    truth = np.r_[np.ones(NCL*NC, bool), np.zeros(NFIELD, bool)]
    d = np.linalg.norm(true, axis=1)
    unit = true/d[:, None]
    if sig_plx > 0:
        plx = 1000.0/d + r.normal(0, sig_plx, len(d))
        obs = unit*(1000.0/np.clip(plx, 0.3, None))[:, None]
    else:
        obs = true
    # 2D = tangent-plane projection: no measurement error, but depth collapsed
    proj = np.column_stack([obs[:, 0], obs[:, 1]])
    return obs, proj, truth, np.median(np.abs(np.linalg.norm(obs,axis=1)-d))

def f1(X, truth, kbg):
    f = lodestar(X, k=(4, 8, 16, 32), k_bg=kbg, q=0.01, qref=0.75).any_detected
    tp = (f & truth).sum(); fp = (f & ~truth).sum()
    c = tp/truth.sum(); p = tp/max(tp+fp, 1)
    return 2*c*p/max(c+p, 1e-9), c, p

OUT = {}
for depth, tag in [(300.0, "DEEP field (+/-150 pc: Orion's Zari sample spans 250-550 pc)"),
                   ( 40.0, "THIN shell (+/-20 pc: a membership-selected catalogue)")]:
    print("="*78); print(tag); print("="*78)
    print(f"  {'sigma_plx':>9s} {'sigma_d':>8s} | {'3D  F1':>8s} {'compl':>7s} {'purity':>7s} "
          f"| {'2D  F1':>8s} {'compl':>7s} {'purity':>7s} | {'winner':>8s}")
    for sig_plx in (0.0, 0.01, 0.02, 0.05, 0.10):
        a3, a2, sd = [], [], []
        for s in range(3):
            obs, proj, truth, err = make(depth, sig_plx, 700+s)
            a3.append(f1(obs, truth, 2000)); a2.append(f1(proj, truth, 2000)); sd.append(err)
        m3 = np.mean([x[0] for x in a3]); m2 = np.mean([x[0] for x in a2])
        c3 = np.mean([x[1] for x in a3]); p3 = np.mean([x[2] for x in a3])
        c2 = np.mean([x[1] for x in a2]); p2 = np.mean([x[2] for x in a2])
        w = "3D" if m3 > m2+0.01 else ("2D" if m2 > m3+0.01 else "tie")
        OUT.setdefault(f"{depth:.0f}", []).append(dict(
            sig_plx=sig_plx, sigma_d=float(np.mean(sd)), f1_3d=float(m3), f1_2d=float(m2),
            winner=w))
        print(f"  {sig_plx:9.2f} {np.mean(sd):7.1f}pc | {100*m3:7.1f}% {100*c3:6.1f}% {100*p3:6.1f}% "
              f"| {100*m2:7.1f}% {100*c2:6.1f}% {100*p2:6.1f}% | {w:>8s}")
    print()

import json
from lodestar.paths import DATA
(DATA / "results_crossover.json").write_text(json.dumps(OUT, indent=2))

print("Where the two real samples sit:")
print(f"  Sco-Cen : sigma_d ~ 1.0 pc, structures ~3-5 pc  -> sigma_d/size ~ 0.2-0.3")
print(f"  Orion   : sigma_d ~ 6.0 pc, structures ~3-5 pc  -> sigma_d/size ~ 1.2-2.0")
