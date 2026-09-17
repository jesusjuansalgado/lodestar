"""Validation of LODESTAR against the failure modes of INDICATE."""
import numpy as np
from lodestar import lodestar, neighbourhood_shape
from lodestar.indicate import indicate, random_threshold, control_field

rng = np.random.default_rng(7)
LINE = "=" * 78
K = (4, 8, 16, 32)

def indicate_run(X, nreal=40, N=5, seed=0, bounds=None):
    b = np.column_stack([X.min(0), X.max(0)]) if bounds is None else bounds
    ctrl, _ = control_field(b, len(X))
    I = indicate(X, N=N, control=ctrl)
    Isig, _ = random_threshold(len(X), b, N=N, nreal=nreal, control=ctrl, seed=seed)
    return I, Isig

# ---------------------------------------------------------------- TEST 1
print(LINE); print("TEST 1   pure Poisson field -- does the null behave?"); print(LINE)
n = 8000
X = rng.uniform(0, 100, (n, 2))
res = lodestar(X, k=K, k_bg=400, q=0.01)
I, Isig = indicate_run(X)
print(f"  INDICATE  'clustered above random' (3 sigma, I>{Isig:.2f}): "
      f"{(I>Isig).sum():4d} / {n}   ({100*(I>Isig).mean():.2f}%)")
print(f"  LODESTAR  discoveries at FDR q=0.01:                     "
      f"{res.any_detected.sum():4d} / {n}   ({100*res.any_detected.mean():.2f}%)")
print("  -> a fixed 3-sigma cut applied to every star has no multiplicity control;")
print("     BH-FDR does, and returns an empty field for an empty field.")

# ---------------------------------------------------------------- TEST 2
print(); print(LINE)
print("TEST 2   smooth density gradient, NO substructure whatsoever"); print(LINE)
n = 8000
X = np.column_stack([100*np.sqrt(rng.uniform(0, 1, n)), rng.uniform(0, 100, n)])
I, Isig = indicate_run(X)
res = lodestar(X, k=K, k_bg=400, q=0.01)
dense, sparse = X[:, 0] > 75, X[:, 0] < 25
print(f"  true density ratio across the field: {(X[:,0]>50).sum()/(X[:,0]<50).sum():.1f}x")
print(f"  INDICATE  mean I     dense {I[dense].mean():6.2f}   sparse {I[sparse].mean():6.2f}"
      f"   -> {100*(I>Isig).mean():5.1f}% called clustered")
print(f"  LODESTAR  mean Lambda dense {res.Lambda[dense,1].mean():+6.2f}   "
      f"sparse {res.Lambda[sparse,1].mean():+6.2f}"
      f"   -> {100*res.any_detected.mean():5.1f}% detected")
print("  -> INDICATE reads a gradient as clustering, because its null is one")
print("     uniform density for the whole field.  There is no structure here.")

# ---------------------------------------------------------------- TEST 3
print(); print(LINE)
print("TEST 3   identical data, different user-drawn field of view"); print(LINE)
core = rng.normal(50, 2.0, (300, 2))
X0 = np.vstack([core, rng.uniform(0, 100, (1500, 2))])
res = lodestar(X0, k=K, k_bg=400, q=0.01)
for label, b in [("box = data extent", None),
                 ("box 3x larger", np.array([[-100., 200.], [-100., 200.]])),
                 ("box 10x larger", np.array([[-450., 550.], [-450., 550.]]))]:
    I, _ = indicate_run(X0, bounds=b, nreal=1)
    print(f"  {label:20s}  INDICATE mean I in the cluster = {I[:300].mean():7.2f}    "
          f"LODESTAR mean Lambda = {res.Lambda[:300,1].mean():+5.2f}")
print("  -> the index scales with a choice the user makes and the paper need not")
print("     report.  For Carina that choice was A = 0.38 deg^2, nowhere in the text.")

# ---------------------------------------------------------------- TEST 4
print(); print(LINE)
print("TEST 4   recovery of known clusters on a uniform field"); print(LINE)
n_bg = 6000
centres = rng.uniform(15, 85, (6, 2))
mem = [rng.normal(c, 1.5, (120, 2)) for c in centres]
X = np.vstack(mem + [rng.uniform(0, 100, (n_bg, 2))])
truth = np.r_[np.ones(6*120, bool), np.zeros(n_bg, bool)]
I, Isig = indicate_run(X)
res = lodestar(X, k=K, k_bg=400, q=0.01)
print(f"  {'method':16s} {'completeness':>12s} {'purity':>8s} {'flagged':>8s}")
for name, flag in [("INDICATE 3sig", I > Isig), ("LODESTAR FDR", res.any_detected)]:
    tp = (flag & truth).sum(); fp = (flag & ~truth).sum()
    print(f"  {name:16s} {100*tp/truth.sum():11.1f}% {100*tp/max(tp+fp,1):7.1f}% {flag.sum():8d}")
print(f"  LODESTAR also returns a scale per object: median r* = "
      f"{np.median(res.r_star[truth]):.2f} in clusters vs "
      f"{np.median(res.r_star[~truth]):.2f} in the field;")
print(f"  and the preferred k*: {np.median(res.k_star[truth]):.0f} in clusters vs "
      f"{np.median(res.k_star[~truth]):.0f} in the field.")

# ---------------------------------------------------------------- TEST 5
print(); print(LINE)
print("TEST 5   3D: clusters seen through Gaia-like parallax errors"); print(LINE)
d0, nc, nf = 400.0, 400, 6000
def make3d(sig_plx, rng):
    cen = np.column_stack([rng.uniform(-40, 40, 5), rng.uniform(-40, 40, 5),
                           d0 + rng.uniform(-40, 40, 5)])
    mem = np.vstack([c + rng.normal(0, 2.5, (nc, 3)) for c in cen])
    fld = np.column_stack([rng.uniform(-60, 60, nf), rng.uniform(-60, 60, nf),
                           d0 + rng.uniform(-60, 60, nf)])
    true = np.vstack([mem, fld])
    tru = np.r_[np.ones(5*nc, bool), np.zeros(nf, bool)]
    r = np.linalg.norm(true, axis=1)
    if sig_plx == 0:
        return true, true, tru, r
    plx = 1000.0/r + rng.normal(0, sig_plx, len(r))
    obs = true/r[:, None] * (1000.0/np.clip(plx, 1e-3, None))[:, None]
    return true, obs, tru, r

print(f"  {'sigma_plx':>9s} {'depth err':>10s} {'LOS align':>10s} {'compl':>7s} {'purity':>7s} "
      f"{'mean Lambda':>12s}")
for sig_plx in (0.0, 0.01, 0.02, 0.05, 0.10):
    rng2 = np.random.default_rng(99)
    true, obs, tru, r = make3d(sig_plx, rng2)
    err = np.linalg.norm(obs - true, axis=1)
    sh = neighbourhood_shape(obs, k=32)
    res3 = lodestar(obs, k=(4, 8, 16, 32), k_bg=400, q=0.01)
    f = res3.any_detected
    tp = (f & tru).sum(); fp = (f & ~tru).sum()
    print(f"  {sig_plx:9.2f} {np.median(err):9.1f}pc {np.median(sh['los_alignment']):10.2f} "
          f"{100*tp/tru.sum():6.1f}% {100*tp/max(tp+fp,1):6.1f}% {res3.Lambda[tru,2].mean():+11.2f}")
print("  -> LOS alignment ~0.5 = randomly oriented; ->1 = stretched along the line")
print("     of sight, i.e. a parallax artefact.  At 400 pc, 0.05 mas of parallax")
print("     error turns a 2.5 pc cluster into a ~20 pc needle and the contrast")
print("     collapses.  INDICATE has no way to see this and would report structure.")

# ---------------------------------------------------------------- TEST 6
print(); print(LINE)
print("TEST 6   astrometric resampling: which detections survive the errors?")
print(LINE)
from lodestar import lodestar_resampled
rng3 = np.random.default_rng(5)
true, obs, tru, r = make3d(0.02, rng3)
plx_err = 0.02
unit = obs/np.linalg.norm(obs, axis=1)[:, None]
plx_obs = 1000.0/np.linalg.norm(obs, axis=1)
def sampler(rng):
    p = plx_obs + rng.normal(0, plx_err, len(plx_obs))
    return unit * (1000.0/np.clip(p, 1e-3, None))[:, None]
mc = lodestar_resampled(sampler, n_draws=40, k=(4, 8, 16, 32), k_bg=400, q=0.01, seed=1)
base = lodestar(obs, k=(4, 8, 16, 32), k_bg=400, q=0.01)
sel = base.any_detected
print(f"  single-realisation detections: {sel.sum()}  (purity {100*(sel&tru).sum()/sel.sum():.1f}%)")
for lo, hi in [(0.9, 1.01), (0.5, 0.9), (0.0, 0.5)]:
    m = sel & (mc['stability'] >= lo) & (mc['stability'] < hi)
    if m.sum():
        print(f"    stability {lo:.1f}-{hi:.1f}: {m.sum():5d} objects, "
              f"{100*(m&tru).sum()/m.sum():5.1f}%real")
print(f"  median 68% credible width on Lambda: "
      f"{np.median(mc['Lambda_hi']-mc['Lambda_lo']):.2f} dex2")
print("  -> stability separates detections that survive the astrometric errors")
print("     from those that do not.  INDICATE returns one number with no error bar.")

# ---------------------------------------------------------------- CAVEAT
print(); print(LINE); print("KNOWN LIMITATIONS"); print(LINE)
print("  * Lambda is a contrast against the LOCAL background, so a sample that is")
print("    a single structure with nothing around it has, correctly, no contrast.")
print("    Feed LODESTAR the region, not just the cluster.")
print("  * Only the overdensity (lower) tail is calibrated.  The underdensity tail")
print("    runs ~3-19x hot at alpha<0.01 and must not be used to claim voids.")
print("  * k_bg sets what counts as background; report it. Keep k_bg >~ 8*max(k).")
