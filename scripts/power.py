"""Can LODESTAR also beat INDICATE on detection rate?  Threshold-free first."""
import numpy as np
from lodestar import lodestar, combine_scales, discoveries, storey_pi0, benjamini_hochberg
from lodestar.indicate import indicate, random_threshold, control_field

rng = np.random.default_rng(11)
K, K_BG, QREF = (4, 8, 16, 32), 1500, 0.75

def benchmark(gradient=True, n_bg=8000, seed=11):
    """Clusters of a range of richness and size, scattered across a field that
    has a large-scale gradient -- as every real star-forming region does."""
    r = np.random.default_rng(seed)
    if gradient:
        xs = 100*np.sqrt(r.uniform(0, 1, n_bg))          # 3x density ramp
    else:
        xs = r.uniform(0, 100, n_bg)
    bg = np.column_stack([xs, r.uniform(0, 100, n_bg)])
    mem, cen = [], []
    for N, sig in [(400, 2.0), (250, 1.5), (150, 1.2), (90, 1.0),
                   (60, 0.8), (40, 0.7), (300, 2.5), (120, 1.4)]:
        c = np.array([r.uniform(10, 90), r.uniform(10, 90)])
        mem.append(r.normal(c, sig, (N, 2))); cen.append(c)
    X = np.vstack(mem + [bg])
    truth = np.r_[np.ones(sum(len(m) for m in mem), bool), np.zeros(n_bg, bool)]
    return X, truth

def pr_auc(score, truth):
    """Average precision of the ranking -- threshold free."""
    o = np.argsort(-score)
    t = truth[o]
    tp = np.cumsum(t)
    prec = tp/np.arange(1, len(t)+1)
    return float((prec*t).sum()/truth.sum())

def compl_at_purity(score, truth, target=0.90):
    o = np.argsort(-score)
    t = truth[o]
    tp = np.cumsum(t)
    prec = tp/np.arange(1, len(t)+1)
    ok = np.flatnonzero(prec >= target)
    return float(tp[ok[-1]]/truth.sum()) if len(ok) else 0.0

for gradient in (False, True):
    X, truth = benchmark(gradient=gradient)
    tag = "WITH large-scale gradient" if gradient else "uniform field"
    print("="*74); print(f"{tag}   n={len(X)}, {truth.sum()} cluster members in 8 clusters")
    print("="*74)

    b = np.column_stack([X.min(0), X.max(0)])
    ctrl, _ = control_field(b, len(X))
    I = indicate(X, N=5, control=ctrl)
    Isig, _ = random_threshold(len(X), b, N=5, nreal=40, control=ctrl, seed=0)
    res = lodestar(X, k=K, k_bg=K_BG, q=0.01, qref=QREF)
    p_comb, br = combine_scales(res.p, n_ref=len(X), D=2, k=K, k_bg=K_BG, qref=QREF, seed=3)

    print("  RANKING QUALITY (threshold-free)")
    print(f"    {'statistic':28s} {'PR-AUC':>8s} {'completeness @ 90% purity':>26s}")
    for nm, sc in [("INDICATE  I_j,5", I),
                   ("LODESTAR  Lambda* (min-p)", -res.p.min(1)),
                   ("LODESTAR  scales combined", -p_comb)]:
        print(f"    {nm:28s} {pr_auc(sc, truth):8.3f} {100*compl_at_purity(sc, truth):25.1f}%")

    print("  OPERATING POINTS (what each method actually reports)")
    pi0 = storey_pi0(p_comb)
    rows = [("INDICATE 3sigma", I > Isig),
            ("LODESTAR min-p, BH per scale", res.any_detected),
            ("LODESTAR combined, BH", benjamini_hochberg(p_comb, 0.01)),
            ("LODESTAR combined, BH+Storey", discoveries(p_comb, 0.01)[0])]
    print(f"    {'method':30s} {'compl':>7s} {'purity':>8s} {'flagged':>8s}")
    for nm, f in rows:
        tp = (f & truth).sum(); fp = (f & ~truth).sum()
        print(f"    {nm:30s} {100*tp/truth.sum():6.1f}% {100*tp/max(tp+fp,1):7.1f}% {f.sum():8d}")
    print(f"    (Storey pi0 = {pi0:.2f}: BH assumes 1.0, so it tests against "
          f"{100*(1-pi0):.0f}% more nulls than exist)")
    print()
