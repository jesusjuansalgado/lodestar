"""Is the corrected configuration actually better at recovering real structure,
or did I trade science for a statistical technicality?"""
import numpy as np, warnings
warnings.filterwarnings("ignore")
from lodestar import lodestar

CFG = [("PUBLISHED  qref=.75 k<=32 ", 0.75, (4,8,16,32)),
       ("           qref=.50 k<=32 ", 0.50, (4,8,16,32)),
       ("CORRECTED  qref=.50 k<=128", 0.50, (4,8,16,32,64,128)),
       ("(bad)      qref=.75 k<=128", 0.75, (4,8,16,32,64,128))]

# ---------- 1. realised false-discovery rate on nulls, several realisations
print("="*80)
print("1. NULL BEHAVIOUR  -- 3D Poisson, n=13103, 5 realisations, q=0.01")
print("="*80)
print(f"   {'config':28s} {'false discoveries (mean)':>26s} {'max':>6s}")
for lbl, qr, lad in CFG:
    fd = []
    for s in range(5):
        X = np.random.default_rng(200+s).uniform(0, 100, (13103, 3))
        fd.append(lodestar(X, k=lad, k_bg=4000, q=0.01, qref=qr).any_detected.sum())
    print(f"   {lbl:28s} {np.mean(fd):26.1f} {max(fd):6d}")

# ---------- 2. recovery of known structure, Sco-Cen-like
print()
print("="*80)
print("2. RECOVERY OF KNOWN STRUCTURE -- 3D, one dominant rich cluster + gradient")
print("   (mimics Sco-Cen: sigma Cen is 1805 of 13103 stars)")
print("="*80)

def bench(seed):
    r = np.random.default_rng(seed)
    # background with a real large-scale gradient
    n_bg = 7000
    bg = np.column_stack([100*np.sqrt(r.uniform(0,1,n_bg)),
                          r.uniform(0,100,n_bg), r.uniform(0,100,n_bg)])
    mem = []
    spec = [(1800, 6.0), (1000, 5.0), (600, 4.0), (350, 3.0),
            (200, 2.5), (120, 2.0), (60, 1.5), (40, 1.2)]
    for N, sig in spec:
        c = np.array([r.uniform(20,80), r.uniform(20,80), r.uniform(20,80)])
        mem.append(r.normal(c, sig, (N,3)))
    X = np.vstack(mem + [bg])
    truth = np.r_[np.ones(sum(s[0] for s in spec), bool), np.zeros(n_bg, bool)]
    rich = np.r_[np.ones(1800, bool), np.zeros(len(X)-1800, bool)]   # the dominant one
    return X, truth, rich

res = {lbl: {"c":[], "p":[], "rc":[]} for lbl,_,_ in CFG}
for seed in range(4):
    X, truth, rich = bench(300+seed)
    for lbl, qr, lad in CFG:
        f = lodestar(X, k=lad, k_bg=4000, q=0.01, qref=qr).any_detected
        tp = (f & truth).sum(); fp = (f & ~truth).sum()
        res[lbl]["c"].append(tp/truth.sum())
        res[lbl]["p"].append(tp/max(tp+fp,1))
        res[lbl]["rc"].append((f & rich).sum()/rich.sum())

print(f"   {'config':28s} {'completeness':>13s} {'purity':>9s} {'F1':>7s} "
      f"{'compl. on the RICHEST':>23s}")
for lbl,_,_ in CFG:
    c = np.mean(res[lbl]["c"]); p = np.mean(res[lbl]["p"]); rc = np.mean(res[lbl]["rc"])
    sc = np.std(res[lbl]["c"])
    f1 = 2*c*p/(c+p)
    print(f"   {lbl:28s} {100*c:11.1f}%{'+/-'}{100*sc:3.1f} {100*p:8.1f}% {100*f1:6.1f}% "
          f"{100*rc:22.1f}%")
print()
print("   'completeness on the RICHEST' is the diagnostic that matters for the")
print("   qref choice: a cluster holding 45% of k_bg starts raising its own")
print("   background, and the median (qref=0.5) is the first to give way.")
