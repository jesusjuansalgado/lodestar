"""Validate the implementation against Buckner et al. 2019 Appendix A."""
import numpy as np
from lodestar.indicate import indicate, control_field

rng = np.random.default_rng(42)
bounds = np.array([[0.0, 100.0], [0.0, 100.0]])

print("A.1  random distributions, N=5  (paper: Mo[I5]=0.8, mean 0.9-1.0)")
for S in (500, 2790, 10000):
    ctrl, _ = control_field(bounds, S)
    Is = np.concatenate([indicate(rng.uniform(0, 100, (S, 2)), N=5, control=ctrl)
                         for _ in range(30)])
    vals, cnts = np.unique(Is, return_counts=True)
    print(f"  S={S:6d}  mode={vals[cnts.argmax()]:.1f}  mean={Is.mean():.3f}  max={Is.max():.1f}")

print("\nA.3  modal I for random vs N  (paper: Mo[I_N] = (N-1)/N)")
S = 10000
ctrl, _ = control_field(bounds, S)
for N in (3, 5, 7, 9):
    Is = np.concatenate([indicate(rng.uniform(0, 100, (S, 2)), N=N, control=ctrl)
                         for _ in range(20)])
    vals, cnts = np.unique(Is, return_counts=True)
    print(f"  N={N}  modal={vals[cnts.argmax()]:.4f}  expected (N-1)/N={(N-1)/N:.4f}  mean={Is.mean():.3f}")

print("\nA.2  I_max vs sample size, N=5  (paper Eq. A.2: I_max = 2.291 + 0.361*log10 S)")
for S in (100, 1000, 10000):
    ctrl, _ = control_field(bounds, S)
    mx = max(indicate(rng.uniform(0, 100, (S, 2)), N=5, control=ctrl).max() for _ in range(100))
    print(f"  S={S:6d}  max over 100 realisations={mx:.2f}   Eq.A.2={2.291+0.361*np.log10(S):.2f}")

print("\nnumber-density independence (paper A.2 (ii))")
for scale in (1.0, 10.0, 1000.0):
    b = bounds * scale
    ctrl, _ = control_field(b, 5000)
    Is = indicate(rng.uniform(0, 100*scale, (5000, 2)), N=5, control=ctrl)
    print(f"  box={100*scale:g}  mean I={Is.mean():.3f}")
