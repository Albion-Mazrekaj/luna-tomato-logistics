import sys
import numpy as np
sys.path.insert(0, ".")
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from src.utils.io import load_ltl

ltl = load_ltl("data/raw/LTL.txt")
C = np.zeros((400, 400))
for (l, d), c in ltl.items():
    C[l, d] = c
print("c stats: overall pct", np.percentile(C, [50, 75, 90, 95, 99, 100]).round(2))
for cls, rng_ in (("LLO", range(0, 150)), ("ELL", range(150, 300)), ("HLO", range(300, 400))):
    sub = C[list(rng_)]
    print(cls, "per-l max c median", np.median(sub.max(1)).round(2), "per-l #d with c>10:", np.median((sub > 10).sum(1)),
          "c>6:", np.median((sub > 6).sum(1)), "c>15:", np.median((sub > 15).sum(1)))
# max matching with threshold for all l (400) and for per-class mass needs
for thr in (4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 20):
    M = csr_matrix((C >= thr).astype(int))
    mt = maximum_bipartite_matching(M, perm_type="column")
    print(f"thr {thr:>3}: max #l matched to distinct d with c>=thr: {(mt >= 0).sum()}")
# per class requirement: HLO need m/(200-T); LEO m ~ 1000-1250
hlo = C[300:400]
print("HLO max c over d:", np.percentile(hlo.max(1), [0, 50, 100]).round(2))
