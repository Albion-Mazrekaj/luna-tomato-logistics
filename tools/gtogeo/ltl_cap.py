"""How many elliptic Moon orbits (150-299) have destinations with high enough c for long-ToF GTO/GEO?"""
import json, sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np
from collections import defaultdict
from config.constants import V_STAR, nd_to_days
from src.utils.io import load_ltl, split_decision_vector

ltl = load_ltl("data/raw/LTL.txt")
cmax = defaultdict(float)
for (l, d), c in ltl.items():
    cmax[l] = max(cmax[l], c)
x = np.asarray(json.load(open("data/processed/submission_advanced.json"))[0]["decisionVector"])
used_d = {}
for c in split_decision_vector(x):
    if int(c[0]) >= 0:
        used_d[int(c[2])] = (int(c[0]), int(c[1]), ltl[(int(c[1]), int(c[2]))])
for m in (2800, 3000):
    for tof in (16, 31, 45, 60, 90):
        need = m / (200 - tof)
        n_l = sum(1 for l in range(150, 300) if cmax[l] >= need)
        n_ld = sum(1 for (l, d), c in ltl.items() if 150 <= l < 300 and c >= need)
        print(f"m={m} tof={tof:3d}d need c>={need:5.1f}: {n_l} elliptic l with such a d, {n_ld} (l,d) pairs")
cs = sorted((v[2] for v in used_d.values()), reverse=True)
print("used destinations:", len(cs), "c quantiles", np.percentile(cs, [10, 25, 50, 75, 90]).round(1))
print("max c in LTL", max(ltl.values()), " n(c>=20)", sum(c >= 20 for c in ltl.values()), " n(c>=30)", sum(c >= 30 for c in ltl.values()))
