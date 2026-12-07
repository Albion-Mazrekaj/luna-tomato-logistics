import json, sys
from collections import Counter
import numpy as np
sys.path.insert(0, ".")
from config.constants import nd_to_days, V_STAR
from src.utils.io import load_orbits, load_ltl, split_decision_vector
from src.evaluation.validator import evaluate_decision_vector, aei_matches
from src.physics.propagator import propagate_transfer
from src.utils.kepler import moon_aei, earth_aei
from main_advanced import earth_class, moon_class

path = sys.argv[1] if len(sys.argv) > 1 else "data/processed/submission_advanced.json"
earth = load_orbits("data/raw/Earth_orbits.txt"); moon = load_orbits("data/raw/Moon_orbits.txt"); ltl = load_ltl("data/raw/LTL.txt")
sub = json.load(open(path))
assert sub[0]["challenge"] == "spoc-4-luna-tomato-logistics", sub[0]["challenge"]
x = np.asarray(sub[0]["decisionVector"], float)
print("problem:", sub[0]["problem"], "| vector length:", x.size)
ev = evaluate_decision_vector(x, earth, moon, ltl)
ch = [c for c in split_decision_vector(x) if int(c[0]) != -1]
print(f"validator: feasible={ev.feasible}  total m_d = {ev.total_mass:,.1f} kg  transfers={len(ch)}  global errors={ev.global_errors}")
for k in ("e", "l", "d"):
    i = {"e": 0, "l": 1, "d": 2}[k]
    print(f"  unique {k}: {len(set(int(c[i]) for c in ch)) == len(ch)}")
tofs = np.array([nd_to_days(c[19] + c[20]) for c in ch])
print(f"  t0+T1+T2 max = {max(nd_to_days(c[3]+c[19]+c[20]) for c in ch):.1f} d (<= 200), min time {min(min(c[3],c[19],c[20]) for c in ch):.3g}")
print(f"  ToF days: median {np.median(tofs):.1f}, max {tofs.max():.1f}; >60 d: {(tofs>60).sum()}")
# robustness: re-propagate at 1e-13 and check the official 1e-6 tolerance
bad = 0
worst = 0.0
for c in ch:
    l = int(c[1])
    _, after, ok = propagate_transfer(c[3], c[4:10], c[10:13], c[13:16], c[16:19], c[19], c[20], rtol=1e-13, atol=1e-13)
    aei = moon_aei(after)
    dev = max(abs(a - b) for a, b in zip(aei, moon[l]))
    worst = max(worst, dev)
    if not ok or dev > 1e-6:
        bad += 1
print(f"robustness @1e-13: {len(ch) - bad}/{len(ch)} transfers within 1e-6 (worst a/e/i deviation {worst:.2e})")
cls = Counter((earth_class(earth[int(c[0])]), moon_class(moon[int(c[1])])) for c in ch)
print("classes:", dict(cls))
