import json, sys
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from config.constants import L_STAR, V_STAR, nd_to_days
from src.utils.io import load_orbits, load_ltl, split_decision_vector
from src.evaluation.mass_calculator import landed_mass
from main_advanced import earth_class, moon_class, load_cache

MU_E = 398600.4418  # km^3/s^2
MU_M = 4902.800066
R_M = 384400.0
earth = load_orbits("data/raw/Earth_orbits.txt")
moon = load_orbits("data/raw/Moon_orbits.txt")
ltl = load_ltl("data/raw/LTL.txt")
cache = load_cache(Path("data/processed/trajectories.json"))


def tli(aei, r_apo=R_M):
    a, e, _ = aei
    a *= L_STAR / 1e3
    rp = a * (1 - e)
    vp = np.sqrt(MU_E * (1 + e) / rp)
    at = (rp + r_apo) / 2
    vt = np.sqrt(MU_E * (2 / rp - 1 / at))
    return (vt - vp) * 1e3


def loi(aei, vinf):
    a, e, _ = aei
    a *= L_STAR / 1e3
    rp = a * (1 - e)
    vh = np.sqrt(vinf**2 + 2 * MU_M / rp)
    vo = np.sqrt(MU_M * (2 / rp - 1 / a))
    return (vh - vo) * 1e3


x = np.asarray(json.load(open("data/processed/submission_advanced.json"))[0]["decisionVector"])
chunks = [c for c in split_decision_vector(x) if int(c[0]) != -1]
rows = []
for c in chunks:
    e, l, d = int(c[0]), int(c[1]), int(c[2])
    dvs = [np.linalg.norm(c[s:s + 3]) * V_STAR for s in (10, 13, 16)]
    dv = sum(dvs)
    est = tli(earth[e]) + loi(moon[l], 0.8)
    est0 = tli(earth[e], 1.5e6) + loi(moon[l], 0.0)
    dt = nd_to_days(c[19] + c[20])
    ml = landed_mass(dv); cap = (200 - dt) * ltl[(l, d)]
    rows.append((e, l, d, earth_class(earth[e]), moon_class(moon[l]), dv, est, est0, dvs, dt, ml, cap))
by = defaultdict(list)
for r in rows:
    by[(r[3], r[4])].append(r)
for k, rs in sorted(by.items()):
    a = np.array([(r[5], r[6], r[7]) for r in rs])
    print(k, len(rs), "actual", a[:, 0].mean().round(0), "hohmann", a[:, 1].mean().round(0),
          "lowE", a[:, 2].mean().round(0), "act-hoh", (a[:, 0] - a[:, 1]).mean().round(0),
          "mass gain if lowE", sum(max(0, landed_mass(r[7]) - landed_mass(r[5])) for r in rs).round(0))
tot_gain = sum(max(0, landed_mass(r[7]) - landed_mass(r[5])) for r in rows)
print("total potential gain (lowE estimate)", round(tot_gain))
# dv split
for k, rs in sorted(by.items()):
    s = np.array([r[8] for r in rs])
    print(k, "dv0/dv1/dv2 mean", s.mean(0).round(0))
print("cap-bound:")
cb = [r for r in rows if r[11] < r[10]]
print(Counter((r[3], r[4]) for r in cb))
# tof30 comparison
t30 = load_cache(Path("data/processed/trajectories_tof30.json"))
for k, v in t30.items():
    old = cache.get(k)
    print(k, earth_class(earth[k[0]]), moon_class(moon[k[1]]), "tof30", round(v["dv"]), round(v["tof_days"], 1),
          "| main", None if old is None else (round(old["dv"]), round(old["tof_days"], 1)))
# ToF in cache
tofs = np.array([v["tof_days"] for v in cache.values()])
print("cache tof pct", np.percentile(tofs, [0, 50, 90, 99, 100]).round(1))
