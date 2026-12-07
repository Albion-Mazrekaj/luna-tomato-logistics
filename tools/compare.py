import json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, ".")
from src.utils.io import load_orbits
from src.evaluation.mass_calculator import landed_mass
from main_advanced import earth_class, moon_class

earth = load_orbits("data/raw/Earth_orbits.txt"); moon = load_orbits("data/raw/Moon_orbits.txt")
old = json.load(open("data/processed/trajectories.json"))
le = json.load(open("data/processed/trajectories_le.json"))
x = np.asarray(json.load(open("data/processed/submission_advanced.json"))[0]["decisionVector"]).reshape(400, 21)
cur = {f"{int(c[0])},{int(c[1])}" for c in x if int(c[0]) != -1}
by = defaultdict(list)
for k, vs in le.items():
    if k not in old:
        continue
    e, l = map(int, k.split(","))
    best = min(vs, key=lambda r: r["dv"])
    short = [r for r in vs if r["tof_days"] <= 25]
    bs = min(short, key=lambda r: r["dv"]) if short else None
    by[(earth_class(earth[e]), moon_class(moon[l]))].append(
        (old[k]["dv"], best["dv"], best["tof_days"], bs["dv"] if bs else np.nan, k in cur))
print(f"LE pairs: {len(le)}, of which also in old cache: {sum(len(v) for v in by.values())}")
for key, rows in sorted(by.items()):
    a = np.array(rows, float)
    print(key, len(rows), f"old {a[:,0].mean():.0f}  new best {a[:,1].mean():.0f} (tof {a[:,2].mean():.0f} d)  "
          f"new short {np.nanmean(a[:,3]):.0f}  | dm best {np.mean(landed_mass(a[:,1]) - landed_mass(a[:,0])):.0f} kg, "
          f"dm short {np.nanmean(landed_mass(a[:,3]) - landed_mass(a[:,0])):.0f} kg")
n_var = sum(len(v) for v in le.values())
rob = sum(r["robust"] for v in le.values() for r in v)
print(f"variants {n_var}, robust {rob}")
