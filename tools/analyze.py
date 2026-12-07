import json, sys
from collections import defaultdict, Counter
import numpy as np
sys.path.insert(0, ".")
from config.constants import L_STAR, V_STAR, nd_to_days
from src.utils.io import load_orbits, load_ltl, split_decision_vector
from src.evaluation.mass_calculator import landed_mass
from main_advanced import earth_class, moon_class, load_cache

earth = load_orbits("data/raw/Earth_orbits.txt")
moon = load_orbits("data/raw/Moon_orbits.txt")
ltl = load_ltl("data/raw/LTL.txt")
cache = load_cache(__import__("pathlib").Path("data/processed/trajectories.json"))
failed = json.load(open("data/processed/trajectories_failed.json"))
print("cache", len(cache), "failed", len(failed))

x = np.asarray(json.load(open("data/processed/submission_advanced.json"))[0]["decisionVector"])
chunks = [c for c in split_decision_vector(x) if int(c[0]) != -1]
print("active", len(chunks))
tot = defaultdict(float); cnt = Counter(); dvs = defaultdict(list)
capbind = 0; caploss = 0
for c in chunks:
    e, l, d = int(c[0]), int(c[1]), int(c[2])
    dv = (np.linalg.norm(c[10:13]) + np.linalg.norm(c[13:16]) + np.linalg.norm(c[16:19])) * V_STAR
    dt = nd_to_days(c[19] + c[20])
    ml = landed_mass(dv)
    cap = (200 - dt) * ltl[(l, d)]
    md = min(ml, cap)
    if cap < ml:
        capbind += 1; caploss += ml - cap
    k = (earth_class(earth[e]), moon_class(moon[l]))
    tot[k] += md; cnt[k] += 1; dvs[k].append(dv)
for k in sorted(tot):
    print(k, cnt[k], f"{tot[k]:,.0f}", f"mean dv {np.mean(dvs[k]):.0f} min {np.min(dvs[k]):.0f} max {np.max(dvs[k]):.0f}")
print("total", f"{sum(tot.values()):,.1f}", "capbind", capbind, f"caploss {caploss:,.0f}")
used_e = {int(c[0]) for c in chunks}
print("unused earth", sorted(set(earth) - used_e), [earth_class(earth[e]) for e in sorted(set(earth) - used_e)])
used_l = {int(c[1]) for c in chunks}
print("unused moon", sorted(set(moon) - used_l))

# Earth orbit stats
ec = Counter(earth_class(v) for v in earth.values())
mc = Counter(moon_class(v) for v in moon.values())
print(ec, mc)
# LEO a,e,i distribution
leo = [(k, v) for k, v in earth.items() if earth_class(v) == "LEO"]
alt = np.array([v[0] * L_STAR / 1e3 - 6378.137 for _, v in leo])
ecc = np.array([v[1] for _, v in leo])
inc = np.array([np.degrees(v[2]) for _, v in leo])
print("LEO alt km", np.percentile(alt, [0, 25, 50, 75, 100]).round(0))
print("LEO ecc", np.percentile(ecc, [0, 25, 50, 75, 100]).round(4))
print("LEO inc deg", np.percentile(inc, [0, 25, 50, 75, 100]).round(1))
# per-moon-class
for cls in ["LLO", "ELL", "HLO"]:
    ids = [k for k, v in moon.items() if moon_class(v) == cls]
    a = np.array([moon[k][0] * L_STAR / 1e3 for k in ids]); e_ = np.array([moon[k][1] for k in ids]); i_ = np.degrees([moon[k][2] for k in ids])
    rp = a * (1 - e_) - 1737.4; ra = a * (1 + e_) - 1737.4
    print(cls, len(ids), "rp alt", np.percentile(rp, [0, 50, 100]).round(0), "ra alt", np.percentile(ra, [0, 50, 100]).round(0), "inc", np.percentile(i_, [0, 50, 100]).round(1))
# GTO/GEO stats
for cls in ["GTO", "GEO"]:
    ids = [k for k, v in earth.items() if earth_class(v) == cls]
    a = np.array([earth[k][0] * L_STAR / 1e3 for k in ids]); e_ = np.array([earth[k][1] for k in ids]); i_ = np.degrees([earth[k][2] for k in ids])
    print(cls, ids[:3], "a", np.percentile(a, [0, 50, 100]).round(0), "e", np.percentile(e_, [0, 50, 100]).round(3), "inc", np.percentile(i_, [0, 50, 100]).round(1))

# cache: best DV per earth orbit by class
best_e = defaultdict(lambda: np.inf)
for (e, l), v in cache.items():
    best_e[e] = min(best_e[e], v["dv"])
# LEO best DV per orbit vs selected
sel_dv = {}
for c in chunks:
    sel_dv[int(c[0])] = (np.linalg.norm(c[10:13]) + np.linalg.norm(c[13:16]) + np.linalg.norm(c[16:19])) * V_STAR
gap = [sel_dv[e] - best_e[e] for e in sel_dv]
print("selected - best-for-that-e dv: mean", np.mean(gap).round(1), "max", np.max(gap).round(1))
# ToF distribution
tofs = [nd_to_days(c[19] + c[20]) for c in chunks]
print("ToF days", np.percentile(tofs, [0, 25, 50, 75, 100]).round(2))
# pairs per earth orbit in cache
ppe = Counter(e for (e, l) in cache)
print("pairs per e in cache", np.percentile(list(ppe.values()), [0, 25, 50, 75, 100]))
# LEO dv vs. inc / alt
leo_sel = [(e, sel_dv[e]) for e in sel_dv if earth_class(earth[e]) == "LEO"]
arr = np.array([(earth[e][0] * L_STAR / 1e3 - 6378.137, earth[e][1], np.degrees(earth[e][2]), dv) for e, dv in leo_sel])
print("corr dv~alt", np.corrcoef(arr[:, 0], arr[:, 3])[0, 1].round(3), "dv~ecc", np.corrcoef(arr[:, 1], arr[:, 3])[0, 1].round(3), "dv~inc", np.corrcoef(arr[:, 2], arr[:, 3])[0, 1].round(3))
# Moon class usage among LEO
print(Counter(moon_class(moon[int(c[1])]) for c in chunks if earth_class(earth[int(c[0])]) == "LEO"))
