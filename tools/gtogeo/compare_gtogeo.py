"""Compare current submission GTO/GEO transfers with what trajectories_gtogeo.json now offers."""
import json, sys, os
from collections import defaultdict
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np
from config.constants import V_STAR, nd_to_days
from src.utils.io import load_orbits, load_ltl, split_decision_vector

earth = load_orbits("data/raw/Earth_orbits.txt"); moon = load_orbits("data/raw/Moon_orbits.txt"); ltl = load_ltl("data/raw/LTL.txt")
E_IDS = [230] + list(range(260, 300))
x = np.asarray(json.load(open("data/processed/submission_advanced.json"))[0]["decisionVector"])
cur = {}
for c in split_decision_vector(x):
    e, l, d = int(c[0]), int(c[1]), int(c[2])
    if e in E_IDS:
        dv = (np.linalg.norm(c[10:13]) + np.linalg.norm(c[13:16]) + np.linalg.norm(c[16:19])) * V_STAR
        tof = nd_to_days(c[19] + c[20])
        ml = 5000 * np.exp(-dv / (311 * 9.80665)) - 500
        cap = (200 - tof) * ltl[(l, d)]
        cur[e] = (l, d, dv, tof, ml, min(ml, cap))
g = json.load(open("data/processed/trajectories_gtogeo.json"))
by_e = defaultdict(list)
for k, r in g.items():
    e, l = map(int, k.split("#")[0].split(","))
    by_e[e].append((r["dv"], r["tof_days"], l))
tot_cur = tot_best = 0
for e in E_IDS:
    opts = sorted(by_e.get(e, []))
    best = opts[0] if opts else None
    short = min((o for o in opts if o[1] <= 22), default=None)
    c = cur.get(e)
    s_cur = f"l={c[0]:3d} dv {c[2]:6.0f} tof {c[3]:4.1f} ml {c[4]:5.0f} md {c[5]:5.0f}{' CAP' if c[5] < c[4] - 1 else ''}" if c else "unassigned"
    s_best = f"best {best[0]:6.0f}/{best[1]:4.1f}d l={best[2]:3d}" if best else "no data"
    s_short = f"short {short[0]:6.0f}/{short[1]:4.1f}d l={short[2]:3d}" if short else ""
    gain = (5000 * np.exp(-best[0] / (311 * 9.80665)) - 500 - c[4]) if (best and c) else float("nan")
    print(f"e={e:3d} {s_cur} | {s_best} {s_short} | dml {gain:+6.0f}")
    if c:
        tot_cur += c[5]
print("current GTO/GEO m_d", round(tot_cur), " n_assigned", len(cur), " entries in file", len(g))
