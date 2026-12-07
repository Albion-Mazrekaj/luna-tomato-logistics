import json, sys
sys.path.insert(0, ".")
import numpy as np
from config.constants import V_STAR, L_STAR, nd_to_days
from src.utils.io import load_orbits, load_ltl, split_decision_vector
from main_advanced import earth_class, moon_class

earth = load_orbits("data/raw/Earth_orbits.txt"); moon = load_orbits("data/raw/Moon_orbits.txt"); ltl = load_ltl("data/raw/LTL.txt")
x = np.asarray(json.load(open("data/processed/submission_advanced.json"))[0]["decisionVector"])
tot = 0
for c in split_decision_vector(x):
    e, l, d = int(c[0]), int(c[1]), int(c[2])
    if e == -1 or earth_class(earth[e]) == "LEO":
        continue
    dv0 = np.linalg.norm(c[10:13]) * V_STAR; dv1 = np.linalg.norm(c[13:16]) * V_STAR; dv2 = np.linalg.norm(c[16:19]) * V_STAR
    a, ee, i = earth[e]
    al, el, il = moon[l]
    ml = 5000 * np.exp(-(dv0 + dv1 + dv2) / (311 * 9.80665)) - 500
    tof = nd_to_days(c[19] + c[20])
    md = min(ml, (200 - tof) * ltl[(l, d)])
    tot += md
    print(f"e={e:3d} {earth_class(earth[e])} rp={a*(1-ee)*L_STAR/1e3:7.0f} i={np.degrees(i):5.2f} -> l={l:3d} "
          f"(rpalt {al*(1-el)*L_STAR/1e3-1737.4:4.0f} i {np.degrees(il):4.1f}) c={ltl[(l,d)]:5.1f} "
          f"dv0 {dv0:5.0f} dv1 {dv1:3.0f} dv2 {dv2:4.0f} tot {dv0+dv1+dv2:5.0f} ToF {tof:4.1f} m_d {md:5.0f}")
print("total GTO/GEO m_d", round(tot))
