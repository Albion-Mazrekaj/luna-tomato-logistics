import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from config.constants import L_STAR, V_STAR, MU_MOON, MU_EARTH, nd_to_days
from src.utils.io import load_orbits, split_decision_vector
from src.utils.kepler import rotating_to_moon_inertial, rotating_to_earth_inertial, state_to_aei
from src.physics.propagator import propagate_transfer
from main_advanced import earth_class, moon_class

MU_E = 398600.4418; MU_M = 4902.800066; R_M = 384400.0
earth = load_orbits("data/raw/Earth_orbits.txt"); moon = load_orbits("data/raw/Moon_orbits.txt")
x = np.asarray(json.load(open("data/processed/submission_advanced.json"))[0]["decisionVector"])
chunks = [c for c in split_decision_vector(x) if int(c[0]) != -1]


def tli(aei, r_apo=R_M):
    a, e, _ = aei; a *= L_STAR / 1e3; rp = a * (1 - e)
    return (np.sqrt(MU_E * (2 / rp - 2 / (rp + r_apo))) - np.sqrt(MU_E * (1 + e) / rp)) * 1e3


def loi(aei, vinf):
    a, e, _ = aei; a *= L_STAR / 1e3; rp = a * (1 - e)
    return (np.sqrt(vinf**2 + 2 * MU_M / rp) - np.sqrt(MU_M * (2 / rp - 1 / a))) * 1e3


by = defaultdict(list)
rng = np.random.default_rng(0)
idx = rng.choice(len(chunks), 80, replace=False)
for k in idx:
    c = chunks[k]
    e, l = int(c[0]), int(c[1])
    key = (earth_class(earth[e]), moon_class(moon[l]))
    if key[0] != "LEO":
        continue
    before, _, ok = propagate_transfer(c[3], c[4:10], c[10:13], c[13:16], np.zeros(3), c[19], c[20], rtol=1e-10, atol=1e-10)
    sm = rotating_to_moon_inertial(before)
    r = np.linalg.norm(sm[:3]); v = np.linalg.norm(sm[3:])
    eps = 0.5 * v * v - MU_MOON / r
    vinf = np.sqrt(max(2 * eps, 0)) * V_STAR / 1e3
    rr = r * L_STAR / 1e3
    rp_l = moon[l][0] * (1 - moon[l][1]) * L_STAR / 1e3
    fpa = np.degrees(np.arcsin(np.dot(sm[:3], sm[3:]) / (r * v)))
    # departure
    s0 = c[4:10].copy(); s0[3:] += c[10:13]
    se = rotating_to_earth_inertial(s0)
    re_ = np.linalg.norm(se[:3]); ve = np.linalg.norm(se[3:])
    fpa0 = np.degrees(np.arcsin(np.dot(se[:3], se[3:]) / (re_ * ve)))
    rp_e = earth[e][0] * (1 - earth[e][1]) * L_STAR / 1e3
    h = np.cross(se[:3], se[3:]); inc_arc = np.degrees(np.arccos(h[2] / np.linalg.norm(h)))
    dv0 = np.linalg.norm(c[10:13]) * V_STAR; dv2 = np.linalg.norm(c[16:19]) * V_STAR
    by[key].append((dv0, tli(earth[e]), dv2, loi(moon[l], 0.8), vinf, rr - rp_l, fpa, re_ * L_STAR / 1e3 - rp_e, fpa0,
                    np.degrees(earth[e][2]), inc_arc, nd_to_days(c[19] + c[20])))
for k, rs in sorted(by.items()):
    a = np.array(rs)
    print(k, len(rs))
    print("  dv0 %.0f tli_hoh %.0f | dv2 %.0f loi_hoh(0.8) %.0f | vinf %.3f km/s | r_arr - rp_L %.0f km | fpa_arr %.1f"
          % tuple(a[:, :7].mean(0)))
    print("  r_dep - rp_E %.0f km | fpa_dep %.2f deg | ToF %.1f" % (a[:, 7].mean(), np.abs(a[:, 8]).mean(), a[:, 11].mean()))
    for r in rs[:6]:
        print("   ", np.round(r, 2))
