"""Check a submission against a re-implementation of ESA's official evaluator for
spoc-4-luna-tomato-logistics / trajectory-matching (evaluation code linked on the problem page:
api.optimize.esa.int/media/problems/spoc-4-luna-tomato-logistics-trajectory-matching-1776442888561.py).

Differences from this repo's own model that the official code has:
* Sun mass parameter MU_SUN / (MU_EARTH + MU_MOON) ~ 328,900.6 (not the README's 332,946.05);
* a, e, i computed in SI with GM_earth = 3.98600435507e14, GM_moon = 4.902800118e12 (pykep ic2par);
* impact spheres: Earth radius + 99 km, Moon radius (1737.4 km) + 30 km, anywhere along the arc.
Propagation here: SciPy DOP853 at rtol = atol = 1e-13 (the official code uses heyoka, tol 1e-16).

    python tools\\official_check.py [submission.json] [--earth-only] [--max N]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

L = 3.84405000e8
T = 3.7567696752e5
V = L / T
MU_SUN = 1.32712440041279419e20
MU_EARTH = 398600435507000.0
MU_MOON = 4902800118000.0
MU = MU_MOON / (MU_MOON + MU_EARTH)
MU_S = MU_SUN / (MU_MOON + MU_EARTH)
RHO_S = 3.88811143e2
OM_S = -9.25195985e-01
R_EARTH_EV = (6378137.0 + 99000.0) / L  # pykep EARTH_RADIUS = 6378137 m
R_MOON_EV = (1737400.0 + 30000.0) / L
G0 = 9.80665


def rhs(t, s):
    x, y, z, vx, vy, vz = s
    r1 = np.sqrt((x + MU) ** 2 + y ** 2 + z ** 2)
    r2 = np.sqrt((x - (1 - MU)) ** 2 + y ** 2 + z ** 2)
    xs, ys = RHO_S * np.cos(OM_S * t), RHO_S * np.sin(OM_S * t)
    rs = np.sqrt((x - xs) ** 2 + (y - ys) ** 2 + z ** 2)
    ax = 2 * vy + x - (1 - MU) * (x + MU) / r1 ** 3 - MU * (x + MU - 1) / r2 ** 3 - MU_S / rs ** 3 * (x - xs) \
        - MU_S / RHO_S ** 2 * np.cos(OM_S * t)
    ay = -2 * vx + y - (1 - MU) * y / r1 ** 3 - MU * y / r2 ** 3 - MU_S / rs ** 3 * (y - ys) \
        - MU_S / RHO_S ** 2 * np.sin(OM_S * t)
    az = -(1 - MU) * z / r1 ** 3 - MU * z / r2 ** 3 - MU_S / rs ** 3 * z
    return [vx, vy, vz, ax, ay, az]


def ic2par_aei(r, v, mu):
    r, v = np.asarray(r, float), np.asarray(v, float)
    rn, vn = np.linalg.norm(r), np.linalg.norm(v)
    h = np.cross(r, v)
    a = 1.0 / (2.0 / rn - vn * vn / mu)
    evec = np.cross(v, h) / mu - r / rn
    return a, np.linalg.norm(evec), np.arccos(np.clip(h[2] / np.linalg.norm(h), -1, 1))


def state2earth(s):
    x, y, z, vx, vy, vz = s
    return ic2par_aei([(x + MU) * L, y * L, z * L], [(vx - y) * V, (vy + x) * V + MU * V, vz * V], MU_EARTH)


def state2moon(s):
    x, y, z, vx, vy, vz = s
    return ic2par_aei([(x - 1 + MU) * L, y * L, z * L], [(vx - y) * V, (vy + x) * V - (1 - MU) * V, vz * V], MU_MOON)


def match(el, a, e, i):
    return abs(el[0] - a) / L < 1e-6 and abs(el[1] - e) < 1e-6 and abs(el[2] - i) < 1e-6, \
        (abs(el[0] - a) / L, abs(el[1] - e), abs(el[2] - i))


def ev_earth(t, s):
    return (s[0] + MU) ** 2 + s[1] ** 2 + s[2] ** 2 - R_EARTH_EV ** 2


def ev_moon(t, s):
    return (s[0] - 1 + MU) ** 2 + s[1] ** 2 + s[2] ** 2 - R_MOON_EV ** 2


def ev_earth_min(t, s):  # radial velocity - -> +: local minimum of the Earth distance
    return (s[0] + MU) * s[3] + s[1] * s[4] + s[2] * s[5]


def ev_moon_min(t, s):
    return (s[0] - 1 + MU) * s[3] + s[1] * s[4] + s[2] * s[5]


ev_earth_min.direction = 1.0
ev_moon_min.direction = 1.0


def propagate(s0, t0, dvs, Ts):
    """Returns (final state after the last DV, number of impact-sphere violations)."""
    s = np.array(s0, float)
    s[3:] += dvs[0]
    t = t0
    hits = 0
    for k, dt in enumerate(Ts):
        sol = solve_ivp(rhs, (t, t + dt), s, method="DOP853", rtol=1e-13, atol=1e-13,
                        events=[ev_earth, ev_moon, ev_earth_min, ev_moon_min])
        if not sol.success:
            return None, -1
        hits += len(sol.t_events[0]) + len(sol.t_events[1])
        # a dip in and out of a sphere inside one step: check the distance minima too
        for j, (cx, R) in ((2, (-MU, R_EARTH_EV)), (3, (1 - MU, R_MOON_EV))):
            for y in sol.y_events[j]:
                hits += int((y[0] - cx) ** 2 + y[1] ** 2 + y[2] ** 2 <= R * R)
        s = sol.y[:, -1].copy()
        s[3:] += dvs[k + 1]
        t += dt
    return s, hits


def check(x, earth_only=False, nmax=400, verbose=False):
    """Official-model check of a decision vector (n, 21). Returns a dict of counts and the total mass."""
    E = np.loadtxt("data/raw/Earth_orbits.txt", skiprows=1)[:, 1:]
    M = np.loadtxt("data/raw/Moon_orbits.txt", skiprows=1)[:, 1:]
    ltl = {(int(a), int(b)): w for a, b, w in np.loadtxt("data/raw/LTL.txt", skiprows=1)}
    x = np.asarray(x, float).reshape(-1, 21)
    n_e = n_m = n_imp = 0
    worst_e = np.zeros(3)
    worst_m = np.zeros(3)
    total = 0.0
    checked = 0
    used = [set(), set(), set()]
    dup = 0
    for line in x:
        if line[0] < 0:
            continue
        if checked >= nmax:
            break
        checked += 1
        ide, idl, idd = int(line[0]), int(line[1]), int(line[2])
        for k, v in enumerate((ide, idl, idd)):
            dup += v in used[k]
            used[k].add(v)
        t0, s0 = line[3], line[4:10]
        dvs = [line[10:13], line[13:16], line[16:19]]
        ok_e, de = match(state2earth(s0), *E[ide])
        worst_e = np.maximum(worst_e, de)
        n_e += not ok_e
        if earth_only:
            continue
        s1, hits = propagate(s0, t0, dvs, [line[19], line[20]])
        if s1 is None or hits:
            n_imp += 1
            if verbose:
                print(f"  impact / propagation failure: e={ide} l={idl} d={idd}")
            continue
        ok_m, dm = match(state2moon(s1), *M[idl])
        worst_m = np.maximum(worst_m, dm)
        n_m += not ok_m
        if verbose and not ok_m:
            print(f"  Moon-orbit check failure: e={ide} l={idl} d={idd} (|da|/L, |de|, |di| = {dm})")
        if ok_e and ok_m:
            dv = sum(np.linalg.norm(d) for d in dvs) * V
            mass = np.exp(-dv / 311.0 / G0) * 5000 - 500.0
            dt = (line[19] + line[20]) * T / 86400.0
            total += min(mass, (200 - dt) * ltl[(idl, idd)])
    return {"checked": checked, "earth_fail": n_e, "moon_fail": n_m, "impact": n_imp, "duplicates": dup,
            "worst_e": worst_e, "worst_m": worst_m, "total": total,
            "pass": not (n_e or n_m or n_imp or dup)}


def main():
    nmax = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 400
    skip = {sys.argv.index("--max") + 1} if "--max" in sys.argv else set()  # the value after --max
    args = [a for k, a in enumerate(sys.argv) if k > 0 and k not in skip and not a.startswith("--")]
    path = Path(args[0]) if args else Path("submissions/submission_trajectory-matching.json")
    earth_only = "--earth-only" in sys.argv
    x = np.asarray(json.loads(path.read_text())[0]["decisionVector"], float).reshape(-1, 21)
    r = check(x, earth_only, nmax, verbose="--verbose" in sys.argv)
    worst_e, worst_m = r["worst_e"], r["worst_m"]
    print(f"checked {r['checked']} transfers against the official model")
    print(f"  Earth-orbit check failures: {r['earth_fail']}  (worst |da|/L, |de|, |di| = "
          f"{worst_e[0]:.2e}, {worst_e[1]:.2e}, {worst_e[2]:.2e})")
    if not earth_only:
        print(f"  impacts: {r['impact']}; Moon-orbit check failures: {r['moon_fail']}  "
              f"(worst {worst_m[0]:.2e}, {worst_m[1]:.2e}, {worst_m[2]:.2e})")
        print(f"  duplicate e/l/d ids: {r['duplicates']}")
        print(f"  mass of transfers passing both checks: {r['total']:,.1f} kg")
    print("  all checked transfers pass" if r["pass"] else
          "  official score would be 0 (any failure zeroes the solution)")


if __name__ == "__main__":
    main()
