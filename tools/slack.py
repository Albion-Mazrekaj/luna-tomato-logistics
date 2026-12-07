"""Per-transfer slack of the current submission against simple two-body bounds.

DV0 slack: actual DV0 minus the tangential perigee burn to C3 = -2.04 km^2/s^2 (apogee at the Moon).
dvx: arrival excess over Moon escape speed at the Moon orbit's periapsis (DV2 = v_esc + dvx - v_peri).
Run from the repo root:  python tools\\slack.py [--csv out.csv]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.constants import V_STAR, nd_to_days  # noqa: E402
from src.utils.io import load_orbits  # noqa: E402

MU_E, MU_M = 398600.4418e9, 4902.8e9
C = 311 * 9.80665


def mass(dv):
    return 5000 * np.exp(-dv / C) - 500


def main():
    earth = load_orbits(Path("data/raw/Earth_orbits.txt"))
    moon = load_orbits(Path("data/raw/Moon_orbits.txt"))
    E = np.loadtxt("data/raw/Earth_orbits.txt", comments="#")
    M = np.loadtxt("data/raw/Moon_orbits.txt", comments="#")
    ltl = {}
    for l, d, c in np.loadtxt("data/raw/LTL.txt", comments="#"):
        ltl[(int(l), int(d))] = c
    x = np.asarray(json.loads(Path("data/processed/submission_advanced.json").read_text())[0]["decisionVector"]).reshape(400, 21)
    rows = []
    for r in x:
        if r[0] < 0:
            continue
        e, l, d = int(r[0]), int(r[1]), int(r[2])
        dv0 = np.linalg.norm(r[10:13]) * V_STAR
        dv2 = np.linalg.norm(r[16:19]) * V_STAR
        a, ec = E[e, 1], E[e, 2]
        rp = a * (1 - ec)
        lb0 = np.sqrt(2 * MU_E / rp - 2.04e6) - np.sqrt(MU_E * (1 + ec) / rp)
        am, em = M[l, 1], M[l, 2]
        rpm = am * (1 - em)
        dvx = dv2 - (np.sqrt(2 * MU_M / rpm) - np.sqrt(MU_M * (1 + em) / rpm))
        tof = nd_to_days(r[19] + r[20])
        ml = mass(dv0 + dv2)
        md = min(ml, (200 - tof) * ltl.get((l, d), 0.0))
        ecls = "GTO" if e in (230, *range(280, 300)) else "GEO" if 260 <= e < 280 else "LEO"
        lcls = "ELL" if M[l, 2] > 0.3 else ("LLO" if (am / 1e3 - 1737.4) < 600 else "HLO")
        rows.append((e, l, d, ecls + "-" + lcls, dv0, dv0 - lb0, dv2, dvx, tof, ml, md))
    cls = sorted({r[3] for r in rows})
    print(f"{'class':<9}{'n':>4}{'DV0slk':>8}{'dvx':>7}{'dvx_min':>8}{'dvx_max':>8}{'ToF':>6}{'cap_loss':>9}")
    for k in cls:
        rr = [r for r in rows if r[3] == k]
        a = np.array([r[4:] for r in rr])
        print(f"{k:<9}{len(rr):>4}{a[:, 1].mean():>8.1f}{a[:, 3].mean():>7.1f}{a[:, 3].min():>8.1f}{a[:, 3].max():>8.1f}"
              f"{np.median(a[:, 4]):>6.0f}{(a[:, 5] - a[:, 6]).sum():>9.0f}")
    a = np.array([r[4:] for r in rows])
    print("total m_d", a[:, 6].sum(), "uncapped", a[:, 5].sum())
    # potential: every transfer at its class's 10th-percentile dvx and DV0 slack 5 m/s
    if "--csv" in sys.argv:
        out = sys.argv[sys.argv.index("--csv") + 1]
        with open(out, "w") as f:
            f.write("e,l,d,cls,dv0,dv0slack,dv2,dvx,tof,ml,md\n")
            for r in rows:
                f.write(",".join(str(v) for v in r) + "\n")
    worst = sorted(rows, key=lambda r: -(r[5] + r[7]))[:25]
    print("worst (DV0slack+dvx):")
    for r in worst:
        print(f"  e={r[0]:>3} l={r[1]:>3} {r[3]} dv0slk={r[5]:6.1f} dvx={r[7]:6.1f} tof={r[8]:5.1f} md={r[10]:.0f}")


if __name__ == "__main__":
    main()
