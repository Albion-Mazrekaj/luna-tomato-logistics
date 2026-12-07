"""Prototype: library -> screen -> Newton -> exact build for one (e, l) pair."""
import os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # repo root
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
os.chdir(ROOT)
from config.constants import V_STAR, L_STAR
from src.utils.io import load_orbits
import lowenergy_fork as le


def plane_cost(v_dep, vE, delta):
    """DV0 with a plane mismatch delta between two horizontal velocities."""
    return np.sqrt((v_dep - vE) ** 2 + v_dep * vE * delta ** 2)


earth = load_orbits("data/raw/Earth_orbits.txt"); moon = load_orbits("data/raw/Moon_orbits.txt")
e, l = int(sys.argv[1]), int(sys.argv[2])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 30000
tofmax = float(sys.argv[4]) if len(sys.argv) > 4 else 40.0
dlo, dhi = (float(sys.argv[5]), float(sys.argv[6])) if len(sys.argv) > 6 else (-20.0, 220.0)
ea, la = earth[e], moon[l]
rpE, vE = le.earth_peri(ea)
print(f"e={e} rpE {rpE*L_STAR/1e3:.0f} km iE {np.degrees(ea[2]):.2f}  l={l}  N={N} tofmax={tofmax} dvx [{dlo},{dhi}]")
t = time.perf_counter()
lib = le.build_library(la, N, (dlo, dhi), tofmax, seed=1)
print(f"library: {lib.pass_arc.size} passes in {time.perf_counter()-t:.1f}s")
dv0, dv2, dr, di = le.estimate(lib, ea)
v_dep = dv0 + vE
dr_km = dr * L_STAR / 1e3
tot = (plane_cost(v_dep, vE, di) + dv2) * V_STAR
rwin = 3000 if rpE > 0.05 else 800
m = (np.abs(dr_km) < rwin) & (np.abs(np.degrees(di)) < 8) & np.isfinite(tot)
print(f"screened: {m.sum()}; best est tot (incl. plane cost) {tot[m].min() if m.any() else np.nan:.0f}")
idx = np.nonzero(m)[0][np.argsort(tot[m])[:60]]
params = lib.params[lib.pass_arc[idx]]
tr = lib.pass_t[idx]
rpT = np.full(idx.size, rpE)
iT = np.full(idx.size, ea[2])
t = time.perf_counter()
P, tp, rp, inc, eps, conv = le.newton_refine(la, params, tr, rpT, iT, iters=12)
n_inc = conv.sum()
rest = ~conv
if rest.any():
    P2, tp2, rp2, inc2, eps2, conv2 = le.newton_node(la, params[rest], tr[rest], rpT[rest], iT[rest], iters=14)
    P[rest], tp[rest], rp[rest], inc[rest], eps[rest], conv[rest] = P2, tp2, rp2, inc2, eps2, conv2
print(f"newton: {n_inc} inclination-matched + {conv.sum() - n_inc} radius-only of {idx.size} in {time.perf_counter()-t:.1f}s")
vd = np.sqrt(2 * (eps + le.MU_E / rpE))
_, vperi, vesc = le.moon_peri(la)
est = (plane_cost(vd, vE, inc - ea[2]) + (vesc + P[:, 1] - vperi)) * V_STAR
order = np.argsort(np.where(conv, est, np.inf))
built = []
t = time.perf_counter()
for j in order[:6]:
    if not conv[j]:
        break
    b = le.build_chunk(e, l, ea, la, P[j], tp[j])
    tofd = le.nd_to_days(P[j, 0] - tp[j])
    print(f"   est {est[j]:.0f} di {np.degrees(inc[j]-ea[2]):.2f} ToF {tofd:.1f} d -> " +
          (f"dv {b.dv_mps:.1f} ToF {b.tof_days:.1f} robust {b.robust} t0 {b.chunk[3]:.2f}" if b else "FAILED"))
    if b:
        built.append(b)
print(f"build time {time.perf_counter()-t:.1f}s; best built {min((b.dv_mps for b in built), default=np.nan):.1f} m/s")
