import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from config.constants import V_STAR, L_STAR, nd_to_days
from src.utils.io import load_orbits, load_ltl, split_decision_vector
from src.solvers.lowenergy import build_library, estimate, newton_refine, build_chunk
from src.evaluation.validator import evaluate_chunk
from main_advanced import load_cache, earth_class, moon_class

earth = load_orbits("data/raw/Earth_orbits.txt"); moon = load_orbits("data/raw/Moon_orbits.txt"); ltl = load_ltl("data/raw/LTL.txt")
cache = load_cache(Path("data/processed/trajectories.json"))
x = np.asarray(json.load(open("data/processed/submission_advanced.json"))[0]["decisionVector"])
sel = {int(c[1]): int(c[0]) for c in split_decision_vector(x) if int(c[0]) != -1}
l = int(sys.argv[1]); N = int(sys.argv[2]); TMAX = float(sys.argv[3])
e = int(sys.argv[4]) if len(sys.argv) > 4 else sel[l]
print(f"pair e={e} ({earth_class(earth[e])}, alt {earth[e][0]*L_STAR/1e3-6378:.0f} km, i {np.degrees(earth[e][2]):.1f}) "
      f"l={l} ({moon_class(moon[l])}); current cache dv: {cache.get((e, l), {}).get('dv')}")
t = time.perf_counter()
lib = build_library(moon[l], N, (60, 260), TMAX, seed=1)
print(f"library: {N} arcs, {lib.pass_arc.size} passes in {time.perf_counter() - t:.1f}s")
dv0, dv2, dr, di = estimate(lib, earth[e])
dr_km = dr * L_STAR / 1e3
tot = (dv0 + dv2) * V_STAR
score = tot + 0.02 * np.abs(dr_km) + 3.0 * np.degrees(np.abs(di))
cand = np.nonzero((np.abs(dr_km) < 3000) & (np.degrees(np.abs(di)) < 20))[0]
cand = cand[np.argsort(score[cand])][:int(sys.argv[5]) if len(sys.argv) > 5 else 40]
print("top candidates (tot, dr km, di deg, tof d):")
for j in cand[:8]:
    print(f"   {tot[j]:.0f}  {dr_km[j]:8.0f}  {np.degrees(di[j]):6.2f}  {nd_to_days(lib.tof[j]):5.1f}")
rpE = earth[e][0] * (1 - earth[e][1])
t = time.perf_counter()
P, tp, rp, inc, eps, conv = newton_refine(moon[l], lib.params[lib.pass_arc[cand]], lib.pass_t[cand],
                                          np.full(cand.size, rpE), np.full(cand.size, earth[e][2]))
print(f"newton: {conv.sum()}/{cand.size} converged in {time.perf_counter() - t:.1f}s")
from src.solvers.lowenergy import earth_peri, moon_peri
_, vE = earth_peri(earth[e]); _, vperi, vesc = moon_peri(moon[l])
res = []
for k in np.nonzero(conv)[0]:
    est = (np.sqrt(2 * (eps[k] + (1 - 0.01215058439470971) / rpE)) - vE + vesc + P[k, 1] - vperi) * V_STAR
    res.append((est, k))
res.sort()
t = time.perf_counter()
for est, k in res[:6]:
    b = build_chunk(e, l, earth[e], moon[l], P[k], tp[k])
    if b is None:
        print(f"  est {est:.0f}: build failed")
        continue
    rep = evaluate_chunk(0, b.chunk, earth, moon, ltl | {(l, -1): 1.0}, mode="duration")
    print(f"  est {est:.0f}: built dv {b.dv_mps:.1f} tof {b.tof_days:.1f} d robust {b.robust} validator {rep.feasible} {rep.errors}")
print(f"build time {time.perf_counter() - t:.1f}s")
