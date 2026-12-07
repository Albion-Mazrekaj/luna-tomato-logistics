"""Does a longer time of flight (40-100 d) lower the GTO/GEO transfer DV? One library, a few Earth orbits."""
import sys, time
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import numpy as np
import run_gtogeo as rg  # sets cwd/sys.path, loads orbits
le = rg.le
from config.constants import V_STAR

L = int(sys.argv[1]) if len(sys.argv) > 1 else 164
ES = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [275, 281, 270]
t0 = time.perf_counter()
lib = le.build_library(rg.moon[L], 30000, (-40.0, 200.0), 100.0, seed=77 + L)
print(f"library l={L}: {lib.pass_arc.size} passes, {time.perf_counter()-t0:.0f}s", flush=True)
BINS = ((0, 20), (20, 40), (40, 60), (60, 80), (80, 101))
for e in ES:
    ea, la = rg.earth[e], rg.moon[L]
    rpE, vE = le.earth_peri(ea)
    tot, m = rg.screen(lib, ea)
    tofp = le.nd_to_days(lib.params[lib.pass_arc, 0] - lib.pass_t)
    idx_all = []
    for lo, hi in BINS:
        mb = m & (tofp >= lo) & (tofp < hi)
        if mb.any():
            ib = np.nonzero(mb)[0][np.argsort(tot[mb])[:25]]
            idx_all.append(ib)
            print(f"  e={e} screen bin {lo:3d}-{hi:3d}d: min est {tot[mb].min():6.0f}", flush=True)
    idx = np.concatenate(idx_all)
    params, tr = lib.params[lib.pass_arc[idx]], lib.pass_t[idx]
    rpT, iT = np.full(idx.size, rpE), np.full(idx.size, ea[2])
    P, tp, rp, inc, eps, conv = le.newton_refine(la, params, tr, rpT, iT, iters=12)
    rest = ~conv
    if rest.any():
        out = le.newton_node(la, params[rest], tr[rest], rpT[rest], iT[rest], iters=14)
        for arr, new in zip((P, tp, rp, inc, eps, conv), out):
            arr[rest] = new
    vd = np.sqrt(np.maximum(2 * (eps + le.MU_E / rpE), 0))
    _, vperi, vesc = le.moon_peri(la)
    est = (rg.plane_cost(vd, vE, inc - ea[2]) + (vesc + P[:, 1] - vperi)) * V_STAR
    tof = le.nd_to_days(P[:, 0] - tp)
    est = np.where(conv & np.isfinite(est), est, np.inf)
    for lo, hi in BINS:
        cand = np.nonzero(np.isfinite(est) & (tof >= lo) & (tof < hi))[0]
        cand = cand[np.argsort(est[cand])]
        got = None
        for j in cand[:4]:
            try:
                b = le.build_chunk(e, L, ea, la, P[j], tp[j])
            except Exception:
                b = None
            if b is not None and b.chunk[3] >= 0:
                got = b
                break
        s = f"built {got.dv_mps:6.0f} m/s tof {got.tof_days:5.1f}d robust={got.robust}" if got else "no build"
        print(f"  e={e} bin {lo:3d}-{hi:3d}d: {cand.size:2d} conv, best est {est[cand[0]] if cand.size else np.nan:6.0f}; {s}", flush=True)
print(f"total {time.perf_counter()-t0:.0f}s")
