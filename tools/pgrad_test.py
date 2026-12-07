"""Prototype: does projected-gradient descent beat the stored LEO variants of the submission?

    python tools\\pgrad_test.py [n_pairs] [min_tof_days]
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from config.constants import V_STAR, nd_to_days  # noqa: E402
from src.solvers.lowenergy import MU_E, build_chunk, earth_peri, moon_peri, newton_refine  # noqa: E402
from src.solvers.pgrad import descend_full  # noqa: E402
from src.utils.io import load_orbits  # noqa: E402


def main():
    n_pairs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    min_tof = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0
    earth = load_orbits(Path("data/raw/Earth_orbits.txt"))
    moon = load_orbits(Path("data/raw/Moon_orbits.txt"))
    le = json.loads(Path("data/processed/trajectories_le.json").read_text())
    x = np.asarray(json.loads(Path("data/processed/submission_advanced.json").read_text())[0]["decisionVector"]).reshape(400, 21)
    picks = []
    for r in x:
        e, l = int(r[0]), int(r[1])
        k = f"{e},{l}"
        if e < 0 or k not in le:
            continue
        dv = (np.linalg.norm(r[10:13]) + np.linalg.norm(r[16:19])) * V_STAR
        rec = min(le[k], key=lambda v: abs(v["dv"] - dv))
        if abs(rec["dv"] - dv) > 0.01 or rec["tof_days"] < min_tof:
            continue
        picks.append((e, l, rec))
    rng = np.random.default_rng(0)
    picks = [picks[i] for i in rng.permutation(len(picks))[:n_pairs]]
    print(f"testing {len(picks)} pairs", flush=True)
    tot_gain = []
    for e, l, rec in picks:
        t = time.perf_counter()
        ea, la = earth[e], moon[l]
        P0 = np.array(rec["x"][:5])[None, :]
        tof_nd = rec["chunk"][19] + rec["chunk"][20]
        tp0 = np.array([P0[0, 0] - tof_nd])
        rpE, vE = earth_peri(ea)
        _, vperi, vesc = moon_peri(la)
        P, tp, rp, inc, eps, conv = newton_refine(la, P0, tp0, np.array([rpE]), np.array([ea[2]]))
        if not conv[0]:
            print(f"e={e} l={l}: re-convergence failed", flush=True)
            continue

        def cost(Pc, epsc, incc, ii):
            va = np.sqrt(np.maximum(2 * (epsc + MU_E / rpE), 0))
            d0 = np.sqrt((va - vE) ** 2 + 2 * va * vE * (1 - np.cos(incc - ea[2])))
            return (d0 + vesc + Pc[:, 1] - vperi) * V_STAR

        c0 = cost(P, eps, inc, None)[0]
        P2, tp2, c2, _, _ = descend_full(la, P, tp, np.array([rpE]), np.array([ea[2]]), cost, rounds=20,
                                         tof_max=np.array([130 * 86400 / 3.7567696752e5]))
        b = build_chunk(e, l, ea, la, P2[0], tp2[0])
        dv_new = b.dv_mps if b is not None else np.nan
        tof_new = b.tof_days if b is not None else np.nan
        tot_gain.append(rec["dv"] - dv_new)
        print(f"e={e:>3} l={l:>3}: stored {rec['dv']:.1f}/{rec['tof_days']:.0f}d est {c0:.1f} -> est {c2[0]:.1f}, "
              f"built {dv_new:.1f}/{tof_new:.0f}d robust={b.robust if b else None}  "
              f"dvx {P[0,1]*V_STAR:.1f}->{P2[0,1]*V_STAR:.1f}  [{time.perf_counter()-t:.0f}s]", flush=True)
    g = np.array(tot_gain)
    print(f"mean gain {np.nanmean(g):.1f} m/s over {np.isfinite(g).sum()} built")


if __name__ == "__main__":
    main()
