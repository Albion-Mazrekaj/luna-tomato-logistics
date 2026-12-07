"""Long time-of-flight (40-100 d) transfers for the GEO Earth orbits (260-279).

Same method as run_gto_long.py (libraries in libs_long/, 30k backward arcs, ToF <= 100 d), screened for
GEO departures. Moon orbits: the 50 long libraries already built for GTO, plus the elliptic orbits the
current submission and the 40-d screen rank best for GEO. Records are merged into trajectories_gtogeo.json.

    python tools\\gtogeo\\run_geo_long.py [top_n] [rounds] [workers]
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import run_gtogeo as rg  # noqa: E402
import run_gto_long as gl  # noqa: E402
from gtogeo_store import merge_save  # noqa: E402

le = rg.le
E_GEO = list(range(260, 280))
SUMMARY = HERE / "screen_long_geo.json"
DONE = HERE / "geo_long_done.json"


def job_library(l):
    t = time.perf_counter()
    if not gl.lib_path(l).exists():
        lib = le.build_library(rg.moon[l], gl.N_LIB, gl.DVX, gl.TOF_MAX, seed=5000 + l)
        used, inv = np.unique(lib.pass_arc, return_inverse=True)
        np.savez_compressed(gl.lib_path(l), params=lib.params[used], pass_arc=inv, pass_t=lib.pass_t,
                            pass_rp=lib.pass_rp, pass_inc=lib.pass_inc, pass_eps=lib.pass_eps)
    lib = gl.load_lib(l)
    tofp = gl.pass_tof(lib)
    best = {}
    for e in E_GEO:
        tot, m = rg.screen(lib, rg.earth[e])
        m &= tofp >= 40
        best[e] = float(tot[m].min()) if m.any() else float("inf")
    return l, best, time.perf_counter() - t


def job_pair(e, l):
    return gl.job_pair(e, l)


def main():
    top_n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else rg.WORKERS
    gl.LIB_DIR.mkdir(exist_ok=True)
    s40 = json.loads((HERE / "screen_summary.json").read_text())
    L = rg.L_IDS
    M = np.array([[s40[str(l)][str(e)] for l in L] for e in E_GEO])
    chosen = [int(p.stem[2:]) for p in sorted(gl.LIB_DIR.glob("l_*.npz"))]
    sub = json.loads(Path("data/processed/submission_advanced.json").read_text())[0]["decisionVector"]
    x = np.asarray(sub).reshape(400, 21)
    for r in x:
        if int(r[0]) in E_GEO and int(r[1]) not in chosen:
            chosen.append(int(r[1]))
    for row in M:  # top 3 l per GEO orbit from the 40-d screen
        for j in np.argsort(row)[:3]:
            if L[j] not in chosen:
                chosen.append(L[j])
    summary = json.loads(SUMMARY.read_text()) if SUMMARY.exists() else {}
    todo = [l for l in chosen if str(l) not in summary]
    print(f"Pass G1: {len(todo)} long libraries to build/screen (of {len(chosen)})", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers) as ex:
        for k, f in enumerate(as_completed([ex.submit(job_library, l) for l in todo]), 1):
            l, best, secs = f.result()
            summary[str(l)] = {str(e): v for e, v in best.items()}
            SUMMARY.write_text(json.dumps(summary))
            print(f"  [{k}/{len(todo)}] l={l} {secs:.0f}s  elapsed {time.perf_counter() - t0:.0f}s", flush=True)

    Ls = [int(l) for l in summary]
    C = np.array([[summary[str(l)][str(e)] for l in Ls] for e in E_GEO])
    C = np.where(np.isfinite(C), C, 1e6)
    done = set(map(tuple, json.loads(DONE.read_text()))) if DONE.exists() else set()
    pairs = set()
    for i, e in enumerate(E_GEO):
        for j in np.argsort(C[i])[:top_n]:
            if C[i, j] < 1e6:
                pairs.add((e, Ls[j]))
    for r in x:  # the current GEO pairs, so each has a long variant to compare
        if int(r[0]) in E_GEO and int(r[1]) in Ls:
            pairs.add((int(r[0]), int(r[1])))
    Cw = C.copy()
    for i, e in enumerate(E_GEO):
        for j, l in enumerate(Ls):
            if (e, l) in done:
                Cw[i, j] += 1e6
    for _ in range(rounds):
        r, c = linear_sum_assignment(Cw)
        for i, j in zip(r, c):
            if Cw[i, j] < 1e6:
                pairs.add((E_GEO[i], Ls[j]))
            Cw[i, j] = 2e6
    todo2 = sorted(pairs - done)
    print(f"Pass G2: {len(todo2)} pairs over {len({l for _, l in todo2})} l", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(job_pair, e, l) for e, l in todo2]
        for k, f in enumerate(as_completed(futs), 1):
            e, l, recs, secs = f.result()
            n_add = merge_save(rg.OUT, e, l, recs)
            done.add((e, l))
            DONE.write_text(json.dumps(sorted(done)))
            print(f"  [{k}/{len(todo2)}] e={e} l={l}: +{n_add} ("
                  + ", ".join(f"{r['dv']:.0f}/{r['tof_days']:.0f}d" for r in recs)
                  + f")  [{secs:.0f}s] elapsed {time.perf_counter() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
