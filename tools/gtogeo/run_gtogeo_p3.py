"""Pass 3: spread the GTO/GEO candidates over more Moon orbits.

The pass-2 pairs (top 8 l per e) pile onto the same few l for every GEO orbit. Here K rounds of a
linear assignment on the pass-1 screen costs pick, each round, one distinct l per e (no l reused within a
round, pairs already done excluded), so the matcher gets globally compatible alternatives.
Writes into the same trajectories_gtogeo.json / gtogeo_done.json as pass 2 (run it after pass 2 ends).
"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import run_gtogeo as rg  # noqa: E402
from gtogeo_store import merge_save  # noqa: E402

K = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 4


def main():
    summary = json.loads((HERE / "screen_summary.json").read_text())
    done = set(map(tuple, json.loads(rg.DONE.read_text()))) if rg.DONE.exists() else set()
    E, L = rg.E_IDS, rg.L_IDS
    C = np.array([[summary[str(l)][str(e)] for l in L] for e in E])
    C = np.where(np.isfinite(C), C, 1e6)
    for i, e in enumerate(E):
        for j, l in enumerate(L):
            if (e, l) in done:
                C[i, j] = 1e6 + C[i, j]  # already built: let the assignment route around it
    pairs = []
    Cw = C.copy()
    for k in range(K):
        r, c = linear_sum_assignment(Cw)
        for i, j in zip(r, c):
            if Cw[i, j] < 1e6:
                pairs.append((E[i], L[j]))
            Cw[i, j] = 2e6
    pairs = sorted(set(pairs) - done)
    print(f"Pass 3: {len(pairs)} new pairs over {len({l for _, l in pairs})} distinct l", flush=True)
    if "--dry" in sys.argv:
        return
    t0 = time.perf_counter()
    with ProcessPoolExecutor(rg.WORKERS) as ex:
        futs = [ex.submit(rg.job_pair, e, l) for e, l in pairs]
        for k, f in enumerate(as_completed(futs), 1):
            e, l, recs, secs = f.result()
            merge_save(rg.OUT, e, l, recs)  # locked merge: other passes may be writing too
            done.add((e, l))
            rg.DONE.write_text(json.dumps(sorted(done)))
            best = min((rr["dv"] for rr in recs), default=float("nan"))
            print(f"  [{k}/{len(pairs)}] e={e} l={l}: {len(recs)} variants, best {best:.1f} m/s  [{secs:.0f}s]  "
                  f"elapsed {time.perf_counter() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
