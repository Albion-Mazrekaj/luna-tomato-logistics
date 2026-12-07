"""Pass L: long time-of-flight (up to 100 d) transfers for the GTO-like Earth orbits.

Test (l=164, e=281): 932 m/s at 78 d vs 1005 m/s at 31 d. LTL capacity allows it (every elliptic l has a
destination with c >= 27). Libraries -> libs_long/, records merged (locked) into trajectories_gtogeo.json.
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

le = rg.le
from config.constants import V_STAR  # noqa: E402

E_GTO = [230] + list(range(280, 300))
LIB_DIR = HERE / "libs_long"
N_LIB, TOF_MAX, DVX = 30000, 100.0, (-40.0, 200.0)
N_L = 50
SCREEN_BINS = ((0, 40), (40, 70), (70, 101))
SUMMARY = HERE / "screen_long.json"
DONE = HERE / "gto_long_done.json"


def lib_path(l):
    return LIB_DIR / f"l_{l:03d}.npz"


def load_lib(l):
    z = np.load(lib_path(l))
    return le.Library(rg.moon[l], z["params"], z["pass_arc"], z["pass_t"], z["pass_rp"], z["pass_inc"], z["pass_eps"])


def pass_tof(lib):
    return le.nd_to_days(lib.params[lib.pass_arc, 0] - lib.pass_t)


def job_library(l):
    t = time.perf_counter()
    if not lib_path(l).exists():
        lib = le.build_library(rg.moon[l], N_LIB, DVX, TOF_MAX, seed=5000 + l)
        used, inv = np.unique(lib.pass_arc, return_inverse=True)
        np.savez_compressed(lib_path(l), params=lib.params[used], pass_arc=inv, pass_t=lib.pass_t,
                            pass_rp=lib.pass_rp, pass_inc=lib.pass_inc, pass_eps=lib.pass_eps)
    lib = load_lib(l)
    tofp = pass_tof(lib)
    best = {}
    for e in E_GTO:
        tot, m = rg.screen(lib, rg.earth[e])
        m &= tofp >= 40
        best[e] = float(tot[m].min()) if m.any() else float("inf")
    return l, best, time.perf_counter() - t


def job_pair(e, l):
    t = time.perf_counter()
    ea, la = rg.earth[e], rg.moon[l]
    rpE, vE = le.earth_peri(ea)
    lib = load_lib(l)
    tot, m = rg.screen(lib, ea)
    tofp = pass_tof(lib)
    idx = []
    for lo, hi in SCREEN_BINS:
        mb = m & (tofp >= lo) & (tofp < hi)
        if mb.any():
            idx.append(np.nonzero(mb)[0][np.argsort(tot[mb])[:20]])
    if not idx:
        return e, l, [], time.perf_counter() - t
    idx = np.concatenate(idx)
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
    recs, tried = [], set()
    for lo, hi, n_keep in ((0, 101, 2), (40, 70, 1), (70, 101, 1)):
        cand = np.nonzero(np.isfinite(est) & (tof >= lo) & (tof < hi))[0]
        cand = cand[np.argsort(est[cand])]
        got, attempts = 0, 0
        for j in cand:
            if got >= n_keep or attempts >= 4:
                break
            if j in tried:
                if any(r["_j"] == j for r in recs):
                    got += 1
                continue
            tried.add(j)
            attempts += 1
            try:
                b = le.build_chunk(e, l, ea, la, P[j], tp[j])
            except Exception:
                b = None
            if b is None or not b.robust or b.chunk[3] < 0:
                continue
            recs.append({"_j": int(j), "x": [float(v) for v in P[j]] + [float(tp[j])],
                         "chunk": [float(v) for v in b.chunk], "dv": b.dv_mps, "tof_days": b.tof_days,
                         "impulses": 2, "robust": True})
            got += 1
    recs.sort(key=lambda r: r["dv"])
    keep = []
    for r in recs:
        if all(not (k["dv"] <= r["dv"] and k["tof_days"] <= r["tof_days"]) for k in keep):
            keep.append(r)
    for r in keep:
        r.pop("_j", None)
    return e, l, keep, time.perf_counter() - t


def main():
    LIB_DIR.mkdir(exist_ok=True)
    s40 = json.loads((HERE / "screen_summary.json").read_text())
    L = rg.L_IDS
    M = np.array([[s40[str(l)][str(e)] for l in L] for e in E_GTO])
    chosen = []
    for row in M:  # top 4 l per GTO orbit, then fill by mean rank
        for j in np.argsort(row)[:4]:
            if L[j] not in chosen:
                chosen.append(L[j])
    ranks = np.argsort(np.argsort(M, axis=1), axis=1).mean(axis=0)
    for j in np.argsort(ranks):
        if len(chosen) >= N_L:
            break
        if L[j] not in chosen:
            chosen.append(L[j])
    summary = json.loads(SUMMARY.read_text()) if SUMMARY.exists() else {}
    todo = [l for l in chosen if str(l) not in summary]
    print(f"Pass L1: {len(todo)} long libraries (of {len(chosen)})", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(rg.WORKERS) as ex:
        for k, f in enumerate(as_completed([ex.submit(job_library, l) for l in todo]), 1):
            l, best, secs = f.result()
            summary[str(l)] = {str(e): v for e, v in best.items()}
            SUMMARY.write_text(json.dumps(summary))
            print(f"  [{k}/{len(todo)}] l={l} {secs:.0f}s  elapsed {time.perf_counter()-t0:.0f}s", flush=True)

    Ls = [int(l) for l in summary]
    C = np.array([[summary[str(l)][str(e)] for l in Ls] for e in E_GTO])
    C = np.where(np.isfinite(C), C, 1e6)
    top_n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    done = set(map(tuple, json.loads(DONE.read_text()))) if DONE.exists() else set()
    pairs = set()
    for i, e in enumerate(E_GTO):
        for j in np.argsort(C[i])[:top_n]:
            if C[i, j] < 1e6:
                pairs.add((e, Ls[j]))
    Cw = C.copy()
    for i, e in enumerate(E_GTO):  # route the assignment rounds around pairs already built
        for j, l in enumerate(Ls):
            if (e, l) in done:
                Cw[i, j] += 1e6
    for _ in range(rounds):
        r, c = linear_sum_assignment(Cw)
        for i, j in zip(r, c):
            if Cw[i, j] < 1e6:
                pairs.add((E_GTO[i], Ls[j]))
            Cw[i, j] = 2e6
    todo2 = sorted(pairs - done)
    print(f"Pass L2: {len(todo2)} pairs over {len({l for _, l in todo2})} l", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(rg.WORKERS) as ex:
        futs = [ex.submit(job_pair, e, l) for e, l in todo2]
        for k, f in enumerate(as_completed(futs), 1):
            e, l, recs, secs = f.result()
            n_add = merge_save(rg.OUT, e, l, recs)
            done.add((e, l))
            DONE.write_text(json.dumps(sorted(done)))
            print(f"  [{k}/{len(todo2)}] e={e} l={l}: +{n_add} ({', '.join(f'{r['dv']:.0f}/{r['tof_days']:.0f}d' for r in recs)})"
                  f"  [{secs:.0f}s] elapsed {time.perf_counter()-t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
