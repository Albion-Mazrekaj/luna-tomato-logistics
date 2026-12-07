"""GTO/GEO low-energy transfers (fork session's share of the work).

Pass 1: backward-arc library per elliptic Moon orbit (150-299) -> libs/l_XXX.npz
Pass 2: per (e, l) pair: screen -> Newton (inclination, fallback node mode) -> exact builds
Output: data/processed/trajectories_gtogeo.json  {"e,l[#k]": rec}
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
ROOT = Path(__file__).resolve().parents[2]  # repo root
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
os.chdir(ROOT)

from config.constants import V_STAR, L_STAR  # noqa: E402
from src.utils.io import load_orbits  # noqa: E402
import lowenergy_fork as le  # noqa: E402

E_IDS = [230] + list(range(260, 300))
L_IDS = list(range(150, 300))
LIB_DIR = HERE / "libs"
OUT = ROOT / "data" / "processed" / "trajectories_gtogeo.json"
DONE = HERE / "gtogeo_done.json"
N_LIB, TOF_MAX, DVX = 60000, 40.0, (-20.0, 240.0)
WORKERS = 4

earth = load_orbits("data/raw/Earth_orbits.txt")
moon = load_orbits("data/raw/Moon_orbits.txt")


def plane_cost(v_dep, vE, delta):
    return np.sqrt((v_dep - vE) ** 2 + v_dep * vE * delta ** 2)


def screen(lib, ea):
    rpE, vE = le.earth_peri(ea)
    dv0, dv2, dr, di = le.estimate(lib, ea)
    tot = (plane_cost(dv0 + vE, vE, di) + dv2) * V_STAR
    rwin = 3000 if rpE > 0.05 else 800
    m = (np.abs(dr * L_STAR / 1e3) < rwin) & (np.abs(np.degrees(di)) < 8) & np.isfinite(tot)
    return tot, m


def lib_path(l):
    return LIB_DIR / f"l_{l:03d}.npz"


def load_lib(l):
    z = np.load(lib_path(l))
    return le.Library(moon[l], z["params"], z["pass_arc"], z["pass_t"], z["pass_rp"], z["pass_inc"], z["pass_eps"])


def job_library(l):
    t = time.perf_counter()
    p = lib_path(l)
    if not p.exists():
        lib = le.build_library(moon[l], N_LIB, DVX, TOF_MAX, seed=1000 + l)
        used, inv = np.unique(lib.pass_arc, return_inverse=True)
        np.savez_compressed(p, params=lib.params[used], pass_arc=inv, pass_t=lib.pass_t, pass_rp=lib.pass_rp,
                            pass_inc=lib.pass_inc, pass_eps=lib.pass_eps)
    lib = load_lib(l)
    best = {}
    for e in E_IDS:
        tot, m = screen(lib, earth[e])
        best[e] = float(tot[m].min()) if m.any() else float("inf")
    return l, best, time.perf_counter() - t


def job_pair(e, l):
    t = time.perf_counter()
    ea, la = earth[e], moon[l]
    rpE, vE = le.earth_peri(ea)
    lib = load_lib(l)
    tot, m = screen(lib, ea)
    if not m.any():
        return e, l, [], time.perf_counter() - t
    idx = np.nonzero(m)[0][np.argsort(tot[m])[:60]]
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
    est = (plane_cost(vd, vE, inc - ea[2]) + (vesc + P[:, 1] - vperi)) * V_STAR
    tof = le.nd_to_days(P[:, 0] - tp)
    est = np.where(conv & np.isfinite(est), est, np.inf)
    recs, tried = [], set()
    for lo, hi, n_keep in ((0, 99, 2), (0, 12, 1), (12, 22, 1)):
        cand = np.nonzero(np.isfinite(est) & (tof >= lo) & (tof <= hi))[0]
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
    # Pareto prune on (dv, tof)
    recs.sort(key=lambda r: r["dv"])
    keep = []
    for r in recs:
        if all(not (k["dv"] <= r["dv"] and k["tof_days"] <= r["tof_days"]) for k in keep):
            keep.append(r)
    for r in keep:
        r.pop("_j", None)
    return e, l, keep, time.perf_counter() - t


def save_out(results):
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(results), encoding="utf-8")
    tmp.replace(OUT)


def main():
    LIB_DIR.mkdir(exist_ok=True)
    summary_path = HERE / "screen_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    todo = [l for l in L_IDS if str(l) not in summary]
    print(f"Pass 1: {len(todo)} libraries to build/screen", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(job_library, l) for l in todo]
        for k, f in enumerate(as_completed(futs), 1):
            l, best, secs = f.result()
            summary[str(l)] = {str(e): v for e, v in best.items()}
            summary_path.write_text(json.dumps(summary))
            if k % 10 == 0 or k == len(todo):
                print(f"  [{k}/{len(todo)}] l={l} {secs:.0f}s  elapsed {time.perf_counter()-t0:.0f}s", flush=True)

    # pass 2: pairs
    cur = json.loads((HERE / "current_pairs.json").read_text())
    pairs = set()
    for e in E_IDS:
        ranked = sorted(L_IDS, key=lambda l: summary[str(l)][str(e)])
        for l in ranked[:8]:
            pairs.add((e, l))
        if str(e) in cur:
            pairs.add((e, cur[str(e)]))
    done = set(map(tuple, json.loads(DONE.read_text()))) if DONE.exists() else set()
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo2 = sorted(p for p in pairs if p not in done)
    print(f"Pass 2: {len(todo2)} pairs (of {len(pairs)})", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(job_pair, e, l) for e, l in todo2]
        for k, f in enumerate(as_completed(futs), 1):
            e, l, recs, secs = f.result()
            for i, r in enumerate(recs):
                results[f"{e},{l}" + ("" if i == 0 else f"#{i + 1}")] = r
            done.add((e, l))
            save_out(results)
            DONE.write_text(json.dumps(sorted(done)))
            best = min((r["dv"] for r in recs), default=float("nan"))
            print(f"  [{k}/{len(todo2)}] e={e} l={l}: {len(recs)} variants, best {best:.1f} m/s "
                  f"({', '.join(f'{r['dv']:.0f}/{r['tof_days']:.0f}d' for r in recs)})  [{secs:.0f}s]", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
