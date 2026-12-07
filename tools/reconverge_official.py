"""Re-converge the old (README-model) trajectory pool under ESA's official evaluator model.

Reads every old cache (as tools/match_lp.py does), keeps the per-(e, l) Pareto variants, and
re-converges each with :mod:`src.solvers.reconverge`:

* low-energy variants (library parameters stored in ``x``): Newton on the arrival parameters,
  continued in the Sun mass (``reconverge_le``); on failure, fixed-endpoint shooting;
* the old optimiser's short direct transfers: fixed-endpoint shooting (``reconverge``).

Every rebuilt variant passes the validator-equivalent checks of the NEW model (orbit membership
with the evaluator's GMs, impact spheres) and is stored in
``data/processed/official/trajectories_official.json`` (same format as the other caches, so
``tools/match_lp.py --official`` can match it). Resumable: finished source tags are listed in
``trajectories_official_done.json`` and skipped.

    python tools\\reconverge_official.py --selected-only --workers 10   # the 400 in the submission
    python tools\\reconverge_official.py --workers 10                   # the whole pool
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from src.utils.io import load_orbits  # noqa: E402

OUT_DIR = Path("data/processed/official")
OUT = OUT_DIR / "trajectories_official.json"
DONE = OUT_DIR / "trajectories_official_done.json"

EARTH = load_orbits(Path("data/raw/Earth_orbits.txt"))
MOON = load_orbits(Path("data/raw/Moon_orbits.txt"))


def old_cache_files() -> list[Path]:
    files = [Path("data/processed/trajectories.json")]
    files += sorted(p for p in Path("data/processed").glob("trajectories_le*.json") if not p.stem.endswith("_tried"))
    files.append(Path("data/processed/trajectories_gtogeo.json"))
    files.append(Path("data/processed/fast/trajectories_fast.json"))
    return [p for p in files if p.exists()]


def old_pool() -> list[tuple[str, np.ndarray, list]]:
    """Pareto variants per (e, l) of all old caches: (tag, chunk, x)."""
    recs: dict[tuple[int, int], list] = defaultdict(list)
    for p in old_cache_files():
        raw = json.loads(p.read_text(encoding="utf-8"))
        for k, v in raw.items():
            e, l = (int(s) for s in k.split("#")[0].split(",")[:2])
            if e not in EARTH or l not in MOON:
                continue
            for j, r in enumerate(v if isinstance(v, list) else [v]):
                if not isinstance(r, dict) or "chunk" not in r or r.get("robust") is False:
                    continue
                c = np.asarray(r["chunk"], float)
                c[0], c[1] = e, l
                recs[(e, l)].append((f"{p.stem}:{k}:{j}", c, float(r["dv"]), float(c[19] + c[20]), r.get("x", [])))
    out = []
    for lst in recs.values():
        lst.sort(key=lambda t: (t[2], t[3]))
        best_tof = np.inf
        for tag, c, dv, tof, x in lst:
            if tof < best_tof - 1e-9:
                out.append((tag, c, x))
                best_tof = tof
    return out


def record(b, info, method, x_new=None) -> dict:
    r = {"chunk": [float(v) for v in b.chunk], "dv": b.dv_mps, "tof_days": b.tof_days, "robust": bool(b.robust),
         "method": method, "info": {k: v for k, v in info.items() if k in ("stage", "F")}}
    if x_new is not None:
        r["x"] = x_new
    return r


def job(kind: str, items: list, stages=(1, 4, 12), fixed_stages=(1, 3)) -> list:
    """Re-converge one batch. Returns [(tag, e, l, record | None, reason)]."""
    from src.solvers import reconverge as rc

    t = time.perf_counter()
    tags = [it[0] for it in items]
    chunks = np.array([it[1] for it in items])
    out = {}
    fixed_idx = list(range(len(items)))
    if kind == "le":
        res = rc.reconverge_le(chunks, [it[2] for it in items], EARTH, MOON, stages=stages, build=False)
        fixed_idx = []
        for k, ((pt, info), it) in enumerate(zip(res, items)):
            if pt is None:
                fixed_idx.append(k)
                continue
            P, tp = pt
            e, l = int(chunks[k, 0]), int(chunks[k, 1])
            try:
                b = rc.build_chunk(e, l, EARTH[e], MOON[l], P, tp)
            except Exception:  # noqa: BLE001
                b = None
            if b is None or not b.robust:
                fixed_idx.append(k)
                continue
            out[k] = record(b, info, "le", [float(v) for v in P] + [float(tp)])
    if fixed_idx and fixed_stages:
        sub = chunks[fixed_idx]
        res = rc.reconverge(sub, EARTH, MOON, stages=fixed_stages)
        for k, (b, info) in zip(fixed_idx, res):
            if b is not None and b.robust:
                out[k] = record(b, info, "fixed")
    rows = []
    for k in range(len(items)):
        e, l = int(chunks[k, 0]), int(chunks[k, 1])
        rows.append((tags[k], e, l, out.get(k), None if k in out else "failed"))
    return rows, time.perf_counter() - t


def _replace(tmp: Path, dst: Path) -> None:
    """os.replace with retries: on Windows it fails while another process (the matcher) reads dst."""
    for k in range(50):
        try:
            tmp.replace(dst)
            return
        except PermissionError:
            time.sleep(0.2 * (k + 1))
    tmp.replace(dst)


def save(store: dict, done: set) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps({f"{e},{l}": v for (e, l), v in store.items()}), encoding="utf-8")
    _replace(tmp, OUT)
    tmp = DONE.with_suffix(".tmp")
    tmp.write_text(json.dumps(sorted(done)), encoding="utf-8")
    _replace(tmp, DONE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--selected-only", action="store_true", help="only the transfers of the old submission")
    ap.add_argument("--batch-le", type=int, default=24)
    ap.add_argument("--batch-fixed", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stages", default="1,4,12", help="Sun-mass continuation stage counts tried in turn")
    ap.add_argument("--fixed-stages", default="1,3", help="fixed-endpoint fallback stage counts ('' = none)")
    a = ap.parse_args()
    stages = tuple(int(s) for s in a.stages.split(",") if s)
    fixed_stages = tuple(int(s) for s in a.fixed_stages.split(",") if s)
    from main_advanced import keep_awake  # Windows: no idle sleep while this process runs
    keep_awake()

    pool = old_pool()
    x = np.asarray(json.loads(Path("data/processed/submission_advanced.json").read_text())[0]["decisionVector"],
                   float).reshape(-1, 21)
    sel = defaultdict(list)
    for c in x:
        if c[0] >= 0:
            sel[(int(c[0]), int(c[1]))].append(c)
    is_sel = [any(np.allclose(c[3:], s[3:], rtol=0, atol=1e-12) for s in sel.get((int(c[0]), int(c[1])), []))
              for _, c, _ in pool]
    dv_old = [float(np.linalg.norm(c[10:13]) + np.linalg.norm(c[16:19])) for _, c, _ in pool]
    order = sorted(range(len(pool)), key=lambda k: (not is_sel[k], dv_old[k]))  # selected first, then cheapest
    if a.selected_only:
        order = [k for k in order if is_sel[k]]
    store: dict = defaultdict(list)
    done: set = set()
    if OUT.exists():
        for kk, v in json.loads(OUT.read_text(encoding="utf-8")).items():
            store[tuple(map(int, kk.split(",")))] = v
    if DONE.exists():
        done = set(json.loads(DONE.read_text(encoding="utf-8")))
    order = [k for k in order if pool[k][0] not in done]
    if a.limit:
        order = order[:a.limit]
    le_items = [pool[k] for k in order if len(pool[k][2]) in (5, 6)]
    fx_items = [pool[k] for k in order if len(pool[k][2]) not in (5, 6)]
    print(f"pool {len(pool)} variants ({sum(is_sel)} selected); to do: {len(le_items)} low-energy, "
          f"{len(fx_items)} direct; workers={a.workers}", flush=True)
    jobs = [("le", le_items[i:i + a.batch_le]) for i in range(0, len(le_items), a.batch_le)]
    jobs += [("fixed", fx_items[i:i + a.batch_fixed]) for i in range(0, len(fx_items), a.batch_fixed)]
    t0 = time.perf_counter()
    n_ok = n_all = 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, kind, items, stages, fixed_stages) for kind, items in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            rows, secs = f.result()
            for tag, e, l, rec, why in rows:
                n_all += 1
                done.add(tag)
                if rec is not None:
                    n_ok += 1
                    rec["src"] = tag
                    store[(e, l)].append(rec)
            save(store, done)
            print(f"  [{k}/{len(jobs)}] batch of {len(rows)}: ok {sum(r[3] is not None for r in rows)}  [{secs:.0f}s]"
                  f"  total ok {n_ok}/{n_all}  elapsed {time.perf_counter() - t0:.0f}s", flush=True)
    print(f"done: {n_ok}/{n_all} re-converged, {OUT}", flush=True)


if __name__ == "__main__":
    main()
