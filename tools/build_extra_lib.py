"""Extra backward-arc libraries (merged by ``main_lowenergy.py refine --extra-lib-dir <dir>``).

Writes ``<out>/l_<l>.npz`` (LEO-range passes only) with a seed different from the base library,
optionally focused on a narrower arrival-excess range (low dvx = cheap long transfers).

    python tools\\build_extra_lib.py --out data\\processed\\le_lib2 --n 60000 --dvx-lo -50 --dvx-hi 60 --moon-ids 1,2,3
    python tools\\build_extra_lib.py --out data\\processed\\le_lib2 --selected     # Moon orbits of the submission's LEO transfers
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main_lowenergy import GTO_GEO, RP_KEEP, parse_ids  # noqa: E402
from src.solvers.lowenergy import build_library  # noqa: E402
from src.utils.io import load_orbits  # noqa: E402


def job(args):
    l, l_aei, n, dvx, tof_max, seed, out = args[:7]
    rp_keep = args[7] if len(args) > 7 and args[7] else RP_KEEP
    t = time.perf_counter()
    lib = build_library(l_aei, n, dvx, tof_max, seed=seed, rmax=max(0.03, rp_keep[1] + 0.005))
    keep = (lib.pass_rp > rp_keep[0]) & (lib.pass_rp < rp_keep[1])
    arcs, inv = np.unique(lib.pass_arc[keep], return_inverse=True)
    tmp = Path(out) / f"l_{l}.tmp.npz"
    np.savez_compressed(tmp, params=lib.params[arcs], pass_arc=inv, pass_t=lib.pass_t[keep],
                        pass_rp=lib.pass_rp[keep], pass_inc=lib.pass_inc[keep], pass_eps=lib.pass_eps[keep])
    tmp.replace(Path(out) / f"l_{l}.npz")
    return l, int(keep.sum()), time.perf_counter() - t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=60000)
    p.add_argument("--dvx-lo", type=float, default=-50.0)
    p.add_argument("--dvx-hi", type=float, default=60.0)
    p.add_argument("--tof-max", type=float, default=120.0)
    p.add_argument("--seed", type=int, default=20000)
    p.add_argument("--moon-ids", default=None)
    p.add_argument("--selected", action="store_true", help="Moon orbits of the current LEO transfers")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--rp-keep", default=None, help="Perigee-radius window kept, nd 'lo,hi' (default LEO range)")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    moon = load_orbits(Path("data/raw/Moon_orbits.txt"))
    ids = parse_ids(a.moon_ids) if a.moon_ids else []
    if a.selected:
        x = np.asarray(json.loads(Path("data/processed/submission_advanced.json").read_text())[0]["decisionVector"]).reshape(400, 21)
        ids += [int(r[1]) for r in x if r[0] >= 0 and int(r[0]) not in GTO_GEO]
    ids = [l for l in dict.fromkeys(ids) if not (a.out / f"l_{l}.npz").exists()]
    print(f"extra libraries to build: {len(ids)} (n={a.n}, dvx {a.dvx_lo}..{a.dvx_hi}, ToF<={a.tof_max} d)", flush=True)
    t0 = time.perf_counter()
    rp_keep = tuple(float(v) for v in a.rp_keep.split(",")) if a.rp_keep else None
    jobs = [(l, moon[l], a.n, (a.dvx_lo, a.dvx_hi), a.tof_max, a.seed + l, str(a.out), rp_keep) for l in ids]
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            l, npass, secs = f.result()
            print(f"  [{k}/{len(jobs)}] l={l}: {npass} passes [{secs:.0f}s] elapsed {time.perf_counter() - t0:.0f}s",
                  flush=True)


if __name__ == "__main__":
    main()
