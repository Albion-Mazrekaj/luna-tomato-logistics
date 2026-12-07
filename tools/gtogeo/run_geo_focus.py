"""GEO pairs against the focused GEO libraries (data/processed/le_lib_geo, built with
tools/build_extra_lib.py --rp-keep 0.100,0.120), using the fork's pair solver (Newton with the
node-mode fallback, run_gto_long.job_pair). Records are merged into trajectories_gtogeo.json.

    python tools\\gtogeo\\run_geo_focus.py data\\processed\\pairs_geo.json [workers]
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import run_gtogeo as rg  # noqa: E402  (chdir to the repo root)
import run_gto_long as gl  # noqa: E402
from gtogeo_store import merge_save  # noqa: E402

gl.LIB_DIR = rg.ROOT / "data" / "processed" / "le_lib_geo"  # set at import, so worker processes see it too


def job(e, l):
    return gl.job_pair(e, l)


def main():
    pairs = [tuple(map(int, k.split(","))) for k in json.loads(Path(sys.argv[1]).read_text())]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    pairs = [(e, l) for e, l in pairs if gl.lib_path(l).exists()]
    print(f"{len(pairs)} pairs with a focused GEO library", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(job, e, l) for e, l in pairs]
        for k, f in enumerate(as_completed(futs), 1):
            e, l, recs, secs = f.result()
            n_add = merge_save(rg.OUT, e, l, recs)
            print(f"  [{k}/{len(pairs)}] e={e} l={l}: +{n_add} ("
                  + ", ".join(f"{r['dv']:.0f}/{r['tof_days']:.0f}d" for r in recs)
                  + f")  [{secs:.0f}s] elapsed {time.perf_counter() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
