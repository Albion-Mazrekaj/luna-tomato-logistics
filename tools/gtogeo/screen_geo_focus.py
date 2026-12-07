"""Screen GEO Earth orbits against the focused GEO libraries and write new pairs to try.

    python tools\\gtogeo\\screen_geo_focus.py <out.json> [top_n] [rounds] [skip.json ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import run_gtogeo as rg  # noqa: E402
import run_gto_long as gl  # noqa: E402

gl.LIB_DIR = rg.ROOT / "data" / "processed" / "le_lib_geo"
E_GEO = list(range(260, 280))


def main():
    out = Path(sys.argv[1])
    top_n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    skip = set()
    for p in sys.argv[4:]:
        skip |= set(json.loads(Path(p).read_text()))
    ls = sorted(int(p.stem[2:]) for p in gl.LIB_DIR.glob("l_*.npz") if ".tmp" not in p.name)
    C = np.full((len(E_GEO), len(ls)), 1e6)
    for j, l in enumerate(ls):
        lib = gl.load_lib(l)
        tofp = gl.pass_tof(lib)
        for i, e in enumerate(E_GEO):
            tot, m = rg.screen(lib, rg.earth[e])
            m &= tofp >= 40
            if m.any():
                C[i, j] = tot[m].min()
    pairs = set()
    for i, e in enumerate(E_GEO):
        for j in np.argsort(C[i])[:top_n]:
            pairs.add(f"{e},{ls[j]}")
    Cw = C.copy()
    for _ in range(rounds):
        r, c = linear_sum_assignment(Cw)
        for i, j in zip(r, c):
            pairs.add(f"{E_GEO[i]},{ls[j]}")
            Cw[i, j] = 2e6
    new = sorted(pairs - skip)
    out.write_text(json.dumps(new), encoding="utf-8")
    r, c = linear_sum_assignment(C)
    print(f"{len(ls)} libraries; screened assignment mean {C[r, c].mean():.1f} m/s; {len(new)} new pairs -> {out}")


if __name__ == "__main__":
    main()
