"""Which new (e, l) pairs would the capacity-aware matching use?  ("virtual" variants)

Adds screened estimates from the focused libraries (le_lib2) as virtual variants, per LEO Earth
orbit its ``--top-l`` best Moon orbits in each ToF window, with a DV margin. Solves the LP
relaxation + dive over real + virtual variants (tools/match_lp.py machinery) and writes the
virtual pairs in the solution (plus LP-support pairs) as a refine list.

    python tools\\virtual_match.py --top-l 15 --margin 8 --out data\\processed\\pairs_virtual.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.constants import nd_to_days  # noqa: E402
from main_advanced import load_cache, load_pool  # noqa: E402
from main_lowenergy import GTO_GEO, load_lib, score_passes  # noqa: E402
from src.evaluation.mass_calculator import landed_mass  # noqa: E402
from src.utils.io import load_ltl, load_orbits  # noqa: E402
from tools.lib2_pairs import load_l2  # noqa: E402
from tools.match_lp import build, greedy_fill, solve  # noqa: E402

WINDOWS = ((50.0, 85.0), (85.0, 125.0))
BASE_WINDOWS = ((0.0, 25.0), (25.0, 45.0), (45.0, 60.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-l", type=int, default=15)
    ap.add_argument("--margin", type=float, default=8.0, help="DV added to the screened estimate [m/s]")
    ap.add_argument("--dive", type=float, default=300.0)
    ap.add_argument("--lib-dir", type=Path, default=Path("data/processed/le_lib2"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", action="store_true", help="Also screen the base libraries (ToF <= 60 d windows)")
    ap.add_argument("--lib3", action="store_true", help="Also screen le_lib3")
    ap.add_argument("--hm", action="store_true", help="Also screen le_lib_hm (HLO, ToF 25-62 d windows)")
    ap.add_argument("--with-gto", action="store_true", help="Also screen the GTO Earth orbits (perigee in LEO range)")
    ap.add_argument("--k-l", type=int, default=60)
    ap.add_argument("--k-d", type=int, default=40)
    a = ap.parse_args()
    earth = load_orbits(Path("data/raw/Earth_orbits.txt"))
    moon = load_orbits(Path("data/raw/Moon_orbits.txt"))
    ltl = load_ltl(Path("data/raw/LTL.txt"))
    C = np.zeros((400, 400))
    for (l, d), c in ltl.items():
        C[l, d] = c
    extra = sorted(p for p in Path("data/processed").glob("trajectories_le*.json") if not p.stem.endswith("_tried"))
    extra.append(Path("data/processed/trajectories_gtogeo.json"))
    pool = load_pool(load_cache(Path("data/processed/trajectories.json")), extra, earth, moon)
    real_pairs = {k[:2] for k in pool}
    t = time.perf_counter()
    es = [e for e in earth if e not in GTO_GEO or (a.with_gto and not 260 <= e < 280)]
    sources = [("lib2", a.lib_dir, WINDOWS)]
    if a.lib3:
        sources.append(("lib3", Path("data/processed/le_lib3"), WINDOWS))
    if a.hm:
        hw = ((25.0, 40.0), (40.0, 48.0), (48.0, 55.0), (55.0, 62.0))
        sources.append(("libhm", Path("data/processed/le_lib_hm"), hw))
        if Path("data/processed/le_lib_hm2").exists():
            sources.append(("libhm2", Path("data/processed/le_lib_hm2"), hw))
        if Path("data/processed/le_lib_hm3").exists():
            sources.append(("libhm3", Path("data/processed/le_lib_hm3"), hw))
    if a.base:
        sources.append(("base", Path("data/processed/le_lib"), BASE_WINDOWS))
    n_virt = 0
    for tag, ldir, wins in sources:
        if tag != "base":
            ls = sorted(int(p.stem[2:]) for p in ldir.glob("l_*.npz") if ".tmp" not in p.name)
        else:
            ls = sorted(int(p.stem[4:]) for p in ldir.glob("lib_*.npz"))
        est = np.full((len(es), len(ls), len(wins)), np.inf)
        tofs = np.zeros_like(est)
        for j, l in enumerate(ls):
            lib = load_l2(ldir, l, moon[l]) if tag != "base" else load_lib(l)
            tofd = nd_to_days(lib.tof)
            for i, e in enumerate(es):
                score, tot = score_passes(lib, earth[e])
                for w, (lo, hi) in enumerate(wins):
                    m = np.isfinite(score) & (tofd >= lo) & (tofd < hi)
                    if m.any():
                        q = np.nonzero(m)[0][np.argmin(score[m])]
                        est[i, j, w], tofs[i, j, w] = tot[q], tofd[q]
        print(f"screened {tag}: {len(es)}x{len(ls)} in {time.perf_counter() - t:.0f}s", flush=True)
        for i, e in enumerate(es):
            for w in range(len(wins)):
                for j in np.argsort(est[i, :, w])[: a.top_l]:
                    if not np.isfinite(est[i, j, w]):
                        continue
                    ch = np.zeros(21)
                    tof_nd = tofs[i, j, w] * 86400.0 / 3.7567696752e5
                    ch[19] = ch[20] = tof_nd / 2
                    pool[(e, ls[j], f"virtual_{tag}{w}")] = (ch, float(est[i, j, w] + a.margin))
                    n_virt += 1
    print(f"virtual variants: {n_virt}; pool {len(pool)}", flush=True)
    x = np.asarray(json.loads(Path("data/processed/submission_advanced.json").read_text())[0]["decisionVector"]).reshape(400, 21)
    cur = {(int(r[0]), int(r[1]), int(r[2])) for r in x if r[0] >= 0}
    keys, ve, vl, cv, cd, w = build(pool, C, a.k_l, a.k_d, extra_ld=[(l, d) for _, l, d in cur])
    print(f"{len(w)} columns", flush=True)
    obj, xs, _ = solve(keys, ve, vl, cv, cd, w, time_limit=3000.0)
    print(f"LP (real + virtual): {obj:,.1f} kg", flush=True)
    fixed = np.nonzero(xs > 0.999)[0]
    ue, ul, ud = set(ve[cv[fixed]].tolist()), set(vl[cv[fixed]].tolist()), set(cd[fixed].tolist())
    free = np.array([j for j in range(len(w)) if xs[j] <= 0.999 and ve[cv[j]] not in ue and vl[cv[j]] not in ul
                     and cd[j] not in ud], int)
    obj_r, xr, _ = solve(keys, ve, vl, cv[free], cd[free], w[free], integer=True, time_limit=a.dive)
    sel = greedy_fill(np.concatenate([fixed, free[xr > 0.5]]), free, ve, vl, cv, cd, w, xs * 1e6 + w)
    print(f"dive (real + virtual): {w[sel].sum():,.1f} kg", flush=True)
    for src in ("lib2", "lib3", "libhm", "libhm2", "libhm3", "base"):
        tagp = f"virtual_{src}"
        virt_sel = sorted({f"{keys[cv[j]][0]},{keys[cv[j]][1]}" for j in sel if str(keys[cv[j]][2]).startswith(tagp)})
        support = sorted({f"{keys[cv[j]][0]},{keys[cv[j]][1]}" for j in np.nonzero(xs > 0.05)[0]
                          if str(keys[cv[j]][2]).startswith(tagp)})
        virt_sel = [p for p in virt_sel if tuple(map(int, p.split(","))) not in real_pairs]
        support = [p for p in support if tuple(map(int, p.split(","))) not in real_pairs and p not in virt_sel]
        out = virt_sel + support
        path = a.out.with_name(a.out.stem + f"_{src}.json")
        path.write_text(json.dumps(out), encoding="utf-8")
        print(f"[{src}] virtual pairs used by the dive: {len(virt_sel)}, extra LP-support pairs: {len(support)} -> {path}")


if __name__ == "__main__":
    main()
