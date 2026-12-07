"""Re-centre each transfer's DV2 on a near-machine-precision propagation.

ESA's evaluator integrates with heyoka at tol 1e-16; our transfers were built at rtol 1e-12, so
on long, sensitive arcs the arrival state the evaluator sees differs slightly from ours (up to
~5e-7 in e or i, against a 1e-6 tolerance). Here the arrival is re-propagated with DOP853 at
rtol = atol = 2.5e-14 (SciPy's floor is ~2.2e-14), DV2 is re-derived from that state, and the
transfer is re-checked at 1e-13 and 2.5e-14. A new DV2 is kept only if the worst deviation
over the two gets smaller (1e-12 is too coarse to say what heyoka at 1e-16 will see). The submission is rewritten only if every transfer still
passes the full official check.

    python tools\\polish_official.py [--workers 3] [--src data\\processed\\official\\submission_official.json]
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.physics.bcp_model import bcp_rhs  # noqa: E402
from src.utils.io import load_orbits  # noqa: E402
from src.utils.kepler import best_insertion_dv, moon_aei  # noqa: E402

TOLS = (1e-13, 2.5e-14)  # the most accurate propagations we have (ESA: heyoka, tol 1e-16)


def arrival(c: np.ndarray, rtol: float) -> np.ndarray:
    s = c[4:10].copy()
    s[3:] += c[10:13]
    t0, T1, T2 = c[3], c[19], c[20]
    a = solve_ivp(bcp_rhs, (t0, t0 + T1), s, method="DOP853", rtol=rtol, atol=rtol, vectorized=True)
    s = a.y[:, -1].copy()
    s[3:] += c[13:16]
    b = solve_ivp(bcp_rhs, (t0 + T1, t0 + T1 + T2), s, method="DOP853", rtol=rtol, atol=rtol, vectorized=True)
    return b.y[:, -1]


def worst_dev(c: np.ndarray, befores: list, l_aei) -> float:
    w = 0.0
    for bf in befores:
        el = np.array(moon_aei(np.concatenate([bf[:3], bf[3:] + c[16:19]])))
        w = max(w, float(np.max(np.abs(el - np.asarray(l_aei)))))
    return w


def job(c):
    """Centre the insertion on the most accurate (2.5e-14) arc: re-pick T2 there (arrivals often sit
    exactly on the orbit's periapsis radius, where a slightly different arc makes the old instant
    infeasible), re-derive DV2, and keep it if the 2.5e-14 deviation drops while the 1e-13 one stays
    below 8e-7. Returns (chunk, deviation at 2.5e-14 before, after, worst over TOLS after)."""
    from src.solvers.lowenergy import best_insertion_time

    moon = load_orbits(ROOT / "data/raw/Moon_orbits.txt")
    c = np.asarray(c, float)
    l_aei = moon[int(c[1])]
    befores = [arrival(c, t) for t in TOLS]
    d_old = worst_dev(c, befores[-1:], l_aei)
    w_old = worst_dev(c, befores, l_aei)
    best = (c, d_old, w_old)
    cands = [c]
    T2 = best_insertion_time(c[3], c[4:10], c[10:13], c[19], c[19] + c[20], l_aei, window=0.05, rtol=TOLS[-1])
    if T2 is not None:
        c1 = c.copy()
        c1[20] = T2
        cands.append(c1)
    for cc in cands:
        bf = arrival(cc, TOLS[-1]) if cc is not c else befores[-1]
        ins = best_insertion_dv(bf, *l_aei)
        if ins is None:
            continue
        c2 = cc.copy()
        c2[16:19] = ins[0]
        bfs = [arrival(c2, t) for t in TOLS[:-1]] + [bf]
        d_new, w_new = worst_dev(c2, bfs[-1:], l_aei), worst_dev(c2, bfs, l_aei)
        if d_new < best[1] and w_new < 8e-7:
            best = (c2, d_new, w_new)
    return best[0], d_old, best[1], best[2]


def main():
    argv = sys.argv[1:]
    workers = int(argv[argv.index("--workers") + 1]) if "--workers" in argv else 3
    src = Path(argv[argv.index("--src") + 1]) if "--src" in argv else ROOT / "data/processed/official/submission_official.json"
    sub = json.loads(src.read_text(encoding="utf-8"))
    x = np.asarray(sub[0]["decisionVector"], float).reshape(-1, 21)
    act = [k for k in range(len(x)) if x[k, 0] >= 0]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(job, [x[k] for k in act], chunksize=4))
    d_old = np.array([r[1] for r in res])
    d_new = np.array([r[2] for r in res])
    w_new = np.array([r[3] for r in res])
    changed = int(sum(not np.array_equal(r[0], x[k]) for k, r in zip(act, res)))
    print(f"a/e/i deviation at rtol 2.5e-14 (best estimate of what ESA sees): before max {d_old.max():.2e} "
          f"(median {np.median(d_old):.2e}), after max {d_new.max():.2e} (median {np.median(d_new):.2e}); "
          f"re-centred {changed}")
    print(f"  worst over rtol {TOLS} after: max {w_new.max():.2e}; transfers with 2.5e-14 deviation > 3e-7: "
          f"{int((d_new > 3e-7).sum())}")
    x2 = x.copy()
    for k, r in zip(act, res):
        x2[k] = r[0]
    from tools.official_check import check
    r = check(x2)
    print(f"official check after polish: pass={r['pass']} worst Moon {r['worst_m']}, total {r['total']:,.1f} kg")
    if r["pass"]:
        sub[0]["decisionVector"] = [float(v) for v in x2.ravel()]
        src.write_text(json.dumps(sub), encoding="utf-8")
        score = src.with_name(src.stem + ".score.json")
        if score.exists():
            d = json.loads(score.read_text())
            d["total_mass"] = r["total"]
            score.write_text(json.dumps(d), encoding="utf-8")
        print(f"written {src}")
    else:
        print("not written")


if __name__ == "__main__":
    main()
