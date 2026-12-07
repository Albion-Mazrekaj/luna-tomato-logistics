"""LP upper bound (and optional MILP) for the (variant, destination) matching of the current pool.

Columns y[v, d] for each Pareto variant v = (e, l, dv, ToF) and destination d in a candidate set
(the top-K destinations of l by capacity plus every d for which l is among d's top-K Moon orbits).
Rows: each e, l, d used at most once.  Value: min(m_l(v), (200 - ToF_v) * c_ld).

Run from the repo root:
    python tools\\match_lp.py                 # LP bound vs current submission
    python tools\\match_lp.py --milp 600      # also solve the MILP (time limit, seconds)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.constants import nd_to_days  # noqa: E402
from main_advanced import load_cache, load_pool  # noqa: E402
from src.evaluation.mass_calculator import landed_mass  # noqa: E402
from src.utils.io import load_ltl, load_orbits  # noqa: E402


def build(pool, C, k_l=40, k_d=25, min_val=1.0, extra_ld=()):
    keys = list(pool)
    ve = np.array([k[0] for k in keys])
    vl = np.array([k[1] for k in keys])
    vm = np.array([float(landed_mass(pool[k][1])) for k in keys])
    vt = np.array([float(nd_to_days(pool[k][0][19] + pool[k][0][20])) for k in keys])
    cand = [set(np.argsort(-C[l])[:k_l].tolist()) for l in range(400)]
    top_l_of_d = np.argsort(-C, axis=0)[:k_d]  # (k_d, 400)
    for d in range(400):
        for l in top_l_of_d[:, d]:
            cand[int(l)].add(d)
    for l, d in extra_ld:
        cand[l].add(d)
    cols_v, cols_d, vals = [], [], []
    for j in range(len(keys)):
        ds = np.fromiter(cand[vl[j]], int)
        w = np.minimum(vm[j], (200.0 - vt[j]) * C[vl[j], ds])
        ok = w > min_val
        cols_v.append(np.full(ok.sum(), j))
        cols_d.append(ds[ok])
        vals.append(w[ok])
    cv, cd, w = np.concatenate(cols_v), np.concatenate(cols_d), np.concatenate(vals)
    return keys, ve, vl, cv, cd, w


def solve(keys, ve, vl, cv, cd, w, integer=False, time_limit=600.0, start=None):
    import highspy

    n = len(w)
    e_ids = {e: i for i, e in enumerate(sorted(set(ve.tolist())))}
    rows_e = np.array([e_ids[ve[j]] for j in cv])
    rows_l = len(e_ids) + vl[cv]
    rows_d = len(e_ids) + 400 + cd
    nrow = len(e_ids) + 800
    A = sp.csc_matrix((np.ones(3 * n), (np.concatenate([rows_e, rows_l, rows_d]), np.tile(np.arange(n), 3))),
                      shape=(nrow, n))
    h = highspy.Highs()
    h.setOptionValue("output_flag", True)
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("threads", 2)
    inf = highspy.kHighsInf
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = n, nrow
    lp.col_cost_ = -w
    lp.col_lower_ = np.zeros(n)
    lp.col_upper_ = np.ones(n)
    lp.row_lower_ = np.full(nrow, -inf)
    lp.row_upper_ = np.ones(nrow)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr
    lp.a_matrix_.index_ = A.indices
    lp.a_matrix_.value_ = A.data
    if integer:
        lp.integrality_ = [highspy.HighsVarType.kInteger] * n
    h.passModel(lp)
    if integer and start is not None:
        sol = highspy.HighsSolution()
        sol.col_value = list(start)
        sol.value_valid = True
        h.setSolution(sol)
    h.run()
    info = h.getInfo()
    x = np.array(h.getSolution().col_value)
    if integer and info.primal_solution_status != 2:  # no feasible integer solution (e.g. time limit)
        print("  (MILP returned no feasible solution; ignoring its column values)", flush=True)
        return 0.0, np.zeros(n), info
    if not integer and h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError(f"LP not solved to optimality: {h.modelStatusToString(h.getModelStatus())}")
    return -info.objective_function_value, x, info


def greedy_fill(sel, cols, ve, vl, cv, cd, w, prio):
    """Make ``sel`` conflict-free (drop later duplicates), then add columns from ``cols`` by
    descending ``prio`` while e, l and d stay unique."""
    ue, ul, ud, out = set(), set(), set(), []
    for j in list(sel) + [int(c) for c in cols[np.argsort(-prio[cols])]]:
        e, l, d = ve[cv[j]], vl[cv[j]], cd[j]
        if e in ue or l in ul or d in ud:
            continue
        ue.add(e)
        ul.add(l)
        ud.add(d)
        out.append(j)
    return np.array(out, int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--milp", type=float, default=0.0, help="MILP time limit [s] (0 = LP only)")
    ap.add_argument("--k-l", type=int, default=40)
    ap.add_argument("--k-d", type=int, default=25)
    ap.add_argument("--apply", action="store_true", help="Validate the MILP picks and write the submission if better")
    ap.add_argument("--skip-lp", action="store_true")
    ap.add_argument("--dive", type=float, default=0.0, help="LP dive: residual MILP time limit [s]")
    ap.add_argument("--official", action="store_true",
                    help="official-evaluator model: only data/processed/official caches, writes "
                         "data/processed/official/submission_official.json")
    a = ap.parse_args()
    earth = load_orbits(Path("data/raw/Earth_orbits.txt"))
    moon = load_orbits(Path("data/raw/Moon_orbits.txt"))
    ltl = load_ltl(Path("data/raw/LTL.txt"))
    C = np.zeros((400, 400))
    for (l, d), c in ltl.items():
        C[l, d] = c
    if a.official:
        cache = {}
        extra = sorted(Path("data/processed/official").glob("trajectories_official*.json"))
        extra = [p for p in extra if not p.stem.endswith("_done")]
    else:
        cache = load_cache(Path("data/processed/trajectories.json"))
        extra = sorted(p for p in Path("data/processed").glob("trajectories_le*.json") if not p.stem.endswith("_tried"))
        extra.append(Path("data/processed/trajectories_gtogeo.json"))
        if Path("data/processed/fast/trajectories_fast.json").exists():
            extra.append(Path("data/processed/fast/trajectories_fast.json"))
    print("caches:", ", ".join(p.name for p in extra), flush=True)
    pool = load_pool(cache, extra, earth, moon)
    t = time.perf_counter()
    sub_path = submission_path(a)
    cur = set()
    if sub_path.exists():
        x = np.asarray(json.loads(sub_path.read_text())[0]["decisionVector"]).reshape(400, 21)
        cur = {(int(r[0]), int(r[1]), int(r[2])) for r in x if r[0] >= 0}
    keys, ve, vl, cv, cd, w = build(pool, C, a.k_l, a.k_d, extra_ld=[(l, d) for _, l, d in cur])
    print(f"pool {len(keys)} variants, {len(w)} columns  [{time.perf_counter() - t:.0f}s]", flush=True)
    covered = {(ve[cv[j]], vl[cv[j]], cd[j]) for j in range(len(w))}
    print(f"current triples covered by the column set: {len(cur & covered)}/{len(cur)}")
    if not a.skip_lp:
        obj, xs, info = solve(keys, ve, vl, cv, cd, w, time_limit=2400.0)
        print(f"LP upper bound: {obj:,.1f} kg")
    if a.dive:
        # LP dive: fix near-integral columns, drop conflicting ones, solve the rest as a small MILP
        fixed = np.nonzero(xs > 0.999)[0]
        ue, ul, ud = set(ve[cv[fixed]].tolist()), set(vl[cv[fixed]].tolist()), set(cd[fixed].tolist())
        free = np.array([j for j in range(len(w)) if xs[j] <= 0.999 and ve[cv[j]] not in ue
                         and vl[cv[j]] not in ul and cd[j] not in ud], int)
        print(f"dive: {len(fixed)} fixed ({w[fixed].sum():,.1f} kg), {len(free)} free columns", flush=True)
        obj_r, xr, info_r = solve(keys, ve, vl, cv[free], cd[free], w[free], integer=True, time_limit=a.dive)
        print(f"residual MILP: {obj_r:,.1f} kg (gap {info_r.mip_gap:.2e}) -> total {w[fixed].sum() + obj_r:,.1f} kg")
        sel = greedy_fill(np.concatenate([fixed, free[xr > 0.5]]), free, ve, vl, cv, cd, w, xs * 1e6 + w)
        print(f"dive selection: {len(sel)} transfers, {w[sel].sum():,.1f} kg", flush=True)
        apply_sel(a, sel, keys, pool, cv, cd, earth, moon, ltl)
        return
    if a.milp > 0:
        # MIP start: the current submission's triples, each with its best pool variant
        start = np.zeros(len(w))
        best_col = {}
        for j in range(len(w)):
            t3 = (ve[cv[j]], vl[cv[j]], cd[j])
            if t3 in cur and (t3 not in best_col or w[j] > w[best_col[t3]]):
                best_col[t3] = j
        start[list(best_col.values())] = 1.0
        print(f"MIP start value: {w[start > 0.5].sum():,.1f} kg", flush=True)
        obj2, xs2, info2 = solve(keys, ve, vl, cv, cd, w, integer=True, time_limit=a.milp, start=start)
        print(f"MILP: {obj2:,.1f} kg  (mip gap {info2.mip_gap:.2e})")
        apply_sel(a, np.nonzero(xs2 > 0.5)[0], keys, pool, cv, cd, earth, moon, ltl)


def submission_path(a) -> Path:
    if a.official:
        return Path("data/processed/official/submission_official.json")
    return Path("data/processed/submission_advanced.json")


def apply_sel(a, sel, keys, pool, cv, cd, earth, moon, ltl):
    """Validate the selected columns and write the submission if it scores higher than the saved one."""
    if not a.apply:
        return
    from src.evaluation.validator import evaluate_decision_vector
    from src.utils.io import build_decision_vector, write_submission
    chunks = []
    for j in sel:
        c = pool[keys[cv[j]]][0].copy()
        c[2] = cd[j]
        chunks.append(c)
    xv = build_decision_vector(chunks)
    ev = evaluate_decision_vector(xv, earth, moon, ltl, mode="duration")
    print(f"validator: feasible={ev.feasible} total m_d = {ev.total_mass:,.1f} kg ({len(chunks)} transfers)")
    out = submission_path(a)
    score = out.with_name(out.stem + ".score.json")
    prev = float(json.loads(score.read_text())["total_mass"]) if score.exists() else 0.0
    if ev.feasible and ev.total_mass > prev + 1e-6:
        write_submission(out, xv, "trajectory-matching" if a.official else "advanced")
        score.write_text(
            json.dumps({"total_mass": ev.total_mass, "transfers": len(chunks)}), encoding="utf-8")
        print(f"Submission written ({prev:,.1f} -> {ev.total_mass:,.1f} kg)")
    else:
        print(f"Not written (existing {prev:,.1f} kg)")


if __name__ == "__main__":
    main()
