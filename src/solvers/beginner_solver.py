"""Weighted 3-dimensional matching via binary ILP (PuLP).

    max   sum_i w_i x_i
    s.t.  sum_{i: e_i = e} x_i <= 1   for all e
          sum_{i: l_i = l} x_i <= 1   for all l
          sum_{i: d_i = d} x_i <= 1   for all d
          sum_i x_i <= K               (optional cardinality, e.g. 400)
          x_i in {0, 1}

Solver backend: CBC if available (bundled with PuLP < 3), otherwise HiGHS
(``pip install highspy``), otherwise any other installed PuLP solver. If PuLP
cannot be imported at all (e.g. a DLL blocked by Windows Smart App Control) or
has no solver, ``scipy.optimize.milp`` (HiGHS, shipped inside SciPy) is used.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np

try:  # PuLP is optional: Windows Application Control can block its compiled deps
    import pulp
except (ImportError, OSError):  # pragma: no cover - depends on the machine
    pulp = None

from src.utils.io import Transfer

_PREFERRED = ("PULP_CBC_CMD", "HiGHS", "HiGHS_CMD", "COIN_CMD", "GUROBI", "CPLEX_PY", "SCIP_PY", "GLPK_CMD")


@dataclass
class MatchingResult:
    selected: list[int]           # indices into the input list
    objective: float
    status: str
    solver: str
    seconds: float
    best_bound: float | None = None

    @property
    def gap(self) -> float | None:
        """Relative optimality gap (None if the solver gave no bound)."""
        if self.best_bound is None or self.best_bound == 0:
            return None
        return max(0.0, (self.best_bound - self.objective) / abs(self.best_bound))


def pick_solver(name: str | None = None, time_limit: float | None = None, msg: bool = False):
    """Return a PuLP solver instance, preferring CBC then HiGHS."""
    if pulp is None:
        raise RuntimeError("PuLP is not importable")
    available = set(pulp.listSolvers(onlyAvailable=True))
    order = (name,) if name else _PREFERRED
    for n in order:
        if n in available:
            kwargs: dict = {"msg": msg}
            if time_limit is not None:
                kwargs["timeLimit"] = time_limit
            return pulp.getSolver(n, **kwargs)
    raise RuntimeError(
        f"No usable PuLP solver among {order}. Available: {sorted(available)}. "
        "Install one, e.g. `pip install highspy`."
    )


def _binary_var(prob: pulp.LpProblem, name: str) -> pulp.LpVariable:
    """Create a binary variable (PuLP >= 4 registers variables on the problem)."""
    if hasattr(prob, "add_variable"):
        return prob.add_variable(name, lowBound=0, upBound=1, cat="Binary")
    return pulp.LpVariable(name, cat=pulp.LpBinary)


def _status_name(prob: pulp.LpProblem, ret) -> str:
    """Solve status as text across PuLP 2.x (int + LpStatus) and 4.x (LpSolveStats)."""
    if hasattr(ret, "status"):
        st = ret.status
        return getattr(st, "name", str(st))
    if hasattr(pulp, "LpStatus") and hasattr(prob, "status"):
        return pulp.LpStatus[prob.status]
    return str(ret)


def _best_bound(ret) -> float | None:
    b = getattr(ret, "best_bound", None)
    try:
        return float(b) if b is not None and np.isfinite(float(b)) else None
    except (TypeError, ValueError):
        return None


def prune_dominated(transfers: Sequence[Transfer]) -> list[int]:
    """Keep the best weight per (e, l, d) triple and drop non-positive weights."""
    best: dict[tuple[int, int, int], int] = {}
    for k, t in enumerate(transfers):
        if t.weight <= 0:
            continue
        key = (t.e, t.l, t.d)
        if key not in best or t.weight > transfers[best[key]].weight:
            best[key] = k
    return sorted(best.values())


def solve_3dm(
    transfers: Sequence[Transfer],
    max_selected: int | None = None,
    solver_name: str | None = None,
    time_limit: float | None = None,
    msg: bool = False,
) -> MatchingResult:
    """Solve weighted 3DM exactly (or to the time limit)."""
    if pulp is None or solver_name == "scipy":
        return solve_3dm_scipy(transfers, max_selected, time_limit)
    try:
        pick_solver(solver_name, time_limit, msg)
    except RuntimeError:
        return solve_3dm_scipy(transfers, max_selected, time_limit)
    t_start = time.perf_counter()
    idx = prune_dominated(transfers)
    prob = pulp.LpProblem("weighted_3dm", pulp.LpMaximize)
    x = {k: _binary_var(prob, f"x_{k}") for k in idx}
    prob += pulp.lpSum(transfers[k].weight * x[k] for k in idx)

    groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    for k in idx:
        t = transfers[k]
        groups[("e", t.e)].append(k)
        groups[("l", t.l)].append(k)
        groups[("d", t.d)].append(k)
    for (dim, val), ks in groups.items():
        if len(ks) > 1:
            prob += pulp.lpSum(x[k] for k in ks) <= 1, f"{dim}_{val}"
    if max_selected is not None and max_selected < len(idx):
        prob += pulp.lpSum(x.values()) <= max_selected, "cardinality"

    solver = pick_solver(solver_name, time_limit, msg)
    ret = prob.solve(solver)
    selected = [k for k in idx if (x[k].value() or 0) > 0.5]
    return MatchingResult(
        selected=selected,
        objective=float(sum(transfers[k].weight for k in selected)),
        status=_status_name(prob, ret),
        solver=solver.name,
        seconds=time.perf_counter() - t_start,
        best_bound=_best_bound(ret),
    )


def solve_3dm_scipy(
    transfers: Sequence[Transfer],
    max_selected: int | None = None,
    time_limit: float | None = None,
) -> MatchingResult:
    """Same model solved with ``scipy.optimize.milp`` (HiGHS inside SciPy, no PuLP needed)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    t_start = time.perf_counter()
    idx = prune_dominated(transfers)
    n = len(idx)
    if n == 0:
        return MatchingResult([], 0.0, "Empty", "scipy-HiGHS", 0.0, 0.0)
    w = np.array([transfers[k].weight for k in idx])
    groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    for j, k in enumerate(idx):
        t = transfers[k]
        groups[("e", t.e)].append(j)
        groups[("l", t.l)].append(j)
        groups[("d", t.d)].append(j)
    rows, cols = [], []
    r = 0
    for js in groups.values():
        if len(js) > 1:
            rows.extend([r] * len(js))
            cols.extend(js)
            r += 1
    if max_selected is not None and max_selected < n:
        rows.extend([r] * n)
        cols.extend(range(n))
        r += 1
    constraints = []
    if r:
        A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(r, n)).tocsr()
        constraints.append(LinearConstraint(A, -np.inf, np.ones(r) if max_selected is None or max_selected >= n
                                            else np.r_[np.ones(r - 1), max_selected]))
    opts = {"disp": False}
    if time_limit is not None:
        opts["time_limit"] = float(time_limit)
    res = milp(-w, constraints=constraints, integrality=np.ones(n), bounds=Bounds(0, 1), options=opts)
    if res.x is None:
        return MatchingResult([], 0.0, f"scipy status {res.status}: {res.message}", "scipy-HiGHS",
                              time.perf_counter() - t_start)
    sel = [idx[j] for j in np.flatnonzero(res.x > 0.5)]
    bound = getattr(res, "mip_dual_bound", None)
    return MatchingResult(
        selected=sel,
        objective=float(sum(transfers[k].weight for k in sel)),
        status="Optimal" if res.status == 0 else f"scipy status {res.status}",
        solver="scipy-HiGHS",
        seconds=time.perf_counter() - t_start,
        best_bound=-float(bound) if bound is not None and np.isfinite(bound) else None,
    )


def greedy_3dm(transfers: Sequence[Transfer], max_selected: int | None = None) -> MatchingResult:
    """Greedy baseline (heaviest first) — useful as a sanity lower bound."""
    t_start = time.perf_counter()
    used_e: set[int] = set()
    used_l: set[int] = set()
    used_d: set[int] = set()
    sel: list[int] = []
    for k in sorted(range(len(transfers)), key=lambda i: -transfers[i].weight):
        t = transfers[k]
        if t.weight <= 0 or t.e in used_e or t.l in used_l or t.d in used_d:
            continue
        sel.append(k)
        used_e.add(t.e), used_l.add(t.l), used_d.add(t.d)
        if max_selected is not None and len(sel) >= max_selected:
            break
    return MatchingResult(sel, float(sum(transfers[k].weight for k in sel)), "Greedy", "greedy",
                          time.perf_counter() - t_start)


def selection_vector(n: int, selected: Sequence[int]) -> list[int]:
    """Binary vector x (length n) with ones at the selected indices."""
    x = [0] * n
    for k in selected:
        x[k] = 1
    return x