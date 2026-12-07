"""Combine optimised trajectories into the best set of <= 400 transfers.

Key observation: the trajectory of a transfer depends only on (e, l); the
destination d only changes the capacity cap ``(200 - DT) * c_ld``. So we
optimise one trajectory per (e, l) pair, expand it over all destinations d with
a capacity entry for l, and solve a weighted 3DM (with cardinality <= 400) on
the resulting (e, l, d, m_d) candidates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from config.constants import IDX_D, MAX_TRANSFERS, nd_to_days
from src.evaluation.mass_calculator import TimeMode, delivered_mass_from_chunk
from src.solvers.beginner_solver import MatchingResult, solve_3dm
from src.solvers.grasp import Grasp
from src.solvers.trajectory_opt import TransferSolution
from src.utils.io import Transfer, build_decision_vector

AEI = tuple[float, float, float]


@dataclass
class Candidate:
    transfer: Transfer
    chunk: np.ndarray


def screen_pairs(
    earth_orbits: dict[int, AEI],
    moon_orbits: dict[int, AEI],
    max_pairs: int | None = None,
) -> list[tuple[int, int]]:
    """Cheap heuristic ranking of (e, l) pairs to optimise first.

    Prefers high-apogee Earth orbits (less DV to reach the Moon) and low-energy
    (large a) Moon orbits (cheaper capture). Replace with a better proxy (e.g.
    patched-conic DV estimate) once the real data are in.
    """
    def score(e: int, l: int) -> float:
        ae, ee, _ = earth_orbits[e]
        al, el, _ = moon_orbits[l]
        return -(ae * (1 + ee)) - 0.5 * al  # lower is better

    pairs = sorted(((e, l) for e in earth_orbits for l in moon_orbits), key=lambda p: score(*p))
    return pairs[:max_pairs] if max_pairs else pairs


def expand_destinations(
    solutions: Iterable[TransferSolution],
    ltl: dict[tuple[int, int], float],
    mode: TimeMode = "duration",
    top_d: int | None = 60,
) -> list[Candidate]:
    """Turn per-(e, l) trajectories into per-(e, l, d) candidates.

    ``top_d`` keeps, for every Moon orbit l, only the ``top_d`` destinations with the
    highest capacity c_ld. For a fixed trajectory m_d = min(m_l, (200-DT) c_ld) grows with
    c_ld, so these are the best destinations for every transfer through l; keeping a
    handful leaves room to resolve destination clashes while shrinking the matching
    problem ~7x (400 -> 60 per trajectory; tests showed no loss from 40 up). ``None`` keeps all destinations.
    """
    by_l: dict[int, list[int]] = {}
    for (l, d) in ltl:
        by_l.setdefault(l, []).append(d)
    if top_d is not None:
        for l, ds in by_l.items():
            by_l[l] = sorted(ds, key=lambda d: -ltl[(l, d)])[:top_d]
    out: list[Candidate] = []
    for sol in solutions:
        c = sol.chunk
        for d in by_l.get(sol.l, []):
            m = delivered_mass_from_chunk(c[3], c[10:13], c[13:16], c[16:19], c[19], c[20], ltl[(sol.l, d)], mode)
            if m <= 0:
                continue
            chunk = c.copy()
            chunk[IDX_D] = d
            out.append(Candidate(Transfer(sol.e, sol.l, d, m), chunk))
    return out


def select_network(
    candidates: Sequence[Candidate],
    max_transfers: int = MAX_TRANSFERS,
    time_limit: float | None = 600.0,
    grasp_seconds: float = 30.0,
) -> tuple[np.ndarray, MatchingResult]:
    """Pick the mass-maximising feasible subset and pack the decision vector.

    Runs the exact MILP and, as a safety net, GRASP; the better result wins. This
    guarantees a good answer even if the MILP stops at its time limit with a poor
    incumbent.
    """
    transfers = [c.transfer for c in candidates]
    n_e = len({t.e for t in transfers})
    cap = max_transfers if n_e > max_transfers else None  # <=400 is automatic if <=400 Earth orbits
    # large models: build the sparse matrix directly (scipy.optimize.milp, HiGHS) - PuLP is slow to build them
    solver_name = "scipy" if len(transfers) > 100000 else None
    res = solve_3dm(transfers, max_selected=cap, time_limit=time_limit, solver_name=solver_name)
    if not res.status.lower().startswith("optimal") and grasp_seconds > 0 and cap is None:
        g = Grasp(transfers).run(time_limit=grasp_seconds, seed=0, elite_prob=0.8,
                                 initial=res.selected or None)
        if g.objective > res.objective + 1e-9:
            res = MatchingResult(g.selected, g.objective, f"GRASP (MILP: {res.status})", "grasp",
                                 res.seconds + g.seconds)
    chunks = [candidates[k].chunk for k in res.selected]
    return build_decision_vector(chunks), res


def summarise(candidates: Sequence[Candidate], res: MatchingResult) -> str:
    """Human-readable one-line summary of a network selection."""
    sel = [candidates[k] for k in res.selected]
    if not sel:
        return "No transfers selected."
    dts = [nd_to_days(c.chunk[19] + c.chunk[20]) for c in sel]
    return (f"{len(sel)} transfers, total m_d = {res.objective:,.1f} kg, "
            f"mean ToF = {np.mean(dts):.1f} d, solver = {res.solver} ({res.status})")