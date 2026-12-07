"""Feasibility checks and scoring for Advanced-track decision vectors."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from config.constants import (
    HORIZON_ND,
    IDX_D,
    IDX_E,
    IDX_L,
    IDX_T0,
    IDX_T1,
    IDX_T2,
    ORBIT_TOLERANCE,
    SL_DV0,
    SL_DV1,
    SL_DV2,
    SL_STATE,
)
from src.evaluation.mass_calculator import TimeMode, delivered_mass_from_chunk
from src.physics.propagator import propagate_transfer
from src.utils.io import Transfer, split_decision_vector
from src.utils.kepler import earth_aei, moon_aei

AEI = tuple[float, float, float]


def aei_matches(actual: AEI, target: AEI, tol: float = ORBIT_TOLERANCE) -> bool:
    """True if |a|, |e|, |i| differences are all within ``tol``."""
    return all(abs(x - y) <= tol for x, y in zip(actual, target))


def check_uniqueness(e_ids: list[int], l_ids: list[int], d_ids: list[int]) -> list[str]:
    """Return error strings for any repeated e, l or d among active transfers."""
    errs = []
    for name, ids in (("e", e_ids), ("l", l_ids), ("d", d_ids)):
        seen: set[int] = set()
        dup = {i for i in ids if i in seen or seen.add(i)}
        if dup:
            errs.append(f"duplicate {name} ids: {sorted(dup)}")
    return errs


def check_matching(selection: list[Transfer]) -> bool:
    """Beginner track: True if no e, l or d is used twice."""
    return not check_uniqueness([t.e for t in selection], [t.l for t in selection], [t.d for t in selection])


@dataclass
class TransferReport:
    slot: int
    e: int
    l: int
    d: int
    feasible: bool
    mass: float
    errors: list[str] = field(default_factory=list)


@dataclass
class Evaluation:
    total_mass: float
    feasible: bool
    transfers: list[TransferReport]
    global_errors: list[str]


def evaluate_chunk(
    slot: int,
    c: np.ndarray,
    earth_orbits: dict[int, AEI],
    moon_orbits: dict[int, AEI],
    ltl: dict[tuple[int, int], float],
    tol: float = ORBIT_TOLERANCE,
    mode: TimeMode = "duration",
) -> TransferReport:
    """Validate and score one active 21-value chunk."""
    e, l, d = int(c[IDX_E]), int(c[IDX_L]), int(c[IDX_D])
    rep = TransferReport(slot, e, l, d, False, 0.0)
    t0, t1, t2 = float(c[IDX_T0]), float(c[IDX_T1]), float(c[IDX_T2])
    state0 = np.asarray(c[SL_STATE], float)
    dv0, dv1, dv2 = (np.asarray(c[s], float) for s in (SL_DV0, SL_DV1, SL_DV2))

    if e not in earth_orbits:
        rep.errors.append(f"unknown Earth orbit {e}")
    if l not in moon_orbits:
        rep.errors.append(f"unknown Moon orbit {l}")
    if (l, d) not in ltl:
        rep.errors.append(f"no capacity entry for (l={l}, d={d})")
    if min(t0, t1, t2) < 0:
        rep.errors.append("negative time")
    if t0 + t1 + t2 > HORIZON_ND + 1e-12:
        rep.errors.append("transfer exceeds 200-day horizon")
    if rep.errors:
        return rep

    if not aei_matches(earth_aei(state0), earth_orbits[e], tol):
        rep.errors.append("initial state not on Earth orbit")
        return rep

    # rtol 1e-13: closer to ESA's heyoka (tol 1e-16) than the 1e-12 used to build transfers
    _, final, ok = propagate_transfer(t0, state0, dv0, dv1, dv2, t1, t2, rtol=1e-13, atol=1e-13)
    if not ok:
        rep.errors.append("propagation failed or impact sphere crossed")
        return rep
    if not aei_matches(moon_aei(final), moon_orbits[l], tol):
        rep.errors.append("final state not on Moon orbit")
        return rep

    rep.mass = delivered_mass_from_chunk(t0, dv0, dv1, dv2, t1, t2, ltl[(l, d)], mode)
    rep.feasible = True
    return rep


def evaluate_decision_vector(
    x: np.ndarray,
    earth_orbits: dict[int, AEI],
    moon_orbits: dict[int, AEI],
    ltl: dict[tuple[int, int], float],
    tol: float = ORBIT_TOLERANCE,
    mode: TimeMode = "duration",
) -> Evaluation:
    """Full local evaluation of an 8400-long decision vector."""
    chunks = split_decision_vector(x)
    active = [(k, c) for k, c in enumerate(chunks) if int(c[IDX_E]) != -1]
    g_err = check_uniqueness(
        [int(c[IDX_E]) for _, c in active],
        [int(c[IDX_L]) for _, c in active],
        [int(c[IDX_D]) for _, c in active],
    )
    reports = [evaluate_chunk(k, c, earth_orbits, moon_orbits, ltl, tol, mode) for k, c in active]
    feasible = not g_err and all(r.feasible for r in reports)
    return Evaluation(sum(r.mass for r in reports), feasible, reports, g_err)
