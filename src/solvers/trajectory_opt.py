"""PyGMO problem for a single Earth-orbit -> Moon-orbit 3-impulse transfer.

Decision variables (12, all non-dimensional / rad):

    [t0, raan, argp, nu, DV0x, DV0y, DV0z, DV1x, DV1y, DV1z, T1, T2]

* The departure state is built from the Earth orbit's (a, e, i) plus the free
  angles (raan, argp, nu), so it lies on the orbit *by construction*.
* DV2 is not a free variable: at arrival it is computed analytically as the
  minimum impulse that puts the spacecraft on an orbit with the Moon orbit's
  (a, e, i) (see :func:`src.utils.kepler.best_insertion_dv`). Arrival tolerance
  is therefore met to integration accuracy, leaving the optimiser a smooth,
  unconstrained objective.

Objective: minimise ``-m_d`` (maximise delivered mass), with penalties for an
infeasible insertion point or for exceeding the 200-day horizon.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config.constants import HORIZON_ND, MOON_POS, MU_EARTH, V_STAR, velocity_to_nd
from src.evaluation.mass_calculator import TimeMode, delivered_mass_from_chunk
from src.physics.propagator import propagate_transfer
from src.utils.kepler import (
    OrbitalElements,
    best_insertion_dv,
    earth_inertial_to_rotating,
    elements_to_state,
)

AEI = tuple[float, float, float]
PENALTY = 1e4


@dataclass
class TransferSolution:
    e: int
    l: int
    d: int
    chunk: np.ndarray       # 21 values ready for the decision vector
    mass: float
    dv_mps: float
    x: np.ndarray           # raw 12-D decision


class SingleTransferUDP:
    """PyGMO user-defined problem for one (e, l, d) triple."""

    def __init__(
        self,
        e_id: int,
        l_id: int,
        d_id: int,
        earth_aei: AEI,
        moon_aei: AEI,
        c_ld: float,
        dv_max_mps: float = 3500.0,
        t_leg_max: float = 3.0,
        t0_max: float | None = None,
        mode: TimeMode = "duration",
        opt_rtol: float = 1e-10,
    ) -> None:
        self.e_id, self.l_id, self.d_id = e_id, l_id, d_id
        self.earth_aei, self.moon_aei = earth_aei, moon_aei
        self.c_ld = c_ld
        self.dv_max = float(velocity_to_nd(dv_max_mps))
        self.t_leg_max = t_leg_max
        self.t0_max = HORIZON_ND if t0_max is None else t0_max
        self.mode = mode
        self.opt_rtol = opt_rtol  # looser tolerance while searching; chunks rebuilt at 1e-12

    # ----------------------------------------------------------------- pygmo
    def get_bounds(self) -> tuple[list[float], list[float]]:
        two_pi = 2 * np.pi
        lb = [0.0, 0.0, 0.0, 0.0] + [-self.dv_max] * 6 + [1e-3, 1e-3]
        ub = [self.t0_max, two_pi, two_pi, two_pi] + [self.dv_max] * 6 + [self.t_leg_max] * 2
        return lb, ub

    def get_name(self) -> str:
        return f"Luna transfer e={self.e_id} l={self.l_id} d={self.d_id}"

    def fitness(self, x: np.ndarray) -> list[float]:
        return [-self._evaluate(x, self.opt_rtol)[0]]

    # ---------------------------------------------------------------- helpers
    def departure_state(self, raan: float, argp: float, nu: float) -> np.ndarray:
        a, e, i = self.earth_aei
        s_in = elements_to_state(OrbitalElements(a, e, i, raan, argp, nu), MU_EARTH)
        return earth_inertial_to_rotating(s_in)

    def _evaluate(self, x: np.ndarray, rtol: float = 1e-12) -> tuple[float, np.ndarray | None]:
        """Return (score, chunk). Score = delivered mass or a negative penalty."""
        t0, raan, argp, nu = x[0:4]
        dv0, dv1 = np.asarray(x[4:7]), np.asarray(x[7:10])
        t1, t2 = float(x[10]), float(x[11])
        overrun = t0 + t1 + t2 - HORIZON_ND
        if overrun > 0:
            return -PENALTY * (1.0 + overrun), None

        s0 = self.departure_state(raan, argp, nu)
        before, _, ok = propagate_transfer(t0, s0, dv0, dv1, np.zeros(3), t1, t2, rtol=rtol, atol=rtol)
        if not ok or not np.all(np.isfinite(before)):
            return -2 * PENALTY, None
        ins = best_insertion_dv(before, *self.moon_aei)
        if ins is None:
            # distance to Moon relative to the target orbit's apoapsis guides the search
            r_moon = np.linalg.norm(before[:3] - MOON_POS)
            a, e, _ = self.moon_aei
            gap = max(0.0, r_moon - a * (1 + e)) + max(0.0, a * (1 - e) - r_moon)
            return -PENALTY * (0.5 + gap), None
        dv2, _ = ins
        mass = delivered_mass_from_chunk(t0, dv0, dv1, dv2, t1, t2, self.c_ld, self.mode)
        chunk = np.concatenate([[self.e_id, self.l_id, self.d_id, t0], s0, dv0, dv1, dv2, [t1, t2]])
        dv_tot = np.linalg.norm(dv0) + np.linalg.norm(dv1) + np.linalg.norm(dv2)
        # small DV tie-breaker keeps gradient when the capacity cap is active
        return mass - 1e-6 * dv_tot, chunk

    def to_solution(self, x: np.ndarray) -> TransferSolution | None:
        """Convert a 12-D decision into a 21-value chunk (None if infeasible)."""
        score, chunk = self._evaluate(np.asarray(x, float), rtol=1e-12)
        if chunk is None:
            return None
        dv_mps = float(
            (np.linalg.norm(chunk[10:13]) + np.linalg.norm(chunk[13:16]) + np.linalg.norm(chunk[16:19])) * V_STAR
        )
        mass = delivered_mass_from_chunk(chunk[3], chunk[10:13], chunk[13:16], chunk[16:19],
                                         chunk[19], chunk[20], self.c_ld, self.mode)
        return TransferSolution(self.e_id, self.l_id, self.d_id, chunk, mass, dv_mps, np.asarray(x, float))


def optimise_transfer(
    udp: SingleTransferUDP,
    pop_size: int = 40,
    generations: int = 200,
    seed: int = 42,
    x0: np.ndarray | None = None,
    local_refine: bool = True,
    local_maxeval: int = 300,
    verbosity: int = 0,
) -> TransferSolution | None:
    """Run self-adaptive DE (+ optional Nelder-Mead/Subplex polish) on one UDP."""
    import pygmo as pg

    prob = pg.problem(udp)
    pop = pg.population(prob, size=pop_size, seed=seed)
    if x0 is not None:
        pop.set_x(0, np.asarray(x0, float))
    algo = pg.algorithm(pg.sade(gen=generations, variant=2, variant_adptv=1, ftol=1e-8, xtol=1e-8, seed=seed))
    algo.set_verbosity(verbosity)
    pop = algo.evolve(pop)
    if local_refine:
        try:
            nl = pg.nlopt("sbplx")
            nl.maxeval = local_maxeval
            loc = pg.algorithm(nl)
            pop = loc.evolve(pop)
        except (ValueError, RuntimeError):
            pass
    return udp.to_solution(pop.champion_x)
