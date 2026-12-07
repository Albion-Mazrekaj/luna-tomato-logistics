"""Numerical propagation of the BCP with SciPy ``solve_ivp`` (DOP853)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp

from config.constants import MU, R_EARTH_IMPACT, R_MOON_IMPACT
from src.physics.bcp_model import bcp_rhs

RTOL: float = 1e-12
ATOL: float = 1e-12


# --------------------------------------------------------------------------- #
# Impact spheres (official evaluator: any crossing fails the transfer)
# --------------------------------------------------------------------------- #
def _ev_earth_sphere(t, s):
    return (s[0] + MU) ** 2 + s[1] ** 2 + s[2] ** 2 - R_EARTH_IMPACT ** 2


def _ev_moon_sphere(t, s):
    return (s[0] - 1.0 + MU) ** 2 + s[1] ** 2 + s[2] ** 2 - R_MOON_IMPACT ** 2


def _ev_earth_min(t, s):  # Earth radial velocity; - -> + is a local minimum of the distance
    return (s[0] + MU) * s[3] + s[1] * s[4] + s[2] * s[5]


def _ev_moon_min(t, s):
    return (s[0] - 1.0 + MU) * s[3] + s[1] * s[4] + s[2] * s[5]


_ev_earth_min.direction = 1.0
_ev_moon_min.direction = 1.0
IMPACT_EVENTS = (_ev_earth_sphere, _ev_moon_sphere, _ev_earth_min, _ev_moon_min)


def impacted(sol) -> bool:
    """True if a solve_ivp solution run with ``IMPACT_EVENTS`` crossed an impact sphere.

    Sphere crossings are caught directly; the distance minima (radial-velocity roots)
    also catch a dip in and out of a sphere inside one integrator step."""
    te = sol.t_events
    if te is None:
        return False
    if len(te[0]) or len(te[1]):
        return True
    ye = sol.y_events
    for k, (cx, R) in ((2, (-MU, R_EARTH_IMPACT)), (3, (1.0 - MU, R_MOON_IMPACT))):
        if len(te[k]):
            y = np.asarray(ye[k])
            r2 = (y[:, 0] - cx) ** 2 + y[:, 1] ** 2 + y[:, 2] ** 2
            if np.any(r2 <= R * R):
                return True
    return False


@dataclass
class PropagationResult:
    """Outcome of a propagation leg."""

    t: np.ndarray
    states: np.ndarray  # shape (6, n)
    success: bool
    message: str

    @property
    def final(self) -> np.ndarray:
        return self.states[:, -1]


def propagate(
    state0: np.ndarray,
    t0: float,
    dt: float,
    rhs: Callable[..., np.ndarray] = bcp_rhs,
    rtol: float = RTOL,
    atol: float = ATOL,
    dense: bool = False,
    t_eval: np.ndarray | None = None,
    check_impact: bool = False,
) -> PropagationResult:
    """Propagate ``state0`` from ``t0`` for ``dt`` non-dimensional time units.

    ``dt`` may be zero (state returned unchanged) or negative (backward). With
    ``check_impact`` a crossing of an impact sphere marks the result unsuccessful.
    """
    state0 = np.asarray(state0, float)
    if dt == 0.0:
        return PropagationResult(np.array([t0]), state0[:, None], True, "zero duration")
    sol = solve_ivp(
        rhs,
        (t0, t0 + dt),
        state0,
        method="DOP853",
        rtol=rtol,
        atol=atol,
        dense_output=dense,
        t_eval=t_eval,
        vectorized=True,
        events=IMPACT_EVENTS if check_impact else None,
    )
    if check_impact and sol.success and impacted(sol):
        return PropagationResult(sol.t, sol.y, False, "impact")
    return PropagationResult(sol.t, sol.y, bool(sol.success), str(sol.message))


def propagate_transfer(
    t0: float,
    state0: np.ndarray,
    dv0: np.ndarray,
    dv1: np.ndarray,
    dv2: np.ndarray,
    t1: float,
    t2: float,
    rtol: float = RTOL,
    atol: float = ATOL,
    check_impact: bool = True,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Simulate a 3-impulse transfer.

    Sequence: apply ``dv0`` at ``t0``; coast ``t1``; apply ``dv1``; coast ``t2``;
    apply ``dv2``. Like the official evaluator, a crossing of the Earth (R + 99 km)
    or Moon (R + 30 km) impact sphere on either leg fails the transfer.

    Returns:
        ``(state_before_dv2, state_after_dv2, success)``
    """
    s = np.asarray(state0, float).copy()
    s[3:] += dv0
    leg1 = propagate(s, t0, t1, rtol=rtol, atol=atol, check_impact=check_impact)
    if not leg1.success:
        return leg1.final, leg1.final, False
    s = leg1.final.copy()
    s[3:] += dv1
    leg2 = propagate(s, t0 + t1, t2, rtol=rtol, atol=atol, check_impact=check_impact)
    before = leg2.final.copy()
    after = before.copy()
    after[3:] += dv2
    return before, after, leg2.success
