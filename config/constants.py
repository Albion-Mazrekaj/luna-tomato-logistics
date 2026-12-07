"""Physical, dimensional and model constants for the Luna Tomato Logistics challenge.

All dynamics are expressed in the non-dimensional Earth-Moon rotating frame of the
Bi-Circular Problem (BCP), Simó et al. (1995):

* unit length  = Earth-Moon distance ``L``
* unit time    = ``T`` (so the Earth-Moon angular rate is 1)
* unit speed   = ``V = L / T``

Earth sits at ``(-MU, 0, 0)``, the Moon at ``(1 - MU, 0, 0)``.

All values follow ESA's official evaluator for spoc-4-luna-tomato-logistics /
trajectory-matching (see ``tools/official_check.py``). That evaluator differs from the
challenge README in two places, both handled here:

* the Sun mass parameter is ``MU_SUN / (MU_EARTH + MU_MOON)`` (~328,900.56), not 332,946.05;
* orbit membership (a, e, i) is computed in SI with pykep's ``ic2par`` and the SI GMs below.
  Because ``T`` and ``L`` are fixed independently, the non-dimensional equivalents
  ``GM * T^2 / L^3`` are 0.2557 % larger than the dynamics' ``1 - MU`` and ``MU``.
  The equations of motion keep ``1 - MU`` and ``MU``; only element conversions
  (:mod:`src.utils.kepler`) use ``MU_EARTH`` / ``MU_MOON``.
"""

from __future__ import annotations

from typing import Final

import numpy as np

# --------------------------------------------------------------------------- #
# Characteristic scales
# --------------------------------------------------------------------------- #
L_STAR: Final[float] = 3.84405e8
"""Characteristic length [m]."""

T_STAR: Final[float] = 3.7567696752e5
"""Characteristic time [s]."""

V_STAR: Final[float] = L_STAR / T_STAR
"""Characteristic velocity [m/s]."""

SECONDS_PER_DAY: Final[float] = 86400.0

# --------------------------------------------------------------------------- #
# SI gravitational parameters used by the official evaluator [m^3/s^2]
# --------------------------------------------------------------------------- #
GM_SUN_SI: Final[float] = 1.32712440041279419e20
GM_EARTH_SI: Final[float] = 398600435507000.0
GM_MOON_SI: Final[float] = 4902800118000.0

# --------------------------------------------------------------------------- #
# Bi-Circular Problem parameters (non-dimensional)
# --------------------------------------------------------------------------- #
MU: Final[float] = 0.01215058439470971
"""Earth-Moon mass ratio  m_moon / (m_earth + m_moon) (= GM_MOON_SI / (GM_MOON_SI + GM_EARTH_SI))."""

MU_S: Final[float] = GM_SUN_SI / (GM_MOON_SI + GM_EARTH_SI)
"""Sun mass in Earth-Moon mass units, as the official evaluator computes it (~328,900.5597)."""

MU_S_README: Final[float] = 332946.04877306713
"""The README's Sun mass parameter. Every result before 2026-12-01 used it; the evaluator does not."""

RHO_S: Final[float] = 388.811143
"""Sun distance from the Earth-Moon barycentre (non-dimensional)."""

OMEGA_S: Final[float] = -0.925195985
"""Angular rate of the Sun in the rotating frame (non-dimensional)."""

THETA_S0: Final[float] = 0.0
"""Sun phase angle at t = 0 (rad).  theta_s(t) = THETA_S0 + OMEGA_S * t (t absolute)."""

# Primary positions in the rotating frame
EARTH_POS: Final[np.ndarray] = np.array([-MU, 0.0, 0.0])
MOON_POS: Final[np.ndarray] = np.array([1.0 - MU, 0.0, 0.0])

# Keplerian gravitational parameters for orbit elements (non-dimensional). These are the
# evaluator's SI GMs scaled by T^2/L^3, not the dynamics' 1 - MU and MU (see module doc).
MU_EARTH: Final[float] = GM_EARTH_SI * T_STAR ** 2 / L_STAR ** 3
MU_MOON: Final[float] = GM_MOON_SI * T_STAR ** 2 / L_STAR ** 3

# Impact spheres of the official evaluator (non-dimensional radii). Any crossing fails a transfer.
R_EARTH_IMPACT: Final[float] = (6378137.0 + 99000.0) / L_STAR
R_MOON_IMPACT: Final[float] = (1737400.0 + 30000.0) / L_STAR

# --------------------------------------------------------------------------- #
# Spacecraft parameters
# --------------------------------------------------------------------------- #
M_WET: Final[float] = 5000.0
"""Wet (initial) mass [kg]."""

M_DRY: Final[float] = 500.0
"""Dry mass [kg]."""

ISP: Final[float] = 311.0
"""Specific impulse [s]."""

G0: Final[float] = 9.80665
"""Standard gravity [m/s^2]."""

# --------------------------------------------------------------------------- #
# Challenge parameters
# --------------------------------------------------------------------------- #
HORIZON_DAYS: Final[float] = 200.0
"""Mission time horizon [days]."""

MAX_TRANSFERS: Final[int] = 400
"""Number of transfer slots in the decision vector."""

CHUNK_SIZE: Final[int] = 21
"""Values per transfer slot."""

DECISION_VECTOR_LENGTH: Final[int] = MAX_TRANSFERS * CHUNK_SIZE

ORBIT_TOLERANCE: Final[float] = 1e-6
"""Tolerance on a, e, i (non-dimensional / rad) for orbit membership."""

CHALLENGE_ID: Final[str] = "spoc-4-luna-tomato-logistics"

# Indices inside a 21-value chunk
IDX_E, IDX_L, IDX_D = 0, 1, 2
IDX_T0 = 3
SL_STATE = slice(4, 10)
SL_DV0 = slice(10, 13)
SL_DV1 = slice(13, 16)
SL_DV2 = slice(16, 19)
IDX_T1, IDX_T2 = 19, 20


# --------------------------------------------------------------------------- #
# Unit conversions
# --------------------------------------------------------------------------- #
def length_to_nd(meters: float | np.ndarray) -> float | np.ndarray:
    """Convert a length in metres to non-dimensional units."""
    return meters / L_STAR


def length_to_dim(nd: float | np.ndarray) -> float | np.ndarray:
    """Convert a non-dimensional length to metres."""
    return nd * L_STAR


def velocity_to_nd(mps: float | np.ndarray) -> float | np.ndarray:
    """Convert a velocity in m/s to non-dimensional units."""
    return mps / V_STAR


def velocity_to_dim(nd: float | np.ndarray) -> float | np.ndarray:
    """Convert a non-dimensional velocity to m/s."""
    return nd * V_STAR


def time_to_nd(seconds: float | np.ndarray) -> float | np.ndarray:
    """Convert a time in seconds to non-dimensional units."""
    return seconds / T_STAR


def time_to_dim(nd: float | np.ndarray) -> float | np.ndarray:
    """Convert a non-dimensional time to seconds."""
    return nd * T_STAR


def days_to_nd(days: float | np.ndarray) -> float | np.ndarray:
    """Convert days to non-dimensional time."""
    return days * SECONDS_PER_DAY / T_STAR


def nd_to_days(nd: float | np.ndarray) -> float | np.ndarray:
    """Convert non-dimensional time to days."""
    return nd * T_STAR / SECONDS_PER_DAY


HORIZON_ND: Final[float] = float(days_to_nd(HORIZON_DAYS))
"""Mission horizon in non-dimensional time (~46 units)."""
