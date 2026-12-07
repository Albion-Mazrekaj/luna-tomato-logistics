"""Bi-Circular Problem equations of motion (Simó et al., 1995).

Earth-Moon rotating frame, non-dimensional units. The Sun moves on a circle of
radius ``RHO_S`` with phase ``theta(t) = THETA_S0 + OMEGA_S * t`` and the
Earth-Moon barycentre is assumed to orbit the Sun (indirect term included):

    x'' - 2y' = x - (1-mu)(x+mu)/r1^3 - mu(x-1+mu)/r2^3
                  - mu_s (x - rho_s cos th)/rs^3 - (mu_s/rho_s^2) cos th
    y'' + 2x' = y - (1-mu) y/r1^3 - mu y/r2^3
                  - mu_s (y - rho_s sin th)/rs^3 - (mu_s/rho_s^2) sin th
    z''       =   - (1-mu) z/r1^3 - mu z/r2^3 - mu_s z/rs^3
"""

from __future__ import annotations

import numpy as np

from config.constants import MU, MU_S, OMEGA_S, RHO_S, THETA_S0


def sun_angle(t: float | np.ndarray, theta0: float = THETA_S0) -> float | np.ndarray:
    """Sun phase angle in the rotating frame at non-dimensional time ``t``."""
    return theta0 + OMEGA_S * t


def sun_position(t: float, theta0: float = THETA_S0) -> np.ndarray:
    """Sun position in the rotating frame."""
    th = sun_angle(t, theta0)
    return np.array([RHO_S * np.cos(th), RHO_S * np.sin(th), 0.0])


def bcp_rhs(
    t: float,
    s: np.ndarray,
    mu: float = MU,
    mu_s: float = MU_S,
    rho_s: float = RHO_S,
    theta0: float = THETA_S0,
) -> np.ndarray:
    """Time derivative of the state.

    Vectorised: ``s`` may have shape ``(6,)`` or ``(6, k)`` (as used by
    ``solve_ivp(..., vectorized=True)``).
    """
    x, y, z, vx, vy, vz = s
    th = theta0 + OMEGA_S * t
    cth, sth = np.cos(th), np.sin(th)

    xe = x + mu
    xm = x - 1.0 + mu
    xs = x - rho_s * cth
    ys = y - rho_s * sth
    z2 = z * z

    r1_3 = (xe * xe + y * y + z2) ** 1.5
    r2_3 = (xm * xm + y * y + z2) ** 1.5
    rs_3 = (xs * xs + ys * ys + z2) ** 1.5

    k1 = (1.0 - mu) / r1_3
    k2 = mu / r2_3
    ks = mu_s / rs_3
    ind = mu_s / (rho_s * rho_s)

    ax = 2.0 * vy + x - k1 * xe - k2 * xm - ks * xs - ind * cth
    ay = -2.0 * vx + y - k1 * y - k2 * y - ks * ys - ind * sth
    az = -k1 * z - k2 * z - ks * z
    return np.array([vx, vy, vz, ax, ay, az])


def jacobi_constant_cr3bp(s: np.ndarray, mu: float = MU) -> float:
    """Jacobi constant of the CR3BP (Sun-free) — handy for sanity checks."""
    x, y, z, vx, vy, vz = s
    r1 = np.sqrt((x + mu) ** 2 + y**2 + z**2)
    r2 = np.sqrt((x - 1 + mu) ** 2 + y**2 + z**2)
    return float(x**2 + y**2 + 2 * (1 - mu) / r1 + 2 * mu / r2 - (vx**2 + vy**2 + vz**2))


def cr3bp_rhs(t: float, s: np.ndarray, mu: float = MU) -> np.ndarray:
    """CR3BP equations (BCP with the Sun removed), for testing/warm starts."""
    x, y, z, vx, vy, vz = s
    xe, xm = x + mu, x - 1.0 + mu
    r1_3 = (xe * xe + y * y + z * z) ** 1.5
    r2_3 = (xm * xm + y * y + z * z) ** 1.5
    k1, k2 = (1.0 - mu) / r1_3, mu / r2_3
    ax = 2.0 * vy + x - k1 * xe - k2 * xm
    ay = -2.0 * vx + y - (k1 + k2) * y
    az = -(k1 + k2) * z
    return np.array([vx, vy, vz, ax, ay, az])
