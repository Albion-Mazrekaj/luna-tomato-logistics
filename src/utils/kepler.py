"""Keplerian element <-> Cartesian state conversions and frame changes.

Orbit membership in the challenge is checked only on (a, e, i). These three
elements are invariant under rotations about the z-axis, so the rotating
(synodic) <-> inertial frame change can use the instantaneous alignment of both
frames: positions are identical relative to the primary, velocities differ by
``omega x r`` with ``omega = (0, 0, 1)`` in non-dimensional units.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from config.constants import EARTH_POS, MOON_POS, MU_EARTH, MU_MOON


class OrbitalElements(NamedTuple):
    """Classical orbital elements (non-dimensional lengths, radians)."""

    a: float
    e: float
    i: float
    raan: float = 0.0
    argp: float = 0.0
    nu: float = 0.0


def elements_to_state(el: OrbitalElements, mu: float) -> np.ndarray:
    """Convert classical elements to an inertial Cartesian state ``[r, v]``.

    Args:
        el: Orbital elements (elliptic orbits, ``0 <= e < 1``).
        mu: Gravitational parameter of the central body (non-dimensional).

    Returns:
        Array of shape ``(6,)`` relative to the central body.
    """
    a, e, i, raan, argp, nu = el
    p = a * (1.0 - e * e)
    r = p / (1.0 + e * np.cos(nu))
    r_pf = np.array([r * np.cos(nu), r * np.sin(nu), 0.0])
    v_pf = np.sqrt(mu / p) * np.array([-np.sin(nu), e + np.cos(nu), 0.0])

    cO, sO = np.cos(raan), np.sin(raan)
    cw, sw = np.cos(argp), np.sin(argp)
    ci, si = np.cos(i), np.sin(i)
    rot = np.array(
        [
            [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
            [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
            [sw * si, cw * si, ci],
        ]
    )
    return np.concatenate([rot @ r_pf, rot @ v_pf])


def state_to_aei(state: np.ndarray, mu: float) -> tuple[float, float, float]:
    """Return semi-major axis, eccentricity and inclination of an inertial state."""
    r, v = np.asarray(state[:3], float), np.asarray(state[3:6], float)
    rn, vn = np.linalg.norm(r), np.linalg.norm(v)
    h = np.cross(r, v)
    hn = np.linalg.norm(h)
    energy = 0.5 * vn * vn - mu / rn
    a = -mu / (2.0 * energy) if energy != 0.0 else np.inf
    e_vec = np.cross(v, h) / mu - r / rn
    e = float(np.linalg.norm(e_vec))
    i = float(np.arccos(np.clip(h[2] / hn, -1.0, 1.0))) if hn > 0 else 0.0
    return float(a), e, i


def state_to_elements(state: np.ndarray, mu: float) -> OrbitalElements:
    """Full classical elements of an inertial state (elliptic, non-equatorial).

    Useful to warm-start the UDP angles (raan, argp, nu) from a known state.
    """
    r, v = np.asarray(state[:3], float), np.asarray(state[3:6], float)
    a, e, i = state_to_aei(state, mu)
    h = np.cross(r, v)
    n = np.cross([0.0, 0.0, 1.0], h)
    nn = np.linalg.norm(n)
    e_vec = np.cross(v, h) / mu - r / np.linalg.norm(r)
    raan = float(np.arctan2(n[1], n[0])) % (2 * np.pi) if nn > 1e-14 else 0.0
    if nn > 1e-14 and e > 1e-12:
        argp = float(np.arccos(np.clip(n @ e_vec / (nn * e), -1, 1)))
        if e_vec[2] < 0:
            argp = 2 * np.pi - argp
    else:
        argp = 0.0
    if e > 1e-12:
        nu = float(np.arccos(np.clip(e_vec @ r / (e * np.linalg.norm(r)), -1, 1)))
        if r @ v < 0:
            nu = 2 * np.pi - nu
    else:
        nu = 0.0
    return OrbitalElements(a, e, i, raan, argp, nu)


# --------------------------------------------------------------------------- #
# Rotating (BCP) <-> primary-centred inertial
# --------------------------------------------------------------------------- #
def _rot_to_inertial(state_rot: np.ndarray, center: np.ndarray) -> np.ndarray:
    r_rel = np.asarray(state_rot[:3], float) - center
    v_rot = np.asarray(state_rot[3:6], float)
    v_in = v_rot + np.array([-r_rel[1], r_rel[0], 0.0])  # + z_hat x r
    return np.concatenate([r_rel, v_in])


def _inertial_to_rot(state_in: np.ndarray, center: np.ndarray) -> np.ndarray:
    r_rel = np.asarray(state_in[:3], float)
    v_in = np.asarray(state_in[3:6], float)
    v_rot = v_in - np.array([-r_rel[1], r_rel[0], 0.0])
    return np.concatenate([r_rel + center, v_rot])


def rotating_to_earth_inertial(state_rot: np.ndarray) -> np.ndarray:
    """Rotating-frame state -> Earth-centred inertial (instantaneously aligned)."""
    return _rot_to_inertial(state_rot, EARTH_POS)


def rotating_to_moon_inertial(state_rot: np.ndarray) -> np.ndarray:
    """Rotating-frame state -> Moon-centred inertial (instantaneously aligned)."""
    return _rot_to_inertial(state_rot, MOON_POS)


def earth_inertial_to_rotating(state_in: np.ndarray) -> np.ndarray:
    """Earth-centred inertial -> rotating-frame state."""
    return _inertial_to_rot(state_in, EARTH_POS)


def moon_inertial_to_rotating(state_in: np.ndarray) -> np.ndarray:
    """Moon-centred inertial -> rotating-frame state."""
    return _inertial_to_rot(state_in, MOON_POS)


def earth_aei(state_rot: np.ndarray) -> tuple[float, float, float]:
    """(a, e, i) of a rotating-frame state with respect to the Earth."""
    return state_to_aei(rotating_to_earth_inertial(state_rot), MU_EARTH)


def moon_aei(state_rot: np.ndarray) -> tuple[float, float, float]:
    """(a, e, i) of a rotating-frame state with respect to the Moon."""
    return state_to_aei(rotating_to_moon_inertial(state_rot), MU_MOON)


# --------------------------------------------------------------------------- #
# Targeted insertion: velocity on an (a, e, i) orbit at a given position
# --------------------------------------------------------------------------- #
def insertion_velocities(
    r: np.ndarray, a: float, e: float, i: float, mu: float
) -> list[np.ndarray]:
    """All inertial velocities placing position ``r`` on an orbit with (a, e, i).

    Vis-viva fixes the speed, ``h = sqrt(mu a (1 - e^2))`` fixes the transverse
    component, and the inclination fixes the z-component of the orbit normal.
    Up to four solutions exist (two normals x two radial-velocity signs).

    Returns:
        List of candidate velocity vectors (empty if geometrically infeasible,
        i.e. ``|r|`` outside [periapsis, apoapsis] or inclination unreachable).
    """
    r = np.asarray(r, float)
    rn = np.linalg.norm(r)
    v2 = mu * (2.0 / rn - 1.0 / a)
    if v2 <= 0.0:
        return []
    h = np.sqrt(mu * a * (1.0 - e * e))
    vt = h / rn
    vr2 = v2 - vt * vt
    if vr2 < -1e-9 * v2:  # r outside [periapsis, apoapsis] beyond round-off
        return []
    vr = np.sqrt(max(vr2, 0.0))
    rh = r / rn

    # Unit normals n with n . rh = 0 and n_z = cos(i)
    cz = np.cos(i)
    # Orthonormal basis of the plane perpendicular to rh
    tmp = np.array([0.0, 0.0, 1.0]) if abs(rh[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    b1 = np.cross(rh, tmp)
    b1 /= np.linalg.norm(b1)
    b2 = np.cross(rh, b1)
    # n = cos(psi) b1 + sin(psi) b2 ; n_z = A cos psi + B sin psi = cz
    A, B = b1[2], b2[2]
    R = np.hypot(A, B)
    if R < 1e-14 or abs(cz) > R * (1.0 + 1e-12):  # tolerate round-off at the band edge
        return []
    phi = np.arctan2(B, A)
    d = np.arccos(np.clip(cz / R, -1.0, 1.0))
    out: list[np.ndarray] = []
    for psi in (phi + d, phi - d):
        n = np.cos(psi) * b1 + np.sin(psi) * b2
        t_hat = np.cross(n, rh)  # so that r x v is along +n
        for s in (1.0, -1.0) if vr > 0 else (1.0,):
            out.append(s * vr * rh + vt * t_hat)
    return out


def best_insertion_dv(
    state_rot: np.ndarray, a: float, e: float, i: float
) -> tuple[np.ndarray, float] | None:
    """Minimum impulsive DV (rotating-frame vector) to insert into a Moon orbit.

    Args:
        state_rot: Arrival state in the BCP rotating frame.
        a, e, i: Target Moon-orbit elements.

    Returns:
        ``(dv_vector, |dv|)`` or ``None`` when no insertion exists at this point.
    """
    s_in = rotating_to_moon_inertial(state_rot)
    cands = insertion_velocities(s_in[:3], a, e, i, MU_MOON)
    if not cands:
        return None
    dvs = [c - s_in[3:] for c in cands]
    k = int(np.argmin([np.linalg.norm(d) for d in dvs]))
    # A velocity change is identical in the rotating and aligned inertial frames.
    return dvs[k], float(np.linalg.norm(dvs[k]))
