"""Vectorised BCP propagation of many trajectories at once (pure NumPy).

``scipy.integrate.solve_ivp`` spends most of its time in Python overhead per step,
so one trajectory costs tens of milliseconds. Here N trajectories advance together:
every array operation works on all of them, and the per-step overhead is shared.

* State per trajectory: ``(x, y, z, vx, vy, vz, t)`` - physical time is a state.
* Independent variable ``s`` with the Sundman transform ``dt/ds = g``,
  ``g = 1 / sqrt(1 + (1-mu)/r1^3 + mu/r2^3)`` (inverse local dynamical frequency),
  so close Earth/Moon passes get proportionally small physical steps.
* Adaptive DOP853 (the same tableau and error norm as SciPy) with a separate step
  size per trajectory.
* Optional recording of Earth perigee passes (radial velocity sign change near the
  Earth) - the departure candidates of a backward shot.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate._ivp import dop853_coefficients as _dc

from config.constants import MU, MU_S, OMEGA_S, RHO_S, THETA_S0

_NS = _dc.N_STAGES  # 12
_A = _dc.A[:_NS, :_NS]
_B = _dc.B
_C = _dc.C[:_NS]
_E3 = _dc.E3
_E5 = _dc.E5
_IND = MU_S / (RHO_S * RHO_S)


def rhs_s(Y: np.ndarray) -> np.ndarray:
    """d/ds of the 7-row state array ``Y`` (shape (7, N))."""
    x, y, z, vx, vy, vz, t = Y
    th = THETA_S0 + OMEGA_S * t
    c, s = np.cos(th), np.sin(th)
    xe = x + MU
    xm = xe - 1.0
    xs = x - RHO_S * c
    ys = y - RHO_S * s
    yz2 = y * y + z * z
    r1s = xe * xe + yz2
    r2s = xm * xm + yz2
    rss = xs * xs + ys * ys + z * z
    k1 = (1.0 - MU) / (r1s * np.sqrt(r1s))
    k2 = MU / (r2s * np.sqrt(r2s))
    ks = MU_S / (rss * np.sqrt(rss))
    g = 1.0 / np.sqrt(1.0 + k1 + k2)
    ax = 2.0 * vy + x - k1 * xe - k2 * xm - ks * xs - _IND * c
    ay = -2.0 * vx + y - (k1 + k2) * y - ks * ys - _IND * s
    az = -(k1 + k2 + ks) * z
    out = np.empty_like(Y)
    out[0] = g * vx
    out[1] = g * vy
    out[2] = g * vz
    out[3] = g * ax
    out[4] = g * ay
    out[5] = g * az
    out[6] = g
    return out


@dataclass
class PerigeePasses:
    """Earth perigee passes found during a batch propagation (flat arrays)."""

    traj: np.ndarray = field(default_factory=lambda: np.empty(0, int))   # trajectory index
    state: np.ndarray = field(default_factory=lambda: np.empty((0, 7)))  # rotating state + t at the step
    count: int = 0


def propagate_batch(
    Y0: np.ndarray,
    t_end: np.ndarray,
    direction: float = -1.0,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    h0: float = 1e-3,
    max_steps: int = 200000,
    record_perigee: bool = False,
    perigee_rmax: float = 0.05,
    r_earth_stop: float = 0.0,
    r_moon_stop: float = 0.0,
    r_far_stop: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, PerigeePasses]:
    """Propagate N states until their physical time reaches ``t_end``.

    Args:
        Y0: initial states, shape (7, N) - rows x, y, z, vx, vy, vz, t.
        t_end: physical stop time per trajectory, shape (N,).
        direction: -1 for backward in time, +1 for forward.
        rtol, atol: DOP853 tolerances (applied to the 7-row state in s).
        record_perigee: record Earth perigee passes with r1 < ``perigee_rmax``.
        r_earth_stop / r_moon_stop: stop a trajectory when it gets closer than
            this to the Earth / Moon (0 disables). ``r_far_stop``: stop when the
            distance from the barycentre exceeds this.

    Returns:
        ``(Y_final, status, passes)``; status 0 = reached t_end, 1 = Earth stop,
        2 = Moon stop, 3 = far stop, 4 = step limit / failure.
    """
    Y = np.array(Y0, float, copy=True)
    n = Y.shape[1]
    t_end = np.broadcast_to(np.asarray(t_end, float), (n,)).copy()
    status = np.full(n, -1, int)
    h = np.full(n, h0 * direction)
    active = np.arange(n)
    passes_traj: list[np.ndarray] = []
    passes_state: list[np.ndarray] = []

    Ya = Y.copy()
    ha = h.copy()
    te = t_end.copy()
    fa = rhs_s(Ya)
    K = np.empty((_NS + 1, 7, n))
    steps = 0
    while active.size and steps < max_steps:
        steps += 1
        m = active.size
        Kv = K[:, :, :m]
        Kv[0] = fa
        for s in range(1, _NS):
            dy = np.tensordot(_A[s, :s], Kv[:s], axes=(0, 0)) * ha
            Kv[s] = rhs_s(Ya + dy)
        Yn = Ya + np.tensordot(_B, Kv[:_NS], axes=(0, 0)) * ha
        fn = rhs_s(Yn)
        Kv[_NS] = fn
        scale = atol + np.maximum(np.abs(Ya), np.abs(Yn)) * rtol
        e5 = np.tensordot(_E5, Kv, axes=(0, 0)) / scale
        e3 = np.tensordot(_E3, Kv, axes=(0, 0)) / scale
        e5n = np.sum(e5 * e5, axis=0)
        e3n = np.sum(e3 * e3, axis=0)
        denom = e5n + 0.01 * e3n
        with np.errstate(divide="ignore", invalid="ignore"):
            err = np.where(denom > 0, np.abs(ha) * e5n / np.sqrt(denom * 7.0), 0.0)
        ok = err < 1.0
        ok &= np.isfinite(err)
        # step size update (SciPy's DOP853 rule)
        with np.errstate(divide="ignore"):
            fac = np.where(err == 0, 10.0, 0.9 * err ** (-1.0 / 8.0))
        fac = np.where(ok, np.minimum(10.0, fac), np.maximum(0.2, np.minimum(1.0, fac)))
        fac = np.where(np.isfinite(fac), fac, 0.2)

        if record_perigee and ok.any():
            q0 = (Ya[0] + MU) * Ya[3] + Ya[1] * Ya[4] + Ya[2] * Ya[5]
            q1 = (Yn[0] + MU) * Yn[3] + Yn[1] * Yn[4] + Yn[2] * Yn[5]
            r1n = np.sqrt((Yn[0] + MU) ** 2 + Yn[1] ** 2 + Yn[2] ** 2)
            # perigee: radial velocity changes sign from - to + in forward time
            cross = (q0 * direction < 0) & (q1 * direction >= 0) if direction > 0 else (q0 > 0) & (q1 <= 0)
            hit = ok & cross & (r1n < perigee_rmax)
            if hit.any():
                idx = np.nonzero(hit)[0]
                # keep the step end with the smaller radial velocity (closer to perigee)
                pick = np.where(np.abs(q0[idx]) < np.abs(q1[idx]), 0, 1)
                st = np.where(pick[None, :] == 0, Ya[:, idx], Yn[:, idx])
                passes_traj.append(active[idx])
                passes_state.append(st.T.copy())

        Ya = np.where(ok[None, :], Yn, Ya)
        fa = np.where(ok[None, :], fn, fa)
        ha = ha * fac

        # termination tests
        t = Ya[6]
        done = np.zeros(m, bool)
        st_code = np.full(m, -1, int)
        reached = (t - te) * direction >= 0
        done |= reached
        st_code[reached] = 0
        r1 = np.sqrt((Ya[0] + MU) ** 2 + Ya[1] ** 2 + Ya[2] ** 2)
        if r_earth_stop > 0:
            e_hit = (~done) & (r1 < r_earth_stop)
            done |= e_hit
            st_code[e_hit] = 1
        if r_moon_stop > 0:
            r2 = np.sqrt((Ya[0] - 1 + MU) ** 2 + Ya[1] ** 2 + Ya[2] ** 2)
            m_hit = (~done) & (r2 < r_moon_stop)
            done |= m_hit
            st_code[m_hit] = 2
        far = (~done) & (np.sqrt(Ya[0] ** 2 + Ya[1] ** 2 + Ya[2] ** 2) > r_far_stop)
        done |= far
        st_code[far] = 3
        bad = (~done) & ~np.all(np.isfinite(Ya), axis=0)
        done |= bad
        st_code[bad] = 4
        tiny = (~done) & (np.abs(ha) < 1e-14)
        done |= tiny
        st_code[tiny] = 4
        if done.any():
            gi = active[done]
            Y[:, gi] = Ya[:, done]
            status[gi] = st_code[done]
            keep = ~done
            active = active[keep]
            Ya, fa, ha, te = Ya[:, keep], fa[:, keep], ha[keep], te[keep]
            if active.size == 0:
                break
        # do not overshoot t_end by more than one natural step: limit h so dt <= remaining
        rem = (te - Ya[6]) * direction
        g_now = fa[6]
        lim = np.where(g_now > 0, rem / g_now * 1.000001 + 1e-12, np.abs(ha))
        ha = np.sign(ha) * np.minimum(np.abs(ha), np.maximum(lim, 1e-12))
    if active.size:
        Y[:, active] = Ya
        status[active] = 4
    passes = PerigeePasses()
    if passes_traj:
        passes.traj = np.concatenate(passes_traj)
        passes.state = np.concatenate(passes_state, axis=0)
        passes.count = passes.traj.size
    return Y, status, passes


# --------------------------------------------------------------------------- #
# vectorised two-body helpers
# --------------------------------------------------------------------------- #
def earth_inertial(states_rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotating states (N, >=6) -> Earth-centred aligned-inertial r, v (N, 3)."""
    r = states_rot[:, :3].copy()
    r[:, 0] += MU
    v = states_rot[:, 3:6].copy()
    v[:, 0] -= r[:, 1]
    v[:, 1] += r[:, 0]
    return r, v


def conic_elements(r: np.ndarray, v: np.ndarray, mu: float) -> dict[str, np.ndarray]:
    """Vectorised osculating elements of (N, 3) states: a, e, i, rp, energy, h."""
    rn = np.linalg.norm(r, axis=1)
    v2 = np.sum(v * v, axis=1)
    hvec = np.cross(r, v)
    hn = np.linalg.norm(hvec, axis=1)
    eps = 0.5 * v2 - mu / rn
    p = hn * hn / mu
    e = np.sqrt(np.maximum(0.0, 1.0 + 2.0 * eps * hn * hn / (mu * mu)))
    rp = p / (1.0 + e)
    inc = np.arccos(np.clip(hvec[:, 2] / hn, -1.0, 1.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(eps != 0, -mu / (2.0 * eps), np.inf)
        evec = np.cross(v, hvec) / mu - r / rn[:, None]
        ez = evec[:, 2] / np.linalg.norm(evec, axis=1)  # z of the periapsis direction
    return {"a": a, "e": e, "i": inc, "rp": rp, "eps": eps, "h": hn, "hvec": hvec, "ez": ez}
