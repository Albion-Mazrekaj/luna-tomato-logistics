"""Library-based backward shooting with low-energy arrivals.

The original :mod:`backward_shooting` optimises every (e, l) pair from scratch with
a 7-8 variable global search. It leaves a lot of DV on the table:

* the arrival is often not at the Moon orbit's periapsis (for elliptic Moon orbits
  that alone costs up to hundreds of m/s at DV2);
* the departure is not at the Earth orbit's perigee and not tangential;
* the arrival excess speed is >= 200 m/s by construction and transfers are capped
  at 8 days, which excludes the cheaper, slower arrivals.

This module designs transfers in three stages that share work across pairs:

1. **Library** (per Moon orbit ``l``): many backward arcs from the *exact*
   periapsis of ``l`` (radius rp_L, plane with inclination i_L, tangential
   velocity ``v_esc + dvx``) are propagated in one vectorised batch. Every Earth
   perigee pass is recorded. DV2 = ``v_esc + dvx - v_peri(l)`` is exact and
   tangential.
2. **Screening** (per Earth orbit ``e``): a pass whose perigee radius equals rp_E
   and whose plane has inclination i_E allows a tangential, in-plane departure
   burn DV0 = v_arc(rp_E) - v_peri(e). The energy of each pass gives that DV0
   analytically; perigee-radius and inclination mismatches rank the candidates.
3. **Newton** (batch): adjust (t_arr, lon, lat) so the pass hits rp_E and i_E
   exactly (minimum-norm Gauss-Newton with finite differences).

:func:`build_chunk` then rebuilds the transfer with SciPy at 1e-12, picks the
cheapest insertion time on the forward arc, re-derives DV2 exactly like the
validator, and checks it (optionally also at 1e-13, for robustness).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

from config.constants import EARTH_POS, MOON_POS, MU, MU_EARTH, MU_MOON, V_STAR, nd_to_days
from src.evaluation.mass_calculator import delivered_mass_from_chunk, landed_mass
from src.evaluation.validator import aei_matches
from src.physics.batch_propagator import conic_elements, earth_inertial, propagate_batch
from src.physics.bcp_model import bcp_rhs
from src.physics.propagator import propagate_transfer
from src.utils.kepler import (
    best_insertion_dv,
    earth_aei,
    earth_inertial_to_rotating,
    insertion_velocities,
    moon_aei,
    rotating_to_earth_inertial,
)

AEI = tuple[float, float, float]
MU_E = 1.0 - MU  # Earth GM of the dynamics (osculating conics of the arcs)
SUN_PERIOD = 2.0 * np.pi / 0.925195985


# --------------------------------------------------------------------------- #
# arrival states
# --------------------------------------------------------------------------- #
def moon_peri(l_aei: AEI) -> tuple[float, float, float]:
    """(rp, v_peri, v_esc) of a Moon orbit (non-dimensional).

    ``v_peri`` is the orbit's periapsis speed under the evaluator's Keplerian GM (``MU_MOON``);
    ``v_esc`` (dynamics GM ``MU``) is only the reference of the arrival-speed parameter dvx."""
    a, e, _ = l_aei
    rp = a * (1.0 - e)
    return rp, np.sqrt(MU_MOON * (1.0 + e) / rp), np.sqrt(2.0 * MU / rp)


def earth_peri(e_aei: AEI) -> tuple[float, float]:
    """(rp, v_peri) of an Earth orbit (non-dimensional), with the evaluator's Keplerian GM."""
    a, e, _ = e_aei
    rp = a * (1.0 - e)
    return rp, np.sqrt(MU_EARTH * (1.0 + e) / rp)


def arrival_states(l_aei: AEI, tarr, dvx, lon, slat, branch) -> np.ndarray:
    """Rotating-frame periapsis states (7, N) of arcs arriving tangentially at rp_L
    in a plane with inclination i_L, with speed ``v_esc + dvx``.

    ``l_aei`` may be one orbit (scalars) or one orbit per row ((N,) arrays)."""
    tarr, dvx, lon, slat, branch = (np.atleast_1d(np.asarray(v, float)) for v in (tarr, dvx, lon, slat, branch))
    _, _, inc = l_aei
    rp, _, vesc = moon_peri(l_aei)
    lat = slat * np.minimum(inc, np.pi - inc)
    cl = np.cos(lat)
    p = np.stack([cl * np.cos(lon), cl * np.sin(lon), np.sin(lat)])  # (3, N)
    ref = np.zeros_like(p)
    use_z = np.abs(p[2]) < 0.9
    ref[2, use_z] = 1.0
    ref[0, ~use_z] = 1.0
    b1 = np.cross(p.T, ref.T).T
    b1 /= np.linalg.norm(b1, axis=0)
    b2 = np.cross(p.T, b1.T).T
    A, B = b1[2], b2[2]
    R = np.hypot(A, B)
    phi = np.arctan2(B, A)
    d = np.arccos(np.clip(np.cos(inc) / np.maximum(R, 1e-300), -1.0, 1.0))
    ang = np.where(branch < 1.0, phi + d, phi - d)
    n = np.cos(ang) * b1 + np.sin(ang) * b2
    q = np.cross(n.T, p.T).T
    v = vesc + dvx
    r_in = rp * p
    v_in = v * q
    Y = np.empty((7, tarr.size))
    Y[0] = r_in[0] + MOON_POS[0]
    Y[1] = r_in[1]
    Y[2] = r_in[2]
    Y[3] = v_in[0] + r_in[1]   # v_rot = v_in - z x r
    Y[4] = v_in[1] - r_in[0]
    Y[5] = v_in[2]
    Y[6] = tarr
    return Y


# --------------------------------------------------------------------------- #
# library
# --------------------------------------------------------------------------- #
@dataclass
class Library:
    """Backward arcs from one Moon orbit and their Earth perigee passes."""

    l_aei: AEI
    params: np.ndarray       # (N, 5): tarr, dvx, lon, slat, branch
    pass_arc: np.ndarray     # (P,) arc index of each pass
    pass_t: np.ndarray       # (P,) physical time of the pass
    pass_rp: np.ndarray      # (P,) perigee radius (two-body, Earth)
    pass_inc: np.ndarray     # (P,) inclination of the pass conic
    pass_eps: np.ndarray     # (P,) two-body energy w.r.t. Earth

    @property
    def tof(self) -> np.ndarray:
        return self.params[self.pass_arc, 0] - self.pass_t

    @property
    def dv2(self) -> np.ndarray:
        _, vperi, vesc = moon_peri(self.l_aei)
        return vesc + self.params[self.pass_arc, 1] - vperi


def sample_params(n: int, dvx_range: tuple[float, float], rng: np.random.Generator) -> np.ndarray:
    lo, hi = dvx_range
    return np.column_stack([
        rng.uniform(0.0, SUN_PERIOD, n),
        rng.uniform(lo, hi, n),
        rng.uniform(0.0, 2 * np.pi, n),
        rng.uniform(-1.0, 1.0, n),
        rng.integers(0, 2, n) * 1.5,
    ])


def passes_of(l_aei: AEI, params: np.ndarray, tof_max: float, rtol: float = 1e-10, rmax: float = 0.13,
              chunk: int = 4000):
    """Propagate arcs backwards for ``tof_max`` (nd) and return their perigee passes."""
    arcs, ts, rps, incs, epss = [], [], [], [], []
    for s in range(0, params.shape[0], chunk):
        p = params[s:s + chunk]
        Y0 = arrival_states(l_aei, *p.T)
        _, _, P = propagate_batch(Y0, p[:, 0] - tof_max, -1.0, rtol=rtol, atol=rtol * 1e-2, record_perigee=True,
                                  perigee_rmax=rmax, r_moon_stop=0.0045, r_far_stop=8.0)
        if P.count == 0:
            continue
        r, v = earth_inertial(P.state)
        el = conic_elements(r, v, MU_E)
        arcs.append(P.traj + s)
        ts.append(P.state[:, 6])
        rps.append(el["rp"])
        incs.append(el["i"])
        epss.append(el["eps"])
    cat = (lambda xs, dt=float: np.concatenate(xs) if xs else np.empty(0, dt))
    return cat(arcs, int), cat(ts), cat(rps), cat(incs), cat(epss)


def build_library(l_aei: AEI, n: int, dvx_range_mps: tuple[float, float], tof_max_days: float, seed: int = 0,
                  rmax: float = 0.13) -> Library:
    rng = np.random.default_rng(seed)
    params = sample_params(n, (dvx_range_mps[0] / V_STAR, dvx_range_mps[1] / V_STAR), rng)
    tof_max = tof_max_days * 86400.0 / 3.7567696752e5
    arc, t, rp, inc, eps = passes_of(l_aei, params, tof_max, rmax=rmax)
    return Library(l_aei, params, arc, t, rp, inc, eps)


def estimate(lib: Library, e_aei: AEI) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per pass: (DV0 estimate, DV2, radius mismatch, inclination mismatch) for Earth orbit ``e``."""
    rpE, vE = earth_peri(e_aei)
    v_dep = np.sqrt(np.maximum(2.0 * (lib.pass_eps + MU_E / rpE), 0.0))
    dv0 = v_dep - vE
    return dv0, lib.dv2, lib.pass_rp - rpE, lib.pass_inc - e_aei[2]


# --------------------------------------------------------------------------- #
# Newton refinement (batch)
# --------------------------------------------------------------------------- #
def _pass_near(l_aei: AEI, params: np.ndarray, t_ref: np.ndarray, rtol: float, window: float = 0.6):
    """For each param row, the perigee pass closest in time to t_ref (within ``window`` nd).

    Returns (rp, inc, eps, t_pass, found, ez)."""
    n = params.shape[0]
    Y0 = arrival_states(l_aei, *params.T)
    _, _, P = propagate_batch(Y0, t_ref - window, -1.0, rtol=rtol, atol=rtol * 1e-2, record_perigee=True,
                              perigee_rmax=0.2, r_moon_stop=0.0045, r_far_stop=8.0)
    rp = np.full(n, np.nan)
    inc = np.full(n, np.nan)
    eps = np.full(n, np.nan)
    tp = np.full(n, np.nan)
    ez = np.full(n, np.nan)
    if P.count:
        r, v = earth_inertial(P.state)
        el = conic_elements(r, v, MU_E)
        dt = np.abs(P.state[:, 6] - t_ref[P.traj])
        order = np.lexsort((dt, P.traj))
        first = np.ones(order.size, bool)
        first[1:] = P.traj[order][1:] != P.traj[order][:-1]
        sel = order[first]
        ok = dt[sel] < window
        sel = sel[ok]
        j = P.traj[sel]
        rp[j], inc[j], eps[j], tp[j] = el["rp"][sel], el["i"][sel], el["eps"][sel], P.state[sel, 6]
        ez[j] = el["ez"][sel]
    return rp, inc, eps, tp, np.isfinite(rp), ez


NODE_MODE_INC = np.radians(3.0)  # below this Earth-orbit inclination: depart at the node instead


def newton_refine(l_aei: AEI, params: np.ndarray, t_ref: np.ndarray, rp_target: np.ndarray, inc_target: np.ndarray,
                  iters: int = 16, rtol: float = 1e-11, h: float = 1e-8, tol_r: float = 2e-8, tol_i: float = 2e-5,
                  max_step: float = 0.05, max_backtrack: int = 6, node: np.ndarray | None = None):
    """Gauss-Newton on (tarr, lon, slat) so the pass near ``t_ref`` has perigee radius
    ``rp_target`` and inclination ``inc_target``. Vectorised over candidates.

    Near-equatorial targets (``inc_target < NODE_MODE_INC``): an exact plane match is
    often impossible (z = 0 is invariant in the BCP), so the second condition is that
    the perigee lies on the node (z of the periapsis direction = 0); the departure
    point is then inside the orbit's plane band and the small plane mismatch costs
    only ~ v_arc v_E di^2 / (2 DV0).

    A step that increases the residual is halved back towards the last accepted
    point (backtracking), which matters on long, chaotic arcs.

    ``l_aei`` may also hold one Moon orbit per candidate ((n,) arrays). ``node`` (bool per
    candidate) overrides the node-mode choice (default: ``inc_target < NODE_MODE_INC``).

    Returns (params, t_pass, rp, inc, eps, converged)."""
    per_row = np.ndim(l_aei[0]) > 0
    P = params.copy()
    t_ref = t_ref.copy()
    node = inc_target < NODE_MODE_INC if node is None else np.asarray(node, bool)
    n = P.shape[0]
    conv = np.zeros(n, bool)
    alive = np.ones(n, bool)
    rp = inc = eps = tp = None
    cols = (0, 2, 3)
    P_acc = P.copy()
    t_acc = t_ref.copy()
    F_acc = np.full(n, np.inf)
    nback = np.zeros(n, int)
    for it in range(iters):
        idx = np.nonzero(alive & ~conv)[0]
        if idx.size == 0:
            break
        m = idx.size
        stack = np.repeat(P[idx], 4, axis=0)
        for k, c in enumerate(cols):
            stack[k + 1::4, c] += h
        tr = np.repeat(t_ref[idx], 4)
        la = tuple(np.repeat(np.asarray(v)[idx], 4) for v in l_aei) if per_row else l_aei
        r_, i_, e_, t_, f_, z_ = _pass_near(la, stack, tr, rtol)
        r_ = r_.reshape(m, 4)
        i_ = i_.reshape(m, 4)
        e_ = e_.reshape(m, 4)
        t_ = t_.reshape(m, 4)
        f_ = f_.reshape(m, 4)
        z_ = z_.reshape(m, 4)
        nd_ = node[idx]
        if rp is None:
            rp, inc, eps, tp = (np.full(n, np.nan) for _ in range(4))
        rp[idx], inc[idx], eps[idx], tp[idx] = r_[:, 0], i_[:, 0], e_[:, 0], t_[:, 0]
        # second condition: inclination, or periapsis on the node for near-equatorial targets
        i_ = np.where(nd_[:, None], z_, i_)
        tgt_i = np.where(nd_, 0.0, inc_target[idx])
        ok = f_.all(axis=1) & np.isfinite(i_).all(axis=1)
        F = np.stack([(r_[:, 0] - rp_target[idx]) / rp_target[idx], i_[:, 0] - tgt_i], axis=1)
        Fn = np.where(ok, np.linalg.norm(F, axis=1), np.inf)
        # backtracking: a trial that failed or got worse is pulled halfway back to the accepted point
        worse = (Fn >= F_acc[idx] * (1 - 1e-6)) & np.isfinite(F_acc[idx])
        for q in np.nonzero(worse)[0]:
            g = idx[q]
            nback[g] += 1
            if nback[g] > max_backtrack:
                alive[g] = False
                continue
            P[g] = P_acc[g] + 0.5 * (P[g] - P_acc[g])
            t_ref[g] = t_acc[g]
        alive[idx[~ok & ~worse]] = False  # first evaluation failed: no accepted point to return to
        done = (np.abs(r_[:, 0] - rp_target[idx]) < tol_r) & (np.abs(F[:, 1]) < np.where(nd_, 1e-8, tol_i)) & ok
        conv[idx[done]] = True
        upd = ok & ~done & ~worse
        if not upd.any():
            continue
        acc = idx[upd]
        P_acc[acc] = P[acc]
        t_acc[acc] = tp[acc]
        F_acc[acc] = Fn[upd]
        nback[acc] = 0
        J = np.empty((m, 2, 3))
        J[:, 0, :] = ((r_[:, 1:] - r_[:, :1]) / rp_target[idx, None]) / h
        J[:, 1, :] = (i_[:, 1:] - i_[:, :1]) / h
        for q in np.nonzero(upd)[0]:
            g = idx[q]
            try:
                step = -np.linalg.pinv(J[q]) @ F[q]
            except np.linalg.LinAlgError:
                alive[g] = False
                continue
            sn = np.linalg.norm(step)
            if not np.isfinite(sn):
                alive[g] = False
                continue
            if sn > max_step:
                step *= max_step / sn
            for k, c in enumerate(cols):
                P[g, c] += step[k]
            P[g, 3] = np.clip(P[g, 3], -1.0, 1.0)
            t_ref[g] = tp[g]
    return P, tp, rp, inc, eps, conv & alive


def descend_dvx(l_aei: AEI, params: np.ndarray, t_pass: np.ndarray, rp_target: np.ndarray, inc_target: np.ndarray,
                cost, step_mps: float = 12.0, min_step_mps: float = 1.5, max_rounds: int = 12, tof_max: float | None = None):
    """Continuation towards lower arrival energy: lower dvx, re-converge, keep if cheaper.

    ``cost(params, eps, inc, idx)`` -> estimated total DV per candidate. Vectorised.
    Returns (params, t_pass, cost, eps, inc)."""
    P = params.copy()
    tp = t_pass.copy()
    n = P.shape[0]
    step = np.full(n, step_mps / V_STAR)
    tmax = None if tof_max is None else np.broadcast_to(np.asarray(tof_max, float), (n,))
    best_c = np.full(n, np.inf)
    eps_b = np.full(n, np.nan)
    inc_b = np.full(n, np.nan)
    # baseline cost from a fresh evaluation of the current points
    r0, i0, e0, t0, f0, _ = _pass_near(l_aei, P, tp, 1e-11)
    ok0 = f0
    best_c[ok0] = cost(P[ok0], e0[ok0], i0[ok0], np.nonzero(ok0)[0])
    eps_b[ok0], inc_b[ok0] = e0[ok0], i0[ok0]
    active = ok0 & np.isfinite(best_c)
    for _ in range(max_rounds):
        idx = np.nonzero(active & (step * V_STAR >= min_step_mps))[0]
        if idx.size == 0:
            break
        trial = P[idx].copy()
        trial[:, 1] -= step[idx]
        P2, tp2, rp2, inc2, eps2, conv = newton_refine(l_aei, trial, tp[idx], rp_target[idx], inc_target[idx], iters=7)
        c2 = np.full(idx.size, np.inf)
        if conv.any():
            c2[conv] = cost(P2[conv], eps2[conv], inc2[conv], idx[conv])
        if tmax is not None:
            c2[(P2[:, 0] - tp2) > tmax[idx]] = np.inf
        better = conv & (c2 < best_c[idx] - 1e-9)
        g = idx[better]
        P[g], tp[g], best_c[g], eps_b[g], inc_b[g] = P2[better], tp2[better], c2[better], eps2[better], inc2[better]
        step[idx[~better]] *= 0.5
    return P, tp, best_c, eps_b, inc_b


# --------------------------------------------------------------------------- #
# exact chunk (SciPy, validator-consistent)
# --------------------------------------------------------------------------- #
@dataclass
class Built:
    chunk: np.ndarray
    dv_mps: float
    tof_days: float
    robust: bool


def _earth_r(s: np.ndarray) -> float:
    return float(np.sqrt((s[0] - EARTH_POS[0]) ** 2 + s[1] ** 2 + s[2] ** 2))


def _moon_r(s: np.ndarray) -> float:
    return float(np.sqrt((s[0] - MOON_POS[0]) ** 2 + s[1] ** 2 + s[2] ** 2))


def _radial(s: np.ndarray, center: np.ndarray) -> float:
    return float((s[0] - center[0]) * s[3] + (s[1] - center[1]) * s[4] + (s[2] - center[2]) * s[5])


def departure_from_arc(sol, t_pass_guess: float, e_aei: AEI, window: float = 0.3):
    """Departure on the Earth orbit from a dense backward arc near its perigee pass.

    Returns (t_dep, x0_rot, dv0) or None."""
    a, e, _ = e_aei
    rpE, raE = a * (1 - e), a * (1 + e)
    lo, hi = max(t_pass_guess - window, sol.t.min()), min(t_pass_guess + window, sol.t.max())
    ts = np.linspace(lo, hi, 600)
    S = sol.sol(ts)
    q = (S[0] - EARTH_POS[0]) * S[3] + S[1] * S[4] + S[2] * S[5]
    r = np.sqrt((S[0] - EARTH_POS[0]) ** 2 + S[1] ** 2 + S[2] ** 2)
    k = np.nonzero((q[:-1] < 0) & (q[1:] >= 0))[0]  # perigee in forward time
    if k.size == 0:
        return None
    k = k[np.argmin(np.abs(ts[k] - t_pass_guess))]
    t_pg = brentq(lambda t: _radial(sol.sol(t), EARTH_POS), ts[k], ts[k + 1], xtol=1e-14)
    r_pg = _earth_r(sol.sol(t_pg))
    if r_pg > raE:
        return None
    if r_pg >= rpE:
        t_dep = t_pg
    else:  # arc dips below the orbit's perigee: depart where it crosses rp_E outbound
        t_hi = t_pg + 0.05
        while _earth_r(sol.sol(t_hi)) < rpE and t_hi < sol.t.max():
            t_hi += 0.05
        t_dep = brentq(lambda t: _earth_r(sol.sol(t)) - rpE * (1 + 1e-12), t_pg, min(t_hi, sol.t.max()), xtol=1e-15)
    s_arc = sol.sol(t_dep)
    s_in = rotating_to_earth_inertial(s_arc)
    rn = np.linalg.norm(s_in[:3])
    r_vec = s_in[:3] * (min(max(rn, rpE * (1 + 1e-13)), raE * (1 - 1e-13)) / rn)
    # keep the departure point inside the orbit's plane band |z|/r <= sin(i_E) (node departures
    # of near-equatorial orbits sit within round-off of the band edge)
    inc = e_aei[2]
    z_max = np.linalg.norm(r_vec) * np.sin(max(min(inc, np.pi - inc) - 1e-12, 0.0))
    if abs(r_vec[2]) > z_max:
        rr = np.linalg.norm(r_vec)
        if abs(r_vec[2]) - z_max > 1e-6 * rr:  # far outside: not a node departure
            return None
        z = np.sign(r_vec[2]) * z_max
        rho = np.hypot(r_vec[0], r_vec[1])
        k = np.sqrt(max(rr * rr - z * z, 0.0)) / rho
        r_vec = np.array([r_vec[0] * k, r_vec[1] * k, z])
    cands = insertion_velocities(r_vec, *e_aei, MU_EARTH)
    if not cands:
        return None
    kk = int(np.argmin([np.linalg.norm(s_in[3:] - c) for c in cands]))
    x0 = earth_inertial_to_rotating(np.concatenate([r_vec, cands[kk]]))
    dv0 = s_in[3:] - cands[kk]
    return t_dep, x0, dv0


def best_insertion_time(t0: float, x0: np.ndarray, dv0: np.ndarray, T1: float, T_guess: float, l_aei: AEI,
                        window: float = 0.25, rtol: float = 1e-12):
    """Leg-2 duration T2 (with T1 fixed) that minimises the insertion DV near the arrival."""
    s = x0.copy()
    s[3:] += dv0
    leg1 = solve_ivp(bcp_rhs, (t0, t0 + T1), s, method="DOP853", rtol=rtol, atol=rtol, vectorized=True)
    if not leg1.success:
        return None
    s1 = leg1.y[:, -1]
    T2g = T_guess - T1
    lo, hi = max(T2g - window, 1e-6), T2g + window
    tA = t0 + T1
    leg2 = solve_ivp(bcp_rhs, (tA, tA + hi), s1, method="DOP853", rtol=rtol, atol=rtol,
                     vectorized=True, dense_output=True)
    if not leg2.success:
        return None
    rpL = l_aei[0] * (1.0 - l_aei[1])

    def cost(t):
        ins = best_insertion_dv(leg2.sol(t), *l_aei)
        return ins[1] if ins is not None else np.inf

    # perilune(s) near the expected arrival: Moon radial velocity changes sign - -> +
    ts = np.linspace(tA + lo, tA + hi, 2001)
    S = leg2.sol(ts)
    q = (S[0] - MOON_POS[0]) * S[3] + S[1] * S[4] + S[2] * S[5]
    ks = np.nonzero((q[:-1] < 0) & (q[1:] >= 0))[0]
    if ks.size == 0:
        return None
    ks = ks[np.argsort(np.abs(ts[ks] - (tA + T2g)))][:2]
    best_t, best_c = None, np.inf
    for k in ks:
        tp = brentq(lambda t: _radial(leg2.sol(t), MOON_POS), ts[k], ts[k + 1], xtol=1e-15)
        cands = [tp]
        if _moon_r(leg2.sol(tp)) < rpL:  # dips below the orbit's periapsis: use the rp crossings
            f = (lambda t: _moon_r(leg2.sol(t)) - rpL * (1 + 1e-12))
            for side in (-1, 1):
                d = 1e-5
                while d < 0.05 and f(tp + side * d) < 0:
                    d *= 2
                if f(tp + side * d) > 0:
                    a_, b_ = sorted((tp, tp + side * d))
                    cands.append(brentq(f, a_, b_, xtol=1e-15))
        for tc in cands:
            # fine local search: insertion is feasible only in a narrow window around periapsis
            grid = tc + np.linspace(-3e-4, 3e-4, 241)
            c = np.array([cost(t) for t in grid])
            if not np.isfinite(c).any():
                continue
            j = int(np.argmin(c))
            a_, b_ = grid[max(j - 1, 0)], grid[min(j + 1, grid.size - 1)]
            t_j, c_j = grid[j], c[j]
            if np.isfinite(cost(a_)) and np.isfinite(cost(b_)) and b_ > a_:
                res = minimize_scalar(cost, bounds=(a_, b_), method="bounded", options={"xatol": 1e-13})
                if res.fun < c_j:
                    t_j, c_j = res.x, res.fun
            if c_j < best_c:
                best_t, best_c = t_j, c_j
    if best_t is None:
        return None
    return float(best_t - tA)


def build_chunk(e_id: int, l_id: int, e_aei: AEI, l_aei: AEI, param: np.ndarray, t_pass: float,
                robust_check: bool = True) -> Built | None:
    """Exact (1e-12) transfer from refined library parameters, validated like the official checker."""
    param = np.array(param, float)
    # the BCP is periodic in t (Sun period): shift so the departure time is >= 0
    k = max(0, int(np.ceil((0.5 - t_pass) / SUN_PERIOD)))
    param[0] += k * SUN_PERIOD
    t_pass = t_pass + k * SUN_PERIOD
    Y0 = arrival_states(l_aei, *[np.array([v]) for v in param])[:, 0]
    tarr = float(param[0])
    t_stop = t_pass - 0.4
    back = solve_ivp(bcp_rhs, (tarr, t_stop), Y0[:6], method="DOP853", rtol=1e-12, atol=1e-12,
                     vectorized=True, dense_output=True)
    if not back.success:
        return None
    dep = departure_from_arc(back, t_pass, e_aei)
    if dep is None:
        return None
    t_dep, x0, dv0 = dep
    T = tarr - t_dep
    T1 = 0.5 * T
    T2 = best_insertion_time(t_dep, x0, dv0, T1, T, l_aei)
    if T2 is None:
        return None
    before, _, ok = propagate_transfer(t_dep, x0, dv0, np.zeros(3), np.zeros(3), T1, T2)
    ins = best_insertion_dv(before, *l_aei) if ok else None
    if ins is None:
        return None
    dv2 = ins[0]
    chunk = np.concatenate([[e_id, l_id, -1, t_dep], x0, dv0, np.zeros(3), dv2, [T1, T2]])
    # validator-equivalent check
    if not aei_matches(earth_aei(x0), e_aei):
        return None
    _, after, ok = propagate_transfer(t_dep, x0, dv0, np.zeros(3), dv2, T1, T2)
    if not ok or not aei_matches(moon_aei(after), l_aei):
        return None
    robust = True
    if robust_check:
        _, after2, ok2 = propagate_transfer(t_dep, x0, dv0, np.zeros(3), dv2, T1, T2, rtol=1e-13, atol=1e-13)
        robust = bool(ok2 and aei_matches(moon_aei(after2), l_aei, tol=5e-7))
    dv = float((np.linalg.norm(dv0) + np.linalg.norm(dv2)) * V_STAR)
    return Built(chunk, dv, float(nd_to_days(T1 + T2)), robust)


def mass_of(dv_mps: float) -> float:
    return float(landed_mass(dv_mps))


__all__ = [
    "Library", "build_library", "estimate", "newton_refine", "build_chunk", "arrival_states", "moon_peri",
    "earth_peri", "delivered_mass_from_chunk", "mass_of",
]
