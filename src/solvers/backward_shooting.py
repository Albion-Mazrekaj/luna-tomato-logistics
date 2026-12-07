"""Backward-shooting transfer design (Moon orbit -> back to Earth orbit).

Random forward search rarely hits the Moon. Shooting *backwards* from the target
Moon orbit turns the problem around: every candidate starts exactly on the Moon
orbit, and Earth is a huge target for the backward arc.

Decision variables (7):

    [t_arr, v_inf, lon, s_lat, branch, f_peri, f_dep]

* The arrival is the periapsis of a lunar approach hyperbola that lies **in a
  plane with the target inclination** (so insertion is always possible):
  periapsis direction at longitude ``lon`` and latitude ``s_lat * i_L``, orbit
  normal chosen among the two with n_z = cos(i_L) (``branch`` < 1 or >= 1),
  excess speed ``v_inf`` and periapsis radius r_peri = rp_L + f_peri (ra_L - rp_L).
* ``DV2`` at periapsis is the analytic minimum impulse onto the Moon orbit
  (a, e, i) (``kepler.best_insertion_dv``) - tangential and coplanar.
* The arc is propagated **backwards** from ``t_arr`` until it first reaches the
  departure radius  r_dep = rp_E + f_dep * (ra_E - rp_E)  of the Earth orbit.
* There, ``DV0`` is the smallest impulse from a velocity on the Earth orbit
  (a, e, i) at that position (analytic, ``kepler.insertion_velocities``).
* ``t_arr`` only sets the Sun phase (period ~29.5 days); ``t0 = t_arr - T``.

The resulting 2-impulse transfer (``DV1 = 0``) is converted into a standard
21-value chunk and **re-validated by forward propagation**, recomputing DV2 so
the Moon-orbit tolerance holds at 1e-12 integration accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from config.constants import EARTH_POS, MU_EARTH, MU_MOON, V_STAR, nd_to_days, velocity_to_nd
from src.evaluation.mass_calculator import TimeMode, delivered_mass_from_chunk
from src.physics.bcp_model import bcp_rhs
from src.physics.propagator import propagate_transfer
from src.utils.kepler import (
    best_insertion_dv,
    earth_inertial_to_rotating,
    insertion_velocities,
    moon_inertial_to_rotating,
    rotating_to_earth_inertial,
)

AEI = tuple[float, float, float]
PENALTY = 1e5


@dataclass
class ShotResult:
    """Outcome of one backward shot (``chunk`` is None when infeasible)."""

    score: float                 # objective to minimise (DV in m/s, or penalty)
    chunk: np.ndarray | None = None
    dv_mps: float = np.inf
    tof_days: float = np.inf
    mass: float = 0.0


class BackwardShootingUDP:
    """PyGMO problem: minimise total DV of a 2-impulse Earth->Moon-orbit transfer."""

    def __init__(
        self,
        e_id: int,
        l_id: int,
        earth_aei: AEI,
        moon_aei: AEI,
        c_ref: float = 1e9,
        d_id: int = -1,
        tof_max_days: float = 8.0,
        vinf_range_mps: tuple[float, float] = (200.0, 1500.0),
        mode: TimeMode = "duration",
        rtol: float = 1e-10,
    ) -> None:
        self.e_id, self.l_id, self.d_id = e_id, l_id, d_id
        self.earth_aei, self.moon_aei = earth_aei, moon_aei
        self.c_ref = c_ref
        self.T_max = tof_max_days * 86400.0 / 3.7567696752e5
        self.vinf_lo, self.vinf_hi = (float(velocity_to_nd(v)) for v in vinf_range_mps)
        self.mode = mode
        self.rtol = rtol
        a, e, _ = earth_aei
        self.rp_e, self.ra_e = a * (1 - e), a * (1 + e)
        al, el_, _ = moon_aei
        self.rp_l, self.ra_l = al * (1 - el_), al * (1 + el_)

    # ---------------------------------------------------------------- pygmo
    def get_bounds(self) -> tuple[list[float], list[float]]:
        tp = 2 * np.pi
        sun_period = 2 * np.pi / 0.925195985
        lb = [self.T_max, self.vinf_lo, 0.0, -1.0, 0.0, 0.0, 0.0]
        ub = [self.T_max + sun_period, self.vinf_hi, tp, 1.0, 2.0, 1.0, 1.0]
        return lb, ub

    def get_name(self) -> str:
        return f"Backward shot e={self.e_id} -> l={self.l_id}"

    def fitness(self, x: np.ndarray) -> list[float]:
        return [self.shoot(x).score]

    # ---------------------------------------------------------------- core
    def periapsis_state(self, v_inf: float, lon: float, s_lat: float, branch: float, r_p: float) -> np.ndarray:
        """Moon-centred (aligned-inertial) periapsis state of an approach hyperbola
        lying in a plane with the target inclination i_L."""
        mu = MU_MOON
        inc = self.moon_aei[2]
        lat = s_lat * min(inc, np.pi - inc)
        p_hat = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        # unit normals n with n . p_hat = 0 and n_z = cos(inc)
        ref = np.array([0.0, 0.0, 1.0]) if abs(p_hat[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        b1 = np.cross(p_hat, ref)
        b1 /= np.linalg.norm(b1)
        b2 = np.cross(p_hat, b1)
        A, B = b1[2], b2[2]
        R = np.hypot(A, B)
        phi = np.arctan2(B, A)
        d = np.arccos(np.clip(np.cos(inc) / R, -1.0, 1.0)) if R > 1e-14 else 0.0
        ang = phi + d if branch < 1.0 else phi - d
        n_hat = np.cos(ang) * b1 + np.sin(ang) * b2
        q_hat = np.cross(n_hat, p_hat)
        v_p = np.sqrt(v_inf**2 + 2.0 * mu / r_p)
        return np.concatenate([r_p * p_hat, v_p * q_hat])

    def shoot(self, x: np.ndarray, rtol: float | None = None) -> ShotResult:
        """Evaluate one decision vector (backward propagation + analytic DV0/DV2)."""
        rtol = self.rtol if rtol is None else rtol
        t_arr, v_inf, lon, s_lat, branch, f_peri, f_dep = map(float, x)
        r_peri = self.rp_l + f_peri * (self.ra_l - self.rp_l)
        r_dep = self.rp_e + f_dep * (self.ra_e - self.rp_e)
        arr = moon_inertial_to_rotating(self.periapsis_state(v_inf, lon, s_lat, branch, r_peri))
        ins = best_insertion_dv(arr, *self.moon_aei)
        if ins is None:
            return ShotResult(PENALTY * 0.6)
        dv2 = ins[0]

        def hit(t, s):
            return np.sqrt((s[0] - EARTH_POS[0]) ** 2 + s[1] ** 2 + s[2] ** 2) - r_dep

        hit.terminal = True
        sol = solve_ivp(bcp_rhs, (t_arr, t_arr - self.T_max), arr, method="DOP853",
                        rtol=rtol, atol=rtol, events=hit, vectorized=True)
        if not sol.success:
            return ShotResult(2 * PENALTY)
        if sol.t_events[0].size == 0:
            r_min = np.min(np.linalg.norm(sol.y[:3].T - EARTH_POS, axis=1))
            return ShotResult(PENALTY * (1.0 + (r_min - r_dep)))
        t_dep = float(sol.t_events[0][0])
        s_dep = sol.y_events[0][0]
        s_in = rotating_to_earth_inertial(s_dep)
        cands = insertion_velocities(s_in[:3], *self.earth_aei, MU_EARTH)
        if not cands:
            # out of the Earth-orbit plane band: |z|/r must be <= sin(i_E)
            excess = abs(s_in[2]) / np.linalg.norm(s_in[:3]) - np.sin(min(self.earth_aei[2], np.pi - self.earth_aei[2]))
            return ShotResult(PENALTY * (0.1 + max(excess, 0.0)))
        dvs = [s_in[3:] - c for c in cands]
        k = int(np.argmin([np.linalg.norm(d) for d in dvs]))
        dv0 = dvs[k]
        x0 = earth_inertial_to_rotating(np.concatenate([s_in[:3], cands[k]]))
        T = t_arr - t_dep
        dv_mps = float((np.linalg.norm(dv0) + np.linalg.norm(dv2)) * V_STAR)
        chunk = np.concatenate([[self.e_id, self.l_id, self.d_id, t_dep], x0, dv0, np.zeros(3), dv2,
                                [T / 2, T / 2]])
        mass = delivered_mass_from_chunk(t_dep, dv0, np.zeros(3), dv2, T / 2, T / 2, self.c_ref, self.mode)
        # minimise DV; capacity enters only if it binds (mass < landed mass)
        return ShotResult(dv_mps - 1e-3 * mass, chunk, dv_mps, float(nd_to_days(T)), mass)

    def finalize(self, x: np.ndarray) -> ShotResult:
        """Build the chunk at 1e-12 accuracy and re-derive DV2 by forward propagation."""
        res = self.shoot(np.asarray(x, float), rtol=1e-12)
        if res.chunk is None:
            return res
        c = res.chunk.copy()
        before, _, ok = propagate_transfer(c[3], c[4:10], c[10:13], c[13:16], np.zeros(3), c[19], c[20])
        ins = best_insertion_dv(before, *self.moon_aei) if ok else None
        if ins is None:
            return ShotResult(PENALTY)
        c[16:19] = ins[0]
        dv_mps = float((np.linalg.norm(c[10:13]) + np.linalg.norm(c[16:19])) * V_STAR)
        mass = delivered_mass_from_chunk(c[3], c[10:13], c[13:16], c[16:19], c[19], c[20], self.c_ref, self.mode)
        return ShotResult(dv_mps - 1e-3 * mass, c, dv_mps, float(nd_to_days(c[19] + c[20])), mass)


def optimise_shot(
    udp: BackwardShootingUDP,
    pop_size: int = 24,
    generations: int = 60,
    seed: int = 0,
    x0: np.ndarray | None = None,
    local_evals: int = 300,
    backend: str = "auto",
    validate=None,
    n_keep: int = 15,
) -> tuple[ShotResult, np.ndarray]:
    """Global search + local polish; returns the finalized best shot and its x.

    backend:
        "pygmo" - SADE + NLopt Subplex (needs pygmo).
        "scipy" - scipy differential_evolution + Nelder-Mead (no extra dependency;
                  use this where pygmo cannot be installed or is blocked).
        "auto"  - pygmo if importable, otherwise scipy.

    Robustness: the ``n_keep`` best feasible points seen during the search are kept.
    If the best one fails the 1e-12 rebuild (``finalize``) or the optional
    ``validate(chunk) -> bool`` check, the next one is tried, so a search that found
    feasible transfers never comes back empty-handed.
    """
    if backend == "auto":
        try:
            import pygmo  # noqa: F401

            backend = "pygmo"
        except ImportError:
            backend = "scipy"
    lb, ub = map(np.asarray, udp.get_bounds())
    x_init = None if x0 is None else np.clip(np.asarray(x0, float), lb, ub)

    feasible_cut = 0.2 * PENALTY  # scores below this are real transfers (DV in m/s)
    best: list[tuple[float, tuple]] = []  # sorted (score, x)

    def f(z: np.ndarray) -> float:
        val = udp.fitness(z)[0]
        if val < feasible_cut and (len(best) < n_keep or val < best[-1][0]):
            key = tuple(np.round(z, 12))
            if all(k != key for _, k in best):
                best.append((val, key))
                best.sort(key=lambda t: t[0])
                del best[n_keep:]
        return val

    if backend == "pygmo":
        import pygmo as pg

        class _Wrapped:
            def get_bounds(self):
                return udp.get_bounds()

            def fitness(self, z):
                return [f(np.asarray(z))]

        pop = pg.population(pg.problem(_Wrapped()), size=pop_size, seed=seed)
        if x_init is not None:
            pop.set_x(0, x_init)
        if generations > 0:
            pop = pg.algorithm(pg.sade(gen=generations, variant=2, variant_adptv=1, ftol=1e-6, xtol=1e-6,
                                       seed=seed)).evolve(pop)
        if local_evals > 0:
            nl = pg.nlopt("sbplx")
            nl.maxeval = local_evals
            pop = pg.algorithm(nl).evolve(pop)
        x = np.asarray(pop.champion_x)
    else:
        from scipy.optimize import differential_evolution, minimize

        dim = lb.size
        x, fx = x_init, (f(x_init) if x_init is not None else np.inf)
        if generations > 0:
            de = differential_evolution(
                f, list(zip(lb, ub)), popsize=max(2, int(np.ceil(pop_size / dim))), maxiter=generations,
                strategy="rand1bin", mutation=(0.5, 1.0), recombination=0.9, tol=1e-8, seed=seed,
                x0=x_init, polish=False, init="latinhypercube",
            )
            if de.fun < fx:
                x, fx = de.x, de.fun
        if x is None:
            x = lb + np.random.default_rng(seed).random(dim) * (ub - lb)
        if local_evals > 0:
            loc = minimize(f, x, method="Nelder-Mead", bounds=list(zip(lb, ub)),
                           options={"maxfev": local_evals, "xatol": 1e-9, "fatol": 1e-6})
            if loc.fun < f(x):
                x = loc.x
        x = np.clip(np.asarray(x, float), lb, ub)

    # finalize the champion first, then the other good points, until one passes
    tried: list[np.ndarray] = [np.asarray(x, float)] + [np.asarray(k, float) for _, k in best]
    first: tuple[ShotResult, np.ndarray] | None = None
    for xc in tried:
        res = udp.finalize(xc)
        if first is None:
            first = (res, xc)
        if res.chunk is not None and (validate is None or validate(res.chunk)):
            return res, xc
    return first


# =========================================================================== #
# 3-impulse variant: mid-course correction
# =========================================================================== #
class MidcourseShootingUDP(BackwardShootingUDP):
    """Backward shot + mid-course burn (uses all three impulses).

    The 2-impulse shot fails when the backward arc reaches the Earth-orbit radius
    outside the orbit's plane band (|z|/r > sin i_E; e.g. near-equatorial orbits)
    and is weak when the departure geometry is poor. Here:

    1. Propagate backwards from the lunar approach hyperbola (as before) until the
       arc reaches the departure radius; keep the arc as a dense solution.
    2. Move that point onto the Earth orbit's plane band (nearest point with the same
       radius) and pick the on-orbit velocity closest to the arc velocity.
    3. Newton-solve DV0 so the forward arc from there hits the backward arc's
       position ``tau`` later (patch point).
    4. DV1 = velocity mismatch at the patch; DV2 = analytic lunar insertion.

    Decision variables (8): the 7 of :class:`BackwardShootingUDP` + ``tau_days``.
    """

    def __init__(self, *args, tau_range_days: tuple[float, float] = (0.1, 2.0), **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.tau_lo, self.tau_hi = (d * 86400.0 / 3.7567696752e5 for d in tau_range_days)

    def get_bounds(self) -> tuple[list[float], list[float]]:
        lb, ub = super().get_bounds()
        return lb + [self.tau_lo], ub + [self.tau_hi]

    def get_name(self) -> str:
        return f"Mid-course shot e={self.e_id} -> l={self.l_id}"

    def _plane_band_point(self, r: np.ndarray) -> np.ndarray:
        """Nearest point to ``r`` (same radius) that an orbit with inclination i_E can contain."""
        inc = self.earth_aei[2]
        rn = np.linalg.norm(r)
        # margin as an angle (1e-9 rad): a relative margin on z vanishes in round-off for tiny i
        z_max = rn * np.sin(max(min(inc, np.pi - inc) - 1e-9, 0.0))
        if abs(r[2]) <= z_max:
            return r.copy()
        z = np.sign(r[2]) * z_max
        rho = np.hypot(r[0], r[1])
        k = np.sqrt(max(rn * rn - z * z, 0.0)) / rho if rho > 0 else 0.0
        return np.array([r[0] * k, r[1] * k, z])

    def _radius_band_point(self, r: np.ndarray) -> np.ndarray:
        """Clamp |r| into [rp_E, ra_E]: the event radius can sit a hair outside when the
        optimiser departs exactly at periapsis/apoapsis (f_dep = 0 or 1)."""
        rn = np.linalg.norm(r)
        lo, hi = self.rp_e * (1 + 1e-13), self.ra_e * (1 - 1e-13)
        target = min(max(rn, lo), hi) if lo <= hi else 0.5 * (self.rp_e + self.ra_e)
        return r * (target / rn)

    def _target(self, t0: float, x0: np.ndarray, dv0: np.ndarray, tau: float, rtol: float) -> np.ndarray:
        s = x0.copy()
        s[3:] += dv0
        sol = solve_ivp(bcp_rhs, (t0, t0 + tau), s, method="DOP853", rtol=rtol, atol=rtol, vectorized=True)
        return sol.y[:, -1]

    def shoot(self, x: np.ndarray, rtol: float | None = None) -> ShotResult:
        rtol = self.rtol if rtol is None else rtol
        t_arr, v_inf, lon, s_lat, branch, f_peri, f_dep, tau = map(float, x)
        r_peri = self.rp_l + f_peri * (self.ra_l - self.rp_l)
        r_dep = self.rp_e + f_dep * (self.ra_e - self.rp_e)
        arr = moon_inertial_to_rotating(self.periapsis_state(v_inf, lon, s_lat, branch, r_peri))
        ins = best_insertion_dv(arr, *self.moon_aei)
        if ins is None:
            return ShotResult(PENALTY * 0.6)
        dv2 = ins[0]

        def hit(t, s):
            return np.sqrt((s[0] - EARTH_POS[0]) ** 2 + s[1] ** 2 + s[2] ** 2) - r_dep

        hit.terminal = True
        back = solve_ivp(bcp_rhs, (t_arr, t_arr - self.T_max), arr, method="DOP853",
                         rtol=rtol, atol=rtol, events=hit, vectorized=True, dense_output=True)
        if not back.success:
            return ShotResult(2 * PENALTY)
        if back.t_events[0].size == 0:
            r_min = np.min(np.linalg.norm(back.y[:3].T - EARTH_POS, axis=1))
            return ShotResult(PENALTY * (1.0 + (r_min - r_dep)))
        t_dep = float(back.t_events[0][0])
        T = t_arr - t_dep
        tau = min(tau, 0.8 * T)
        t_patch = t_dep + tau
        patch = back.sol(t_patch)

        # departure point on the Earth orbit (plane band), velocity closest to the arc's
        s_in = rotating_to_earth_inertial(back.y_events[0][0])
        r_dep_vec = self._plane_band_point(self._radius_band_point(s_in[:3]))
        cands = insertion_velocities(r_dep_vec, *self.earth_aei, MU_EARTH)
        if not cands:
            return ShotResult(PENALTY * 0.4)
        k = int(np.argmin([np.linalg.norm(s_in[3:] - c) for c in cands]))
        x0 = earth_inertial_to_rotating(np.concatenate([r_dep_vec, cands[k]]))
        x_arc = earth_inertial_to_rotating(s_in)  # arc state at departure (rotating)

        # Newton: DV0 such that the forward arc reaches the patch position at t_patch
        dv0 = x_arc[3:] - x0[3:]
        h = 1e-7
        tol = max(1e-11, 100.0 * rtol)  # position match (1e-10 nd ~ 4 cm at rtol 1e-12)
        for _ in range(12):
            end = self._target(t_dep, x0, dv0, tau, rtol)
            err = end[:3] - patch[:3]
            if np.linalg.norm(err) < tol:
                break
            J = np.empty((3, 3))
            for j in range(3):
                d = dv0.copy()
                d[j] += h
                J[:, j] = (self._target(t_dep, x0, d, tau, rtol)[:3] - end[:3]) / h
            try:
                step = np.linalg.solve(J, -err)
            except np.linalg.LinAlgError:
                return ShotResult(PENALTY * 0.3)
            dv0 = dv0 + step
            if not np.all(np.isfinite(dv0)) or np.linalg.norm(dv0) > 20.0:  # > ~20 km/s: diverged
                return ShotResult(PENALTY * 0.3)
        else:
            return ShotResult(PENALTY * 0.3)
        dv1 = patch[3:] - end[3:]

        dv_mps = float((np.linalg.norm(dv0) + np.linalg.norm(dv1) + np.linalg.norm(dv2)) * V_STAR)
        T2 = t_arr - t_patch
        chunk = np.concatenate([[self.e_id, self.l_id, self.d_id, t_dep], x0, dv0, dv1, dv2, [tau, T2]])
        mass = delivered_mass_from_chunk(t_dep, dv0, dv1, dv2, tau, T2, self.c_ref, self.mode)
        return ShotResult(dv_mps - 1e-3 * mass, chunk, dv_mps, float(nd_to_days(T)), mass)

    def finalize(self, x: np.ndarray) -> ShotResult:
        """Rebuild at 1e-12 and re-derive DV2 by forward propagation (DV1 kept)."""
        res = self.shoot(np.asarray(x, float), rtol=1e-12)
        if res.chunk is None:
            return res
        c = res.chunk.copy()
        before, _, ok = propagate_transfer(c[3], c[4:10], c[10:13], c[13:16], np.zeros(3), c[19], c[20])
        ins = best_insertion_dv(before, *self.moon_aei) if ok else None
        if ins is None:
            return ShotResult(PENALTY)
        c[16:19] = ins[0]
        dv_mps = float((np.linalg.norm(c[10:13]) + np.linalg.norm(c[13:16]) + np.linalg.norm(c[16:19])) * V_STAR)
        mass = delivered_mass_from_chunk(c[3], c[10:13], c[13:16], c[16:19], c[19], c[20], self.c_ref, self.mode)
        return ShotResult(dv_mps - 1e-3 * mass, c, dv_mps, float(nd_to_days(c[19] + c[20])), mass)