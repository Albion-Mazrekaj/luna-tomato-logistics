"""Re-converge existing transfers under the official evaluator's model.

Every transfer built before 2026-12-01 used the README's Sun mass (332,946.05) and the
dynamics' 1 - MU / MU as Keplerian GMs. ESA's evaluator uses MU_S ~ 328,900.56 and the SI
GMs (see ``config/constants.py``). This module moves an old chunk onto the new model while
staying as close to it as possible:

* **Earth side (exact, analytic).** The departure position stays, and the orbit velocity there
  is recomputed with the new Keplerian GM. DV0 absorbs the difference, so the post-burn state
  (and hence the arc) is unchanged. The orbit is faster under the larger GM, so DV0 drops.
* **Arc (Sun mass).** Two-sided shooting with a patch point at mid-transfer. The forward leg
  runs from the fixed departure point with post-burn velocity ``w0``. The backward leg runs from
  the old arrival position ``rA`` with velocity ``vA`` at time ``tA``. Minimum-norm Gauss-Newton
  on (w0, vA, tA) closes the 6-dim mismatch at the patch point, with finite differences
  computed in one vectorised batch (``batch_propagator``). If the full Sun-mass change is too
  big a step, continuation in MU_S takes it in stages.
* **Exact rebuild.** Forward SciPy propagation at 1e-12 from the departure point, the cheapest
  insertion time near the arrival (``best_insertion_time``), DV2 from the new Keplerian GM, then
  the validator-equivalent checks (orbit membership, impact spheres) and a 1e-13 robustness
  re-check.
"""

from __future__ import annotations

import numpy as np

import src.physics.batch_propagator as bp
from config.constants import MU_S, MU_S_README, RHO_S, V_STAR, nd_to_days
from src.evaluation.validator import aei_matches
from src.physics.propagator import propagate_transfer
from src.solvers.lowenergy import (NODE_MODE_INC, SUN_PERIOD, Built, _pass_near, best_insertion_time, build_chunk,
                                   newton_refine)
from src.utils.kepler import (
    best_insertion_dv,
    earth_aei,
    earth_inertial_to_rotating,
    insertion_velocities,
    moon_aei,
    rotating_to_earth_inertial,
)
from config.constants import MU_EARTH

AEI = tuple[float, float, float]


def set_sun_mass(mu_s: float) -> None:
    """Sun mass used by the batch propagator (module globals read at call time)."""
    bp.MU_S = float(mu_s)
    bp._IND = float(mu_s) / (RHO_S * RHO_S)


def propagate_to(Y0: np.ndarray, t_end: np.ndarray, direction: float, rtol: float = 1e-12):
    """Batch-propagate (7, N) states to exactly ``t_end`` (first-order fix of the tiny overshoot)."""
    Y, st, _ = bp.propagate_batch(Y0, t_end, direction, rtol=rtol, atol=rtol * 1e-2, r_far_stop=30.0,
                                  max_steps=400000)
    f = bp.rhs_s(Y)
    dt = Y[6] - t_end
    Y = Y.copy()
    Y[:6] -= f[:6] / f[6] * dt
    Y[6] = t_end
    return Y, st


def earth_fix(r_dep_rot: np.ndarray, v_orb_rot_old: np.ndarray, e_aei: AEI):
    """Orbit state at the old departure position under the new Keplerian GM.

    Returns the rotating-frame state on the orbit whose velocity is closest to the old
    orbit velocity, or None."""
    s_old = rotating_to_earth_inertial(np.concatenate([r_dep_rot, v_orb_rot_old]))
    cands = insertion_velocities(s_old[:3], *e_aei, MU_EARTH)
    if not cands:
        return None
    k = int(np.argmin([np.linalg.norm(c - s_old[3:]) for c in cands]))
    return earth_inertial_to_rotating(np.concatenate([s_old[:3], cands[k]]))


def correct(t0, rdep, w0, tA, rA, vA, mu_s: float, iters: int = 14, h: float = 1e-7, kappa: float = 0.1,
            tol: float = 1e-11, max_step: float = 0.02, max_backtrack: int = 8, z0=None, rtol: float = 1e-12,
            history: list | None = None):
    """Vectorised two-sided shooting (see module doc). Arrays have a leading transfer axis.

    Returns (z, Fnorm, converged) with z = (w0, vA, tA) per transfer, shape (n, 7)."""
    set_sun_mass(mu_s)
    n = len(t0)
    z = np.column_stack([w0, vA, tA]).astype(float) if z0 is None else np.array(z0, float)
    tm = t0 + 0.5 * (tA - t0)
    S = np.array([1, 1, 1, 1, 1, 1, kappa], float)
    z_acc = z.copy()
    F_acc = np.full(n, np.inf)
    nback = np.zeros(n, int)
    conv = np.zeros(n, bool)
    alive = np.ones(n, bool)
    Fn_out = np.full(n, np.inf)
    for _ in range(iters):
        idx = np.nonzero(alive & ~conv)[0]
        if idx.size == 0:
            break
        m = idx.size
        # forward: nominal + 3 velocity perturbations; backward: nominal + 3 velocity + 1 time
        Yf = np.empty((7, m, 4))
        Yf[:3] = rdep[idx].T[:, :, None]
        Yf[3:6] = z[idx, 0:3].T[:, :, None]
        Yf[6] = t0[idx, None]
        for k in range(3):
            Yf[3 + k, :, k + 1] += h
        Yb = np.empty((7, m, 5))
        Yb[:3] = rA[idx].T[:, :, None]
        Yb[3:6] = z[idx, 3:6].T[:, :, None]
        Yb[6] = z[idx, 6][:, None]
        for k in range(3):
            Yb[3 + k, :, k + 1] += h
        Yb[6, :, 4] += h
        Pf, sf = propagate_to(Yf.reshape(7, -1), np.repeat(tm[idx], 4), 1.0, rtol)
        Pb, sb = propagate_to(Yb.reshape(7, -1), np.repeat(tm[idx], 5), -1.0, rtol)
        Pf = Pf.reshape(7, m, 4)[:6]
        Pb = Pb.reshape(7, m, 5)[:6]
        okf = (sf.reshape(m, 4) == 0).all(axis=1)
        okb = (sb.reshape(m, 5) == 0).all(axis=1)
        F = (Pf[:, :, 0] - Pb[:, :, 0]).T  # (m, 6)
        ok = okf & okb & np.isfinite(F).all(axis=1)
        Fn = np.where(ok, np.linalg.norm(F, axis=1), np.inf)
        if history is not None:
            row = np.full(n, np.nan)
            row[idx] = Fn
            history.append(row)
        worse = (Fn >= F_acc[idx]) & np.isfinite(F_acc[idx])
        for q in np.nonzero(worse)[0]:
            g = idx[q]
            nback[g] += 1
            if nback[g] > max_backtrack:
                alive[g] = False
                continue
            z[g] = z_acc[g] + 0.5 * (z[g] - z_acc[g])
        alive[idx[~ok & ~worse]] = False
        done = ok & (Fn < tol)
        conv[idx[done]] = True
        Fn_out[idx[ok & ~worse]] = Fn[ok & ~worse]
        upd = ok & ~done & ~worse
        acc = idx[upd]
        z_acc[acc] = z[acc]
        F_acc[acc] = Fn[upd]
        nback[acc] = 0
        J = np.empty((m, 6, 7))
        J[:, :, 0:3] = ((Pf[:, :, 1:4] - Pf[:, :, :1]) / h).transpose(1, 0, 2)
        J[:, :, 3:7] = (-(Pb[:, :, 1:5] - Pb[:, :, :1]) / h).transpose(1, 0, 2)
        for q in np.nonzero(upd)[0]:
            g = idx[q]
            Js = J[q] * S[None, :]
            try:
                step = -np.linalg.pinv(Js) @ F[q]
            except np.linalg.LinAlgError:
                alive[g] = False
                continue
            sn = np.linalg.norm(step)
            if not np.isfinite(sn):
                alive[g] = False
                continue
            if sn > max_step:
                step *= max_step / sn
            z[g] = z[g] + S * step
    # converged points are the last evaluated ones; others fall back to the best accepted point
    z_out = np.where(conv[:, None], z, z_acc)
    return z_out, Fn_out, conv & alive


def old_arrivals(t0, x0, dv0, T, mu_s: float = MU_S_README, rtol: float = 1e-12):
    """Pre-DV2 arrival states (n, 6) of old chunks under the old Sun mass (batch)."""
    set_sun_mass(mu_s)
    Y0 = np.vstack([x0[:, :3].T, (x0[:, 3:6] + dv0).T, t0[None, :]])
    Y, st = propagate_to(Y0, t0 + T, 1.0, rtol)
    return Y[:6].T, st == 0


def finish(e_id: int, l_id: int, e_aei: AEI, l_aei: AEI, t0: float, x0: np.ndarray, w0: np.ndarray,
           T_guess: float, robust_check: bool = True) -> Built | None:
    """Exact chunk from a departure state x0 (on the Earth orbit) and post-burn velocity w0."""
    set_sun_mass(MU_S)
    dv0 = w0 - x0[3:6]
    T1 = 0.5 * T_guess
    T2 = best_insertion_time(t0, x0, dv0, T1, T_guess, l_aei)
    if T2 is None:
        return None
    before, _, ok = propagate_transfer(t0, x0, dv0, np.zeros(3), np.zeros(3), T1, T2)
    ins = best_insertion_dv(before, *l_aei) if ok else None
    if ins is None:
        return None
    dv2 = ins[0]
    if not aei_matches(earth_aei(x0), e_aei):
        return None
    _, after, ok = propagate_transfer(t0, x0, dv0, np.zeros(3), dv2, T1, T2)
    if not ok or not aei_matches(moon_aei(after), l_aei):
        return None
    robust = True
    if robust_check:
        _, after2, ok2 = propagate_transfer(t0, x0, dv0, np.zeros(3), dv2, T1, T2, rtol=1e-13, atol=1e-13)
        robust = bool(ok2 and aei_matches(moon_aei(after2), l_aei, tol=5e-7))
    chunk = np.concatenate([[e_id, l_id, -1, t0], x0, dv0, np.zeros(3), dv2, [T1, T2]])
    dv = float((np.linalg.norm(dv0) + np.linalg.norm(dv2)) * V_STAR)
    return Built(chunk, dv, float(nd_to_days(T1 + T2)), robust)


def le_start(chunk: np.ndarray, x) -> np.ndarray:
    """Library parameters (tarr, dvx, lon, slat, branch) of an old low-energy chunk, shifted by
    whole Sun periods so tarr matches the chunk's absolute arrival time (as build_chunk did)."""
    P0 = np.array(x[:5], float)
    t_arr = chunk[3] + chunk[19] + chunk[20]
    P0[0] += round((t_arr - P0[0]) / SUN_PERIOD) * SUN_PERIOD
    return P0


def reconverge_le(chunks: np.ndarray, xs: list, earth: dict, moon: dict, stages=(1, 4, 12, 30), log=None,
                  build: bool = True):
    """Re-converge low-energy chunks from their library parameters ``xs`` under the official model.

    Newton (``newton_refine``: arrival time, longitude, latitude at the Moon orbit's periapsis;
    the Earth departure point is free) is continued in the Sun mass from the README value to the
    official one, in ``ns`` equal stages; transfers that fail are retried with more stages.
    Returns a list of (Built | None, info dict) per chunk (``build=False``: (params, t_pass))."""
    chunks = np.asarray(chunks, float)
    n = chunks.shape[0]
    P = np.array([le_start(c, x) for c, x in zip(chunks, xs)])
    tref = chunks[:, 3].copy()
    e_ids = chunks[:, 0].astype(int)
    l_ids = chunks[:, 1].astype(int)
    E = np.array([earth[e] for e in e_ids], float)
    Lm = np.array([moon[l] for l in l_ids], float)
    rp_t = E[:, 0] * (1.0 - E[:, 1])
    inc_t = E[:, 2].copy()
    # keep each transfer's original targeting: inclination match, or (near-equatorial) perigee on the node
    set_sun_mass(MU_S_README)
    _, inc0, _, _, ok0, ez0 = _pass_near((Lm[:, 0], Lm[:, 1], Lm[:, 2]), P, tref, 1e-11)
    node = np.where(ok0 & (np.abs(inc0 - inc_t) < 2e-4), False, inc_t < NODE_MODE_INC)
    node |= ok0 & (np.abs(inc0 - inc_t) >= 2e-4) & (np.abs(ez0) < 1e-5)
    P_fin = np.full_like(P, np.nan)
    t_fin = np.full(n, np.nan)
    info = [{"stage": None} for _ in range(n)]
    todo = np.arange(n)
    for ns in stages:
        if todo.size == 0:
            break
        mus = np.linspace(MU_S_README, MU_S, ns + 1)[1:]
        Pc = P[todo].copy()
        tc = tref[todo].copy()
        ok = np.ones(todo.size, bool)
        for mu_s in mus:
            set_sun_mass(mu_s)
            sub = np.nonzero(ok)[0]
            if sub.size == 0:
                break
            g = todo[sub]
            la = (Lm[g, 0], Lm[g, 1], Lm[g, 2])
            P2, tp2, _, _, _, conv = newton_refine(la, Pc[sub], tc[sub], rp_t[g], inc_t[g], node=node[g])
            Pc[sub] = P2
            tc[sub] = np.where(np.isfinite(tp2), tp2, tc[sub])
            ok[sub] = conv
        for q in np.nonzero(ok)[0]:
            P_fin[todo[q]] = Pc[q]
            t_fin[todo[q]] = tc[q]
            info[todo[q]]["stage"] = ns
        if log:
            log(f"  LE continuation, {ns} stage(s): converged {int(ok.sum())}/{todo.size}")
        todo = todo[~ok]
    set_sun_mass(MU_S)
    out = []
    for g in range(n):
        if not np.isfinite(t_fin[g]):
            out.append((None, info[g]))
            continue
        if not build:
            out.append(((P_fin[g], t_fin[g]), info[g]))
            continue
        b = build_chunk(int(e_ids[g]), int(l_ids[g]), earth[int(e_ids[g])], moon[int(l_ids[g])], P_fin[g], t_fin[g])
        if b is None:
            info[g]["fail"] = "build"
        out.append((b, info[g]))
    return out


def reconverge(chunks: np.ndarray, earth: dict, moon: dict, stages=(1, 3, 8), log=None):
    """Re-converge old chunks (n, 21) under the official model (fixed-endpoint shooting).

    Returns a list of (Built | None, info dict) per chunk."""
    chunks = np.asarray(chunks, float)
    n = chunks.shape[0]
    t0 = chunks[:, 3].copy()
    x0_old = chunks[:, 4:10].copy()
    dv0 = chunks[:, 10:13] + 0.0
    T = chunks[:, 19] + chunks[:, 20]
    w0 = x0_old[:, 3:6] + dv0
    rdep = x0_old[:, :3]
    arr, ok_arr = old_arrivals(t0, x0_old, dv0, T)
    rA, vA = arr[:, :3], arr[:, 3:6]
    tA = t0 + T
    info = [{"stage": None, "F": np.inf} for _ in range(n)]
    z_final = np.full((n, 7), np.nan)
    todo = np.nonzero(ok_arr)[0]
    for ns in stages:
        if todo.size == 0:
            break
        mus = np.linspace(MU_S_README, MU_S, ns + 1)[1:]
        z = None
        conv = np.ones(todo.size, bool)
        Fn = None
        for mu_s in mus:
            sub = np.nonzero(conv)[0]
            z_sub, Fn_sub, c_sub = correct(t0[todo[sub]], rdep[todo[sub]], w0[todo[sub]], tA[todo[sub]],
                                           rA[todo[sub]], vA[todo[sub]], mu_s,
                                           z0=None if z is None else z[sub])
            if z is None:
                z = np.full((todo.size, 7), np.nan)
                Fn = np.full(todo.size, np.inf)
            z[sub] = z_sub
            Fn[sub] = Fn_sub
            conv[sub] = c_sub
            conv[np.setdiff1d(np.arange(todo.size), sub)] = False
        for q in np.nonzero(conv)[0]:
            g = todo[q]
            z_final[g] = z[q]
            info[g] = {"stage": ns, "F": float(Fn[q])}
        if log:
            log(f"  stages={ns}: converged {int(conv.sum())}/{todo.size}")
        todo = todo[~conv]
    out = []
    for g in range(n):
        e_id, l_id = int(chunks[g, 0]), int(chunks[g, 1])
        if not np.isfinite(z_final[g]).all():
            out.append((None, info[g]))
            continue
        x0n = earth_fix(rdep[g], x0_old[g, 3:6], earth[e_id])
        if x0n is None:
            info[g]["fail"] = "earth_fix"
            out.append((None, info[g]))
            continue
        b = finish(e_id, l_id, earth[e_id], moon[l_id], t0[g], x0n, z_final[g, 0:3], z_final[g, 6] - t0[g])
        if b is None:
            info[g]["fail"] = "build"
        out.append((b, info[g]))
    set_sun_mass(MU_S)
    return out
