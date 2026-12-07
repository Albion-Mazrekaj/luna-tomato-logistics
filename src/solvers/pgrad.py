"""Projected-gradient descent of the total DV on the solution manifold of a low-energy transfer.

A refined candidate ``P = (tarr, dvx, lon, slat, branch)`` satisfies two conditions at its Earth
perigee pass: radius = rp_E and inclination = i_E (or periapsis on the node for near-equatorial
Earth orbits). With four continuous parameters this leaves a 2-D family of transfers.
:func:`lowenergy.descend_dvx` only moves along dvx; here the cost gradient is projected onto the
null space of the constraint Jacobian (in scaled coordinates), a step is taken, and Newton
(:func:`lowenergy.newton_refine`) pulls the point back onto the manifold. Steps that do not lower
the cost are halved. Vectorised over candidates.
"""
from __future__ import annotations

import numpy as np

from config.constants import V_STAR
from src.solvers.lowenergy import NODE_MODE_INC, _pass_near, newton_refine

SCALE = np.array([1e-2, 3.0 / V_STAR, 1e-2, 1e-2])  # tarr [nd], dvx [nd], lon [rad], slat [-]
COLS = (0, 1, 2, 3)


def descend_full(l_aei, params, t_pass, rp_target, inc_target, cost, rounds: int = 15, step0: float = 1.0,
                 min_step: float = 0.03, h: float = 1e-8, tof_max=None, verbose: bool = False):
    """Returns (params, t_pass, cost, eps, inc) like ``descend_dvx``.

    ``cost(P, eps, inc, idx)`` -> estimated total DV [m/s] per candidate."""
    P = params.copy()
    tp = t_pass.copy()
    n = P.shape[0]
    node = inc_target < NODE_MODE_INC
    tmax = None if tof_max is None else np.broadcast_to(np.asarray(tof_max, float), (n,))
    step = np.full(n, step0)
    best_c = np.full(n, np.inf)
    eps_b = np.full(n, np.nan)
    inc_b = np.full(n, np.nan)
    active = np.ones(n, bool)
    for rnd in range(rounds):
        idx = np.nonzero(active & (step >= min_step))[0]
        if idx.size == 0:
            break
        m = idx.size
        stack = np.repeat(P[idx], 5, axis=0)
        for k, c in enumerate(COLS):
            stack[k + 1::5, c] += h
        tr = np.repeat(tp[idx], 5)
        r_, i_, e_, t_, f_, z_ = _pass_near(l_aei, stack, tr, 1e-11)
        ok = f_.reshape(m, 5).all(axis=1)
        r_, i_, e_, z_ = (a.reshape(m, 5) for a in (r_, i_, e_, z_))
        c_all = np.full((m, 5), np.inf)
        good = np.repeat(ok, 5)
        if good.any():
            gi = np.nonzero(good)[0]
            c_all.reshape(-1)[gi] = cost(stack[gi], e_.reshape(-1)[gi], i_.reshape(-1)[gi], np.repeat(idx, 5)[gi])
        c0 = c_all[:, 0]
        first = ~np.isfinite(best_c[idx])
        best_c[idx[first & ok]] = c0[first & ok]
        eps_b[idx[first & ok]] = e_[first & ok, 0]
        inc_b[idx[first & ok]] = i_[first & ok, 0]
        active[idx[~ok]] = False
        sel = np.nonzero(ok & np.isfinite(c_all).all(axis=1))[0]
        if sel.size == 0:
            continue
        g = (c_all[sel, 1:] - c_all[sel, :1]) / h * SCALE  # dc/dq, scaled coordinates
        con2 = np.where(node[idx[sel], None], z_[sel], i_[sel])
        Jr = (r_[sel, 1:] - r_[sel, :1]) / h / rp_target[idx[sel], None] * SCALE
        Ji = (con2[:, 1:] - con2[:, :1]) / h * SCALE
        trial = P[idx[sel]].copy()
        for q in range(sel.size):
            J = np.vstack([Jr[q], Ji[q]])
            try:
                proj = g[q] - J.T @ np.linalg.solve(J @ J.T, J @ g[q])
            except np.linalg.LinAlgError:
                proj = np.zeros(4)
            nrm = np.linalg.norm(proj)
            if not np.isfinite(nrm) or nrm < 1e-12:
                step[idx[sel[q]]] = 0.0
                continue
            trial[q, :4] -= step[idx[sel[q]]] * proj / nrm * SCALE
        trial[:, 3] = np.clip(trial[:, 3], -1.0, 1.0)
        gidx = idx[sel]
        P2, tp2, rp2, inc2, eps2, conv = newton_refine(l_aei, trial, tp[gidx], rp_target[gidx], inc_target[gidx],
                                                       iters=8)
        c2 = np.full(sel.size, np.inf)
        if conv.any():
            c2[conv] = cost(P2[conv], eps2[conv], inc2[conv], gidx[conv])
        if tmax is not None:
            c2[(P2[:, 0] - tp2) > tmax[gidx]] = np.inf
        better = conv & (c2 < best_c[gidx] - 1e-6)
        b = gidx[better]
        P[b], tp[b], best_c[b], eps_b[b], inc_b[b] = P2[better], tp2[better], c2[better], eps2[better], inc2[better]
        step[b] *= 1.5
        step[gidx[~better]] *= 0.5
        if verbose:
            print(f"    round {rnd}: {better.sum()}/{sel.size} improved, mean cost {np.nanmean(best_c[np.isfinite(best_c)]):.2f}",
                  flush=True)
    return P, tp, best_c, eps_b, inc_b
