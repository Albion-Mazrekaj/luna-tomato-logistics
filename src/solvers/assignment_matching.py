"""Fast (e, l, d) selection by alternating exact bipartite assignments.

The weighted 3DM over (e, l, d) with *all* destinations is a large MILP
(``#trajectory variants x 400`` candidates). It decomposes naturally:

* given the destination of every Moon orbit (l -> d), choosing which Earth orbit
  (and which trajectory variant) serves each Moon orbit is an exact bipartite
  assignment e <-> l with value ``max_variant min(m_l, (200 - dT) c_ld)``;
* given e <-> l, choosing destinations is an exact bipartite assignment l <-> d.

Alternating the two (``scipy.optimize.linear_sum_assignment``, milliseconds each)
reaches a block-wise optimum; random perturbations of the destination map plus
re-alternation (iterated local search) escape poor local optima.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from config.constants import HORIZON_DAYS


@dataclass
class Variant:
    e: int
    l: int
    m: float        # landed mass m_l [kg]
    tof: float      # transfer duration [days]
    key: object     # caller's handle (e.g. pool key)


@dataclass
class AssignResult:
    picks: list[tuple[Variant, int, float]]   # (variant, destination, delivered mass)
    objective: float
    seconds: float
    rounds: int


def _evaluate(var_l, var_e, var_m, var_cap_day, C, e_of_l, d_of_l):
    """Delivered mass per Moon orbit for the given maps (best variant per pair)."""
    tot = 0.0
    for l in range(C.shape[0]):
        if e_of_l[l] < 0 or d_of_l[l] < 0:
            continue
        m = (var_l == l) & (var_e == e_of_l[l])
        if m.any():
            tot += float(np.max(np.minimum(var_m[m], var_cap_day[m] * C[l, d_of_l[l]])))
    return tot


def alternating_match(variants: list[Variant], C: np.ndarray, e_ids: list[int], seconds: float = 60.0,
                      seed: int = 0, init_d: dict[int, int] | None = None, max_transfers: int = 400,
                      verbose: bool = False) -> AssignResult:
    """Iterated alternating assignment. ``C[l, d]`` = capacity per day."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_l, n_d = C.shape
    e_pos = {e: k for k, e in enumerate(e_ids)}
    var_e = np.array([e_pos[v.e] for v in variants])
    var_l = np.array([v.l for v in variants])
    var_m = np.array([v.m for v in variants])
    var_cap_day = np.array([HORIZON_DAYS - v.tof for v in variants])
    n_e = len(e_ids)
    by_l = [np.nonzero(var_l == l)[0] for l in range(n_l)]

    def assign_el(d_of_l):
        c = np.where(d_of_l >= 0, C[np.arange(n_l), np.maximum(d_of_l, 0)], 0.0)
        val = np.minimum(var_m, var_cap_day * c[var_l])
        V = np.zeros((n_e, n_l))
        np.maximum.at(V, (var_e, var_l), val)
        r, cidx = linear_sum_assignment(V, maximize=True)
        e_of_l = np.full(n_l, -1)
        for a, b in zip(r, cidx):
            if V[a, b] > 0:
                e_of_l[b] = a
        return e_of_l

    def assign_ld(e_of_l):
        V = np.zeros((n_l, n_d))
        for l in range(n_l):
            if e_of_l[l] < 0:
                continue
            idx = by_l[l][var_e[by_l[l]] == e_of_l[l]]
            if idx.size == 0:
                continue
            V[l] = np.max(np.minimum(var_m[idx, None], var_cap_day[idx, None] * C[l][None, :]), axis=0)
        r, cidx = linear_sum_assignment(V, maximize=True)
        d_of_l = np.full(n_l, -1)
        for a, b in zip(r, cidx):
            if V[a, b] > 0:
                d_of_l[a] = b
        return d_of_l

    def climb(d_of_l):
        best = -1.0
        e_of_l = None
        for _ in range(50):
            e_of_l = assign_el(d_of_l)
            d_of_l = assign_ld(e_of_l)
            val = _evaluate(var_l, var_e, var_m, var_cap_day, C, e_of_l, d_of_l)
            if val <= best + 1e-9:
                break
            best = val
        return best, e_of_l, d_of_l

    if init_d is not None:
        d0 = np.full(n_l, -1)
        for l, d in init_d.items():
            d0[l] = d
    else:  # greedy start: each l its highest-capacity free destination
        d0 = np.full(n_l, -1)
        used = set()
        for l in rng.permutation(n_l):
            for d in np.argsort(-C[l]):
                if d not in used:
                    d0[l] = d
                    used.add(d)
                    break
    best_val, best_e, best_d = climb(d0)
    rounds = 1
    cur_val, cur_d = best_val, best_d.copy()
    while time.perf_counter() - t0 < seconds:
        rounds += 1
        d1 = cur_d.copy()
        # perturb: shuffle destinations among a random subset of Moon orbits
        k = int(rng.integers(4, 40))
        sub = rng.choice(n_l, size=k, replace=False)
        d1[sub] = d1[rng.permutation(sub)]
        val, e1, d1 = climb(d1)
        if val > cur_val - 1e-9 or rng.random() < 0.02:
            cur_val, cur_d = val, d1
        if val > best_val + 1e-9:
            best_val, best_e, best_d = val, e1, d1
            if verbose:
                print(f"    round {rounds}: {best_val:,.1f} kg", flush=True)
    picks = []
    for l in range(n_l):
        if best_e[l] < 0 or best_d[l] < 0:
            continue
        idx = by_l[l][var_e[by_l[l]] == best_e[l]]
        vals = np.minimum(var_m[idx], var_cap_day[idx] * C[l, best_d[l]])
        j = idx[int(np.argmax(vals))]
        if vals.max() > 0:
            picks.append((variants[j], int(best_d[l]), float(vals.max())))
    picks.sort(key=lambda p: -p[2])
    picks = picks[:max_transfers]
    return AssignResult(picks, float(sum(p[2] for p in picks)), time.perf_counter() - t0, rounds)
