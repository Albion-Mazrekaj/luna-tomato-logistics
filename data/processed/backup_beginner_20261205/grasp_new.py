"""GRASP for weighted 3-dimensional matching, with an exact (MIP) local search.

Greedy Randomized Adaptive Search Procedure (Feo & Resende, 1995), extended into a
matheuristic ("GRASP + exact large-neighbourhood search + elite merging"):

    1. Construction   - randomised greedy: transfers are taken in order of a
                        perturbed weight  w_i * U(1 - alpha, 1)  and added when
                        their e, l and d are all still free.
    2. Local search   - (a) "insert + repair" moves to a local optimum: insert an
                        unselected transfer, eject the (<= 3) selected ones it
                        conflicts with, greedily refill the freed nodes.
                        (b) Exact large-neighbourhood search (``mip=True``, the
                        default when HiGHS is available): remove a *connected
                        cluster* of K selected transfers (breadth-first over the
                        conflict graph from a random seed) and re-solve the freed
                        region to optimality with HiGHS while every other transfer
                        stays fixed. The new region is kept if it is not worse
                        (ties let the search drift across plateaus). K adapts so
                        that one sub-MIP takes about ``mip_target`` seconds: the
                        largest region that can still be solved exactly.
    3. Elite merging  - (path-relinking analogue) ``merge`` solves the problem
                        restricted to the union of several solutions exactly, so
                        gains found by parallel workers in different regions of
                        the same incumbent are combined instead of keeping only
                        the best worker's.

Why (b) matters: the insert + repair moves change at most ~10 transfers at once
and stall at deep local optima; on Matching I a region of ~2,500 transfers is
re-solved exactly in about a second, which escapes them.

``mip=False`` gives the classic GRASP (construction + insert/repair, most
iterations restarting from the incumbent with a random ``destroy`` share removed).
Runs parallelise across processes with different seeds (``main_beginner.py``).
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from src.utils.io import Transfer

try:  # HiGHS Python API (pip install highspy); scipy.optimize.milp is the fallback
    import highspy
except ImportError:  # pragma: no cover - depends on the machine
    highspy = None

EPS = 1e-9


@dataclass
class GraspResult:
    selected: list[int]
    objective: float
    iterations: int
    seconds: float
    history: list[tuple[float, float]] = field(default_factory=list)  # (time, best objective)
    mip_k: int | None = None  # adaptive neighbourhood size at the end (MIP mode)


class Grasp:
    """GRASP solver bound to one instance."""

    def __init__(self, transfers: Sequence[Transfer]) -> None:
        self.n = len(transfers)
        self.E = [t.e for t in transfers]
        self.L = [t.l for t in transfers]
        self.D = [t.d for t in transfers]
        self.W = [float(t.weight) for t in transfers]
        self.w_arr = np.asarray(self.W, dtype=float)
        self.size_e = max(self.E, default=0) + 1
        self.size_l = max(self.L, default=0) + 1
        self.size_d = max(self.D, default=0) + 1
        # candidates for the insertion move, heaviest first
        self.by_weight = [int(k) for k in np.argsort(-self.w_arr, kind="stable") if self.W[k] > 0]
        rank = {k: r for r, k in enumerate(self.by_weight)}
        # transfers incident to each node, heaviest first (for the repair step)
        self.inc_e: dict[int, list[int]] = {}
        self.inc_l: dict[int, list[int]] = {}
        self.inc_d: dict[int, list[int]] = {}
        for k in self.by_weight:
            self.inc_e.setdefault(self.E[k], []).append(k)
            self.inc_l.setdefault(self.L[k], []).append(k)
            self.inc_d.setdefault(self.D[k], []).append(k)
        self._rank = rank

        # ---- array view for the MIP neighbourhoods: one global id per node
        self.n_nodes = self.size_e + self.size_l + self.size_d
        e = np.asarray(self.E, dtype=np.int64)
        l_ = np.asarray(self.L, dtype=np.int64)
        d = np.asarray(self.D, dtype=np.int64)
        self.nodes = np.stack([e, self.size_e + l_, self.size_e + self.size_l + d], axis=1).reshape(-1, 3)
        positive = np.asarray(self.by_weight, dtype=np.int64)
        self.positive = np.sort(positive)
        flat = self.nodes[positive].ravel()
        order = np.argsort(flat, kind="stable")
        self.inc_idx = np.repeat(positive, 3)[order]          # CSR: transfers by node
        self.inc_ptr = np.zeros(self.n_nodes + 1, dtype=np.int64)
        np.cumsum(np.bincount(flat, minlength=self.n_nodes), out=self.inc_ptr[1:])
        self._mip_k: int | None = None   # adaptive neighbourhood size, kept across run() calls
        self._stall = 0                  # LNS steps since the last strict gain, kept across run() calls
        self._allowed: np.ndarray | None = None  # optional candidate filter for the sub-MIPs
        self._highs = None

    def set_candidate_filter(self, allowed: np.ndarray | None) -> None:
        """Restrict sub-MIP candidates to ``allowed`` (bool per transfer); None = all.

        Transfers of the incumbent are always allowed, so every restricted region
        still contains the current solution (moves never get worse).
        """
        self._allowed = None if allowed is None else np.asarray(allowed, dtype=bool)

    # ------------------------------------------------------------------ state
    def _empty(self) -> tuple[list[int], list[int], list[int], list[bool]]:
        return [-1] * self.size_e, [-1] * self.size_l, [-1] * self.size_d, [False] * self.n

    def _state_from(self, selected: Sequence[int]):
        oe, ol, od, sel = self._empty()
        for k in selected:
            oe[self.E[k]] = ol[self.L[k]] = od[self.D[k]] = k
            sel[k] = True
        return oe, ol, od, sel

    # ----------------------------------------------------------- construction
    def construct(self, rng: np.random.Generator, alpha: float) -> list[int]:
        """Randomised greedy construction."""
        noisy = self.w_arr * rng.uniform(1.0 - alpha, 1.0, self.n) if alpha > 0 else self.w_arr
        order = np.argsort(-noisy, kind="stable")
        E, L, D, W = self.E, self.L, self.D, self.W
        ue = bytearray(self.size_e)
        ul = bytearray(self.size_l)
        ud = bytearray(self.size_d)
        out: list[int] = []
        for k in order.tolist():
            if W[k] <= 0:
                continue
            e, l, d = E[k], L[k], D[k]
            if ue[e] or ul[l] or ud[d]:
                continue
            ue[e] = ul[l] = ud[d] = 1
            out.append(k)
        return out

    def construct_from(
        self, base: Sequence[int], rng: np.random.Generator, alpha: float, destroy: float
    ) -> list[int]:
        """Elite-guided construction: keep a random (1 - destroy) share of ``base``,
        then complete it with the randomised greedy. Converges much faster on
        large instances than building from scratch."""
        keep = [k for k in base if rng.random() >= destroy]
        noisy = self.w_arr * rng.uniform(1.0 - alpha, 1.0, self.n) if alpha > 0 else self.w_arr
        order = np.argsort(-noisy, kind="stable")
        E, L, D, W = self.E, self.L, self.D, self.W
        ue, ul, ud = bytearray(self.size_e), bytearray(self.size_l), bytearray(self.size_d)
        for k in keep:
            ue[E[k]] = ul[L[k]] = ud[D[k]] = 1
        out = list(keep)
        for k in order.tolist():
            e, l, d = E[k], L[k], D[k]
            if W[k] <= 0 or ue[e] or ul[l] or ud[d]:
                continue
            ue[e] = ul[l] = ud[d] = 1
            out.append(k)
        return out

    # ----------------------------------------------------------- local search
    def local_search(self, selected: Sequence[int], focus: Sequence[int] | None = None) -> list[int]:
        """Worklist local search with the insert + repair move; returns a local optimum.

        Move: force-insert an unselected transfer t, eject the (<= 3) selected
        transfers it conflicts with, then greedily refill the freed nodes with
        free transfers. Gain = w_t - w(ejected) + w(refill). This covers plain
        insertion, 1-in/k-out and 1-out/2-in swaps (up to 3-out / 7-in).

        Only transfers next to a change are re-examined (worklist), so after an
        elite restart only the region around ``focus`` (indices of changed
        transfers) is searched instead of the whole instance.
        """
        E, L, D, W = self.E, self.L, self.D, self.W
        inc_e, inc_l, inc_d, rank = self.inc_e, self.inc_l, self.inc_d, self._rank
        oe, ol, od, sel = self._state_from(selected)
        inq = bytearray(self.n)
        queue: deque[int] = deque()

        def push_nodes(k: int) -> None:
            for lst in (inc_e.get(E[k], ()), inc_l.get(L[k], ()), inc_d.get(D[k], ())):
                for j in lst:
                    if not inq[j] and not sel[j]:
                        inq[j] = 1
                        queue.append(j)

        if focus is None:
            for t in self.by_weight:
                if not sel[t]:
                    inq[t] = 1
                    queue.append(t)
        else:
            for k in focus:
                push_nodes(k)

        while queue:
            t = queue.popleft()
            inq[t] = 0
            if sel[t] or W[t] <= 0:
                continue
            ej = {oe[E[t]], ol[L[t]], od[D[t]]}
            ej.discard(-1)
            gain = W[t] - sum(W[c] for c in ej)
            refill: list[int] = []
            if ej:
                used_e, used_l, used_d = {E[t]}, {L[t]}, {D[t]}
                cands: set[int] = set()
                for c in ej:
                    if E[c] != E[t]:
                        cands.update(inc_e.get(E[c], ()))
                    if L[c] != L[t]:
                        cands.update(inc_l.get(L[c], ()))
                    if D[c] != D[t]:
                        cands.update(inc_d.get(D[c], ()))
                cands.discard(t)
                cands -= ej
                for k in sorted(cands, key=rank.__getitem__):
                    if sel[k]:
                        continue
                    e, l, d = E[k], L[k], D[k]
                    if e in used_e or l in used_l or d in used_d:
                        continue
                    if (oe[e] != -1 and oe[e] not in ej) or (ol[l] != -1 and ol[l] not in ej) or (
                        od[d] != -1 and od[d] not in ej
                    ):
                        continue
                    used_e.add(e)
                    used_l.add(l)
                    used_d.add(d)
                    refill.append(k)
                    gain += W[k]
            if gain > EPS:
                for c in ej:
                    oe[E[c]] = ol[L[c]] = od[D[c]] = -1
                    sel[c] = False
                for k in [t, *refill]:
                    oe[E[k]] = ol[L[k]] = od[D[k]] = k
                    sel[k] = True
                for k in (*ej, t, *refill):
                    push_nodes(k)
        return [k for k in range(self.n) if sel[k]]

    # ------------------------------------------------- exact MIP neighbourhoods
    def _incident(self, v: np.ndarray) -> np.ndarray:
        """All positive-weight transfers incident to the nodes ``v`` (with repeats)."""
        starts = self.inc_ptr[v]
        lens = self.inc_ptr[v + 1] - starts
        total = int(lens.sum())
        if total == 0:
            return np.empty(0, dtype=np.int64)
        offs = np.repeat(starts - np.cumsum(lens) + lens, lens) + np.arange(total)
        return self.inc_idx[offs]

    def _cluster(self, owner: np.ndarray, sel_idx: np.ndarray, k: int, rng: np.random.Generator,
                 keep: float = 1.0) -> np.ndarray:
        """``k`` selected transfers forming a connected region of the conflict graph.

        Breadth-first from a random selected transfer: its nodes -> every transfer
        touching them -> the selected transfers owning *those* transfers' nodes.
        These are exactly the transfers an alternative assignment would have to
        displace, so the freed region has room to rearrange.

        ``keep`` < 1 thins every layer to that random share: the same number of
        transfers then reaches several times further from the seed (an elongated,
        tree-like region instead of a ball), which exposes longer improving chains.
        """
        nodes = self.nodes
        removed = np.zeros(self.n, dtype=bool)
        seen = np.zeros(self.n_nodes, dtype=bool)
        k = min(k, sel_idx.size)
        count = 0
        frontier = np.empty(0, dtype=np.int64)
        while count < k:
            if frontier.size == 0:  # start (or restart, if a component is exhausted)
                rest = sel_idx[~removed[sel_idx]]
                seed = rest[rng.integers(rest.size)]
                removed[seed] = True
                count += 1
                frontier = np.array([seed])
                continue
            v = nodes[frontier].ravel()
            v = v[~seen[v]]
            seen[v] = True
            nxt = np.empty(0, dtype=np.int64)
            if v.size:
                t = np.unique(self._incident(v))
                o = owner[nodes[t]].ravel()
                o = np.unique(o[o >= 0])
                nxt = o[~removed[o]]
                if keep < 1.0 and nxt.size > 1:
                    nxt = rng.choice(nxt, max(1, int(round(keep * nxt.size))), replace=False)
            if nxt.size > k - count:
                nxt = rng.choice(nxt, k - count, replace=False)
            removed[nxt] = True
            count += nxt.size
            frontier = nxt
        return np.flatnonzero(removed)

    def _solve_region(
        self, cand: np.ndarray, warm: np.ndarray, time_limit: float, gap: float
    ) -> tuple[np.ndarray | None, bool]:
        """Max-weight packing over transfers ``cand`` (all other nodes fixed).

        Returns (boolean selection over ``cand`` or None, proven optimal).
        ``warm`` is a feasible selection used as the MIP start.
        """
        nc = cand.size
        if nc == 0:
            return np.zeros(0, dtype=bool), True
        uniq, inv = np.unique(self.nodes[cand].ravel(), return_inverse=True)
        rows = np.sort(inv.reshape(nc, 3), axis=1).ravel().astype(np.int32)
        m = uniq.size
        w = self.w_arr[cand]
        if highspy is not None:
            h = self._highs
            if h is None:
                h = self._highs = highspy.Highs()
                h.setOptionValue("output_flag", False)
                h.setOptionValue("threads", 1)
            h.setOptionValue("time_limit", float(max(time_limit, 0.05)))
            h.setOptionValue("mip_rel_gap", float(gap))
            h.setOptionValue("mip_abs_gap", 1e-6)
            lp = highspy.HighsLp()
            lp.num_col_ = nc
            lp.num_row_ = m
            lp.col_cost_ = -w
            lp.col_lower_ = np.zeros(nc)
            lp.col_upper_ = np.ones(nc)
            lp.row_lower_ = np.full(m, -highspy.kHighsInf)
            lp.row_upper_ = np.ones(m)
            lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
            lp.a_matrix_.start_ = np.arange(0, 3 * nc + 1, 3, dtype=np.int32)
            lp.a_matrix_.index_ = rows
            lp.a_matrix_.value_ = np.ones(3 * nc)
            lp.integrality_ = [highspy.HighsVarType.kInteger] * nc
            h.clearModel()
            h.passModel(lp)
            start = highspy.HighsSolution()
            start.col_value = warm.astype(float).tolist()
            h.setSolution(start)
            if h.run() == highspy.HighsStatus.kError:
                # HiGHS refuses threads=1 once another user in this process (e.g. PuLP)
                # started its global scheduler with the default: fall back to the default
                h.setOptionValue("threads", 0)
                h.setSolution(start)
                h.run()
            status = h.getModelStatus()
            optimal = status == highspy.HighsModelStatus.kOptimal
            sol = h.getSolution()
            if not sol.value_valid:
                return None, optimal
            x = np.asarray(sol.col_value) > 0.5
        else:  # pragma: no cover - fallback without highspy (no MIP start)
            from scipy.optimize import Bounds, LinearConstraint, milp
            from scipy.sparse import csc_matrix

            A = csc_matrix((np.ones(3 * nc), rows, np.arange(0, 3 * nc + 1, 3)), shape=(m, nc))
            res = milp(-w, constraints=[LinearConstraint(A, -np.inf, 1)], integrality=np.ones(nc),
                       bounds=Bounds(0, 1), options={"time_limit": float(max(time_limit, 0.05)),
                                                     "mip_rel_gap": float(gap), "disp": False})
            if res.x is None:
                return None, False
            optimal = res.status == 0
            x = res.x > 0.5
        # never trust rounding blindly: each node at most once
        if np.bincount(inv.reshape(nc, 3)[x].ravel(), minlength=m).max(initial=0) > 1:
            return None, False
        return x, optimal

    def _lns_step(
        self, sel: np.ndarray, owner: np.ndarray, rng: np.random.Generator, k: int,
        time_limit: float, gap: float, keep: float = 1.0,
    ) -> tuple[float, bool, float, bool]:
        """One destroy (connected cluster) + exact repair step, applied in place.

        Returns (objective change, sub-MIP proven optimal, solve seconds,
        whole instance was re-solved).
        """
        nodes = self.nodes
        sel_idx = np.flatnonzero(sel)
        if sel_idx.size == 0:
            rem = sel_idx
            whole = True
        else:
            rem = self._cluster(owner, sel_idx, k, rng, keep)
            whole = rem.size == sel_idx.size
        owner[nodes[rem].ravel()] = -1
        if whole:  # every node is free: the region is the whole instance
            cand = self.positive
            if self._allowed is not None:
                cand = cand[self._allowed[cand] | sel[cand]]
        else:
            cand = np.unique(self._incident(nodes[rem].ravel()))
            cand = cand[(owner[nodes[cand]] == -1).all(axis=1)]
            if self._allowed is not None:  # removed transfers are still marked selected here
                cand = cand[self._allowed[cand] | sel[cand]]
        t0 = time.perf_counter()
        x, optimal = self._solve_region(cand, sel[cand], time_limit, gap)
        dt = time.perf_counter() - t0
        old_w = float(self.w_arr[rem].sum())
        if x is not None:
            new = cand[x]
            new_w = float(self.w_arr[new].sum())
            if new_w >= old_w - EPS:
                sel[rem] = False
                sel[new] = True
                owner[nodes[new].ravel()] = np.repeat(new, 3)
                return new_w - old_w, optimal, dt, whole
        owner[nodes[rem].ravel()] = np.repeat(rem, 3)
        return 0.0, optimal, dt, whole

    def merge(self, solutions: Sequence[Sequence[int]], time_limit: float = 60.0, gap: float = 1e-6) -> list[int]:
        """Best solution using only transfers from ``solutions`` (exact MIP on their union).

        Combines improvements that different workers found in different regions
        of the same incumbent. Never returns anything worse than the best input.
        """
        sols = [list(s) for s in solutions if len(s)]
        if not sols:
            return []
        best = max(sols, key=self.objective)
        if len(sols) == 1:
            return sorted(best)
        union = np.unique(np.concatenate([np.asarray(s, dtype=np.int64) for s in sols]))
        union = union[self.w_arr[union] > 0]
        warm = np.isin(union, np.asarray(best, dtype=np.int64))
        x, _ = self._solve_region(union, warm, time_limit, gap)
        if x is None:
            return sorted(best)
        new = union[x]
        return sorted(int(k) for k in new) if self.objective(new) > self.objective(best) + EPS else sorted(best)

    # ------------------------------------------------------------------- run
    def objective(self, selected: Sequence[int]) -> float:
        return float(sum(self.W[k] for k in selected))

    def run(
        self,
        time_limit: float = 60.0,
        max_iter: int | None = None,
        alpha: float = 0.3,
        seed: int = 0,
        initial: Sequence[int] | None = None,
        elite_prob: float = 0.0,
        destroy: float = 0.15,
        on_improve: Callable[[list[int], float], None] | None = None,
        verbose: bool = False,
        mip: bool = True,
        mip_target: float = 2.0,
        mip_size: int = 500,
        mip_gap: float = 1e-4,
        stall_steps: int = 40,
        mip_thin: float = 1.0,
    ) -> GraspResult:
        """Run GRASP until ``time_limit`` seconds or ``max_iter`` iterations.

        Args:
            alpha: weight-perturbation level of the randomised greedy (0 = greedy).
            initial: optional starting solution (e.g. a previous submission).
            elite_prob: classic mode - probability that an iteration starts from
                the incumbent with a ``destroy`` share removed instead of from
                scratch (0 = classic GRASP).
            on_improve: callback ``(selected, objective)`` on every new best.
            mip: use the exact large-neighbourhood local search (needs HiGHS via
                ``highspy`` or SciPy); ``False`` = classic GRASP.
            mip_target: target seconds per sub-MIP; the region size adapts to it.
            mip_size: initial number of selected transfers freed per step.
            mip_gap: relative optimality gap for the sub-MIPs. 1e-4 beat 1e-6 and
                1e-9 on both instances (100-120 s tests): proving exact optimality
                costs more time than the occasional missed kilogram.
            stall_steps: after this many LNS steps without a strict gain the
                search escalates: gap 1e-9 and a 2.5x larger target (bigger
                regions, each solved exactly). Near a deep local optimum the
                remaining gains are smaller than the 1e-4 gap (~2 kg per region),
                so they only show up when the regions are solved exactly. Without
                gains the two phases alternate every ``stall_steps`` steps (the
                loose phase after an exact one found more than staying exact).
            mip_thin: each step keeps a random share U(mip_thin, 1) of every
                breadth-first layer (1 = round regions; smaller = longer reach).
        """
        if mip:
            return self._run_mip(time_limit, max_iter, alpha, seed, initial, on_improve, verbose,
                                 mip_target, mip_size, mip_gap, stall_steps, mip_thin)
        rng = np.random.default_rng(seed)
        t_start = time.perf_counter()
        best: list[int] = []
        best_obj = -np.inf
        history: list[tuple[float, float]] = []

        def consider(sol: list[int], it: int) -> None:
            nonlocal best, best_obj
            obj = self.objective(sol)
            if obj > best_obj + EPS:
                best, best_obj = sol, obj
                elapsed = time.perf_counter() - t_start
                history.append((elapsed, obj))
                if verbose:
                    print(f"  [seed {seed}] it {it:>5}  t={elapsed:7.1f}s  best={obj:,.3f}", flush=True)
                if on_improve:
                    on_improve(best, best_obj)

        it = 0
        if initial is not None:
            consider(self.local_search(initial), it)
        consider(self.local_search(self.construct(rng, 0.0)), it)  # greedy start
        while True:
            if max_iter is not None and it >= max_iter:
                break
            if time.perf_counter() - t_start >= time_limit:
                break
            it += 1
            if best and rng.random() < elite_prob:
                start = self.construct_from(best, rng, alpha, destroy)
                changed = set(start).symmetric_difference(best)
                consider(self.local_search(start, focus=changed), it)
            else:
                consider(self.local_search(self.construct(rng, alpha)), it)
        return GraspResult(sorted(best), float(best_obj), it, time.perf_counter() - t_start, history)

    def _run_mip(self, time_limit, max_iter, alpha, seed, initial, on_improve, verbose,
                 mip_target, mip_size, mip_gap, stall_steps=40, mip_thin=1.0) -> GraspResult:
        """GRASP construction + insert/repair, then exact LNS steps from that solution."""
        rng = np.random.default_rng(seed)
        t_start = time.perf_counter()
        history: list[tuple[float, float]] = []
        if initial is not None and len(initial):
            start = list(initial)  # an elite solution: the LNS steps cover the insert/repair moves
        else:
            start = self.local_search(self.construct(rng, alpha))
        sel = np.zeros(self.n, dtype=bool)
        sel[np.asarray(start, dtype=np.int64)] = True
        owner = np.full(self.n_nodes, -1, dtype=np.int64)
        idx = np.flatnonzero(sel)
        owner[self.nodes[idx].ravel()] = np.repeat(idx, 3)
        cur = best_obj = float(self.w_arr[sel].sum())
        history.append((time.perf_counter() - t_start, best_obj))
        k = self._mip_k or mip_size
        it = 0
        while True:
            if max_iter is not None and it >= max_iter:
                break
            left = time_limit - (time.perf_counter() - t_start)
            if left <= 0:
                break
            it += 1
            # cycle loose -> exact -> loose ... while there is no gain; a gain resets to loose
            stalled = (self._stall // max(1, stall_steps)) % 2 == 1
            target = mip_target * 2.5 if stalled else mip_target
            gap = min(mip_gap, 1e-9) if stalled else mip_gap
            keep = rng.uniform(mip_thin, 1.0) if mip_thin < 1.0 else 1.0
            delta, optimal, dt, whole = self._lns_step(sel, owner, rng, k, min(3.0 * target, left), gap, keep)
            cur += delta
            self._stall = 0 if delta > EPS else self._stall + 1
            if cur > best_obj + EPS:
                best_obj = cur
                elapsed = time.perf_counter() - t_start
                history.append((elapsed, best_obj))
                if verbose:
                    print(f"  [seed {seed}] it {it:>5}  t={elapsed:7.1f}s  best={best_obj:,.3f}  K={k}", flush=True)
                if on_improve:
                    on_improve(np.flatnonzero(sel).tolist(), best_obj)
            if whole and optimal:
                break  # the whole instance was solved to optimality
            # adapt the region size: the largest that still solves in ~mip_target
            if not optimal:
                k = max(20, int(k * 0.8))
            elif dt < 0.5 * target:
                k = int(k * 1.15) + 1
            elif dt > 1.5 * target:
                k = max(20, int(k * 0.9))
            k = min(k, max(20, int(sel.sum())))
        self._mip_k = k
        best = np.flatnonzero(sel).tolist()
        return GraspResult(best, self.objective(best), it, time.perf_counter() - t_start, history, mip_k=k)


def grasp_3dm(transfers: Sequence[Transfer], **kwargs) -> GraspResult:
    """Convenience wrapper: ``Grasp(transfers).run(**kwargs)``."""
    return Grasp(transfers).run(**kwargs)
