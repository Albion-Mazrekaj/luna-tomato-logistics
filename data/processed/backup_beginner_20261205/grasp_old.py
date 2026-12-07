"""GRASP for weighted 3-dimensional matching.

Greedy Randomized Adaptive Search Procedure (Feo & Resende, 1995):

    repeat until the time budget is spent:
        1. Construction  - randomised greedy: transfers are taken in order of a
                           perturbed weight  w_i * U(1 - alpha, 1)  and added when
                           their e, l and d are all still free (restricted
                           candidate list via weight perturbation).
        2. Local search  - "insert + repair" move until a local optimum: insert an
                           unselected transfer, eject the (<= 3) selected ones it
                           conflicts with, greedily refill the freed nodes; keep
                           if the net gain is > 0. Covers k-out/1-in and
                           1-out/2-in swaps. Worklist-driven: only transfers next
                           to a change are re-examined.
        3. Keep the best solution found. With ``elite_prob`` > 0 most iterations
           restart from the incumbent with a random share removed (elite-guided
           construction) and only search around the changes.

Pure Python/NumPy, no solver needed. ``alpha`` controls randomness
(0 = pure greedy). Each iteration is independent, so runs parallelise trivially
across processes with different seeds (see ``main_beginner.py --workers``).
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from src.utils.io import Transfer

EPS = 1e-9


@dataclass
class GraspResult:
    selected: list[int]
    objective: float
    iterations: int
    seconds: float
    history: list[tuple[float, float]] = field(default_factory=list)  # (time, best objective)


class Grasp:
    """GRASP solver bound to one instance."""

    def __init__(self, transfers: Sequence[Transfer]) -> None:
        self.n = len(transfers)
        self.E = [t.e for t in transfers]
        self.L = [t.l for t in transfers]
        self.D = [t.d for t in transfers]
        self.W = [float(t.weight) for t in transfers]
        self.w_arr = np.asarray(self.W)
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
    ) -> GraspResult:
        """Run GRASP until ``time_limit`` seconds or ``max_iter`` iterations.

        Args:
            alpha: weight-perturbation level of the randomised greedy (0 = greedy).
            initial: optional starting solution (e.g. a previous submission).
            elite_prob: probability that an iteration starts from the incumbent
                with a ``destroy`` share removed instead of from scratch
                (0 = classic GRASP).
            on_improve: callback ``(selected, objective)`` on every new best.
        """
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


def grasp_3dm(transfers: Sequence[Transfer], **kwargs) -> GraspResult:
    """Convenience wrapper: ``Grasp(transfers).run(**kwargs)``."""
    return Grasp(transfers).run(**kwargs)
