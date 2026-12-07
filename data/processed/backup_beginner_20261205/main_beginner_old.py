"""Beginner track: weighted 3D matching -> submission JSON.

Default method is GRASP (randomised greedy + local search). The best solution
is written to ``--out`` after every round, so the run can be stopped at any time
(Ctrl+C) and the file still holds the best result so far.

Examples:
    python main_beginner.py --input data/raw/matching-i.txt  --problem matching-i  --time-limit 1800 --workers 8
    python main_beginner.py --input data/raw/matching-ii.txt --problem matching-ii --time-limit 3600 --workers 8
    python main_beginner.py --input data/raw/matching-i.txt --resume   # continue from the existing --out file
    python main_beginner.py --synthetic                               # demo on generated data
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from src.evaluation.validator import check_matching
from src.solvers.beginner_solver import greedy_3dm, selection_vector, solve_3dm
from src.solvers.grasp import Grasp
from src.utils.io import Transfer, load_beginner_transfers, make_submission
from src.utils.synthetic import write_beginner_instance

_GRASP: Grasp | None = None  # per-process instance (built once by the pool initializer)


def _init_worker(path: str) -> None:
    global _GRASP
    _GRASP = Grasp(load_beginner_transfers(path))


def _grasp_round(job: tuple) -> tuple[list[int], float, int]:
    seconds, seed, initial, alpha, elite_prob, destroy = job
    assert _GRASP is not None
    r = _GRASP.run(time_limit=seconds, alpha=alpha, seed=seed, initial=initial,
                   elite_prob=elite_prob, destroy=destroy)
    return r.selected, r.objective, r.iterations


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, help="Transfers file (e l d weight)")
    p.add_argument("--problem", default=None, help="Problem id in the JSON (default: input file stem)")
    p.add_argument("--out", type=Path, default=None,
                   help="Submission path (default: data/processed/submission_<problem>.json)")
    p.add_argument("--method", choices=["grasp", "ilp", "greedy"], default="grasp")
    p.add_argument("--time-limit", type=float, default=300.0, help="Total seconds (default 300)")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                   help="Parallel GRASP processes (default: CPU cores - 1)")
    p.add_argument("--round", type=float, default=60.0, help="Seconds per GRASP round between checkpoints")
    p.add_argument("--alpha", type=float, default=0.2, help="GRASP randomisation (0 = greedy)")
    p.add_argument("--elite-prob", type=float, default=0.8, help="Share of iterations restarting from the best")
    p.add_argument("--destroy", type=float, default=0.15, help="Share of the best removed on elite restarts")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="Warm start from the existing --out file")
    p.add_argument("--solver", default=None, help="PuLP solver for --method ilp")
    p.add_argument("--synthetic", action="store_true", help="Generate and solve a demo instance")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def write_out(path: Path, n: int, selected: list[int], problem: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(make_submission(selection_vector(n, selected), problem)), encoding="utf-8")
    tmp.replace(path)


def load_previous(path: Path, n: int) -> list[int] | None:
    if not path.exists():
        return None
    dv = json.loads(path.read_text(encoding="utf-8"))[0]["decisionVector"]
    if len(dv) != n:
        print(f"Ignoring {path}: length {len(dv)} != {n}")
        return None
    return [k for k, v in enumerate(dv) if v]


def run_grasp(args: argparse.Namespace, path: Path, transfers: list[Transfer],
              problem: str, out: Path, initial: list[int] | None) -> tuple[list[int], float]:
    n = len(transfers)
    weight = lambda sel: sum(transfers[k].weight for k in sel)
    best = initial or []
    best_obj = weight(best)
    t_end = time.perf_counter() + args.time_limit
    rnd = 0
    print(f"GRASP: {args.workers} worker(s), {args.time_limit:.0f}s total, rounds of {args.round:.0f}s")
    try:
        with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(str(path),)) as ex:
            while (left := t_end - time.perf_counter()) > 1.0:
                secs = min(args.round, left)
                jobs = [(secs, args.seed + 1000 * rnd + w, best or None, args.alpha, args.elite_prob, args.destroy)
                        for w in range(args.workers)]
                results = list(ex.map(_grasp_round, jobs))
                rnd += 1
                sel, obj, _ = max(results, key=lambda r: r[1])
                iters = sum(r[2] for r in results)
                if obj > best_obj + 1e-9 and check_matching([transfers[k] for k in sel]):
                    best, best_obj = sel, obj
                    write_out(out, n, best, problem)
                    tag = "new best, saved"
                else:
                    tag = "no improvement"
                print(f"  round {rnd:>3}: {best_obj:,.3f}  ({len(best)} transfers, {iters} iterations)  {tag}",
                      flush=True)
    except KeyboardInterrupt:
        print("Interrupted - keeping the best solution saved so far.")
    return best, best_obj


def main() -> None:
    args = parse_args()
    path = args.input
    if args.synthetic:
        path = write_beginner_instance("data/processed/synthetic_beginner.txt",
                                       n_e=150, n_l=150, n_d=150, n_transfers=5000, seed=1)
        print(f"Synthetic instance written to {path}")
    if path is None:
        raise SystemExit("Provide --input or --synthetic")
    problem = args.problem or path.stem
    out = args.out or Path(f"data/processed/submission_{problem}.json")

    transfers = load_beginner_transfers(path)
    n = len(transfers)
    greedy = greedy_3dm(transfers)
    print(f"Loaded {n} transfers from {path}")
    print(f"Greedy baseline: {greedy.objective:,.3f}  ({len(greedy.selected)} transfers)")

    initial = load_previous(out, n) if args.resume else None
    if initial is not None:
        print(f"Resuming from {out}: {sum(transfers[k].weight for k in initial):,.3f}")

    if args.method == "grasp":
        best, obj = run_grasp(args, path, transfers, problem, out, initial)
    elif args.method == "ilp":
        res = solve_3dm(transfers, solver_name=args.solver, time_limit=args.time_limit, msg=args.verbose)
        best, obj = res.selected, res.objective
        gap = f", gap {100 * res.gap:.3f}%" if res.gap is not None else ""
        print(f"ILP ({res.solver}): {obj:,.3f}  ({res.status}, {res.seconds:.1f}s{gap})")
    else:
        best, obj = greedy.selected, greedy.objective

    if not check_matching([transfers[k] for k in best]):
        raise SystemExit("BUG: final selection violates the matching constraint - not written")
    previous = load_previous(out, n)
    if previous is not None and sum(transfers[k].weight for k in previous) > obj + 1e-9:
        print(f"Existing {out} is better - left unchanged.")
    else:
        write_out(out, n, best, problem)
    print(f"Final: {obj:,.3f} ({len(best)} transfers, +{100 * (obj / greedy.objective - 1):.2f}% vs greedy)")
    print(f"Submission: {out}  (problem id '{problem}')")


if __name__ == "__main__":
    main()
