"""Beginner track: weighted 3D matching -> submission JSON.

Default method is GRASP with an exact local search (``src/solvers/grasp.py``):
randomised greedy construction + insert/repair moves, then exact
large-neighbourhood steps (a connected region of the incumbent is freed and
re-solved to optimality with HiGHS). Workers run in parallel from the same
incumbent with different seeds; after every round their solutions are merged
exactly (MIP over the union), so improvements found in different regions add up.
The best solution is written to ``--out`` after every round, so the run can be
stopped at any time (Ctrl+C) and the file still holds the best result so far.

Examples:
    python main_beginner.py --input data/raw/matching-i.txt  --problem matching-i  --time-limit 1800 --workers 8
    python main_beginner.py --input data/raw/matching-ii.txt --problem matching-ii --time-limit 3600 --workers 8
    python main_beginner.py --input data/raw/matching-i.txt --resume   # continue from the existing --out file
    python main_beginner.py --input data/raw/matching-i.txt --no-mip   # classic GRASP (no MIP solver needed)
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


def _grasp_round(job: dict) -> tuple[list[int], float, int, int | None]:
    assert _GRASP is not None
    r = _GRASP.run(**job)
    return r.selected, r.objective, r.iterations, r.mip_k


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
    p.add_argument("--no-mip", action="store_true",
                   help="Classic GRASP: no exact large-neighbourhood search, no merging")
    p.add_argument("--mip-target", type=float, default=2.0,
                   help="Target seconds per sub-MIP; the freed region grows/shrinks to match (default 2)")
    p.add_argument("--mip-size", type=int, default=500, help="Initial number of transfers freed per MIP step")
    p.add_argument("--mip-gap", type=float, default=1e-4, help="Relative MIP gap of the sub-problems")
    p.add_argument("--stall-steps", type=int, default=40,
                   help="MIP steps without gain before a worker switches to exact (gap 1e-9), 2.5x larger regions")
    p.add_argument("--patience", type=int, default=0,
                   help="Stop after this many rounds in a row without a new best (0 = run the full time)")
    p.add_argument("--merge-time", type=float, default=30.0,
                   help="Seconds for the exact merge of the workers' solutions after each round")
    p.add_argument("--elite-prob", type=float, default=0.8,
                   help="(--no-mip) share of iterations restarting from the best")
    p.add_argument("--destroy", type=float, default=0.15,
                   help="(--no-mip) share of the best removed on elite restarts")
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
    use_mip = not args.no_mip
    master = Grasp(transfers) if use_mip and args.workers > 1 else None  # for the exact merge
    t_end = time.perf_counter() + args.time_limit
    rnd = 0
    since_best = 0
    mode = "exact LNS + merge" if use_mip else "classic"
    print(f"GRASP ({mode}): {args.workers} worker(s), {args.time_limit:.0f}s total, rounds of {args.round:.0f}s")
    try:
        with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(str(path),)) as ex:
            while (left := t_end - time.perf_counter()) > 1.0:
                secs = min(args.round, left)
                jobs = [dict(time_limit=secs, seed=args.seed + 1000 * rnd + w, initial=best or None,
                             alpha=args.alpha, elite_prob=args.elite_prob, destroy=args.destroy,
                             mip=use_mip, mip_target=args.mip_target, mip_size=args.mip_size,
                             mip_gap=args.mip_gap, stall_steps=args.stall_steps)
                        for w in range(args.workers)]
                results = list(ex.map(_grasp_round, jobs))
                rnd += 1
                sel, obj, _, _ = max(results, key=lambda r: r[1])
                iters = sum(r[2] for r in results)
                note = ""
                if master is not None:
                    tm = time.perf_counter()
                    merged = master.merge([r[0] for r in results], time_limit=args.merge_time)
                    mobj = weight(merged)
                    if mobj > obj + 1e-9:
                        note = f", merge +{mobj - obj:.3f} ({time.perf_counter() - tm:.0f}s)"
                        sel, obj = merged, mobj
                    ks = [r[3] for r in results if r[3] is not None]
                    if ks:
                        note += f", K {min(ks)}-{max(ks)}"
                if obj > best_obj + 1e-9 and check_matching([transfers[k] for k in sel]):
                    best, best_obj = sel, obj
                    write_out(out, n, best, problem)
                    tag = "new best, saved"
                    since_best = 0
                else:
                    since_best += 1
                    tag = f"no improvement ({since_best} in a row)"
                print(f"  round {rnd:>3}: {best_obj:,.3f}  ({len(best)} transfers, {iters} iterations{note})  {tag}",
                      flush=True)
                if args.patience and since_best >= args.patience:
                    print(f"Plateau: {since_best} rounds in a row without a new best - stopping.")
                    break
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
