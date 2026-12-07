"""Advanced track: backward-shooting BCP transfers + network matching -> submission JSON.

Pipeline:
    1. Load Earth/Moon orbits (SMA in metres -> non-dim) and LTL rates.
    2. Pick candidate (e, l) pairs: ``--per-earth`` Moon orbits per Earth orbit,
       cheapest orbit classes first, balanced so every Moon orbit gets candidates.
    3. Optimise each pair with ``BackwardShootingUDP`` (SADE + Subplex). The best
       solution of each (Earth class, Moon class) is used as a warm start.
    4. Every optimised trajectory is cached in ``--cache`` (resume-safe; Ctrl+C keeps it).
    5. Expand trajectories over destinations d, solve the <=400 3DM, re-validate,
       write the submission.

Examples:
    python main_advanced.py --per-earth 3 --workers 8                 # full run (hours)
    python main_advanced.py --earth-ids 280-299 --per-earth 2         # GTO orbits only
    python main_advanced.py --match-only                              # rebuild submission from cache
    python main_advanced.py --earth-ids 230,260-299 --retry-above 1300  # re-optimise weak transfers
    python main_advanced.py --earth-ids 230,260-299 --per-earth 3 --retry-failed  # retry failed pairs
    python main_advanced.py --only-unmatched --per-earth 4            # fill Earth orbits with no transfer

Transfers use 3 impulses by default (``--impulses 3``: backward shot + mid-course
burn), which also connects near-equatorial and out-of-plane pairs; ``--impulses 2``
is the original 2-burn model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from config.constants import L_STAR, nd_to_days
from src.evaluation.mass_calculator import landed_mass
from src.evaluation.validator import evaluate_chunk, evaluate_decision_vector
from src.solvers.assignment_matching import Variant, alternating_match
from src.solvers.backward_shooting import BackwardShootingUDP, MidcourseShootingUDP, optimise_shot
from src.solvers.network_matching import expand_destinations, select_network, summarise
from src.solvers.trajectory_opt import TransferSolution
from src.utils.io import build_decision_vector, load_ltl, load_orbits, write_submission

R_EARTH_KM, R_MOON_KM = 6378.137, 1737.4


def earth_class(aei: tuple[float, float, float]) -> str:
    a, e, _ = aei
    ra_km = a * (1 + e) * L_STAR / 1e3
    if ra_km > 30000:
        return "GEO" if e < 0.2 else "GTO"
    return "LEO"


def moon_class(aei: tuple[float, float, float]) -> str:
    a, e, _ = aei
    if e > 0.3:
        return "ELL"
    return "LLO" if (a * L_STAR / 1e3 - R_MOON_KM) < 600 else "HLO"


# rough ordering of how valuable each class is (lower = try first)
EARTH_RANK = {"GTO": 0, "GEO": 1, "LEO": 2}
MOON_RANK = {"ELL": 0, "LLO": 1, "HLO": 2}


def parse_ids(spec: str | None, universe: list[int]) -> list[int]:
    if not spec:
        return universe
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = map(int, part.split("-"))
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(part))
    return [i for i in out if i in set(universe)]


def candidate_pairs(earth: dict, moon: dict, earth_ids: list[int], per_earth: int, seed: int) -> list[tuple[int, int]]:
    """Balanced candidate list: each Earth orbit gets ``per_earth`` Moon orbits,
    cheapest Moon classes preferred, least-used Moon orbits first."""
    rng = np.random.default_rng(seed)
    use = defaultdict(int)
    moon_ids = list(moon)
    rng.shuffle(moon_ids)
    pairs = []
    for e in sorted(earth_ids, key=lambda k: EARTH_RANK[earth_class(earth[k])]):
        ranked = sorted(moon_ids, key=lambda l: (use[l], MOON_RANK[moon_class(moon[l])]))
        for l in ranked[:per_earth]:
            pairs.append((e, l))
            use[l] += 1
    return pairs


# ---------------------------------------------------------------- cache
def load_cache(path: Path) -> dict[tuple[int, int], dict]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {tuple(map(int, k.split(","))): v for k, v in raw.items()}


def save_cache(path: Path, cache: dict[tuple[int, int], dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({f"{e},{l}": v for (e, l), v in cache.items()}), encoding="utf-8")
    tmp.replace(path)


def load_pool(cache: dict[tuple[int, int], dict], extra: list[Path], earth: dict, moon: dict,
              allow_fragile: bool = False) -> dict[tuple, tuple[np.ndarray, float]]:
    """All usable trajectories: ``{(e, l, tag): (chunk, dv)}``.

    ``extra`` caches (e.g. ``trajectories_le.json`` from ``main_lowenergy.py``) map
    ``"e,l"`` to one record or a list of variants ``{"chunk", "dv", "tof_days",
    "robust"}``. Variants flagged ``robust: false`` (they fail a 1e-13 re-check) are
    skipped unless ``allow_fragile``. Per (e, l), variants dominated in (DV, ToF)
    are dropped - for any destination they deliver no more than a dominating one.
    """
    recs: dict[tuple[int, int], list[tuple[str, np.ndarray, float, float]]] = defaultdict(list)
    for (e, l), v in cache.items():
        if e in earth and l in moon:
            c = np.asarray(v["chunk"], float)
            recs[(e, l)].append(("base", c, float(v["dv"]), float(c[19] + c[20])))
    for p in extra:
        if not p.exists():
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))
        for k, v in raw.items():
            e, l = (int(s) for s in k.split("#")[0].split(",")[:2])  # "e,l" or "e,l#variant"
            if e not in earth or l not in moon:
                continue
            for j, r in enumerate(v if isinstance(v, list) else [v]):
                if r.get("robust") is False and not allow_fragile:
                    continue
                c = np.asarray(r["chunk"], float)
                c[0], c[1] = e, l
                recs[(e, l)].append((f"{p.stem}:{k}:{j}", c, float(r["dv"]), float(c[19] + c[20])))
    pool: dict[tuple, tuple[np.ndarray, float]] = {}
    for (e, l), lst in recs.items():
        lst.sort(key=lambda t: (t[2], t[3]))
        best_tof = np.inf
        for tag, c, dv, tof in lst:  # Pareto front: keep only if faster than every cheaper variant
            if tof < best_tof - 1e-9:
                pool[(e, l, tag)] = (c, dv)
                best_tof = tof
    return pool


def failed_path(cache: Path) -> Path:
    return cache.with_name(cache.stem + "_failed.json")


def load_failed(cache: Path) -> set[tuple[int, int]]:
    p = failed_path(cache)
    if not p.exists():
        return set()
    return {tuple(map(int, k.split(","))) for k in json.loads(p.read_text(encoding="utf-8"))}


def save_failed(cache: Path, failed: set[tuple[int, int]]) -> None:
    p = failed_path(cache)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(sorted(f"{e},{l}" for e, l in failed)), encoding="utf-8")


def meta_path(out: Path) -> Path:
    return out.with_name(out.stem + ".score.json")


def existing_score(out: Path, earth, moon, ltl, mode) -> float | None:
    """Validated score of the submission already on disk (cached in a small .score.json)."""
    if not out.exists():
        return None
    mp = meta_path(out)
    if mp.exists() and mp.stat().st_mtime >= out.stat().st_mtime:
        try:
            return float(json.loads(mp.read_text(encoding="utf-8"))["total_mass"])
        except (ValueError, KeyError):
            pass
    try:
        x = np.asarray(json.loads(out.read_text(encoding="utf-8"))[0]["decisionVector"], float)
        ev = evaluate_decision_vector(x, earth, moon, ltl, mode=mode)
    except Exception:  # unreadable / old format: treat as absent
        return None
    return ev.total_mass if ev.feasible else None


def keep_awake() -> None:
    """Ask Windows not to sleep while this process runs (no effect elsewhere).

    Does not stop sleep on lid close or Windows Update restarts."""
    if sys.platform == "win32":
        try:
            import ctypes

            ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
            print("Keep-awake: Windows idle sleep disabled while this run is active.")
        except Exception:  # pragma: no cover
            pass


def match_cache(cache: dict, earth: dict, moon: dict, ltl: dict, mode: str, top_d: int):
    """Current best matching of all cached trajectories -> (candidates, result)."""
    sols = [TransferSolution(e, l, -1, np.asarray(v["chunk"]), 0.0, v["dv"], np.empty(0))
            for (e, l), v in cache.items() if e in earth and l in moon]
    candidates = expand_destinations(sols, ltl, mode, top_d=top_d)
    if not candidates:
        return candidates, None
    _, res = select_network(candidates)
    return candidates, res


def unmatched_pairs(earth_ids: list[int], moon: dict, cache: dict, failed: set, matched_e: set[int],
                    used_l: set[int], per_earth: int, seed: int) -> list[tuple[int, int]]:
    """New (e, l) pairs for Earth orbits missing from the current matching.

    Moon orbits not used by the current matching come first (a free l can be added
    without displacing anything), then cheaper Moon classes; pairs already tried
    (cached or failed) are skipped, so every run explores new options."""
    rng = np.random.default_rng(seed)
    moon_ids = list(moon)
    rng.shuffle(moon_ids)
    picked: dict[int, int] = defaultdict(int)  # spread Earth orbits over different Moon orbits
    out = []
    for e in earth_ids:
        if e in matched_e:
            continue
        ranked = sorted((l for l in moon_ids if (e, l) not in cache and (e, l) not in failed),
                        key=lambda l: (l in used_l, picked[l], MOON_RANK[moon_class(moon[l])]))
        for l in ranked[:per_earth]:
            out.append((e, l))
            picked[l] += 1
    return out


# ---------------------------------------------------------------- worker
def _optimise(job: tuple) -> tuple[int, int, dict | None, float]:
    e, l, e_aei, l_aei, x0, cfg, seed, full = job
    t = time.perf_counter()
    cls = MidcourseShootingUDP if cfg["impulses"] == 3 else BackwardShootingUDP
    udp = cls(e, l, e_aei, l_aei, tof_max_days=cfg["tof_max"], mode=cfg["time_mode"])

    def validate(chunk: np.ndarray) -> bool:  # full forward check with the official tolerances
        return evaluate_chunk(0, chunk, {e: e_aei}, {l: l_aei}, {(l, -1): 1.0}, mode=cfg["time_mode"]).feasible

    lb, ub = udp.get_bounds()
    if x0 is not None:
        x0 = list(x0)[: len(lb)]
        while len(x0) < len(lb):  # 2-burn warm start for a 3-burn problem: add mid-range tau
            x0.append(0.5 * (lb[len(x0)] + ub[len(x0)]))
    warm = x0 is not None and not full
    res, x = optimise_shot(udp, pop_size=cfg["pop_warm" if warm else "pop"],
                           generations=cfg["gen_warm" if warm else "gen"], seed=seed,
                           x0=None if x0 is None else np.asarray(x0), local_evals=cfg["local_evals"],
                           backend=cfg["backend"], validate=validate)
    if res.chunk is None:
        return e, l, None, time.perf_counter() - t
    return e, l, {"x": list(map(float, x)), "chunk": list(map(float, res.chunk)),
                  "dv": res.dv_mps, "tof_days": res.tof_days, "impulses": cfg["impulses"]}, \
        time.perf_counter() - t


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--earth", type=Path, default=Path("data/raw/Earth_orbits.txt"))
    p.add_argument("--moon", type=Path, default=Path("data/raw/Moon_orbits.txt"))
    p.add_argument("--ltl", type=Path, default=Path("data/raw/LTL.txt"))
    p.add_argument("--problem", default="advanced")
    p.add_argument("--out", type=Path, default=Path("data/processed/submission_advanced.json"))
    p.add_argument("--cache", type=Path, default=Path("data/processed/trajectories.json"))
    p.add_argument("--earth-ids", default=None, help="e.g. '280-299,230' (default: all)")
    p.add_argument("--per-earth", type=int, default=2, help="Moon orbits tried per Earth orbit")
    p.add_argument("--max-pairs", type=int, default=None, help="Stop after this many new pairs")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--pop", type=int, default=40)
    p.add_argument("--gen", type=int, default=120)
    p.add_argument("--pop-warm", type=int, default=20)
    p.add_argument("--gen-warm", type=int, default=40)
    p.add_argument("--local-evals", type=int, default=600)
    p.add_argument("--tof-max", type=float, default=8.0, help="Max transfer time [days]")
    p.add_argument("--time-mode", choices=["duration", "arrival"], default="duration")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--backend", choices=["auto", "pygmo", "scipy"], default="auto",
                   help="Optimiser: pygmo if installed, else scipy (no pygmo needed)")
    p.add_argument("--impulses", type=int, choices=[2, 3], default=3,
                   help="3 = backward shot + mid-course burn (default), 2 = original 2-burn model")
    p.add_argument("--retry-above", type=float, default=None, metavar="DV",
                   help="Re-optimise cached transfers with DV above this [m/s]; keeps the better result")
    p.add_argument("--retry-failed", action="store_true",
                   help="Also retry pairs that failed in earlier runs (skipped by default)")
    p.add_argument("--match-only", action="store_true", help="Skip optimisation; match cached trajectories")
    p.add_argument("--only-unmatched", action="store_true",
                   help="New pairs only for Earth orbits missing from the current best matching "
                        "(free Moon orbits first); combine with --per-earth N")
    p.add_argument("--top-d", type=int, default=60,
                   help="Destinations kept per Moon orbit (highest capacity) for the final matching")
    p.add_argument("--pairs", type=Path, default=None,
                   help="JSON list of 'e,l' pairs to optimise as new pairs (replaces the automatic choice)")
    p.add_argument("--force", action="store_true",
                   help="Write the submission even if the existing file scores higher")
    p.add_argument("--extra-cache", type=Path, nargs="*",
                   default=[Path("data/processed/trajectories_le.json"), Path("data/processed/trajectories_gtogeo.json")],
                   help="Additional trajectory caches merged into the matching (missing files are ignored)")
    p.add_argument("--allow-fragile", action="store_true",
                   help="Also use extra-cache variants that failed the 1e-13 robustness re-check")
    p.add_argument("--matcher", choices=["assign", "milp"], default="assign",
                   help="assign: alternating exact assignments over all destinations (default); "
                        "milp: 3DM MILP over the --top-d best destinations per Moon orbit")
    p.add_argument("--match-seconds", type=float, default=120.0, help="Time budget of the assign matcher")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.match_only:
        keep_awake()
    earth, moon, ltl = load_orbits(args.earth), load_orbits(args.moon), load_ltl(args.ltl)
    print(f"Earth orbits: {len(earth)} | Moon orbits: {len(moon)} | LTL pairs: {len(ltl)}")
    cache = load_cache(args.cache)
    print(f"Cached trajectories: {len(cache)}")
    cfg = {"pop": args.pop, "gen": args.gen, "pop_warm": args.pop_warm, "gen_warm": args.gen_warm,
           "local_evals": args.local_evals, "tof_max": args.tof_max, "time_mode": args.time_mode,
           "backend": args.backend, "impulses": args.impulses}
    failed = load_failed(args.cache)
    if failed:
        note = "" if args.retry_failed else " (skipped; --retry-failed to retry)"
        print(f"Previously failed pairs: {len(failed)}{note}")

    if not args.match_only:
        earth_ids = parse_ids(args.earth_ids, list(earth))
        if args.only_unmatched:
            cands0, res0 = match_cache(cache, earth, moon, ltl, args.time_mode, args.top_d)
            sel = [cands0[k].transfer for k in res0.selected] if res0 else []
            matched_e, used_l = {t.e for t in sel}, {t.l for t in sel}
            todo = unmatched_pairs(earth_ids, moon, cache, failed, matched_e, used_l, args.per_earth,
                                   args.seed)
            n_un = len([e for e in earth_ids if e not in matched_e])
            print(f"Unmatched Earth orbits: {n_un} (current matching: {len(sel)} transfers, "
                  f"{res0.objective if res0 else 0:,.1f} kg)")
        else:
            todo = [p for p in candidate_pairs(earth, moon, earth_ids, args.per_earth, args.seed)
                    if p not in cache and (args.retry_failed or p not in failed)]
        if args.pairs:
            todo = [tuple(map(int, k.split(","))) for k in json.loads(args.pairs.read_text(encoding="utf-8"))]
            todo = [p for p in todo if p not in cache]
        retry: list[tuple[int, int]] = []
        if args.retry_above is not None:
            ids = set(earth_ids)
            retry = sorted((k for k, v in cache.items() if k[0] in ids and v["dv"] > args.retry_above),
                           key=lambda k: -cache[k]["dv"])
        if args.max_pairs:
            todo = todo[: args.max_pairs]
        print(f"Pairs to optimise: {len(todo)} new + {len(retry)} retries  "
              f"(workers={args.workers}, impulses={args.impulses})")

        # warm starts: best cached x per (Earth class, Moon class)
        def best_x(ec: str, mc: str):
            best = [v for (e, l), v in cache.items() if earth_class(earth[e]) == ec and moon_class(moon[l]) == mc]
            return min(best, key=lambda v: v["dv"])["x"] if best else None

        # cold-solve one representative per class combination first (sequentially seeds the warm starts)
        reps, rest, seen = [], [], set()
        for e, l in todo:
            key = (earth_class(earth[e]), moon_class(moon[l]))
            (rest if key in seen or best_x(*key) is not None else reps).append((e, l))
            seen.add(key)
        done, total = 0, len(todo) + len(retry)
        t_start = time.perf_counter()
        try:
            with ProcessPoolExecutor(args.workers) as ex:
                for batch, is_retry in ((reps, False), (rest, False), (retry, True)):
                    jobs = []
                    for k, (e, l) in enumerate(batch):
                        if is_retry:  # own previous solution as warm start, full budget, new seed
                            x0, seed = cache[(e, l)]["x"], args.seed + 104729 + 7919 * k
                        else:
                            x0, seed = best_x(earth_class(earth[e]), moon_class(moon[l])), args.seed + 7919 * k
                        jobs.append((e, l, earth[e], moon[l], x0, cfg, seed, is_retry))
                    futs = [ex.submit(_optimise, j) for j in jobs]
                    for f in as_completed(futs):
                        e, l, rec, secs = f.result()
                        done += 1
                        old = cache.get((e, l))
                        if rec and (old is None or rec["dv"] < old["dv"]):
                            tag = f"DV {rec['dv']:7.1f} m/s  ToF {rec['tof_days']:4.1f} d"
                            if old is not None:
                                tag += f"  (was {old['dv']:.1f}, improved)"
                            cache[(e, l)] = rec
                            failed.discard((e, l))
                            save_cache(args.cache, cache)
                            save_failed(args.cache, failed)
                        elif old is not None:
                            tag = f"kept {old['dv']:7.1f} m/s (retry gave " + (f"{rec['dv']:.1f})" if rec else "none)")
                        else:
                            tag = "infeasible"
                            failed.add((e, l))
                            save_failed(args.cache, failed)
                        print(f"  [{done:>4}/{total}] e={e:>3} ({earth_class(earth[e])}) -> l={l:>3} "
                              f"({moon_class(moon[l])}): {tag}  [{secs:.0f}s]", flush=True)
        except KeyboardInterrupt:
            print("Interrupted - cache kept; rerun to continue or use --match-only.")
        print(f"Optimisation time: {time.perf_counter() - t_start:.0f}s")

    pool = load_pool(cache, args.extra_cache or [], earth, moon, args.allow_fragile)
    n_extra = sum(1 for k in pool if k[2] != "base")
    print(f"Trajectory pool: {len(pool)} variants over {len({k[:2] for k in pool})} (e, l) pairs "
          f"({n_extra} from extra caches)")
    C = np.zeros((400, 400))
    for (l, d), c in ltl.items():
        if l < 400 and d < 400:
            C[l, d] = c
    init_d = None
    prev_x = None
    if args.out.exists():  # warm start the destination map from the current submission
        try:
            prev_x = np.asarray(json.loads(args.out.read_text(encoding="utf-8"))[0]["decisionVector"], float)
            init_d = {int(c[1]): int(c[2]) for c in prev_x.reshape(400, 21) if int(c[0]) != -1}
        except Exception:
            init_d = None
    for attempt in range(4):
        keys = list(pool)
        if args.matcher == "assign":
            vs = [Variant(k[0], k[1], float(landed_mass(pool[k][1])), float(nd_to_days(pool[k][0][19] + pool[k][0][20])),
                          k) for k in keys]
            ares = alternating_match(vs, C, sorted(earth), seconds=args.match_seconds, seed=args.seed,
                                     init_d=init_d)
            chunks = []
            for v, d, _ in ares.picks:
                c = pool[v.key][0].copy()
                c[2] = d
                chunks.append(c)
            x = build_decision_vector(chunks)
            sel_keys = [v.key for v, _, _ in ares.picks]
            print(f"{len(chunks)} transfers, total m_d = {ares.objective:,.1f} kg, alternating assignment "
                  f"({ares.rounds} rounds, {ares.seconds:.0f}s)")
            n_sel = len(chunks)
        else:
            sols = [TransferSolution(k[0], k[1], -1, pool[k][0], 0.0, pool[k][1], np.empty(0)) for k in keys]
            candidates = expand_destinations(sols, ltl, args.time_mode, top_d=args.top_d)
            if not candidates:
                raise SystemExit("No feasible trajectories cached yet.")
            x, res = select_network(candidates)
            print(summarise(candidates, res))
            sel_keys = []
            n_sel = len(res.selected)
        n_new = sum(1 for k in sel_keys if k[2] != "base")
        print(f"  selected transfers from extra caches: {n_new}")
        ev = evaluate_decision_vector(x, earth, moon, ltl, mode=args.time_mode)
        print(f"Re-validation: feasible={ev.feasible}, total m_d = {ev.total_mass:,.1f} kg")
        if ev.feasible:
            break
        bad_chunks = [np.asarray(x[r.slot * 21 + 3:(r.slot + 1) * 21]) for r in ev.transfers if not r.feasible]
        for r in ev.transfers:
            if not r.feasible:
                print(f"  dropping e={r.e}, l={r.l}: {r.errors}")
        if ev.global_errors:
            print(f"  global errors: {ev.global_errors}")
        for k in keys:
            if any(np.array_equal(pool[k][0][3:], b) for b in bad_chunks):
                pool.pop(k, None)
    else:
        raise SystemExit("Not writing an infeasible submission.")
    if not ev.feasible:
        raise SystemExit("Not writing an infeasible submission.")
    prev = existing_score(args.out, earth, moon, ltl, args.time_mode)
    if prev is not None and prev > ev.total_mass + 1e-6 and not args.force:
        print(f"Existing {args.out} scores {prev:,.1f} kg (> {ev.total_mass:,.1f}) - left unchanged.")
        return
    write_submission(args.out, x, args.problem)
    meta_path(args.out).write_text(json.dumps({"total_mass": ev.total_mass, "transfers": n_sel}),
                                   encoding="utf-8")
    print(f"Submission written to {args.out}")


if __name__ == "__main__":
    main()
