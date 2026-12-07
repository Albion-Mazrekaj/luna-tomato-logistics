"""Low-energy backward shooting for the Advanced track (library + Newton + exact build).

Phase 1  ``library``: per Moon orbit, propagate a library of backward arcs from the
exact periapsis (``src/solvers/lowenergy.py``) and keep their Earth perigee passes
near LEO radius. Writes ``data/processed/le_lib/lib_<l>.npz`` and a per-(e, l)
estimate summary.

Phase 2  ``refine``: for selected (e, l) pairs, Newton-refine the best library
candidates so the departure is a tangential, in-plane burn at the Earth orbit's
perigee, rebuild them exactly (1e-12, validator-consistent) and store every
validated variant in ``data/processed/trajectories_le.json``:
``{"e,l": [{"chunk": [...], "dv": m/s, "tof_days": d, "robust": bool, "x": [...]}, ...]}``.

The variants are merged into the matching by ``main_advanced.py``
(``--extra-cache``), which picks the best combination under the capacity limits.

Examples:
    python main_lowenergy.py library --workers 7
    python main_lowenergy.py refine --per-class 3 --workers 7
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from config.constants import L_STAR, MU, V_STAR, nd_to_days
from src.solvers.lowenergy import (
    Library,
    build_chunk,
    build_library,
    descend_dvx,
    earth_peri,
    estimate,
    moon_peri,
    newton_refine,
)
from src.utils.io import load_orbits

LIB_DIR = Path("data/processed/le_lib")
OUT = Path("data/processed/trajectories_le.json")
GTO_GEO = {230} | set(range(260, 300))
BUCKETS = ((0.0, 25.0), (25.0, 60.0), (60.0, 125.0))  # ToF ranges [days] kept as separate variants
RP_KEEP = (0.0160, 0.0230)  # perigee radii kept in the library (LEO range with margin), nd
MU_E = 1.0 - MU


def moon_class(aei) -> str:
    a, e, _ = aei
    if e > 0.3:
        return "ELL"
    return "LLO" if (a * L_STAR / 1e3 - 1737.4) < 600 else "HLO"


def leo_ids(earth: dict) -> list[int]:
    return [e for e in earth if e not in GTO_GEO]


def score_passes(lib: Library, e_aei) -> tuple[np.ndarray, np.ndarray]:
    """(ranking score, estimated total DV) per pass for Earth orbit e [m/s]."""
    dv0, dv2, dr, di = estimate(lib, e_aei)
    if e_aei[2] < np.radians(3.0):  # node mode: the plane mismatch stays, so price it in
        _, vE = earth_peri(e_aei)
        va = dv0 + vE
        dv0 = np.sqrt(dv0 ** 2 + 2 * va * vE * (1 - np.cos(di)))
    tot = (dv0 + dv2) * V_STAR
    score = tot + 0.01 * np.abs(dr) * L_STAR / 1e3 + 1.0 * np.degrees(np.abs(di))
    bad = (np.abs(dr) * L_STAR / 1e3 > 1500) | (np.degrees(np.abs(di)) > 15) | ~np.isfinite(tot)
    score[bad] = np.inf
    return score, tot


# ------------------------------------------------------------------ phase 1
def _library_job(args) -> tuple[int, int, float]:
    l, l_aei, e_list, n, tof_max, dvx_lo, dvx_hi = args
    t = time.perf_counter()
    lib = build_library(l_aei, n, (dvx_lo, dvx_hi), tof_max, seed=1000 + l, rmax=0.03)
    keep = (lib.pass_rp > RP_KEEP[0]) & (lib.pass_rp < RP_KEEP[1])
    arcs, inv = np.unique(lib.pass_arc[keep], return_inverse=True)
    np.savez_compressed(LIB_DIR / f"lib_{l}.npz", l_aei=np.asarray(l_aei), params=lib.params[arcs],
                        pass_arc=inv, pass_t=lib.pass_t[keep], pass_rp=lib.pass_rp[keep],
                        pass_inc=lib.pass_inc[keep], pass_eps=lib.pass_eps[keep])
    sub = load_lib(l)
    summ = np.full((len(e_list), len(BUCKETS)), np.inf)
    tof = nd_to_days(sub.tof)
    for k, (e, e_aei) in enumerate(e_list):
        score, tot = score_passes(sub, e_aei)
        for b, (lo, hi) in enumerate(BUCKETS):
            m = (tof >= lo) & (tof < hi) & np.isfinite(score)
            if m.any():  # rank by score, report the estimated DV of the best-scored pass
                j = np.nonzero(m)[0][np.argmin(score[m])]
                summ[k, b] = tot[j]
    np.save(LIB_DIR / f"summ_{l}.npy", summ)
    return l, int(keep.sum()), time.perf_counter() - t


def load_lib(l: int) -> Library:
    z = np.load(LIB_DIR / f"lib_{l}.npz")
    return Library(tuple(z["l_aei"]), z["params"], z["pass_arc"], z["pass_t"], z["pass_rp"], z["pass_inc"],
                   z["pass_eps"])


def cmd_library(args, earth, moon) -> None:
    LIB_DIR.mkdir(parents=True, exist_ok=True)
    e_list = [(e, earth[e]) for e in leo_ids(earth)]
    ls = [l for l in moon if args.force or not (LIB_DIR / f"summ_{l}.npy").exists()]
    if args.moon_ids:
        wanted = set(parse_ids(args.moon_ids))
        ls = [l for l in ls if l in wanted]
    print(f"Libraries to build: {len(ls)} (n={args.n}, ToF<={args.tof_max} d, workers={args.workers})", flush=True)
    jobs = [(l, moon[l], e_list, args.n, args.tof_max, args.dvx_lo, args.dvx_hi) for l in ls]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(_library_job, j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            l, npass, secs = f.result()
            print(f"  [{k:>3}/{len(jobs)}] l={l:>3} ({moon_class(moon[l])}): {npass} LEO passes  [{secs:.0f}s]  "
                  f"elapsed {time.perf_counter() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ phase 2
def load_summary(earth, moon) -> tuple[list[int], np.ndarray]:
    es = leo_ids(earth)
    S = np.full((len(es), 400, len(BUCKETS)), np.inf)
    for l in moon:
        p = LIB_DIR / f"summ_{l}.npy"
        if p.exists():
            S[:, l, :] = np.load(p)
    return es, S


def select_pairs(earth, moon, n_assign: int, done: set, noise_kg: float = 25.0, seed: int = 0) -> dict[int, list[int]]:
    """Pairs worth refining: the union of ``n_assign`` e <-> l assignments that maximise
    the *estimated* landed mass (the first exact, the others with random noise), plus
    the pairs of the current submission.

    Estimated DV is roughly additive (Earth part + Moon part), so "each e's cheapest
    Moon orbits" would send every e to the same few l; assignments spread them out."""
    from scipy.optimize import linear_sum_assignment

    from src.evaluation.mass_calculator import landed_mass

    es, S = load_summary(earth, moon)
    best = S.min(axis=2)  # (n_e, 400)
    M = np.where(np.isfinite(best), landed_mass(np.where(np.isfinite(best), best, 0.0)), 0.0)
    rng = np.random.default_rng(seed)
    pairs: set[tuple[int, int]] = set()
    for k in range(n_assign):
        Mn = M if k == 0 else M + rng.normal(0.0, noise_kg, M.shape) * (M > 0)
        r, c = linear_sum_assignment(Mn, maximize=True)
        pairs |= {(es[a], int(b)) for a, b in zip(r, c) if M[a, b] > 0}
    sub = Path("data/processed/submission_advanced.json")
    if sub.exists():
        x = np.asarray(json.loads(sub.read_text(encoding="utf-8"))[0]["decisionVector"], float).reshape(400, 21)
        pairs |= {(int(c[0]), int(c[1])) for c in x if int(c[0]) in set(es)}
    by_l: dict[int, list[int]] = {}
    for e, l in sorted(pairs):
        if (e, l) not in done:
            by_l.setdefault(l, []).append(e)
    return by_l


EXTRA_LIB_DIRS: list[Path] = []


def load_lib_merged(l: int, extra_dirs: list[Path], rp_keep=None) -> Library:
    """Own library for ``l`` plus any compatible library files from ``extra_dirs``
    (``l_<l>.npz`` with the same arrays), restricted to passes with perigee radius in ``rp_keep``
    (default: the LEO range)."""
    rp_keep = rp_keep or RP_KEEP
    lib = load_lib(l)
    for d in extra_dirs:
        p = d / f"l_{l}.npz"
        if not p.exists():
            continue
        try:
            z = np.load(p)
            keep = (z["pass_rp"] > rp_keep[0]) & (z["pass_rp"] < rp_keep[1])
            arcs, inv = np.unique(z["pass_arc"][keep], return_inverse=True)
            off = lib.params.shape[0]
            lib = Library(lib.l_aei, np.vstack([lib.params, z["params"][arcs]]),
                          np.concatenate([lib.pass_arc, inv + off]), np.concatenate([lib.pass_t, z["pass_t"][keep]]),
                          np.concatenate([lib.pass_rp, z["pass_rp"][keep]]),
                          np.concatenate([lib.pass_inc, z["pass_inc"][keep]]),
                          np.concatenate([lib.pass_eps, z["pass_eps"][keep]]))
        except Exception as exc:  # a file still being written, or another layout
            print(f"  (skipping {p}: {exc})", flush=True)
    return lib


def _refine_job(args) -> tuple[int, list[tuple[int, dict]], float, int, int]:
    l, l_aei, e_items, k_per_bucket, build_per_pair, extra_dirs, descend = args[:7]
    BUCKETS = args[7] if len(args) > 7 and args[7] else globals()["BUCKETS"]  # noqa: N806
    rp_keep = args[8] if len(args) > 8 else None
    t = time.perf_counter()
    lib = load_lib_merged(l, extra_dirs, rp_keep)
    tof = nd_to_days(lib.tof)
    rows, owners = [], []
    for e, e_aei in e_items:
        score, _ = score_passes(lib, e_aei)
        for b, (lo, hi) in enumerate(BUCKETS):
            m = np.nonzero((tof >= lo) & (tof < hi) & np.isfinite(score))[0]
            for j in m[np.argsort(score[m])][:k_per_bucket]:
                rows.append(j)
                owners.append((e, e_aei, b))
    out: list[tuple[int, dict]] = []
    if not rows:
        return l, out, time.perf_counter() - t, 0, 0
    rows = np.asarray(rows)
    rp_t = np.array([earth_peri(o[1])[0] for o in owners])
    inc_t = np.array([o[1][2] for o in owners])
    P, tp, rp, inc, eps, conv = newton_refine(l_aei, lib.params[lib.pass_arc[rows]], lib.pass_t[rows], rp_t, inc_t)
    _, vperi, vesc = moon_peri(l_aei)
    # best converged candidate per (e, bucket), by exact-model estimate
    best: dict[tuple[int, int], tuple[float, int]] = {}
    for q in np.nonzero(conv)[0]:
        e, e_aei, b = owners[q]
        rpE, vE = earth_peri(e_aei)
        va = np.sqrt(2 * (eps[q] + MU_E / rpE))
        di = inc[q] - e_aei[2]  # ~0 in inclination mode; plane mismatch of node departures
        dv0 = np.sqrt((va - vE) ** 2 + 2 * va * vE * (1 - np.cos(di)))
        est = (dv0 + vesc + P[q, 1] - vperi) * V_STAR
        key = (e, b)
        if key not in best or est < best[key][0]:
            best[key] = (est, q)
    # continuation: push each kept candidate towards lower arrival energy (DV2 falls 1:1 with dvx)
    if best and descend:
        keys = list(best)
        qs = np.array([best[k][1] for k in keys])
        e_aeis = [next(o[1] for o in owners if o[0] == k[0]) for k in keys]
        rpE_a = np.array([earth_peri(a)[0] for a in e_aeis])
        vE_a = np.array([earth_peri(a)[1] for a in e_aeis])
        iE_a = np.array([a[2] for a in e_aeis])
        tmax = np.array([(BUCKETS[k[1]][1] + 5.0) * 86400.0 / 3.7567696752e5 for k in keys])

        def cost(Pc, epsc, incc, ii):
            va = np.sqrt(2 * (epsc + MU_E / rpE_a[ii]))
            d0 = np.sqrt((va - vE_a[ii]) ** 2 + 2 * va * vE_a[ii] * (1 - np.cos(incc - iE_a[ii])))
            return (d0 + vesc + Pc[:, 1] - vperi) * V_STAR

        P2, tp2, c2, _, _ = descend_dvx(l_aei, P[qs], tp[qs], rpE_a, iE_a, cost, tof_max=tmax)
        for j, k in enumerate(keys):
            if np.isfinite(c2[j]) and c2[j] < best[k][0] - 0.5:
                q = qs[j]
                P[q], tp[q] = P2[j], tp2[j]
                best[k] = (float(c2[j]), q)
    # build: per e, the cheapest variants first (at most build_per_pair)
    by_e: dict[int, list[tuple[float, int]]] = {}
    for (e, b), (est, q) in best.items():
        by_e.setdefault(e, []).append((est, q))
    nb = 0
    for e, lst in by_e.items():
        lst.sort()
        e_aei = next(o[1] for o in owners if o[0] == e)
        for est, q in lst[:build_per_pair]:
            nb += 1
            res = build_chunk(e, l, e_aei, l_aei, P[q], tp[q])
            if res is None:
                continue
            out.append((e, {"chunk": list(map(float, res.chunk)), "dv": res.dv_mps, "tof_days": res.tof_days,
                            "robust": res.robust, "x": list(map(float, P[q])), "est": float(est)}))
    return l, out, time.perf_counter() - t, int(conv.sum()), nb


def load_le(path: Path = OUT) -> dict[tuple[int, int], list[dict]]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {tuple(map(int, k.split(","))): v for k, v in raw.items()}


def save_le(data: dict, path: Path = OUT) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({f"{e},{l}": v for (e, l), v in data.items()}), encoding="utf-8")
    tmp.replace(path)


def cmd_refine(args, earth, moon) -> None:
    out_path = Path(args.out) if args.out else OUT
    data = load_le(out_path)
    tried_path = (OUT.with_name("trajectories_le_tried.json") if out_path == OUT
                  else out_path.with_name(out_path.stem + "_tried.json"))
    tried = set(tuple(map(int, k.split(","))) for k in json.loads(tried_path.read_text())) if tried_path.exists() else set()
    if args.pairs:
        by_l = {}
        for k in json.loads(Path(args.pairs).read_text(encoding="utf-8")):
            e, l = map(int, k.split(","))
            if args.retry or (e, l) not in tried:
                by_l.setdefault(l, []).append(e)
    else:
        by_l = select_pairs(earth, moon, args.assignments, tried if not args.retry else set(), seed=args.seed)
    if args.moon_ids:
        wanted = set(parse_ids(args.moon_ids))
        by_l = {l: v for l, v in by_l.items() if l in wanted}
    if args.max_pairs:
        flat = [(l, e) for l, es in by_l.items() for e in es][: args.max_pairs]
        by_l = {}
        for l, e in flat:
            by_l.setdefault(l, []).append(e)
    n_pairs = sum(len(v) for v in by_l.values())
    print(f"Pairs to refine: {n_pairs} over {len(by_l)} Moon orbits (workers={args.workers})", flush=True)
    extra_dirs = [Path(p) for p in args.extra_lib_dir]
    buckets = None
    if args.buckets:  # e.g. "35-45,45-52,52-58"
        buckets = tuple(tuple(float(v) for v in b.split("-")) for b in args.buckets.split(","))
        print(f"ToF buckets: {buckets}", flush=True)
    # one job per (l, group of <= 4 Earth orbits): keeps the pool busy and results flowing
    jobs = []
    for l, es in sorted(by_l.items(), key=lambda kv: -len(kv[1])):
        for s in range(0, len(es), 4):
            jobs.append((l, moon[l], [(e, earth[e]) for e in es[s:s + 4]], args.k_per_bucket, args.build_per_pair,
                         extra_dirs, not args.no_descend, buckets,
                         tuple(float(v) for v in args.rp_keep.split(",")) if args.rp_keep else None))
    t0 = time.perf_counter()
    n_new = 0
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(_refine_job, j): j for j in jobs}
        for k, f in enumerate(as_completed(futs), 1):
            l, out, secs, nconv, nb = f.result()
            j = futs[f]
            for e, _ in j[2]:
                tried.add((e, l))
            for e, rec in out:
                lst = data.setdefault((e, l), [])
                lst.append(rec)
                lst.sort(key=lambda r: r["dv"])
                n_new += 1
            save_le(data, out_path)
            tried_path.write_text(json.dumps(sorted(f"{e},{l}" for e, l in tried)), encoding="utf-8")
            dvs = sorted(r["dv"] for _, r in out)
            print(f"  [{k:>3}/{len(jobs)}] l={l:>3} ({moon_class(moon[l])}): {len(j[2])} pairs, newton {nconv}, "
                  f"built {len(out)}/{nb}, best dv {dvs[0] if dvs else float('nan'):.0f}  [{secs:.0f}s]  "
                  f"elapsed {time.perf_counter() - t0:.0f}s", flush=True)
    print(f"Done: {n_new} new variants; {len(data)} pairs in {out_path}")


def parse_ids(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = map(int, part.split("-"))
            out.extend(range(lo, hi + 1))
        elif part:
            out.append(int(part))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("library")
    a.add_argument("--n", type=int, default=30000)
    a.add_argument("--tof-max", type=float, default=120.0)
    a.add_argument("--dvx-lo", type=float, default=-50.0)
    a.add_argument("--dvx-hi", type=float, default=250.0)
    a.add_argument("--workers", type=int, default=7)
    a.add_argument("--moon-ids", default=None)
    a.add_argument("--force", action="store_true")
    r = sub.add_parser("refine")
    r.add_argument("--assignments", type=int, default=4,
                   help="Union of this many (perturbed) estimated-mass assignments selects the pairs")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--k-per-bucket", type=int, default=4)
    r.add_argument("--build-per-pair", type=int, default=2)
    r.add_argument("--workers", type=int, default=7)
    r.add_argument("--moon-ids", default=None)
    r.add_argument("--max-pairs", type=int, default=None)
    r.add_argument("--pairs", default=None, help="JSON list of 'e,l' pairs (replaces the automatic choice)")
    r.add_argument("--extra-lib-dir", nargs="*", default=[], help="Directories with extra l_<l>.npz libraries")
    r.add_argument("--retry", action="store_true", help="Also redo pairs tried before")
    r.add_argument("--no-descend", action="store_true", help="Skip the dvx continuation step")
    r.add_argument("--out", default=None, help="Cache to write (default data/processed/trajectories_le.json)")
    r.add_argument("--rp-keep", default=None, help="Perigee-radius window of extra-library passes, nd 'lo,hi' "
                   "(default LEO range; GEO e.g. '0.100,0.120')")
    r.add_argument("--buckets", default=None, help="ToF windows [days] replacing the defaults, e.g. '35-45,45-52,52-58'")
    args = p.parse_args()
    earth, moon = load_orbits(Path("data/raw/Earth_orbits.txt")), load_orbits(Path("data/raw/Moon_orbits.txt"))
    if args.cmd == "library":
        cmd_library(args, earth, moon)
    else:
        cmd_refine(args, earth, moon)


if __name__ == "__main__":
    sys.exit(main())
