"""Pick new (e, l) pairs for refinement from the focused libraries (le_lib2).

Screens every LEO Earth orbit against every le_lib2 library (estimated total DV of the best pass),
then takes the union of ``--assignments`` e<->l assignments maximising the estimated landed mass
(the first exact, the rest with noise), minus pairs already in ``--skip`` caches.

    python tools\\lib2_pairs.py --assignments 6 --out data\\processed\\pairs_lib2_div.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main_lowenergy import GTO_GEO, Library, RP_KEEP, score_passes  # noqa: E402
from src.evaluation.mass_calculator import landed_mass  # noqa: E402
from src.utils.io import load_orbits  # noqa: E402


def load_l2(d: Path, l: int, l_aei) -> Library:
    z = np.load(d / f"l_{l}.npz")
    return Library(tuple(l_aei), z["params"], z["pass_arc"], z["pass_t"], z["pass_rp"], z["pass_inc"], z["pass_eps"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib-dir", type=Path, default=Path("data/processed/le_lib2"))
    ap.add_argument("--assignments", type=int, default=6)
    ap.add_argument("--noise", type=float, default=25.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip", nargs="*", default=["data/processed/trajectories_le2.json"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    earth = load_orbits(Path("data/raw/Earth_orbits.txt"))
    moon = load_orbits(Path("data/raw/Moon_orbits.txt"))
    es = [e for e in earth if e not in GTO_GEO]
    ls = sorted(int(p.stem[2:]) for p in a.lib_dir.glob("l_*.npz") if ".tmp" not in p.name)
    S = np.full((len(es), len(ls)), np.inf)
    for j, l in enumerate(ls):
        lib = load_l2(a.lib_dir, l, moon[l])
        for i, e in enumerate(es):
            score, tot = score_passes(lib, earth[e])
            if np.isfinite(score).any():
                S[i, j] = tot[np.argmin(score)]
    M = np.where(np.isfinite(S), landed_mass(np.where(np.isfinite(S), S, 0.0)), 0.0)
    skip = set()
    for p in a.skip:
        if Path(p).exists():
            skip |= set(json.loads(Path(p).read_text()).keys())
    rng = np.random.default_rng(a.seed)
    pairs = set()
    for k in range(a.assignments):
        Mn = M if k == 0 else M + rng.normal(0.0, a.noise, M.shape) * (M > 0)
        r, c = linear_sum_assignment(Mn, maximize=True)
        pairs |= {f"{es[i]},{ls[j]}" for i, j in zip(r, c) if M[i, j] > 0}
    new = sorted(pairs - skip)
    a.out.write_text(json.dumps(new), encoding="utf-8")
    r, c = linear_sum_assignment(M, maximize=True)
    print(f"{len(ls)} libraries, {len(es)} LEO orbits; estimated exact-assignment mass {M[r, c].sum():,.0f} kg; "
          f"{len(pairs)} pairs in union, {len(new)} new -> {a.out}")


if __name__ == "__main__":
    main()
