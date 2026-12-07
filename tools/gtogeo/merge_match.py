"""Match all cached trajectories (+ variants) and report the validated total. Writes nothing in the repo
unless --out is given."""
import argparse, json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # repo root
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from src.evaluation.validator import evaluate_decision_vector  # noqa: E402
from src.solvers.network_matching import expand_destinations, select_network, summarise  # noqa: E402
from src.solvers.trajectory_opt import TransferSolution  # noqa: E402
from src.utils.io import load_ltl, load_orbits, write_submission  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--caches", nargs="+", default=["data/processed/trajectories.json", "data/processed/trajectories_gtogeo.json"])
ap.add_argument("--top-d", type=int, default=60)
ap.add_argument("--out", type=Path, default=None)
args = ap.parse_args()

earth, moon, ltl = load_orbits("data/raw/Earth_orbits.txt"), load_orbits("data/raw/Moon_orbits.txt"), load_ltl("data/raw/LTL.txt")
sols = []
for c in args.caches:
    p = Path(c)
    if not p.exists():
        print("missing", c)
        continue
    raw = json.loads(p.read_text(encoding="utf-8"))
    n0 = len(sols)
    for k, v in raw.items():
        recs = v if isinstance(v, list) else [v]
        for r in recs:
            if r.get("robust") is False:
                continue
            e, l = map(int, k.split("#")[0].split(","))
            if e in earth and l in moon:
                sols.append(TransferSolution(e, l, -1, np.asarray(r["chunk"], float), 0.0, r["dv"], np.empty(0)))
    print(f"{c}: {len(sols) - n0} trajectories")
pool = sols
for attempt in range(4):
    cands = expand_destinations(pool, ltl, "duration", top_d=args.top_d)
    x, res = select_network(cands)
    print(summarise(cands, res))
    ev = evaluate_decision_vector(x, earth, moon, ltl)
    print(f"validated: feasible={ev.feasible} total={ev.total_mass:,.1f} kg")
    if ev.feasible:
        break
    bad = {(r.e, r.l) for r in ev.transfers if not r.feasible}
    print("dropping", bad, ev.global_errors)
    pool = [s for s in pool if (s.e, s.l) not in bad]
if ev.feasible and args.out:
    write_submission(args.out, x, "advanced")
    print("written", args.out)
