"""How many distinct Moon orbits give each GEO / GTO orbit a good transfer now?"""
import json
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]  # repo root
g = json.load(open(ROOT / "data" / "processed" / "trajectories_gtogeo.json"))
best = defaultdict(dict)
for k, r in g.items():
    e, l = map(int, k.split("#")[0].split(","))
    best[e][l] = min(best[e].get(l, 1e9), r["dv"])
for name, es, thr in (("GEO", range(260, 280), 1260), ("GTO", [230] + list(range(280, 300)), 960)):
    ls = set()
    for e in es:
        good = sorted((dv, l) for l, dv in best[e].items() if dv <= thr)
        ls |= {l for _, l in good}
        print(f"{name} e={e}: {len(good):2d} l with dv<={thr} (best {good[0][0]:.0f} l={good[0][1]})" if good else f"{name} e={e}: none <= {thr}")
    print(f"{name}: {len(ls)} distinct l with a dv<={thr} option for some orbit")
print("entries", len(g))
