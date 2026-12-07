"""Compare the LEO cache against a backup: per (e, l) pair, best DV per ToF bucket before/after.

    python tools\\refine_gain.py data\\processed\\backup_20261129_pre600\\trajectories_le.json [pairs.json]
"""
import json
import sys
from pathlib import Path

import numpy as np

old = json.loads(Path(sys.argv[1]).read_text())
new = json.loads(Path("data/processed/trajectories_le.json").read_text())
pairs = set(json.loads(Path(sys.argv[2]).read_text())) if len(sys.argv) > 2 else set(new)
B = ((0, 25), (25, 60), (60, 200))
gains = {b: [] for b in B}
gain_any = []
n_changed = 0
for k in pairs:
    o, n = old.get(k, []), new.get(k, [])
    if len(n) == len(o):
        continue
    n_changed += 1
    for b in B:
        bo = min((r["dv"] for r in o if b[0] <= r["tof_days"] < b[1]), default=np.inf)
        bn = min((r["dv"] for r in n if b[0] <= r["tof_days"] < b[1]), default=np.inf)
        if np.isfinite(bn):
            gains[b].append(bo - bn if np.isfinite(bo) else np.nan)
    gain_any.append(min((r["dv"] for r in o), default=np.inf) - min(r["dv"] for r in n))
print(f"pairs with new variants: {n_changed}")
for b, g in gains.items():
    g = np.array(g)
    f = g[np.isfinite(g)]
    if len(g):
        print(f"  ToF {b}: {len(g)} pairs, new bucket {np.isnan(g).sum()}, improved {np.sum(f > 0.5)}, "
              f"mean gain {f.mean() if len(f) else 0:.1f} m/s, max {f.max() if len(f) else 0:.1f}")
g = np.array(gain_any)
g = g[np.isfinite(g)]
print(f"  best-any: improved {np.sum(g > 0.5)}/{len(g)}, mean gain {g.mean():.1f} m/s")
