"""Independent check of submission_advanced.json with the project validator (read-only)."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np
from src.evaluation.validator import evaluate_decision_vector
from src.utils.io import load_ltl, load_orbits

earth, moon, ltl = load_orbits("data/raw/Earth_orbits.txt"), load_orbits("data/raw/Moon_orbits.txt"), load_ltl("data/raw/LTL.txt")
x = np.asarray(json.load(open("data/processed/submission_advanced.json"))[0]["decisionVector"])
ev = evaluate_decision_vector(x, earth, moon, ltl)
n = sum(1 for r in ev.transfers if r.feasible)
print(f"feasible={ev.feasible} total={ev.total_mass:,.1f} kg transfers_ok={n}/{len(ev.transfers)} errors={ev.global_errors}")
