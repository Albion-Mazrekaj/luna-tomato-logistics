"""Write the upload-ready submission for optimize.esa.int from the official-model submission.

Platform identifiers (from the problem page optimize.esa.int/challenge/spoc-4-luna-tomato-logistics/p/trajectory-matching):
challenge "spoc-4-luna-tomato-logistics", problem "trajectory-matching". JSON layout as written by ESA's
submission_helper.create_submission: a list with one object {decisionVector, problem, challenge, name, description}.

The file is written only if every transfer passes the full re-implementation of the official
evaluator (tools/official_check.py: Earth check, propagation, impact spheres, Moon check, unique ids).

    python tools\\make_upload.py [out.json] [--src data\\processed\\official\\submission_official.json]

Default output: submissions/submission_trajectory-matching.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.validator import evaluate_decision_vector  # noqa: E402
from src.utils.io import load_ltl, load_orbits  # noqa: E402

CHALLENGE = "spoc-4-luna-tomato-logistics"
PROBLEM = "trajectory-matching"


def main():
    argv = sys.argv[1:]
    src = Path("data/processed/official/submission_official.json")
    if "--src" in argv:
        k = argv.index("--src")
        src = Path(argv[k + 1])
        del argv[k:k + 2]
    out = Path(argv[0]) if argv else Path("submissions/submission_trajectory-matching.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    x = [float(v) for v in json.loads(src.read_text(encoding="utf-8"))[0]["decisionVector"]]
    if len(x) != 400 * 21 or not np.all(np.isfinite(x)):
        raise SystemExit("decision vector must be 8400 finite numbers")
    xv = np.asarray(x).reshape(400, 21)
    for c in xv:  # ids as exact integers (e_id = -1 marks an unused slot)
        c[:3] = np.round(c[:3])
    earth, moon = load_orbits(Path("data/raw/Earth_orbits.txt")), load_orbits(Path("data/raw/Moon_orbits.txt"))
    ev = evaluate_decision_vector(xv.ravel(), earth, moon, load_ltl(Path("data/raw/LTL.txt")))
    if not ev.feasible:
        raise SystemExit(f"local validator says infeasible: {ev.global_errors}")
    # gate on the full re-implementation of ESA's evaluator (independent of the repo's model code)
    from tools.official_check import check
    r = check(xv)
    if not r["pass"]:
        raise SystemExit(f"OFFICIAL check fails (Earth {r['earth_fail']}, impacts {r['impact']}, Moon {r['moon_fail']}, "
                         f"duplicates {r['duplicates']}) - the platform would score 0. Not written.")
    print(f"official check: all {r['checked']} transfers pass, {r['total']:,.1f} kg")
    dv = [int(v) if k % 21 < 3 else float(v) for k, v in enumerate(xv.ravel())]
    sub = [{
        "decisionVector": dv,
        "problem": PROBLEM,
        "challenge": CHALLENGE,
        "name": "LTL trajectory matching",
        "description": f"{int((xv[:, 0] >= 0).sum())} low-energy BCP transfers; {r['total']:,.1f} kg "
                       "(re-implemented official evaluator)",
    }]
    out.write_text(json.dumps(sub, indent=1), encoding="utf-8")
    # read back and re-check
    back = json.loads(out.read_text(encoding="utf-8"))
    xb = np.asarray(back[0]["decisionVector"], float)
    ev2 = evaluate_decision_vector(xb, earth, moon, load_ltl(Path("data/raw/LTL.txt")))
    print(f"wrote {out} ({out.stat().st_size:,} bytes): problem={back[0]['problem']}, challenge={back[0]['challenge']}, "
          f"len={xb.size}, feasible={ev2.feasible}, local score {ev2.total_mass:,.1f} kg, "
          f"identical to source: {np.array_equal(xb, xv.ravel())}")


if __name__ == "__main__":
    main()
