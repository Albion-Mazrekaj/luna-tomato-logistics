# Luna Tomato Logistics — ESA SpOC 4

Solutions for the three problems of **Luna Tomato Logistics**, part of ESA's Space Optimisation
Competition 4 ([challenge description](data/raw/OFFICIAL_README.md),
[esa/SpOC4](https://github.com/esa/SpOC4), [optimize.esa.int](https://optimize.esa.int/challenges)).

Transfers go from an Earth orbit (E) through a Moon orbit (L) to a lunar destination (D), and
every orbit and destination may be used only once. The beginner problems are weighted
3-dimensional matchings. The advanced problem also asks for the trajectories themselves:
impulsive transfers (up to 3 burns) in the bicircular Earth–Moon–Sun problem.

## Results

| Problem (platform ID) | Size | Score | Upload file |
|---|---|---|---|
| Matching I (`matching-i`) | 25,000 transfers | **33,380.563** (LP bound 34,120.5) | [`submissions/submission_matching-i.json`](submissions/submission_matching-i.json) |
| Matching II (`matching-ii`) | 92,103 transfers | **72,668.412** (LP bound 75,360.0) | [`submissions/submission_matching-ii.json`](submissions/submission_matching-ii.json) |
| Trajectory Matching (`trajectory-matching`) | 400 × 21 values | **516,478.9 kg**, 400 transfers | [`submissions/submission_trajectory-matching.json`](submissions/submission_trajectory-matching.json) |

All three files are in the platform's upload format (`[{"decisionVector": [...], "problem": ...,
"challenge": "spoc-4-luna-tomato-logistics"}]`) and were checked before upload:

* Beginner: binary vector of full length, every e / l / d used at most once.
* Advanced: [`tools/official_check.py`](tools/official_check.py), a re-implementation of ESA's
  evaluator. All 400 transfers pass the Earth and Moon orbit checks with no impacts and no
  repeated ids.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
pytest -q                       # 33 pass; 1 is skipped unless the optional pygmo is installed
```

Run everything **from the repository root**: imports are `config.*`, `src.*` and `tools.*`.
The official instance files are included in [`data/raw/`](data/raw/). Everything the scripts
generate (caches, trajectory libraries, intermediate submissions) goes to `data/processed/`. The
outputs of the runs behind the results are included too: see [Data from the runs](#data-from-the-runs).

## Repository layout

```
main_beginner.py          Matching I / II: GRASP + exact large-neighbourhood search
main_lowenergy.py         Advanced: low-energy backward-shooting libraries and refinement
main_advanced.py          Advanced: original optimiser pipeline and cache matching
config/constants.py       physical constants, units, decision-vector layout
src/physics/              BCP dynamics, solve_ivp propagator, vectorised batch DOP853 integrator
src/solvers/              GRASP, low-energy shooting, re-convergence, matching, original optimiser
src/evaluation/           mass model and local validator for 8,400-value vectors
src/utils/                file parsers, Kepler elements <-> states, synthetic instances
tools/                    LP/MILP matcher, official-evaluator check, upload writer, analysis scripts
tools/gtogeo/             GTO/GEO transfer search (separate work stream)
tests/                    unit tests (pytest)
data/raw/                 ESA's instance files and challenge description
data/processed/           libraries, trajectory caches, logs and snapshots from the runs
submissions/              the three upload-ready files
PROGRESS.md               detailed log of the advanced track: attempts, scores, lessons learned
```

## Beginner track: Matching I and II

```bash
python main_beginner.py --input data/raw/matching-i.txt  --problem matching-i  --time-limit 3600 --workers 8
python main_beginner.py --input data/raw/matching-ii.txt --problem matching-ii --time-limit 3600 --workers 8
python main_beginner.py --input data/raw/matching-i.txt  --problem matching-i  --resume --patience 10   # continue to a plateau
```

The best solution is written to `data/processed/submission_<problem>.json` after every round.
`--resume` warm-starts from that file and never replaces it with a worse one.

* **Construction ([`src/solvers/grasp.py`](src/solvers/grasp.py)):** randomised greedy
  construction, then "insert & repair" local search (insert a transfer, eject the transfers it
  conflicts with, greedily refill the freed nodes).
* **Exact large-neighbourhood search (default):** each step frees a *connected* region of the
  current solution (breadth-first over the conflict graph, about 2,000–3,000 selected transfers)
  and re-solves it exactly with HiGHS while everything else stays fixed. The region size adapts so
  that one sub-MIP takes about `--mip-target` seconds. After every round the workers' solutions
  are merged exactly (a MIP over their union), so gains found in different regions add up.
* **Escaping stalls:** after `--stall-steps` (40) steps without a gain, a worker switches to exact
  regions (gap 1e-9, 2.5× the time target), then alternates loose and exact phases.
  `--patience N` stops after N rounds in a row without a new best.
* `--no-mip` gives the classic GRASP; `--method ilp` / `--method greedy` are baselines.

| Instance | Greedy | Classic GRASP | GRASP + exact LNS | LP bound | Gap to bound |
|---|---|---|---|---|---|
| Matching I  | 29,791.7 | 33,161.1 | **33,380.563** | 34,120.5 | 2.2 % |
| Matching II | 63,313.0 | 71,927.2 | **72,668.412** | 75,360.0 | 3.6 % |

Random 3DM instances have a real integrality gap, so the optimum lies below the LP bounds.

## Advanced track: Trajectory Matching

Each transfer is scored as `m_l = 5000·exp(−ΔV / (311·g0)) − 500` kg, capped at
`(200 − ΔT)·c_ld` by the destination's daily capacity. Roughly 0.5 kg is gained per m/s saved on
a LEO transfer, so the work is mostly about cheap trajectories, followed by a good matching.

**Approach**

1. **Sun-assisted (low-energy) transfers.** Instead of ~5-day direct flights, most transfers are
   60–120-day arcs that loop out far enough for the Sun's gravity to remove the arrival excess.
   Compared with direct transfers this saves about 100–350 m/s per transfer.
2. **Backward shooting from the Moon** ([`src/solvers/lowenergy.py`](src/solvers/lowenergy.py)).
   For each Moon orbit, a library of ~30k arcs starts at the orbit's exact periapsis and is
   propagated backwards, so the arrival burn is tangential and in-plane. Batch Gauss-Newton then
   moves an Earth perigee pass onto the Earth orbit's perigee radius and plane, so the departure
   burn is tangential too. A vectorised adaptive DOP853 integrator with a Sundman time transform
   ([`src/physics/batch_propagator.py`](src/physics/batch_propagator.py), ~0.2 ms per 10-day arc)
   makes this affordable on a laptop.
3. **Matching.** All (ΔV, ToF) Pareto variants of every (e, l) pair are matched to destinations
   by an LP over (variant, destination) columns, followed by an exact MILP on the fractional part
   ([`tools/match_lp.py`](tools/match_lp.py)). The result is within ~33 kg of the LP bound.
4. **Official-model check.** The transfers are converged in exactly the model of ESA's evaluator
   (see *Model* below), the arrival burn is re-centred on a near-machine-precision propagation,
   and the upload file is written only if every transfer passes the official check.

**Pipeline.** Building the libraries and caches took many hours on a laptop. The ones behind the
result are included in `data/processed/`, so the steps from `match_lp.py` on can be re-run directly.

```bash
python main_lowenergy.py library --workers 7                      # backward-arc library per Moon orbit
python main_lowenergy.py refine --per-class 3 --workers 7         # Newton + exact build per (e, l) pair
python tools/reconverge_official.py --workers 10                  # converge the pool in the official model
python tools/match_lp.py --official --k-l 80 --k-d 60 --dive 300 --apply
python tools/polish_official.py --workers 10
python tools/make_upload.py                                       # official check, then writes submissions/
python tools/official_check.py submissions/submission_trajectory-matching.json
```

## Data from the runs

| Path | Contents |
|---|---|
| `data/processed/official/` | **The advanced result.** `trajectories_official.json` holds ~8,400 transfer variants converged in the official model, `submission_official.json` is the 516,478.9 kg matching, plus run logs and the `backup_20261201_516k/` snapshot. |
| `data/processed/le_lib*/` | Backward-arc libraries per Moon orbit (`.npz`), used to find the low-energy transfers. |
| `tools/gtogeo/libs*/` | Backward-arc libraries for the GTO/GEO transfers. |
| `data/processed/trajectories*.json` | Earlier trajectory caches, the input to `tools/reconverge_official.py`. |
| `data/processed/pairs_*.json`, `*.log`, `*.err` | Inputs and logs of individual refine runs. |
| `data/processed/backup_*/` | Snapshots taken at each milestone (scores in the folder names). |
| `data/processed/submission_matching-i.json`, `-ii.json` | Beginner outputs (copied to `submissions/`). |

> **Only upload the files in `submissions/`.** The advanced submissions outside `official/` were
> built with the challenge README's Sun mass, before the mismatch with ESA's evaluator was found,
> and **score 0 on the platform**: `submission_advanced*.json`, `submission_check.json`,
> `submission_trajectory-matching_LOCAL-MODEL-SCORES-0-OFFICIALLY.json` and the ones in the
> backups from 2026-11-28/29 and `backup_20261201_final/`. The libraries and older trajectory
> caches come from the same model. They are starting points, which
> `tools/reconverge_official.py` converges into the official model. Details in [PROGRESS.md](PROGRESS.md).

In the logs, the Windows user name in file paths has been replaced with `<user>`.

## Model

* Bicircular problem (Simó et al., 1995) in the Earth–Moon rotating frame, with the Earth at
  (−μ, 0, 0) and the Moon at (1 − μ, 0, 0). The Sun phase is ω_s·t with absolute time t, starting
  at 0.
* **The evaluator differs from the challenge README in two places.** The Sun mass is
  `GM_sun / (GM_earth + GM_moon)` ≈ 328,900.56, not the README's 332,946.05. Orbit elements are
  checked with SI gravitational parameters (GM_earth = 3.986004355e14, GM_moon = 4.9028001e12 m³/s²),
  not 1 − μ and μ. A trajectory built with the README values fails the official check.
* **Impacts:** any arc that comes within Earth radius + 99 km or Moon radius + 30 km fails.
* Tolerances: |Δa|/L, |Δe| and |Δi| below 1e-6. DV0 is applied at t0, DV1 after T1 and DV2 after
  T1 + T2, and ΔT = T1 + T2 in days.

See [PROGRESS.md](PROGRESS.md) for the full history: the score progression from 470k to 516k, what
worked and what did not, and the analysis behind the physics ceiling (~547k).

## Credits

Challenge, problem statement and instance data: ESA Advanced Concepts Team
([esa/SpOC4](https://github.com/esa/SpOC4)).
