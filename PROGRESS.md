# Advanced track — progress handoff (2026-12-01)

## ✅ 2026-12-01: model switched to ESA's official evaluator

The repo now models exactly what ESA's evaluator (problem `trajectory-matching`) computes:

| What | Before | Now |
|---|---|---|
| Sun mass `MU_S` | README 332,946.05 | `GM_SUN/(GM_EARTH+GM_MOON)` = 328,900.5597 (`config/constants.py`) |
| GMs for orbit elements | dynamics' 1−μ, μ | evaluator's SI GMs × T²/L³ (0.25570 % larger), `MU_EARTH`/`MU_MOON`; dynamics keep 1−μ, μ |
| Impact spheres | not checked | Earth R + 99 km, Moon 1737.4 + 30 km, any crossing fails (`src/physics/propagator.py`, used by the validator and every build) |

`tools/cmp_models`-style check: repo `earth_aei`/`moon_aei`/`bcp_rhs` agree with `tools/official_check.py`
to round-off (a: 2e-12 rel., e/i: 1e-15, rhs: 2e-15).

**Re-convergence** (`src/solvers/reconverge.py`, driver `tools/reconverge_official.py`):
* Earth side is analytic: same departure point, orbit velocity from the new GM, DV0 absorbs it, so the
  arc is unchanged and DV0 drops ~10 m/s (LEO).
* Long low-energy arcs: Newton on the stored library parameters (arrival time, lon, lat at the Moon
  periapsis; Earth departure free), continued in the Sun mass README → official in 1 / 4 / 12 stages.
  Keeps each transfer's original targeting (inclination, or node mode).
* Short direct transfers (old optimiser) and LE failures: two-sided fixed-endpoint shooting.
* Typical result: ΔV −6 … −16 m/s vs the old model (the larger Keplerian GMs make the parking and
  target orbits faster).
* 22 of the old 400 transfers were never physically valid: their arcs pass inside the Earth (one at
  522 km from the centre) or inside the +99 km / +30 km spheres. The libraries never screened impacts.

**Official-model files** (all under `data/processed/official/`):
* `trajectories_official.json` — re-converged variants (resumable; `trajectories_official_done.json`).
* `submission_official.json` (+ `.score.json`) — written by `python tools\match_lp.py --official ...`.
* Upload: `python tools\make_upload.py` (gates on the FULL official check, then writes
  `submissions/submission_trajectory-matching.json`). `python tools\polish_official.py` re-centres DV2 on an rtol 2.5e-14
  propagation (ESA integrates at 1e-16) before upload.

The old caches, libraries and `submission_advanced.json` (515,131.4 kg) are README-model results and
are kept only as starting points; any new library build or refine now runs in the official model.

### Result (2026-12-01): 516,478.9 kg, 400 transfers, passes the full official check

| Step | Official-model score |
|---|---|
| Re-converge the 400 old selections (13 min, 343 succeed) + match | 441,697.5 kg (343 transfers) |
| + ~4,800 of the old pool variants, re-match | 499,351.3 kg (378) |
| + whole old pool (8,429 of 9,684 Pareto variants re-converged, 87 %), re-match | **516,479.0 kg (400)**, LP bound 516,511.8 |
| `polish_official.py` (DV2 re-centred on the 2.5e-14 arc) | 516,478.9 kg |

Upload file: `submissions/submission_trajectory-matching.json` (problem `trajectory-matching`), written
by `tools/make_upload.py` after the full official check passed on all 400 (Earth check exact to
~1e-12; no impacts; Moon deviation ≤ 4.2e-7 at the converged tolerance; unique e/l/d).
Snapshot: `data/processed/official/backup_20261201_516k/` (upload file, submission, pool, code zip).

Integration-accuracy check: on the most sensitive arcs the Moon-check deviation converges ~10× per
decade of rtol (1e-12 → 1e-13 → 5e-14 → 2.5e-14), so the 2.5e-14 result is within ~1e-8 of what
heyoka at 1e-16 should give. Two transfers carry an integrator-independent insertion residual
(e=57→l=360: 4.18e-7; e=246→l=0, near-equatorial target: 3.48e-7), still < 1e-6.

Rebuild / continue:
```powershell
python tools\reconverge_official.py --workers 9 --stages 1,4 --fixed-stages 1   # resumable; skips done tags
python tools\match_lp.py --official --k-l 80 --k-d 60 --dive 300 --apply
python tools\polish_official.py --workers 10
python tools\make_upload.py                      # refuses to write unless the full official check passes
```

Next ideas under the official model: the 1,255 old variants that did not re-converge (and the 22
impacting ones) could be replaced by new library arcs built in the official model
(`main_lowenergy.py library` / `refine`, which now screen impacts through `build_chunk`); the old
session-3 ideas below (GTO virtual round, GEO focus) still apply.

## (History) The local model did not match ESA's official evaluator — every submission up to 515k scores 0

ESA's evaluation code (linked on
https://optimize.esa.int/challenge/spoc-4-luna-tomato-logistics/p/trajectory-matching :
`api.optimize.esa.int/media/problems/spoc-4-luna-tomato-logistics-trajectory-matching-1776442888561.py`)
differs from this repo's model (`config/constants.py`, `src/utils/kepler.py`) in:

1. **Sun mass** `BCP_MU_S = MU_SUN/(MU_MOON+MU_EARTH)` ≈ 328,900.56, not the README's 332,946.05.
2. **Orbit checks in SI** with pykep `ic2par` and GM_earth = 398600435507000.0, GM_moon = 4902800118000.0
   (non-dimensional equivalents GM·T²/L³ ≈ 0.990374 and 0.012182), not 1−μ and μ. Tolerance |Δa|/L, |Δe|, |Δi| < 1e-6.
3. **Impacts:** any crossing of Earth radius (pykep 6378137 m) + 99 km or 1737.4 + 30 km around the Moon
   fails the transfer. Integrator: heyoka Taylor, tol 1e-16. Any failed transfer → whole solution 0.
4. Same as ours: μ, ρ_s, ω_s, L, T; Sun phase ω_s·t with absolute t (t0 + elapsed); t0, T1, T2
   non-dimensional; ΔT = (T1+T2)·T/86400; DV0 after the Earth check; DV1 after T1; DV2 after T1+T2.

`python tools\official_check.py <file>` re-implements the official check (SciPy DOP853 1e-13).
On the 515,131.4 kg file: 400/400 transfers fail the Earth check (|Δa|/L up to 1.1e-3), and the Moon
arrivals are far off under the official Sun mass. Problem id on the platform is
**`trajectory-matching`** (not `advanced`). `tools/make_upload.py` now refuses to write an upload
file unless the official Earth check passes.

To fix: switch the constants and element conversions to the official ones, add the impact spheres,
then re-converge every selected transfer (and rebuild libraries as needed) under the official model.

## How 470k → 515k was reached (plain-language summary, written 2026-12-01)

All figures are under the LOCAL model (see the warning above).

The score per transfer is the mass left after the fuel burn (less ΔV means more tomatoes; about
0.5 kg per m/s on a LEO transfer), capped at (200 − ΔT)·c by how fast the destination can absorb it.

**Session 2, 470,223 → 507,057.5 (+37k): a new way of flying**
1. *Sun-assisted (low-energy) transfers.* The ~5-day direct flights became 60–120-day arcs that
   loop out so the Sun's gravity removes the arrival excess. Mean ΔV per class:
   LEO→ELL 3,466 → 3,131; GEO→ELL 1,391 → 1,246; GTO→ELL 1,064 → 929; LEO→HLO 3,679 → 3,581;
   LEO→LLO 3,821 → 3,724 m/s.
2. *Burning at the right point.* Departures happen at the Earth orbit's perigee in its own plane,
   and arrivals at the Moon orbit's periapsis. The old 7-variable DE optimiser missed both, by up to
   hundreds of m/s.
3. *Backward shooting from the Moon.* Libraries of ~30k arcs per Moon orbit are traced backwards
   from the periapsis, then Newton-refined onto the Earth orbit. A fast batch integrator makes this
   affordable on a laptop.
4. *Matching over all destinations.* The old `--top-d 60` cut, which capped the network at 361
   transfers, is gone.

**Session 3, 507,057.5 → 515,131.4 (+8k): polishing (details in the attempt log below)**

| Change | Gain (approx., grouped from the attempt log) |
|---|---|
| LP + MILP matcher (`tools/match_lp.py`). Lands within ~7 kg of the LP bound and placed the 400th transfer. | +1.8k |
| Focused libraries (`le_lib2/`, `le_lib3/`), plus refining the pairs actually in use | +3.5k |
| "Virtual" pairs: screened estimates enter the LP, and only the picks get refined | +0.4k |
| Shorter (30–62 d) HLO transfers. 71 of them go to destinations with c ≈ 7.5 kg/d, where time costs mass. | +1.3k |
| ≤ 3-day direct transfers for the 39 destinations with c < 5 (only time matters there) | +0.3k |
| More GTO/GEO pairs and focused GEO libraries (`le_lib_geo/`) | +0.7k |

The last attempts gave only +50 to +300 kg each. The physics ceiling is about 547k.

## Best under the LOCAL model: 515,131.4 kg (session 3, stopped by the user)

`data/processed/submission_advanced.json`: validator-feasible, 400 transfers, unique e/l/d, all
robust at 1e-13 (worst deviation 5.0e-7). Snapshots: `data/processed/backup_20261129_515k/` holds the
submission and all trajectory caches. `data/processed/backup_20261201_final/` holds the submission,
this file, and `code_snapshot.zip` (81 files: all scripts, src, config, tests, tools; no libraries).
There is no git, so this zip is the only copy of the code as it stood.
Session 3 went 507,057.5 → 515,131.4 (+8,074 kg). The 600k goal was dropped: it is above the
physics ceiling (below). Re-match any time with
`python tools\match_lp.py --k-l 80 --k-d 60 --dive 500 --apply` (writes only if better), then
`python tools\verify.py`.

Next ideas, if resumed (each was still giving +50–300 kg per attempt):
* GTO virtual round now that every elliptic orbit has a `le_lib2` library
  (`tools/virtual_match.py --with-gto --lib3 --hm`; the last build of the 23 missing ones was
  interrupted, so rerun `tools/build_extra_lib.py --out data\processed\le_lib2 --moon-ids <ids>`,
  which skips existing files).
* More GEO pairs: `tools/gtogeo/screen_geo_focus.py` + `run_geo_focus.py` (screen optimum ~1,156
  vs current mean 1,182 m/s).
* Not worth it: mid-course DV1 (`tools/dv1_test.py`, optimiser drives it to 0), ToF > 125 d,
  projected-gradient polishing (~1 m/s).

## Session 3 (600k goal) — running notes

* **Physics ceiling:** with optimal e↔l assignment, departures at C3 = −2.04 km²/s² (apogee at the
  Moon) and arrivals 50 m/s below escape speed, the total is ~547k (`tools/slack.py` for per-transfer
  slack). Even C3 = −3.0 / −150 m/s gives only ~585k. 600k is not reachable in this model.
* **508,854.7 kg, 400 transfers** (verified, all robust at 1e-13): `python tools\match_lp.py --k-l 80
  --k-d 60 --dive 600 --apply` — LP over (variant, destination) columns, fix the integral part, exact
  MILP on the rest. Lands within ~7 kg of the LP bound and placed the 400th transfer. Snapshot:
  `data/processed/backup_20261129_508k/`. Use this instead of `main_advanced.py --match-only`.
* Focused extra libraries (`tools/build_extra_lib.py`, 60k arcs, dvx −50…60 m/s, → `le_lib2/`)
  gave −4/−31/−30 m/s on 3 test pairs. Refine with `--extra-lib-dir data\processed\le_lib2
  --out data\processed\trajectories_le2.json` (never run two refines on the same `--out`).
* Projected-gradient descent on the solution manifold (`src/solvers/pgrad.py`) gains only ~1 m/s:
  stored variants are at local optima; gains need new branches (denser libraries).

### Attempt log (saved score after each LP dive; stop rule = 10 in a row without progress)

| # | What | Saved score |
|---|---|---|
| 1 | Deep re-refine of selected LEO pairs (k=10): ~1.7 m/s per pair, stopped early | (folded in) |
| 2 | MILP over the pool (stalls at root; MIP start = current) | 507,060.2 |
| 3 | LP dive matcher (`tools/match_lp.py --dive`), 400th transfer placed | 508,854.7 |
| 4 | Focused libraries `le_lib2/` (60k arcs, dvx −50…60, 120 d) + refine ELL/LLO/HLO (`trajectories_le2/3/4.json`), GEO long (`run_geo_long.py`) | 511,486.9 |
| 5 | "Virtual" pairs: screened estimates as variants in the LP (`tools/virtual_match.py`), refine the new pairs it picks (`le5`, `le6`) | 511,884.3 |
| 6 | `le_lib3/` (seed 2, ToF ≤ 160 d) + refine (`le7`): ~2 m/s; 125–165 d variants are worse than ~100 d | 512,782.7 |
| 7 | Plane-aware screening for node-mode (i < 3°) Earth orbits (`score_passes`), equatorial pairs (`le8`) | (in 8) |
| 8 | GTO pairs refined with focused libraries (GTO perigee is in the LEO pass window) (`le9`), virtual round with GTO (`le10`) | 512,756.4 |
| 9 | More GEO long pairs (`run_geo_long.py 8 3 8`) | 512,862.3 |
| 10 | HLO medium-ToF libraries `le_lib_hm/`, `le_lib_hm2/` (dvx 40…220, ToF ≤ 62 d) + refine in 30–62 d windows (`le11`, `le12`, `le14`). 71 HLO transfers sit at c ≈ 7.5 kg/d, so lower ToF at equal DV raises their cap | 514,183.1 |
| 11 | Fast (≤ 3 d) direct transfers for the 39 poor-destination slots (old optimiser, `data/processed/fast/trajectories_fast.json`), virtual round 6 | 514,521.3 |
| 12 | GTO second-seed library `le_lib2b/`, `le_lib_hm3/`, virtual round 7 (`le17`–`le20`) | 514,718.8 |
| 13 | Mid-course DV1 test: no gain (only no-progress attempt) | — |
| 14 | GEO focused libraries `le_lib_geo/` (perigee window 0.100–0.120 nd, all 150 elliptic orbits), solved with the fork's solver (`tools/gtogeo/run_geo_focus.py`, node-mode fallback) | 515,131.4 |

Structure now: 39 destinations have c < 5 for every Moon orbit (37 LLO + 2 HLO use them, capped at
(200 − ToF)·c ≈ 680 kg, ToF median 4 d); 71 HLO at c ≈ 5–12; everything else at c ≥ 12 and uncapped.

## Previous best: 507,057.5 kg

`data/processed/submission_advanced.json` passes the project validator: feasible, 399 transfers,
unique e/l/d, t0+T1+T2 ≤ 200 d. All 399 transfers stay within the 1e-6 a/e/i tolerance when
re-propagated at rtol 1e-13 (worst deviation 5.0e-7). The start of this session was 470,223 kg.
Snapshot of everything behind it: `data/processed/backup_20261129_507k/`.
Pre-session state: `data/processed/backup_20261128/`.

| Class | Transfers | Mass [kg] | Mean ΔV [m/s] (min–max) | Start of session |
|---|---|---|---|---|
| GEO→ELL | 20 | 56,456 | 1,246 (1,219–1,277) | 1,391 |
| GTO→ELL | 21 | 66,928 | 929 (897–1,009) | 1,064 |
| LEO→ELL | 109 | 140,756 | 3,131 (2,958–4,062) | 3,466 |
| LEO→HLO | 100 | 103,353 | 3,581 (3,339–3,897) | 3,679 |
| LEO→LLO | 149 | 139,564 | 3,724 (3,454–4,407) | 3,821 |

* 50 transfers are capped by capacity (7.4k kg lost). Most of that is structural: 39 destinations
  have c < 3.5 kg/day for every Moon orbit, yet 399 transfers need 399 distinct destinations.
* Unused: Earth orbit 239 and Moon orbit 78. A 400th transfer needs a pair (e, l) for that leftover.
* ToF: 51 transfers ≤ 25 d, 109 at 25–60 d, 239 > 60 d (median ~80 d, max 120.5 d).

## How to verify / rebuild

```powershell
python tools\verify.py                                   # validator + uniqueness + 1e-13 robustness of the submission
python main_advanced.py --match-only --match-seconds 300 # re-match all caches; writes only if better
```

`main_advanced.py --match-only` merges three caches: `trajectories.json` (old pipeline, "base"),
`trajectories_le.json` (LEO low-energy variants) and `trajectories_gtogeo.json` (GTO/GEO variants,
keys `"e,l"` or `"e,l#k"`). Per (e, l) it keeps the (ΔV, ToF) Pareto front, then runs the
alternating-assignment matcher over all 400 destinations, warm-started from the current submission.

## Pipeline (what exists)

| Piece | File |
|---|---|
| Batch BCP integrator (adaptive DOP853, Sundman transform, ~0.2 ms per 10-d arc) | `src/physics/batch_propagator.py` |
| Low-energy backward shooting: library, screening, batch Newton (node mode < 3°, backtracking), dvx descent, exact 1e-12 build + 1e-13 robustness | `src/solvers/lowenergy.py` |
| LEO driver: `library` (per Moon orbit) / `refine` (per selected pair) | `main_lowenergy.py` |
| Matcher: alternating exact e↔l / l↔d assignments | `src/solvers/assignment_matching.py` |
| GTO/GEO work (done in a forked session) — scripts, logs, libraries | `tools/gtogeo/` (`run_gtogeo.py`, `run_gtogeo_p3.py`, `run_gto_long.py`, `gtogeo_store.py`, `libs/` 40-d × 150 ELL, `libs_long/` 100-d × 50) |
| LEO libraries (30k arcs, ToF ≤ 120 d, all 400 Moon orbits) | `data/processed/le_lib/lib_<l>.npz`, `summ_<l>.npy` |
| Analysis helpers (run from repo root) | `tools/analyze.py` (class breakdown), `tools/compare.py` (LE vs old per pair), `tools/ltl_analysis.py` |

`trajectories_le_tried.json` lists the (e, l) pairs already refined; `refine` skips them unless
`--retry` is passed.

## Next steps, roughly ordered by expected gain

1. **LEO→LLO is the weakest class** (mean 3,724, worst 4,407 m/s; some selected pairs are still
   old "base" entries). Refine the selected LEO→LLO pairs, and alternatives for every e whose
   selected ΔV is > 3,800: `--pairs` with `--retry --k-per-bucket 10 --build-per-pair 3`, with
   descent left on. ~0.5 kg per m/s per LEO transfer.
2. **Deep refine of every selected pair.** Write the matched (e, l) list to a JSON file and run
   `python main_lowenergy.py refine --pairs <file> --retry --k-per-bucket 10 --build-per-pair 3 --workers 10`.
   Descent alone gave 4–9 m/s per pair in tests; more candidates often give 10–30 m/s.
3. **Bigger libraries.** The fork measured 100k arcs vs 30k at about −20 m/s for the same pair.
   `python main_lowenergy.py library --n 100000 --force --moon-ids <ids>` for the Moon orbits the
   matcher uses (about 3× the hour-long cost per orbit).
4. **More pair diversity:** `refine --assignments 8 --seed 1` (new noise means new pairs), so the
   matcher has more l options per e. This also helps place the 400th transfer (+~0.7k kg).
5. **GEO long ToF:** the fork found ~20–30 m/s per GEO at 50–90 d (e.g. e=270: 1,202 at 70 d
   vs 1,232 at 32 d), about +0.5k kg. Use `tools/gtogeo/run_gto_long.py` adapted to GEO ids 260–279.
6. **Matcher polish:** longer runs (`--match-seconds 900`), or a MILP restricted to a neighbourhood
   of the current solution. The alternating matcher came within 0.1% of the old exact MILP on the
   old pool.

## Key facts learned

* The low-energy edge for short (≤ 30 d) LEO transfers is an arrival excess of
  dvx ≈ 110–130 m/s (LLO/ELL) and ≈ 145 m/s (HLO). Lower energies don't reach LEO directly.
  With ToF 60–120 d, dvx ≈ 50 (LLO) and ≈ −35 (ELL, exterior) are reachable, about 100 m/s cheaper.
* Long ToF only pays where capacity allows: m_d = min(m_l, (200 − ΔT)·c_ld). Elliptic Moon
  orbits all have a destination with c ≥ 27; HLO orbits top out at c ≈ 17.
* The old `--top-d 60` destination cut capped the network at 361 transfers. Always match over
  all destinations, which is the default now.
* Arrivals must be at the Moon orbit's periapsis, and departures at the Earth orbit's perigee in
  its plane. The old 7-variable DE optimiser missed both (up to hundreds of m/s).

## Caveats

* Long arcs (median ~80 d) are more sensitive than the old ~5-d arcs to model assumptions not
  confirmed against ESA's scorer: Sun phase θ₀ = 0 at t = 0, the Simó BCP form, and the ΔT
  definition. All transfers pass a 1e-13 re-propagation, but not an independent official check.
* `tests/test_bcp.py::test_udp_chunk_validates` fails only because `pygmo` isn't installed; the
  other 28 tests pass.
* There's no git repository (and git isn't installed), so progress is saved only as these files
  and backups.
* Compute used: laptop i5-1345U, 12 threads, no numba/pygmo/C compiler. The batch integrator is
  what makes the low-energy search affordable.
