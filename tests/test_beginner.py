import itertools
import json

import pytest

from src.evaluation.validator import check_matching
from src.solvers.beginner_solver import greedy_3dm, selection_vector, solve_3dm
from src.utils.io import Transfer, load_beginner_transfers, make_submission
from src.utils.synthetic import make_beginner_instance


def brute_force(transfers):
    best = 0.0
    n = len(transfers)
    for r in range(n + 1):
        for combo in itertools.combinations(range(n), r):
            sel = [transfers[k] for k in combo]
            if check_matching(sel):
                best = max(best, sum(t.weight for t in sel))
    return best


def test_greedy_is_suboptimal_on_trap():
    # greedy takes the 10 and blocks two 6s
    ts = [Transfer(0, 0, 0, 10), Transfer(0, 1, 1, 6), Transfer(1, 0, 2, 6)]
    assert greedy_3dm(ts).objective == 10
    res = solve_3dm(ts)
    assert res.objective == pytest.approx(12)


@pytest.mark.parametrize("seed", range(5))
def test_ilp_matches_brute_force(seed):
    arr = make_beginner_instance(4, 4, 4, 12, seed=seed)
    ts = [Transfer(int(e), int(l), int(d), float(w)) for e, l, d, w in arr]
    res = solve_3dm(ts)
    assert check_matching([ts[k] for k in res.selected])
    assert res.objective == pytest.approx(brute_force(ts))


def test_cardinality_limit():
    ts = [Transfer(k, k, k, 1.0) for k in range(10)]
    assert len(solve_3dm(ts, max_selected=3).selected) == 3


def test_io_and_submission(tmp_path):
    p = tmp_path / "b.txt"
    p.write_text("# e l d w\n0 1 2 3.5\n1,2,3,4.0\n")
    ts = load_beginner_transfers(p)
    assert ts[1] == Transfer(1, 2, 3, 4.0)
    sub = make_submission(selection_vector(2, [1]), "easy")
    assert sub[0]["challenge"] == "spoc-4-luna-tomato-logistics"
    assert json.loads(json.dumps(sub))[0]["decisionVector"] == [0, 1]


def test_official_moon_orbit_file_units(tmp_path):
    from config.constants import L_STAR
    from src.utils.io import load_orbits
    p = tmp_path / "Moon_orbits.txt"
    p.write_text(
        "# id, SMA (m), Ecc, Incl (rad)\n"
        "0 1.8380006765787878E+06 1.4660933824132317E-07 1.3786784381780079E-6\n"
    )
    a, e, i = load_orbits(p)[0]
    assert a == pytest.approx(1.8380006765787878e6 / L_STAR)
    assert e == pytest.approx(1.4660933824132317e-7) and i == pytest.approx(1.3786784381780079e-6)


@pytest.mark.parametrize("seed", range(5))
def test_grasp_valid_and_near_optimal(seed):
    from src.solvers.grasp import Grasp
    arr = make_beginner_instance(5, 5, 5, 14, seed=seed)
    ts = [Transfer(int(e), int(l), int(d), float(w)) for e, l, d, w in arr]
    r = Grasp(ts).run(time_limit=5, max_iter=50, seed=seed, elite_prob=0.5)
    assert check_matching([ts[k] for k in r.selected])
    assert r.objective == pytest.approx(sum(ts[k].weight for k in r.selected))
    assert r.objective >= greedy_3dm(ts).objective - 1e-9
    assert r.objective == pytest.approx(brute_force(ts))


def test_grasp_beats_greedy_trap():
    from src.solvers.grasp import Grasp
    ts = [Transfer(0, 0, 0, 10), Transfer(0, 1, 1, 6), Transfer(1, 0, 2, 6)]
    assert Grasp(ts).run(max_iter=1).objective == pytest.approx(12)


@pytest.mark.parametrize("mip", [True, False])
def test_grasp_local_search_keeps_feasibility_large(mip):
    from src.solvers.grasp import Grasp
    arr = make_beginner_instance(200, 200, 200, 3000, seed=9)
    ts = [Transfer(int(e), int(l), int(d), float(w)) for e, l, d, w in arr]
    r = Grasp(ts).run(time_limit=3, seed=1, elite_prob=0.8, mip=mip, mip_size=40)
    assert check_matching([ts[k] for k in r.selected])
    assert r.objective == pytest.approx(sum(ts[k].weight for k in r.selected))
    assert r.objective > greedy_3dm(ts).objective


@pytest.mark.parametrize("seed", range(3))
def test_grasp_classic_mode_near_optimal(seed):
    from src.solvers.grasp import Grasp
    arr = make_beginner_instance(5, 5, 5, 14, seed=seed)
    ts = [Transfer(int(e), int(l), int(d), float(w)) for e, l, d, w in arr]
    r = Grasp(ts).run(time_limit=5, max_iter=50, seed=seed, elite_prob=0.5, mip=False)
    assert check_matching([ts[k] for k in r.selected])
    assert r.objective == pytest.approx(brute_force(ts))


def test_grasp_merge_combines_regions():
    from src.solvers.grasp import Grasp
    # two independent greedy traps: each solution fixes a different one
    ts = [Transfer(0, 0, 0, 10), Transfer(0, 1, 1, 6), Transfer(1, 0, 2, 6),
          Transfer(2, 2, 3, 10), Transfer(2, 3, 4, 6), Transfer(3, 2, 5, 6)]
    g = Grasp(ts)
    merged = g.merge([[1, 2, 3], [0, 4, 5]])
    assert check_matching([ts[k] for k in merged])
    assert g.objective(merged) == pytest.approx(24)
    assert g.merge([[1, 2, 3]]) == [1, 2, 3]
