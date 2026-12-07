import numpy as np
import pytest

from config.constants import (
    CHUNK_SIZE,
    DECISION_VECTOR_LENGTH,
    MU,
    MU_EARTH,
    MU_MOON,
    V_STAR,
    days_to_nd,
    nd_to_days,
)
from src.evaluation.mass_calculator import delivered_mass, landed_mass
from src.evaluation.validator import evaluate_chunk, evaluate_decision_vector
from src.physics.bcp_model import bcp_rhs, cr3bp_rhs, jacobi_constant_cr3bp
from src.physics.propagator import propagate
from src.solvers.trajectory_opt import SingleTransferUDP
from src.utils.io import build_decision_vector, empty_decision_vector
from src.utils.kepler import (
    OrbitalElements,
    best_insertion_dv,
    earth_aei,
    earth_inertial_to_rotating,
    elements_to_state,
    insertion_velocities,
    moon_aei,
    moon_inertial_to_rotating,
    rotating_to_earth_inertial,
    state_to_aei,
)


def test_units_roundtrip():
    assert nd_to_days(days_to_nd(123.4)) == pytest.approx(123.4)
    assert V_STAR == pytest.approx(1023.2, rel=1e-3)


def test_rhs_vectorised_matches_scalar():
    rng = np.random.default_rng(0)
    S = rng.normal(size=(6, 5)) * 0.3 + np.array([[0.5], [0.2], [0.05], [0], [0], [0]])
    vec = bcp_rhs(1.3, S)
    for k in range(5):
        np.testing.assert_allclose(vec[:, k], bcp_rhs(1.3, S[:, k]), rtol=1e-14)


def test_l1_equilibrium_cr3bp():
    # Solve x - (1-mu)(x+mu)/|x+mu|^3 - mu(x-1+mu)/|x-1+mu|^3 = 0 near L1
    from scipy.optimize import brentq
    f = lambda x: x - (1 - MU) * (x + MU) / abs(x + MU) ** 3 - MU * (x - 1 + MU) / abs(x - 1 + MU) ** 3
    xl1 = brentq(f, 0.7, 0.95)
    acc = cr3bp_rhs(0.0, np.array([xl1, 0, 0, 0, 0, 0]))
    assert np.max(np.abs(acc)) < 1e-12


def test_jacobi_conserved_cr3bp():
    s0 = np.array([0.8, 0.0, 0.05, 0.0, 0.3, 0.0])
    res = propagate(s0, 0.0, 3.0, rhs=cr3bp_rhs)
    assert res.success
    assert jacobi_constant_cr3bp(res.final) == pytest.approx(jacobi_constant_cr3bp(s0), abs=1e-9)


def test_sun_perturbation_is_small_but_nonzero():
    s0 = np.array([0.8, 0.0, 0.05, 0.0, 0.3, 0.0])
    a = propagate(s0, 0.0, 1.0, rhs=cr3bp_rhs).final
    b = propagate(s0, 0.0, 1.0).final
    d = np.linalg.norm(a - b)
    assert 1e-6 < d < 0.1


def test_elements_roundtrip():
    el = OrbitalElements(0.05, 0.3, 0.7, 1.0, 2.0, 0.5)
    s = elements_to_state(el, MU_EARTH)
    a, e, i = state_to_aei(s, MU_EARTH)
    assert (a, e, i) == pytest.approx((0.05, 0.3, 0.7), abs=1e-12)
    rot = earth_inertial_to_rotating(s)
    np.testing.assert_allclose(rotating_to_earth_inertial(rot), s, atol=1e-14)
    assert earth_aei(rot) == pytest.approx((0.05, 0.3, 0.7), abs=1e-12)


def test_insertion_hits_target():
    rng = np.random.default_rng(3)
    target = (0.008, 0.2, 1.0)
    for _ in range(20):
        r = rng.normal(size=3)
        r *= 0.0085 / np.linalg.norm(r)
        for v in insertion_velocities(r, *target, MU_MOON):
            assert state_to_aei(np.r_[r, v], MU_MOON) == pytest.approx(target, abs=1e-10)
    # arrival state in rotating frame -> best DV -> on target orbit
    s_rot = moon_inertial_to_rotating(np.r_[r, 0.1 * rng.normal(size=3)])
    out = best_insertion_dv(s_rot, *target)
    if out is not None:
        s2 = s_rot.copy()
        s2[3:] += out[0]
        assert moon_aei(s2) == pytest.approx(target, abs=1e-10)


def test_mass_formula():
    assert landed_mass(0.0) == pytest.approx(4500.0)
    assert delivered_mass(0.0, 190.0, 10.0) == pytest.approx(100.0)
    assert delivered_mass(1e5, 10.0, 10.0) == 0.0


def test_decision_vector_layout():
    x = empty_decision_vector()
    assert x.size == DECISION_VECTOR_LENGTH and np.all(x[::CHUNK_SIZE] == -1)
    with pytest.raises(ValueError):
        build_decision_vector([np.zeros(5)])


def test_validator_on_constructed_ballistic_transfer():
    """Back-propagate from a lunar orbit, define the Earth orbit from where it lands."""
    from config.constants import IDX_T1
    from src.physics.propagator import propagate
    moon_el = OrbitalElements(0.01, 0.3, 0.6, 0.3, 0.2, 0.1)
    s_arr = moon_inertial_to_rotating(elements_to_state(moon_el, MU_MOON))
    t1, t2 = 0.05, 0.05
    s0 = propagate(s_arr, t1 + t2, -(t1 + t2)).final
    earth = {3: earth_aei(s0)}
    moon = {5: (0.01, 0.3, 0.6)}
    ltl = {(5, 7): 25.0}
    chunk = np.concatenate([[3, 5, 7, 0.0], s0, np.zeros(9), [t1, t2]])
    rep = evaluate_chunk(0, chunk, earth, moon, ltl)
    assert rep.feasible, rep.errors
    assert rep.mass == pytest.approx(min(4500.0, (200 - nd_to_days(t1 + t2)) * 25.0))
    # perturbing the arrival orbit breaks feasibility
    bad = chunk.copy()
    bad[IDX_T1] += 1e-3
    assert not evaluate_chunk(0, bad, earth, moon, ltl).feasible
    # duplicate ids are rejected at vector level
    ev = evaluate_decision_vector(build_decision_vector([chunk, chunk]), earth, moon, ltl)
    assert not ev.feasible and ev.global_errors


def test_udp_chunk_validates():
    """UDP warm-started on a known ballistic arc yields a chunk the validator accepts."""
    pytest.importorskip("pygmo")  # optional dependency (only the original SADE optimiser uses it)
    from src.utils.kepler import state_to_elements
    moon_el = OrbitalElements(0.01, 0.3, 0.6, 0.3, 0.2, 0.1)
    s_arr = moon_inertial_to_rotating(elements_to_state(moon_el, MU_MOON))
    t1, t2 = 0.05, 0.05
    s0 = propagate(s_arr, t1 + t2, -(t1 + t2)).final
    el = state_to_elements(rotating_to_earth_inertial(s0), MU_EARTH)
    earth = {0: el[:3]}
    moon = {0: (0.01, 0.3, 0.6)}
    ltl = {(0, 0): 20.0}
    udp = SingleTransferUDP(0, 0, 0, earth[0], moon[0], 20.0)
    x = np.r_[0.0, el.raan, el.argp, el.nu, np.zeros(6), t1, t2]
    np.testing.assert_allclose(udp.departure_state(*x[1:4]), s0, atol=1e-10)
    sol = udp.to_solution(x)
    assert sol is not None and sol.dv_mps < 1e-3
    rep = evaluate_chunk(0, sol.chunk, earth, moon, ltl)
    assert rep.feasible, rep.errors
    ev = evaluate_decision_vector(build_decision_vector([sol.chunk]), earth, moon, ltl)
    assert ev.feasible and ev.total_mass == pytest.approx(sol.mass)
    # short optimisation run from this warm start must not get worse
    from src.solvers.trajectory_opt import optimise_transfer
    best = optimise_transfer(udp, pop_size=10, generations=3, x0=x, local_refine=False)
    assert best is not None and best.mass >= sol.mass - 1e-6


def test_network_selection_end_to_end(tmp_path):
    """Ballistic arc -> expand over destinations -> 3DM -> decision vector -> validator -> JSON."""
    import json

    from src.solvers.network_matching import expand_destinations, select_network
    from src.solvers.trajectory_opt import TransferSolution
    from src.utils.io import write_submission
    moon_el = OrbitalElements(0.01, 0.3, 0.6, 0.3, 0.2, 0.1)
    s_arr = moon_inertial_to_rotating(elements_to_state(moon_el, MU_MOON))
    s0 = propagate(s_arr, 0.1, -0.1).final
    earth = {0: earth_aei(s0)}
    moon = {0: (0.01, 0.3, 0.6)}
    ltl = {(0, 0): 10.0, (0, 1): 30.0}
    chunk = np.concatenate([[0, 0, -1, 0.0], s0, np.zeros(9), [0.05, 0.05]])
    cands = expand_destinations([TransferSolution(0, 0, -1, chunk, 0, 0, np.empty(0))], ltl)
    assert len(cands) == 2
    x, res = select_network(cands)
    assert len(res.selected) == 1 and cands[res.selected[0]].transfer.d == 1  # higher capacity wins
    ev = evaluate_decision_vector(x, earth, moon, ltl)
    assert ev.feasible and ev.total_mass == pytest.approx(res.objective)
    out = write_submission(tmp_path / "s.json", x, "advanced")
    sub = json.loads(out.read_text())
    assert len(sub[0]["decisionVector"]) == DECISION_VECTOR_LENGTH
    assert sub[0]["decisionVector"][CHUNK_SIZE] == -1


@pytest.mark.skipif(not __import__("pathlib").Path("data/raw/Earth_orbits.txt").exists(),
                    reason="official orbit files not present")
def test_backward_shot_on_official_orbits_validates():
    """Known GTO(281) -> elliptic LLO(293) decision finalizes into a chunk that passes the validator.

    The same 7 backward-shooting variables gave 1425.1 m/s under the README Sun mass; with the
    official evaluator's Sun mass (2026-12-01) the backward arc changes and finalize gives ~1922.6 m/s."""
    from src.solvers.backward_shooting import BackwardShootingUDP
    from src.utils.io import load_orbits
    E, M = load_orbits("data/raw/Earth_orbits.txt"), load_orbits("data/raw/Moon_orbits.txt")
    x = [5.973208999432455, 0.7811890308495516, 4.217900513364047, -0.6265463746283373,
         0.8653324331703711, 0.045674302701605635, 0.019718781268219666]
    udp = BackwardShootingUDP(281, 293, E[281], M[293], d_id=0)
    res = udp.finalize(np.asarray(x))
    assert res.chunk is not None and res.dv_mps == pytest.approx(1922.6, abs=1.0)
    ltl = {(293, 0): 50.0}
    rep = evaluate_chunk(0, res.chunk, E, M, ltl)
    assert rep.feasible, rep.errors
