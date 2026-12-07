"""Experiment: does a mid-course impulse DV1 lower the total DV of long low-energy transfers?

Backward arc from the Moon orbit's periapsis (library parameters P = tarr, dvx, lon, slat, branch),
a velocity kick DV1 at t_k = tarr - s (s = fraction of the transfer time), then backward to the
Earth perigee pass. SLSQP over (tarr, dvx, lon, slat, DV1) with rp = rp_E and i = i_E as equality
constraints, cost = DV0(eps, i) + DV2(dvx) + |DV1|. Finite differences are done in one batch.

    python tools\\dv1_test.py [n_pairs] [fraction]
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from config.constants import V_STAR  # noqa: E402
from src.physics.batch_propagator import conic_elements, earth_inertial, propagate_batch  # noqa: E402
from src.solvers.lowenergy import MU_E, arrival_states, earth_peri, moon_peri, newton_refine  # noqa: E402
from src.utils.io import load_orbits  # noqa: E402

SC = np.array([1e-2, 1e-3, 1e-2, 1e-2, 1e-3, 1e-3, 1e-3])  # scaled variable units (~1 m/s for velocities)
H = 1e-6  # finite-difference step in scaled units


def passes_dv1(l_aei, Z, branch, s_back, t_ref, window=0.6):
    """Z: (N, 7) unscaled (tarr, dvx, lon, slat, dv1x, dv1y, dv1z). Returns rp, inc, eps, tp (N,)."""
    n = Z.shape[0]
    Y0 = arrival_states(l_aei, Z[:, 0], Z[:, 1], Z[:, 2], Z[:, 3], np.full(n, branch))
    Y1, st1, _ = propagate_batch(Y0, Z[:, 0] - s_back, -1.0, rtol=1e-11, atol=1e-13, r_moon_stop=0.0045, r_far_stop=8.0)
    Y1 = Y1.copy()
    Y1[3:6] -= Z[:, 4:7].T  # forward kick DV1 at t_k: v(t_k-) = v(t_k+) - DV1
    _, _, P = propagate_batch(Y1, np.full(n, t_ref - window), -1.0, rtol=1e-11, atol=1e-13, record_perigee=True,
                              perigee_rmax=0.2, r_moon_stop=0.0045, r_far_stop=8.0)
    rp, inc, eps, tp = (np.full(n, np.nan) for _ in range(4))
    if P.count:
        r, v = earth_inertial(P.state)
        el = conic_elements(r, v, MU_E)
        dt = np.abs(P.state[:, 6] - t_ref)
        for j in range(n):
            m = np.nonzero((P.traj == j) & (dt < window))[0]
            if m.size and st1[j] == 0:
                q = m[np.argmin(dt[m])]
                rp[j], inc[j], eps[j], tp[j] = el["rp"][q], el["i"][q], el["eps"][q], P.state[q, 6]
    return rp, inc, eps, tp


def run_pair(e, l, rec, earth, moon, frac):
    ea, la = earth[e], moon[l]
    rpE, vE = earth_peri(ea)
    _, vperi, vesc = moon_peri(la)
    P0 = np.array(rec["x"][:5])[None, :]
    tof = rec["chunk"][19] + rec["chunk"][20]
    tp0 = np.array([P0[0, 0] - tof])
    P, tp, rp, inc, eps, conv = newton_refine(la, P0, tp0, np.array([rpE]), np.array([ea[2]]))
    if not conv[0]:
        return None
    branch = P[0, 4]
    s_back = frac * tof
    t_ref = float(tp[0])

    def cost_of(Z, epsv, incv):
        va = np.sqrt(np.maximum(2 * (epsv + MU_E / rpE), 0))
        d0 = np.sqrt((va - vE) ** 2 + 2 * va * vE * (1 - np.cos(incv - ea[2])))
        return (d0 + vesc + Z[:, 1] - vperi + np.sqrt(np.sum(Z[:, 4:7] ** 2, axis=1) + (0.05 / V_STAR) ** 2)) * V_STAR

    cache = {}

    def evalz(zs):
        key = tuple(np.round(zs, 12))
        if key in cache:
            return cache[key]
        Zs = np.repeat(zs[None, :], 8, axis=0)
        for k in range(7):
            Zs[k + 1, k] += H
        Z = Zs * SC
        r_, i_, e_, t_ = passes_dv1(la, Z, branch, s_back, t_ref)
        c = cost_of(Z, e_, i_)
        g = (c[1:] - c[0]) / H
        cons = np.array([(r_[0] - rpE) / rpE * 1e4, (i_[0] - ea[2]) * 1e3])
        J = np.vstack([(r_[1:] - r_[0]) / rpE * 1e4 / H, (i_[1:] - i_[0]) * 1e3 / H])
        out = (c[0], g, cons, J)
        cache[key] = out
        return out

    z0 = np.concatenate([P[0, :4], np.zeros(3)]) / SC
    z0[4:] = 1e-3  # tiny kick to leave the non-smooth point
    c0 = cost_of(np.concatenate([P[0, :4], np.zeros(3)])[None, :], np.array([eps[0]]), np.array([inc[0]]))[0]
    res = minimize(lambda z: evalz(z)[0], z0, jac=lambda z: evalz(z)[1], method="SLSQP",
                   constraints=[{"type": "eq", "fun": lambda z: evalz(z)[2], "jac": lambda z: evalz(z)[3]}],
                   options={"maxiter": 60, "ftol": 1e-4})
    cf, _, cons, _ = evalz(res.x)
    dv1 = np.linalg.norm(res.x[4:] * SC[4:]) * V_STAR
    return c0, cf, dv1, np.abs(cons).max(), res.nit


def main():
    n_pairs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    frac = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    earth = load_orbits(Path("data/raw/Earth_orbits.txt"))
    moon = load_orbits(Path("data/raw/Moon_orbits.txt"))
    recs = {}
    for f in sorted(Path("data/processed").glob("trajectories_le*.json")):
        if f.stem.endswith("_tried"):
            continue
        for k, v in json.loads(f.read_text()).items():
            recs.setdefault(k, []).extend(v)
    x = np.asarray(json.loads(Path("data/processed/submission_advanced.json").read_text())[0]["decisionVector"]).reshape(400, 21)
    picks = []
    for r in x:
        k = f"{int(r[0])},{int(r[1])}"
        dv = (np.linalg.norm(r[10:13]) + np.linalg.norm(r[16:19])) * V_STAR
        m = [v for v in recs.get(k, []) if abs(v["dv"] - dv) < 0.01 and "x" in v and len(v["x"]) >= 5]
        if m and m[0]["tof_days"] > 60 and int(r[0]) not in (230, *range(260, 300)):
            picks.append((int(r[0]), int(r[1]), m[0]))
    rng = np.random.default_rng(1)
    for i in rng.permutation(len(picks))[:n_pairs]:
        e, l, rec = picks[i]
        t = time.perf_counter()
        out = run_pair(e, l, rec, earth, moon, frac)
        if out is None:
            print(f"e={e} l={l}: no convergence", flush=True)
            continue
        c0, cf, dv1, viol, nit = out
        print(f"e={e:>3} l={l:>3} stored {rec['dv']:.1f}: ballistic est {c0:.1f} -> with DV1 {cf:.1f} "
              f"(DV1 {dv1:.1f} m/s, constraint viol {viol:.1e}, {nit} it)  [{time.perf_counter() - t:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
