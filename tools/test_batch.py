import sys, time
import numpy as np
sys.path.insert(0, ".")
from scipy.integrate import solve_ivp
from config.constants import velocity_to_nd, days_to_nd
from src.physics.bcp_model import bcp_rhs
from src.physics.batch_propagator import propagate_batch
from src.solvers.backward_shooting import BackwardShootingUDP
from src.utils.kepler import moon_inertial_to_rotating
from src.utils.io import load_orbits

earth = load_orbits("data/raw/Earth_orbits.txt"); moon = load_orbits("data/raw/Moon_orbits.txt")
rng = np.random.default_rng(1)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
udp = BackwardShootingUDP(100, 1, earth[100], moon[1])
Y0 = np.empty((7, N))
for k in range(N):
    vinf = velocity_to_nd(rng.uniform(0, 1000))
    st = udp.periapsis_state(vinf, rng.uniform(0, 2 * np.pi), rng.uniform(-1, 1), rng.uniform(0, 2), udp.rp_l)
    Y0[:6, k] = moon_inertial_to_rotating(st)
    Y0[6, k] = rng.uniform(0, 7)
T = days_to_nd(10.0)
for rtol in (1e-9, 1e-10, 1e-11):
    t = time.perf_counter()
    Yf, status, passes = propagate_batch(Y0, Y0[6] - T, -1.0, rtol=rtol, atol=rtol * 1e-2, record_perigee=True, perigee_rmax=0.05)
    dt = time.perf_counter() - t
    errs = []
    for k in range(min(N, 25)):
        sol = solve_ivp(bcp_rhs, (Y0[6, k], Yf[6, k]), Y0[:6, k], method="DOP853", rtol=1e-13, atol=1e-13, vectorized=True)
        errs.append(np.linalg.norm(sol.y[:3, -1] - Yf[:3, k]))
    print(f"rtol {rtol:g}: {dt:.2f}s for {N} arcs ({dt / N * 1e3:.2f} ms/arc); status {np.bincount(status, minlength=5)}; "
          f"pos err median {np.median(errs):.2e} max {np.max(errs):.2e}; passes {passes.count}")
# scipy timing for reference
t = time.perf_counter()
for k in range(10):
    solve_ivp(bcp_rhs, (Y0[6, k], Y0[6, k] - T), Y0[:6, k], method="DOP853", rtol=1e-10, atol=1e-10, vectorized=True)
print("scipy 1e-10 ms/arc", (time.perf_counter() - t) / 10 * 1e3)
