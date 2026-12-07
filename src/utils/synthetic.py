"""Synthetic data generators for testing before the official files are available."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from config.constants import L_STAR


def make_beginner_instance(n_e: int, n_l: int, n_d: int, n_transfers: int, seed: int = 0) -> np.ndarray:
    """Random (e, l, d, weight) table with unique triples."""
    rng = np.random.default_rng(seed)
    triples: set[tuple[int, int, int]] = set()
    while len(triples) < n_transfers:
        triples.add((int(rng.integers(n_e)), int(rng.integers(n_l)), int(rng.integers(n_d))))
    rows = [(e, l, d, round(float(rng.uniform(100, 4000)), 3)) for e, l, d in sorted(triples)]
    return np.asarray(rows, float)


def write_beginner_instance(path: str | Path, **kw) -> Path:
    arr = make_beginner_instance(**kw)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, arr, fmt=["%d", "%d", "%d", "%.3f"], header="e l d weight")
    return path


def write_advanced_instance(
    folder: str | Path, n_e: int = 6, n_l: int = 4, n_d: int = 5, seed: int = 0
) -> dict[str, Path]:
    """Write synthetic Earth_orbits.txt, Moon_orbits.txt and LTL.txt (id a e i / l d c)."""
    rng = np.random.default_rng(seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    r_e = 6378e3 / L_STAR
    r_m = 1737e3 / L_STAR
    earth = []
    for k in range(n_e):
        rp = r_e + rng.uniform(300e3, 2000e3) / L_STAR
        ra = rng.uniform(0.3, 0.9)  # high-elliptic orbits reaching toward the Moon
        earth.append((k, (rp + ra) / 2, (ra - rp) / (ra + rp), rng.uniform(0, 0.6)))
    moon = []
    for k in range(n_l):
        rp = r_m + rng.uniform(100e3, 1000e3) / L_STAR
        ra = rp + rng.uniform(0, 8000e3) / L_STAR
        moon.append((k, (rp + ra) / 2, (ra - rp) / (ra + rp), rng.uniform(0, np.pi / 2)))
    ltl = [(l, d, rng.uniform(5, 30)) for l in range(n_l) for d in range(n_d) if rng.random() < 0.7]
    paths = {
        "earth": folder / "Earth_orbits.txt",
        "moon": folder / "Moon_orbits.txt",
        "ltl": folder / "LTL.txt",
    }
    np.savetxt(paths["earth"], earth, fmt=["%d", "%.12f", "%.12f", "%.12f"], header="id a e i")
    np.savetxt(paths["moon"], moon, fmt=["%d", "%.12f", "%.12f", "%.12f"], header="id a e i")
    np.savetxt(paths["ltl"], ltl, fmt=["%d", "%d", "%.6f"], header="l d c_ld")
    return paths
