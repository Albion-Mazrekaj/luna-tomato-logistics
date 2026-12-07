"""File parsers and submission formatting.

The parsers are deliberately tolerant about layout (whitespace / comma / semicolon
separators, optional header lines, optional ID columns) because the official
files should be dropped into ``data/raw`` unchanged. Check the detected layout
printed by ``main_*.py`` against the official file description on first use.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from config.constants import (
    CHALLENGE_ID,
    CHUNK_SIZE,
    DECISION_VECTOR_LENGTH,
    L_STAR,
    MAX_TRANSFERS,
)

_SPLIT = re.compile(r"[,\s;]+")


# --------------------------------------------------------------------------- #
# Generic numeric table reader
# --------------------------------------------------------------------------- #
def read_numeric_table(path: str | Path) -> np.ndarray:
    """Read a numeric table, skipping comments, blank and non-numeric header lines."""
    rows: list[list[float]] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            rows.append([float(t) for t in _SPLIT.split(line) if t])
        except ValueError:
            continue  # header line
    if not rows:
        raise ValueError(f"No numeric rows found in {path}")
    width = max(len(r) for r in rows)
    if any(len(r) != width for r in rows):
        raise ValueError(f"Ragged rows in {path}")
    return np.asarray(rows, dtype=float)


def _looks_like_ids(col: np.ndarray) -> bool:
    return bool(np.all(np.equal(np.mod(col, 1), 0)) and len(np.unique(col)) == len(col))


# --------------------------------------------------------------------------- #
# Beginner track
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Transfer:
    """One candidate transfer (e, l, d) with its delivered weight."""

    e: int
    l: int
    d: int
    weight: float


def load_beginner_transfers(path: str | Path) -> list[Transfer]:
    """Load beginner-track transfers.

    Accepts a text/CSV table with columns ``e l d weight`` or a JSON list of
    4-element lists / dicts with keys ``e, l, d, weight``.
    """
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        out = []
        for row in data:
            if isinstance(row, dict):
                out.append(Transfer(int(row["e"]), int(row["l"]), int(row["d"]), float(row["weight"])))
            else:
                out.append(Transfer(int(row[0]), int(row[1]), int(row[2]), float(row[3])))
        return out
    arr = read_numeric_table(path)
    if arr.shape[1] < 4:
        raise ValueError(f"Expected >=4 columns (e, l, d, weight) in {path}, got {arr.shape[1]}")
    arr = arr[:, -4:] if arr.shape[1] > 4 else arr
    return [Transfer(int(r[0]), int(r[1]), int(r[2]), float(r[3])) for r in arr]


# --------------------------------------------------------------------------- #
# Advanced track
# --------------------------------------------------------------------------- #
def load_orbits(path: str | Path) -> dict[int, tuple[float, float, float]]:
    """Load an orbit file into ``{orbit_id: (a, e, i)}``.

    Layouts supported:
        * ``id a e i [...]`` (first column unique integers)
        * ``a e i [...]``   (IDs assigned from row index, 0-based)
    The official files give SMA in metres (header ``# id, SMA (m), Ecc, Incl (rad)``);
    any SMA > 100 is treated as metres and converted to non-dimensional units
    (the validator checks a on its non-dimensional value).
    Inclinations > 2*pi are assumed to be degrees and converted to radians.
    """
    arr = read_numeric_table(path)
    if arr.shape[1] >= 4 and _looks_like_ids(arr[:, 0]):
        ids, aei = arr[:, 0].astype(int), arr[:, 1:4]
    elif arr.shape[1] >= 3:
        ids, aei = np.arange(arr.shape[0]), arr[:, 0:3]
    else:
        raise ValueError(f"Cannot interpret orbit file {path} with shape {arr.shape}")
    aei = aei.copy()
    if np.nanmax(aei[:, 0]) > 100.0:
        aei[:, 0] = aei[:, 0] / L_STAR
    if np.nanmax(np.abs(aei[:, 2])) > 2 * np.pi:
        aei[:, 2] = np.deg2rad(aei[:, 2])
    return {int(k): (float(a), float(e), float(i)) for k, (a, e, i) in zip(ids, aei)}


def load_ltl(path: str | Path) -> dict[tuple[int, int], float]:
    """Load daily transport capacity ``c_ld`` into ``{(l_id, d_id): c_ld}``.

    Layouts supported:
        * triplets ``l d c_ld`` (one row per pair)
        * dense matrix with rows = Moon orbits ``l`` and columns = destinations ``d``
    """
    arr = read_numeric_table(path)
    if arr.shape[1] == 3 and np.all(np.mod(arr[:, :2], 1) == 0):
        return {(int(l), int(d)): float(c) for l, d, c in arr}
    return {(li, di): float(arr[li, di]) for li in range(arr.shape[0]) for di in range(arr.shape[1])}


# --------------------------------------------------------------------------- #
# Decision vectors & submissions
# --------------------------------------------------------------------------- #
def empty_decision_vector() -> np.ndarray:
    """Decision vector with all 400 slots inactive (``e_id = -1``)."""
    x = np.zeros(DECISION_VECTOR_LENGTH)
    x[::CHUNK_SIZE] = -1.0
    return x


def build_decision_vector(chunks: Sequence[Sequence[float]]) -> np.ndarray:
    """Pack up to 400 active 21-value chunks; remaining slots are inactive."""
    if len(chunks) > MAX_TRANSFERS:
        raise ValueError(f"At most {MAX_TRANSFERS} transfers allowed, got {len(chunks)}")
    x = empty_decision_vector()
    for k, c in enumerate(chunks):
        c = np.asarray(c, float)
        if c.shape != (CHUNK_SIZE,):
            raise ValueError(f"Chunk {k} has shape {c.shape}, expected ({CHUNK_SIZE},)")
        x[k * CHUNK_SIZE:(k + 1) * CHUNK_SIZE] = c
    return x


def split_decision_vector(x: Sequence[float]) -> np.ndarray:
    """Reshape a flat decision vector into ``(400, 21)``."""
    x = np.asarray(x, float)
    if x.size != DECISION_VECTOR_LENGTH:
        raise ValueError(f"Decision vector length {x.size} != {DECISION_VECTOR_LENGTH}")
    return x.reshape(MAX_TRANSFERS, CHUNK_SIZE)


def make_submission(
    decision_vector: Iterable[float], problem: str, challenge: str = CHALLENGE_ID
) -> list[dict]:
    """Return the submission structure expected by the ESA Optimise platform."""
    dv = [float(v) for v in decision_vector]
    for k in range(0, len(dv), CHUNK_SIZE):  # IDs as clean integers
        for j in range(3):
            if k + j < len(dv) and float(dv[k + j]).is_integer():
                dv[k + j] = int(dv[k + j])
    return [{"decisionVector": dv, "problem": problem, "challenge": challenge}]


def write_submission(
    path: str | Path, decision_vector: Iterable[float], problem: str, challenge: str = CHALLENGE_ID
) -> Path:
    """Write a submission JSON file and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(make_submission(decision_vector, problem, challenge)), encoding="utf-8")
    return path
