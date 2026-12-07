"""Rocket-equation and capacity-limited delivered mass."""

from __future__ import annotations

from typing import Literal

import numpy as np

from config.constants import G0, HORIZON_DAYS, ISP, M_DRY, M_WET, V_STAR, nd_to_days

TimeMode = Literal["duration", "arrival"]


def total_dv_nd(dv0: np.ndarray, dv1: np.ndarray, dv2: np.ndarray) -> float:
    """Sum of impulse magnitudes (non-dimensional)."""
    return float(np.linalg.norm(dv0) + np.linalg.norm(dv1) + np.linalg.norm(dv2))


def landed_mass(dv_tot_mps: float, m_wet: float = M_WET, m_dry: float = M_DRY) -> float:
    """``m_l = m_w * exp(-DV / (Isp g0)) - m_dry`` [kg] (may be negative)."""
    return m_wet * np.exp(-dv_tot_mps / (ISP * G0)) - m_dry


def delivered_mass(dv_tot_mps: float, delta_t_days: float, c_ld: float) -> float:
    """``m_d = min(m_l, (200 - DT) * c_ld)``, floored at zero [kg]."""
    ml = landed_mass(dv_tot_mps)
    cap = (HORIZON_DAYS - delta_t_days) * c_ld
    return float(max(0.0, min(ml, cap)))


def transfer_delta_t_days(t0: float, t1: float, t2: float, mode: TimeMode = "duration") -> float:
    """Time used in the capacity term.

    ``"duration"``: DT = T1 + T2 (transfer time, as stated in the project spec).
    ``"arrival"``:  DT = t0 + T1 + T2 (arrival epoch) — switch if the official
    scoring measures remaining days from arrival.
    """
    nd = t1 + t2 if mode == "duration" else t0 + t1 + t2
    return float(nd_to_days(nd))


def delivered_mass_from_chunk(
    t0: float,
    dv0: np.ndarray,
    dv1: np.ndarray,
    dv2: np.ndarray,
    t1: float,
    t2: float,
    c_ld: float,
    mode: TimeMode = "duration",
) -> float:
    """Delivered mass for one transfer given non-dimensional inputs."""
    dv_mps = total_dv_nd(dv0, dv1, dv2) * V_STAR
    return delivered_mass(dv_mps, transfer_delta_t_days(t0, t1, t2, mode), c_ld)
