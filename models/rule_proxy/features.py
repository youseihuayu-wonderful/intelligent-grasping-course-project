"""The pre-registered grip-margin feature (protocols/rule_proxy_v1.json, "rule").

grip_margin_log = ln(sliding_friction * closing_force_n / (mass_kg * 9.81))

Commanded friction capacity of the grip relative to object weight. This is a
command-based heuristic, not a measured contact-force law or a safety guarantee.
"""
from __future__ import annotations

import numpy as np

G_M_S2 = 9.81
RAW_INPUTS = ("sliding_friction", "closing_force_n", "mass_kg")
FEATURE_NAME = "grip_margin_log"


def grip_margin_log(rows) -> np.ndarray:
    """Map approved feature dictionaries to a (n, 1) array of grip_margin_log.

    The three raw physical inputs must be finite and strictly positive. The
    derived value may be zero or negative but must be finite. Any violation
    raises ValueError, which fails the run (plan: assumptions_and_limits).
    """
    raw = np.asarray([[float(row[name]) for name in RAW_INPUTS] for row in rows], dtype=float)
    if raw.ndim != 2 or raw.shape[1] != len(RAW_INPUTS) or raw.shape[0] == 0:
        raise ValueError("Expected a nonempty list of feature dictionaries")
    if not np.isfinite(raw).all() or (raw <= 0).any():
        raise ValueError(f"{', '.join(RAW_INPUTS)} must all be finite and strictly positive")
    friction, force, mass = raw.T
    value = np.log(friction * force / (mass * G_M_S2))
    if not np.isfinite(value).all():
        raise ValueError(f"{FEATURE_NAME} produced a non-finite value")
    return value.reshape(-1, 1)