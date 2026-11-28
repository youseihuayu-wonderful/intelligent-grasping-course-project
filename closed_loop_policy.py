"""Frozen candidate policies for a separate, physically executed grasp study."""
from itertools import product
import math
from numbers import Real
import time

import numpy as np


MODEL_SHA256 = "9f8dfa3244a2a13dec90665f9c0c5ddd0f9284d91bdba457095926c16d5caa47"
POLICIES = ("fixed_slow", "fixed_medium", "fixed_fast", "success_first", "speed_aware")
FEATURE_NAMES = (
    "target", "scale", "mass_kg", "sliding_friction", "x_m", "y_m", "yaw_rad",
    "opening_m", "closing_force_n", "close_trigger_m", "descent_speed_m_s",
)
CONTROL_LEVELS = {
    "descent_speed_m_s": (0.04, 0.10, 0.20),
    "opening_m": (0.04, 0.08),
    "closing_force_n": (2.0, 4.0, 8.0),
    "close_trigger_m": (0.0, 0.01, 0.02),
}
PROBABILITY_THRESHOLD = 0.80


def candidate_controls() -> list[dict]:
    return [dict(zip(CONTROL_LEVELS, values)) for values in product(*CONTROL_LEVELS.values())]


def select_policies(candidates: list[dict]) -> list[dict]:
    """Select solely from frozen pre-action scores; preserve inclusive thresholds."""
    expected = candidate_controls()
    if not isinstance(candidates, list) or len(candidates) != len(expected):
        raise ValueError("Expected the complete frozen 54-command candidate set")
    for index, (record, controls) in enumerate(zip(candidates, expected)):
        if (not isinstance(record, dict)
                or type(record.get("candidate_index")) is not int
                or record["candidate_index"] != index
                or record.get("controls") != controls):
            raise ValueError("Candidate order or command settings differ from the frozen grid")
        probability = record.get("p_success")
        if (isinstance(probability, (bool, np.bool_)) or not isinstance(probability, Real)
                or not math.isfinite(probability) or not 0.0 <= probability <= 1.0):
            raise ValueError("Candidate probability must be finite and within [0,1]")
    selected = []
    for speed in CONTROL_LEVELS["descent_speed_m_s"]:
        controls = {"descent_speed_m_s": speed, "opening_m": 0.08,
                    "closing_force_n": 8.0, "close_trigger_m": 0.0}
        selected.append(candidates[expected.index(controls)])
    selected.append(max(candidates, key=lambda item: (item["p_success"], -item["candidate_index"])))
    qualifying = [item for item in candidates if item["p_success"] >= PROBABILITY_THRESHOLD]
    selected.append(max(qualifying, key=lambda item: (
        item["controls"]["descent_speed_m_s"], item["p_success"], -item["candidate_index"],
    )) if qualifying else None)
    return [
        {"policy": policy, "candidate_index": None if item is None else item["candidate_index"],
         "p_success": None if item is None else float(item["p_success"]),
         "controls": None if item is None else dict(item["controls"])}
        for policy, item in zip(POLICIES, selected)
    ]


def candidate_predictions(model, context_features: dict) -> dict:
    """Evaluate one settled context, excluding IDs, latent errors and outcomes."""
    started = time.perf_counter()
    if not isinstance(context_features, dict) or set(context_features) != set(FEATURE_NAMES):
        raise ValueError("Context must contain exactly the eleven approved pre-grasp inputs")
    if context_features["target"] not in ("bowl", "bottle", "spoon", "glass", "pen"):
        raise ValueError("Unknown target family")
    for name in FEATURE_NAMES[1:]:
        value = context_features[name]
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not math.isfinite(value)):
            raise ValueError(f"Nonfinite/non-numeric context feature: {name}")
    controls = candidate_controls()
    features = [context_features | command for command in controls]
    classes = np.asarray(model.classes_)
    if classes.ndim != 1 or len(classes) != 2 or set(classes.tolist()) != {0, 1}:
        raise ValueError("The frozen predictor must have exactly binary classes 0 and 1")
    probabilities = np.asarray(model.predict_proba(features), dtype=float)
    if (probabilities.shape != (len(controls), len(classes))
            or not np.isfinite(probabilities).all()
            or (probabilities < 0).any() or (probabilities > 1).any()
            or not np.allclose(probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-12)):
        raise ValueError("Malformed binary probability matrix")
    positive = int(np.flatnonzero(classes == 1)[0])
    candidates = [
        {"candidate_index": index, "controls": command,
         "p_success": float(probabilities[index, positive])}
        for index, command in enumerate(controls)
    ]
    decisions = select_policies(candidates)
    return {"candidates": candidates, "decisions": decisions,
            "inference_wall_s": time.perf_counter() - started}
