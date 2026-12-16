"""Paired whole-condition uncertainty on VALIDATION using the shared statistics."""
from __future__ import annotations

from evaluation_statistics import METRICS, condition_bootstrap


def grouped_bootstrap(
    rows: list[dict],
    probabilities_by_model: dict[str, list[float]],
    *,
    reference: str,
    resamples: int = 2000,
    seed: int = 5644,
) -> dict:
    """Retain validation-only guards, output schema, and historical metadata."""
    result = condition_bootstrap(
        rows, probabilities_by_model, reference=reference,
        resamples=resamples, seed=seed, partition="validation",
    )
    result["summary"]["protocol"]["metric_implementation"] = "baseline.validation_metrics"
    return result
