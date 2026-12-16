"""One isolated TabICL fit/prediction job; launched by the protocol runner."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback
import warnings

from .config import (ROOT, candidates, check_run_inputs, configure_environment,
                     load_plan, smoke_indices, subset)


def _deny_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise RuntimeError("Network connections are disabled in TabICL model workers")


def peak_rss_bytes():
    """OS high-water RSS where available; the supervisor also samples tree RSS."""
    try:
        import resource
    except ImportError:  # Windows does not provide resource.
        import psutil
        return getattr(psutil.Process().memory_info(), "peak_wset", None)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak * (1 if sys.platform == "darwin" else 1024))


def _validation_rows(partition):
    return [{**row, "success": int(label)}
            for row, label in zip(partition["metadata"], partition["y"], strict=True)]


def execute(job: dict, directory: Path, plan: dict) -> dict:
    import numpy as np
    import torch
    from sklearn.metrics import log_loss
    from baseline import validation_metrics
    from data_access import load_development_data
    from evaluate_models import save_json
    from .pipeline import fit_pipeline, load_bundle, predict_success, save_bundle, write_predictions

    torch.manual_seed(plan["common_training"]["seed"])
    evidence = job["evidence"]
    check_run_inputs(evidence)
    data = load_development_data()
    if data["audit"]["sha256"] != evidence["data_audit"]["sha256"]:
        raise RuntimeError("Frozen input audit changed after preflight")
    kind = job["kind"]
    parameters = candidates(plan)[job["candidate_index"]]
    if kind == "fold":
        fit, held = data["cv"][job["fold_index"]]
        context, query = subset(data["train"], fit), subset(data["train"], held)
    elif kind == "refit":
        context, query = data["train"], data["validation"]
    elif kind == "smoke":
        fit, held = smoke_indices(plan, data)
        context, query = subset(data["train"], fit), subset(data["train"], held)
    else:
        raise ValueError(f"Unknown worker job kind: {kind}")
    if set(context["groups"]) & set(query["groups"]):
        raise ValueError("Fit and query condition groups overlap")
    batch_size = plan["common_training"]["query_policy"]["maximum_rows_per_predict_proba_call"]
    print(json.dumps({"stage": "fitting", "context_rows": len(context["X"]),
                      "query_rows": len(query["X"]), "parameters": parameters}), flush=True)
    model, fit_details = fit_pipeline(plan, parameters, context["X"], context["y"], root=ROOT)
    print(json.dumps({"stage": "fit_completed", **fit_details}), flush=True)
    resolved_parameters = model.named_steps["classifier"].get_params(deep=False)
    start = time.perf_counter()
    probabilities = predict_success(model, query["X"], batch_size=batch_size)
    prediction_seconds = time.perf_counter() - start
    prediction_file = "validation_predictions.csv" if kind == "refit" else "predictions.csv"
    write_predictions(directory / prediction_file, query, probabilities)
    print(json.dumps({"stage": "prediction_completed", "seconds": prediction_seconds}), flush=True)
    result = {"kind": kind, "candidate_index": job["candidate_index"],
              "parameters": parameters, "resolved_parameters": resolved_parameters, "fit": fit_details,
              "prediction_file": prediction_file,
              "query_rows": len(query["X"]), "query_split": query["metadata"][0]["split"],
              "prediction_seconds": prediction_seconds,
              "torch_threads": torch.get_num_threads(),
              "torch_interop_threads": torch.get_num_interop_threads()}
    if kind == "fold":
        # The shared validation scorer refuses TRAIN rows. Use the same sklearn
        # float64 log_loss primitive here, without relabelling held-out TRAIN rows.
        result["fold_index"] = job["fold_index"]
        result["log_loss"] = float(log_loss(query["y"], probabilities, labels=[0, 1]))
    elif kind == "smoke":
        tolerance = plan["common_training"]["query_policy"]["tolerance"]
        singleton = predict_success(model, query["X"], batch_size=1)
        reversed_probabilities = predict_success(model, query["X"][::-1], batch_size=batch_size)[::-1]
        for description, observed in (("singleton", singleton), ("reordered", reversed_probabilities)):
            if not np.allclose(probabilities, observed, atol=tolerance["absolute"], rtol=tolerance["relative"]):
                raise ValueError(f"Smoke {description} query probabilities exceed the declared tolerance")
            if not np.array_equal(probabilities >= 0.5, observed >= 0.5):
                raise ValueError(f"Smoke {description} queries change threshold decisions")
        result["query_equivalence"] = {
            "singleton_max_absolute_difference": float(np.max(np.abs(probabilities - singleton))),
            "reordered_max_absolute_difference": float(np.max(np.abs(probabilities - reversed_probabilities))),
            "tolerance": tolerance}
        timings = {"warm_batch_seconds": [], "singleton_seconds": []}
        for _ in range(plan["evaluation"]["timing"]["warm_repeat_count"]):
            for key, rows in (("warm_batch_seconds", query["X"]), ("singleton_seconds", query["X"][:1])):
                start = time.perf_counter()
                predict_success(model, rows, batch_size=batch_size)
                timings[key].append(time.perf_counter() - start)
                print(json.dumps({"stage": key, "repeat": len(timings[key]),
                                  "seconds": timings[key][-1]}), flush=True)
        result["timing_repeats"] = {
            name: {"seconds": values, "median": float(np.median(values)),
                   "minimum": min(values), "maximum": max(values)}
            for name, values in timings.items()}
        result["scope"] = "TRAIN-only compatibility/resource smoke; no score, selection or validation claim"
    else:
        metrics = validation_metrics(_validation_rows(query), probabilities)
        bundle = save_bundle(model, directory / "model.zip", plan=plan, provenance={
            "model_id": job["model_id"], "experiment_roles": job["experiment_roles"],
            "selection": job["selection"], "git": job["git"],
            "protocol_sha256": evidence["protocol_sha256"],
            "environment_lock_sha256": evidence["environment_lock_sha256"],
            "source_hashes": evidence["source_hashes"], "data_audit": data["audit"],
            "checkpoint": {key: value for key, value in evidence["checkpoint"].items() if key != "fingerprint"}})
        del model  # Replay does not need two live copies of the neural weights.
        reloaded = load_bundle(directory / "model.zip", expected_sha256=bundle["sha256"])
        replayed = predict_success(reloaded, query["X"], batch_size=batch_size)
        replay = plan["delivery"]["replay"]
        if not np.allclose(probabilities, replayed, atol=replay["absolute_tolerance"], rtol=replay["relative_tolerance"]):
            raise ValueError("Persisted probabilities exceed the declared replay tolerance")
        if not np.array_equal(probabilities >= 0.5, replayed >= 0.5):
            raise ValueError("Persisted probabilities change threshold decisions")
        bundle["path"] = "model.zip"
        result["artifact"] = bundle
        result["replay"] = {"maximum_absolute_difference": float(np.max(np.abs(probabilities - replayed))),
                            "hub_offline": os.environ.get("HF_HUB_OFFLINE") == "1",
                            "embedded_weights_required": True,
                            "python_socket_connections_denied": True,
                            "os_network_sandbox": False}
        report = {
            "protocol": {"fit_partition": "train", "score_partition": "validation",
                         "features": plan["data"]["features"], "decision_threshold": 0.5,
                         "selection": "Fixed configuration and minimum unweighted three-fold TRAIN-CV log loss; exact ties to the lowest candidate index",
                         "protocol_id": plan["protocol_id"], "protocol_sha256": evidence["protocol_sha256"]},
            "audit": data["audit"],
            "code_sha256": evidence["source_hashes"]["models/tabicl_v2/train.py"],
            "source_hashes": evidence["source_hashes"], "versions": evidence["versions"],
            "selection": job["selection"], "cv_results": job["cv_summaries"],
            "resolved_parameters": resolved_parameters, "validation": metrics,
            "run": {"model_id": job["model_id"], "experiment_roles": job["experiment_roles"],
                    "git": job["git"], "fit": fit_details, "prediction_seconds": prediction_seconds,
                    "platform": evidence["platform"], "thread_environment": evidence["thread_environment"],
                    "execution_record": "execution.json", "worker_result": "result.json"},
            "foundation_model": plan["foundation_model"],
            "environment_lock_sha256": evidence["environment_lock_sha256"],
            "query_policy": plan["common_training"]["query_policy"],
            "artifact": bundle, "replay": result["replay"],
            "limits": ["Development validation, not an independent final test.",
                       "External pretraining and historical search budgets are unequal.",
                       "The producer replay loads only its own newly written trusted artifact."]}
        save_json(directory / "report.json", report)
    check_run_inputs(evidence)
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args(argv)
    directory = args.job.resolve().parent
    plan = load_plan()
    configure_environment(plan)
    sys.addaudithook(_deny_network)
    # Import numerical libraries only after setting the process environment.
    from sklearn.exceptions import ConvergenceWarning
    from evaluate_models import save_json
    captured = []
    start = time.perf_counter()
    try:
        job = json.loads(args.job.read_text())
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            warnings.simplefilter("error", ConvergenceWarning)
            warnings.simplefilter("error", RuntimeWarning)
            result = execute(job, directory, plan)
        result.update(status="completed", elapsed_seconds=time.perf_counter() - start,
                      peak_rss_bytes=peak_rss_bytes())
        cap = plan["common_training"]["resource_limits"]["peak_process_rss_bytes"]
        if result["peak_rss_bytes"] is not None and result["peak_rss_bytes"] > cap:
            raise MemoryError("Worker OS peak RSS exceeded the registered limit")
        save_json(directory / "result.json", result)
    except BaseException as error:
        save_json(directory / "failure.json", {"status": "failed", "exception_type": type(error).__name__,
                  "error": str(error), "traceback": traceback.format_exc(),
                  "elapsed_seconds": time.perf_counter() - start, "peak_rss_bytes": peak_rss_bytes()})
        raise
    finally:
        save_json(directory / "warnings.json", [{"category": item.category.__name__, "message": str(item.message),
                  "filename": item.filename, "line": item.lineno} for item in captured])


if __name__ == "__main__":
    main()
