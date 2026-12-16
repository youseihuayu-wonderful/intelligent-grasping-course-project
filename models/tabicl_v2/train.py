"""Run the registered TabICLv2 development comparison; never access the final test."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

from .config import (ROOT, candidates, check_run_inputs, configure_environment,
                     digest, load_plan, preflight, source_state)
from .cv import load_cv_run, seal_cv, summarize_cv

_ALLOWED_JOBS = {"smoke": ("smoke",), "cv_only": ("smoke", "fold"),
                 "refit": ("refit",), "comparison": ("smoke", "fold", "refit")}


def prepare_output(path: Path) -> Path:
    from evaluate_models import new_output
    output = new_output(path).resolve()
    if output.is_relative_to(ROOT):
        results = ROOT / "results"
        if not output.is_relative_to(results):
            raise ValueError("Repository run outputs must be new directories under results/")
        relative = output.relative_to(results)
        if not relative.parts or (results / relative.parts[0]).exists():
            raise ValueError("Do not write inside an existing results run")
    output.mkdir(parents=True, exist_ok=False)
    return output


def check_job_mode(mode: str, kind: str) -> None:
    if kind not in _ALLOWED_JOBS.get(mode, ()):
        raise ValueError(f"Worker kind {kind!r} is forbidden in {mode!r} mode")


def run(output: Path, *, smoke: bool = False, cv_only: bool = False,
        refit_from: Path | None = None) -> dict:
    if sum((smoke, cv_only, refit_from is not None)) > 1:
        raise ValueError("Choose only one of smoke, CV-only, or refit-from")
    if refit_from is not None and output.resolve().is_relative_to(refit_from.resolve()):
        raise ValueError("Refit output must be outside the source CV directory")
    mode = "smoke" if smoke else "cv_only" if cv_only else "refit" if refit_from is not None else "comparison"
    plan = load_plan()
    configure_environment(plan)
    data, evidence = preflight(plan)
    revision = source_state()
    prior_cv, cv_source, smoke_result = None, None, None
    if refit_from is not None:
        prior_cv, cv_source = load_cv_run(refit_from, plan, evidence)
        smoke_result = cv_source.pop("smoke_result")
    output = prepare_output(output)
    from evaluate_models import save_json
    from .execution import ExecutionError, run_bounded

    parameters = candidates(plan)
    limits = plan["common_training"]["resource_limits"]
    save_json(output / "run_config.json", {"mode": mode, "protocol": plan,
              "evidence": evidence, "git": revision, "candidates": parameters, "cv_source": cv_source})
    completed_jobs = []
    current_job = None
    start = time.perf_counter()

    def log(message):
        print(message, flush=True)
        with (output / "run_log.txt").open("a", encoding="utf-8") as stream:
            stream.write(message + "\n")

    def job(kind, candidate_index, directory, **extra):
        nonlocal current_job
        check_job_mode(mode, kind)
        current_job = directory.relative_to(output).as_posix()
        check_run_inputs(evidence)
        directory.mkdir(parents=True, exist_ok=False)
        specification = {"kind": kind, "candidate_index": candidate_index,
                         "evidence": evidence, "git": revision, **extra}
        save_json(directory / "job.json", specification)
        cap_key = {"fold": "candidate_fold_wall_time_seconds",
                   "refit": "full_train_adaptation_and_validation_wall_time_seconds",
                   "smoke": "smoke_wall_time_seconds"}[kind]
        log(f"starting {current_job}")
        command = [sys.executable, "-m", "models.tabicl_v2.worker", "--job", str(directory / "job.json")]
        try:
            execution = run_bounded(command, cwd=ROOT, env=dict(os.environ),
                                    log_path=directory / "worker.log",
                                    timeout_seconds=limits[cap_key],
                                    rss_limit_bytes=limits["peak_process_rss_bytes"])
        except ExecutionError as error:
            save_json(directory / "execution.json", error.evidence)
            raise
        save_json(directory / "execution.json", execution)
        result = json.loads((directory / "result.json").read_text())
        if result.get("status") != "completed":
            raise RuntimeError(f"Worker did not complete {current_job}")
        if result["candidate_index"] != candidate_index or result["kind"] != kind:
            raise RuntimeError("Worker result does not match the requested candidate and operation")
        if kind == "fold" and result["fold_index"] != extra["fold_index"]:
            raise RuntimeError("Worker result belongs to a different fold")
        if result["peak_rss_bytes"] is not None and result["peak_rss_bytes"] > limits["peak_process_rss_bytes"]:
            raise MemoryError("Worker OS peak RSS exceeded the registered limit")
        completed_jobs.append(current_job)
        log(f"completed {current_job} in {execution['elapsed_seconds']:.3f}s")
        return result

    try:
        fixed = next(route for route in plan["routes"] if route["model_id"] == "tabicl_v2_fixed")
        fixed_index = fixed["matching_tuned_candidate_index"]
        if prior_cv is None:
            smoke_result = job("smoke", fixed_index, output / "smoke")
        if smoke:
            summary = {"mode": mode, "result": smoke_result,
                       "scope": "TRAIN-only pipeline/resource verification; no validation scoring or model selection"}
        else:
            if prior_cv is None:
                cv_started = time.perf_counter()
                records = []
                for index in range(len(parameters)):
                    for fold in range(len(data["cv"])):
                        records.append(job("fold", index, output / "cv" / f"candidate_{index:02d}" / f"fold_{fold}", fold_index=fold))
                cv_results = summarize_cv(plan, records, time.perf_counter() - cv_started)
                save_json(output / "cv_results.json", cv_results)
                cv_source = {"directory": str(output.relative_to(ROOT)) if output.is_relative_to(ROOT) else str(output),
                             "source_revision": revision["revision"], "cv_evidence_sha256": seal_cv(output, plan),
                             "cv_results_sha256": digest(output / "cv_results.json")}
            else:
                cv_results = prior_cv
                log(f"reusing verified TRAIN-CV evidence from {cv_source['directory']}")
            selected, cv_summaries = cv_results["selected_candidate_index"], cv_results["candidates"]
            log(f"selected candidate {selected}; mean CV log loss {cv_summaries[selected]['mean_cv_log_loss']:.12g}")
            models = []
            if not cv_only:
                roles = {fixed_index: ["tabicl_v2_fixed"]}
                roles.setdefault(selected, []).append("tabicl_v2_tuned")
                for index, experiment_roles in roles.items():
                    model_id = "tabicl_v2_tuned" if "tabicl_v2_tuned" in experiment_roles else "tabicl_v2_fixed"
                    selection = {**parameters[index], "candidate_index": index, "cv_source": cv_source,
                                 "mean_cv_log_loss": cv_summaries[index]["mean_cv_log_loss"],
                                 "rule": "minimum mean TRAIN-CV log loss" if "tabicl_v2_tuned" in experiment_roles else "prespecified fixed diagnostic"}
                    result = job("refit", index, output / "models" / model_id,
                                 model_id=model_id, experiment_roles=experiment_roles,
                                 selection=selection, cv_summaries=cv_summaries)
                    models.append({"model_id": model_id, "experiment_roles": experiment_roles,
                                   "directory": f"models/{model_id}", "candidate_index": index,
                                   "artifact_sha256": result["artifact"]["sha256"]})
            summary = {"mode": mode, "selected_candidate_index": selected,
                       "fixed_candidate_index": fixed_index, "models": models,
                       "unique_fold_adaptations": cv_results["unique_fold_adaptations"],
                       "new_fold_adaptations": 0 if prior_cv is not None else cv_results["unique_fold_adaptations"],
                       "reused_fold_adaptations": cv_results["unique_fold_adaptations"] if prior_cv is not None else 0,
                       "full_train_adaptations": len(models), "cv_source": cv_source,
                       "cv_evidence_sha256": cv_source["cv_evidence_sha256"],
                       "cv_wall_time_seconds": cv_results["cv_wall_time_seconds"], "smoke_result": smoke_result,
                       "smoke_reused": prior_cv is not None,
                       "validation_inspections": [{"model_id": model["model_id"], "rows": len(data["validation"]["X"]),
                                                   "purpose": "declared development scoring after TRAIN-only selection/refit"}
                                                  for model in models],
                       "scope": "TRAIN-only CV; no full-TRAIN adaptation or validation scoring" if cv_only
                                else "development validation only; package actual model outputs with the existing submission tool"}
        check_run_inputs(evidence, rehash_checkpoint=True)
        summary.update(status="completed", elapsed_seconds=time.perf_counter() - start,
                       completed_jobs=completed_jobs)
        log(f"completed {summary['mode']}; outputs in {output}")
        save_json(output / "status.json", summary)
        return summary
    except BaseException as error:
        failure = {"status": "failed", "mode": mode,
                   "current_job": current_job, "completed_jobs": completed_jobs,
                   "exception_type": type(error).__name__, "error": str(error),
                   "traceback": traceback.format_exc(), "elapsed_seconds": time.perf_counter() - start}
        save_json(output / "status.json", failure)
        log("RUN FAILED; preserved outputs are not an accepted completed comparison")
        raise


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--validate-only", action="store_true", help="verify inputs/environment/checkpoint without fitting or writing outputs")
    modes.add_argument("--smoke", action="store_true", help="run only the registered TRAIN-only compatibility/resource smoke")
    modes.add_argument("--cv-only", action="store_true", help="run smoke and TRAIN-CV, stopping before full-TRAIN refits and validation")
    modes.add_argument("--refit-from", type=Path, help="refit/score using a verified completed CV-only run without repeating its search")
    parser.add_argument("--output", type=Path, help="new run directory; required for model execution")
    args = parser.parse_args(argv)
    if args.validate_only:
        if args.output is not None:
            parser.error("--validate-only does not accept an output directory")
        plan = load_plan()
        _, evidence = preflight(plan)
        print(json.dumps({"status": "validated_not_fitted", "protocol_id": plan["protocol_id"],
                          "candidates": candidates(plan), "evidence": evidence}, indent=2, allow_nan=False))
    else:
        if args.output is None:
            parser.error("--output is required for model execution")
        run(args.output, smoke=args.smoke, cv_only=args.cv_only, refit_from=args.refit_from)


if __name__ == "__main__":
    main()
