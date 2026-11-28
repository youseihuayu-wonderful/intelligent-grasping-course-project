"""Export locked physical study evidence without recollecting or refitting anything."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

from closed_loop_policy import FEATURE_NAMES, POLICIES


COPIES = (
    "summary.json", "audits.json", "bootstrap_weights.json", "model_replay.json",
    "execution_start.json", "execution_end.json", "completion_receipt.json", "released_plan.json",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def display(value, percent=False):
    if value is None:
        return "undefined"
    return f"{100 * value:.1f}%" if percent else f"{value:.3f}"


def export(evidence: Path, output: Path):
    # Completion receipt is written only after all physical jobs and model/trace audits.
    receipt = read_json(evidence / "completion_receipt.json")
    if sha_file(evidence / "summary.json") != receipt["summary_sha256"]:
        raise ValueError("Summary changed after the collection completion receipt")
    if sha_file(evidence / "released_plan.json") != receipt["plan_sha256"]:
        raise ValueError("Released input plan differs from pre-collection commitment")
    summary = read_json(evidence / "summary.json")
    plan = read_json(evidence / "released_plan.json")
    if output.exists():
        raise FileExistsError("Use a new export directory; reference results are never overwritten")
    pairs, predictions, raw_trials, rows = [], [], [], []
    for work in plan["pairs"]:
        pair = read_json(evidence / "pairs" / work["pair_id"] / "pair.json")
        pairs.append(pair)
        if pair["predictions_path"] is not None:
            predictions.append(read_json(evidence / pair["predictions_path"]))
        for opportunity in pair["opportunities"]:
            raw = None
            if opportunity["raw_path"] is not None:
                raw = read_json(evidence / opportunity["raw_path"])
                raw_trials.append(raw)
            context = pair.get("context_features", {})
            row = {name: context.get(name) for name in FEATURE_NAMES}
            for name in ("descent_speed_m_s", "opening_m", "closing_force_n", "close_trigger_m"):
                row[name] = None if opportunity["controls"] is None else opportunity["controls"][name]
            row.update({key: opportunity[key] for key in (
                "trial_id", "pair_id", "condition_id", "target", "draw_index", "policy", "status",
                "candidate_index", "p_success", "execution_sim_s", "raw_path", "raw_sha256",
                "dense_path", "dense_sha256", "restored_state_sha256")})
            row.update(attempted=int(opportunity["attempted"]),
                       success=None if opportunity["success"] is None else int(opportunity["success"]),
                       verified_hold_s=None if raw is None else raw["verified_hold_s"],
                       failure_kind=None if raw is None else raw["failure_kind"],
                       failure_reason=None if raw is None else raw["failure_reason"],
                       snapshot_sha256=pair["snapshot_sha256"], predictions_sha256=pair["predictions_sha256"])
            rows.append(row)
    if len(rows) != 200 or len({row["trial_id"] for row in rows}) != 200:
        raise ValueError("Export does not contain exactly the 200 distinct planned opportunities")
    for policy in POLICIES:
        selected = [row for row in rows if row["policy"] == policy]
        expected = summary["policies"][policy]
        if (len(selected) != expected["opportunities"]
                or sum(row["success"] == 1 for row in selected) != expected["successes"]
                or sum(row["status"] == "abstained" for row in selected) != expected["abstentions"]):
            raise ValueError(f"Export rows contradict audited metrics: {policy}")
    output.mkdir(parents=True)
    for name in COPIES:
        shutil.copyfile(evidence / name, output / name)
    save_json(output / "pair_results.json", pairs)
    save_json(output / "candidate_predictions.json", predictions)
    save_json(output / "trials.json", raw_trials)
    fields = ["trial_id", "pair_id", "condition_id", "draw_index", "policy", "status", "attempted",
              "success", "p_success", "candidate_index", *FEATURE_NAMES, "execution_sim_s", "verified_hold_s",
              "failure_kind", "failure_reason", "snapshot_sha256", "restored_state_sha256",
              "predictions_sha256", "raw_path", "raw_sha256", "dense_path", "dense_sha256"]
    with (output / "policy_opportunities.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with (output / "policy_opportunities.csv").open(newline="", encoding="utf-8") as stream:
        replay_rows = list(csv.DictReader(stream))
    for expected, actual in zip(rows, replay_rows, strict=True):
        if any(actual[key] != ("" if expected[key] is None else str(expected[key])) for key in fields):
            raise ValueError("CSV roundtrip changed an opportunity field")
    evidence_manifest = {str(path.relative_to(evidence)): {"bytes": path.stat().st_size, "sha256": sha_file(path)}
                         for path in sorted(evidence.rglob("*")) if path.is_file()}
    save_json(output / "evidence_manifest.json", evidence_manifest)
    audits = read_json(evidence / "audits.json")["audits"]
    dense = [audit for audit in audits if audit.get("full_step_label_consistent")]
    shared_ticks = 500 * sum(pair["snapshot_path"] is not None for pair in pairs)
    verified_ticks = shared_ticks + sum(audit["execution_step_count"] for audit in dense)
    unique_ticks = verified_ticks if summary["complete_matched_comparison"] else None
    tick_description = (
        f"Unique recorded physics ticks: {unique_ticks:,}" if unique_ticks is not None
        else f"Verified physics-tick lower bound: {verified_ticks:,}; faults prevent complete accounting"
    )
    workers = read_json(evidence / "execution_start.json")["workers"]
    save_json(output / "export_verification.json", {
        "exporter_sha256": sha_file(Path(__file__)), "rows": len(rows), "unique_trial_ids": 200,
        "csv_every_field_roundtrip_equal": True, "metrics_match_audited_summary": True,
        "original_summary_sha256": receipt["summary_sha256"], "plan_sha256": receipt["plan_sha256"],
        "audited_attempts": len(dense), "unique_physical_ticks": unique_ticks,
        "shared_settling_ticks": shared_ticks, "verified_tick_lower_bound": verified_ticks,
        "shared_prefixes_are_not_additional_physics_calls": True,
        "raw_files": len(evidence_manifest), "raw_bytes": sum(item["bytes"] for item in evidence_manifest.values()),
        "source_commit": receipt["course_source_commit"],
    })
    lines = ["# Closed-loop policy validation — executed reference", "",
             f"Complete matched comparison: **{summary['complete_matched_comparison']}**. "
             f"{summary['opportunities']} opportunities; {len(dense)} independently audited physical attempts. "
             "Abstentions remain in opportunity denominators.", "",
             "| Policy | Successes / valid attempts | Completion / opportunity | Coverage | Abstentions | Successful grasp time (sim s) | All attempt time / success (sim s) |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for policy in POLICIES:
        m = summary["policies"][policy]
        lines.append(f"| {policy} | {m['successes']}/{m['completed_valid_attempts']} | "
                     f"{display(m['completion_per_opportunity'], True)} | {display(m['coverage'], True)} | "
                     f"{m['abstentions']} | {display(m['mean_successful_execution_sim_s'])} | "
                     f"{display(m['total_attempt_sim_s_per_success'])} |")
    lines.extend(["", "## Paired differences from each fixed strategy", "",
                  "Differences below are model-policy minus fixed-policy completion per original opportunity. "
                  "Intervals are descriptive 95% whole-condition, family-stratified bootstrap intervals (2,000 paired draws), not guarantees of population benefit.", "",
                  "| Comparison | Observed difference (percentage points) | Descriptive 95% interval | Undefined draws |",
                  "| --- | --- | --- | --- |"])
    if summary["complete_matched_comparison"]:
        for policy in ("success_first", "speed_aware"):
            for baseline in POLICIES[:3]:
                delta = summary["policies"][policy]["completion_per_opportunity"] - summary["policies"][baseline]["completion_per_opportunity"]
                ci = summary["uncertainty"]["paired_differences"][f"{policy}-minus-{baseline}"]["completion_per_opportunity"]
                lines.append(f"| {policy} − {baseline} | {100 * delta:+.1f} | "
                             f"[{100 * ci['lower']:+.1f}, {100 * ci['upper']:+.1f}] | {ci['undefined_replicates']} |")
    else:
        lines.extend(["", "**Faults block a complete matched comparison; no policy-benefit claim is made.**"])
    lines.extend(["", "## What this establishes", "",
                  "The frozen full-feature RF scored configurations before execution, and the unchanged native Panda controller actually attempted the selected grasps in MuJoCo. No animation, classifier accuracy or invented label substituted for execution. Every recorded recommendation is replayed against the exact fitted model. The result is a small closed-loop feasibility study, not proof that learned decisions generally improve grasping.", "",
                  "The learned policies can change speed, opening, force command and closure timing; fixed baselines use opening 0.08 m, force 8 N and trigger 0. Any observed difference is not an isolated speed effect and does not establish superiority to the best fixed configuration or a physical-rule policy. Twenty conditions are not exhaustive object/property coverage. Five-input sparse-Logistic closed-loop effectiveness is not tested here.", "",
                  f"{tick_description}, including {shared_ticks:,} genuinely shared settling ticks. "
                  f"End-to-end physical collection wall time (including instrumentation): {receipt['physical_collection_wall_s']:.3f} s with {workers} workers. "
                  f"Shared 54-candidate inference wall time: {summary['inference_wall_s']['total']:.6f} s across 40 contexts. "
                  "Simulation seconds and wall seconds are different quantities.", "",
                  "[Every opportunity](policy_opportunities.csv) · [Exact candidate scores](candidate_predictions.json) · "
                  "[Raw trial rows](trials.json) · [Dense audit](audits.json) · [Saved bootstrap draws](bootstrap_weights.json) · "
                  "[Full evidence publication](publication.json) · [Method and reproduction](../../docs/CLOSED_LOOP_VALIDATION.md)", "",
                  f"Physical source freeze: `{receipt['course_source_commit']}`. The sealed classification-final plan and original training CSV are unchanged. "
                  "NumPy 2.5.0 is recorded for this run; the original native collector used 2.2.6. "
                  "Assistant-produced reference work must be disclosed according to course rules.", ""])
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"output": str(output), "rows": len(rows), "audited_attempts": len(dense),
                      "complete_matched_comparison": summary["complete_matched_comparison"],
                      "csv_every_field_roundtrip_equal": True}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.evidence_dir.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
