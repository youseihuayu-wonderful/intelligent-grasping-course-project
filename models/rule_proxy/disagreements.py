"""Disagreement analysis between the grip-margin rule and the primary RF (plan: disagreement_analysis).

Run from the repository root after both runs exist (no fitting happens here):
    uv run --locked python -m models.rule_proxy.disagreements --output results/rule_vs_rf_v1_disagreements

Definition: VALIDATION rows where the two hard decisions differ. The worked example is the
disagreement with the largest |p_rule - p_rf|, ties broken by the lowest row_index.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from baseline import load_dataset, sha256
from .features import FEATURE_NAME, RAW_INPUTS, grip_margin_log

ROOT = Path(__file__).resolve().parents[2]
PLAN_PATH = ROOT / "protocols" / "rule_proxy_v1.json"
PLAN_SHA256 = "b4df73ffd7add2658eb42f7c3d1c3db182c1665cee463dae95f4a696de9c8c77"
RULE_PREDICTIONS = ROOT / "results" / "rule_proxy_v1" / "validation_predictions.csv"


def read_predictions(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = {row["trial_id"]: row for row in csv.DictReader(stream)}
    if len(rows) != 640:
        raise ValueError(f"{path} must contain exactly 640 validation rows")
    return rows


def run(output: Path) -> None:
    plan_bytes = PLAN_PATH.read_bytes()
    if sha256(plan_bytes) != PLAN_SHA256:
        raise ValueError("protocols/rule_proxy_v1.json differs from the approved frozen plan")
    plan = json.loads(plan_bytes)
    rf_entry = next(a for a in plan["rf_reference"]["artifacts"]
                    if a["path"].endswith("validation_predictions.csv"))
    rf_path = ROOT / rf_entry["path"]
    if sha256(rf_path.read_bytes()) != rf_entry["sha256"]:
        raise ValueError("Primary RF predictions do not match the hash pinned in the plan")

    rule, rf = read_predictions(RULE_PREDICTIONS), read_predictions(rf_path)
    validation = {row["trial_id"]: row for row in load_dataset(ROOT / plan["data"]["package"])["rows"]
                  if row["split"] == "validation"}
    if not (rule.keys() == rf.keys() == validation.keys()):
        raise ValueError("Rule, RF and frozen VALIDATION trial identities differ")
    for trial, row in validation.items():
        if rule[trial]["success"] != row["success"] or rf[trial]["success"] != row["success"]:
            raise ValueError(f"Label mismatch for {trial}")

    records = []
    for trial, row in validation.items():
        rule_decision, rf_decision = int(rule[trial]["predicted_success"]), int(rf[trial]["predicted_success"])
        if rule_decision == rf_decision:
            continue
        p_rule, p_rf, success = float(rule[trial]["p_success"]), float(rf[trial]["p_success"]), int(row["success"])
        records.append({
            "row_index": int(row["row_index"]), "trial_id": trial, "target": row["target"],
            **{name: float(row[name]) for name in RAW_INPUTS},
            FEATURE_NAME: float(grip_margin_log([row])[0, 0]),
            "p_rule": p_rule, "p_rf": p_rf, "abs_probability_gap": abs(p_rule - p_rf),
            "rule_decision": rule_decision, "rf_decision": rf_decision, "success": success,
            "correct_model": "rule" if rule_decision == success else "rf"})
    records.sort(key=lambda r: (-r["abs_probability_gap"], r["row_index"]))

    summary = {
        "plan_id": plan["plan_id"], "plan_sha256": PLAN_SHA256,
        "rf_reference": {"role": plan["rf_reference"]["role"],
                         "candidate_index": plan["rf_reference"]["selected_candidate"]["candidate_index"],
                         "predictions_sha256": rf_entry["sha256"]},
        "rule_predictions_sha256": sha256(RULE_PREDICTIONS.read_bytes()),
        "validation_rows": len(validation), "disagreements": len(records),
        "by_correct_model": dict(Counter(r["correct_model"] for r in records)),
        "by_object": {target: dict(Counter(r["correct_model"] for r in records if r["target"] == target))
                      for target in sorted({r["target"] for r in records})},
        "example_selection_rule": plan["disagreement_analysis"]["example_selection"],
        "example": records[0] if records else None,
        "note": "A predictive disagreement is not proof of a physical failure cause.",
    }

    output.mkdir(parents=True, exist_ok=False)
    with (output / "disagreements.csv").open("x", encoding="utf-8", newline="") as stream:
        if records:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8", newline="\n")
    print(json.dumps({k: summary[k] for k in ("disagreements", "by_correct_model", "by_object", "example")},
                     indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()