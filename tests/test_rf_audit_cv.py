"""Deterministic semantic checks; no external cache, training or deserialization."""
import copy
import unittest

from sklearn.model_selection import ParameterGrid

from rf_audit_cv import _GRID, _audit_candidates, _audit_folds, _choose


def candidate_fixture():
    grid = list(ParameterGrid(_GRID))
    features = [{"fixture_encoded_features": fold} for fold in range(3)]
    records = []
    for index, parameters in enumerate(grid):
        loss = (index + 1) / 16
        accuracy = (16 - index) / 32
        folds = [{"fold": fold, "status": "completed", "log_loss": loss,
                  "accuracy": accuracy, "elapsed_fit_s": 0.01,
                  "elapsed_predict_and_score_s": 0.001, "elapsed_s": 0.011,
                  "features": features[fold]} for fold in range(3)]
        records.append({"candidate_index": index, "parameters": parameters,
                        "folds": folds, "mean_cv_log_loss": loss,
                        "mean_cv_accuracy": accuracy})
    return records, grid, features


def saved_tables(records):
    """Represent the producer's redundant CSV and append-only journal records."""
    rows, events = [], []
    for record in records:
        row = {"candidate_index": record["candidate_index"], **record["parameters"],
               "mean_cv_log_loss": record["mean_cv_log_loss"],
               "mean_cv_accuracy": record["mean_cv_accuracy"]}
        for fold in record["folds"]:
            for metric in ("log_loss", "accuracy"):
                row[f"fold_{fold['fold']}_{metric}"] = fold[metric]
            events.append({"event": "fold", "candidate_index": record["candidate_index"],
                           "parameters": record["parameters"], **copy.deepcopy(fold)})
        events.append({"event": "candidate", **copy.deepcopy(record)})
        rows.append({key: "" if value is None else str(value) for key, value in row.items()})
    return rows, events


def fold_fixture():
    # Interleaving another partition makes global and TRAIN-local IDs differ.
    rows = [{"row_index": "0", "split": "validation", "group_id": "outside",
             "trial_id": "outside", "success": "0"}]
    for group in range(3):
        for label in (0, 1):
            rows.append({"row_index": str(len(rows)), "split": "train",
                         "group_id": f"group-{group}", "trial_id": f"trial-{group}-{label}",
                         "success": str(label)})
    canonical, mapped, evidence = [], [], []
    for fold in range(3):
        score = [i for i in range(6) if i // 2 == fold]
        fit = [i for i in range(6) if i // 2 != fold]
        mapped.append((fit, score))
        raw, saved = {}, {"fold": fold, "split": "train", "index_space": "global dataset row_index"}
        for canonical_side, recorded_side, ids in (("train", "fit", fit), ("validation", "score", score)):
            global_ids = [i + 1 for i in ids]
            groups = sorted({rows[i]["group_id"] for i in global_ids})
            raw[f"{canonical_side}_rows"] = global_ids
            raw[f"{canonical_side}_groups"] = groups
            saved[f"{recorded_side}_train_local_indices"] = ids
            saved[f"{recorded_side}_global_row_indices"] = global_ids
            saved[f"{recorded_side}_group_ids"] = groups
            saved[f"{recorded_side}_trial_ids"] = [rows[i]["trial_id"] for i in global_ids]
        canonical.append(raw)
        evidence.append(saved)
    return {"rows": rows, "cv": mapped}, canonical, evidence


class CandidateAuditTests(unittest.TestCase):
    def test_consistent_records_and_exact_tie_break(self):
        records, grid, features = candidate_fixture()
        rows, events = saved_tables(records)
        _audit_candidates(records, rows, events, grid, features)
        records[1]["mean_cv_log_loss"] = records[0]["mean_cv_log_loss"]
        records[1]["mean_cv_accuracy"] = records[0]["mean_cv_accuracy"]
        self.assertEqual(_choose(records, "log_loss")["candidate_index"], 0)
        self.assertEqual(_choose(records, "accuracy")["candidate_index"], 0)
        records[1]["mean_cv_accuracy"] += 0.01
        self.assertEqual(_choose(records, "accuracy")["candidate_index"], 1)

    def test_redundantly_saved_bad_aggregate_is_rejected(self):
        records, grid, features = candidate_fixture()
        # All three saved representations agree, but not with the fold scores.
        records[0]["mean_cv_log_loss"] += 0.05
        rows, events = saved_tables(records)
        with self.assertRaisesRegex(ValueError, "aggregate"):
            _audit_candidates(records, rows, events, grid, features)

    def test_stale_or_missing_journal_event_is_rejected(self):
        records, grid, features = candidate_fixture()
        rows, events = saved_tables(records)
        events.pop(2)
        with self.assertRaisesRegex(ValueError, "journal"):
            _audit_candidates(records, rows, events, grid, features)

    def test_nonfinite_fold_is_rejected_even_when_repeated(self):
        records, grid, features = candidate_fixture()
        records[0]["folds"][0]["accuracy"] = float("nan")
        rows, events = saved_tables(records)
        with self.assertRaisesRegex(ValueError, "finite"):
            _audit_candidates(records, rows, events, grid, features)

    def test_candidate_order_and_feature_leakage_are_rejected(self):
        for corruption in ("parameters", "features"):
            with self.subTest(corruption=corruption):
                records, grid, features = candidate_fixture()
                if corruption == "parameters":
                    records[0]["parameters"] = records[1]["parameters"]
                else:
                    records[0]["folds"][0]["features"] = {"encoded_names": ["success"]}
                rows, events = saved_tables(records)
                with self.assertRaises(ValueError):
                    _audit_candidates(records, rows, events, grid, features)


class FoldAuditTests(unittest.TestCase):
    def test_interleaved_global_to_train_mapping(self):
        package, canonical, recorded = fold_fixture()
        train, mapped = _audit_folds(package, canonical, recorded)
        self.assertEqual(len(train), 6)
        self.assertEqual(mapped[0][1], [0, 1])
        self.assertEqual(recorded[0]["score_global_row_indices"], [1, 2])

    def test_wrong_trial_or_local_identity_with_correct_counts(self):
        for key in ("score_trial_ids", "score_train_local_indices", "score_global_row_indices"):
            with self.subTest(key=key):
                package, canonical, recorded = fold_fixture()
                recorded[0][key] = list(reversed(recorded[0][key]))
                with self.assertRaisesRegex(ValueError, "identities"):
                    _audit_folds(package, canonical, recorded)

    def test_wrong_canonical_group_manifest(self):
        package, canonical, recorded = fold_fixture()
        canonical[0]["validation_groups"] = ["group-1"]
        with self.assertRaisesRegex(ValueError, "group manifest"):
            _audit_folds(package, canonical, recorded)


if __name__ == "__main__":
    unittest.main()
