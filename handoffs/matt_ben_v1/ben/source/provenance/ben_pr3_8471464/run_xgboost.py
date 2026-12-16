import json, time, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import (log_loss, accuracy_score, roc_auc_score,
                             brier_score_loss, balanced_accuracy_score,
                             recall_score, confusion_matrix)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

SEED = 5644
FEATURES = ["target", "scale", "mass_kg", "sliding_friction", "x_m", "y_m",
            "yaw_rad", "opening_m", "closing_force_n", "close_trigger_m",
            "descent_speed_m_s"]

df = pd.read_csv("data/v1/dataset.csv")
assert (df["row_index"].values == df.index.values).all(), "manifest indices assume row_index == CSV position"

train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "validation"]
assert len(train_df) == 2560 and len(val_df) == 640

X_train, y_train = train_df[FEATURES], train_df["success"]
X_val, y_val = val_df[FEATURES], val_df["success"]

with open("data/v1/cv_manifest.json") as f:
    manifest = json.load(f)

folds = []
for k, fold in enumerate(manifest):
    tr = train_df.index.get_indexer(fold["train_rows"])
    va = train_df.index.get_indexer(fold["validation_rows"])
    assert (tr >= 0).all() and (va >= 0).all(), f"fold {k}: manifest row not in TRAIN partition"
    assert len(set(tr) & set(va)) == 0
    assert len(tr) + len(va) == len(train_df)
    folds.append((tr, va))
assert len(folds) == 3
print([(len(t), len(v)) for t, v in folds])

def to_records(X):
    return X.to_dict("records") 

def make_pipeline(**xgb_params):
    return Pipeline([
        ("records", FunctionTransformer(to_records)),
        ("vec", DictVectorizer(sparse=False)),
        ("clf", XGBClassifier(
            objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", device="cpu", n_estimators=300,
            subsample=1.0, colsample_bytree=1.0,
            reg_alpha=0.0, reg_lambda=1.0, gamma=0.0, scale_pos_weight=1.0,
            random_state=SEED, n_jobs=1, **xgb_params)),
    ])

param_grid = {
    "clf__learning_rate": [0.03, 0.1],
    "clf__max_depth": [3, 5, 8],
    "clf__min_child_weight": [1, 5],
}
BASELINE = {"clf__learning_rate": 0.03, "clf__max_depth": 3, "clf__min_child_weight": 1}

search = GridSearchCV(
    make_pipeline(),
    param_grid,
    scoring="neg_log_loss",
    cv=folds,
    n_jobs=1,
    refit=True,
    error_score="raise", 
    return_train_score=False,
)

t0 = time.time()
search.fit(X_train, y_train)
print(f"search time: {time.time() - t0:.1f}s")

res = pd.DataFrame(search.cv_results_)
res["candidate_index"] = range(len(res))
res["cv_log_loss"] = -res["mean_test_score"] 
for k in range(3):
    res[f"fold{k}_log_loss"] = -res[f"split{k}_test_score"]

assert search.cv_results_["params"][0] == BASELINE, "candidate 0 should be the baseline"
cols = ["candidate_index", "params", "cv_log_loss",
        "fold0_log_loss", "fold1_log_loss", "fold2_log_loss", "mean_fit_time"]
print(res[cols].to_string(index=False))

best_idx = int(res["cv_log_loss"].idxmin()) 
assert best_idx == search.best_index_
print("selected candidate:", best_idx, search.best_params_,
      "CV log loss:", res.loc[best_idx, "cv_log_loss"])
print("baseline CV log loss:", res.loc[0, "cv_log_loss"])

selected_model = search.best_estimator_
if best_idx == 0:
    baseline_model = selected_model
else:
    baseline_model = make_pipeline(learning_rate=0.03, max_depth=3, min_child_weight=1)
    baseline_model.fit(X_train, y_train)

def evaluate(model, name):
    p = model.predict_proba(X_val)[:, 1]
    assert np.isfinite(p).all(), f"{name}: non-finite probabilities"
    pred = (p >= 0.5).astype(int) 
    y = y_val.values

    pd.DataFrame({
        "row_index": val_df["row_index"].values,
        "trial_id": val_df["trial_id"].values,
        "group_id": val_df["group_id"].values,
        "y_true": y,
        "p_success": p,
        "y_pred": pred,
    }).to_csv(f"val_predictions_{name}.csv", index=False)

    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    return {
        "model": name,
        "log_loss": log_loss(y, p),
        "brier": brier_score_loss(y, p),
        "roc_auc": roc_auc_score(y, p),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "failure_recall": recall_score(y, pred, pos_label=0),
        "success_recall": recall_score(y, pred, pos_label=1),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
    }

results = [evaluate(baseline_model, "xgb_baseline"),
           evaluate(selected_model, "xgb_selected")]
metrics_df = pd.DataFrame(results)
print(metrics_df.to_string(index=False))
metrics_df.to_csv("validation_metrics.csv", index=False)

res[cols].to_csv("xgb_cv_results.csv", index=False)
joblib.dump(selected_model, "xgb_selected.joblib")