# AUTHOR    : M. MIKALSEN
# USED ON   : INTELLIGENT GRASPING COURSE PROJECT, EECE 5644, FALL 2026
# CREATED   : DEC. 2026


# Run this script to compare classifier trained with interactions dataset & baseline dataset


# Optimal C (from "MM_interactions_CV.py")
C_opt_base = 0.1
C_opt_int = 0.3

# Imports
from MM_lift import liftDataset
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score, balanced_accuracy_score, recall_score
import joblib
import csv


# Load Datasets (Baseline & Interactions)

# Dataset Features
i_cat_start = 7
i_cat_stop = 11

# Load Dataset
from data_access import load_development_data, make_preprocessor
data = load_development_data()
prep = make_preprocessor(scale=False)
X_train = prep.fit_transform(data["train"]["X"])
X_validation = prep.transform(data["validation"]["X"])
y_train = data["train"]["y"]
y_validation = data["validation"]["y"]
print("Baseline Train Dataset Matrix Size (Rows, Columns):", X_train.shape)

# Lift Dataset, Exluding One-Hot Encoded Features
# Note: liftDataset() excludes products
X_train_lifted = np.hstack((X_train[:,i_cat_start:i_cat_stop+1],
                            liftDataset(np.hstack((X_train[:,0:i_cat_start],X_train[:,i_cat_stop+1:])))))
X_val_lifted = np.hstack((X_validation[:,i_cat_start:i_cat_stop+1],
                        liftDataset(np.hstack((X_validation[:,0:i_cat_start],X_validation[:,i_cat_stop+1:])))))
print("Interactions  Train Dataset Matrix Size (Rows, Columns):", X_train_lifted.shape)


# Model Definitions

# Baseline Model Definition
model_base = make_pipeline (
StandardScaler(),
LogisticRegression(
    l1_ratio=1.0,
    C=C_opt_base,
    solver="saga",
    max_iter=10000,
    random_state=5644,
    )
)

# Interactions Model Definition
model_int = make_pipeline (
StandardScaler(),
LogisticRegression(
    l1_ratio=1.0,
    C=C_opt_int,
    solver="saga",
    max_iter=10000,
    random_state=5644,
    )
)

# Train Models
print("Training Baseline Model...")
model_base.fit(X_train,y_train)
print("Training Interactions Model...")
model_int.fit(X_train_lifted,y_train)

# Test Models
y_pred_base = model_base.predict(X_validation)
y_prob_base = model_base.predict_proba(X_validation)
y_pred_int = model_int.predict(X_val_lifted)
y_prob_int = model_int.predict_proba(X_val_lifted)

# Get Performance Metrics
perf_base = np.hstack((log_loss(y_validation,y_prob_base),
                       brier_score_loss(y_validation,y_prob_base),
                       roc_auc_score(y_validation, y_prob_base[:,1]),
                       balanced_accuracy_score(y_validation,y_pred_base),
                       recall_score(y_validation, y_pred_base,pos_label=0),
                       np.abs(model_base[-1].coef_).sum()
                       ))
perf_int = np.hstack((log_loss(y_validation,y_prob_int),
                      brier_score_loss(y_validation,y_prob_int),
                      roc_auc_score(y_validation, y_prob_int[:,1]),
                      balanced_accuracy_score(y_validation,y_pred_int),
                      recall_score(y_validation, y_pred_int,pos_label=0),
                      np.abs(model_int[-1].coef_).sum()
                      ))
print(perf_base)
print(perf_int)


# Save Fitted Piplines
joblib.dump(model_base, "./results/l1_logistic_feature_interactions/baseline_pipeline_"+datetime.now().strftime("%Y-%m-%d_%H-%M-%S")+".joblib")
joblib.dump(model_base, "./results/l1_logistic_feature_interactions/interactions_pipleline_"+datetime.now().strftime("%Y-%m-%d_%H-%M-%S")+".joblib")


# Create Table Visual
table_data = np.column_stack(([C_opt_base,C_opt_int],np.vstack((perf_base.round(4),perf_int.round(4)))))
table_cols = ["CV Hyper-\nParameter, C","Log Loss", "Brier Score", "ROC AUC", "Balanced\nAccuracy", "Failure\nRecall Score", "L1 Norm"]
fig, ax = plt.subplots(figsize=(10,5))
ax.axis("off")
table = ax.table(cellText=table_data,
                 colLabels=table_cols,
                 rowLabels=["Baseline Model", "Interactions Model"],
                 loc="center",
                 cellLoc="center")
table.auto_set_font_size(False)
table.set_fontsize(8)
table.scale(1.2,1.6)
plt.tight_layout()
plt.savefig("./results/l1_logistic_feature_interactions/baseline_comparison_table_"+datetime.now().strftime("%Y-%m-%d_%H-%M-%S")+".png")
plt.show()

# Create Shared Evaluation CSVs

# Baseline
shared_eval_base = np.column_stack((np.arange(1,641),y_prob_base[:,1],y_pred_base,y_validation))
filename = "./results/l1_logistic_feature_interactions/shared_eval_base_"+datetime.now().strftime("%Y-%m-%d_%H-%M-%S")+".csv"
np.savetxt(
    filename,
    shared_eval_base,
    delimiter=',',
    header = ','.join(["Validation Row","Predicted Probability of Success","Predicted Success","True Outcome"]),
    fmt="%.6f",
    encoding="utf-8-sig"
    )

# Interactions
shared_eval_int = np.column_stack((np.arange(1,641),y_prob_int[:,1],y_pred_int,y_validation))
filename = "./results/l1_logistic_feature_interactions/shared_eval_int_"+datetime.now().strftime("%Y-%m-%d_%H-%M-%S")+".csv"
np.savetxt(
    filename,
    shared_eval_int,
    delimiter=',',
    header = ','.join(["Validation Row","Predicted Probability of Success","Predicted Success","True Outcome"]),
    fmt="%.6f",
    encoding="utf-8-sig"
    )

# Save Final Model Coefficients

# Baseline

# Generate Header Row
model_coef_base_header = ["Intercept"]
for i in range(1,len(model_base[-1].coef_[0])+1):
    model_coef_base_header = model_coef_base_header + ["β"+str(i)]

# Save as CSV
filename = "./results/l1_logistic_feature_interactions/final_model_base_"+datetime.now().strftime("%Y-%m-%d_%H-%M-%S")+".csv"
np.savetxt(
    filename,
    np.insert(model_base[-1].coef_, 0, model_base[-1].intercept_).reshape(1,-1),
    delimiter=',',
    header = ','.join(model_coef_base_header),
    fmt="%f",
    encoding="utf-8-sig"
    )

# Interactions

# Generate Header Row
model_coef_int_header = ["Intercept"]
for i in range(1,len(model_int[-1].coef_[0])+1):
    model_coef_int_header = model_coef_int_header + ["β"+str(i)]

# Save as CSV
filename = "./results/l1_logistic_feature_interactions/final_model_int_"+datetime.now().strftime("%Y-%m-%d_%H-%M-%S")+".csv"
np.savetxt(
    filename,
    np.insert(model_int[-1].coef_, 0, model_int[-1].intercept_).reshape(1,-1),
    delimiter=',',
    header = ','.join(model_coef_int_header),
    fmt="%f",
    encoding="utf-8-sig"
    )