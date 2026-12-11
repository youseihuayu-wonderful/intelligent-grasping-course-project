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


# Load Datasets (Baseline & Interactions)

# Dataset Features
i_cat_start = 7
i_cat_stop = 11

# Load Dataset
from data_access import load_development_data, make_preprocessor
data = load_development_data()
X = data["train"]["X"]
y = data["train"]["y"]
fit_idx, held_idx = data["cv"][0]
prep = make_preprocessor(scale=False)
X_train = prep.fit_transform([X[i] for i in fit_idx])
X_validation = prep.transform([X[i] for i in held_idx])
y_train = y[fit_idx]
y_validation = y[held_idx]
print("Baseline Train Dataset Matrix Size (Rows, Columns):", X_train.shape)

# Lift Dataset, Exluding One-Hot Encoded Features
# liftDataset() excludes products
X_train_lifted = np.hstack((X_train[:,i_cat_start:i_cat_stop+1],
                            liftDataset(np.hstack((X_train[:,0:i_cat_start],X_train[:,i_cat_stop+1:])))))
X_val_lifted = np.hstack((X_validation[:,i_cat_start:i_cat_stop+1],
                        liftDataset(np.hstack((X_validation[:,0:i_cat_start],X_validation[:,i_cat_stop+1:])))))
print("Interactions  Train Dataset Matrix Size (Rows, Columns):", X_train_lifted.shape)


# Training

print("Training Baseline Model...")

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

print("Training Interactions Model...")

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
model_base.fit(X_train,y_train)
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
                       recall_score(y_validation, y_pred_base),
                       np.linalg.norm(model_base[-1].coef_)
                       ))
perf_int = np.hstack((log_loss(y_validation,y_prob_int),
                      brier_score_loss(y_validation,y_prob_int),
                      roc_auc_score(y_validation, y_prob_int[:,1]),
                      balanced_accuracy_score(y_validation,y_pred_int),
                      recall_score(y_validation, y_pred_int),
                      np.linalg.norm(model_int[-1].coef_)
                      ))
print(perf_base)
print(perf_int)


# Create Table Visual
table_data = np.vstack((perf_base.round(4),perf_int.round(4)))
table_cols = ["Log Loss", "Brier Score", "ROC AUC", "Balanced Accuracy", "Recall Score", "L1 Norm"]
fig, ax = plt.subplots(figsize=(10,5))
ax.axis("off")
table = ax.table(cellText=table_data,
                 colLabels=table_cols,
                 rowLabels=["Baseline Model", "Interactions Model"],
                 loc="center",
                 cellLoc="center")
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2,1.6)
plt.tight_layout()
plt.show()
plt.savefig("./results/l1_logistic_feature_interactions/baseline_comparison_table_"+datetime.now().strftime("%Y-%m-%d_%H-%M-%S")+".png")