# AUTHOR    : M. MIKALSEN
# USED ON   : INTELLIGENT GRASPING COURSE PROJECT, EECE 5644, FALL 2026
# CREATED   : DEC. 2026


# Run this script to generate model parameter & performance data for a single test fold over range of all hyper-parameter C
# This data is fed to the plotting script to generate visuals for report & presentation.


# Imports
from MM_lift import liftDataset
import numpy as np
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score, balanced_accuracy_score, recall_score


# Output CSV File Path & Name
# Defines location and name of output csv file containing norm penalty, model parameters, & performance metrics
filename = "./results/l1_logistic_feature_interactions/"+"output_"+datetime.now().strftime("%Y-%m-%d_%H-%M-%S")+".csv"
print("CSV File Name: "+filename)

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
print("Train Dataset Matrix Size (Rows, Columns):", X_train.shape)

# Lift Dataset, Exluding One-Hot Encoded Features
# liftDataset() excludes products
X_train_lifted = np.hstack((X_train[:,i_cat_start:i_cat_stop+1],
                            liftDataset(np.hstack((X_train[:,0:i_cat_start],X_train[:,i_cat_stop+1:])))))
X_val_lifted = np.hstack((X_validation[:,i_cat_start:i_cat_stop+1],
                          liftDataset(np.hstack((X_validation[:,0:i_cat_start],X_validation[:,i_cat_stop+1:])))))
print("Lifted Train Dataset Matrix Size (Rows, Columns):", X_train_lifted.shape)

# Penalty Vector Definition
C_vec = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
N = len(C_vec)

# Define Lifted Model Evaluation Matrix
num_metrics = 5 # Log Loss, Brier Score, ROC AUC, Balanced Accuracy, Failure Recall
Eval_out = np.zeros((N,1+len(X_train_lifted[0])+1+num_metrics)) # +1 for C_vec = 1st col., +1 for intercept col.
Eval_out[:,0] = C_vec
print("Model Evaluation Matrix Size (Rows, Columns): %d, %d" % (len(Eval_out),len(Eval_out[0])))

# Loop Through Different Penalties & Load Coefficients + Performance Metrics into Eval. Matrix
for i in range(0,N):

    # Define Model
    model = make_pipeline (
    StandardScaler(),
    LogisticRegression(
        l1_ratio=1.0,
        C=C_vec[i],
        solver="saga",
        max_iter=10000,
        random_state=5644,
        )
    )

    # Train Model
    model.fit(X_train_lifted,y_train)

    # Load Parameters into Eval. Matrix
    Eval_out[i,1:(len(Eval_out[0])-num_metrics)] = \
        np.hstack((model[-1].intercept_[0].tolist(), model[-1].coef_[0,:].tolist()))

    # Test Model

    # Test & Evaluate Model
    y_pred = model.predict(X_val_lifted)
    y_prob = model.predict_proba(X_val_lifted)[:, 1]

    # Load Output Scores
    Eval_out[i,(len(Eval_out[0])-num_metrics):] = \
        np.hstack((
            log_loss(y_validation, y_prob),
            brier_score_loss(y_validation, y_prob),
            roc_auc_score(y_validation, y_prob),
            balanced_accuracy_score(y_validation,y_pred),
            recall_score(y_validation, y_pred, pos_label=0)
            ))

# Generate Header Row
Eval_out_header = ["C"] + ["Intercept"]
for i in range(2,len(Eval_out[0])-num_metrics):
    Eval_out_header = Eval_out_header + ["β"+str(i-1)]
Eval_out_header = Eval_out_header + ["Log Loss",
                                     "Brier Score",
                                     "ROC AUC",
                                     "Balanced Accuracy",
                                     "Failure Recall"]

# Archive Eval. Matrix into CSV File
np.savetxt(
    filename,
    Eval_out,
    delimiter=',',
    header = ','.join(Eval_out_header),
    fmt="%.6f",
    encoding="utf-8-sig"
    )