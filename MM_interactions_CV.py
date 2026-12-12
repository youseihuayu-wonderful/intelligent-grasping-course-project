# AUTHOR    : M. MIKALSEN
# USED ON   : INTELLIGENT GRASPING COURSE PROJECT, EECE 5644, FALL 2026
# CREATED   : DEC. 2026


# Run this script to obtain optimal parameter norm penalty for feature interactions model


# Imports
from MM_lift import liftDataset
import numpy as np
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import log_loss


# Macros
N_FOLDS = 3

# Define Master Evaluation Matrix
Eval_master = np.zeros([])

# Parameter Norm Penalty Vector Definition
C_vec = np.array([0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0])

# Train Across Folds
for i_fold in range(0,N_FOLDS):

    print("Training Across Fold %d for Different C..." % i_fold)

    # Dataset Features
    i_cat_start = 7
    i_cat_stop = 11

    # Load Dataset
    from data_access import load_development_data, make_preprocessor
    data = load_development_data()
    X = data["train"]["X"]
    y = data["train"]["y"]
    fit_idx, held_idx = data["cv"][i_fold]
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

    # Define Temporary Model Evaluation Matrix
    num_metrics = 1 # Log Loss
    Eval_out = np.zeros((len(C_vec),1+len(X_train_lifted[0])+1+num_metrics)) # +1 for C_vec = 1st col., +1 for intercept col.

    print("Temporary Evaluation Matrix Size (Rows, Columns): ", Eval_out.shape)

    # Loop Through Different Penalties & Load Coefficients + Performance Metrics into Eval. Matrix
    for i in range(0,len(C_vec)):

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
        y_prob = model.predict_proba(X_val_lifted)

        # Load Output Scores
        Eval_out[i,(len(Eval_out[0])-num_metrics):] = \
            np.hstack((
                log_loss(y_validation, y_prob),
                ))

    if i_fold == 0:
        Eval_master = Eval_out
    else:
        Eval_master = np.vstack((Eval_master,Eval_out))

# Add C Labels to First Column of Master Evaluation Matric
Eval_master[:,0] = np.tile(C_vec,3)
print("Master Evaluation Matrix Size (Rows, Columns): ", Eval_master.shape)

# Evaluate C which minimizes Log Loss across CV folds
C_loss_avg = np.zeros(len(C_vec))
for i in range(0,len(C_vec)):
    C_loss_avg[i] = np.mean([Eval_master[i,-1],
                             Eval_master[i+len(C_vec),-1],
                             Eval_master[i+2*len(C_vec),-1]])
C_min_index = np.argmin(C_loss_avg)
print(C_loss_avg)
print("Optimal C for Feature Interaction Dataset: %f" % C_vec[C_min_index])

# Define location and name of output csv file containing norm penalty, model parameters, & performance metrics
filename = "./results/l1_logistic_feature_interactions/"+"CV_eval_interactions_"+datetime.now().strftime("%Y-%m-%d_%H-%M-%S")+".csv"
print("Evaluation Matrix CSV File Name: "+filename)

# Generate Header Row
Eval_out_header = ["C"] + ["Intercept"]
for i in range(2,len(Eval_master[0])-num_metrics):
    Eval_out_header = Eval_out_header + ["β"+str(i-1)]
Eval_out_header = Eval_out_header + ["Log Loss"]

# Archive Eval. Matrix into CSV File
np.savetxt(
    filename,
    Eval_master,
    delimiter=',',
    header = ','.join(Eval_out_header),
    fmt="%.6f",
    encoding="utf-8-sig"
    )