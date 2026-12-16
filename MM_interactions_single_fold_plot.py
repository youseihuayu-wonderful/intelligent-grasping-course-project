# AUTHOR    : M. MIKALSEN
# USED ON   : INTELLIGENT GRASPING COURSE PROJECT, EECE 5644, FALL 2026
# CREATED   : DEC. 2026


# Run this script to plot model parameters and performance as hyper-parameter C is varied over one fold


# Imports
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime


# Optimal C (from "MM_interactions_CV.py")
C_opt = 0.3

# Load Model Evaluation Matrix Data for Plot (add correct CSV file name)
filename = "./results/l1_logistic_feature_interactions/"+"output_2026-12-10_19-44-55"+".csv"

Eval_out = np.loadtxt(filename,
                      delimiter=',',
                      skiprows=1
                      )

# Load Model Evaluation Matrix Data for Analysis
analysis_data = np.genfromtxt(filename,
                              delimiter=',',
                              names=True,
                              dtype=None,
                              encoding="utf-8"
                              )

# Find Optimal Accuracy "C" (Note: names have underscores between spaced words)
# loss_opt_row = np.argmin(Eval_out, axis=0)[analysis_data.dtype.names.index("Log_Loss")]
# print(loss_opt_row)

# Create Parameter Plot
fig, ax = plt.subplots()
ax.axvline(x=C_opt, color='red', linestyle='--', label="C = "+str(C_opt))
ax.semilogx(Eval_out[:,0], Eval_out[:,1], '-o', label="intercept", linewidth='1')
for i, name in enumerate(analysis_data.dtype.names):
    if name.startswith("β"):
        ax.semilogx(Eval_out[:,0], Eval_out[:,i], '-o', label=name)
ax.set_xlabel("C, Inverse of β L1 Norm Penalty")
ax.set_ylabel("Parameter Values")
ax.set_title("Interactions, Fold 0, Parameter Values vs. L1 Norm Penalty")
handles, labels = ax.get_legend_handles_labels()
i_keep = [0]
fig.legend([handles[i] for i in i_keep], [labels[i] for i in i_keep], loc="upper left")
ax.grid(True)
plt.savefig("./results/l1_logistic_feature_interactions/single_fold_params_plot_"+datetime.now().strftime("%Y-%m-%d_%H-%M-%S")+".png")
plt.show()

# Plot Brier Score
# brier_score_col = Eval_out[:,analysis_data.dtype.names.index("Brier_Score")]
# fig, ax = plt.subplots()
# ax.semilogx(Eval_out[:,0],brier_score_col)
# ax.set_xlabel("C, Inverse of β L1 Norm Penalty")
# ax.set_ylabel("Brier Score")
# ax.set_title("Interactions, Fold 0, Brier Score vs. L1 Norm Penalty")
# ax.grid(True)
# plt.savefig("./results/l1_logistic_feature_interactions/single_fold_brier_plot"+datetime.now().strftime("%Y-%m-%d_%H-%M-%S")+".png")
# plt.show()

# Plot Log Loss
# log_loss_col = Eval_out[:,analysis_data.dtype.names.index("Log_Loss")]
# fig, ax = plt.subplots()
# ax.semilogx(Eval_out[:,0],log_loss_col)
# ax.set_xlabel("C, Inverse of β L1 Norm Penalty")
# ax.set_ylabel("Log Loss")
# ax.set_title("Interactions, Fold 0, Log Loss vs. L1 Norm Penalty")
# ax.grid(True)
# plt.savefig("./results/l1_logistic_feature_interactions/single_fold_log-loss_plot"+datetime.now().strftime("%Y-%m-%d_%H-%M-%S")+".png")
# plt.show()