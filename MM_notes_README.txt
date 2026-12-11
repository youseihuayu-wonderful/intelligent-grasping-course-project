New Dependencies:
    - matplotlib-3.11.2

Notes:
    - CSV read in by plotting script is the nominal CSV for generated results. If re-generating results, the CSV file path
      may need to be updated.
    - Some scripts depend on optimal C hyper-parameters. The values included are the generated result. These hyper-parameters
      should be updated in the event they change.

Scripts:
    - MM_interactions_CV.py:
        - Runs the k-fold cross-validation procedure to generate an optimal C for the lifted (interactions) dataset
        - Expected Output:
            - Printed in Terminal Optimal C, to be included in other scripts
            - Archive of CSV files containing CV model parameters, log-loss scores across folds and varying C
    - MM_baseline_CV.py:
        - Runs the k-fold cross-validation procedure to generate an optimal C for the un-lifted (baseline) dataset
        - Expected Output:
            - Printed in Terminal Optimal C, to be included in other scripts
            - Archive of CSV files containing CV model parameters, log-loss scores across folds and varying C
    - MM_interactions_single_fold_data.py:
        - Generates a CSV file containing model parameters and performance metrics across varying C for fold 0. This is 
          read into "MM_interactions_single_fold_plot.py" to generate figures.
        - Expected Output:
            - CSV File
    - MM_interactions_single_fold_plot.py:
        - Generates relevant figures for presentation. This is mainly the visual of non-zero parameters increasing as hyper-parameter
          is adjusted.
        - Expected Output:
            - PNG of previously described plot
    - MM_interactions_compare.py:
        - Trains final models (baseline & interactions) with optimal C hyper-parameters.
        - Expected Output:
            - PNG with table of each model's performance scores