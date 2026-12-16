Current corrected handoff:
    - MM_interactions_compare.py is the maintained selected-model TRAIN refit entrypoint.
      It reuses the audited baseline C=0.1 and interactions C=0.3; it does not rerun CV
      or select from rounded archived scores.
    - Both saved pipelines accept raw approved-feature dictionaries and retain encoding,
      scaling and (for interactions) the 45-product lift. The two fitted artifacts are
      baseline_pipeline.joblib and interactions_pipeline.joblib, not duplicate baselines.
    - Each route exports full-precision coefficients, reports and validation predictions
      with exactly row_index,trial_id,group_id,split,success,p_success,predicted_success.
      Original row identities are retained; success means p_success >= 0.5.
    - Frozen data is resolved relative to the repository, not the launch directory.
      Outputs must be fresh repository-local directories, outside existing result trees,
      frozen data and provenance. Keep stdout/stderr in a separate new log.

Method environment (separate from root uv.lock and XGBoost):
    uv venv --python 3.12.12 .venv-l1-handoff
    uv pip sync --python .venv-l1-handoff/bin/python MM_requirements.txt
    - The selected-model repair does not plot and needs no Matplotlib.
    - XGBoost uses requirements-xgboost-handoff.txt in .venv-xgboost-handoff; do not
      combine these pins (in particular, the reviewed narwhals versions differ).
    - Historical plotting scripts require Matplotlib 3.11.2 separately; do not add it
      to either reviewed model environment or silently change their package closure.

Only for an explicitly authorized new selected-model refit, from the repository root:
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
    set -C
    .venv-l1-handoff/bin/python -u MM_interactions_compare.py --output results/l1_handoff_new > l1_handoff_new.log 2>&1
    - Choose unused output/log names. This fits models; it is not an integration check.

Historical producer evidence (never overwrite or regenerate):
    - results/l1_logistic_feature_interactions/ remains the original PR5 result tree,
      including its rounded CSVs, figure and the mis-saved interactions artifact.
      These files are historical, not the corrected portable model handoff.
    - Immutable original source/CV evidence used by the corrected entrypoint is under
      provenance/handoff_repair_v1/matt/provenance/matt_pr5_e8cc93f/.
      Existing repaired run records under provenance/handoff_repair_v1/matt/ also stay
      unchanged; a new invocation creates a new maintainer run, not producer evidence.
    - MM_baseline_CV.py and MM_interactions_CV.py are historical CV entrypoints; do not
      rerun them to integrate the accepted repair or infer unrounded archived values.
    - MM_interactions_single_fold_data.py is an optional fold-0 diagnostic, not model
      selection. New runs use probability-based ROC AUC and failure recall (label 0).
    - MM_interactions_single_fold_plot.py reads a manually selected diagnostic CSV
      and plots actual coefficient columns, excluding metrics. Existing archived plots
      and CSVs are intentionally unchanged; their historical metric errors are not
      retrospectively corrected by editing current source.

See docs/TASK_L1_INTERACTIONS.md for the original study rules and current handoff.